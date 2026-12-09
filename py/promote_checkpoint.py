"""Offline promotion CLI: evaluate a candidate checkpoint against the fixed
baseline, and only if the gate passes, export the ONNX and atomically reload
the running inference server (requires INK_ADMIN_TOKEN).

Usage:
  python py/promote_checkpoint.py --ckpt checkpoints/v4_identity/ppo_best.pt \
      --baseline checkpoints/v3_calibrated_baseline.json \
      --onnx-out checkpoints/ink_policy.onnx --vocab-out checkpoints/vocab.json \
      --mode identity --players 5 --ruleset standard \
      --reload-url http://127.0.0.1:8788/admin/reload/{route} --route identity
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

import torch

AI_DIR = Path(__file__).resolve().parents[1]
if str(AI_DIR) not in sys.path:
    sys.path.insert(0, str(AI_DIR))

from export_onnx import export_checkpoint_to_onnx  # noqa: E402
from model import InkTransformerNet  # noqa: E402
from promotion_gate import evaluate_checkpoint_candidate, evaluate_gate  # noqa: E402

DEFAULT_ARCH = {
    "d_model": 256,
    "nhead": 8,
    "num_layers": 6,
    "ffn_mult": 4,
    "cand_attn": True,
    "critic_dim": 384,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument(
        "--baseline", type=Path, required=True,
        help="JSON with vs_heuristic/vs_random of the currently deployed model",
    )
    parser.add_argument("--onnx-out", type=Path, required=True)
    parser.add_argument("--vocab-out", type=Path, default=None)
    parser.add_argument("--mode", default="identity")
    parser.add_argument("--players", type=int, default=5)
    parser.add_argument("--ruleset", default="standard")
    parser.add_argument("--games", type=int, default=120)
    parser.add_argument("--seed-base", type=int, default=1_300_000)
    parser.add_argument(
        "--reload-url", default=None,
        help="e.g. http://127.0.0.1:8788/admin/reload/{route}; {route} is substituted",
    )
    parser.add_argument("--route", default="identity")
    parser.add_argument("--dry-run", action="store_true", help="evaluate only, do not export or reload")
    args = parser.parse_args()

    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    vocab = state["vocab"]
    arch = dict(state.get("arch", DEFAULT_ARCH))
    net = InkTransformerNet(vocab, **arch)
    net.load_state_dict(state["model"])
    net.eval()

    metrics = evaluate_checkpoint_candidate(
        net, torch.device("cpu"), args.mode, args.players, args.ruleset,
        args.games, args.seed_base,
    )
    verdict = evaluate_gate(
        metrics["vs_heuristic"],
        float(baseline.get("vs_heuristic", 0.0)),
        metrics["vs_random"],
        metrics["draw_rate"],
    )
    print(
        json.dumps(
            {"verdict": verdict.passed, "reason": verdict.reason, "metrics": metrics},
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    if not verdict.passed:
        sys.exit(1)
    if args.dry_run:
        return

    export_checkpoint_to_onnx(args.ckpt, args.onnx_out, args.vocab_out)
    if not args.reload_url:
        print("No --reload-url; ONNX exported, live reload skipped.", flush=True)
        return
    token = os.environ.get("INK_ADMIN_TOKEN", "")
    if not token:
        print("INK_ADMIN_TOKEN not set; skipping live reload.", flush=True)
        return
    url = args.reload_url.format(route=args.route)
    req = urllib.request.Request(
        url, method="POST", headers={"Authorization": "Bearer " + token}
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        print(f"reload {url} -> HTTP {resp.status}", flush=True)


if __name__ == "__main__":
    main()
