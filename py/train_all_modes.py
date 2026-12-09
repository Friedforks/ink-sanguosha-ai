from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
AI_DIR = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
TSX_LOADER = ROOT / "ink-sanguosha" / "node_modules" / "tsx" / "dist" / "loader.mjs"

MODE_SPECS = [
    {
        "key": "identity",
        "players": 5,
        "ruleset": "all",
        "bc_games": 5000,
        "bc_epochs": 10,
        "ppo_updates": 420,
        "eval_every": 60,
        "eval_games": 200,
        "belief_coef": 0.45,
        "lr": "6e-5",
        "critic_warmup": "6",
        "ent_start": "0.0018",
        "ent_end": "0.0004",
        "onnx": "ink_policy.onnx",
        "vocab": "vocab.json",
    },
    {
        "key": "military8",
        "players": 8,
        "ruleset": "all",
        "bc_games": 3000,
        "bc_epochs": 10,
        "ppo_updates": 300,
        "eval_every": 50,
        "eval_games": 200,
        "belief_coef": 0.45,
        "lr": "6e-5",
        "critic_warmup": "6",
        "ent_start": "0.0018",
        "ent_end": "0.0004",
        "onnx": "ink_policy_military8.onnx",
        "vocab": "vocab.json",
    },
    {
        "key": "standard",
        "players": 5,
        "ruleset": "standard",
        "bc_games": 3000,
        "bc_epochs": 8,
        "ppo_updates": 280,
        "eval_every": 40,
        "eval_games": 200,
        "belief_coef": 0.45,
        "lr": "6e-5",
        "critic_warmup": "6",
        "ent_start": "0.0018",
        "ent_end": "0.0004",
        "onnx": "ink_policy_standard.onnx",
        "vocab": "vocab.json",
    },
    {
        "key": "kingdoms",
        "players": 6,
        "ruleset": "standard",
        "bc_games": 2500,
        "bc_epochs": 8,
        "ppo_updates": 260,
        "eval_every": 40,
        "eval_games": 200,
        "belief_coef": 0.25,
        "onnx": "ink_policy_kingdoms.onnx",
        "vocab": "vocab_kingdoms.json",
    },
    {
        "key": "duel1v1",
        "players": 2,
        "ruleset": "standard",
        "bc_games": 2400,
        "bc_epochs": 8,
        "ppo_updates": 200,
        "eval_every": 40,
        "eval_games": 200,
        "belief_coef": 0.0,
        "onnx": "ink_policy_duel1v1.onnx",
        "vocab": "vocab_competitive.json",
    },
    {
        "key": "team2v2",
        "players": 4,
        "ruleset": "all",
        "bc_games": 2400,
        "bc_epochs": 8,
        "ppo_updates": 200,
        "eval_every": 40,
        "eval_games": 200,
        "belief_coef": 0.0,
        "onnx": "ink_policy_team2v2.onnx",
        "vocab": "vocab_competitive.json",
    },
    {
        "key": "team3v3",
        "players": 6,
        "ruleset": "all",
        "bc_games": 2000,
        "bc_epochs": 8,
        "ppo_updates": 200,
        "eval_every": 40,
        "eval_games": 200,
        "belief_coef": 0.0,
        "onnx": "ink_policy_team3v3.onnx",
        "vocab": "vocab_competitive.json",
    },
]


def run_cmd(cmd: list[str], label: str) -> str:
    print(f"\n>>> [{label}] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), check=True, text=True, capture_output=False)
    assert proc.returncode == 0
    return label


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--modes",
        type=str,
        default=",".join(m["key"] for m in MODE_SPECS),
        help="Comma-separated list of mode keys to train",
    )
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--envs-per-worker", type=int, default=24)
    parser.add_argument("--skip-existing-ppo", action="store_true")
    args = parser.parse_args()

    wanted = [x.strip() for x in args.modes.split(",") if x.strip()]
    selected = [m for m in MODE_SPECS if m["key"] in wanted]
    if not selected:
        raise ValueError(f"No valid modes selected from {wanted}")

    # Export canonical vocab JSONs first
    run_cmd(
        ["node", "--import", TSX_LOADER.as_uri(), str(AI_DIR / "ts" / "export-vocabs.ts")],
        "export-vocabs",
    )

    summary_path = AI_DIR / "checkpoints" / "v3_summary.json"
    summary: dict[str, dict] = {}
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {}

    for spec in selected:
        key = spec["key"]
        t0 = time.perf_counter()
        bc_dir = AI_DIR / "data" / f"bc_v3_{key}"
        save_dir = AI_DIR / "checkpoints" / f"v3_{key}"
        log_dir = AI_DIR / "runs" / f"ppo_v3_{key}"
        bc_ckpt = save_dir / "bc_best.pt"
        ppo_best = save_dir / "ppo_best.pt"
        onnx_out = AI_DIR / "checkpoints" / spec["onnx"]
        vocab_out = AI_DIR / "checkpoints" / spec["vocab"]

        if not (args.skip_existing_ppo and ppo_best.exists()):
            # 1. Collect BC dataset
            run_cmd(
                [
                    "node",
                    "--import",
                    TSX_LOADER.as_uri(),
                    str(AI_DIR / "ts" / "collect-bc.ts"),
                    "--mode",
                    key,
                    "--players",
                    str(spec["players"]),
                    "--ruleset",
                    spec["ruleset"],
                    "--games",
                    str(spec["bc_games"]),
                    "--out",
                    str(bc_dir),
                ],
                f"{key}:collect-bc",
            )

            # 2. Train BC (InkTransformerNet v3)
            run_cmd(
                [
                    PYTHON,
                    str(AI_DIR / "py" / "train_bc.py"),
                    "--data",
                    str(bc_dir),
                    "--out",
                    str(bc_ckpt),
                    "--epochs",
                    str(spec["bc_epochs"]),
                    "--belief-coef",
                    str(spec["belief_coef"]),
                ],
                f"{key}:train-bc",
            )

            # 3. Train PPO + PFSP + Heuristic League
            ppo_cmd = [
                PYTHON,
                str(AI_DIR / "py" / "train_ppo.py"),
                "--init-from",
                str(bc_ckpt),
                "--save-dir",
                str(save_dir),
                "--log-dir",
                str(log_dir),
                "--mode",
                key,
                "--players",
                str(spec["players"]),
                "--ruleset",
                spec["ruleset"],
                "--workers",
                str(args.workers),
                "--envs-per-worker",
                str(args.envs_per_worker),
                "--updates",
                str(spec["ppo_updates"]),
                "--eval-every",
                str(spec["eval_every"]),
                "--eval-games",
                str(spec["eval_games"]),
                "--belief-coef",
                str(spec["belief_coef"]),
            ]
            if "lr" in spec:
                ppo_cmd.extend(["--lr", str(spec["lr"])])
            if "critic_warmup" in spec:
                ppo_cmd.extend(["--critic-warmup", str(spec["critic_warmup"])])
            if "ent_start" in spec:
                ppo_cmd.extend(["--ent-start", str(spec["ent_start"])])
            if "ent_end" in spec:
                ppo_cmd.extend(["--ent-end", str(spec["ent_end"])])
            run_cmd(ppo_cmd, f"{key}:train-ppo")
        else:
            print(f"\n>>> [{key}:skip-train] Using existing checkpoint {ppo_best}", flush=True)

        # 4. Export ONNX + benchmark CPU latency
        ckpt_to_export = ppo_best if ppo_best.exists() else bc_ckpt
        exp_proc = subprocess.run(
            [
                PYTHON,
                str(AI_DIR / "py" / "export_onnx.py"),
                "--ckpt",
                str(ckpt_to_export),
                "--out",
                str(onnx_out),
                "--vocab-out",
                str(vocab_out),
            ],
            cwd=str(ROOT),
            check=True,
            text=True,
            capture_output=True,
        )
        print(exp_proc.stdout.strip(), flush=True)

        # Keep clean .base.onnx backup for online learner
        shutil.copy2(onnx_out, onnx_out.with_suffix(".base.onnx"))

        ckpt_meta = torch.load(ckpt_to_export, map_location="cpu", weights_only=False)
        elapsed_min = round((time.perf_counter() - t0) / 60, 2)
        summary[key] = {
            "mode": key,
            "players": spec["players"],
            "ruleset": spec["ruleset"],
            "onnx": spec["onnx"],
            "vocab": spec["vocab"],
            "vs_heuristic": ckpt_meta.get("vs_heuristic"),
            "vs_random": ckpt_meta.get("vs_random"),
            "updates": ckpt_meta.get("update"),
            "elapsed_min": elapsed_min,
            "export_log": exp_proc.stdout.strip(),
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"=== FINISHED {key} in {elapsed_min}m | Summary: {summary[key]} ===", flush=True)


if __name__ == "__main__":
    main()
