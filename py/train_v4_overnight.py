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
if str(AI_DIR / "py") not in sys.path:
    sys.path.insert(0, str(AI_DIR / "py"))

from eval_arena import evaluate_checkpoint, evaluate_v4_vs_v3
from export_onnx import export_checkpoint_to_onnx
from model import InkTransformerNet

PYTHON = sys.executable
TSX_LOADER = ROOT / "ink-sanguosha" / "node_modules" / "tsx" / "dist" / "loader.mjs"
ARCHIVE_V3 = AI_DIR / "checkpoints" / "archive_v3"

# Ordered strictly by weakest v3 gap & transfer dependencies
MODE_SPECS = [
    {
        "key": "kingdoms",
        "players": 6,
        "ruleset": "standard",
        "bc_games": 3500,
        "bc_epochs": 10,
        "ppo_updates": 480,
        "batch_transitions": 24576,
        "eval_every": 60,
        "eval_games": 200,
        "belief_coef": 0.30,
        "lr": "8e-5",
        "ent_start": "0.0018",
        "ent_end": "0.0003",
        "onnx": "ink_policy_kingdoms.onnx",
        "vocab": "vocab_kingdoms.json",
    },
    {
        "key": "identity",
        "players": 5,
        "ruleset": "all",
        "bc_games": 5000,
        "bc_epochs": 10,
        "ppo_updates": 540,
        "batch_transitions": 24576,
        "eval_every": 60,
        "eval_games": 200,
        "belief_coef": 0.45,
        "lr": "6e-5",
        "ent_start": "0.0016",
        "ent_end": "0.0003",
        "onnx": "ink_policy.onnx",
        "vocab": "vocab.json",
    },
    {
        "key": "standard",
        "players": 5,
        "ruleset": "standard",
        "bc_games": 3500,
        "bc_epochs": 8,
        "ppo_updates": 380,
        "batch_transitions": 24576,
        "eval_every": 50,
        "eval_games": 200,
        "belief_coef": 0.45,
        "lr": "6e-5",
        "ent_start": "0.0016",
        "ent_end": "0.0003",
        "backbone_from": "identity",
        "onnx": "ink_policy_standard.onnx",
        "vocab": "vocab.json",
    },
    {
        "key": "team2v2",
        "players": 4,
        "ruleset": "all",
        "bc_games": 3000,
        "bc_epochs": 8,
        "ppo_updates": 340,
        "batch_transitions": 24576,
        "eval_every": 50,
        "eval_games": 200,
        "belief_coef": 0.0,
        "lr": "8e-5",
        "ent_start": "0.0016",
        "ent_end": "0.0003",
        "onnx": "ink_policy_team2v2.onnx",
        "vocab": "vocab_competitive.json",
    },
    {
        "key": "military8",
        "players": 8,
        "ruleset": "all",
        "bc_games": 2800,
        "bc_epochs": 10,
        "ppo_updates": 380,
        "batch_transitions": 24576,
        "eval_every": 50,
        "eval_games": 200,
        "belief_coef": 0.45,
        "lr": "6e-5",
        "ent_start": "0.0016",
        "ent_end": "0.0003",
        "backbone_from": "identity",
        "onnx": "ink_policy_military8.onnx",
        "vocab": "vocab.json",
    },
    {
        "key": "duel1v1",
        "players": 2,
        "ruleset": "standard",
        "bc_games": 2500,
        "bc_epochs": 8,
        "ppo_updates": 280,
        "batch_transitions": 20480,
        "eval_every": 50,
        "eval_games": 200,
        "belief_coef": 0.0,
        "lr": "8e-5",
        "ent_start": "0.0015",
        "ent_end": "0.0003",
        "onnx": "ink_policy_duel1v1.onnx",
        "vocab": "vocab_competitive.json",
    },
    {
        "key": "team3v3",
        "players": 6,
        "ruleset": "all",
        "bc_games": 2400,
        "bc_epochs": 8,
        "ppo_updates": 280,
        "batch_transitions": 24576,
        "eval_every": 50,
        "eval_games": 200,
        "belief_coef": 0.0,
        "lr": "8e-5",
        "ent_start": "0.0016",
        "ent_end": "0.0003",
        "backbone_from": "team2v2",
        "onnx": "ink_policy_team3v3.onnx",
        "vocab": "vocab_competitive.json",
    },
]


def run_cmd(cmd: list[str], label: str) -> None:
    print(f"\n>>> [{label}] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), check=True, text=True)
    assert proc.returncode == 0


def run_ppo_fault_tolerant(
    base_cmd: list[str], label: str, workers: int, envs_per_worker: int, batch_tr: int
) -> None:
    attempts = [
        (workers, envs_per_worker, batch_tr, False),
        (max(6, workers // 2), max(12, envs_per_worker // 2), max(12288, batch_tr // 2), True),
        (4, 12, 8192, True),
    ]
    last_err: Exception | None = None
    for idx, (w, epw, bt, do_resume) in enumerate(attempts, 1):
        cmd = list(base_cmd) + [
            "--workers", str(w),
            "--envs-per-worker", str(epw),
            "--batch-transitions", str(bt),
        ]
        if do_resume:
            cmd.append("--resume")
        try:
            run_cmd(cmd, f"{label}:try{idx}")
            return
        except Exception as exc:
            last_err = exc
            print(f"[WARN] {label} attempt {idx} failed ({exc!r}); retrying with reduced workers/batch...", flush=True)
    assert last_err is not None
    raise last_err


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", type=str, default=",".join(m["key"] for m in MODE_SPECS))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--envs-per-worker", type=int, default=24)
    parser.add_argument("--smoke", action="store_true", help="Run fast 10-min smoke test on kingdoms without promoting")
    parser.add_argument("--skip-existing-ppo", action="store_true")
    args = parser.parse_args()

    run_cmd(
        ["node", "--import", TSX_LOADER.as_uri(), str(AI_DIR / "ts" / "export-vocabs.ts")],
        "export-vocabs-v4",
    )

    v3_summary_path = ARCHIVE_V3 / "v3_summary.json"
    v3_summary = json.loads(v3_summary_path.read_text(encoding="utf-8")) if v3_summary_path.exists() else {}

    if args.smoke:
        selected = [dict(MODE_SPECS[0])]
        selected[0].update({
            "bc_games": 600,
            "bc_epochs": 4,
            "ppo_updates": 40,
            "batch_transitions": 16384,
            "eval_every": 20,
            "eval_games": 100,
        })
        summary_path = AI_DIR / "checkpoints" / "v4_smoke_summary.json"
    else:
        wanted = [x.strip() for x in args.modes.split(",") if x.strip()]
        selected = [dict(m) for m in MODE_SPECS if m["key"] in wanted]
        if not selected:
            raise ValueError(f"No valid modes in {wanted}")
        summary_path = AI_DIR / "checkpoints" / "v4_summary.json"

    summary: dict[str, dict] = {}
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {}

    t_all = time.perf_counter()
    for spec in selected:
        key = spec["key"]
        t0 = time.perf_counter()
        tag_prefix = "v4_smoke" if args.smoke else "v4"
        bc_dir = AI_DIR / "data" / f"bc_{tag_prefix}_{key}"
        save_dir = AI_DIR / "checkpoints" / f"{tag_prefix}_{key}"
        log_dir = AI_DIR / "runs" / f"ppo_{tag_prefix}_{key}"
        bc_ckpt = save_dir / "bc_best.pt"
        ppo_best = save_dir / "ppo_best.pt"
        ppo_latest = save_dir / "ppo_latest.pt"
        stage_onnx = save_dir / f"{key}_v4.onnx"
        prod_onnx = AI_DIR / "checkpoints" / spec["onnx"]
        v3_onnx = ARCHIVE_V3 / spec["onnx"]

        try:
            if not (args.skip_existing_ppo and ppo_best.exists()):
                run_cmd(
                    [
                        "node", "--import", TSX_LOADER.as_uri(), str(AI_DIR / "ts" / "collect-bc.ts"),
                        "--mode", key,
                        "--players", str(spec["players"]),
                        "--ruleset", spec["ruleset"],
                        "--games", str(spec["bc_games"]),
                        "--out", str(bc_dir),
                    ],
                    f"{key}:collect-bc",
                )

                bc_cmd = [
                    PYTHON, str(AI_DIR / "py" / "train_bc.py"),
                    "--data", str(bc_dir),
                    "--out", str(bc_ckpt),
                    "--epochs", str(spec["bc_epochs"]),
                    "--belief-coef", str(spec["belief_coef"]),
                ]
                bb = spec.get("backbone_from")
                if bb:
                    bb_ckpt = AI_DIR / "checkpoints" / f"{tag_prefix}_{bb}" / "ppo_best.pt"
                    if bb_ckpt.exists():
                        bc_cmd.extend(["--init-backbone", str(bb_ckpt)])
                run_cmd(bc_cmd, f"{key}:train-bc")

                ppo_base_cmd = [
                    PYTHON, str(AI_DIR / "py" / "train_ppo.py"),
                    "--init-from", str(bc_ckpt),
                    "--save-dir", str(save_dir),
                    "--log-dir", str(log_dir),
                    "--mode", key,
                    "--players", str(spec["players"]),
                    "--ruleset", spec["ruleset"],
                    "--updates", str(spec["ppo_updates"]),
                    "--eval-every", str(spec["eval_every"]),
                    "--eval-games", str(spec["eval_games"]),
                    "--belief-coef", str(spec["belief_coef"]),
                    "--lr", str(spec.get("lr", "8e-5")),
                    "--ent-start", str(spec.get("ent_start", "0.0018")),
                    "--ent-end", str(spec.get("ent_end", "0.0003")),
                ]
                run_ppo_fault_tolerant(
                    ppo_base_cmd,
                    f"{key}:train-ppo",
                    args.workers,
                    args.envs_per_worker,
                    int(spec["batch_transitions"]),
                )

            eval_ckpt = ppo_best if ppo_best.exists() else ppo_latest
            if not eval_ckpt.exists():
                raise FileNotFoundError(f"No PPO checkpoint generated for {key}")

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            state = torch.load(eval_ckpt, map_location=device, weights_only=False)
            arch = dict(state.get("arch", {"d_model": 224, "nhead": 8, "num_layers": 3, "cand_attn": True}))
            net = InkTransformerNet(state["vocab"], **arch).to(device)
            net.load_state_dict(state["model"])

            eval_h_n = 100 if args.smoke else 200
            eval_r_n = 100 if args.smoke else 150
            eval_v3_n = 100 if args.smoke else 150

            ev_heur = evaluate_checkpoint(
                net, device, opponent="heuristic", num_games=eval_h_n,
                num_players=spec["players"], ruleset=spec["ruleset"], mode=key, seed_base=910_000,
            )
            ev_rand = evaluate_checkpoint(
                net, device, opponent="random", num_games=eval_r_n,
                num_players=spec["players"], ruleset=spec["ruleset"], mode=key, seed_base=810_000,
            )
            ev_v3 = evaluate_v4_vs_v3(
                net, v3_onnx, device, num_games=eval_v3_n,
                num_players=spec["players"], ruleset=spec["ruleset"], mode=key, seed_base=960_000,
            )
            onnx_stats = export_checkpoint_to_onnx(eval_ckpt, stage_onnx, save_dir / spec["vocab"])

            v3_wr_h = float(v3_summary.get(key, {}).get("vs_heuristic", 0.0))
            v4_wr_h = float(ev_heur["win_rate"] or 0.0)
            v4_vs_v3_wr = float(ev_v3["win_rate"] or 0.0)
            cpu_b1 = float(onnx_stats["cpu_b1_ms"])
            rel_d = float(onnx_stats["rel_diff"])

            passed_gate = (
                (v4_wr_h > v3_wr_h)
                and (v4_vs_v3_wr > 0.52)
                and (cpu_b1 < 3.5)
                and (rel_d < 1e-4)
            )
            promoted = False
            reason = []
            if v4_wr_h <= v3_wr_h:
                reason.append(f"vs_heur {v4_wr_h*100:.1f}% <= v3 {v3_wr_h*100:.1f}%")
            if v4_vs_v3_wr <= 0.52:
                reason.append(f"v4_vs_v3 {v4_vs_v3_wr*100:.1f}% <= 52.0%")
            if cpu_b1 >= 3.5:
                reason.append(f"cpu_b1 {cpu_b1:.2f}ms >= 3.5ms")
            if rel_d >= 1e-4:
                reason.append(f"rel_diff {rel_d:.2e} >= 1e-4")

            if not args.smoke:
                if passed_gate:
                    tmp_prod = prod_onnx.with_suffix(".promote.tmp.onnx")
                    shutil.copy2(stage_onnx, tmp_prod)
                    tmp_prod.replace(prod_onnx)
                    promoted = True
                elif v3_onnx.exists():
                    # Guarantee archived v3 model remains intact in production path
                    shutil.copy2(v3_onnx, prod_onnx)

            summary[key] = {
                "mode": key,
                "status": "ok",
                "players": spec["players"],
                "ruleset": spec["ruleset"],
                "onnx": spec["onnx"],
                "promoted": promoted,
                "promotion_note": "PROMOTED_V4" if promoted else ("SMOKE_ONLY" if args.smoke else f"KEPT_V3 ({'; '.join(reason)})"),
                "v3_vs_heuristic": v3_wr_h,
                "vs_heuristic": v4_wr_h,
                "vs_random": float(ev_rand["win_rate"] or 0.0),
                "v4_vs_v3": v4_vs_v3_wr,
                "v4_vs_v3_raw": ev_v3.get("v4_raw_wr"),
                "v3_vs_v4_raw": ev_v3.get("v3_raw_wr"),
                "hidden_role_acc": ev_heur["hidden_role_acc"],
                "by_role_vs_heur": ev_heur["by_role"],
                "by_role_v4_vs_v3": ev_v3["by_role"],
                "draw_rate": ev_heur["draw_rate"],
                "avg_rounds": ev_heur["avg_rounds"],
                "updates": int(state.get("update", spec["ppo_updates"])),
                "total_episodes": int(state.get("total_episodes", 0)),
                "elapsed_min": round((time.perf_counter() - t0) / 60, 2),
                **onnx_stats,
            }
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            print(
                f"\n=== [{key.upper()} DONE] promoted={promoted} ({summary[key]['promotion_note']}) | "
                f"vs_Heur={v4_wr_h*100:.1f}% (v3={v3_wr_h*100:.1f}%) | "
                f"vs_Rand={summary[key]['vs_random']*100:.1f}% | "
                f"v4_vs_v3={v4_vs_v3_wr*100:.1f}% | CPU b=1: {cpu_b1:.2f}ms ===\n",
                flush=True,
            )
        except Exception as exc:
            summary[key] = {
                "mode": key,
                "status": "failed",
                "error": repr(exc),
                "promoted": False,
                "elapsed_min": round((time.perf_counter() - t0) / 60, 2),
            }
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"\n[ERROR] Mode {key} failed: {exc!r} (continuing next mode)\n", flush=True)

    print(f"\nALL SCHEDULED MODES FINISHED in {(time.perf_counter() - t_all)/60:.1f} min -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
