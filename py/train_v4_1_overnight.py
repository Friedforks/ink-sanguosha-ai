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

# Strict v4.1 priority order for the 6 multiplayer modes (duel1v1 v4 already promoted -> untouched)
MODE_SPECS = [
    {
        "key": "team3v3",
        "players": 6,
        "ruleset": "all",
        "bc_games": 2400,
        "bc_epochs": 6,
        "ppo_updates": 200,
        "batch_transitions": 32768,
        "eval_every": 40,
        "eval_games": 400,
        "belief_coef": 0.0,
        "lr": "8e-5",
        "ent_start": "0.003",
        "ent_end": "0.002",
        "anchor_kl_coef": "0.015",
        "onnx": "ink_policy_team3v3.onnx",
        "vocab": "vocab_competitive.json",
    },
    {
        "key": "kingdoms",
        "players": 6,
        "ruleset": "standard",
        "bc_games": 3500,
        "bc_epochs": 6,
        "ppo_updates": 240,
        "batch_transitions": 32768,
        "eval_every": 40,
        "eval_games": 400,
        "belief_coef": 0.30,
        "lr": "7e-5",
        "ent_start": "0.003",
        "ent_end": "0.002",
        "anchor_kl_coef": "0.015",
        "onnx": "ink_policy_kingdoms.onnx",
        "vocab": "vocab_kingdoms.json",
    },
    {
        "key": "standard",
        "players": 5,
        "ruleset": "standard",
        "bc_games": 3500,
        "bc_epochs": 6,
        "ppo_updates": 220,
        "batch_transitions": 36864,
        "eval_every": 40,
        "eval_games": 400,
        "belief_coef": 0.30,
        "lr": "6e-5",
        "ent_start": "0.003",
        "ent_end": "0.002",
        "anchor_kl_coef": "0.015",
        "onnx": "ink_policy_standard.onnx",
        "vocab": "vocab.json",
    },
    {
        "key": "identity",
        "players": 5,
        "ruleset": "all",
        "bc_games": 5000,
        "bc_epochs": 6,
        "ppo_updates": 240,
        "batch_transitions": 36864,
        "eval_every": 40,
        "eval_games": 400,
        "belief_coef": 0.30,
        "lr": "6e-5",
        "ent_start": "0.003",
        "ent_end": "0.002",
        "anchor_kl_coef": "0.015",
        "backbone_from": "standard",
        "onnx": "ink_policy.onnx",
        "vocab": "vocab.json",
    },
    {
        "key": "team2v2",
        "players": 4,
        "ruleset": "all",
        "bc_games": 3000,
        "bc_epochs": 6,
        "ppo_updates": 200,
        "batch_transitions": 32768,
        "eval_every": 40,
        "eval_games": 400,
        "belief_coef": 0.0,
        "lr": "8e-5",
        "ent_start": "0.003",
        "ent_end": "0.002",
        "anchor_kl_coef": "0.015",
        "onnx": "ink_policy_team2v2.onnx",
        "vocab": "vocab_competitive.json",
    },
    {
        "key": "military8",
        "players": 8,
        "ruleset": "all",
        "bc_games": 2800,
        "bc_epochs": 6,
        "ppo_updates": 200,
        "batch_transitions": 36864,
        "eval_every": 40,
        "eval_games": 400,
        "belief_coef": 0.30,
        "lr": "6e-5",
        "ent_start": "0.003",
        "ent_end": "0.002",
        "anchor_kl_coef": "0.015",
        "backbone_from": "identity",
        "onnx": "ink_policy_military8.onnx",
        "vocab": "vocab.json",
    },
]

VOCAB_DIM_KEYS = (
    "maxSeats",
    "maxHand",
    "maxEvents",
    "maxOptions",
    "globalDim",
    "seatIntDim",
    "seatFloatDim",
    "handIntDim",
    "eventIntDim",
    "optIntDim",
    "optFloatDim",
    "omniSeatFloatDim",
    "pairFloatDim",
    "heroAttrDim",
)

BC_REQ_FILES = (
    "meta.json",
    "global_feats.f32",
    "seat_ints.i16",
    "seat_floats.f32",
    "hand_ints.i16",
    "event_ints.i16",
    "opt_ints.i16",
    "opt_floats.f32",
    "pair_floats.f32",
    "true_roles.i8",
    "omni_seat_floats.f32",
    "actions.i16",
    "value_targets.f32",
)


def is_bc_dir_valid(bc_dir: Path, ref_vocab_path: Path) -> bool:
    if not bc_dir.exists() or not ref_vocab_path.exists():
        return False
    for fn in BC_REQ_FILES:
        p = bc_dir / fn
        if not p.exists() or p.stat().st_size == 0:
            return False
    try:
        meta = json.loads((bc_dir / "meta.json").read_text(encoding="utf-8"))
        ref_v = json.loads(ref_vocab_path.read_text(encoding="utf-8"))
        mv = meta.get("vocab", {})
        for k in VOCAB_DIM_KEYS:
            if mv.get(k) != ref_v.get(k):
                return False
        return int(meta.get("samples", 0)) > 10000
    except Exception:
        return False


def run_cmd(cmd: list[str], label: str) -> None:
    print(f"\n>>> [{label}] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), check=True, text=True)
    assert proc.returncode == 0


def run_ppo_fault_tolerant(
    base_cmd: list[str], label: str, workers: int, envs_per_worker: int, batch_tr: int
) -> None:
    attempts = [
        (workers, envs_per_worker, batch_tr, False),
        (max(6, workers // 2), max(12, envs_per_worker // 2), max(16384, batch_tr // 2), True),
        (4, 12, 12288, True),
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
    parser.add_argument("--smoke", action="store_true", help="Run 30-min smoke verification on team3v3 & standard without promoting")
    parser.add_argument("--skip-existing-ppo", action="store_true")
    args = parser.parse_args()

    run_cmd(
        ["node", "--import", TSX_LOADER.as_uri(), str(AI_DIR / "ts" / "export-vocabs.ts")],
        "export-vocabs-v4.1",
    )

    cal_path = AI_DIR / "checkpoints" / "v3_calibrated_baseline.json"
    v3_summary_path = ARCHIVE_V3 / "v3_summary.json"
    cal_baseline = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else {}
    v3_summary = json.loads(v3_summary_path.read_text(encoding="utf-8")) if v3_summary_path.exists() else {}

    if args.smoke:
        selected = [dict(m) for m in MODE_SPECS if m["key"] in ("team3v3", "standard")]
        for m in selected:
            m.update({
                "ppo_updates": 80,
                "batch_transitions": 32768,
                "eval_every": 40,
                "eval_games": 400,
            })
        summary_path = AI_DIR / "checkpoints" / "v4_1_smoke_summary.json"
    else:
        wanted = [x.strip() for x in args.modes.split(",") if x.strip() and x.strip() != "duel1v1"]
        selected = [dict(m) for m in MODE_SPECS if m["key"] in wanted]
        if not selected:
            raise ValueError(f"No valid modes in {wanted}")
        summary_path = AI_DIR / "checkpoints" / "v4_1_summary.json"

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
        tag_prefix = "v4_1_smoke" if args.smoke else "v4_1"
        bc_dir = AI_DIR / "data" / f"bc_v4_{key}"
        save_dir = AI_DIR / "checkpoints" / f"{tag_prefix}_{key}"
        log_dir = AI_DIR / "runs" / f"ppo_{tag_prefix}_{key}"
        bc_ckpt = save_dir / "bc_best.pt"
        ppo_best = save_dir / "ppo_best.pt"
        ppo_latest = save_dir / "ppo_latest.pt"
        stage_onnx = save_dir / f"{key}_v4_1.onnx"
        prod_onnx = AI_DIR / "checkpoints" / spec["onnx"]
        v3_onnx = ARCHIVE_V3 / spec["onnx"]
        ref_vocab = AI_DIR / "checkpoints" / spec["vocab"]

        try:
            if not (args.skip_existing_ppo and ppo_best.exists()):
                if is_bc_dir_valid(bc_dir, ref_vocab):
                    print(f">>> [{key}:collect-bc] Reusing valid existing BC dataset at {bc_dir}", flush=True)
                else:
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
                if bb and not args.smoke:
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
                    "--lr", str(spec.get("lr", "7e-5")),
                    "--ent-start", str(spec.get("ent_start", "0.004")),
                    "--ent-end", str(spec.get("ent_end", "0.002")),
                    "--anchor-kl-coef", str(spec.get("anchor_kl_coef", "0.02")),
                ]
                if v3_onnx.exists():
                    ppo_base_cmd.extend(["--v3-onnx", str(v3_onnx)])
                run_ppo_fault_tolerant(
                    ppo_base_cmd,
                    f"{key}:train-ppo",
                    args.workers,
                    args.envs_per_worker,
                    int(spec["batch_transitions"]),
                )

            # Strictly evaluate ppo_best.pt (never fallback to drifted latest unless missing)
            eval_ckpt = ppo_best if ppo_best.exists() else ppo_latest
            if not eval_ckpt.exists():
                raise FileNotFoundError(f"No PPO checkpoint generated for {key}")

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            state = torch.load(eval_ckpt, map_location=device, weights_only=False)
            arch = dict(state.get("arch", {"d_model": 256, "nhead": 8, "num_layers": 6, "ffn_mult": 4, "cand_attn": True, "critic_dim": 384}))
            net = InkTransformerNet(state["vocab"], **arch).to(device)
            net.load_state_dict(state["model"])

            eval_h_n = 400
            eval_r_n = 150
            eval_v3_n = 200

            ev_heur = evaluate_checkpoint(
                net, device, opponent="heuristic", num_games=eval_h_n,
                num_players=spec["players"], ruleset=spec["ruleset"], mode=key, seed_base=1_200_000,
            )
            ev_rand = evaluate_checkpoint(
                net, device, opponent="random", num_games=eval_r_n,
                num_players=spec["players"], ruleset=spec["ruleset"], mode=key, seed_base=1_300_000,
            )
            ev_v3 = evaluate_v4_vs_v3(
                net, v3_onnx, device, num_games=eval_v3_n,
                num_players=spec["players"], ruleset=spec["ruleset"], mode=key, seed_base=1_400_000,
            )
            onnx_stats = export_checkpoint_to_onnx(eval_ckpt, stage_onnx, save_dir / spec["vocab"])

            v3_wr_h = float(
                cal_baseline.get(key, {}).get("vs_heuristic", v3_summary.get(key, {}).get("vs_heuristic", 0.0))
            )
            v4_1_wr_h = float(ev_heur["win_rate"] or 0.0)
            v4_1_vs_v3_wr = float(ev_v3["win_rate"] or 0.0)
            cpu_b1 = float(onnx_stats["cpu_b1_ms"])
            rel_d = float(onnx_stats["rel_diff"])

            passed_gate = (
                (v4_1_vs_v3_wr >= 0.53)
                and (v4_1_wr_h >= v3_wr_h)
                and (rel_d < 1e-4)
                and (cpu_b1 < 3.0)
            )
            promoted = False
            reason = []
            if v4_1_vs_v3_wr < 0.53:
                reason.append(f"v4.1_vs_v3 {v4_1_vs_v3_wr*100:.1f}% < 53.0%")
            if v4_1_wr_h < v3_wr_h:
                reason.append(f"vs_heur {v4_1_wr_h*100:.1f}% < v3_cal {v3_wr_h*100:.1f}%")
            if rel_d >= 1e-4:
                reason.append(f"rel_diff {rel_d:.2e} >= 1e-4")
            if cpu_b1 >= 3.0:
                reason.append(f"cpu_b1 {cpu_b1:.2f}ms >= 3.0ms")

            if not args.smoke:
                if passed_gate:
                    tmp_prod = prod_onnx.with_suffix(".promote.tmp.onnx")
                    shutil.copy2(stage_onnx, tmp_prod)
                    tmp_prod.replace(prod_onnx)
                    promoted = True
                elif v3_onnx.exists():
                    shutil.copy2(v3_onnx, prod_onnx)

            summary[key] = {
                "mode": key,
                "status": "ok",
                "players": spec["players"],
                "ruleset": spec["ruleset"],
                "onnx": spec["onnx"],
                "best_checkpoint": str(eval_ckpt),
                "best_update": int(state.get("update", spec["ppo_updates"])),
                "promoted": promoted,
                "promotion_note": "PROMOTED_V4_1" if promoted else ("SMOKE_ONLY" if args.smoke else f"KEPT_V3 ({'; '.join(reason)})"),
                "v3_calibrated_vs_heuristic": v3_wr_h,
                "vs_heuristic": v4_1_wr_h,
                "vs_random": float(ev_rand["win_rate"] or 0.0),
                "v4_1_vs_v3": v4_1_vs_v3_wr,
                "v4_1_vs_v3_raw": ev_v3.get("v4_raw_wr"),
                "v3_vs_v4_1_raw": ev_v3.get("v3_raw_wr"),
                "hidden_role_acc": ev_heur["hidden_role_acc"],
                "by_role_vs_heur": ev_heur["by_role"],
                "by_role_v4_1_vs_v3": ev_v3["by_role"],
                "draw_rate": ev_heur["draw_rate"],
                "avg_rounds": ev_heur["avg_rounds"],
                "total_episodes": int(state.get("total_episodes", 0)),
                "elapsed_min": round((time.perf_counter() - t0) / 60, 2),
                **onnx_stats,
            }
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            print(
                f"\n=== [{key.upper()} DONE] promoted={promoted} ({summary[key]['promotion_note']}) | "
                f"best@u{summary[key]['best_update']} | vs_Heur={v4_1_wr_h*100:.1f}% (v3_cal={v3_wr_h*100:.1f}%) | "
                f"vs_Rand={summary[key]['vs_random']*100:.1f}% | "
                f"v4.1_vs_v3={v4_1_vs_v3_wr*100:.1f}% | hiddenAcc={ev_heur['hidden_role_acc']*100:.1f}% | CPU b=1: {cpu_b1:.2f}ms ===\n",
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
