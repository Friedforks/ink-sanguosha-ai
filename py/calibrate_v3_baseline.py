from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
AI_DIR = Path(__file__).resolve().parents[1]
if str(AI_DIR / "py") not in sys.path:
    sys.path.insert(0, str(AI_DIR / "py"))

from env_client import VectorSimPool
from eval_arena import _slice_feed_for_onnx

ARCHIVE_V3 = AI_DIR / "checkpoints" / "archive_v3"
OUT_PATH = AI_DIR / "checkpoints" / "v3_calibrated_baseline.json"

MODES = [
    {"key": "kingdoms", "players": 6, "ruleset": "standard", "onnx": "ink_policy_kingdoms.onnx"},
    {"key": "standard", "players": 5, "ruleset": "standard", "onnx": "ink_policy_standard.onnx"},
    {"key": "identity", "players": 5, "ruleset": "all", "onnx": "ink_policy.onnx"},
    {"key": "team2v2", "players": 4, "ruleset": "all", "onnx": "ink_policy_team2v2.onnx"},
    {"key": "military8", "players": 8, "ruleset": "all", "onnx": "ink_policy_military8.onnx"},
    {"key": "team3v3", "players": 6, "ruleset": "all", "onnx": "ink_policy_team3v3.onnx"},
]


def eval_v3_onnx(
    onnx_path: Path,
    opponent: str,
    num_games: int,
    num_players: int,
    ruleset: str,
    mode: str,
    seed_base: int,
    num_workers: int = 12,
    envs_per_worker: int = 8,
) -> dict:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    expected = {i.name: list(i.shape) for i in sess.get_inputs()}

    if mode == "team2v2":
        seat_policies = ["rl", opponent, opponent, "rl"]
    elif mode == "team3v3":
        seat_policies = ["rl", "rl", "rl", opponent, opponent, opponent]
    else:
        seat_policies = ["rl"] + [opponent] * (num_players - 1)

    pool = VectorSimPool(
        num_workers=num_workers,
        envs_per_worker=envs_per_worker,
        num_players=num_players,
        ruleset=ruleset,
        mode=mode,
        seed_base=seed_base,
        shaping_weight=0.0,
        seat_policies=seat_policies,
        randomize_policies=True,
    )
    wins = draws = games = total_rounds = 0
    role_wins: dict[str, int] = defaultdict(int)
    role_games: dict[str, int] = defaultdict(int)
    t0 = time.perf_counter()
    try:
        obs = pool.obs
        while games < num_games:
            all_idx = np.arange(pool.total_envs, dtype=np.int64)
            feed = _slice_feed_for_onnx(obs, all_idx, expected)
            logits = sess.run(None, feed)[0]
            max_opt = logits.shape[1]
            actions = np.zeros(pool.total_envs, dtype=np.int64)
            for i in range(pool.total_envs):
                n_legal = max(1, min(int(obs["num_options"][i]), max_opt))
                actions[i] = int(np.argmax(logits[i, :n_legal]))
            obs, _, completed = pool.step(actions)
            for ep in completed:
                if games >= num_games:
                    break
                games += 1
                w = ep["winner"] or "和局"
                total_rounds += ep["rounds"]
                if w == "和局":
                    draws += 1
                rl_seat = ep["policies"].index("rl")
                r = ep["roles"][rl_seat]
                role_games[r] += 1
                if ep["rewards"][rl_seat] > 0:
                    wins += 1
                    role_wins[r] += 1
    finally:
        pool.close()

    role_labels = (
        ["魏", "蜀", "吴", "群", "野心家"]
        if mode == "kingdoms"
        else ["暖色", "冷色"]
        if mode in ("duel1v1", "team2v2", "team3v3")
        else ["主公", "忠臣", "反贼", "内奸"]
    )
    return {
        "games": games,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "win_rate": round(wins / max(1, games), 4),
        "draw_rate": round(draws / max(1, games), 4),
        "avg_rounds": round(total_rounds / max(1, games), 2),
        "by_role": {
            r: f"{role_wins[r]}/{role_games[r]} ({role_wins[r]/max(1,role_games[r])*100:.1f}%)"
            for r in role_labels
            if role_games[r] > 0
        },
    }


def main() -> None:
    out: dict[str, dict] = {}
    t_all = time.perf_counter()
    for spec in MODES:
        key = spec["key"]
        onnx_p = ARCHIVE_V3 / spec["onnx"]
        if not onnx_p.exists():
            print(f"[SKIP] Missing archived v3 onnx: {onnx_p}", flush=True)
            continue
        ev_h = eval_v3_onnx(onnx_p, "heuristic", 400, spec["players"], spec["ruleset"], key, seed_base=920_000)
        ev_r = eval_v3_onnx(onnx_p, "random", 150, spec["players"], spec["ruleset"], key, seed_base=820_000)
        out[key] = {
            "mode": key,
            "onnx": spec["onnx"],
            "vs_heuristic": ev_h["win_rate"],
            "vs_heuristic_games": ev_h["games"],
            "vs_heuristic_by_role": ev_h["by_role"],
            "vs_random": ev_r["win_rate"],
            "vs_random_games": ev_r["games"],
            "draw_rate": ev_h["draw_rate"],
            "avg_rounds": ev_h["avg_rounds"],
        }
        OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[CALIBRATE v3 {key:10s}] vs_Heur(400)={ev_h['win_rate']*100:.1f}% {ev_h['by_role']} | "
            f"vs_Rand(150)={ev_r['win_rate']*100:.1f}% | {ev_h['elapsed_s']}s",
            flush=True,
        )
    print(f"Done in {(time.perf_counter()-t_all)/60:.1f} min -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
