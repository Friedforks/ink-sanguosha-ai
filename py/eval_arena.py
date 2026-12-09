from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from env_client import VectorSimPool
from model import InkTransformerNet


def _slice_feed_for_onnx(
    obs: dict[str, np.ndarray], idx: np.ndarray, expected: dict[str, list]
) -> dict[str, np.ndarray]:
    feed: dict[str, np.ndarray] = {}
    for name, shp in expected.items():
        if name not in obs:
            continue
        arr = obs[name][idx]
        slices: list = [slice(None)]
        for d_i in range(1, arr.ndim):
            d_exp = shp[d_i] if d_i < len(shp) else None
            if isinstance(d_exp, int) and d_exp < arr.shape[d_i]:
                slices.append(slice(0, d_exp))
            else:
                slices.append(slice(None))
        sub = arr[tuple(slices)]
        if name == "opt_ints" and sub.shape[-1] == 7:
            sub = sub.copy()
            sub[:, :, 6] = np.where(sub[:, :, 6] >= 19, 0, sub[:, :, 6])
        feed[name] = sub.astype(np.int64 if np.issubdtype(arr.dtype, np.integer) else np.float32)
    return feed


@torch.no_grad()
def evaluate_checkpoint(
    net: InkTransformerNet,
    device: torch.device,
    opponent: str = "heuristic",
    num_games: int = 200,
    num_players: int = 5,
    ruleset: str = "standard",
    mode: str = "identity",
    num_workers: int = 8,
    envs_per_worker: int = 8,
    seed_base: int = 900_000,
    greedy: bool = True,
) -> dict:
    net.eval()
    if opponent == "self":
        seat_policies = ["rl"] * num_players
        randomize = False
    elif mode == "team2v2":
        seat_policies = ["rl", opponent, opponent, "rl"]
        randomize = True
    elif mode == "team3v3":
        seat_policies = ["rl", "rl", "rl", opponent, opponent, opponent]
        randomize = True
    else:
        seat_policies = ["rl"] + [opponent] * (num_players - 1)
        randomize = True

    pool = VectorSimPool(
        num_workers=num_workers,
        envs_per_worker=envs_per_worker,
        num_players=num_players,
        ruleset=ruleset,
        mode=mode,
        seed_base=seed_base,
        shaping_weight=0.0,
        seat_policies=seat_policies,
        randomize_policies=randomize,
    )

    wins = 0
    draws = 0
    games = 0
    role_wins: dict[str, int] = defaultdict(int)
    role_games: dict[str, int] = defaultdict(int)
    winner_dist: dict[str, int] = defaultdict(int)
    total_rounds = 0
    hid_correct = 0
    hid_total = 0

    t0 = time.perf_counter()
    try:
        obs = pool.obs
        while games < num_games:
            g_f = torch.from_numpy(obs["global_feats"]).to(device)
            s_i = torch.from_numpy(obs["seat_ints"]).to(device)
            s_f = torch.from_numpy(obs["seat_floats"]).to(device)
            h_i = torch.from_numpy(obs["hand_ints"]).to(device)
            e_i = torch.from_numpy(obs["event_ints"]).to(device)
            o_i = torch.from_numpy(obs["opt_ints"]).to(device)
            o_f = torch.from_numpy(obs["opt_floats"]).to(device)
            p_f = torch.from_numpy(obs["pair_floats"]).to(device)

            logits, role_logits, _, _, _ = net.encode_actor(
                g_f, s_i, s_f, h_i, e_i, o_i, o_f, pair_floats=p_f
            )

            true_roles = torch.from_numpy(obs["true_roles"]).to(device)
            hidden_mask = (true_roles >= 0) & (s_i[:, :, 2] == 0)
            if hidden_mask.any():
                preds = role_logits.argmax(dim=-1)
                hid_correct += int((preds[hidden_mask] == true_roles[hidden_mask]).sum().item())
                hid_total += int(hidden_mask.sum().item())

            if greedy:
                actions = logits.argmax(dim=-1).cpu().numpy()
            else:
                probs = torch.softmax(logits, dim=-1)
                actions = torch.multinomial(probs, 1).squeeze(-1).cpu().numpy()

            obs, _, completed = pool.step(actions)
            for ep in completed:
                if games >= num_games:
                    break
                games += 1
                w = ep["winner"] or "和局"
                winner_dist[w] += 1
                total_rounds += ep["rounds"]
                if w == "和局":
                    draws += 1
                if opponent == "self":
                    continue
                rl_seat = ep["policies"].index("rl")
                r = ep["roles"][rl_seat]
                role_games[r] += 1
                if ep["rewards"][rl_seat] > 0:
                    wins += 1
                    role_wins[r] += 1
    finally:
        pool.close()

    dt = time.perf_counter() - t0
    role_labels = (
        ["魏", "蜀", "吴", "群", "野心家"]
        if mode == "kingdoms"
        else ["暖色", "冷色"]
        if mode in ("duel1v1", "team2v2", "team3v3")
        else ["主公", "忠臣", "反贼", "内奸"]
    )
    return {
        "opponent": opponent,
        "games": games,
        "elapsed_s": round(dt, 2),
        "win_rate": round(wins / max(1, games), 4) if opponent != "self" else None,
        "draw_rate": round(draws / max(1, games), 4),
        "avg_rounds": round(total_rounds / max(1, games), 2),
        "hidden_role_acc": round(hid_correct / max(1, hid_total), 4),
        "by_role": {
            r: f"{role_wins[r]}/{role_games[r]} ({role_wins[r]/max(1,role_games[r])*100:.1f}%)"
            for r in role_labels
            if role_games[r] > 0
        },
        "winner_dist": dict(winner_dist),
    }


@torch.no_grad()
def _run_side_arena(
    net: InkTransformerNet,
    v3_sess: ort.InferenceSession,
    v3_expected: dict[str, list],
    device: torch.device,
    rl_is_v4: bool,
    num_games: int,
    num_players: int,
    ruleset: str,
    mode: str,
    num_workers: int,
    envs_per_worker: int,
    seed_base: int,
) -> tuple[int, int, int, dict[str, int], dict[str, int]]:
    if mode == "team2v2":
        seat_policies = ["rl", "opp", "opp", "rl"]
    elif mode == "team3v3":
        seat_policies = ["rl", "rl", "rl", "opp", "opp", "opp"]
    else:
        seat_policies = ["rl"] + ["opp"] * (num_players - 1)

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

    rl_wins = 0
    draws = 0
    games = 0
    role_wins: dict[str, int] = defaultdict(int)
    role_games: dict[str, int] = defaultdict(int)
    try:
        obs = pool.obs
        while games < num_games:
            is_lrn = obs["is_learner"]
            actions = np.zeros(pool.total_envs, dtype=np.int64)
            v4_mask = is_lrn if rl_is_v4 else ~is_lrn
            v3_mask = ~v4_mask

            v4_idx = np.flatnonzero(v4_mask)
            if len(v4_idx) > 0:
                logits, _, _, _, _ = net.encode_actor(
                    torch.from_numpy(obs["global_feats"][v4_idx]).to(device),
                    torch.from_numpy(obs["seat_ints"][v4_idx]).to(device),
                    torch.from_numpy(obs["seat_floats"][v4_idx]).to(device),
                    torch.from_numpy(obs["hand_ints"][v4_idx]).to(device),
                    torch.from_numpy(obs["event_ints"][v4_idx]).to(device),
                    torch.from_numpy(obs["opt_ints"][v4_idx]).to(device),
                    torch.from_numpy(obs["opt_floats"][v4_idx]).to(device),
                    pair_floats=torch.from_numpy(obs["pair_floats"][v4_idx]).to(device),
                )
                actions[v4_idx] = logits.argmax(dim=-1).cpu().numpy()

            v3_idx = np.flatnonzero(v3_mask)
            if len(v3_idx) > 0:
                v3_feed = _slice_feed_for_onnx(obs, v3_idx, v3_expected)
                v3_logits = v3_sess.run(None, v3_feed)[0]
                v3_max_opt = v3_logits.shape[1]
                for row_i, env_i in enumerate(v3_idx):
                    n_legal = max(1, min(int(obs["num_options"][env_i]), v3_max_opt))
                    actions[env_i] = int(np.argmax(v3_logits[row_i, :n_legal]))

            obs, _, completed = pool.step(actions)
            for ep in completed:
                if games >= num_games:
                    break
                games += 1
                w = ep["winner"] or "和局"
                if w == "和局":
                    draws += 1
                rl_seat = ep["policies"].index("rl")
                r = ep["roles"][rl_seat]
                role_games[r] += 1
                if ep["rewards"][rl_seat] > 0:
                    rl_wins += 1
                    role_wins[r] += 1
    finally:
        pool.close()
    return rl_wins, draws, games, role_wins, role_games


@torch.no_grad()
def evaluate_v4_vs_v3(
    net: InkTransformerNet,
    v3_onnx_path: Path,
    device: torch.device,
    num_games: int = 150,
    num_players: int = 5,
    ruleset: str = "standard",
    mode: str = "identity",
    num_workers: int = 8,
    envs_per_worker: int = 8,
    seed_base: int = 950_000,
) -> dict:
    """
    Symmetric paired-seat arena pitting v4 net against frozen archived v3 ONNX.
    Runs half games with `rl=v4` and half with `rl=v3` on the exact same deal seeds so
    equal strength strictly yields 50.0% `win_rate` even in asymmetric 5p/6p/8p modes.
    """
    net.eval()
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    v3_sess = ort.InferenceSession(str(v3_onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    v3_expected = {i.name: list(i.shape) for i in v3_sess.get_inputs()}

    t0 = time.perf_counter()
    half = max(16, num_games // 2)
    w_v4, d1, g1, rw4, rg4 = _run_side_arena(
        net, v3_sess, v3_expected, device, True, half, num_players, ruleset, mode, num_workers, envs_per_worker, seed_base
    )
    w_v3, d2, g2, _, _ = _run_side_arena(
        net, v3_sess, v3_expected, device, False, half, num_players, ruleset, mode, num_workers, envs_per_worker, seed_base
    )
    v4_raw = w_v4 / max(1, g1)
    v3_raw = w_v3 / max(1, g2)
    if mode in ("duel1v1", "team2v2", "team3v3"):
        # Two-side zero-sum excluding draws: (v4 wins when rl=v4) + (v4 wins when rl=v3) + 0.5*(draws)
        v4_wins_side2 = max(0, g2 - w_v3 - d2)
        h2h_wr = (w_v4 + v4_wins_side2 + 0.5 * (d1 + d2)) / max(1, g1 + g2)
    else:
        h2h_wr = 0.5 + 0.5 * (v4_raw - v3_raw)

    dt = time.perf_counter() - t0
    role_labels = (
        ["魏", "蜀", "吴", "群", "野心家"]
        if mode == "kingdoms"
        else ["暖色", "冷色"]
        if mode in ("duel1v1", "team2v2", "team3v3")
        else ["主公", "忠臣", "反贼", "内奸"]
    )
    return {
        "opponent": "v3_onnx",
        "games": g1 + g2,
        "elapsed_s": round(dt, 2),
        "win_rate": round(h2h_wr, 4),
        "v4_raw_wr": round(v4_raw, 4),
        "v3_raw_wr": round(v3_raw, 4),
        "draw_rate": round((d1 + d2) / max(1, g1 + g2), 4),
        "by_role": {
            r: f"{rw4[r]}/{rg4[r]} ({rw4[r]/max(1,rg4[r])*100:.1f}%)"
            for r in role_labels
            if rg4[r] > 0
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--players", type=int, default=5)
    parser.add_argument("--ruleset", type=str, default="standard")
    parser.add_argument("--mode", type=str, default="identity")
    parser.add_argument("--v3-onnx", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    arch = dict(state.get("arch", {"d_model": 224, "nhead": 8, "num_layers": 3, "cand_attn": True}))
    net = InkTransformerNet(state["vocab"], **arch).to(device)
    net.load_state_dict(state["model"])

    for opp in ["random", "heuristic", "self"]:
        res = evaluate_checkpoint(
            net, device, opponent=opp, num_games=args.games, num_players=args.players, ruleset=args.ruleset, mode=args.mode
        )
        print(f"[EVAL vs {opp:9s}]", res, flush=True)
    if args.v3_onnx and args.v3_onnx.exists():
        res_v3 = evaluate_v4_vs_v3(
            net, args.v3_onnx, device, num_games=args.games, num_players=args.players, ruleset=args.ruleset, mode=args.mode
        )
        print("[EVAL v4 vs v3 ]", res_v3, flush=True)
