from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from env_client import VectorSimPool
from model import InkTransformerNet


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

            logits, role_logits, _, _ = net.encode_actor(g_f, s_i, s_f, h_i, e_i, o_i, o_f)

            # Track hidden opponent role belief accuracy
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--players", type=int, default=5)
    parser.add_argument("--ruleset", type=str, default="standard")
    parser.add_argument("--mode", type=str, default="identity")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    arch = dict(state.get("arch", {"d_model": 192, "nhead": 6, "num_layers": 3}))
    arch.setdefault("cand_attn", False)
    net = InkTransformerNet(state["vocab"], **arch).to(device)
    net.load_state_dict(state["model"])

    for opp in ["random", "heuristic", "self"]:
        res = evaluate_checkpoint(
            net, device, opponent=opp, num_games=args.games, num_players=args.players, ruleset=args.ruleset, mode=args.mode
        )
        print(f"[EVAL vs {opp:9s}]", res, flush=True)


if __name__ == "__main__":
    main()
