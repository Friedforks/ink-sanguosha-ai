from __future__ import annotations

import argparse
import copy
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from env_client import VectorSimPool
from eval_arena import evaluate_checkpoint
from model import InkTransformerNet


class SeatTrajectory:
    """Stores chronologically ordered RL decisions for ONE (pool, env_id, seat) within one episode."""

    __slots__ = (
        "global_feats",
        "seat_ints",
        "seat_floats",
        "hand_ints",
        "event_ints",
        "opt_ints",
        "opt_floats",
        "true_roles",
        "omni_seat_floats",
        "actions",
        "log_probs",
        "values",
        "rewards",
    )

    def __init__(self) -> None:
        self.global_feats: list[np.ndarray] = []
        self.seat_ints: list[np.ndarray] = []
        self.seat_floats: list[np.ndarray] = []
        self.hand_ints: list[np.ndarray] = []
        self.event_ints: list[np.ndarray] = []
        self.opt_ints: list[np.ndarray] = []
        self.opt_floats: list[np.ndarray] = []
        self.true_roles: list[np.ndarray] = []
        self.omni_seat_floats: list[np.ndarray] = []
        self.actions: list[int] = []
        self.log_probs: list[float] = []
        self.values: list[float] = []
        self.rewards: list[float] = []

    def append(self, obs_slice: dict[str, np.ndarray], action: int, logp: float, val: float, reward: float) -> None:
        self.global_feats.append(obs_slice["global_feats"])
        self.seat_ints.append(obs_slice["seat_ints"])
        self.seat_floats.append(obs_slice["seat_floats"])
        self.hand_ints.append(obs_slice["hand_ints"])
        self.event_ints.append(obs_slice["event_ints"])
        self.opt_ints.append(obs_slice["opt_ints"])
        self.opt_floats.append(obs_slice["opt_floats"])
        self.true_roles.append(obs_slice["true_roles"])
        self.omni_seat_floats.append(obs_slice["omni_seat_floats"])
        self.actions.append(action)
        self.log_probs.append(logp)
        self.values.append(val)
        self.rewards.append(reward)

    def __len__(self) -> int:
        return len(self.actions)


@dataclass
class LeagueMember:
    name: str
    model: InkTransformerNet
    wins: float = 2.0
    games: float = 5.0

    @property
    def learner_winrate(self) -> float:
        return self.wins / max(1.0, self.games)


def sample_pfsp(league: list[LeagueMember], rng: np.random.Generator) -> LeagueMember:
    """Prioritized Fictitious Self-Play: prioritize historical snapshots that beat the current learner."""
    weights = np.array([(1.0 - m.learner_winrate) ** 2 + 0.05 for m in league], dtype=np.float64)
    probs = weights / weights.sum()
    idx = int(rng.choice(len(league), p=probs))
    return league[idx]


def compute_gae(rewards: list[float], values: list[float], gamma: float, lam: float) -> tuple[np.ndarray, np.ndarray]:
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(T)):
        next_val = values[t + 1] if t + 1 < T else 0.0
        delta = rewards[t] + gamma * next_val - values[t]
        last_gae = delta + gamma * lam * last_gae
        adv[t] = last_gae
    ret = adv + np.asarray(values, dtype=np.float32)
    return adv, ret


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-from", type=Path, default=None, help="Optional BC/PPO checkpoint to warm-start from")
    parser.add_argument("--save-dir", type=Path, default=Path("ink-sanguosha-ai/checkpoints"))
    parser.add_argument("--log-dir", type=Path, default=Path("ink-sanguosha-ai/runs/ppo_5p_pfsp"))
    parser.add_argument("--players", type=int, default=5)
    parser.add_argument("--ruleset", type=str, default="standard")
    parser.add_argument("--mode", type=str, default="identity")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--envs-per-worker", type=int, default=24)
    parser.add_argument("--updates", type=int, default=350)
    parser.add_argument("--batch-transitions", type=int, default=16384)
    parser.add_argument("--minibatch-size", type=int, default=1024)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--critic-warmup", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-eps", type=float, default=0.15)
    parser.add_argument("--ent-start", type=float, default=0.004)
    parser.add_argument("--ent-end", type=float, default=0.001)
    parser.add_argument("--belief-coef", type=float, default=0.45)
    parser.add_argument("--value-coef", type=float, default=0.65)
    parser.add_argument("--shaping-start", type=float, default=0.35)
    parser.add_argument("--shaping-anneal-updates", type=int, default=80)
    parser.add_argument("--eval-every", type=int, default=35)
    parser.add_argument("--eval-games", type=int, default=200)
    parser.add_argument("--league-snapshot-every", type=int, default=25)
    parser.add_argument("--max-league-size", type=int, default=10)
    parser.add_argument("--balanced-hero-ratio", type=float, default=0.70)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    args.save_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(args.log_dir))
    rng = np.random.default_rng(2026)

    # 3 coordinated pools: 50% Pure Self-Play + 25% True PFSP Historical League + 25% Heuristic Anchor
    league_workers = max(1, args.workers // 4)
    heur_workers = max(1, args.workers // 4)
    sp_workers = max(1, args.workers - league_workers - heur_workers)

    sp_pool = VectorSimPool(
        num_workers=sp_workers,
        envs_per_worker=args.envs_per_worker,
        num_players=args.players,
        ruleset=args.ruleset,
        mode=args.mode,
        seed_base=200_000,
        shaping_weight=args.shaping_start,
        seat_policies=["rl"] * args.players,
        randomize_policies=False,
        balanced_hero_ratio=args.balanced_hero_ratio,
    )
    comp_team_map = {
        "team2v2": ["rl", "heuristic", "heuristic", "rl"],
        "team3v3": ["rl", "rl", "rl", "heuristic", "heuristic", "heuristic"],
    }
    comp_opp_map = {
        "team2v2": ["rl", "opp", "opp", "rl"],
        "team3v3": ["rl", "rl", "rl", "opp", "opp", "opp"],
    }
    league_policies = comp_opp_map.get(
        args.mode, (["rl", "rl"] + ["opp"] * (args.players - 2))[: args.players]
    )
    mix_policies = comp_team_map.get(
        args.mode, (["rl", "rl"] + ["heuristic"] * (args.players - 2))[: args.players]
    )

    league_sim = VectorSimPool(
        num_workers=league_workers,
        envs_per_worker=args.envs_per_worker,
        num_players=args.players,
        ruleset=args.ruleset,
        mode=args.mode,
        seed_base=400_000,
        shaping_weight=args.shaping_start,
        seat_policies=league_policies,
        randomize_policies=True,
        balanced_hero_ratio=args.balanced_hero_ratio,
    )
    mix_pool = VectorSimPool(
        num_workers=heur_workers,
        envs_per_worker=args.envs_per_worker,
        num_players=args.players,
        ruleset=args.ruleset,
        mode=args.mode,
        seed_base=600_000,
        shaping_weight=args.shaping_start,
        seat_policies=mix_policies,
        randomize_policies=True,
        balanced_hero_ratio=args.balanced_hero_ratio,
    )

    vocab = sp_pool.vocab
    arch = {"d_model": 256, "nhead": 8, "num_layers": 4, "cand_attn": True}
    ckpt = None
    if args.init_from and args.init_from.exists():
        ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        arch = dict(ckpt.get("arch", arch))
        arch.setdefault("cand_attn", False)
    net = InkTransformerNet(vocab, **arch).to(device)
    if ckpt is not None:
        net.load_state_dict(ckpt["model"])
        print(
            f"Warm-started from {args.init_from} (stage={ckpt.get('stage')}, arch={arch}, params={sum(p.numel() for p in net.parameters()):,})",
            flush=True,
        )

    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.updates, eta_min=args.lr * 0.15)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    # PFSP League archive of frozen historical opponents
    league_archive: list[LeagueMember] = [
        LeagueMember(name="init", model=copy.deepcopy(net).eval())
    ]

    pools = [("sp", sp_pool), ("league", league_sim), ("mix", mix_pool)]
    active_trajs: dict[tuple[str, int, int], SeatTrajectory] = {}

    total_env_steps = 0
    total_episodes = 0
    best_vs_heur = -1.0
    t_start = time.perf_counter()

    try:
        for update in range(1, args.updates + 1):
            t_upd = time.perf_counter()
            frac = min(1.0, (update - 1) / max(1, args.updates - 1))
            ent_coef = args.ent_start + (args.ent_end - args.ent_start) * frac
            shaping_w = max(0.0, args.shaping_start * (1.0 - (update - 1) / max(1, args.shaping_anneal_updates)))
            sp_pool.set_config(shaping_weight=shaping_w)
            league_sim.set_config(shaping_weight=shaping_w)
            mix_pool.set_config(shaping_weight=shaping_w)

            # Pick a PFSP historical opponent model for the `league` pool this update
            active_opp = sample_pfsp(league_archive, rng)

            batch_gf: list[np.ndarray] = []
            batch_si: list[np.ndarray] = []
            batch_sf: list[np.ndarray] = []
            batch_hi: list[np.ndarray] = []
            batch_ei: list[np.ndarray] = []
            batch_oi: list[np.ndarray] = []
            batch_of: list[np.ndarray] = []
            batch_tr: list[np.ndarray] = []
            batch_om: list[np.ndarray] = []
            batch_act: list[int] = []
            batch_logp: list[float] = []
            batch_adv: list[np.ndarray] = []
            batch_ret: list[np.ndarray] = []
            collected = 0
            ep_rounds: list[int] = []

            net.eval()
            while collected < args.batch_transitions:
                for tag, pool in pools:
                    obs = pool.obs
                    B = pool.total_envs
                    is_lrn = obs["is_learner"]
                    acts_np = np.zeros(B, dtype=np.int64)
                    logps_np = np.zeros(B, dtype=np.float32)
                    vals_np = np.zeros(B, dtype=np.float32)

                    with torch.no_grad():
                        g_f = torch.from_numpy(obs["global_feats"]).to(device)
                        s_i = torch.from_numpy(obs["seat_ints"]).to(device)
                        s_f = torch.from_numpy(obs["seat_floats"]).to(device)
                        h_i = torch.from_numpy(obs["hand_ints"]).to(device)
                        e_i = torch.from_numpy(obs["event_ints"]).to(device)
                        o_i = torch.from_numpy(obs["opt_ints"]).to(device)
                        o_f = torch.from_numpy(obs["opt_floats"]).to(device)
                        omni = torch.from_numpy(obs["omni_seat_floats"]).to(device)

                        # Learner forward pass (for all learner rows)
                        lrn_idx = np.flatnonzero(is_lrn)
                        if len(lrn_idx) > 0:
                            idx_t = torch.from_numpy(lrn_idx).to(device)
                            out = net(
                                g_f[idx_t], s_i[idx_t], s_f[idx_t], h_i[idx_t],
                                e_i[idx_t], o_i[idx_t], o_f[idx_t], omni[idx_t],
                            )
                            dist = torch.distributions.Categorical(logits=out["logits"])
                            a_l = dist.sample()
                            acts_np[lrn_idx] = a_l.cpu().numpy()
                            logps_np[lrn_idx] = dist.log_prob(a_l).cpu().numpy()
                            vals_np[lrn_idx] = out["value"].cpu().numpy()

                        # Frozen PFSP opponent forward pass (for 'opp' rows in league pool)
                        opp_idx = np.flatnonzero(~is_lrn)
                        if len(opp_idx) > 0:
                            idx_t = torch.from_numpy(opp_idx).to(device)
                            opp_logits, _, _, _ = active_opp.model.encode_actor(
                                g_f[idx_t], s_i[idx_t], s_f[idx_t], h_i[idx_t],
                                e_i[idx_t], o_i[idx_t], o_f[idx_t],
                            )
                            opp_dist = torch.distributions.Categorical(logits=opp_logits)
                            acts_np[opp_idx] = opp_dist.sample().cpu().numpy()

                    seats_np = obs["seats"]
                    num_opts_np = obs["num_options"]

                    _, shaping_r, completed = pool.step(acts_np)
                    total_env_steps += B

                    # Record ONLY learner transitions into seat trajectories
                    for i in range(B):
                        if not is_lrn[i]:
                            continue
                        s = int(seats_np[i])
                        key = (tag, i, s)
                        traj = active_trajs.get(key)
                        if traj is None:
                            traj = SeatTrajectory()
                            active_trajs[key] = traj
                        if num_opts_np[i] > 1:
                            traj.append(
                                {
                                    "global_feats": obs["global_feats"][i].copy(),
                                    "seat_ints": obs["seat_ints"][i].copy(),
                                    "seat_floats": obs["seat_floats"][i].copy(),
                                    "hand_ints": obs["hand_ints"][i].copy(),
                                    "event_ints": obs["event_ints"][i].copy(),
                                    "opt_ints": obs["opt_ints"][i].copy(),
                                    "opt_floats": obs["opt_floats"][i].copy(),
                                    "true_roles": obs["true_roles"][i].copy(),
                                    "omni_seat_floats": obs["omni_seat_floats"][i].copy(),
                                },
                                int(acts_np[i]),
                                float(logps_np[i]),
                                float(vals_np[i]),
                                float(shaping_r[i]),
                            )
                        elif len(traj) > 0:
                            traj.rewards[-1] += float(shaping_r[i])

                    # Flush completed episodes & update PFSP win-rate stats
                    for ep in completed:
                        env_id = ep["globalEnvId"]
                        total_episodes += 1
                        ep_rounds.append(ep["rounds"])
                        if tag == "league":
                            for s, pol in enumerate(ep["policies"]):
                                if pol == "rl":
                                    active_opp.games += 1.0
                                    if ep["rewards"][s] > 0:
                                        active_opp.wins += 1.0
                        for s in range(args.players):
                            key = (tag, env_id, s)
                            traj = active_trajs.pop(key, None)
                            if traj is None or len(traj) == 0:
                                continue
                            traj.rewards[-1] += float(ep["rewards"][s])
                            adv, ret = compute_gae(traj.rewards, traj.values, args.gamma, args.gae_lambda)
                            batch_gf.extend(traj.global_feats)
                            batch_si.extend(traj.seat_ints)
                            batch_sf.extend(traj.seat_floats)
                            batch_hi.extend(traj.hand_ints)
                            batch_ei.extend(traj.event_ints)
                            batch_oi.extend(traj.opt_ints)
                            batch_of.extend(traj.opt_floats)
                            batch_tr.extend(traj.true_roles)
                            batch_om.extend(traj.omni_seat_floats)
                            batch_act.extend(traj.actions)
                            batch_logp.extend(traj.log_probs)
                            batch_adv.append(adv)
                            batch_ret.append(ret)
                            collected += len(traj)

            # Pack PPO batch
            N = len(batch_act)
            t_gf = torch.from_numpy(np.stack(batch_gf)).to(device)
            t_si = torch.from_numpy(np.stack(batch_si)).to(device)
            t_sf = torch.from_numpy(np.stack(batch_sf)).to(device)
            t_hi = torch.from_numpy(np.stack(batch_hi)).to(device)
            t_ei = torch.from_numpy(np.stack(batch_ei)).to(device)
            t_oi = torch.from_numpy(np.stack(batch_oi)).to(device)
            t_of = torch.from_numpy(np.stack(batch_of)).to(device)
            t_tr = torch.from_numpy(np.stack(batch_tr)).to(device)
            t_om = torch.from_numpy(np.stack(batch_om)).to(device)
            t_act = torch.tensor(batch_act, dtype=torch.long, device=device)
            t_old_logp = torch.tensor(batch_logp, dtype=torch.float32, device=device)
            t_adv = torch.from_numpy(np.concatenate(batch_adv)).to(device)
            t_ret = torch.from_numpy(np.concatenate(batch_ret)).to(device)
            t_adv = (t_adv - t_adv.mean()) / (t_adv.std() + 1e-8)

            in_warmup = update <= args.critic_warmup
            net.train()
            pg_losses, v_losses, bel_losses, entropies, hid_accs = [], [], [], [], []

            for _ in range(args.ppo_epochs):
                perm = torch.randperm(N, device=device)
                for start in range(0, N, args.minibatch_size):
                    mb = perm[start : start + args.minibatch_size]
                    if len(mb) < 32:
                        continue
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                        out = net(t_gf[mb], t_si[mb], t_sf[mb], t_hi[mb], t_ei[mb], t_oi[mb], t_of[mb], t_om[mb])
                        dist = torch.distributions.Categorical(logits=out["logits"])
                        new_logp = dist.log_prob(t_act[mb])
                        entropy = dist.entropy().mean()

                        ratio = torch.exp(new_logp - t_old_logp[mb])
                        adv_mb = t_adv[mb]
                        surr1 = ratio * adv_mb
                        surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_mb
                        pg_loss = -torch.min(surr1, surr2).mean()
                        v_loss = F.mse_loss(out["value"], t_ret[mb])
                        if args.belief_coef > 0:
                            tr_targets = t_tr[mb]
                            if args.mode == "kingdoms":
                                # Avoid supervising unrevealed round-0 faction guessing where no public cues exist
                                tr_targets = torch.where(
                                    (t_gf[mb, 8] > 0.01).unsqueeze(-1), tr_targets, -1
                                )
                            bel_loss = F.cross_entropy(
                                out["role_logits"].reshape(-1, 4), tr_targets.reshape(-1), ignore_index=-1
                            )
                        else:
                            bel_loss = torch.zeros((), device=device)
                        if in_warmup:
                            loss = args.value_coef * v_loss + args.belief_coef * bel_loss
                        else:
                            loss = pg_loss + args.value_coef * v_loss + args.belief_coef * bel_loss - ent_coef * entropy

                    if not torch.isfinite(loss):
                        continue

                    if use_scaler:
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                        optimizer.step()

                    pg_losses.append(float(pg_loss.item()))
                    v_losses.append(float(v_loss.item()))
                    bel_losses.append(float(bel_loss.item()))
                    entropies.append(float(entropy.item()))
                    with torch.no_grad():
                        hm = (t_tr[mb] >= 0) & (t_si[mb, :, 2] == 0)
                        if hm.any():
                            hid_accs.append(float((out["role_logits"].argmax(-1)[hm] == t_tr[mb][hm]).float().mean().item()))

            scheduler.step()

            dt = time.perf_counter() - t_upd
            sps = N / max(1e-6, dt)
            avg_pg = float(np.mean(pg_losses))
            avg_v = float(np.mean(v_losses))
            avg_bel = float(np.mean(bel_losses))
            avg_ent = float(np.mean(entropies))
            avg_hid = float(np.mean(hid_accs)) if hid_accs else 0.0
            avg_rd = float(np.mean(ep_rounds)) if ep_rounds else 0.0

            writer.add_scalar("train/pg_loss", avg_pg, update)
            writer.add_scalar("train/v_loss", avg_v, update)
            writer.add_scalar("train/belief_loss", avg_bel, update)
            writer.add_scalar("train/entropy", avg_ent, update)
            writer.add_scalar("train/hidden_role_acc", avg_hid, update)
            writer.add_scalar("train/avg_rounds", avg_rd, update)
            writer.add_scalar("train/lr", scheduler.get_last_lr()[0], update)
            writer.add_scalar("perf/transitions_per_sec", sps, update)

            if update == 1 or update % 10 == 0:
                print(
                    f"Upd {update:03d}/{args.updates} | N={N} ({sps:.0f} tr/s) | eps={total_episodes} rd={avg_rd:.1f} | "
                    f"opp={active_opp.name}({active_opp.learner_winrate*100:.0f}%) | "
                    f"pg={avg_pg:.4f} v={avg_v:.4f} bel={avg_bel:.3f} hid={avg_hid*100:.1f}% ent={avg_ent:.3f} shp={shaping_w:.2f}",
                    flush=True,
                )

            if update % args.league_snapshot_every == 0:
                snap = LeagueMember(name=f"u{update}", model=copy.deepcopy(net).eval())
                if len(league_archive) < args.max_league_size:
                    league_archive.append(snap)
                else:
                    # Keep index 0 (initial anchor) and replace easiest historical snapshot
                    easiest = 1 + int(np.argmax([m.learner_winrate for m in league_archive[1:]]))
                    league_archive[easiest] = snap

            if update % args.eval_every == 0 or update == args.updates:
                ev_heur = evaluate_checkpoint(
                    net, device, opponent="heuristic", num_games=args.eval_games,
                    num_players=args.players, ruleset=args.ruleset, mode=args.mode, seed_base=900_000 + update * 1000,
                )
                ev_rand = evaluate_checkpoint(
                    net, device, opponent="random", num_games=min(150, args.eval_games),
                    num_players=args.players, ruleset=args.ruleset, mode=args.mode, seed_base=800_000 + update * 1000,
                )
                wr_h = ev_heur["win_rate"] or 0.0
                wr_r = ev_rand["win_rate"] or 0.0
                writer.add_scalar("eval/winrate_vs_heuristic", wr_h, update)
                writer.add_scalar("eval/winrate_vs_random", wr_r, update)
                writer.add_scalar("eval/hidden_role_acc", ev_heur["hidden_role_acc"], update)
                print(
                    f"==> EVAL @ Upd {update:03d} | vs_Heuristic={wr_h*100:.1f}% {ev_heur['by_role']} | "
                    f"vs_Random={wr_r*100:.1f}% | hiddenRoleAcc={ev_heur['hidden_role_acc']*100:.1f}% | draw={ev_heur['draw_rate']*100:.1f}%",
                    flush=True,
                )

                ckpt_payload = {
                    "model": net.state_dict(),
                    "vocab": vocab,
                    "arch": net.arch,
                    "stage": "ppo_pfsp",
                    "update": update,
                    "total_episodes": total_episodes,
                    "vs_heuristic": wr_h,
                    "vs_random": wr_r,
                }
                torch.save(ckpt_payload, args.save_dir / "ppo_latest.pt")
                if wr_h >= best_vs_heur:
                    best_vs_heur = wr_h
                    torch.save(ckpt_payload, args.save_dir / "ppo_best.pt")
                    print(f"    [NEW BEST] Saved ppo_best.pt (vs_Heuristic={wr_h*100:.1f}%)", flush=True)

    finally:
        sp_pool.close()
        league_sim.close()
        mix_pool.close()
        writer.close()

    print(f"Training finished in {(time.perf_counter() - t_start)/60:.1f} min. Best vs Heuristic: {best_vs_heur*100:.1f}%")


if __name__ == "__main__":
    main()
