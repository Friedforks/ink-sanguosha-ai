from __future__ import annotations

import argparse
import copy
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from env_client import VectorSimPool
from eval_arena import evaluate_checkpoint, evaluate_v4_vs_v3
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
        "pair_floats",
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
        self.pair_floats: list[np.ndarray] = []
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
        self.pair_floats.append(obs_slice["pair_floats"])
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


def load_shape_matched_backbone(net: InkTransformerNet, ckpt_path: Path, device: torch.device) -> int:
    src = torch.load(ckpt_path, map_location=device, weights_only=False)
    src_sd = src["model"]
    cur_sd = net.state_dict()
    loaded = 0
    for k, v in src_sd.items():
        if k in cur_sd and cur_sd[k].shape == v.shape and cur_sd[k].dtype == v.dtype:
            cur_sd[k] = v.to(device)
            loaded += 1
    net.load_state_dict(cur_sd)
    return loaded


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-from", type=Path, default=None, help="Optional BC/PPO checkpoint to warm-start from")
    parser.add_argument("--init-backbone", type=Path, default=None, help="Optional cross-mode checkpoint for backbone transfer")
    parser.add_argument("--resume", action="store_true", help="Resume from save_dir/ppo_latest.pt if present")
    parser.add_argument("--save-dir", type=Path, default=Path("ink-sanguosha-ai/checkpoints"))
    parser.add_argument("--log-dir", type=Path, default=Path("ink-sanguosha-ai/runs/ppo_v4"))
    parser.add_argument("--players", type=int, default=5)
    parser.add_argument("--ruleset", type=str, default="standard")
    parser.add_argument("--mode", type=str, default="identity")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--envs-per-worker", type=int, default=24)
    parser.add_argument("--updates", type=int, default=400)
    parser.add_argument("--batch-transitions", type=int, default=32768)
    parser.add_argument("--minibatch-size", type=int, default=1024)
    parser.add_argument("--ppo-epochs", type=int, default=3)
    parser.add_argument("--critic-warmup", type=int, default=4)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-eps", type=float, default=0.15)
    parser.add_argument("--ent-start", type=float, default=0.003)
    parser.add_argument("--ent-end", type=float, default=0.002)
    parser.add_argument("--belief-coef", type=float, default=0.45)
    parser.add_argument("--value-coef", type=float, default=0.65)
    parser.add_argument("--anchor-kl-coef", type=float, default=0.015, help="KL penalty weight toward moving best-snapshot reference policy")
    parser.add_argument("--shaping-start", type=float, default=0.20)
    parser.add_argument("--shaping-anneal-updates", type=int, default=40)
    parser.add_argument("--v3-onnx", type=Path, default=None, help="Optional archived v3 ONNX for joint best checkpoint selection")
    parser.add_argument("--no-paired-deals", action="store_true")
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-games", type=int, default=400)
    parser.add_argument("--league-snapshot-every", type=int, default=25)
    parser.add_argument("--max-league-size", type=int, default=12)
    parser.add_argument("--balanced-hero-ratio", type=float, default=0.70)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    args.save_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(args.log_dir))
    rng = np.random.default_rng(2026)

    # Permanent 45% Self-Play / 25% PFSP / 30% Heuristic anchor pool split
    heur_workers = max(1, round(args.workers * 0.30))
    league_workers = max(1, round(args.workers * 0.25))
    sp_workers = max(1, args.workers - heur_workers - league_workers)
    use_paired = not args.no_paired_deals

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
        paired_deals=False,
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
        paired_deals=use_paired,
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
        paired_deals=use_paired,
    )

    vocab = sp_pool.vocab
    arch = {"d_model": 256, "nhead": 8, "num_layers": 6, "ffn_mult": 4, "cand_attn": True, "critic_dim": 384}
    resume_ckpt = args.save_dir / "ppo_latest.pt"
    ckpt = None
    start_update = 1
    best_score = -1.0

    if args.resume and resume_ckpt.exists():
        ckpt = torch.load(resume_ckpt, map_location=device, weights_only=False)
        arch = dict(ckpt.get("arch", arch))
    elif args.init_from and args.init_from.exists():
        ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        arch = dict(ckpt.get("arch", arch))

    net = InkTransformerNet(vocab, **arch).to(device)
    if ckpt is not None:
        net.load_state_dict(ckpt["model"])
        if args.resume and "update" in ckpt and ckpt.get("stage") == "ppo_pfsp":
            start_update = int(ckpt["update"]) + 1
            best_score = float(ckpt.get("best_score", ckpt.get("vs_heuristic", -1.0)))
            print(f"Resumed from {resume_ckpt} @ update {start_update} (best_score={best_score*100:.1f}%)", flush=True)
        else:
            print(
                f"Warm-started from {args.init_from} (stage={ckpt.get('stage')}, arch={arch}, params={sum(p.numel() for p in net.parameters()):,})",
                flush=True,
            )
    elif args.init_backbone and args.init_backbone.exists():
        n_loaded = load_shape_matched_backbone(net, args.init_backbone, device)
        print(f"Backbone transferred {n_loaded} matching tensors from {args.init_backbone}", flush=True)

    ref_net: InkTransformerNet | None = None
    if args.anchor_kl_coef > 0:
        if args.init_from and args.init_from.exists():
            ref_ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
            ref_arch = dict(ref_ckpt.get("arch", arch))
            ref_net = InkTransformerNet(vocab, **ref_arch).to(device).eval()
            ref_net.load_state_dict(ref_ckpt["model"])
        else:
            ref_net = copy.deepcopy(net).eval()
        for p in ref_net.parameters():
            p.requires_grad_(False)

    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.updates, eta_min=args.lr * 0.15)
    if args.resume and ckpt is not None and "optimizer" in ckpt:
        try:
            optimizer.load_state_dict(ckpt["optimizer"])
            if "scheduler" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler"])
        except Exception:
            pass

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    league_archive: list[LeagueMember] = [
        LeagueMember(name="init", model=copy.deepcopy(net).eval())
    ]

    pools = [("sp", sp_pool), ("league", league_sim), ("mix", mix_pool)]
    active_trajs: dict[tuple[str, int, int], SeatTrajectory] = {}

    total_env_steps = 0
    total_episodes = int(ckpt.get("total_episodes", 0)) if (args.resume and ckpt is not None) else 0
    t_start = time.perf_counter()

    try:
        for update in range(start_update, args.updates + 1):
            t_upd = time.perf_counter()
            frac = min(1.0, (update - 1) / max(1, args.updates - 1))
            ent_coef = args.ent_start + (args.ent_end - args.ent_start) * frac
            shaping_w = max(0.0, args.shaping_start * (1.0 - (update - 1) / max(1, args.shaping_anneal_updates)))
            sp_pool.set_config(shaping_weight=shaping_w)
            league_sim.set_config(shaping_weight=shaping_w)
            mix_pool.set_config(shaping_weight=shaping_w)

            active_opp = sample_pfsp(league_archive, rng)

            batch_gf: list[np.ndarray] = []
            batch_si: list[np.ndarray] = []
            batch_sf: list[np.ndarray] = []
            batch_hi: list[np.ndarray] = []
            batch_ei: list[np.ndarray] = []
            batch_oi: list[np.ndarray] = []
            batch_of: list[np.ndarray] = []
            batch_pf: list[np.ndarray] = []
            batch_tr: list[np.ndarray] = []
            batch_om: list[np.ndarray] = []
            batch_act: list[int] = []
            batch_logp: list[float] = []
            batch_adv: list[np.ndarray] = []
            batch_ret: list[np.ndarray] = []
            batch_ep_meta: list[tuple[str, int, int]] = []
            batch_ep_rew: list[float] = []
            batch_ep_slices: list[tuple[int, int]] = []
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
                        p_f = torch.from_numpy(obs["pair_floats"]).to(device)
                        omni = torch.from_numpy(obs["omni_seat_floats"]).to(device)

                        lrn_idx = np.flatnonzero(is_lrn)
                        if len(lrn_idx) > 0:
                            idx_t = torch.from_numpy(lrn_idx).to(device)
                            out = net(
                                g_f[idx_t], s_i[idx_t], s_f[idx_t], h_i[idx_t],
                                e_i[idx_t], o_i[idx_t], o_f[idx_t], omni[idx_t],
                                pair_floats=p_f[idx_t],
                            )
                            dist = torch.distributions.Categorical(logits=out["logits"])
                            a_l = dist.sample()
                            acts_np[lrn_idx] = a_l.cpu().numpy()
                            logps_np[lrn_idx] = dist.log_prob(a_l).cpu().numpy()
                            vals_np[lrn_idx] = out["value"].cpu().numpy()

                        opp_idx = np.flatnonzero(~is_lrn)
                        if len(opp_idx) > 0:
                            idx_t = torch.from_numpy(opp_idx).to(device)
                            opp_logits, _, _, _, _ = active_opp.model.encode_actor(
                                g_f[idx_t], s_i[idx_t], s_f[idx_t], h_i[idx_t],
                                e_i[idx_t], o_i[idx_t], o_f[idx_t], pair_floats=p_f[idx_t],
                            )
                            opp_dist = torch.distributions.Categorical(logits=opp_logits)
                            acts_np[opp_idx] = opp_dist.sample().cpu().numpy()

                    seats_np = obs["seats"]
                    num_opts_np = obs["num_options"]

                    _, shaping_r, completed = pool.step(acts_np)
                    total_env_steps += B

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
                                    "pair_floats": obs["pair_floats"][i].copy(),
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

                    for ep in completed:
                        env_id = ep["globalEnvId"]
                        total_episodes += 1
                        ep_rounds.append(ep["rounds"])
                        dseed = int(ep.get("dealSeed", 0))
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
                            term_r = float(ep["rewards"][s])
                            traj.rewards[-1] += term_r
                            adv, ret = compute_gae(traj.rewards, traj.values, args.gamma, args.gae_lambda)
                            s0_tr = len(batch_act)
                            batch_gf.extend(traj.global_feats)
                            batch_si.extend(traj.seat_ints)
                            batch_sf.extend(traj.seat_floats)
                            batch_hi.extend(traj.hand_ints)
                            batch_ei.extend(traj.event_ints)
                            batch_oi.extend(traj.opt_ints)
                            batch_of.extend(traj.opt_floats)
                            batch_pf.extend(traj.pair_floats)
                            batch_tr.extend(traj.true_roles)
                            batch_om.extend(traj.omni_seat_floats)
                            batch_act.extend(traj.actions)
                            batch_logp.extend(traj.log_probs)
                            batch_adv.append(adv)
                            batch_ret.append(ret)
                            s1_tr = len(batch_act)
                            batch_ep_meta.append((tag, dseed, env_id))
                            batch_ep_rew.append(term_r)
                            batch_ep_slices.append((s0_tr, s1_tr))
                            collected += len(traj)

            # Paired-deal centering across DISTINCT matched env_ids sharing (tag, dealSeed)
            adv_cat = np.concatenate(batch_adv)
            if use_paired and batch_ep_meta:
                ep_env_rew: dict[tuple[str, int], dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
                for (tg, ds, eid), rw in zip(batch_ep_meta, batch_ep_rew):
                    if tg in ("league", "mix") and ds > 0:
                        ep_env_rew[(tg, ds)][eid].append(rw)
                seed_mean: dict[tuple[str, int], float] = {}
                for k_ds, by_env in ep_env_rew.items():
                    if len(by_env) >= 2:
                        env_avgs = [float(np.mean(v)) for v in by_env.values()]
                        seed_mean[k_ds] = float(np.mean(env_avgs))
                for (tg, ds, _eid), (s0_tr, s1_tr) in zip(batch_ep_meta, batch_ep_slices):
                    m = seed_mean.get((tg, ds))
                    if m is not None:
                        adv_cat[s0_tr:s1_tr] -= 0.35 * m

            N = len(batch_act)
            t_gf = torch.from_numpy(np.stack(batch_gf)).to(device)
            t_si = torch.from_numpy(np.stack(batch_si)).to(device)
            t_sf = torch.from_numpy(np.stack(batch_sf)).to(device)
            t_hi = torch.from_numpy(np.stack(batch_hi)).to(device)
            t_ei = torch.from_numpy(np.stack(batch_ei)).to(device)
            t_oi = torch.from_numpy(np.stack(batch_oi)).to(device)
            t_of = torch.from_numpy(np.stack(batch_of)).to(device)
            t_pf = torch.from_numpy(np.stack(batch_pf)).to(device)
            t_tr = torch.from_numpy(np.stack(batch_tr)).to(device)
            t_om = torch.from_numpy(np.stack(batch_om)).to(device)
            t_act = torch.tensor(batch_act, dtype=torch.long, device=device)
            t_old_logp = torch.tensor(batch_logp, dtype=torch.float32, device=device)
            t_adv = torch.from_numpy(adv_cat).to(device)
            t_ret = torch.from_numpy(np.concatenate(batch_ret)).to(device)
            t_adv = (t_adv - t_adv.mean()) / (t_adv.std() + 1e-8)

            in_warmup = update <= args.critic_warmup
            net.train()
            pg_losses, v_losses, bel_losses, kl_losses, entropies, hid_accs = [], [], [], [], [], []

            for _ in range(args.ppo_epochs):
                perm = torch.randperm(N, device=device)
                for start in range(0, N, args.minibatch_size):
                    mb = perm[start : start + args.minibatch_size]
                    if len(mb) < 32:
                        continue
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                        out = net(
                            t_gf[mb], t_si[mb], t_sf[mb], t_hi[mb], t_ei[mb], t_oi[mb], t_of[mb], t_om[mb],
                            pair_floats=t_pf[mb],
                        )
                        dist = torch.distributions.Categorical(logits=out["logits"])
                        new_logp = dist.log_prob(t_act[mb])
                        entropy = dist.entropy().mean()

                        ratio = torch.exp(new_logp - t_old_logp[mb])
                        adv_mb = t_adv[mb]
                        surr1 = ratio * adv_mb
                        surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_mb
                        pg_loss = -torch.min(surr1, surr2).mean()
                        v_loss = (
                            F.mse_loss(out["value"], t_ret[mb])
                            + 0.5 * F.mse_loss(out["v_pub"], t_ret[mb])
                            + 0.5 * F.mse_loss(out["v_pub"], out["value"].detach())
                        )
                        if args.belief_coef > 0:
                            tr_targets = t_tr[mb]
                            if args.mode == "kingdoms":
                                tr_targets = torch.where(
                                    (t_gf[mb, 8] > 0.01).unsqueeze(-1), tr_targets, -1
                                )
                            bel_loss = F.cross_entropy(
                                out["role_logits"].reshape(-1, 4), tr_targets.reshape(-1), ignore_index=-1
                            )
                        else:
                            bel_loss = torch.zeros((), device=device)
                        anchor_kl = torch.zeros((), device=device)
                        if ref_net is not None and not in_warmup:
                            with torch.no_grad():
                                ref_logits, _, _, _, _ = ref_net.encode_actor(
                                    t_gf[mb], t_si[mb], t_sf[mb], t_hi[mb], t_ei[mb], t_oi[mb], t_of[mb], pair_floats=t_pf[mb]
                                )
                            valid_m = t_of[mb, :, 0] > 0.5
                            if valid_m.any():
                                cur_l = out["logits"].float().masked_fill(~valid_m, -1e4)
                                ref_l = ref_logits.float().masked_fill(~valid_m, -1e4)
                                p_cur = F.softmax(cur_l, dim=-1)
                                log_p_cur = F.log_softmax(cur_l, dim=-1)
                                log_p_ref = F.log_softmax(ref_l, dim=-1)
                                anchor_kl = ((p_cur * (log_p_cur - log_p_ref)) * valid_m.float()).sum(dim=-1).clamp_min(0.0).mean()
                        if in_warmup:
                            loss = args.value_coef * v_loss + args.belief_coef * bel_loss
                        else:
                            loss = (
                                pg_loss
                                + args.value_coef * v_loss
                                + args.belief_coef * bel_loss
                                + args.anchor_kl_coef * anchor_kl
                                - ent_coef * entropy
                            )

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
                    kl_losses.append(float(anchor_kl.item()))
                    entropies.append(float(entropy.item()))
                    with torch.no_grad():
                        hm = (t_tr[mb] >= 0) & (t_si[mb, :, 2] == 0)
                        if hm.any():
                            hid_accs.append(float((out["role_logits"].argmax(-1)[hm] == t_tr[mb][hm]).float().mean().item()))

            scheduler.step()

            dt = time.perf_counter() - t_upd
            sps = N / max(1e-6, dt)
            avg_pg = float(np.mean(pg_losses)) if pg_losses else 0.0
            avg_v = float(np.mean(v_losses)) if v_losses else 0.0
            avg_bel = float(np.mean(bel_losses)) if bel_losses else 0.0
            avg_kl = float(np.mean(kl_losses)) if kl_losses else 0.0
            avg_ent = float(np.mean(entropies)) if entropies else 0.0
            avg_hid = float(np.mean(hid_accs)) if hid_accs else 0.0
            avg_rd = float(np.mean(ep_rounds)) if ep_rounds else 0.0

            writer.add_scalar("train/pg_loss", avg_pg, update)
            writer.add_scalar("train/v_loss", avg_v, update)
            writer.add_scalar("train/belief_loss", avg_bel, update)
            writer.add_scalar("train/anchor_kl", avg_kl, update)
            writer.add_scalar("train/entropy", avg_ent, update)
            writer.add_scalar("train/hidden_role_acc", avg_hid, update)
            writer.add_scalar("perf/transitions_per_sec", sps, update)

            if update == 1 or update % 10 == 0:
                print(
                    f"Upd {update:03d}/{args.updates} | N={N} ({sps:.0f} tr/s) | eps={total_episodes} rd={avg_rd:.1f} | "
                    f"opp={active_opp.name}({active_opp.learner_winrate*100:.0f}%) | "
                    f"pg={avg_pg:.4f} v={avg_v:.4f} bel={avg_bel:.3f} kl={avg_kl:.4f} hid={avg_hid*100:.1f}% ent={avg_ent:.3f} shp={shaping_w:.2f}",
                    flush=True,
                )

            if update % args.league_snapshot_every == 0:
                snap = LeagueMember(name=f"u{update}", model=copy.deepcopy(net).eval())
                if len(league_archive) < args.max_league_size:
                    league_archive.append(snap)
                else:
                    easiest = 1 + int(np.argmax([m.learner_winrate for m in league_archive[1:]]))
                    league_archive[easiest] = snap

            # Periodic resume checkpoint every 25 updates
            if update % 25 == 0:
                torch.save(
                    {
                        "model": net.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "vocab": vocab,
                        "arch": net.arch,
                        "stage": "ppo_pfsp",
                        "update": update,
                        "total_episodes": total_episodes,
                        "vs_heuristic": best_score,
                        "best_score": best_score,
                    },
                    resume_ckpt,
                )

            if update % args.eval_every == 0 or update == args.updates:
                ev_heur = evaluate_checkpoint(
                    net, device, opponent="heuristic", num_games=args.eval_games,
                    num_players=args.players, ruleset=args.ruleset, mode=args.mode, seed_base=900_000,
                )
                ev_rand = evaluate_checkpoint(
                    net, device, opponent="random", num_games=min(150, args.eval_games),
                    num_players=args.players, ruleset=args.ruleset, mode=args.mode, seed_base=800_000,
                )
                wr_h = ev_heur["win_rate"] or 0.0
                wr_r = ev_rand["win_rate"] or 0.0
                wr_v3 = None
                if args.v3_onnx and args.v3_onnx.exists():
                    ev_v3 = evaluate_v4_vs_v3(
                        net, args.v3_onnx, device, num_games=min(160, args.eval_games),
                        num_players=args.players, ruleset=args.ruleset, mode=args.mode, seed_base=950_000,
                    )
                    wr_v3 = float(ev_v3["win_rate"])
                    joint_score = 0.5 * wr_h + 0.5 * wr_v3
                    writer.add_scalar("eval/winrate_vs_v3", wr_v3, update)
                else:
                    joint_score = wr_h
                writer.add_scalar("eval/winrate_vs_heuristic", wr_h, update)
                writer.add_scalar("eval/winrate_vs_random", wr_r, update)
                writer.add_scalar("eval/hidden_role_acc", ev_heur["hidden_role_acc"], update)
                writer.add_scalar("eval/joint_score", joint_score, update)
                v3_str = f" | v4.1_vs_v3={wr_v3*100:.1f}%" if wr_v3 is not None else ""
                print(
                    f"==> EVAL @ Upd {update:03d} | vs_Heuristic={wr_h*100:.1f}% {ev_heur['by_role']}{v3_str} | "
                    f"vs_Random={wr_r*100:.1f}% | hiddenRoleAcc={ev_heur['hidden_role_acc']*100:.1f}% | draw={ev_heur['draw_rate']*100:.1f}% | score={joint_score*100:.1f}%",
                    flush=True,
                )

                ckpt_payload = {
                    "model": net.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "vocab": vocab,
                    "arch": net.arch,
                    "stage": "ppo_pfsp",
                    "update": update,
                    "total_episodes": total_episodes,
                    "vs_heuristic": wr_h,
                    "vs_v3": wr_v3,
                    "vs_random": wr_r,
                    "best_score": max(best_score, joint_score),
                    "hidden_role_acc": ev_heur["hidden_role_acc"],
                    "by_role": ev_heur["by_role"],
                }
                torch.save(ckpt_payload, resume_ckpt)
                if joint_score >= best_score:
                    best_score = joint_score
                    ckpt_payload["best_score"] = best_score
                    torch.save(ckpt_payload, args.save_dir / "ppo_best.pt")
                    if ref_net is not None:
                        ref_net.load_state_dict({k: v.detach().clone() for k, v in net.state_dict().items()})
                    print(f"    [NEW BEST] Saved ppo_best.pt (score={joint_score*100:.1f}%, vs_Heur={wr_h*100:.1f}%) + updated KL anchor", flush=True)

    finally:
        sp_pool.close()
        league_sim.close()
        mix_pool.close()
        writer.close()

    print(f"Training finished in {(time.perf_counter() - t_start)/60:.1f} min. Best score: {best_score*100:.1f}%")


if __name__ == "__main__":
    main()
