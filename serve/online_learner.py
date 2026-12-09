from __future__ import annotations

import copy
import json
import os
import shutil
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

import sys

AI_DIR = Path(__file__).resolve().parents[1]
if str(AI_DIR / "py") not in sys.path:
    sys.path.insert(0, str(AI_DIR / "py"))

from model import ActorOnnxWrapper, InkTransformerNet


@dataclass
class LiveTransition:
    global_feats: np.ndarray   # [G]
    seat_ints: np.ndarray      # [8, Si]
    seat_floats: np.ndarray    # [8, Sf]
    hand_ints: np.ndarray      # [16, 4]
    event_ints: np.ndarray     # [48, 6]
    opt_ints: np.ndarray       # [32, 7]
    opt_floats: np.ndarray     # [32, 4]
    action_idx: int
    old_logp: float
    reward: float = 0.0
    ret: float = 0.0
    is_draft: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class RouteOnlineState:
    route_key: str
    base_ckpt: Path
    online_ckpt: Path
    onnx_path: Path
    vocab_path: Path
    active_trajs: dict[int, list[LiveTransition]] = field(default_factory=dict)
    last_snapshot: dict[int, dict[str, Any]] = field(default_factory=dict)
    last_seen_ts: float = 0.0
    last_round: int = 0
    replay: deque[LiveTransition] = field(default_factory=lambda: deque(maxlen=4096))
    pending_new: int = 0
    total_recorded: int = 0
    total_episodes: int = 0
    updates_applied: int = 0
    last_update_ts: float = 0.0
    last_kl: float = 0.0
    last_loss: float = 0.0
    last_mean_ret: float = 0.0
    last_error: str = ""
    # Lazy-loaded training nets
    net: InkTransformerNet | None = None
    ref_net: InkTransformerNet | None = None
    optimizer: torch.optim.Optimizer | None = None


def _compute_board_metrics(table: dict[str, Any], seat: int, route_key: str) -> dict[str, Any]:
    players = table.get("players") or []
    n = len(players)
    if not (0 <= seat < n):
        return {"round": int(table.get("round", 0)), "my_hp": 0, "my_hand": 0, "ally_hp": 0, "enemy_hp": 0, "alive": 0, "role": ""}
    me = players[seat]
    my_role = str(me.get("role") or "")
    my_hp = int(me.get("hp", 0))
    my_hand = int(me.get("handCount", len(me.get("hand") or [])))
    is_kg = route_key == "kingdoms"
    is_comp = route_key in ("duel1v1", "team2v2", "team3v3")
    ally_hp = 0.0
    enemy_hp = 0.0
    alive = 0
    lord_alive = False
    for i, p in enumerate(players):
        if p.get("alive"):
            alive += 1
        if i == seat:
            continue
        hp = float(max(0, int(p.get("hp", 0)))) if p.get("alive") else 0.0
        pr = str(p.get("role") or "")
        if pr == "主公" and p.get("alive"):
            lord_alive = True
        if is_comp:
            if pr and my_role and pr == my_role:
                ally_hp += hp
            else:
                enemy_hp += hp
        elif is_kg:
            if my_role and not my_role.startswith("野心家") and pr == my_role:
                ally_hp += hp
            elif pr:
                enemy_hp += hp
        else:
            if my_role in ("主公", "忠臣"):
                if pr in ("主公", "忠臣"):
                    ally_hp += hp
                elif pr in ("反贼", "内奸"):
                    enemy_hp += hp
                else:
                    enemy_hp += hp * 0.4
            elif my_role == "反贼":
                if pr == "反贼":
                    ally_hp += hp
                elif pr in ("主公", "忠臣"):
                    enemy_hp += hp
                else:
                    enemy_hp += hp * 0.3
            else:
                enemy_hp += hp * 0.5
    return {
        "round": int(table.get("round", 0)),
        "phase": str(table.get("phase", "")),
        "my_hp": my_hp,
        "my_alive": bool(me.get("alive", True)),
        "my_hand": my_hand,
        "ally_hp": float(ally_hp),
        "enemy_hp": float(enemy_hp),
        "alive": alive,
        "lord_alive": lord_alive,
        "role": my_role,
        "winner": table.get("winner"),
    }


def make_optimized_ort_session(onnx_path: Path) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])


class LiveOnlineLearner:
    """
    Zero-latency-impact continual learner for live Sanguosha games.
    - Records live decisions + dense HP/card/loop/correction outcomes per route.
    - Periodically runs safe KL-anchored clipped PPO micro-updates in a background thread.
    - Exports updated ONNX atomically and invokes `on_swap(route_key, new_session)`.
    """

    def __init__(
        self,
        on_swap: Callable[[str, ort.InferenceSession], None],
        min_new_steps: int = 32,
        idle_flush_sec: float = 45.0,
        lr: float = 1.5e-5,
        kl_coef: float = 0.30,
        max_kl_gate: float = 0.12,
    ):
        self.on_swap = on_swap
        self.min_new_steps = int(os.environ.get("INK_ONLINE_MIN_STEPS", str(min_new_steps)))
        self.idle_flush_sec = idle_flush_sec
        self.lr = lr
        self.kl_coef = kl_coef
        self.max_kl_gate = max_kl_gate
        self.enabled = os.environ.get("INK_ONLINE_ENABLED", "1") != "0"

        ckpt_root = AI_DIR / "checkpoints"

        def _pick_base(*rel_candidates: str) -> Path:
            for rel in rel_candidates:
                p = ckpt_root / rel
                if p.exists():
                    return p
            return ckpt_root / rel_candidates[0]

        self.routes: dict[str, RouteOnlineState] = {
            "standard": RouteOnlineState(
                route_key="standard",
                base_ckpt=_pick_base("v3_standard/ppo_best.pt", "v2/ppo_best.pt"),
                online_ckpt=ckpt_root / "v3_standard" / "online_latest.pt",
                onnx_path=ckpt_root / "ink_policy_standard.onnx",
                vocab_path=ckpt_root / "vocab.json",
            ),
            "identity": RouteOnlineState(
                route_key="identity",
                base_ckpt=_pick_base("v3_identity/ppo_best.pt", "v2/ppo_best.pt"),
                online_ckpt=ckpt_root / "v3_identity" / "online_latest.pt",
                onnx_path=ckpt_root / "ink_policy.onnx",
                vocab_path=ckpt_root / "vocab.json",
            ),
            "military8": RouteOnlineState(
                route_key="military8",
                base_ckpt=_pick_base("v3_military8/ppo_best.pt", "military8/ppo_best.pt"),
                online_ckpt=ckpt_root / "v3_military8" / "online_latest.pt",
                onnx_path=ckpt_root / "ink_policy_military8.onnx",
                vocab_path=ckpt_root / "vocab.json",
            ),
            "kingdoms": RouteOnlineState(
                route_key="kingdoms",
                base_ckpt=_pick_base("v3_kingdoms/ppo_best.pt", "kingdoms/ppo_best.pt"),
                online_ckpt=ckpt_root / "v3_kingdoms" / "online_latest.pt",
                onnx_path=ckpt_root / "ink_policy_kingdoms.onnx",
                vocab_path=ckpt_root / "vocab_kingdoms.json",
            ),
            "duel1v1": RouteOnlineState(
                route_key="duel1v1",
                base_ckpt=ckpt_root / "v3_duel1v1" / "ppo_best.pt",
                online_ckpt=ckpt_root / "v3_duel1v1" / "online_latest.pt",
                onnx_path=ckpt_root / "ink_policy_duel1v1.onnx",
                vocab_path=ckpt_root / "vocab_competitive.json",
            ),
            "team2v2": RouteOnlineState(
                route_key="team2v2",
                base_ckpt=ckpt_root / "v3_team2v2" / "ppo_best.pt",
                online_ckpt=ckpt_root / "v3_team2v2" / "online_latest.pt",
                onnx_path=ckpt_root / "ink_policy_team2v2.onnx",
                vocab_path=ckpt_root / "vocab_competitive.json",
            ),
            "team3v3": RouteOnlineState(
                route_key="team3v3",
                base_ckpt=ckpt_root / "v3_team3v3" / "ppo_best.pt",
                online_ckpt=ckpt_root / "v3_team3v3" / "online_latest.pt",
                onnx_path=ckpt_root / "ink_policy_team3v3.onnx",
                vocab_path=ckpt_root / "vocab_competitive.json",
            ),
        }
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._worker = threading.Thread(target=self._loop, name="online-learner", daemon=True)
        if self.enabled:
            self._worker.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def record_decision(
        self,
        route_key: str,
        seat: int,
        table: dict[str, Any],
        feed: dict[str, np.ndarray],
        action_idx: int,
        old_logp: float,
        choice_id: str,
        is_draft: bool = False,
        was_correction: bool = False,
    ) -> None:
        if not self.enabled or route_key not in self.routes:
            return
        metrics = _compute_board_metrics(table, seat, route_key)
        now = time.time()

        with self._lock:
            st = self.routes[route_key]
            cur_round = metrics["round"]
            # Detect new match boundary (round reset or returned to draft after playing)
            if st.last_round > 1 and (cur_round <= 1 or metrics["phase"] == "选将"):
                self._finalize_episode_locked(st)

            # Apply immediate dense step reward to this seat's previous decision
            prev_snap = st.last_snapshot.get(seat)
            traj = st.active_trajs.setdefault(seat, [])
            if traj and prev_snap is not None:
                prev_tr = traj[-1]
                if not prev_tr.is_draft:
                    d_my_hp = metrics["my_hp"] - prev_snap["my_hp"]
                    d_enemy_hp = prev_snap["enemy_hp"] - metrics["enemy_hp"]
                    d_ally_hp = prev_snap["ally_hp"] - metrics["ally_hp"]
                    d_hand = metrics["my_hand"] - prev_snap["my_hand"]
                    dense = 0.16 * d_enemy_hp - 0.16 * d_ally_hp + 0.08 * d_my_hp + 0.02 * d_hand
                    if was_correction:
                        dense -= 0.40
                    prev_tr.reward += float(np.clip(dense, -0.5, 0.5))

            tr = LiveTransition(
                global_feats=feed["global_feats"][0].copy(),
                seat_ints=feed["seat_ints"][0].copy(),
                seat_floats=feed["seat_floats"][0].copy(),
                hand_ints=feed["hand_ints"][0].copy(),
                event_ints=feed["event_ints"][0].copy(),
                opt_ints=feed["opt_ints"][0].copy(),
                opt_floats=feed["opt_floats"][0].copy(),
                action_idx=int(action_idx),
                old_logp=float(old_logp),
                reward=0.0,
                is_draft=is_draft,
                meta={"seat": seat, "round": cur_round, "choice": choice_id},
            )
            traj.append(tr)
            st.last_snapshot[seat] = metrics
            st.last_seen_ts = now
            st.last_round = max(st.last_round, cur_round)
            st.total_recorded += 1

            # Also stream completed chunks from long games so learning happens live mid-game too!
            if len(traj) >= 24:
                self._commit_prefix_locked(st, seat, keep_tail=4)

            if st.pending_new >= self.min_new_steps:
                self._wake.set()

    def record_loop_penalty(self, route_key: str, seat: int, penalty: float = -0.30) -> None:
        """Directly penalize a play-phase decision that led to a cancel/pass/done dead-end loop."""
        if not self.enabled or route_key not in self.routes:
            return
        with self._lock:
            st = self.routes[route_key]
            traj = st.active_trajs.get(seat)
            if traj and len(traj) >= 2:
                traj[-2].reward += penalty

    def _commit_prefix_locked(self, st: RouteOnlineState, seat: int, keep_tail: int = 4) -> None:
        traj = st.active_trajs.get(seat)
        if not traj or len(traj) <= keep_tail:
            return
        chunk = traj[:-keep_tail]
        st.active_trajs[seat] = traj[-keep_tail:]
        g = 0.0
        for tr in reversed(chunk):
            g = tr.reward + 0.96 * g
            tr.ret = g
        for tr in chunk:
            if not tr.is_draft:
                st.replay.append(tr)
                st.pending_new += 1

    def _finalize_episode_locked(self, st: RouteOnlineState) -> None:
        any_committed = False
        for seat, traj in list(st.active_trajs.items()):
            if not traj:
                continue
            snap = st.last_snapshot.get(seat) or {}
            # Estimate terminal reward from final board state
            term = 0.0
            winner = snap.get("winner")
            role = str(snap.get("role") or "")
            if winner and winner != "和局":
                if st.route_key == "kingdoms":
                    term = 1.0 if role == winner else -1.0
                elif st.route_key in ("duel1v1", "team2v2", "team3v3"):
                    win_side = str(winner).removesuffix("胜利")
                    term = 1.0 if role == win_side else -1.0
                else:
                    if role in ("主公", "忠臣"):
                        term = 1.0 if winner == "主公与忠臣" else -1.0
                    elif role == "反贼":
                        term = 1.0 if winner == "反贼" else -1.0
                    elif role == "内奸":
                        term = 1.5 if winner == "内奸" else -1.0
            else:
                if not snap.get("my_alive", True):
                    term = -0.6
                elif snap.get("enemy_hp", 1) <= 1 and snap.get("my_hp", 0) >= 2:
                    term = 0.6
            traj[-1].reward += term
            g = 0.0
            for tr in reversed(traj):
                g = tr.reward + 0.96 * g
                tr.ret = g
            for tr in traj:
                if not tr.is_draft:
                    st.replay.append(tr)
                    st.pending_new += 1
                    any_committed = True
        st.active_trajs.clear()
        st.last_snapshot.clear()
        st.last_round = 0
        if any_committed:
            st.total_episodes += 1

    def force_flush_and_update(self, route_key: str) -> dict[str, Any]:
        """Finalize active trajectories for `route_key` and run an immediate online update if data exists."""
        if route_key not in self.routes:
            return {"ok": False, "reason": f"unknown route {route_key}"}
        with self._lock:
            st = self.routes[route_key]
            self._finalize_episode_locked(st)
        return self._run_update(route_key)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            out: dict[str, Any] = {"enabled": self.enabled, "min_new_steps": self.min_new_steps, "routes": {}}
            for k, st in self.routes.items():
                out["routes"][k] = {
                    "base_ckpt_exists": st.base_ckpt.exists(),
                    "active_steps": sum(len(t) for t in st.active_trajs.values()),
                    "replay_size": len(st.replay),
                    "pending_new": st.pending_new,
                    "total_recorded": st.total_recorded,
                    "total_episodes": st.total_episodes,
                    "updates_applied": st.updates_applied,
                    "last_kl": round(st.last_kl, 5),
                    "last_loss": round(st.last_loss, 5),
                    "last_mean_ret": round(st.last_mean_ret, 4),
                    "last_update_age_s": round(time.time() - st.last_update_ts, 1) if st.last_update_ts else None,
                    "last_error": st.last_error,
                }
            return out

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(timeout=4.0)
            self._wake.clear()
            now = time.time()
            due_routes: list[str] = []
            with self._lock:
                for k, st in self.routes.items():
                    if st.active_trajs and st.last_seen_ts > 0 and (now - st.last_seen_ts) >= self.idle_flush_sec:
                        self._finalize_episode_locked(st)
                    if st.pending_new >= self.min_new_steps:
                        due_routes.append(k)
            for k in due_routes:
                self._run_update(k)

    def _ensure_nets(self, st: RouteOnlineState, device: torch.device) -> bool:
        if st.net is not None and st.ref_net is not None:
            return True
        if not st.base_ckpt.exists():
            st.last_error = f"base ckpt not found: {st.base_ckpt}"
            return False
        base_state = torch.load(st.base_ckpt, map_location=device, weights_only=False)
        vocab = base_state["vocab"]
        arch = dict(base_state.get("arch", {"d_model": 256, "nhead": 8, "num_layers": 4}))
        arch.setdefault("cand_attn", False)

        ref_net = InkTransformerNet(vocab, **arch).to(device)
        ref_net.load_state_dict(base_state["model"])
        ref_net.eval()
        for p in ref_net.parameters():
            p.requires_grad_(False)

        net = InkTransformerNet(vocab, **arch).to(device)
        if st.online_ckpt.exists():
            try:
                on_state = torch.load(st.online_ckpt, map_location=device, weights_only=False)
                if on_state.get("vocab") == vocab:
                    net.load_state_dict(on_state["model"])
                else:
                    net.load_state_dict(base_state["model"])
            except Exception:
                net.load_state_dict(base_state["model"])
        else:
            net.load_state_dict(base_state["model"])

        st.ref_net = ref_net
        st.net = net
        st.optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
        return True

    def _run_update(self, route_key: str) -> dict[str, Any]:
        st = self.routes[route_key]
        with self._lock:
            if len(st.replay) < 8:
                return {"ok": False, "reason": "insufficient_samples", "replay": len(st.replay)}
            # Mix newest live transitions + random replay samples (anti-forgetting)
            replay_list = list(st.replay)
            n_recent = min(len(replay_list), max(self.min_new_steps, st.pending_new, 32))
            recent = replay_list[-n_recent:]
            older = replay_list[:-n_recent]
            if older:
                rng = np.random.default_rng()
                k_old = min(len(older), 64)
                idx_old = rng.choice(len(older), size=k_old, replace=False)
                batch = recent + [older[int(i)] for i in idx_old]
            else:
                batch = recent
            st.pending_new = 0

        try:
            t0 = time.perf_counter()
            dev_pref = os.environ.get("INK_ONLINE_DEVICE", "auto").lower()
            if dev_pref == "cpu":
                device = torch.device("cpu")
            else:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            if not self._ensure_nets(st, device):
                return {"ok": False, "reason": st.last_error}
            assert st.net is not None and st.ref_net is not None and st.optimizer is not None

            gf = torch.from_numpy(np.stack([t.global_feats for t in batch])).to(device)
            si = torch.from_numpy(np.stack([t.seat_ints for t in batch])).long().to(device)
            sf = torch.from_numpy(np.stack([t.seat_floats for t in batch])).to(device)
            hi = torch.from_numpy(np.stack([t.hand_ints for t in batch])).long().to(device)
            ei = torch.from_numpy(np.stack([t.event_ints for t in batch])).long().to(device)
            oi = torch.from_numpy(np.stack([t.opt_ints for t in batch])).long().to(device)
            of = torch.from_numpy(np.stack([t.opt_floats for t in batch])).to(device)
            acts = torch.tensor([t.action_idx for t in batch], dtype=torch.long, device=device)
            old_lp = torch.tensor([t.old_logp for t in batch], dtype=torch.float32, device=device)
            rets = torch.tensor([t.ret for t in batch], dtype=torch.float32, device=device)

            # Standardized returns as advantage signal (clipped for safety)
            adv = rets - rets.mean()
            adv = (adv / (adv.std() + 1e-6)).clamp(-2.5, 2.5)

            with torch.no_grad():
                ref_logits, _, _, _ = st.ref_net.encode_actor(gf, si, sf, hi, ei, oi, of)
                ref_log_probs = F.log_softmax(ref_logits, dim=-1)
                ref_probs = ref_log_probs.exp()

            # Snapshot weights before micro-update in case safety gate rejects
            backup_sd = copy.deepcopy(st.net.state_dict())
            st.net.train()
            last_loss = 0.0
            last_kl = 0.0

            for _ in range(2):
                logits, _, _, _ = st.net.encode_actor(gf, si, sf, hi, ei, oi, of)
                log_probs = F.log_softmax(logits, dim=-1)
                new_lp = log_probs.gather(1, acts.unsqueeze(1)).squeeze(1)
                ratio = (new_lp - old_lp).clamp(-4.0, 4.0).exp()
                surr1 = ratio * adv
                surr2 = ratio.clamp(0.88, 1.12) * adv
                pg_loss = -torch.min(surr1, surr2).mean()

                # KL(pi_new || pi_ref) on valid options prevents catastrophic forgetting!
                probs = log_probs.exp()
                kl = (probs * (log_probs - ref_log_probs)).sum(dim=-1).clamp_min(0.0).mean()
                loss = pg_loss + self.kl_coef * kl

                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite online loss")

                st.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(st.net.parameters(), 0.5)
                st.optimizer.step()
                last_loss = float(loss.item())
                last_kl = float(kl.item())

            if last_kl > self.max_kl_gate:
                st.net.load_state_dict(backup_sd)
                st.last_error = f"kl_gate_rejected:{last_kl:.4f}"
                print(f"[OnlineLearn:{route_key}] Rejected update (KL={last_kl:.4f} > {self.max_kl_gate})", flush=True)
                return {"ok": False, "reason": st.last_error}

            # Export updated ONNX atomically on CPU copy & verify before hot-swap
            cpu_net = copy.deepcopy(st.net).cpu().eval()
            wrapper = ActorOnnxWrapper(cpu_net).eval()
            v = cpu_net.vocab
            dummy = (
                torch.zeros(1, v["globalDim"]),
                torch.zeros(1, v["maxSeats"], v["seatIntDim"], dtype=torch.long),
                torch.ones(1, v["maxSeats"], v["seatFloatDim"]),
                torch.zeros(1, v["maxHand"], v["handIntDim"], dtype=torch.long),
                torch.zeros(1, v["maxEvents"], v["eventIntDim"], dtype=torch.long),
                torch.zeros(1, v["maxOptions"], v["optIntDim"], dtype=torch.long),
                torch.ones(1, v["maxOptions"], v["optFloatDim"]),
            )
            tmp_onnx = st.onnx_path.with_suffix(".online.tmp.onnx")
            torch.onnx.export(
                wrapper,
                dummy,
                str(tmp_onnx),
                input_names=["global_feats", "seat_ints", "seat_floats", "hand_ints", "event_ints", "opt_ints", "opt_floats"],
                output_names=["logits", "role_probs"],
                dynamic_axes={
                    name: {0: "batch"}
                    for name in [
                        "global_feats", "seat_ints", "seat_floats", "hand_ints",
                        "event_ints", "opt_ints", "opt_floats", "logits", "role_probs",
                    ]
                },
                opset_version=17,
                dynamo=False,
            )
            new_sess = make_optimized_ort_session(tmp_onnx)
            # Sanity check ONNX output is finite
            test_out, _ = new_sess.run(None, {
                "global_feats": dummy[0].numpy(),
                "seat_ints": dummy[1].numpy(),
                "seat_floats": dummy[2].numpy(),
                "hand_ints": dummy[3].numpy(),
                "event_ints": dummy[4].numpy(),
                "opt_ints": dummy[5].numpy(),
                "opt_floats": dummy[6].numpy(),
            })
            if not np.all(np.isfinite(test_out)):
                raise RuntimeError("non-finite ONNX logits")

            # Backup base ONNX once, then atomically replace live ONNX file & swap in-memory session
            base_backup = st.onnx_path.with_suffix(".base.onnx")
            if st.onnx_path.exists() and not base_backup.exists():
                shutil.copy2(st.onnx_path, base_backup)
            os.replace(tmp_onnx, st.onnx_path)
            self.on_swap(route_key, new_sess)

            # Save online checkpoint
            st.online_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model": cpu_net.state_dict(),
                    "vocab": v,
                    "arch": cpu_net.arch,
                    "stage": "online_ppo",
                    "updates_applied": st.updates_applied + 1,
                },
                st.online_ckpt,
            )

            dt = time.perf_counter() - t0
            with self._lock:
                st.updates_applied += 1
                st.last_update_ts = time.time()
                st.last_kl = last_kl
                st.last_loss = last_loss
                st.last_mean_ret = float(rets.mean().item())
                st.last_error = ""
            print(
                f"[OnlineLearn:{route_key}] Update #{st.updates_applied} applied ({len(batch)} steps, "
                f"loss={last_loss:.4f}, kl={last_kl:.5f}, ret={st.last_mean_ret:+.3f}, {dt:.2f}s) -> ONNX hot-swapped!",
                flush=True,
            )
            return {
                "ok": True,
                "route": route_key,
                "updates_applied": st.updates_applied,
                "batch_size": len(batch),
                "kl": round(last_kl, 5),
                "loss": round(last_loss, 5),
                "elapsed_s": round(dt, 2),
            }
        except Exception as exc:
            st.last_error = repr(exc)
            print(f"[OnlineLearn:{route_key}] Error: {exc!r}", flush=True)
            return {"ok": False, "reason": repr(exc)}
