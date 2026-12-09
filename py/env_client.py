from __future__ import annotations

import json
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AI_DIR = Path(__file__).resolve().parents[1]
TSX_LOADER = ROOT / "ink-sanguosha" / "node_modules" / "tsx" / "dist" / "loader.mjs"
SIM_WORKER = AI_DIR / "ts" / "sim-worker.ts"


def _read_exact(stream, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining > 0:
        part = stream.read(remaining)
        if not part:
            raise RuntimeError("sim-worker pipe closed unexpectedly")
        chunks.append(part)
        remaining -= len(part)
    return b"".join(chunks) if len(chunks) > 1 else chunks[0]


class _WorkerProc:
    def __init__(self, worker_id: int):
        self.worker_id = worker_id
        self.proc = subprocess.Popen(
            ["node", "--import", TSX_LOADER.as_uri(), str(SIM_WORKER)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
            cwd=str(ROOT),
        )

    def send_json(self, payload: dict[str, Any]) -> tuple[dict[str, Any], bytes]:
        assert self.proc.stdin and self.proc.stdout
        raw = json.dumps(payload).encode("utf-8")
        self.proc.stdin.write(struct.pack("<BI", 1, len(raw)) + raw)
        self.proc.stdin.flush()
        return self._read_frame()

    def send_step(self, actions_i32: np.ndarray) -> tuple[dict[str, Any], bytes]:
        assert self.proc.stdin and self.proc.stdout
        raw = actions_i32.tobytes()
        self.proc.stdin.write(struct.pack("<BI", 2, len(raw)) + raw)
        self.proc.stdin.flush()
        return self._read_frame()

    def _read_frame(self) -> tuple[dict[str, Any], bytes]:
        assert self.proc.stdout
        hdr = _read_exact(self.proc.stdout, 8)
        meta_len, bin_len = struct.unpack("<II", hdr)
        meta = json.loads(_read_exact(self.proc.stdout, meta_len).decode("utf-8"))
        bin_data = _read_exact(self.proc.stdout, bin_len) if bin_len > 0 else b""
        return meta, bin_data

    def close(self) -> None:
        try:
            if self.proc.stdin:
                raw = json.dumps({"cmd": "close"}).encode("utf-8")
                self.proc.stdin.write(struct.pack("<BI", 1, len(raw)) + raw)
                self.proc.stdin.flush()
        except Exception:
            pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


class VectorSimPool:
    """Zero-copy binary IPC pool running N Node.js workers × M native TS Sanguosha games."""

    def __init__(
        self,
        num_workers: int = 12,
        envs_per_worker: int = 24,
        num_players: int = 5,
        ruleset: str = "standard",
        mode: str = "identity",
        seed_base: int = 1000,
        shaping_weight: float = 0.0,
        seat_policies: list[str] | None = None,
        randomize_policies: bool = False,
        balanced_hero_ratio: float = 0.0,
        paired_deals: bool = False,
    ):
        self.num_workers = num_workers
        self.envs_per_worker = envs_per_worker
        self.total_envs = num_workers * envs_per_worker
        self.workers = [_WorkerProc(i) for i in range(num_workers)]
        self.pool = ThreadPoolExecutor(max_workers=num_workers)

        def _init(idx: int):
            return self.workers[idx].send_json(
                {
                    "cmd": "init",
                    "numEnvs": envs_per_worker,
                    "numPlayers": num_players,
                    "ruleset": ruleset,
                    "mode": mode,
                    "seedBase": seed_base + idx * 100_000,
                    "shapingWeight": shaping_weight,
                    "seatPolicies": seat_policies or ["rl"] * num_players,
                    "randomizePolicies": randomize_policies,
                    "balancedHeroRatio": balanced_hero_ratio,
                    "pairedDeals": paired_deals,
                }
            )

        res = list(self.pool.map(_init, range(num_workers)))
        self.vocab: dict[str, Any] = res[0][0]["vocab"]
        self._buf_slot = 0
        self._bufs = [self._alloc_arrays(), self._alloc_arrays()]
        self.obs, _ = self._unpack_all(res)

    def _alloc_arrays(self) -> dict[str, np.ndarray]:
        v = self.vocab
        B = self.total_envs
        return {
            "global_feats": np.empty((B, v["globalDim"]), dtype=np.float32),
            "seat_ints": np.empty((B, v["maxSeats"], v["seatIntDim"]), dtype=np.int64),
            "seat_floats": np.empty((B, v["maxSeats"], v["seatFloatDim"]), dtype=np.float32),
            "hand_ints": np.empty((B, v["maxHand"], v["handIntDim"]), dtype=np.int64),
            "event_ints": np.empty((B, v["maxEvents"], v["eventIntDim"]), dtype=np.int64),
            "opt_ints": np.empty((B, v["maxOptions"], v["optIntDim"]), dtype=np.int64),
            "opt_floats": np.empty((B, v["maxOptions"], v["optFloatDim"]), dtype=np.float32),
            "pair_floats": np.empty((B, v["maxSeats"], v["maxSeats"], v.get("pairFloatDim", 10)), dtype=np.float32),
            "true_roles": np.empty((B, v["maxSeats"]), dtype=np.int64),
            "omni_seat_floats": np.empty((B, v["maxSeats"], v["omniSeatFloatDim"]), dtype=np.float32),
            "seats": np.empty((B,), dtype=np.int64),
            "num_options": np.empty((B,), dtype=np.int64),
            "is_learner": np.empty((B,), dtype=np.bool_),
            "shaping": np.empty((B,), dtype=np.float32),
        }

    def set_config(
        self,
        shaping_weight: float | None = None,
        seat_policies: list[str] | None = None,
        randomize_policies: bool | None = None,
    ) -> None:
        msg: dict[str, Any] = {"cmd": "set_config"}
        if shaping_weight is not None:
            msg["shapingWeight"] = shaping_weight
        if seat_policies is not None:
            msg["seatPolicies"] = seat_policies
        if randomize_policies is not None:
            msg["randomizePolicies"] = randomize_policies
        list(self.pool.map(lambda w: w.send_json(msg), self.workers))

    def _unpack_all(self, responses: list[tuple[dict[str, Any], bytes]]) -> tuple[dict[str, np.ndarray], np.ndarray]:
        v = self.vocab
        m = self.envs_per_worker
        g_dim = v["globalDim"]
        ms, si_d, sf_d = v["maxSeats"], v["seatIntDim"], v["seatFloatDim"]
        mh, hi_d = v["maxHand"], v["handIntDim"]
        me, ei_d = v["maxEvents"], v["eventIntDim"]
        mo, oi_d, of_d = v["maxOptions"], v["optIntDim"], v["optFloatDim"]
        pf_d = v.get("pairFloatDim", 10)
        om_d = v["omniSeatFloatDim"]

        # Ping-pong double buffer: never overwrite the previous step's `obs` arrays in place!
        self._buf_slot ^= 1
        dst = self._bufs[self._buf_slot]

        for wi, (_, buf) in enumerate(responses):
            s0, s1 = wi * m, (wi + 1) * m
            off = 0

            def take(count: int, dtype):
                nonlocal off
                itemsize = np.dtype(dtype).itemsize
                nbytes = count * itemsize
                arr = np.frombuffer(buf, dtype=dtype, count=count, offset=off)
                off += nbytes
                return arr

            dst["global_feats"][s0:s1] = take(m * g_dim, np.float32).reshape(m, g_dim)
            dst["seat_ints"][s0:s1] = take(m * ms * si_d, np.int16).reshape(m, ms, si_d)
            dst["seat_floats"][s0:s1] = take(m * ms * sf_d, np.float32).reshape(m, ms, sf_d)
            dst["hand_ints"][s0:s1] = take(m * mh * hi_d, np.int16).reshape(m, mh, hi_d)
            dst["event_ints"][s0:s1] = take(m * me * ei_d, np.int16).reshape(m, me, ei_d)
            dst["opt_ints"][s0:s1] = take(m * mo * oi_d, np.int16).reshape(m, mo, oi_d)
            dst["opt_floats"][s0:s1] = take(m * mo * of_d, np.float32).reshape(m, mo, of_d)
            dst["pair_floats"][s0:s1] = take(m * ms * ms * pf_d, np.float32).reshape(m, ms, ms, pf_d)
            dst["true_roles"][s0:s1] = take(m * ms, np.int8).reshape(m, ms)
            dst["omni_seat_floats"][s0:s1] = take(m * ms * om_d, np.float32).reshape(m, ms, om_d)
            dst["seats"][s0:s1] = take(m, np.int16)
            dst["num_options"][s0:s1] = take(m, np.int16)
            dst["is_learner"][s0:s1] = take(m, np.uint8).astype(np.bool_)
            dst["shaping"][s0:s1] = take(m, np.float32)

        obs = {k: v for k, v in dst.items() if k != "shaping"}
        return obs, dst["shaping"].copy()

    def step(self, actions: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray, list[dict[str, Any]]]:
        act_i32 = np.ascontiguousarray(actions, dtype=np.int32)
        m = self.envs_per_worker

        def _step(idx: int):
            return self.workers[idx].send_step(act_i32[idx * m : (idx + 1) * m])

        res = list(self.pool.map(_step, range(self.num_workers)))
        self.obs, shaping = self._unpack_all(res)
        completed: list[dict[str, Any]] = []
        for wi, (meta, _) in enumerate(res):
            for ep in meta["completed"]:
                ep["globalEnvId"] = wi * m + ep["envId"]
                completed.append(ep)
        return self.obs, shaping, completed

    def close(self) -> None:
        self.pool.shutdown(wait=False)
        for w in self.workers:
            w.close()
