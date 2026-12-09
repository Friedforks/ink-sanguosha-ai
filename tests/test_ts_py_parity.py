"""Automated TS <-> Python feature parity tests across identity, kingdoms, and competitive modes."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any

os.environ["INK_ONLINE_ENABLED"] = "0"

AI_DIR = Path(__file__).resolve().parents[1]
ROOT = AI_DIR.parent
TSX_LOADER = ROOT / "ink-sanguosha" / "node_modules" / "tsx" / "dist" / "loader.mjs"
CHECKPOINTS = AI_DIR / "checkpoints"

if str(AI_DIR / "serve") not in sys.path:
    sys.path.insert(0, str(AI_DIR / "serve"))

import numpy as np
import server as srv


NODE_DUMP_SCRIPT = r"""
import { act, createGame } from './ink-sanguosha/game/engine';
import { encodeDecision, exportPublicTableSnapshot } from './ink-sanguosha-ai/ts/featurizer';
import { chooseHeuristicOption } from './ink-sanguosha-ai/ts/heuristic';

const cases = [
  { mode: 'identity', players: 5, ruleset: 'all', steps: 45, seed: 301 },
  { mode: 'kingdoms', players: 6, ruleset: 'standard', steps: 55, seed: 402 },
  { mode: 'team2v2', players: 4, ruleset: 'all', steps: 35, seed: 503 },
];

const snapshots = [];
for (const cfg of cases) {
  const names = Array.from({ length: cfg.players }, (_, i) => 'P' + (i + 1));
  const g = createGame(names, cfg.seed, cfg.ruleset, 'random', cfg.mode);
  let step = 0;
  let captured = 0;
  while (!g.winner && g.decision && step < cfg.steps + 30) {
    if (step >= 12 && g.decision.options.length > 1 && captured < 4 && (step % 7 === 0)) {
      const enc = encodeDecision(g, false);
      const table = exportPublicTableSnapshot(g, g.decision.seat);
      const dec = {
        id: g.decision.id,
        seat: g.decision.seat,
        prompt: g.decision.prompt,
        privateResponse: !!g.decision.privateResponse,
        options: g.decision.options.map((o) => ({ id: o.id, label: o.label })),
      };
      snapshots.push({ mode: cfg.mode, step, table, decision: dec, ts: enc });
      captured++;
    }
    act(g, g.decision.seat, g.decision.id, chooseHeuristicOption(g));
    step++;
  }
}
console.log(JSON.stringify(snapshots));
"""


class TestTSPythonParity(unittest.TestCase):
    def test_ts_and_python_encoders_match_across_modes(self) -> None:
        maps_by_mode = {
            "identity": json.loads((CHECKPOINTS / "vocab_maps.json").read_text(encoding="utf-8")),
            "kingdoms": json.loads((CHECKPOINTS / "vocab_maps_kingdoms.json").read_text(encoding="utf-8")),
            "team2v2": json.loads((CHECKPOINTS / "vocab_maps_competitive.json").read_text(encoding="utf-8")),
        }

        proc = subprocess.run(
            ["node", "--import", TSX_LOADER.as_uri(), "--input-type=module", "-e", NODE_DUMP_SCRIPT],
            cwd=str(ROOT),
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        snapshots: list[dict[str, Any]] = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertGreaterEqual(len(snapshots), 6)

        for snap in snapshots:
            mode = snap["mode"]
            maps = maps_by_mode[mode]
            v = maps["vocab"]
            ts = snap["ts"]
            py_enc = srv._encode_from_openai_payload(snap["table"], snap["decision"], maps)["feed"]

            ts_gf = np.asarray(ts["globalFeats"], dtype=np.float32).reshape(1, v["globalDim"])
            ts_si = np.asarray(ts["seatInts"], dtype=np.int64).reshape(1, v["maxSeats"], v["seatIntDim"])
            ts_sf = np.asarray(ts["seatFloats"], dtype=np.float32).reshape(1, v["maxSeats"], v["seatFloatDim"])
            ts_hi = np.asarray(ts["handInts"], dtype=np.int64).reshape(1, v["maxHand"], v["handIntDim"])
            ts_ei = np.asarray(ts["eventInts"], dtype=np.int64).reshape(1, v["maxEvents"], v["eventIntDim"])
            ts_oi = np.asarray(ts["optInts"], dtype=np.int64).reshape(1, v["maxOptions"], v["optIntDim"])
            ts_of = np.asarray(ts["optFloats"], dtype=np.float32).reshape(1, v["maxOptions"], v["optFloatDim"])
            ts_pf = np.asarray(ts["pairFloats"], dtype=np.float32).reshape(1, v["maxSeats"], v["maxSeats"], v["pairFloatDim"])

            pairs = [
                ("global_feats", ts_gf, py_enc["global_feats"], 1e-4),
                ("seat_ints", ts_si, py_enc["seat_ints"], 0),
                ("seat_floats", ts_sf, py_enc["seat_floats"], 1e-4),
                ("hand_ints", ts_hi, py_enc["hand_ints"], 0),
                ("event_ints", ts_ei, py_enc["event_ints"], 0),
                ("opt_ints", ts_oi, py_enc["opt_ints"], 0),
                ("opt_floats", ts_of, py_enc["opt_floats"], 1e-4),
                ("pair_floats", ts_pf, py_enc["pair_floats"], 1e-4),
            ]
            for name, a, b, tol in pairs:
                diff = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
                if tol == 0:
                    self.assertEqual(diff, 0.0, f"{mode} step={snap['step']} tensor={name} int mismatch max_diff={diff}")
                else:
                    self.assertLess(diff, tol, f"{mode} step={snap['step']} tensor={name} max_diff={diff}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
