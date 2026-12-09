"""Optional sanitized trajectory logging for offline batch fine-tuning.

Enabled with INK_TRAJECTORY_LOG=1 (intended when online learning is off).
Each recorded play decision is written as one JSON line, stripped of names,
chat, history text and credentials, so the log is safe to store and share
outside the machine that serves inference.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

AI_DIR = Path(__file__).resolve().parents[1]


def _strip(table: dict[str, Any]) -> dict[str, Any]:
    """Keep only the numeric/structural fields needed to re-encode a decision."""
    players = []
    for p in table.get("players") or []:
        players.append(
            {
                "seat": p.get("seat"),
                "hero": p.get("hero"),
                "hp": p.get("hp"),
                "maxHp": p.get("maxHp"),
                "alive": p.get("alive"),
                "handCount": p.get("handCount"),
                "role": p.get("role"),
                "faction": p.get("faction"),
            }
        )
    return {
        "mode": table.get("mode"),
        "phase": table.get("phase"),
        "round": table.get("round"),
        "winner": table.get("winner"),
        "yourSeat": table.get("yourSeat"),
        "players": players,
    }


class TrajectoryLogger:
    """Append-only JSONL writer. Logging failures never break inference."""

    def __init__(self) -> None:
        self.enabled = os.environ.get("INK_TRAJECTORY_LOG", "0") == "1"
        default = AI_DIR / "data" / "trajectories" / "trajectory.jsonl"
        self.path = Path(os.environ.get("INK_TRAJECTORY_PATH", str(default)))
        self._lock = threading.Lock()

    def record(
        self,
        route_key: str,
        seat: int,
        table: dict[str, Any],
        decision: dict[str, Any],
        choice_id: str,
        was_correction: bool,
    ) -> None:
        if not self.enabled:
            return
        row = {
            "at": time.time(),
            "route": route_key,
            "seat": seat,
            "decision_id": decision.get("id"),
            "prompt": decision.get("prompt"),
            "options": [o.get("id") for o in decision.get("options") or []][:64],
            "choice": choice_id,
            "correction": bool(was_correction),
            "table": _strip(table),
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            pass
