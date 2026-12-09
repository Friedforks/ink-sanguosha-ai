"""Unit tests for the sanitized trajectory logger."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

AI_DIR = Path(__file__).resolve().parents[1]
if str(AI_DIR / "serve") not in sys.path:
    sys.path.insert(0, str(AI_DIR / "serve"))

os.environ["INK_TRAJECTORY_LOG"] = "1"

from trajectory_log import TrajectoryLogger, _strip  # noqa: E402


TABLE = {
    "mode": "identity",
    "phase": "出牌阶段",
    "round": 2,
    "winner": None,
    "yourSeat": 0,
    "players": [
        {
            "seat": 0, "name": "甲方", "hero": "曹操", "hp": 4, "maxHp": 5,
            "alive": True, "handCount": 4, "role": "主公", "faction": "魏",
            "hand": [{"id": 140, "name": "雷杀", "suit": "梅花", "rank": 7}],
            "skills": [{"name": "奸雄"}],
        }
    ],
    "history": {"timeline": ["秘密战报内容"]},
    "chat": [{"sender": "甲方", "text": "你好"}],
}
DECISION = {
    "id": "d-1", "seat": 0, "prompt": "出牌阶段 · 选择牌或技能",
    "options": [{"id": "card:140", "label": "雷杀（梅花7）"}, {"id": "end", "label": "结束出牌"}],
}


class TestTrajectoryLogger(unittest.TestCase):
    def test_strip_removes_names_chat_history_and_private_cards(self) -> None:
        stripped = _strip(TABLE)
        self.assertNotIn("name", stripped["players"][0])
        self.assertNotIn("hand", stripped["players"][0])
        self.assertNotIn("skills", stripped["players"][0])
        self.assertNotIn("history", stripped)
        self.assertNotIn("chat", stripped)
        self.assertEqual(stripped["players"][0]["hero"], "曹操")

    def test_record_writes_one_sanitized_json_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["INK_TRAJECTORY_LOG"] = "1"
            os.environ["INK_TRAJECTORY_PATH"] = str(Path(tmp) / "log.jsonl")
            logger = TrajectoryLogger()
            logger.record("identity", 0, TABLE, DECISION, "card:140", False)
            lines = (Path(tmp) / "log.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            row = json.loads(lines[0])
            self.assertEqual(row["route"], "identity")
            self.assertEqual(row["choice"], "card:140")
            self.assertEqual(row["options"], ["card:140", "end"])
            self.assertNotIn("name", json.dumps(row["table"]["players"]))
            self.assertNotIn("history", row["table"])

    def test_disabled_by_default_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["INK_TRAJECTORY_LOG"] = "0"
            os.environ["INK_TRAJECTORY_PATH"] = str(Path(tmp) / "off.jsonl")
            logger = TrajectoryLogger()
            logger.record("identity", 0, TABLE, DECISION, "end", True)
            self.assertFalse((Path(tmp) / "off.jsonl").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
