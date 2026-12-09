"""Unit tests for the offline promotion gate (pure logic, no torch)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

AI_DIR = Path(__file__).resolve().parents[1]
if str(AI_DIR / "py") not in sys.path:
    sys.path.insert(0, str(AI_DIR / "py"))

from promotion_gate import evaluate_gate  # noqa: E402


class TestPromotionGate(unittest.TestCase):
    def test_passes_when_at_or_above_baseline(self) -> None:
        verdict = evaluate_gate(0.60, baseline_vs_heuristic=0.60, vs_random=0.70)
        self.assertTrue(verdict.passed)
        self.assertEqual(verdict.reason, "gate passed")

    def test_rejects_regression_below_baseline(self) -> None:
        verdict = evaluate_gate(0.50, baseline_vs_heuristic=0.60, vs_random=0.70)
        self.assertFalse(verdict.passed)
        self.assertIn("below baseline", verdict.reason)

    def test_small_noise_within_margin_passes(self) -> None:
        verdict = evaluate_gate(0.585, baseline_vs_heuristic=0.60, vs_random=0.70)
        self.assertTrue(verdict.passed)

    def test_rejects_below_random_floor(self) -> None:
        verdict = evaluate_gate(0.60, baseline_vs_heuristic=0.55, vs_random=0.42)
        self.assertFalse(verdict.passed)
        self.assertIn("vs_random", verdict.reason)

    def test_metrics_recorded(self) -> None:
        verdict = evaluate_gate(0.61, 0.60, 0.71, draw_rate=0.05)
        self.assertEqual(verdict.metrics["vs_heuristic"], 0.61)
        self.assertEqual(verdict.metrics["baseline_vs_heuristic"], 0.60)
        self.assertEqual(verdict.metrics["draw_rate"], 0.05)


if __name__ == "__main__":
    unittest.main(verbosity=2)
