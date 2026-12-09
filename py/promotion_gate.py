"""Offline promotion gate: a candidate checkpoint may replace the live ONNX
only after evaluation against fixed baselines shows no regression.

The gate itself is pure and unit-testable; the evaluation runner imports
eval_arena lazily so cheap CI jobs can import this module without torch.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

BASELINE_MARGIN = 0.03  # allow small noise, reject real regressions
MIN_VS_RANDOM = 0.50


@dataclass
class PromotionVerdict:
    passed: bool
    reason: str
    metrics: dict[str, Any]


def evaluate_gate(
    vs_heuristic: float,
    baseline_vs_heuristic: float,
    vs_random: float,
    draw_rate: float = 0.0,
    margin: float = BASELINE_MARGIN,
    min_vs_random: float = MIN_VS_RANDOM,
) -> PromotionVerdict:
    """Decide whether a candidate is allowed to replace the live model."""
    metrics = {
        "vs_heuristic": vs_heuristic,
        "baseline_vs_heuristic": baseline_vs_heuristic,
        "vs_random": vs_random,
        "draw_rate": draw_rate,
    }
    if vs_heuristic < baseline_vs_heuristic - margin:
        return PromotionVerdict(
            False,
            f"vs_heuristic {vs_heuristic:.3f} below baseline {baseline_vs_heuristic:.3f} by more than {margin}",
            metrics,
        )
    if vs_random < min_vs_random:
        return PromotionVerdict(
            False, f"vs_random {vs_random:.3f} below floor {min_vs_random}", metrics
        )
    return PromotionVerdict(True, "gate passed", metrics)


def evaluate_checkpoint_candidate(
    net: Any,
    device: Any,
    mode: str,
    num_players: int,
    ruleset: str,
    games: int,
    seed_base: int,
) -> dict[str, float]:
    """Run the fixed evaluation battery used by the gate (eval_arena)."""
    from eval_arena import evaluate_checkpoint

    heuristic = evaluate_checkpoint(
        net, device, opponent="heuristic", num_games=games,
        num_players=num_players, ruleset=ruleset, mode=mode, seed_base=seed_base,
    )
    random_baseline = evaluate_checkpoint(
        net, device, opponent="random", num_games=max(60, games // 2),
        num_players=num_players, ruleset=ruleset, mode=mode,
        seed_base=seed_base + 50_000,
    )
    return {
        "vs_heuristic": heuristic["win_rate"] or 0.0,
        "vs_random": random_baseline["win_rate"] or 0.0,
        "draw_rate": heuristic["draw_rate"] or 0.0,
    }
