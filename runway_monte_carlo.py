"""
Event-driven Monte Carlo runway prototype (integer paise). Separate risk metrics.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

QUICK_PATHS = 2000
TARGET_MC_SE = 0.005  # 0.5 percentage points on probabilities


@dataclass(frozen=True)
class CashEvent:
    day_index: int
    amount_paise: int  # + income, - expense


def _stderr_proportion(successes: int, trials: int) -> float:
    if trials <= 0:
        return 1.0
    p = successes / trials
    return math.sqrt(max(p * (1.0 - p), 0.0) / trials)


def _risk_band(neg_prob: float) -> str:
    if neg_prob < 0.20:
        return "normal"
    if neg_prob < 0.50:
        return "elevated"
    return "high"


def contiguous_day_blocks(daily_totals_paise: Sequence[int], block_len: int = 3) -> List[List[int]]:
    """Empirical contiguous-day blocks for resampling (~31d history)."""
    if not daily_totals_paise:
        return [[0]]
    blocks: List[List[int]] = []
    n = len(daily_totals_paise)
    for i in range(n):
        block = []
        for j in range(block_len):
            idx = i + j
            if idx >= n:
                break
            block.append(int(daily_totals_paise[idx]))
        if block:
            blocks.append(block)
    return blocks or [[0]]


def _sample_path_cash_flows(
    blocks: Sequence[Sequence[int]], horizon_days: int, rng: random.Random
) -> List[int]:
    """Sample complete contiguous blocks until one simulated path reaches its horizon."""
    blocks_list = [list(block) for block in blocks if block] or [[0]]
    daily_flows: List[int] = []
    while len(daily_flows) < horizon_days:
        daily_flows.extend(blocks_list[rng.randrange(len(blocks_list))])
    return daily_flows[:horizon_days]


def simulate_paths(
    *,
    start_balance_paise: int,
    horizon_days: int,
    blocks: Sequence[Sequence[int]],
    scheduled_events: Sequence[CashEvent],
    essential_events: Sequence[CashEvent],
    num_paths: int,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    if num_paths <= 0:
        raise ValueError("num_paths must be greater than zero")
    if horizon_days < 0:
        raise ValueError("horizon_days cannot be negative")
    rng = random.Random(seed)
    blocks_list = [list(b) for b in blocks] or [[0]]
    hit_zero = 0
    hit_negative = 0
    miss_essential = 0

    for _ in range(num_paths):
        bal = start_balance_paise
        saw_zero = False
        saw_negative = False
        failed_essential = False
        day = 0
        daily_flows = _sample_path_cash_flows(blocks_list, horizon_days, rng)
        while day < horizon_days:
            spend = daily_flows[day]
            bal += spend
            for ev in scheduled_events:
                if ev.day_index == day:
                    bal += ev.amount_paise
            # Depleted includes crossing through zero; exact ₹0 almost never happens.
            if bal <= 0:
                saw_zero = True
            if bal < 0:
                saw_negative = True
            for ev in essential_events:
                if ev.day_index == day and bal < ev.amount_paise:
                    failed_essential = True
            day += 1
        if saw_zero:
            hit_zero += 1
        if saw_negative:
            hit_negative += 1
        if failed_essential:
            miss_essential += 1

    p_zero = hit_zero / num_paths
    p_neg = hit_negative / num_paths
    p_ess = miss_essential / num_paths
    return {
        "paths": num_paths,
        "prob_hit_zero": p_zero,
        "prob_negative_balance": p_neg,
        "prob_essential_shortfall": p_ess,
        "stderr_hit_zero": _stderr_proportion(hit_zero, num_paths),
        "stderr_negative_balance": _stderr_proportion(hit_negative, num_paths),
        "stderr_essential_shortfall": _stderr_proportion(miss_essential, num_paths),
        "risk_band": _risk_band(p_neg),
        "target_se_met": max(
            _stderr_proportion(hit_zero, num_paths),
            _stderr_proportion(hit_negative, num_paths),
        )
        <= TARGET_MC_SE
        and num_paths >= 20000,
    }


def search_discretionary_limit(
    *,
    start_balance_paise: int,
    horizon_days: int,
    blocks: Sequence[Sequence[int]],
    scheduled_events: Sequence[CashEvent],
    essential_events: Sequence[CashEvent],
    neg_risk_tolerance: float = 0.10,
    num_paths: int = QUICK_PATHS,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Find max uniform daily discretionary spend meeting negative-balance risk target."""
    lo, hi = 0, max(start_balance_paise // max(horizon_days, 1), 1)
    best = 0
    feasible = False
    for _ in range(18):
        mid = (lo + hi) // 2
        merged = [list(b) + [-mid] for b in blocks]
        sim = simulate_paths(
            start_balance_paise=start_balance_paise,
            horizon_days=horizon_days,
            blocks=merged,
            scheduled_events=scheduled_events,
            essential_events=essential_events,
            num_paths=num_paths,
            seed=seed,
        )
        if sim["prob_negative_balance"] <= neg_risk_tolerance:
            feasible = True
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return {
        "discretionary_limit_paise_per_day": best,
        "feasible": feasible,
        "neg_risk_tolerance": neg_risk_tolerance,
    }
