"""Pure-Python exact statistical utilities (zero scipy/numpy dependency)."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Any


def mean(vals: Sequence[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def percentile_type7(vals: Sequence[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    rank = (pct / 100.0) * (len(s) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return s[lo]
    return s[lo] + (rank - lo) * (s[hi] - s[lo])


def bootstrap_mean_ci(
    vals: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 20261227,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Return ``(observed_mean, ci_low, ci_high)`` via percentile bootstrap."""
    if not vals:
        return (0.0, 0.0, 0.0)
    n = len(vals)
    obs = mean(vals)
    if n == 1:
        return (obs, obs, obs)
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_resamples):
        sample_sum = 0.0
        for _ in range(n):
            sample_sum += vals[rng.randrange(n)]
        means.append(sample_sum / n)
    means.sort()
    lo = percentile_type7(means, 100.0 * (alpha / 2.0))
    hi = percentile_type7(means, 100.0 * (1.0 - alpha / 2.0))
    return (obs, lo, hi)


def paired_sign_test_p(deltas: Sequence[float]) -> float:
    """Exact two-sided paired sign test p-value (dropping exact zeros)."""
    nonzero = [d for d in deltas if d != 0.0]
    n = len(nonzero)
    if n == 0:
        return 1.0
    pos = sum(1 for d in nonzero if d > 0.0)
    k = min(pos, n - pos)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def paired_wilcoxon_p(deltas: Sequence[float]) -> float:
    """Two-sided paired Wilcoxon signed-rank p-value with tie correction.

    Uses exact subset-sum DP when non-zero ``n <= 24`` and zero ties; otherwise
    uses tie-adjusted normal approximation with continuity correction.
    """
    nonzero = [d for d in deltas if d != 0.0]
    n = len(nonzero)
    if n == 0:
        return 1.0

    abs_pairs = sorted((abs(d), 1 if d > 0 else -1) for d in nonzero)
    ranks: list[float] = [0.0] * n
    tie_groups: list[int] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs_pairs[j][0] == abs_pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for idx in range(i, j):
            ranks[idx] = avg_rank
        if j - i > 1:
            tie_groups.append(j - i)
        i = j

    w_pos = sum(r for r, (_a, sgn) in zip(ranks, abs_pairs) if sgn > 0)
    w_neg = (n * (n + 1) / 2.0) - w_pos
    w_min = min(w_pos, w_neg)

    # Exact DP when no ties and n <= 24
    if not tie_groups and n <= 24:
        max_sum = n * (n + 1) // 2
        dp = [0] * (max_sum + 1)
        dp[0] = 1
        for r_int in range(1, n + 1):
            for s in range(max_sum, r_int - 1, -1):
                dp[s] += dp[s - r_int]
        target = int(round(w_min))
        tail = sum(dp[: target + 1]) / (2.0**n)
        return min(1.0, 2.0 * tail)

    mean_w = n * (n + 1) / 4.0
    tie_corr = sum(t**3 - t for t in tie_groups) / 48.0
    var_w = (n * (n + 1) * (2 * n + 1) / 24.0) - tie_corr
    if var_w <= 0.0:
        return 1.0
    z = (abs(w_pos - mean_w) - 0.5) / math.sqrt(var_w)
    if z <= 0.0:
        return 1.0
    return min(1.0, math.erfc(z / math.sqrt(2.0)))


def summarize_paired_comparison(
    treatment: Sequence[float],
    baseline: Sequence[float],
    *,
    label: str = "",
    n_resamples: int = 2000,
    seed: int = 20261227,
) -> dict[str, Any]:
    """Compute paired ``treatment - baseline`` stats, 95% bootstrap CI, Wilcoxon & sign p."""
    if len(treatment) != len(baseline):
        raise ValueError("Paired sequences must have equal length")
    deltas = [float(t) - float(b) for t, b in zip(treatment, baseline)]
    d_mean, d_lo, d_hi = bootstrap_mean_ci(deltas, n_resamples=n_resamples, seed=seed)
    return {
        "label": label,
        "n": len(deltas),
        "treatment_mean": round(mean(treatment), 6),
        "treatment_p50": round(percentile_type7(treatment, 50.0), 6),
        "treatment_p95": round(percentile_type7(treatment, 95.0), 6),
        "baseline_mean": round(mean(baseline), 6),
        "baseline_p50": round(percentile_type7(baseline, 50.0), 6),
        "baseline_p95": round(percentile_type7(baseline, 95.0), 6),
        "delta_mean": round(d_mean, 6),
        "delta_ci95_lo": round(d_lo, 6),
        "delta_ci95_hi": round(d_hi, 6),
        "ci_crosses_zero": bool(d_lo <= 0.0 <= d_hi),
        "wilcoxon_p": round(paired_wilcoxon_p(deltas), 8),
        "sign_test_p": round(paired_sign_test_p(deltas), 8),
    }


__all__ = [
    "bootstrap_mean_ci",
    "mean",
    "paired_sign_test_p",
    "paired_wilcoxon_p",
    "percentile_type7",
    "summarize_paired_comparison",
]
