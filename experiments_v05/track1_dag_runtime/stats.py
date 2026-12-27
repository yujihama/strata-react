"""Pure-Python exact nonparametric & bootstrap paired statistics (no scipy/numpy dependency)."""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Sequence
from typing import Any


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile matching numpy default (method='linear')."""
    if not values:
        return 0.0
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def bootstrap_ci_mean(
    values: Sequence[float],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 20261227,
) -> tuple[float, float, float]:
    """Return (point_mean, ci_low, ci_high) via seeded percentile bootstrap."""
    xs = [float(v) for v in values]
    n = len(xs)
    if n == 0:
        return (0.0, 0.0, 0.0)
    mean_val = sum(xs) / n
    if n == 1:
        return (mean_val, mean_val, mean_val)
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            total += xs[rng.randrange(n)]
        boot_means.append(total / n)
    boot_means.sort()
    lo = percentile(boot_means, 100.0 * (alpha / 2.0))
    hi = percentile(boot_means, 100.0 * (1.0 - alpha / 2.0))
    return (mean_val, lo, hi)


def sign_test_two_sided(diffs: Sequence[float], *, eps: float = 1e-12) -> dict[str, Any]:
    """Exact two-sided binomial sign test on non-zero paired differences (a - b)."""
    pos = sum(1 for d in diffs if d > eps)
    neg = sum(1 for d in diffs if d < -eps)
    n_eff = pos + neg
    if n_eff == 0:
        return {"n_pos": 0, "n_neg": 0, "n_ties": len(diffs), "n_eff": 0, "p_value": 1.0}
    k = min(pos, neg)
    tail = sum(math.comb(n_eff, i) for i in range(k + 1)) / (2.0**n_eff)
    p_val = min(1.0, 2.0 * tail)
    return {
        "n_pos": pos,
        "n_neg": neg,
        "n_ties": len(diffs) - n_eff,
        "n_eff": n_eff,
        "p_value": p_val,
    }


def _normal_sf_two_sided(z_abs: float) -> float:
    return math.erfc(z_abs / math.sqrt(2.0))


def wilcoxon_signed_rank(diffs: Sequence[float], *, eps: float = 1e-12) -> dict[str, Any]:
    """Two-sided paired Wilcoxon signed-rank test with tie correction and exact small-n option."""
    nonzero = [float(d) for d in diffs if abs(d) > eps]
    n = len(nonzero)
    if n == 0:
        return {"statistic": 0.0, "w_plus": 0.0, "w_minus": 0.0, "z": 0.0, "n_eff": 0, "method": "zero", "p_value": 1.0}

    abs_vals = sorted((abs(d), idx) for idx, d in enumerate(nonzero))
    ranks = [0.0] * n
    tie_groups: list[int] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(abs_vals[j][0] - abs_vals[i][0]) <= eps:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        for pos in range(i, j):
            ranks[abs_vals[pos][1]] = avg_rank
        if j - i > 1:
            tie_groups.append(j - i)
        i = j

    w_plus = sum(r for d, r in zip(nonzero, ranks) if d > 0)
    w_minus = sum(r for d, r in zip(nonzero, ranks) if d < 0)
    stat = min(w_plus, w_minus)

    # Exact enumeration for small untied samples (n <= 16).
    if n <= 16 and not tie_groups:
        target = int(round(stat))
        total_outcomes = 1 << n
        # DP over possible W+ sums (max n*(n+1)/2 <= 136).
        dp: dict[int, int] = {0: 1}
        for rank_int in range(1, n + 1):
            nxt: dict[int, int] = {}
            for s, cnt in dp.items():
                nxt[s] = nxt.get(s, 0) + cnt
                nxt[s + rank_int] = nxt.get(s + rank_int, 0) + cnt
            dp = nxt
        tail = sum(cnt for s, cnt in dp.items() if s <= target)
        p_val = min(1.0, 2.0 * tail / total_outcomes)
        return {
            "statistic": stat,
            "w_plus": w_plus,
            "w_minus": w_minus,
            "z": 0.0,
            "n_eff": n,
            "method": "exact",
            "p_value": p_val,
        }

    mean_w = n * (n + 1) / 4.0
    tie_corr = sum(t * t * t - t for t in tie_groups) / 48.0
    var_w = (n * (n + 1) * (2 * n + 1) / 24.0) - tie_corr
    if var_w <= 0.0:
        return {"statistic": stat, "w_plus": w_plus, "w_minus": w_minus, "z": 0.0, "n_eff": n, "method": "degenerate", "p_value": 1.0}
    # Continuity-corrected z score.
    z_abs = max(0.0, abs(w_plus - mean_w) - 0.5) / math.sqrt(var_w)
    z_signed = (w_plus - mean_w) / math.sqrt(var_w)
    p_val = min(1.0, _normal_sf_two_sided(z_abs))
    return {
        "statistic": stat,
        "w_plus": w_plus,
        "w_minus": w_minus,
        "z": round(z_signed, 6),
        "n_eff": n,
        "method": "normal_approx_cc",
        "p_value": p_val,
    }


def paired_comparison(
    baseline: Sequence[float],
    treatment: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 20261227,
    higher_is_better: bool = False,
) -> dict[str, Any]:
    """Full paired summary: savings = baseline - treatment (or treatment - baseline if higher_is_better)."""
    if len(baseline) != len(treatment):
        raise ValueError(f"Mismatched paired lengths: {len(baseline)} vs {len(treatment)}")
    b = [float(x) for x in baseline]
    t = [float(x) for x in treatment]
    diffs = [(y - x) if higher_is_better else (x - y) for x, y in zip(b, t)]
    pct_diffs = [
        ((y - x) / x * 100.0 if higher_is_better else (x - y) / x * 100.0)
        for x, y in zip(b, t)
        if abs(x) > 1e-12
    ]
    mean_save, save_lo, save_hi = bootstrap_ci_mean(diffs, n_resamples=n_resamples, seed=seed)
    mean_pct, pct_lo, pct_hi = bootstrap_ci_mean(pct_diffs, n_resamples=n_resamples, seed=seed + 1)
    wilc = wilcoxon_signed_rank(diffs)
    sign = sign_test_two_sided(diffs)
    mean_b = sum(b) / len(b) if b else 0.0
    mean_t = sum(t) / len(t) if t else 0.0
    ratio_pct = (
        ((mean_t - mean_b) / mean_b * 100.0 if higher_is_better else (mean_b - mean_t) / mean_b * 100.0)
        if abs(mean_b) > 1e-12
        else 0.0
    )
    return {
        "n_pairs": len(b),
        "baseline_mean": mean_b,
        "baseline_p50": percentile(b, 50.0),
        "baseline_p95": percentile(b, 95.0),
        "baseline_sd": statistics.stdev(b) if len(b) >= 2 else 0.0,
        "treatment_mean": mean_t,
        "treatment_p50": percentile(t, 50.0),
        "treatment_p95": percentile(t, 95.0),
        "treatment_sd": statistics.stdev(t) if len(t) >= 2 else 0.0,
        "mean_savings": mean_save,
        "savings_ci95_low": save_lo,
        "savings_ci95_high": save_hi,
        "savings_ratio_pct": ratio_pct,
        "mean_pct_savings": mean_pct,
        "pct_savings_ci95_low": pct_lo,
        "pct_savings_ci95_high": pct_hi,
        "wilcoxon_stat": wilc["statistic"],
        "wilcoxon_z": wilc["z"],
        "wilcoxon_method": wilc["method"],
        "wilcoxon_p": wilc["p_value"],
        "sign_n_pos": sign["n_pos"],
        "sign_n_neg": sign["n_neg"],
        "sign_n_ties": sign["n_ties"],
        "sign_p": sign["p_value"],
        "ci_excludes_zero": (save_lo > 0.0) or (save_hi < 0.0),
    }
