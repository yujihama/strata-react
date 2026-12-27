"""Paired non-parametric statistics & bootstrap helpers for Track 4."""

from __future__ import annotations

from collections.abc import Sequence
import math
import random
from typing import Any


def percentile_nearest_rank(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile matching REPORT.md convention (q in [0, 1])."""
    if not values:
        return 0.0
    s = sorted(float(v) for v in values)
    if q <= 0.0:
        return s[0]
    if q >= 1.0:
        return s[-1]
    idx = max(0, min(len(s) - 1, math.ceil(q * len(s)) - 1))
    return s[idx]


def paired_bootstrap_ci(
    diffs: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 20261227,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) using deterministic paired bootstrap."""
    if not diffs:
        return 0.0, 0.0, 0.0
    arr = [float(x) for x in diffs]
    n = len(arr)
    mean_obs = sum(arr) / n
    if n == 1:
        return mean_obs, mean_obs, mean_obs
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            total += arr[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * n_resamples)))
    hi_idx = min(n_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * n_resamples)) - 1)
    return mean_obs, means[lo_idx], means[hi_idx]


def _binom_cdf_tail(k: int, n: int) -> float:
    """Two-sided exact binomial sign-test p-value."""
    if n <= 0:
        return 1.0
    tail = min(k, n - k)
    # Exact sum using math.comb in log-safe float range (for n <= 1000).
    if n <= 1000:
        p_one = sum(math.comb(n, i) for i in range(tail + 1)) * (0.5**n)
        return min(1.0, 2.0 * p_one)
    # Normal approximation for very large n
    z = (abs(k - 0.5 * n) - 0.5) / (0.5 * math.sqrt(n))
    return min(1.0, math.erfc(z / math.sqrt(2.0)))


def exact_sign_test(diffs: Sequence[float], *, eps: float = 1e-12) -> dict[str, Any]:
    """Exact two-sided sign test over non-zero paired differences."""
    pos = sum(1 for d in diffs if d > eps)
    neg = sum(1 for d in diffs if d < -eps)
    ties = len(diffs) - pos - neg
    n_eff = pos + neg
    p_val = _binom_cdf_tail(pos, n_eff) if n_eff > 0 else 1.0
    return {"pos": pos, "neg": neg, "ties": ties, "n_eff": n_eff, "p_value": p_val}


def wilcoxon_signed_rank(diffs: Sequence[float], *, eps: float = 1e-12) -> dict[str, Any]:
    """Two-sided Wilcoxon signed-rank test (tie-corrected normal approx for n>=10, exact for n<10)."""
    nz = [float(d) for d in diffs if abs(float(d)) > eps]
    n = len(nz)
    if n == 0:
        return {"w_pos": 0.0, "w_neg": 0.0, "n_eff": 0, "p_value": 1.0, "method": "degenerate"}

    # Assign average ranks to |d|
    indexed = sorted(enumerate(nz), key=lambda pair: abs(pair[1]))
    ranks = [0.0] * n
    tie_groups: list[int] = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs(indexed[j + 1][1]) - abs(indexed[i][1])) <= eps:
            j += 1
        avg_rank = 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        if j > i:
            tie_groups.append(j - i + 1)
        i = j + 1

    w_pos = sum(r for d, r in zip(nz, ranks) if d > 0)
    w_neg = sum(r for d, r in zip(nz, ranks) if d < 0)
    w_stat = min(w_pos, w_neg)

    if n <= 12 and not tie_groups:
        # Exact enumeration over 2^n sign assignments (at most 4096)
        target = w_stat
        extreme = 0
        total = 1 << n
        for mask in range(total):
            s = 0.0
            for bit in range(n):
                if (mask >> bit) & 1:
                    s += ranks[bit]
            if s <= target + 1e-12 or (sum(ranks) - s) <= target + 1e-12:
                extreme += 1
        p_val = min(1.0, extreme / total)
        return {"w_pos": w_pos, "w_neg": w_neg, "n_eff": n, "p_value": p_val, "method": "exact"}

    mean_w = n * (n + 1) / 4.0
    tie_corr = sum(t * t * t - t for t in tie_groups) / 48.0
    var_w = (n * (n + 1) * (2 * n + 1)) / 24.0 - tie_corr
    if var_w <= 0:
        return {"w_pos": w_pos, "w_neg": w_neg, "n_eff": n, "p_value": 1.0, "method": "zero_var"}
    z = (abs(w_stat - mean_w) - 0.5) / math.sqrt(var_w)
    if z < 0:
        p_val = 1.0
    else:
        p_val = min(1.0, math.erfc(z / math.sqrt(2.0)))
    return {"w_pos": w_pos, "w_neg": w_neg, "n_eff": n, "p_value": p_val, "method": "normal_cc"}


def summarize_paired_comparison(
    control_vals: Sequence[float],
    treatment_vals: Sequence[float],
    *,
    higher_is_better: bool = False,
    seed: int = 20261227,
    decimals: int = 6,
) -> dict[str, Any]:
    """Compute paired savings (positive = treatment beats control), bootstrap 95% CI, Wilcoxon & sign tests."""
    assert len(control_vals) == len(treatment_vals)
    if higher_is_better:
        savings = [float(t) - float(c) for c, t in zip(control_vals, treatment_vals)]
    else:
        savings = [float(c) - float(t) for c, t in zip(control_vals, treatment_vals)]
    mean_s, ci_lo, ci_hi = paired_bootstrap_ci(savings, seed=seed)
    return {
        "n_pairs": len(savings),
        "control_p50": round(percentile_nearest_rank(control_vals, 0.50), decimals),
        "control_p95": round(percentile_nearest_rank(control_vals, 0.95), decimals),
        "control_mean": round(sum(control_vals) / len(control_vals), decimals) if control_vals else 0.0,
        "treatment_p50": round(percentile_nearest_rank(treatment_vals, 0.50), decimals),
        "treatment_p95": round(percentile_nearest_rank(treatment_vals, 0.95), decimals),
        "treatment_mean": round(sum(treatment_vals) / len(treatment_vals), decimals) if treatment_vals else 0.0,
        "mean_savings": round(mean_s, decimals),
        "ci95_low": round(ci_lo, decimals),
        "ci95_high": round(ci_hi, decimals),
        "median_savings": round(percentile_nearest_rank(savings, 0.50), decimals),
        "wilcoxon": wilcoxon_signed_rank(savings),
        "sign_test": exact_sign_test(savings),
    }
