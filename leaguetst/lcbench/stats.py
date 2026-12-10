"""Task-level statistics of RQ2-LCB (A41, "Statistics"; owner's rule-6 reading of 8 Dec 2026).

* Exact two-sided Wilcoxon signed-rank test on per-task differences. Zero differences are dropped and counted;
  tied absolute differences get average ranks and the null distribution is the exact one of the signed sum of
  those ranks (all 2^n sign patterns equally likely, counted by dynamic programming on doubled ranks), so the p is
  exact with or without ties. Two-sided p = min(1, 2 min(P(T+ <= t), P(T+ >= t))).
* Hodges-Lehmann estimate: the median of the n(n+1)/2 Walsh averages (d_i + d_j)/2, i <= j, of the task's
  differences (zero differences kept: they are data about location; only the test drops them).
* Its distribution-free interval at level 1 - a: [W(c), W(M + 1 - c)] over the sorted Walsh averages, M = n(n+1)/2,
  with c the largest integer such that P(T+ <= c - 1) <= a/2 under the no-tie null of n; when c is 0 the level
  cannot be reached and the interval is (-inf, inf). The achieved coverage 1 - 2 P(T+ <= c - 1) is returned.
* Holm at 0.05 over the registered family (T1 to T4); a test without data enters with p = 1.
* Paired percentile bootstrap over tasks of the mean difference (4,000 resamples, seed 0): printed beside each test
  and used by no reading.
* Matched non-inferiority: the lower end of the level-0.975 interval lies above -margin.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np


def _signed_rank_counts(doubled_ranks: Iterable[int]) -> np.ndarray:
    """counts[s] = number of sign patterns whose positive doubled ranks sum to s (exact integers)."""
    counts = [1]
    for r in doubled_ranks:
        new = counts + [0] * r
        for s, c in enumerate(counts):
            if c:
                new[s + r] += c
        counts = new
    return np.array(counts, dtype=object)


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks 1..n of ``values`` with ties given their average rank."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    sorted_vals = values[order]
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def wilcoxon_exact(diffs) -> dict[str, Any]:
    """Exact two-sided signed-rank test; zero differences dropped and counted."""
    d = np.asarray([x for x in diffs], dtype=float)
    if np.any(~np.isfinite(d)):
        raise ValueError("non-finite difference passed to the test")
    nonzero = d[d != 0]
    n_zero = int(len(d) - len(nonzero))
    n = len(nonzero)
    if n == 0:
        return {"n": int(len(d)), "n_nonzero": 0, "n_zero": n_zero, "t_plus": 0.0, "p": 1.0, "ties": False}
    ranks = average_ranks(np.abs(nonzero))
    doubled = [int(round(2 * r)) for r in ranks]
    t2 = int(round(2 * ranks[nonzero > 0].sum()))
    counts = _signed_rank_counts(doubled)
    total = sum(counts)
    lower = sum(counts[: t2 + 1])
    upper = sum(counts[t2:])
    p = min(1.0, 2 * min(lower, upper) / total)
    return {"n": int(len(d)), "n_nonzero": n, "n_zero": n_zero, "t_plus": t2 / 2, "p": float(p),
            "ties": bool(len(set(doubled)) < n)}


def null_cdf_no_ties(n: int) -> np.ndarray:
    """P(T+ <= t) for t = 0..n(n+1)/2 under the no-tie null of n differences."""
    counts = _signed_rank_counts(range(1, n + 1))
    total = 2 ** n
    return np.array([float(x) / total for x in np.cumsum(counts)])


def walsh_averages(diffs) -> np.ndarray:
    d = np.asarray(diffs, dtype=float)
    i, j = np.triu_indices(len(d))
    return np.sort((d[i] + d[j]) / 2)


def hodges_lehmann(diffs, level: float) -> dict[str, float]:
    """Hodges-Lehmann estimate and its distribution-free interval at ``level``."""
    d = np.asarray(diffs, dtype=float)
    if np.any(~np.isfinite(d)):
        raise ValueError("non-finite difference passed to the interval")
    n = len(d)
    if n == 0:
        return {"n": 0, "estimate": float("nan"), "low": float("nan"), "high": float("nan"), "level": level,
                "coverage": float("nan")}
    w = walsh_averages(d)
    m = len(w)
    alpha = 1 - level
    cdf = null_cdf_no_ties(n)
    c = 0
    while c < m and cdf[c] <= alpha / 2:
        c += 1  # cdf[c] = P(T+ <= c) <= a/2 means c + 1 is admissible
    # c is now the largest integer with P(T+ <= c - 1) <= a/2
    if c == 0:
        low, high, coverage = -math.inf, math.inf, 1.0
    else:
        low, high = float(w[c - 1]), float(w[m - c])
        coverage = 1 - 2 * float(cdf[c - 1])
    return {"n": n, "estimate": float(np.median(w)), "low": low, "high": high, "level": level, "coverage": coverage}


def holm(pvalues: dict[str, float], alpha: float) -> dict[str, dict[str, Any]]:
    """Holm's step-down adjustment; returns adjusted p and the reject flag per test."""
    names = sorted(pvalues, key=lambda k: (pvalues[k], k))
    m = len(names)
    out, running = {}, 0.0
    for i, name in enumerate(names):
        running = max(running, min(1.0, (m - i) * pvalues[name]))
        out[name] = {"p_holm": running, "reject": running <= alpha}
    return out


def bootstrap_mean(diffs, n_resamples: int, seed: int, level: float) -> dict[str, float]:
    """Paired percentile bootstrap over tasks of the mean difference (fresh generator per call)."""
    d = np.asarray(diffs, dtype=float)
    if len(d) == 0:
        return {"mean": float("nan"), "low": float("nan"), "high": float("nan")}
    rng = np.random.default_rng(seed)
    means = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_resamples)])
    tail = 100 * (1 - level) / 2
    return {"mean": float(d.mean()), "low": float(np.percentile(means, tail)),
            "high": float(np.percentile(means, 100 - tail)), "n_resamples": n_resamples, "seed": seed}


def non_inferior(interval: dict[str, float], margin: float) -> bool:
    return bool(interval["low"] > -margin)


def detectable_sd(n: int, alpha: float, power: float = 0.8, efficiency: float = 0.955) -> float:
    """Planning arithmetic (A41, Power): the mean difference, in SDs of the differences, a two-sided test at ``alpha``
    detects with ``power`` under the normal approximation with the Wilcoxon's efficiency."""
    from scipy.stats import norm

    return float((norm.ppf(1 - alpha / 2) + norm.ppf(power)) / math.sqrt(efficiency * n))
