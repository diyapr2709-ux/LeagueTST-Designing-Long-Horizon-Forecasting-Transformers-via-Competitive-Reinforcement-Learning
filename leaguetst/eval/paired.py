"""Paired comparisons over search seeds (E4b, docs/prereg_E4b.md).

leaguetst/eval/stats.py is locked by E0, so the paired test lives here. Two
arms run with the same search seed share the oracle's seed draws, so their
per-seed difference is the unit: a sign-flip permutation test on the mean
difference, and a percentile bootstrap that resamples seeds (each seed is a
block).
"""

from __future__ import annotations

import itertools

import numpy as np

EXACT_SEEDS = 20


def _differences(a, b) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"paired arms need the same seeds, got {len(a)} and {len(b)} values")
    if len(a) < 2:
        raise ValueError("a paired test needs at least two seeds")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("paired values must be finite")
    return a - b


def paired_permutation_test(a, b, n_permutations: int = 200_000, seed: int = 0) -> dict[str, float]:
    """Two-sided sign-flip test of mean(a - b) = 0 for values paired by position.

    Exact over all 2**n sign patterns up to ``EXACT_SEEDS`` pairs; Monte Carlo
    beyond, with the observed pattern counted so p is never zero.
    """
    d = _differences(a, b)
    n = len(d)
    observed = abs(d.mean())
    tolerance = 1e-12 * max(1.0, observed)
    if n <= EXACT_SEEDS:
        # Enumerate the sign patterns of the first (up to) 16 seeds as one array and loop over the rest,
        # so 20 seeds need about 10 MB instead of a 2**20 by 20 matrix.
        inner = min(n, 16)
        inner_sums = np.array(list(itertools.product((1.0, -1.0), repeat=inner))) @ d[:inner]
        extreme = 0
        for outer in itertools.product((1.0, -1.0), repeat=n - inner):
            shift = float(np.dot(outer, d[inner:])) if outer else 0.0
            extreme += int((np.abs(inner_sums + shift) / n >= observed - tolerance).sum())
        p = extreme / 2.0**n
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice((1.0, -1.0), size=(n_permutations, n))
        means = np.abs(signs @ d) / n
        p = float(((means >= observed - tolerance).sum() + 1) / (n_permutations + 1))
    return {"diff": float(d.mean()), "p": p, "n": n}


def paired_bootstrap(a, b, resamples: int = 4000, level: float = 0.95, seed: int = 0) -> dict[str, float]:
    """Percentile interval for mean(a - b), resampling seeds (the seed is the block)."""
    d = _differences(a, b)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (resamples, len(d)))].mean(axis=1)
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(boots, [tail, 1.0 - tail])
    return {"mean_diff": float(d.mean()), "low": float(low), "high": float(high), "resamples": resamples,
            "rng_seed": seed, "n": len(d)}
