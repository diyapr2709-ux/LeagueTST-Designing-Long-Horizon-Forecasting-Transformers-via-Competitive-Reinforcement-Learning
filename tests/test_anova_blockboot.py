"""scripts/anova_blockboot.py (A36): shares on index arrays, the bootstrap's determinism and shape."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import anova_blockboot as ab  # noqa: E402


def small_table():
    # 2 architectures x 2 settings (setting 0 = instance_norm off, 1 = on), one value each.
    a_idx = np.array([0, 0, 1, 1])
    s_idx = np.array([0, 1, 0, 1])
    norm_on = np.array([False, True, False, True])
    return a_idx, s_idx, norm_on


def test_shares_sum_and_pure_setting_effect() -> None:
    a_idx, s_idx, norm_on = small_table()
    values = np.array([1.0, 2.0, 1.0, 2.0])  # only the setting matters
    s = ab.shares(values, a_idx, s_idx, norm_on)
    assert s["architecture"] == pytest.approx(0.0) and s["training_setting"] == pytest.approx(1.0)
    assert s["interaction_plus_noise"] == pytest.approx(0.0) and s["instance_norm"] == pytest.approx(1.0)
    values = np.array([1.0, 1.0, 2.0, 2.0])  # only the architecture matters
    s = ab.shares(values, a_idx, s_idx, norm_on)
    assert s["architecture"] == pytest.approx(1.0) and s["instance_norm"] == pytest.approx(0.0)
    assert sum(s[k] for k in ("architecture", "training_setting", "interaction_plus_noise")) == pytest.approx(1.0)


def test_incomplete_table_refused() -> None:
    with pytest.raises(SystemExit, match="full"):
        ab.shares(np.array([1.0, 2.0, 3.0]), np.array([0, 0, 1]), np.array([0, 1, 0]), np.array([False, True, False]))


def test_bootstrap_is_deterministic_and_constant_windows_give_the_point() -> None:
    a_idx, s_idx, norm_on = small_table()
    rng = np.random.default_rng(3)
    matrix = rng.normal(size=(4, 50)) + np.array([1.0, 2.0, 1.2, 2.3])[:, None]
    one = ab.bootstrap(matrix, a_idx, s_idx, norm_on, block=10, resamples=20, seed=0)
    two = ab.bootstrap(matrix, a_idx, s_idx, norm_on, block=10, resamples=20, seed=0)
    assert all(np.array_equal(one[k], two[k]) for k in ab.SHARES) and one["instance_norm"].shape == (20,)
    flat = np.repeat(np.array([1.0, 2.0, 1.2, 2.3])[:, None], 50, axis=1)
    draws = ab.bootstrap(flat, a_idx, s_idx, norm_on, block=10, resamples=5, seed=0)
    point = ab.shares(flat.mean(axis=1), a_idx, s_idx, norm_on)
    assert all(np.allclose(draws[k], point[k]) for k in ab.SHARES)
