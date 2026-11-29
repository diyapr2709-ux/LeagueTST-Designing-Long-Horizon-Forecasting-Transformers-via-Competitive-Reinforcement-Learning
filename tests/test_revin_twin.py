"""A23's secondary RevIN test on synthetic saved runs (no test split is involved)."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import revin_twin_test as rt  # noqa: E402

HORIZONS = (96, 192, 336, 720)


def write_runs(save_dir: Path, shift: float) -> dict:
    rng = np.random.default_rng(3)
    arms = []
    for arm, offset in ((rt.BASE, 0.0), (rt.TWIN, shift)):
        runs = []
        for h in HORIZONS:
            for seed in range(10):
                np.save(save_dir / f"{rt.run_key(arm, h, seed)}.npy", 0.4 + offset + 0.01 * rng.standard_normal(50))
                runs.append({"horizon": h, "seed": seed})
        arms.append({"name": arm, "dataset": "ETTh1", "runs": runs})
    return {"id": "synthetic", "alpha": 0.05, "bootstrap": {"seed": 0}, "arms": arms}


def test_a_clearly_better_twin_wins(tmp_path):
    result = rt.twin_test(write_runs(tmp_path, -0.05), tmp_path)
    assert result["twin_beats_table_best"] and result["reported_winner"] == rt.TWIN
    assert result["p_one_sided"] < 0.001 and result["method"] == "exact"
    assert result["endpoint_diff_twin_minus_table_best"] < 0


def test_a_worse_twin_does_not_win(tmp_path):
    result = rt.twin_test(write_runs(tmp_path, +0.05), tmp_path)
    assert not result["twin_beats_table_best"] and result["reported_winner"] == rt.BASE
    assert result["p_one_sided"] > 0.99


def test_endpoint_is_the_mean_over_horizons_of_per_window_means(tmp_path):
    prereg = write_runs(tmp_path, 0.0)
    result = rt.twin_test(prereg, tmp_path)
    seed0 = np.mean([np.load(tmp_path / f"{rt.run_key(rt.TWIN, h, 0)}.npy").mean() for h in HORIZONS])
    assert result["endpoint_twin"][0] == pytest.approx(seed0)
    assert result["horizons"] == list(HORIZONS)


def test_one_sided_p_matches_brute_force():
    a, b = np.array([0.1, 0.3, 0.2]), np.array([0.5, 0.4, 0.35, 0.6])
    pooled = np.concatenate([a, b])
    observed = a.mean() - b.mean()
    diffs = [pooled[list(s)].mean() - np.delete(pooled, list(s)).mean() for s in itertools.combinations(range(7), 3)]
    expected = np.mean([d <= observed + 1e-12 for d in diffs])
    assert rt.one_sided_permutation(a, b)["p"] == pytest.approx(expected)
