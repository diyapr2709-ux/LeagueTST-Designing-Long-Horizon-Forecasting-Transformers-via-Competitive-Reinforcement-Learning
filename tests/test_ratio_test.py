"""scripts/ratio_test.py on synthetic per-window files: the ratio, its interval, the 5% rule, the guards."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import ratio_test  # noqa: E402

HORIZONS = (96, 192)
SEEDS = (1, 2, 3, 4)


def make(tmp_path: Path, scale_a: float, scale_b: float = 1.0, windows: int = 200, noise: float = 0.02) -> tuple[dict, Path]:
    rng = np.random.default_rng(0)
    save = tmp_path / "test_x"
    save.mkdir()
    arms = []
    for name, scale in (("a", scale_a), ("b", scale_b)):
        runs = []
        for h in HORIZONS:
            base = 1.0 + 0.3 * np.sin(np.linspace(0, 6, windows))  # a shared window pattern
            for s in SEEDS:
                values = scale * base * (1.0 + noise * rng.standard_normal(windows))
                np.save(save / f"{ratio_test.run_key(name, h, s)}.npy", np.abs(values) + 1e-6)
                runs.append({"horizon": h, "seed": s})
        arms.append({"name": name, "dataset": "ETTh1", "runs": runs})
    prereg = {"id": "x", "alpha": 0.05, "bootstrap": {"resamples": 400, "seed": 0}, "arms": arms,
              "comparisons": [{"name": "ETTh1: a vs b", "a": "a", "b": "b"}]}
    return prereg, save


def test_a_clear_10pct_gain_is_claimed(tmp_path: Path) -> None:
    prereg, save = make(tmp_path, scale_a=0.90)
    out = ratio_test.analyze(prereg, save, [])
    r = out["primary"]["ETTh1: a vs b"]
    assert abs(r["ratio"] - 0.90) < 0.01 and r["low"] < r["ratio"] < r["high"]
    assert r["more_than_5pct_lower"] and out["holm_claims"]["ETTh1: a vs b"]["claimed"]


def test_a_3pct_gain_is_not_claimed(tmp_path: Path) -> None:
    prereg, save = make(tmp_path, scale_a=0.97)
    out = ratio_test.analyze(prereg, save, [])
    r = out["primary"]["ETTh1: a vs b"]
    assert abs(r["ratio"] - 0.97) < 0.01
    assert not r["more_than_5pct_lower"] and not out["holm_claims"]["ETTh1: a vs b"]["claimed"]


def test_equal_arms_straddle_one(tmp_path: Path) -> None:
    prereg, save = make(tmp_path, scale_a=1.0)
    r = ratio_test.analyze(prereg, save, [])["primary"]["ETTh1: a vs b"]
    assert r["low"] < 1.0 < r["high"] and not r["more_than_5pct_lower"]


def test_extra_pair_is_reported_without_a_claim(tmp_path: Path) -> None:
    prereg, save = make(tmp_path, scale_a=0.90)
    out = ratio_test.analyze(prereg, save, [("b", "a")])
    assert "b / a" in out["extra"] and "b / a" not in out["holm_claims"]
    assert abs(out["extra"]["b / a"]["ratio"] - 1 / 0.90) < 0.02


def test_ratio_is_mean_over_horizons_of_per_window_means(tmp_path: Path) -> None:
    prereg, save = make(tmp_path, scale_a=0.90)
    _, a = ratio_test.load_arm(prereg, save, "a")
    _, b = ratio_test.load_arm(prereg, save, "b")
    expected = np.mean([a[h].mean() for h in HORIZONS]) / np.mean([b[h].mean() for h in HORIZONS])
    r = ratio_test.ratio_pair(prereg, save, "a", "b")
    assert r["ratio"] == pytest.approx(expected)
    assert set(r["per_horizon_ratio"]) == {str(h) for h in HORIZONS}


def test_guards(tmp_path: Path) -> None:
    prereg, save = make(tmp_path, scale_a=0.90)
    with pytest.raises(ValueError, match="not in the prereg"):
        ratio_test.load_arm(prereg, save, "zzz")
    with pytest.raises(ValueError, match="positive"):
        ratio_test.ratio_bootstrap({96: np.zeros((2, 5))}, {96: np.ones((2, 5))}, {96: 10}, n_resamples=5)
    with pytest.raises(ValueError, match="horizons"):
        ratio_test.ratio_bootstrap({96: np.ones((2, 5))}, {192: np.ones((2, 5))}, {96: 10, 192: 10}, n_resamples=5)
    prereg2 = json.loads(json.dumps(prereg))
    prereg2["arms"][1]["dataset"] = "ILI"
    with pytest.raises(ValueError, match="different datasets"):
        ratio_test.ratio_pair(prereg2, save, "a", "b")
