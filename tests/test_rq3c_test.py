"""scripts/rq3c_test.py (A35 addenda 1 and 4) on synthetic per-window arrays: no test file, no data."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rq3c_test as rt  # noqa: E402

PREREG = {"id": "synthetic", "alpha": 0.05, "bootstrap": {"resamples": 200, "seed": 0},
          "arms": [{"name": n, "runs": [{"horizon": h, "seed": s} for h in rt.HORIZONS for s in rt.SEEDS]}
                   for n in (rt.OFF, rt.BRIDGE, rt.BEST, rt.E6_BASE)]}


def arm(level: float, rng: np.random.Generator, windows: int = 60) -> dict:
    return {h: level + 0.01 * rng.standard_normal((len(rt.SEEDS), windows)) for h in rt.HORIZONS}


def test_branches_are_decided_mechanically() -> None:
    below = {"low": -0.2, "high": -0.1}
    across = {"low": -0.1, "high": 0.1}
    above = {"low": 0.1, "high": 0.2}
    assert rt.branch(0.01, 0.05, below) == "b"
    assert rt.branch(0.01, 0.05, across) == "a" and rt.branch(0.01, 0.05, above) == "a"
    assert rt.branch(0.05, 0.05, below) == "b"  # "at most"
    assert rt.branch(0.06, 0.05, below) == "c"


def test_clear_effect_is_lower_and_no_effect_is_not() -> None:
    rng = np.random.default_rng(1)
    arms = {rt.OFF: arm(0.90, rng), rt.BRIDGE: arm(1.00, rng), rt.BEST: arm(0.80, rng), rt.E6_BASE: arm(1.00, rng)}
    out = rt.rq3c_test(PREREG, arms, {96: {"A10": 5}})
    assert out["off_minus_bridge"]["lower"] and out["off_minus_bridge"]["method"] == "exact"
    assert out["table_best_minus_off"]["high"] < 0 and out["outcome"] == "b"
    assert set(out["per_horizon_mean"]) == {"96", "192", "336", "720"} and "p" not in out["per_horizon_mean"]["96"]
    json.dumps(out)
    rng = np.random.default_rng(2)
    same = {rt.OFF: arm(1.0, rng), rt.BRIDGE: arm(1.0, rng), rt.BEST: arm(1.0, rng), rt.E6_BASE: arm(1.0, rng)}
    assert rt.rq3c_test(PREREG, same, {})["outcome"] in ("a", "c")


def test_exact_permutation_uses_all_relabellings() -> None:
    from math import comb

    assert comb(20, 10) == 184_756
    a, b = np.arange(10, dtype=float), np.arange(10, 20, dtype=float)
    test = rt.one_sided_permutation(a, b)
    assert test["method"] == "exact" and test["p"] == pytest.approx(1 / 184_756)


def test_prereg_must_hold_the_fixed_grid() -> None:
    rt.check_prereg(PREREG)
    short = json.loads(json.dumps(PREREG))
    short["arms"][0]["runs"] = short["arms"][0]["runs"][:-1]
    with pytest.raises(ValueError, match="2021 to 2030"):
        rt.check_prereg(short)


def test_missing_run_file_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="missing"):
        rt.load_arm(tmp_path, rt.OFF)


def test_horizons_and_seeds_are_fixed() -> None:
    assert rt.HORIZONS == (96, 192, 336, 720) and rt.SEEDS == tuple(range(2021, 2031))
    assert "--horizons" not in Path(rt.__file__).read_text() and "--seeds" not in Path(rt.__file__).read_text()
