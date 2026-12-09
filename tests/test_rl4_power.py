"""scripts/rl4_power.py: monotone in the effect and the level, worse with policy spread, writes its record."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import rl4_power as P  # noqa: E402


def rate(delta, policy_sd=0.0, level=0.0125):
    return P.credited_rate(delta, 1.0, policy_sd, level, 150, 1000, 200, np.random.default_rng(0))


def test_credited_rate_rises_with_the_effect_and_falls_with_policy_spread():
    assert rate(0.0) <= 0.02 and rate(0.6) >= 0.8
    assert rate(0.4, level=0.00625) <= rate(0.4, level=0.0125) + 0.05
    assert rate(0.5, policy_sd=0.5) < rate(0.5)


def test_power_record_from_e4b_style_inputs(tmp_path):
    e4b = {"ETTh1": {"pooled_seed_sd": 0.01, "pairs": {"a - b": {"sd_diff": 0.004}, "c - d": {"sd_diff": 0.006}}}}
    (tmp_path / "e4b.json").write_text(json.dumps(e4b))
    body = P.main(["--e4b", str(tmp_path / "e4b.json"), "--sims", "60", "--flips", "500", "--resamples", "100",
                   "--robust-sd", "0.008", "--out", str(tmp_path / "power.json")])
    assert json.loads((tmp_path / "power.json").read_text()) == body and body["git_hash"]
    assert len(body["rows"]) == 2 * 3 * 2 and {r["level"] for r in body["rows"]} == {0.00625, 0.0125}
    row = next(r for r in body["rows"] if r["pair_sd"] == "median" and r["between_policy_sd_pooled"] == 0.0)
    assert row["detectable_raw_mse"] is not None
    assert row["detectable_pooled_sd"] == row["detectable_raw_mse"] / 0.01
    assert row["detectable_robust_sd"] == row["detectable_raw_mse"] / 0.008
