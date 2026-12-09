"""scripts/rl4_power.py: common random numbers keep the levels ordered, and the detectable difference has 80% power."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import rl4_power as P  # noqa: E402


def test_the_looser_level_never_has_less_power_and_power_rises_with_the_effect():
    draws = P.Draws(300, 1000, 200, 1)
    for delta in (0.0, 0.2, 0.4, 0.6):
        rates = P.credited(delta, 1.0, 0.0, draws)
        assert rates[0.00625] <= rates[0.0125]
    assert P.credited(0.0, 1.0, 0.0, draws)[0.0125] <= 0.02 and P.credited(0.8, 1.0, 0.0, draws)[0.0125] >= 0.8
    assert P.credited(0.5, 1.0, 0.5, draws)[0.0125] < P.credited(0.5, 1.0, 0.0, draws)[0.0125]


def test_the_detectable_difference_has_80_percent_power_on_fresh_draws():
    found = P.detectable(1.0, 0.0, 0.00625, P.Draws(600, 1000, 200, 2))
    fresh = P.credited(found, 1.0, 0.0, P.Draws(600, 1000, 200, 3))[0.00625]
    assert abs(fresh - 0.8) < 0.07
    assert P.detectable(1.0, 0.0, 0.0125, P.Draws(600, 1000, 200, 2)) <= found


def test_power_record_carries_the_robust_sd(tmp_path):
    e4b = {"ETTh1": {"pooled_seed_sd": 0.01, "pairs": {"a - b": {"sd_diff": 0.004}, "c - d": {"sd_diff": 0.006}}}}
    (tmp_path / "e4b.json").write_text(json.dumps(e4b))
    body = P.main(["--e4b", str(tmp_path / "e4b.json"), "--sims", "80", "--flips", "500", "--resamples", "100",
                   "--robust-sd", "0.008", "--out", str(tmp_path / "power.json")])
    assert json.loads((tmp_path / "power.json").read_text()) == body and body["git_hash"]
    assert len(body["rows"]) == 12 and body["common_random_numbers"]
    for row in body["rows"]:
        if row["detectable_raw_mse"] is not None:
            assert row["detectable_robust_sd"] == pytest.approx(row["detectable_raw_mse"] / 0.008)
    by = {(r["pair_sd"], r["between_policy_sd_pooled"], r["level"]): r["detectable_raw_mse"] for r in body["rows"]}
    for (name, sd, level), value in by.items():
        if level == 0.0125 and value is not None and by[(name, sd, 0.00625)] is not None:
            assert value <= by[(name, sd, 0.00625)]
