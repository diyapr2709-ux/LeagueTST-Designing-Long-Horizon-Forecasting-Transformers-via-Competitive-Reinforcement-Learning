"""scripts/ablations/tost.py (AB7 part 1, S1) on synthetic values and a toy table: the TOST decision and its wiring."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "ablations"))

import tost  # noqa: E402

# scripts/ablations/report.py is loaded under its own name: a plain "import report" collides with scripts/report.py,
# which tests/test_report_test_section.py imports first in a full run.
_spec = importlib.util.spec_from_file_location("ablations_report", ROOT / "scripts" / "ablations" / "report.py")
report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report)

from leaguetst.search import configs_by_id  # noqa: E402
from leaguetst.search.replay import Table  # noqa: E402


def noisy(mean: float, sd: float, n: int, seed: int) -> list[float]:
    return list(mean + sd * np.random.default_rng(seed).standard_normal(n))


# the three registered decision cases

def test_clearly_equivalent_is_bounded():
    a, b = noisy(0.50, 0.01, 30, 1), noisy(0.50, 0.01, 30, 2)
    t = tost.tost(a, b, margin=0.10)
    assert t["equivalent"] and t["p"] < 1e-6
    assert -0.10 < t["low"] and t["high"] < 0.10
    assert t["margin_needed"] < 0.10 and t["margin_ratio"] < 1
    assert t["interval"] == "90% Welch" and t["n"] == [30, 30]


def test_clearly_not_equivalent_shift_and_noise():
    # a shift larger than the margin: the upper one-sided test cannot reject "worse by at least the margin"
    a, b = noisy(1.00, 0.01, 30, 1), noisy(0.50, 0.01, 30, 2)
    shifted = tost.tost(a, b, margin=0.10)
    assert not shifted["equivalent"] and shifted["p_upper"] > 0.999 and shifted["p"] == shifted["p_upper"]
    assert shifted["low"] > 0.10
    # no shift but too few, too noisy values: not bounded, and the margin needed says by how much
    a, b = noisy(0.50, 0.30, 5, 3), noisy(0.50, 0.30, 5, 4)
    wide = tost.tost(a, b, margin=0.10)
    assert not wide["equivalent"] and wide["p"] > 0.05
    assert wide["margin_needed"] > 0.10 and wide["margin_ratio"] > 1
    assert wide["low"] < -0.10 or wide["high"] > 0.10


def test_margin_exactly_at_the_bound():
    a, b = noisy(0.52, 0.05, 12, 5), noisy(0.50, 0.05, 12, 6)
    first = tost.tost(a, b, margin=1.0)
    at = first["margin_needed"]  # |diff| + 90% half-width: the smallest margin that bounds this row
    exact = tost.tost(a, b, margin=at)
    assert exact["p"] == pytest.approx(0.05, abs=1e-9)
    assert max(abs(exact["low"]), abs(exact["high"])) == pytest.approx(at, abs=1e-12)
    assert tost.tost(a, b, margin=at * (1 + 1e-6))["equivalent"]
    assert not tost.tost(a, b, margin=at * (1 - 1e-6))["equivalent"]


# properties

def test_decision_matches_the_interval_and_is_symmetric():
    for seed in range(6):
        a, b = noisy(0.5 + 0.02 * seed, 0.05, 10, seed), noisy(0.5, 0.05, 15, 100 + seed)
        for margin in (0.02, 0.05, 0.1):
            t = tost.tost(a, b, margin)
            assert t["equivalent"] == (t["low"] > -margin and t["high"] < margin)
            assert t["p"] == max(t["p_lower"], t["p_upper"])
            flipped = tost.tost(b, a, margin)
            assert flipped["p"] == pytest.approx(t["p"]) and flipped["diff"] == pytest.approx(-t["diff"])


def test_zero_variance_and_bad_inputs():
    exact = tost.tost([0.5] * 5, [0.52] * 5, margin=0.05)
    assert exact["equivalent"] and exact["p"] == 0.0 and exact["se"] == 0.0
    assert not tost.tost([0.5] * 5, [0.6] * 5, margin=0.05)["equivalent"]
    with pytest.raises(ValueError):
        tost.tost([0.5, 0.6], [0.5, 0.6], margin=0.0)
    with pytest.raises(ValueError):
        tost.tost([0.5], [0.5, 0.6], margin=0.1)


def test_holm_group_is_conservative():
    rows = [{"comparison": f"c{i}", **tost.tost(noisy(0.5, 0.05, 8, i), noisy(0.5, 0.05, 8, 50 + i), 0.05 + 0.02 * i)} for i in range(5)]
    held = tost.holm_group(rows)
    for r in held:
        assert r["p_holm"] >= r["p"]
        assert not r["equivalent_holm"] or r["equivalent"]
    assert tost.holm_group([]) == []
    with pytest.raises(ValueError):
        tost.holm_group([{"comparison": "same", "p": 0.1}, {"comparison": "same", "p": 0.2}])


def test_anchor_guard_refuses_a_drifted_margin():
    assert tost.anchor("ILI", 0.009787) == pytest.approx(0.009787)
    assert tost.anchor("ETTh1", 0.013204) == pytest.approx(0.013204)
    with pytest.raises(SystemExit):
        tost.anchor("ILI", 0.0105)
    assert tost.PICK_MARGIN_EXPECTED == {"ILI": 0.0098, "ETTh1": 0.0132} and tost.AUC_MARGIN_SD == 1.0 and tost.ALPHA == 0.05


# rows on a toy table

@pytest.fixture(scope="module")
def table() -> Table:
    rng = np.random.default_rng(0)
    rows = []
    for cid, config in list(configs_by_id().items())[:40]:
        quality = 0.4 + 0.05 * (config.d_model == 16) + 0.02 * config.n_layers
        for seed in (2021, 2022, 2023):
            curve = list(quality * (1 + np.exp(-np.arange(1, 13) / 3)) + rng.normal(0, 0.005, 12))
            rows.append({"config_id": cid, "seed": seed, "val_curve": curve, "train_curve": [v * 0.8 for v in curve],
                         "best_val_mse": min(curve), "epochs_run": 12, "model_config": config.to_dict()})
    return Table(rows)


def toy_runs(table: Table, method: str, seeds: int, offset: int) -> list[dict]:
    ids = table.ids
    return [{"method": method, "seed": s, "trace": [[30 * (k + 1), ids[(s + offset + 3 * k) % len(ids)]] for k in range(4)]} for s in range(seeds)]


def test_auc_row_uses_by_seed_values(table):
    runs = toy_runs(table, "league", 10, 0) + toy_runs(table, "none", 10, 7)
    row = tost.auc_row("toy: league vs none", runs, "league", "none", table)
    a = [v for _, v in sorted(tost.by_seed(runs, "league", table).items())]
    b = [v for _, v in sorted(tost.by_seed(runs, "none", table).items())]
    direct = tost.tost(a, b, tost.AUC_MARGIN_SD)
    assert row["group"] == "b" and row["budget"] == "auc" and row["n"] == [10, 10] and row["margin"] == 1.0
    assert row["p"] == direct["p"] and row["equivalent"] == direct["equivalent"] and row["diff_sd"] == row["diff"]
    same = tost.auc_row("toy: league vs league", runs + toy_runs(table, "copy", 10, 0), "league", "copy", table)
    assert same["diff"] == 0.0 and same["equivalent"]


def test_pick_row_reports_in_both_units():
    margin = 0.0098
    row = tost.pick_row("ILI", "tpe", 50, noisy(0.220, 0.004, 30, 1), noisy(0.221, 0.004, 30, 2), margin)
    assert row["group"] == "a" and row["comparison"] == "ILI picks: tpe vs random @50" and row["unit"] == "validation MSE"
    assert row["margin"] == margin and row["margin_sd"] == 1.0
    assert row["diff_sd"] == pytest.approx(row["diff"] / margin) and row["margin_needed_sd"] == pytest.approx(row["margin_needed"] / margin)
    assert row["equivalent"]


# the report section

def toy_result(tmp_path: Path) -> dict:
    a = {"group": "a", "comparison": "ILI picks: tpe vs random @50", **tost.tost(noisy(0.220, 0.004, 30, 1), noisy(0.221, 0.004, 30, 2), 0.0098)}
    b = {"group": "b", "comparison": "E4 ILI AUC: league vs none", **tost.tost(noisy(3.0, 0.9, 10, 1), noisy(2.5, 0.9, 10, 2), 1.0)}
    rows = tost.holm_group([a]) + tost.holm_group([b])
    return {"status": tost.STATUS, "alpha": 0.05, "rows": rows,
            "margins": {"ILI picks (validation MSE)": 0.009787, "ETTh1 picks (validation MSE)": 0.013204, "ILI AUC (pooled seed-SD units)": 1.0},
            "provenance": {"script": "scripts/ablations/tost.py", "git_hash": "0" * 40, "script_sha256": "f" * 64}}


def test_report_section_absent_and_present(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "OUT", tmp_path)
    absent = "\n".join(report.tost_section())
    assert absent.startswith("## ST: equivalence bounds") and "Not computed" in absent
    (tmp_path / "TOST.json").write_text(json.dumps(toy_result(tmp_path)))
    text = "\n".join(report.tost_section())
    assert "ILI picks: tpe vs random @50" in text and "E4 ILI AUC: league vs none" in text
    assert "within one pooled seed SD" in text and "not evidence of a difference" in text and "never an RQ1 claim" in text
    assert "0.0098 MSE for the ILI picks" in text and "0.0132 MSE for the ETTh1 picks" in text and "1.0 SD for AUC" in text
    assert "equivalent performance" not in text
    assert "| bounded |" in text and "1 of 1 rows bounded" in text


def test_report_wires_the_section_after_power():
    source = (ROOT / "scripts/ablations/report.py").read_text()
    assert "power() + tost_section() + compute_section()" in source
