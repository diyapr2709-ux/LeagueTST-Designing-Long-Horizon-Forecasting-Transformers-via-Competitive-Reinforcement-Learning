"""scripts/rl4_cost.py's ladder and SU order, and scripts/rl4_pick_count.py (config ids only)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import rl4_cost as C  # noqa: E402
import rl4_pick_count as K  # noqa: E402

MEASURE = {"t_G_rollout": 300.0, "t_G_train": 200.0, "t_L_rollout": 400.0, "t_L_train": 200.0, "t_E": 100.0,
           "t_F": 60.0, "t_V": 20.0, "t_D": 20.0, "t_H": 30.0, "H_smoke": 2.0, "R": 8000, "n_V": 16, "n_HPOB": 50,
           "cards": {"smoke": "a100", "sft": "a100", "train": "a100", "gate": "a100", "deploy": "v100"}}
CAPS = {"su_cap": 1e9, "concurrent_gpus": 4, "hours_to_window_end": 1e6, "a43_table_su_per_config": [0.5] * 4}


def caps_at(su):
    return {**CAPS, "su_cap": su}


def test_a_projection_within_its_caps_needs_no_cut():
    out = C.ladder(MEASURE, CAPS)
    assert out["passed"] and out["steps_applied"] == [] and out["outcome"] == "fits"
    row = out["rows"][0]
    assert row["su"]["deploy"] == pytest.approx(2 * row["gpu_hours"]["deploy"] * 12)
    assert row["su_tables"] == pytest.approx(2 * 4 * 296 * 0.5)


def test_the_ladder_stops_at_the_first_passing_step_and_never_touches_protected_values():
    totals = [C.project(MEASURE, CAPS, plan)["su_total"] for plan in
              [C.Plan()] + [C.apply(C.Plan(), s) for s in C.LADDER[:1]]]
    cap = (totals[0] + totals[1]) / 2
    out = C.ladder(MEASURE, caps_at(cap))
    assert out["steps_applied"] == ["uniform_3_policies"] and out["outcome"] == "fits after step 1"
    plan = C.Plan()
    for step in C.LADDER:
        plan = C.apply(plan, step)
        assert (plan.league, plan.grpo, plan.sft) == (5, 5, 5)
    assert plan == C.Plan(uniform=3, shuffled=0, train_fraction=0.5, searches=8, inner_epochs=1, updates=100,
                          tables=16)


def test_past_step_7_attempt_4_is_not_run_for_compute():
    out = C.ladder(MEASURE, caps_at(1.0))
    assert out["steps_applied"] == list(C.LADDER) and not out["passed"]
    assert out["outcome"] == "not run for compute"
    with pytest.raises(ValueError, match="measured"):
        C.ladder({k: v for k, v in MEASURE.items() if k != "t_D"}, CAPS)


def test_su_cut_order_cuts_in_order_and_never_the_core():
    counts = {"core": {"ETTh1": 100}, "random_2x_pg_portfolio": {"ETTh1": 50}, "budget_10": {"ETTh1": 40},
              "ili": {"ILI": 30}}
    c_pick = {"ETTh1": 1.0, "ILI": 0.5}
    full = 4 * (100 + 50 + 40) + 4 * 30 * 0.5
    assert C.su_cut_order(counts, c_pick, full)["rows"][-1]["cut"] == []
    out = C.su_cut_order(counts, c_pick, full - 1)
    assert out["passed"] and out["rows"][-1]["cut"] == ["random_2x_pg_portfolio"]
    out = C.su_cut_order(counts, c_pick, 4 * 100 - 1)
    assert out["rows"][-1]["seeds"] == 2 and "core" not in out["rows"][-1]["cut"] and out["passed"]
    assert C.su_cut_order(counts, c_pick, 1.0)["outcome"] == "primary not run for budget"


def test_pick_count_reads_config_ids_only(tmp_path):
    rows = [{"arm": "grpo_v3", "table_id": "ETTh1_T336", "picks": {"25.0": "c1", "50.0": "c2"}, "value": 0.4},
            {"arm": "tpe", "table_id": "ETTh1_T336", "picks": {"25.0": "c1", "50.0": "c3"}},
            {"arm": "random_2x", "table_id": "ETTh1_T336", "picks": {"25.0": "c3", "50.0": None}},
            {"arm": "grpo_v3", "table_id": "ILI_T24", "picks": {"25.0": "c1", "50.0": "c1"}}]
    categories = {"grpo_v3": "core", "tpe": "core", "random_2x": "random_2x_pg_portfolio"}
    (tmp_path / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "cat.json").write_text(json.dumps(categories))
    counts = K.main(["--records", str(tmp_path / "runs.jsonl"), "--categories", str(tmp_path / "cat.json"),
                     "--out", str(tmp_path / "counts.json")])
    assert counts == {"core": {"ETTh1_T336": 3, "ILI_T24": 1}}
    assert "0.4" not in (tmp_path / "counts.json").read_text()
    with pytest.raises(ValueError):
        K.count_picks(rows[:1], {"grpo_v3": "picks"})
