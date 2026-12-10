"""scripts/rl4_cost.py (A42.14 with W1) and scripts/rl4_pick_count.py (config ids only, by arm, target and budget)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import rl4_cost as C  # noqa: E402
import rl4_pick_count as K  # noqa: E402

A100 = {"t_G_rollout2": 60.0, "t_G_group": 10.0, "t_L_rollout2": 80.0, "t_L_group": 10.0, "t_V": 20.0, "t_F": 60.0,
        "t_D": 20.0, "t_H": 30.0, "r": 48.0}
H100 = {k: v / 2.5 for k, v in A100.items() if k != "r"} | {"r": 144.0}
M = {"R": 8000, "n_V": 16, "n_HPOB": 50, "H_smoke": 3.0, "C_train": 1e9, "hours_to_window_end": 1e6,
     "a43_table_su_per_config": [0.4] * 4}


def test_conversions_t_e_and_su_gpu_without_the_smoke_or_tables():
    plan = C.Plan()
    assert C.update_seconds(A100, "G", plan) == pytest.approx(60 * 20 + 10 * 32)
    hours = C.stage_hours(A100, M, plan)
    assert hours["gate"] == pytest.approx(16 * 4 * (3 + 2 * 24) * 20 / 3600)
    t_g, t_l, t_e = 60 * 20 + 10 * 32, 80 * 20 + 10 * 32, 32 * 20
    assert hours["train"] == pytest.approx((8 * (150 * t_g + 15 * t_e) + 10 * (150 * t_l + 15 * t_e)) / 3600)
    row = C.project({"a100": A100}, M, plan)
    assert row["su_gpu"] == pytest.approx(2 * 48 * sum(hours.values()))
    assert row["h_total"] == pytest.approx(2 * (3.0 + sum(hours.values())))
    out = C.ladder({"a100": A100}, M)
    assert out["su_tables"] == pytest.approx(2 * 4 * 296 * 0.4) and out["su_tables_fits"]
    assert not C.ladder({"a100": A100}, {**M, "a43_table_su_per_config": [0.5] * 4})["su_tables_fits"]


def test_each_stage_takes_its_cheapest_eligible_card():
    cheap_h100 = {k: v / 4 for k, v in A100.items() if k != "r"} | {"r": 144.0}
    assert set(C.project({"a100": A100, "h100": H100}, M, C.Plan())["cards"].values()) == {"a100"}
    assert set(C.project({"a100": A100, "h100": cheap_h100}, M, C.Plan())["cards"].values()) == {"h100"}


def test_the_ladder_stops_at_the_first_passing_step_and_never_touches_protected_values():
    first = C.project({"a100": A100}, M, C.Plan())["su_gpu"]
    second = C.project({"a100": A100}, M, C.apply(C.Plan(), C.LADDER[0]))["su_gpu"]
    out = C.ladder({"a100": A100}, {**M, "C_train": (first + second) / 2})
    assert out["steps_applied"] == ["uniform_3_policies"] and out["outcome"] == "fits after step 1"
    plan = C.Plan()
    for step in C.LADDER:
        plan = C.apply(plan, step)
        assert (plan.league, plan.grpo, plan.sft) == (5, 5, 5)
    out = C.ladder({"a100": A100}, {**M, "C_train": 1.0})
    assert out["steps_applied"] == list(C.LADDER) and out["outcome"] == "not run for compute"
    with pytest.raises(ValueError, match="measured"):
        C.ladder({"a100": {k: v for k, v in A100.items() if k != "t_D"}}, M)


def test_c_train_from_a_fixture_registry():
    registry = [{"event": "submit", "name": "rl-xt-pilot", "worst_su": 60.0},
                {"event": "fetch", "name": "rl-xt-pilot", "su_used": 40.0},
                {"event": "submit", "name": "rl-rq3x-1", "worst_su": 100.0},
                {"event": "submit", "name": "arch-round-3", "worst_su": 300.0},
                {"event": "fetch", "name": "arch-round-3", "su_used": 250.0}]
    out = C.c_train(registry, balance=1e9)
    assert out["S_spent"] == pytest.approx(40 + 100 + 250) and out["B_XT"] == pytest.approx(1500 - 40)
    assert out["B_RQ3X"] == pytest.approx(400) and out["C_train"] == pytest.approx(4000 - 390 - 1460 - 400 - 1000)
    assert C.c_train(registry, balance=100.0)["C_train"] == 100.0
    assert C.c_train(registry, balance=1e9, xt_committed_outstanding=200.0)["B_XT"] == 200.0
    assert C.c_train(registry + [{"event": "external", "name": "x", "worst_su": 900.0}], 1e9)["outcome"] == \
        "not run for compute"


def test_h100_smoke_rule():
    def a100(failed_b=False, failed_c=False, passed=True, rows=()):
        return {"failed_b": failed_b, "failed_c": failed_c, "ladder": {"passed": passed, "rows": list(rows)}}

    assert C.h100_smoke_needed(a100(failed_b=True), 100.0)
    assert C.h100_smoke_needed(a100(passed=False, rows=[{"fits_su": True, "fits_time": False, "su_gpu": 900}]), 100)
    assert C.h100_smoke_needed(a100(passed=False, rows=[{"fits_su": False, "fits_time": True, "su_gpu": 140}]), 100)
    assert not C.h100_smoke_needed(a100(passed=False, rows=[{"fits_su": False, "fits_time": True, "su_gpu": 160}]), 100)
    assert C.h100_smoke_needed(a100(rows=[{"su_gpu": 140}, {"su_gpu": 90}]), 100.0)
    assert not C.h100_smoke_needed(a100(rows=[{"su_gpu": 90}]), 100.0)


def test_su_cut_order_and_the_pick_count_by_arm_target_and_budget(tmp_path):
    rows = [{"arm": "grpo_v3", "table_id": "ETTh1_T336", "picks": {"10.0": "c9", "25.0": "c1", "50.0": "c2"},
             "value": 0.4},
            {"arm": "grpo_v3", "table_id": "ILI_T24", "picks": {"25.0": "c1", "50.0": "c3"}},
            {"arm": "random_2x", "table_id": "ETTh1_T336", "picks": {"25.0": "c4", "50.0": "c2"}},
            {"arm": "claude_anon", "table_id": "ETTh1_T336", "picks": {"25.0": "c5", "50.0": None}}]
    families = {"grpo_v3": "core", "random_2x": "random_2x_pg_portfolio", "claude_anon": "claude_fable"}
    (tmp_path / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "arms.json").write_text(json.dumps(families))
    (tmp_path / "reused.json").write_text(json.dumps([["c3", "ILI_T24", 4001], ["c3", "ILI_T24", 4002]]))
    counts = K.main(["--records", str(tmp_path / "runs.jsonl"), "--arms", str(tmp_path / "arms.json"),
                     "--reused", str(tmp_path / "reused.json"), "--out", str(tmp_path / "counts.json")])
    def cell(n, r=0):
        return {"configs": n, "reused_rows": r}

    assert counts == {"core": {"ETTh1_T336": cell(2)}, "budget_10": {"ETTh1_T336": cell(1)},
                      "ili": {"ILI_T24": cell(2, 2)}, "random_2x_pg_portfolio": {"ETTh1_T336": cell(1)},
                      "claude_fable": {"ETTh1_T336": cell(1)}}
    assert "0.4" not in (tmp_path / "counts.json").read_text()
    c_pick = {"ETTh1_T336": 1.0, "ILI_T24": 0.5}
    full = 4 * (2 + 1 + 1 + 1) + (4 * 2 - 2) * 0.5
    assert C.su_cut_order(counts, c_pick, full)["rows"][0]["su"] == pytest.approx(full)
    out = C.su_cut_order(counts, c_pick, full - 4)
    assert out["passed"] and out["rows"][-1]["cut"] == ["random_2x_pg_portfolio"]
    out = C.su_cut_order(counts, c_pick, 4 * 2 + 3)
    assert out["rows"][-1]["cut"] == ["random_2x_pg_portfolio", "budget_10", "claude_fable"] and out["passed"]
    out = C.su_cut_order(counts, c_pick, 4 * 2)
    assert "ili" in out["rows"][-1]["cut"] and "core" not in out["rows"][-1]["cut"]
    with pytest.raises(ValueError, match="4001"):
        K.count_picks(rows, families, [("c3", "ILI_T24", 4003)])
    twice = K.count_picks(rows, families, [("c3", "ILI_T24", 4001), ("c3", "ILI_T24", 4001), ("c3", "ILI_T24", 4002)])
    assert twice["ili"]["ILI_T24"] == cell(2, 2)
    assert C.su_cut_order(counts, c_pick, 1.0)["outcome"] == "primary not run for budget"
    with pytest.raises(ValueError):
        K.count_picks(rows[:1], {"grpo_v3": "pick"})


def test_league_rivals_do_not_shrink_with_the_searches():
    plan = C.apply(C.Plan(), "searches_8")
    assert C.update_seconds(A100, "G", plan) == pytest.approx(60 * 20 * 0.5 + 10 * 32 * 0.5)
    assert C.update_seconds(A100, "L", plan) == pytest.approx(80 * 20 * (8 + 3) / 19 + 10 * 32 * 0.5)
