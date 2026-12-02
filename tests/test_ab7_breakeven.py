"""AB7 part 2 (scripts/ablations/breakeven.py): Delta* from the E3 harness, the check against E3's random runs, the
advantage signs, the sentence rule, SU by job id, and that no folder path from the inputs reaches the output."""

from __future__ import annotations

import json
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "ablations"))

import breakeven  # noqa: E402
import picks  # noqa: E402  (breakeven's common puts scripts/ on the path)

from leaguetst.search import configs_by_id  # noqa: E402
from leaguetst.search.replay import (  # noqa: E402
    Space, Table, no_incumbent_value, random_search, regret_from_trace, run_method,
)
from replay import observation_noise  # noqa: E402  (scripts/replay.py, the E3 harness)

TARGETS = (("ETTh1", 336, "ILI"), ("ILI", 24, "ETTh1"))
JOBS = {"ILI": ("rl-20261130-135124-e4b-w1-ILI", "rl-20261130-135237-e4b-w2-ILI"),
        "ETTh1": ("rl-20261130-135218-e4b-w1-ETTh1", "rl-20261130-135239-e4b-w2-ETTh1")}
SU = {"rl-20261130-135124-e4b-w1-ILI": 80.0, "rl-20261130-135237-e4b-w2-ILI": 30.0,
      "rl-20261130-135218-e4b-w1-ETTh1": 120.0, "rl-20261130-135239-e4b-w2-ETTh1": 40.0,
      "rl-20261201-161944-pick-ETTh1": 5.0}
# S_g in the synthetic repository; none2 on ILI is large enough to run past the whole synthetic table at K = 1.
E4B_EPOCHS = {"ETTh1": {"league2": 1000.0, "league_e4": 1100.0, "none2": 1050.0, "norelabel2": 990.0},
              "ILI": {"league2": 1200.0, "league_e4": 1300.0, "none2": 3000.0, "norelabel2": 1250.0}}
E4_EPOCHS = {"ETTh1": {"league": 1310.0, "none": 1290.0}, "ILI": {"league": 1150.0, "none": 1140.0, "uniform": 1160.0}}
ROWS = {"ILI": {"league2": {"mean_diff": 0.002, "low": -0.001, "high": 0.005},
                "league_e4": {"mean_diff": -0.010, "low": -0.015, "high": -0.005}},
        "ETTh1": {"league2": {"mean_diff": -0.004, "low": -0.012, "high": 0.003},
                  "league_e4": {"mean_diff": -0.020, "low": -0.030, "high": -0.010}}}
DECOYS = ("decoy-records-folder", "decoy-scratch-name")


def ledger_rows(dataset: str, horizon: int, ids: list[str]) -> list[dict]:
    """ILI: three seeds per config; ETTh1: one seed, three for the first ten (so its lookups get noise, as E3's)."""
    rng = np.random.default_rng(1 if dataset == "ILI" else 2)
    rows = []
    for i, cid in enumerate(ids):
        quality = 0.3 + 0.002 * (i % 37) + rng.normal(0, 0.003)
        seeds = (2021, 2022, 2023) if dataset == "ILI" or i < 10 else (2021,)
        for seed in seeds:
            n = int(rng.integers(10, 31))
            curve = [quality + rng.normal(0, 0.002) + 0.05 / (e + 1) for e in range(n)]
            rows.append({"item": "E1", "dataset": dataset, "horizon": horizon, "seed": seed, "config_id": cid,
                         "best_val_mse": min(curve), "val_curve": curve, "train_curve": curve, "epochs_run": n,
                         "model_config": {}, "device": "cuda", "gpu": "NVIDIA A10", "row_id": f"E1-{dataset}-{seed}-{cid}"})
    return rows


def training_record(job: str, run: str, source: str) -> dict:
    adapter = f"/scratch/{DECOYS[1]}/user/x/runs/rl/{job}/task_0/out/adapters/{run}/adapter"
    return {"adapter": adapter, "job": {"run_name": run, "dataset": source}, "env": {"host": f"node1.{DECOYS[1]}.edu"}}


@pytest.fixture
def fake_repo(tmp_path: Path, monkeypatch) -> Path:
    ids = sorted(configs_by_id())[:120]
    rows, analysis, diagnosis = [], {"targets": {}, "descriptive": []}, {"training": {}}
    for target, horizon, source in TARGETS:
        table_rows = ledger_rows(target, horizon, ids)
        rows += table_rows
        table = Table(table_rows)
        space, noise = Space(table.ids), observation_noise(table)
        runs = [{"method": "random", "seed": s, "noise_sd": noise,
                 "trace": run_method(random_search, table, space, 3000, s, noise).trace} for s in range(30)]
        runs += [{"method": "re", "seed": s, "noise_sd": noise, "trace": [[30, ids[0]]]} for s in range(30)]
        folder = tmp_path / "results" / "search" / "E3" / f"{target}_T{horizon}"
        folder.mkdir(parents=True)
        (folder / "cpu_runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs))

        epochs = {f"grpo_{a}_from_{source}": v for a, v in E4B_EPOCHS[target].items()}
        epochs[f"grpo_league_from_{source}"] = E4_EPOCHS[source]["league"]
        analysis["targets"][target] = {"source_epochs": epochs}
        diagnosis["training"][source] = {arm: {"training_epochs_per_policy": v, "policies": 10}
                                         for arm, v in E4_EPOCHS[source].items()}
        for arm, pi in ROWS[target].items():
            name = (f"{target} T{horizon} grpo_league2_from_{source} vs random fresh@25+50" if arm == "league2"
                    else f"{target} T{horizon} random vs grpo_league_e4_from_{source} fresh@25+50")
            analysis["descriptive"].append({"name": name, "p": 0.25, "paired_interval": {**pi, "n": 20}})
        analysis["descriptive"].append({"name": f"{target} T{horizon} random vs tpe fresh@25+50", "p": 0.5,
                                        "paired_interval": {"mean_diff": 9.0, "low": 8.0, "high": 10.0, "n": 20}})

        w1, w2 = JOBS[target]
        records = [training_record(w1, f"grpo_{arm}_{source}_seed{seed}", source)
                   for arm in ("league2", "league_e4", "none2", "norelabel2") for seed in (100, 101)]
        records += [training_record(w2, f"grpo_{arm}_{source}_seed110", source) for arm in ("league2", "league_e4")]
        for part, chunk in (("s0-1", records[:8]), ("s10-11", records[8:])):
            path = tmp_path / "results" / "e4b" / "search" / f"{target}_T{horizon}" / part / "training.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(r) + "\n" for r in chunk))
    (tmp_path / "results" / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "results" / "e4b" / "analysis.json").write_text(json.dumps(analysis))
    (tmp_path / "results" / "e4b" / "diagnosis.json").write_text(json.dumps(diagnosis))

    jobs = tmp_path / "results" / DECOYS[0]
    for job, su in SU.items():
        (jobs / job).mkdir(parents=True)
        (jobs / job / "jm_verify.json").write_text(json.dumps({"su_used": su, "checks": []}))
    (jobs / "notes").mkdir()
    (jobs / "notes" / "x_verify.json").write_text(json.dumps({"su_used": 999.0}))
    for path in (*breakeven.HARNESS_FILES, "scripts/ablations/headroom.py"):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / path, tmp_path / path)
    monkeypatch.setattr(breakeven, "ROOT", tmp_path)
    monkeypatch.setattr(picks, "ROOT", tmp_path)
    return tmp_path


def jobs_dir(repo: Path) -> Path:
    return repo / "results" / DECOYS[0]


# definitions, on the synthetic repository

def test_delta_star_is_the_e3_harness_regret_drop(fake_repo):
    result = breakeven.compute(jobs_dir(fake_repo))
    for target, horizon, source in TARGETS:
        out = result["tables"][f"{target}_T{horizon}"]
        rows = picks.ledger("E1", target, horizon)
        table = Table(rows)
        space, noise, sd = Space(table.ids), observation_noise(table), breakeven.POOLED_SD[target]
        fallback = no_incumbent_value(table)
        oracles = [run_method(random_search, table, space, 10_000, s, noise) for s in range(30)]

        def mean_regret(epochs: float) -> float:
            return float(np.mean([regret_from_trace(o.trace, table, epochs, fallback, o.seed)[0] for o in oracles]))

        arms = out["arms"]
        expected = {f"grpo_{a}_from_{source}" for a in E4_EPOCHS[source]} | {
            f"grpo_{a}_from_{source}" for a in E4B_EPOCHS[target]}
        assert set(arms) == expected
        for method, arm in arms.items():
            for b in (25, 50):
                for k in (1, 10, 100):
                    cell = arm["delta_star"][str(b)][str(k)]
                    budget = b * 30 + arm["s_g"] / k
                    assert cell["budget_epochs"] == budget
                    assert cell["extra_full_runs"] == pytest.approx(arm["s_g"] / (30 * k))
                    assert cell["delta"] == pytest.approx((mean_regret(b * 30) - mean_regret(budget)) / sd, abs=1e-12)
                    assert cell["interval_info"]["enters_no_rule"] is True
                    assert len(cell["per_seed"]) == 30
            for k in (1, 10, 100):
                assert arm["d_mean_over_b"][str(k)] == pytest.approx(
                    np.mean([arm["delta_star"][str(b)][str(k)]["delta"] for b in (25, 50)]))
        assert out["e3_check"]["trace_prefix_equal_to_full_runs"] == 100
        assert out["pooled_seed_sd"] == breakeven.POOLED_SD[target]
        assert out["scoring"].startswith("in-sample" if target == "ETTh1" else "held out")


def test_s_g_comes_from_the_registered_files(fake_repo):
    tables = breakeven.compute(jobs_dir(fake_repo))["tables"]
    for target, horizon, source in TARGETS:
        arms = tables[f"{target}_T{horizon}"]["arms"]
        for arm, value in E4_EPOCHS[source].items():
            assert arms[f"grpo_{arm}_from_{source}"]["s_g"] == value
            assert arms[f"grpo_{arm}_from_{source}"]["study"] == "E4"
        for arm, value in E4B_EPOCHS[target].items():
            assert arms[f"grpo_{arm}_from_{source}"]["s_g"] == value
            assert arms[f"grpo_{arm}_from_{source}"]["study"] == "E4b"


def test_capped_values_are_labelled(fake_repo):
    arms = breakeven.compute(jobs_dir(fake_repo))["tables"]["ILI_T24"]["arms"]
    none2 = arms["grpo_none2_from_ETTh1"]["delta_star"]
    assert none2["50"]["1"]["capped_seeds"] == 30  # 1,500 + 3,000 epochs is past the whole synthetic table
    assert none2["25"]["100"]["capped_seeds"] == 0


def test_advantage_signs_and_sentences(fake_repo):
    tables = breakeven.compute(jobs_dir(fake_repo))["tables"]
    for target, horizon, source in TARGETS:
        arms, sd = tables[f"{target}_T{horizon}"]["arms"], breakeven.POOLED_SD[target]
        league2 = arms[f"grpo_league2_from_{source}"]["advantage"]
        pi = ROWS[target]["league2"]
        assert league2["sd_units"] == pytest.approx({"value": -pi["mean_diff"] / sd, "low": -pi["high"] / sd,
                                                     "high": -pi["low"] / sd})
        assert league2["row"] == f"{target} T{horizon} grpo_league2_from_{source} vs random fresh@25+50"
        league_e4 = arms[f"grpo_league_e4_from_{source}"]["advantage"]
        pi = ROWS[target]["league_e4"]
        assert league_e4["sd_units"] == pytest.approx({"value": pi["mean_diff"] / sd, "low": pi["low"] / sd,
                                                       "high": pi["high"] / sd})
        assert league_e4["label"] == "different endpoint, same unit"
        for method, arm in arms.items():
            if arm["advantage"] is None:
                assert arm["sentence"] is None
                continue
            u, d = arm["advantage"]["sd_units"]["high"], {k: arm["d_mean_over_b"][str(k)] for k in (1, 10, 100)}
            if u < d[100]:
                assert arm["sentence"]["text"] == breakeven.BELOW
            else:
                reached = [k for k in (1, 10, 100) if u >= d[k]]
                assert arm["sentence"]["reached"] == reached and 100 in reached
        assert {m for m, a in arms.items() if a["advantage"]} == {f"grpo_league2_from_{source}",
                                                                   f"grpo_league_e4_from_{source}"}


def test_su_by_job_id(fake_repo):
    su = breakeven.compute(jobs_dir(fake_repo))["su"]
    assert set(su["jobs"]) == set(SU)  # the "notes" folder is not a job id and is skipped
    assert su["jobs"]["rl-20261130-135124-e4b-w1-ILI"] == {"su": 80.0, "policies_trained": 8, "su_per_policy": 10.0}
    assert su["jobs"]["rl-20261130-135237-e4b-w2-ILI"]["su_per_policy"] == 15.0
    assert "su_per_policy" not in su["jobs"]["rl-20261201-161944-pick-ETTh1"]
    ili = su["per_arm"]["ILI_T24"]
    assert ili["grpo_league2_from_ETTh1"]["su_per_policy"] == pytest.approx((10 + 10 + 15) / 3)
    assert ili["grpo_none2_from_ETTh1"]["su_per_policy"] == 10.0
    assert su["hardware"] == "hpc"


def test_no_input_folder_name_reaches_the_outputs(fake_repo):
    result = breakeven.compute(jobs_dir(fake_repo))
    text = json.dumps(result) + breakeven.summary_md(result)
    for decoy in DECOYS:
        assert decoy not in text
    assert "/scratch/" not in text and ".edu" not in text
    assert all(breakeven.JOB_ID.fullmatch(job) for job in result["provenance"]["job_records_sha256"])


def test_summary_carries_the_critic_caveats(fake_repo):
    """Critic REVISE item 1: descriptive-row header with p, job-average SU header, per-arm and per-target lines."""
    result = breakeven.compute(jobs_dir(fake_repo))
    md = breakeven.summary_md(result)
    assert breakeven.ADVANTAGE_HEADER in md and "| sign-flip p |" in md and breakeven.SU_HEADER in md
    assert "registered E4b row" not in md
    for table in result["tables"].values():
        line = breakeven.target_line(table)
        assert line in md and f"{table['random_search']['25']['regret_sd']:.3f} at 25" in line
        for method, arm in table["arms"].items():
            if arm["sentence"]:
                assert f"{method}: point estimate {breakeven._f(arm['advantage']['sd_units']['value'])}" in md
                assert f"upper end {breakeven._f(arm['sentence']['u'])} with D(K)" in md


def test_sentence_lines_name_the_point_estimate_and_a_negative_break_even():
    arm = {"sentence": {"u": 0.65}, "advantage": {"sd_units": {"value": -0.095}},
           "d_mean_over_b": {"1": -0.08, "10": 0.06, "100": 0.043}}
    assert breakeven.sentence_lines({"arms": {"grpo_x": arm, "grpo_y": {"sentence": None}}}) == [
        "grpo_x: point estimate -0.095 is below D(K) at K = 1, 10, 100; the sentence compares only the interval's "
        "upper end +0.650 with D(K).",
        "D(K) is negative at K = 1: any upper end above it reaches that K, even when the whole interval lies below zero.",
    ]
    arm["advantage"]["sd_units"]["value"], arm["d_mean_over_b"]["1"] = 0.07, 0.10
    assert breakeven.sentence_lines({"arms": {"grpo_x": arm}}) == [
        "grpo_x: point estimate +0.070 is below D(K) at K = 1; the sentence compares only the interval's upper end "
        "+0.650 with D(K)."]


def test_main_writes_both_outputs(fake_repo):
    assert breakeven.main(["--jobs", str(jobs_dir(fake_repo))]) == 0
    result = json.loads((fake_repo / breakeven.OUTPUT).read_text())
    assert result["descriptive"] is True and result["post_hoc"] is True
    summary = (fake_repo / breakeven.SUMMARY).read_text()
    assert summary.startswith("# AB7 part 2") and summary == breakeven.summary_md(result)  # regenerable from the JSON


# the stops

def test_a_replay_that_differs_from_e3_stops(fake_repo):
    path = fake_repo / "results" / "search" / "E3" / "ILI_T24" / "cpu_runs.jsonl"
    runs = [json.loads(line) for line in path.read_text().splitlines()]
    runs[3]["trace"][1][1] = runs[3]["trace"][0][1]
    path.write_text("".join(json.dumps(r) + "\n" for r in runs))
    with pytest.raises(ValueError, match="seed 3: the replayed trace differs"):
        breakeven.compute(jobs_dir(fake_repo))


def test_a_noise_that_differs_from_e3_stops(fake_repo):
    path = fake_repo / "results" / "search" / "E3" / "ETTh1_T336" / "cpu_runs.jsonl"
    runs = [json.loads(line) for line in path.read_text().splitlines()]
    runs[0]["noise_sd"] += 1e-9
    path.write_text("".join(json.dumps(r) + "\n" for r in runs))
    with pytest.raises(ValueError, match="noise_sd"):
        breakeven.compute(jobs_dir(fake_repo))


def test_e4_league_must_match_the_diagnosis(fake_repo):
    path = fake_repo / "results" / "e4b" / "diagnosis.json"
    diagnosis = json.loads(path.read_text())
    diagnosis["training"]["ILI"]["league"]["training_epochs_per_policy"] += 0.5
    path.write_text(json.dumps(diagnosis))
    with pytest.raises(ValueError, match="does not equal the diagnosis value"):
        breakeven.compute(jobs_dir(fake_repo))


def test_a_job_without_a_record_stops(fake_repo):
    shutil.rmtree(jobs_dir(fake_repo) / "rl-20261130-135237-e4b-w2-ILI")
    with pytest.raises(ValueError, match="no verified record"):
        breakeven.compute(jobs_dir(fake_repo))


# the sentence rule and the registered text

@pytest.mark.parametrize("u, d, text, reached, flag", [
    (0.04, {1: 0.9, 10: 0.3, 100: 0.05}, "below", [], []),
    (0.05, {1: 0.9, 10: 0.3, 100: 0.05}, "reaches", [100], []),        # equal to D(100) is not below it
    (0.50, {1: 0.9, 10: 0.3, 100: 0.05}, "reaches", [10, 100], []),
    (1.00, {1: 0.9, 10: 0.3, 100: 0.05}, "reaches", [1, 10, 100], []),
    (0.04, {1: 0.9, 10: 0.01, 100: 0.05}, "below", [], [10]),          # not monotone in K: flagged, sentence stands
])
def test_sentence_rule(u, d, text, reached, flag):
    out = breakeven.sentence(u, d)
    assert out["reached"] == reached and out["not_monotone_flag"] == flag
    if text == "below":
        assert out["text"] == breakeven.BELOW
    else:
        assert out["text"] == breakeven.reaches(reached)


def test_sentences_are_the_registered_text_verbatim():
    text = " ".join((ROOT / "docs" / "prereg_ablations.md").read_text().split())
    assert f'"{breakeven.BELOW}"' in text
    assert '"reaches the in-table break-even at K = <list> (different endpoints, descriptive)"' in text
    assert breakeven.reaches([10, 100]) == "reaches the in-table break-even at K = 10, 100 (different endpoints, descriptive)"


# the repository

@pytest.mark.skipif(not (ROOT / "results" / "ledger.jsonl").exists(), reason="needs the committed ledger")
def test_on_the_repository(tmp_path):
    jobs = tmp_path / "records"
    for target, horizon, source in TARGETS:
        by_arm, _ = breakeven.trained_policies(target, horizon, source)
        for job in {j for runs in by_arm.values() for j in runs.values()}:
            (jobs / job).mkdir(parents=True, exist_ok=True)
            (jobs / job / "jm_verify.json").write_text(json.dumps({"su_used": 100.0}))
    result = breakeven.compute(jobs)
    assert set(result["tables"]) == {"ETTh1_T336", "ILI_T24"}
    ili, etth1 = result["tables"]["ILI_T24"], result["tables"]["ETTh1_T336"]
    assert len(ili["arms"]) == 6 and len(etth1["arms"]) == 7
    assert ili["scoring"].startswith("held out") and etth1["scoring"].startswith("in-sample")
    for table in (ili, etth1):
        assert table["e3_check"]["seeds"] == 30 and table["configs"] == 2368
        for arm in table["arms"].values():
            assert all(math.isfinite(c["delta"]) for cells in arm["delta_star"].values() for c in cells.values())
    assert set(result["su"]["jobs"]) == {j for j in result["su"]["jobs"] if re.fullmatch(breakeven.JOB_ID, j)}
    text = json.dumps(result)
    assert "/scratch/" not in text and ".edu" not in text and str(tmp_path) not in text
