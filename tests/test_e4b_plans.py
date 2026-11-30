"""E4b plans and the paired statistics: arms, seeds, the frozen E4 arm, output places, exact sign-flip test."""

from __future__ import annotations

import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from leaguetst.architect import e4b_plans, runner
from leaguetst.eval.paired import paired_bootstrap, paired_permutation_test

ROOT = Path(__file__).resolve().parents[1]


def test_e4_records_get_host_and_every_start_is_logged(monkeypatch, tmp_path):
    """D4 and D7: the wrapper stamps E4's records without touching llm.py, and logs each job start."""
    pytest.importorskip("torch")
    from leaguetst.architect import llm, llm2

    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    monkeypatch.setattr(llm, "run_job", lambda kind, job: [{"method": job["method"], "seed": 0, "env": {"git_hash": "x"}}]
                        if kind == "search" else {"adapter": "a", "env": {"git_hash": "x"}})
    starts = tmp_path / "starts.jsonl"
    out = llm2.run_job("search", {"code": "e4", "method": "grpo_league_e4_from_ETTh1", "seeds": [0], "starts_log": str(starts)})
    assert out[0]["env"]["slurm_job_id"] == "4242" and out[0]["env"]["host"] and out[0]["env"]["git_hash"] == "x"
    rec = llm2.run_job("train", {"code": "e4", "run_name": "grpo_league_e4_ETTh1_seed100", "starts_log": str(starts)})
    assert rec["env"]["slurm_job_id"] == "4242"
    lines = [json.loads(line) for line in starts.read_text().splitlines()]
    assert [(x["kind"], x["run_name"]) for x in lines] == [("search", "grpo_league_e4_from_ETTh1:0"),
                                                           ("train", "grpo_league_e4_ETTh1_seed100")]


def plan(**kw):
    rows = [{"x": 1}]
    args = dict(adapters_root="/scratch/adapters", per_gpu=2, backend="test", device="cuda", rows_source=rows,
                rows_target=rows, noise_source=0.01, noise_target=0.0)
    args.update(kw)
    return e4b_plans.target_plan("ILI", ["league2", "league_e4", "none2"], [0, 1], True, **args)


def test_arms_seeds_and_methods():
    p = plan()
    names = [j["run_name"] for j in p["train_jobs"]]
    assert names == ["grpo_league2_ETTh1_seed100", "grpo_league_e4_ETTh1_seed100", "grpo_none2_ETTh1_seed100",
                     "grpo_league2_ETTh1_seed101", "grpo_league_e4_ETTh1_seed101", "grpo_none2_ETTh1_seed101"]
    methods = {(j["method"], j["seeds"][0]) for j in p["search_jobs"]}
    assert ("grpo_league2_from_ETTh1", 1) in methods and ("qwen_prompted_v2", 0) in methods
    assert all(j["dataset"] == "ETTh1" and j["horizon"] == 336 for j in p["train_jobs"])
    assert all(j["dataset"] == "ILI" and j["horizon"] == 24 and j["budget"] == 3000 for j in p["search_jobs"])
    # No method shares a name with E3 or E4, whose folders scripts/picks.py reads.
    e3_e4 = {"grpo_league_from_ETTh1", "grpo_none_from_ETTh1", "grpo_uniform_from_ETTh1", "qwen_prompted"}
    assert not {m for m, _ in methods} & e3_e4


def test_e4_arm_is_e4s_registered_job():
    p = plan()
    e4 = [j for j in p["train_jobs"] if j["code"] == "e4"][0]
    registered = runner.transfer_plan("ETTh1", "ILI", "league:1", runs_root="/r", per_gpu=2, backend="test",
                                      rows_source=[{"x": 1}], rows_target=[{"x": 1}], noise_source=0.01,
                                      noise_target=0.0)["train_jobs"][0]
    for key in ("steps", "episode_budget", "rivals", "lr", "beta", "constrained", "noise_sd", "seed", "model", "revision"):
        assert e4[key] == registered[key], key
    v2 = [j for j in p["train_jobs"] if j["run_name"].startswith("grpo_league2")][0]
    assert (v2["code"], v2["rivals"], v2["episode_budget"], v2["relabel"], v2["steps"], v2["lr"], v2["beta"]) == \
        ("v2", "strength", 1500, True, 60, 1e-4, 0.04)
    none2 = [j for j in p["train_jobs"] if j["run_name"].startswith("grpo_none2")][0]
    assert none2["rivals"] == "none"


def test_unknown_arm_and_smoke_overrides():
    with pytest.raises(ValueError):
        e4b_plans.target_plan("ILI", ["league"], [0], False, adapters_root="/a", per_gpu=1, backend="t", device="cuda",
                              rows_source=[], rows_target=[], noise_source=0.0, noise_target=0.0)
    p = plan(steps=3, episode_budget=300, deploy_budget=300)
    assert {j["steps"] for j in p["train_jobs"]} == {3} and {j["episode_budget"] for j in p["train_jobs"]} == {300}
    assert {j["budget"] for j in p["search_jobs"]} == {300}


def test_git_hash_is_checked(monkeypatch, tmp_path):
    """D1: no empty, malformed or disagreeing hash reaches a record; -dirty stays visible."""
    from leaguetst.utils.githash import checked_git_hash

    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    monkeypatch.delenv("LEAGUETST_GIT_HASH", raising=False)
    label = checked_git_hash(ROOT, ("leaguetst", "scripts"))
    assert label.split("-")[0] == head
    assert {j["git_hash"] for j in plan()["train_jobs"]} == {label}
    other = head[:-1] + ("0" if head[-1] != "0" else "1")
    for bad in ("abc123", "z" * 40, other):
        monkeypatch.setenv("LEAGUETST_GIT_HASH", bad)
        with pytest.raises(SystemExit):
            checked_git_hash(ROOT, ("leaguetst",))
    monkeypatch.setenv("LEAGUETST_GIT_HASH", head)
    assert checked_git_hash(ROOT, ("leaguetst",)).split("-")[0] == head
    # A copy without .git: the given commit is used, and nothing is accepted without one.
    assert checked_git_hash(tmp_path, ("leaguetst",)) == head
    monkeypatch.delenv("LEAGUETST_GIT_HASH")
    with pytest.raises(SystemExit):
        checked_git_hash(tmp_path, ("leaguetst",))


def test_norelabel2_runs_version_2_on_the_source_table_as_is():
    p = e4b_plans.target_plan("ETTh1", ["norelabel2", "league2"], [0], False, adapters_root="/a", per_gpu=1, backend="t",
                              device="cuda", rows_source=[], rows_target=[], noise_source=0.0, noise_target=0.01)
    jobs = {j["run_name"]: j for j in p["train_jobs"]}
    assert jobs["grpo_norelabel2_ILI_seed100"]["relabel"] is False and jobs["grpo_league2_ILI_seed100"]["relabel"] is True
    assert jobs["grpo_norelabel2_ILI_seed100"]["rivals"] == "strength"
    assert {j["method"] for j in p["search_jobs"]} == {"grpo_norelabel2_from_ILI", "grpo_league2_from_ILI"}


def test_backend_and_source_labels_are_required():
    """D2 and D3: no default backend, and local records always carry a source label."""
    run = subprocess.run([sys.executable, str(ROOT / "scripts" / "e4b_run.py"), "run", "--target", "ILI"],
                         capture_output=True, text=True)
    assert run.returncode != 0 and "--backend" in run.stderr
    collect = subprocess.run([sys.executable, str(ROOT / "scripts" / "collect_runs.py"), "--profile", "x", "--item", "PICK_E4B",
                              "--dataset", "ILI", "--horizon", "24", "--seed", "4001", "--no-download"],
                             capture_output=True, text=True)
    assert collect.returncode != 0 and "--source" in collect.stderr


def test_driver_relaunch_rules_hold_for_e4b_plans(tmp_path):
    calls = []

    def execute(kind, batches):
        for batch in batches:
            calls.append((kind, len(batch)))
            if kind == "train":
                out = []
                for j in batch:
                    saved = Path(j["out_dir"]) / "adapter"
                    saved.mkdir(parents=True, exist_ok=True)
                    (saved / "adapter_config.json").write_text("{}")
                    (saved.parent / "provenance.json").write_text(json.dumps(runner.provenance(j)))
                    out.append({"adapter": str(saved), "job": j})
                yield out
            else:
                yield [[{"method": j["method"], "seed": j["seeds"][0]}] for j in batch]

    p = plan(adapters_root=str(tmp_path / "adapters"))
    out = tmp_path / "search" / "ILI_T24" / "s0-1"
    runner.run_plan(p, out, execute)
    assert sum(n for k, n in calls if k == "train") == 6 and sum(n for k, n in calls if k == "search") == 8
    calls.clear()
    runner.run_plan(p, out, execute)
    assert calls == []


def test_run_script_parses():
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / "e4b_run.py"), "--help"], capture_output=True, text=True)
    assert result.returncode == 0 and "smoke" in result.stdout


def test_paired_test_is_exact_and_symmetric():
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    b = a - np.array([0.5, 0.4, -0.1, 0.3, 0.2])
    p = paired_permutation_test(a, b)["p"]
    d = a - b
    brute = np.mean([abs(np.dot(s, d)) / 5 >= abs(d.mean()) - 1e-12 for s in itertools.product((1, -1), repeat=5)])
    assert np.isclose(p, brute)
    assert np.isclose(paired_permutation_test(b, a)["p"], p)
    # All 10 differences of one sign: the smallest possible two-sided p, 2 / 2**10.
    assert np.isclose(paired_permutation_test(np.arange(10) + 1.0, np.arange(10))["p"], 2 / 1024)
    # 20 seeds run exactly too (chunked enumeration).
    rng = np.random.default_rng(0)
    x = rng.normal(size=20)
    assert 0.0 < paired_permutation_test(x + 0.3, x)["p"] <= 2 / 2**20 + 1e-15
    with pytest.raises(ValueError):
        paired_permutation_test([1.0, 2.0], [1.0])


def test_paired_bootstrap_resamples_seeds():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    out = paired_bootstrap(a, a - 1.0)
    assert out["mean_diff"] == 1.0 and out["low"] == out["high"] == 1.0
    wide = paired_bootstrap(np.array([0.0, 2.0, 0.0, 2.0]), np.ones(4))
    assert wide["low"] < 0.0 < wide["high"]


def test_pick_parts_cover_every_config_once():
    sys.path.insert(0, str(ROOT / "scripts"))
    import e4b_pick_parts

    ids = [f"c{i}" for i in range(23)]
    parts = e4b_pick_parts.split(ids, 5)
    assert len(parts) == 5 and sorted(x for p in parts for x in p) == sorted(ids)
    assert e4b_pick_parts.split(ids[:3], 5) == [["c0"], ["c1"], ["c2"]]
