"""Config subsets, job specs, the shard runner, the pilot check and the cost summary for external tables.

Synthetic tasks only.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from leaguetst.external import guard, jobs
from leaguetst.external.jobs import (
    MIG_SU_PER_HOUR,
    MIN_PER_TASK,
    SUBSET_SIZES,
    architecture,
    check_runs,
    load_spec,
    plan_spec,
    shard_job,
    subset_ids,
    summarize_timing,
)
from leaguetst.external.split import make_split
from leaguetst.external.tasks import TaskSpec, build_task
from leaguetst.search import configs_by_id
from leaguetst.table import recipe

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = [sys.executable, str(ROOT / "scripts" / "external_table.py")]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_external_tasks import ETT2_ENTRY, External, reference_dir, row_values  # noqa: E402,F401 (a fixture)

MAIN = ["a_long", "b_long", "c_long", "a_short", "b_short", "c_short"]


@pytest.fixture
def world(tmp_path, reference_dir) -> SimpleNamespace:
    """Three long tasks, three short tasks, an ETTh2 ablation task, their config and its seeded split."""
    ext = External(tmp_path / "external")
    held = tmp_path / "held.json"
    held.write_text(json.dumps({"datasets": {}}))
    long_rel = ext.add_csv("raw/hourly", "hourly.csv", [f"v{j}" for j in range(9)], row_values(3000, 9))
    short_rel = ext.add_csv("raw/daily", "daily.csv", [f"d{j}" for j in range(7)],
                            np.sin(np.arange(400.0))[:, None] * np.arange(1, 8) + row_values(400, 7) * 1e-3,
                            frequency="1d")
    ett2_rel = ext.add_csv("raw/ETTh2", "ETTh2_cut.csv", [f"e{j}" for j in range(7)], row_values(3000, 7), name="ETTh2",
                           **ETT2_ENTRY)
    specs = [{"name": name, "file": long_rel if name.endswith("long") else short_rel,
              "shape": name.split("_")[1], "channel_seed": i, "block_seed": 0} for i, name in enumerate(MAIN)]
    specs.append({"name": "etth2_long_ablation", "file": ett2_rel, "shape": "long", "channel_seed": 9, "block_seed": 0,
                  "ablation_only": True})
    for spec in specs:
        build_task(TaskSpec.from_dict(spec), ext.root, tmp_path / "tasks", allow_ett2=True,
                   repo_root=tmp_path / "repo", held_out_manifest=held, reference_dir=reference_dir)
    split = make_split(specs, {f"g_{n}": [n] for n in MAIN}, {}, seed=7, per_stratum=1, pilot_seed=8)
    config = {"external_root": str(ext.root), "tasks_root": str(tmp_path / "tasks"), "tasks": specs, "split": split}
    return SimpleNamespace(tasks=tmp_path / "tasks", split=split, config=config, ext=ext, held=held, specs=specs,
                           reference=reference_dir)


def test_subsets_are_nested_and_balanced_over_the_74_architectures():
    ids = {name: subset_ids(name) for name in SUBSET_SIZES}
    assert {name: len(v) for name, v in ids.items()} == {"pilot": 74, "s296": 296, "s592": 592, "all": 2368}
    assert ids["all"] == list(configs_by_id())
    assert set(ids["pilot"]) < set(ids["s296"]) < set(ids["s592"]) < set(ids["all"])
    for name, per_arch in (("pilot", 1), ("s296", 4), ("s592", 8), ("all", 32)):
        counts = Counter(architecture(c) for c in ids[name])
        assert len(counts) == 74 and set(counts.values()) == {per_arch}
    table = configs_by_id()
    assert all(table[c].n_heads == 4 and table[c].dropout == 0.2 and table[c].instance_norm for c in ids["pilot"])
    with pytest.raises(ValueError):
        subset_ids("s100")


@pytest.mark.parametrize("subset", ["s296", "s592", "all"])
def test_table_specs_pack_at_least_100_configs_per_slurm_task(subset, world):
    spec = plan_spec("XT", [world.tasks / "a_long", world.tasks / "b_long"], subset, 2021, world.split)
    by_task = {}
    for shard in spec["shards"]:
        assert len(shard["config_ids"]) >= MIN_PER_TASK
        by_task.setdefault(shard["task"], []).extend(shard["config_ids"])
    for ids in by_task.values():
        assert sorted(ids) == sorted(subset_ids(subset)) and len(set(ids)) == len(ids)
    assert spec["array_size"] == len(spec["shards"]) == 2 * (SUBSET_SIZES[subset] // MIN_PER_TASK)
    assert [s["index"] for s in spec["shards"]] == list(range(spec["array_size"]))
    assert spec["log_timing"] is False and spec["shape"] == "long"
    with pytest.raises(ValueError, match="at least 100"):
        plan_spec("XT", [world.tasks / "a_long"], subset, 2021, world.split, per_task=99)


def test_specs_pin_the_split_and_every_task_side(world):
    spec = plan_spec("XT", [world.tasks / n for n in ("a_short", "b_short", "c_short")], "s296", 1, world.split)
    from leaguetst.external.split import side_of, split_digest

    assert spec["split"] == {"sha256": split_digest(world.split), "seed": 7}
    assert {n: t["side"] for n, t in spec["tasks"].items()} == {n: side_of(world.split, n) for n in spec["tasks"]}
    assert {t["side"] for t in spec["tasks"].values()} == {"train", "held_out"}
    with pytest.raises(ValueError, match="no committed split"):
        plan_spec("XT", [world.tasks / "a_short"], "s296", 1, {})


def test_a_task_outside_the_committed_split_gets_no_spec(world):
    build_task(TaskSpec.from_dict({**world.specs[3], "name": "x_short", "channel_seed": 40}), world.ext.root,
               world.tasks, repo_root=world.tasks.parent / "repo", held_out_manifest=world.held,
               reference_dir=world.reference)
    with pytest.raises(ValueError, match="not in the committed split"):
        plan_spec("XT", [world.tasks / "x_short"], "s296", 1, world.split)
    excluded = json.loads(json.dumps(world.split))
    excluded["groups"].pop("g_a_short")
    excluded["excluded"] = {"a_short": "dropped by the owner"}
    with pytest.raises(ValueError, match="dropped by the owner"):
        plan_spec("XT", [world.tasks / "a_short"], "s296", 1, excluded)


def test_the_pilot_spec_is_the_splits_three_tasks_within_the_su_cap(world, monkeypatch):
    pilot = world.split["pilot"]["tasks"]
    shapes = [t.split("_")[1] for t in pilot]
    assert shapes[:2] == ["long", "short"] and len({f"g_{t}" for t in pilot} & set(world.split["train"])) == 3
    spec = plan_spec("XT_PILOT", [world.tasks / t for t in pilot], "pilot", 2021, world.split)
    assert spec["array_size"] == 3 and spec["log_timing"] is True
    assert all(len(s["config_ids"]) == 74 for s in spec["shards"]) and [s["task"] for s in spec["shards"]] == pilot
    assert spec["estimate"]["worst_case_su"] <= jobs.PILOT_SU_CAP == 75.0
    assert spec["gpu"] == "mig" and spec["estimate"]["su_per_hour"] == 7.0
    with pytest.raises(ValueError, match="approved cap"):  # the same pilot on full A100s passes the cap
        plan_spec("XT_PILOT", [world.tasks / t for t in pilot], "pilot", 2021, world.split, gpu="a100")
    assert spec["shape"] in ("long", "mixed") and {t["side"] for t in spec["tasks"].values()} == {"train"}
    with pytest.raises(ValueError, match="pilot tasks"):
        plan_spec("XT_PILOT", [world.tasks / t for t in pilot[:2]], "pilot", 2021, world.split)
    monkeypatch.setattr(jobs, "PILOT_SU_CAP", 10.0)
    with pytest.raises(ValueError, match="approved cap"):
        plan_spec("XT_PILOT", [world.tasks / t for t in pilot], "pilot", 2021, world.split)


def test_specs_pin_the_audited_recipe_and_tables_hold_one_shape(world):
    spec = plan_spec("XT", [world.tasks / "a_long", world.tasks / "b_long"], "s296", 7, world.split)
    for task in spec["tasks"].values():
        assert task["training"] == recipe("ETTh1", epochs=30, patience=10)
        assert task["training"]["adam_beta1"] == 0.95 and task["training"]["first_epoch_lr_factor"] == 0.04
        assert task["training"]["lr_schedule"] == "type3"
    short = plan_spec("XT", [world.tasks / "a_short"], "s296", 7, world.split)
    assert short["tasks"]["a_short"]["training"] == recipe("ILI", epochs=30, patience=10)
    assert short["tasks"]["a_short"]["training"]["lr_schedule"] == "constant"
    with pytest.raises(ValueError, match="one shape"):
        plan_spec("XT", [world.tasks / "a_long", world.tasks / "a_short"], "s296", 7, world.split)


def test_the_ablation_task_needs_the_flag_in_the_spec(world):
    with pytest.raises(guard.DeniedSource):
        plan_spec("XT_ABL", [world.tasks / "etth2_long_ablation"], "s296", 1, world.split)
    spec = plan_spec("XT_ABL", [world.tasks / "etth2_long_ablation"], "s296", 1, world.split, allow_ett2=True)
    assert spec["allow_ett2_ablation"] is True and spec["tasks"]["etth2_long_ablation"]["side"] == "ablation"
    spec["allow_ett2_ablation"] = False
    with pytest.raises(guard.DeniedSource):
        shard_job(spec, 0, world.tasks, world.split)


def test_the_runner_refuses_a_changed_split_task_recipe_or_config(world):
    spec = plan_spec("XT", [world.tasks / "a_long"], "s296", 1, world.split)
    job, entries = shard_job(spec, 0, world.tasks, world.split, "mig-1g.5gb")
    assert job["dataset"] == "a_long" and job["training"] == recipe("ETTh1", epochs=30, patience=10)
    assert [k for k, _ in entries] == spec["shards"][0]["config_ids"]
    assert spec["gpu"] == "mig"
    for label in ("a100", "h100"):
        with pytest.raises(ValueError, match="runs on mig"):
            shard_job(spec, 0, world.tasks, world.split, label)
    on_a100 = plan_spec("XT", [world.tasks / "a_long"], "s296", 1, world.split, gpu="a100")
    assert shard_job(on_a100, 0, world.tasks, world.split, "a100")[0]["dataset"] == "a_long"
    with pytest.raises(ValueError, match="gpu"):
        plan_spec("XT", [world.tasks / "a_long"], "s296", 1, world.split, gpu="tpu")

    edited = {**world.split, "seed": 8}
    with pytest.raises(ValueError, match="split differs"):
        shard_job(spec, 0, world.tasks, edited)
    moved_side = json.loads(json.dumps(spec))
    moved_side["tasks"]["a_long"]["side"] = "held_out" if spec["tasks"]["a_long"]["side"] == "train" else "train"
    with pytest.raises(ValueError, match="side"):
        shard_job(moved_side, 0, world.tasks, world.split)
    tuned = json.loads(json.dumps(spec))
    tuned["tasks"]["a_long"]["training"]["learning_rate"] = 1e-3
    with pytest.raises(ValueError, match="audited table recipe"):
        shard_job(tuned, 0, world.tasks, world.split)
    outside = json.loads(json.dumps(spec))
    outside["shards"][0]["config_ids"].append(subset_ids("all")[1])
    with pytest.raises(ValueError, match="outside subset"):
        shard_job(outside, 0, world.tasks, world.split)
    with pytest.raises(ValueError, match="outside"):
        shard_job(spec, 5, world.tasks, world.split)
    moved = json.loads(json.dumps(spec))
    moved["tasks"]["a_long"]["manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="pinned"):
        shard_job(moved, 0, world.tasks, world.split)


def run_pilot_shard(world, tmp_path) -> tuple[dict, int, Path]:
    """Plan the pilot, cut its short shard to two configs and train it with the run command."""
    spec = plan_spec("XT_PILOT", [world.tasks / t for t in world.split["pilot"]["tasks"]], "pilot", 2021, world.split)
    index = next(s["index"] for s in spec["shards"] if spec["tasks"][s["task"]]["shape"] == "short")
    spec["shards"][index]["config_ids"] = spec["shards"][index]["config_ids"][:2]  # two configs keep the test short
    spec_path, config_path = tmp_path / "spec.json", tmp_path / "config.json"
    spec_path.write_text(json.dumps(spec))
    config_path.write_text(json.dumps(world.config))
    runs = tmp_path / "runs"
    env = {**os.environ, "ZRUN_TASK": str(index), "ZRUN_DEVICE_LABEL": "mig-1g.5gb"}  # what zrun's probe sets
    result = subprocess.run(SCRIPT + ["run", "--spec", str(spec_path), "--config", str(config_path), "--tasks-root",
                                      str(world.tasks), "--device", "cpu", "--runs-root", str(runs)],
                            cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
    return spec, index, runs


def test_the_run_command_keeps_the_whole_validation_curve_and_writes_timing(world, tmp_path):
    spec, index, runs = run_pilot_shard(world, tmp_path)
    shard = spec["shards"][index]
    out = runs / "XT_PILOT" / f"{shard['task']}_T24_s2021"
    records = sorted((out / "records").glob("*.json"))
    assert [p.stem for p in records] == sorted(shard["config_ids"])
    for path in records:
        record = json.loads(path.read_text())
        assert record["training"]["epochs"] == 30 and record["training"]["patience"] == 10
        assert record["dataset"] == shard["task"] and record["git_hash"] and record["wall_seconds"] > 0
        curve = [h["val_mse"] for h in record["history"]]  # one validation MSE per epoch run, as E1's records
        assert [h["epoch"] for h in record["history"]] == list(range(1, record["epochs_run"] + 1))
        assert len(curve) == record["epochs_run"] >= 1 and all(math.isfinite(v) for v in curve)
        assert curve[record["best_epoch"] - 1] == record["best_val_mse"] == min(curve)
        assert all({"lr", "train_loss", "seconds"} <= set(h) for h in record["history"])
    lines = [json.loads(x) for x in (out / "timing" / f"shard{index:03d}.jsonl").read_text().splitlines()]
    assert [x["config_id"] for x in lines] == shard["config_ids"]
    assert all(x["device_label"] == "mig-1g.5gb" and x["wall_seconds"] > 0 for x in lines)
    summary = json.loads((out / "timing" / f"shard{index:03d}_summary.json").read_text())
    assert summary["done"] == 2 and summary["startup_seconds"] >= 0 and summary["shard"] == index
    cost = subprocess.run(SCRIPT + ["cost", "--runs", str(runs)], cwd=ROOT, capture_output=True, text=True)
    assert cost.returncode == 0, cost.stderr[-2000:]
    assert json.loads(cost.stdout)[shard["task"]]["configs"] == 2

    # the pilot's pass criteria, on this one shard
    one = {**spec, "shards": [shard]}
    for path in records:  # a clean commit, as a job on Zaratan records it
        record = json.loads(path.read_text())
        path.write_text(json.dumps({**record, "git_hash": "a" * 40}))
    report = check_runs(one, runs, world.tasks)
    assert report["checks"]["su_reported"]["pass"] is False and report["pass"] is False
    (runs / "zaratan_sacct.json").write_text(json.dumps({"999": [
        {"JobID": f"999_{index}", "billing": 7.0, "elapsed": 720, "state": "COMPLETED"},
        {"JobID": f"999_{index}.batch", "billing": 7.0, "elapsed": 720}]}))
    report = check_runs(one, runs, world.tasks)
    assert report["pass"] is True, report["checks"]
    assert report["measured_su_total"] == pytest.approx(1.4) and report["measured_su_per_config"] == pytest.approx(0.7)
    assert report["cost"][shard["task"]]["measured_su_per_config"] == pytest.approx(0.7)
    (tmp_path / "one.json").write_text(json.dumps(one))
    done = subprocess.run(SCRIPT + ["check", "--spec", str(tmp_path / "one.json"), "--runs", str(runs), "--tasks-root",
                                    str(world.tasks)], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout.strip().endswith("PASS"), done.stderr[-2000:]

    first = json.loads(records[0].read_text())
    bad_curve = {**first, "history": first["history"][:-1] + [{**first["history"][-1], "val_mse": float("nan")}]}
    records[0].write_text(json.dumps(bad_curve))
    assert check_runs(one, runs, world.tasks)["checks"]["finite_val_mse"]["pass"] is False
    records[0].write_text(json.dumps({**first, "git_hash": "a" * 40 + "-dirty"}))
    assert check_runs(one, runs, world.tasks)["checks"]["git_hash"]["pass"] is False
    records[0].write_text(json.dumps({**first, "training": {**first["training"], "adam_beta1": 0.9}}))
    assert check_runs(one, runs, world.tasks)["checks"]["recipe"]["pass"] is False
    records[0].unlink()
    assert check_runs(one, runs, world.tasks)["checks"]["complete"]["pass"] is False
    task_dir = world.tasks / shard["task"]
    os.chmod(task_dir, 0o755)
    (task_dir / "test.npy").write_bytes(b"")
    assert check_runs(one, runs, world.tasks)["checks"]["no_test_rows"]["pass"] is False


def test_cost_summary_charges_wall_time_plus_start_up_on_mig(tmp_path):
    log = tmp_path / "shard000.jsonl"
    log.write_text("\n".join(json.dumps({"task": "t", "config_id": f"c{i}", "wall_seconds": w, "epochs_run": 20})
                             for i, w in enumerate((60.0, 80.0))) + "\n")
    summary = tmp_path / "shard000_summary.json"
    summary.write_text(json.dumps({"task": "t", "shard": 0, "startup_seconds": 150.0}))
    out = summarize_timing([log], [summary])["t"]
    per_config = 70.0 + 150.0 / MIN_PER_TASK
    assert out["su_per_config_mig"] == pytest.approx(per_config * MIG_SU_PER_HOUR / 3600, abs=1e-4)
    assert out["su_per_table_mig"]["all"] == pytest.approx(2368 * per_config * MIG_SU_PER_HOUR / 3600, abs=0.1)
    assert "measured_su" not in out
    sacct = tmp_path / "zaratan_sacct.json"
    sacct.write_text(json.dumps({"1": [{"JobID": "1_0", "billing": 7.0, "elapsed": 360},
                                       {"JobID": "2_0", "billing": 7.0, "elapsed": 360}]}))  # a relaunch adds up
    measured = summarize_timing([log], [summary], [sacct])["t"]
    assert measured["measured_su"] == pytest.approx(1.4) and measured["measured_su_per_config"] == pytest.approx(0.7)


def test_a_planned_spec_round_trips_through_its_file(world, tmp_path):
    spec = plan_spec("XT", [world.tasks / "a_short", world.tasks / "b_short"], "s592", 3, world.split)
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    assert load_spec(path) == spec
    path.write_text(json.dumps({"kind": "other"}))
    with pytest.raises(ValueError):
        load_spec(path)


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args], cwd=repo,
                   check=True, capture_output=True)


def test_the_make_task_and_plan_commands(tmp_path, reference_dir):
    ext = External(tmp_path / "external")
    rel = ext.add_csv("raw/daily", "daily.csv", [f"d{j}" for j in range(8)], row_values(400, 8), frequency="1d")
    ett2 = ext.add_csv("raw/ETTm2", "ETTm2_cut.csv", [f"e{j}" for j in range(7)], row_values(3000, 7), frequency="15min",
                       **ETT2_ENTRY)
    flu = ext.add_csv("raw/weekly", "weekly.csv", ["flu_A", "b", "c", "d", "e", "f", "g"], row_values(400, 7),
                      frequency="7d")
    tiny = ext.add_csv("raw/tiny", "tiny.csv", [f"t{j}" for j in range(7)], row_values(120, 7), frequency="1d")
    tasks = [{"name": "d_short", "file": rel, "shape": "short", "channel_seed": 1, "block_seed": 1},
             {"name": "ettm2_long_ablation", "file": ett2, "shape": "long", "channel_seed": 1, "block_seed": 1,
              "ablation_only": True},
             {"name": "weekly_short", "file": flu, "shape": "short", "channel_seed": 1, "block_seed": 1},
             {"name": "tiny_short", "file": tiny, "shape": "short", "channel_seed": 1, "block_seed": 1}]
    groups = {"g_d": ["d_short"], "g_tiny": ["tiny_short"]}
    split = make_split(tasks, groups, {"weekly_short": "denied by the guard"}, seed=1, per_stratum=1)
    config = {"external_root": str(ext.root), "tasks_root": str(tmp_path / "tasks"), "tasks": tasks, "split": split}
    repo = tmp_path / "configrepo"
    repo.mkdir()
    git(repo, "init", "-q")
    config_path = repo / "external_tasks.json"
    config_path.write_text(json.dumps(config, indent=2))

    def call(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(SCRIPT + list(args), cwd=ROOT, capture_output=True, text=True)

    def make(*args: str) -> subprocess.CompletedProcess:
        return call("make-task", "--config", str(config_path), "--trainval-dir", str(reference_dir), *args)

    no_references = call("make-task", "--config", str(config_path), "--task", "d_short", "--dry-run", "--trainval-dir",
                         str(tmp_path / "nowhere"))
    assert no_references.returncode == 1 and "content check needs" in no_references.stderr
    dry = make("--task", "d_short", "--dry-run")
    assert dry.returncode == 0 and "d_short: dry run, nothing written" in dry.stdout, dry.stderr[-2000:]
    assert not (tmp_path / "tasks").exists()
    made = make("--all")
    assert made.returncode == 1, made.stderr[-2000:]  # every task is tried; the one too short is reported
    assert "ettm2_long_ablation: ablation-only, skipped" in made.stdout
    assert "weekly_short: excluded from the split, skipped (denied by the guard)" in made.stdout
    assert "tiny_short: refused, ValueError" in made.stderr and "refused: ['tiny_short']" in made.stderr
    assert sorted(p.name for p in (tmp_path / "tasks").iterdir()) == ["d_short"]
    for name in ("ettm2_long_ablation", "weekly_short"):
        refused = make("--task", name)
        assert refused.returncode != 0 and "DeniedSource" in refused.stderr

    specs = tmp_path / "specs"
    plan_args = ["plan", "--config", str(config_path), "--item", "XT", "--subset", "s296", "--seed", "1",
                 "--tasks", "d_short", "--tasks-root", str(tmp_path / "tasks")]
    untracked = call(*plan_args, "--out", str(specs / "XT.json"))
    assert untracked.returncode != 0 and "not tracked" in untracked.stderr
    git(repo, "add", "external_tasks.json")
    git(repo, "commit", "-q", "-m", "split")
    config_path.write_text(json.dumps(config, indent=1))
    dirty = call(*plan_args, "--out", str(specs / "XT.json"))
    assert dirty.returncode != 0 and "uncommitted changes" in dirty.stderr
    git(repo, "checkout", "--", "external_tasks.json")
    planned = call(*plan_args, "--out", str(specs / "XT.json"))
    assert planned.returncode == 0, planned.stderr[-2000:]
    assert load_spec(specs / "XT.json")["array_size"] == 2 and load_spec(specs / "XT.json")["gpu"] == "mig"
    assert "zrun submit --agent rl --worktree <worktree> --gpu mig --array 2" in planned.stdout
    again = call(*plan_args, "--out", str(specs / "XT.json"))
    assert again.returncode != 0 and "never rewritten" in again.stderr
    outside = call(*plan_args[:-4], "--tasks", "weekly_short", "--tasks-root", str(tmp_path / "tasks"),
                   "--out", str(specs / "XT_weekly.json"))
    assert outside.returncode != 0 and "not in the committed split" in outside.stderr

    redrawn = {**config, "split": make_split(tasks, groups, {"weekly_short": "denied"}, seed=2, per_stratum=1)}
    config_path.write_text(json.dumps(redrawn, indent=2))
    git(repo, "commit", "-q", "-am", "a new split after a spec exists")
    changed = call(*plan_args, "--out", str(specs / "XT2.json"))
    assert changed.returncode != 0 and "pins another split" in changed.stderr
    inside = call(*plan_args[:-2], "--tasks-root", str(ROOT / "data"), "--out", str(tmp_path / "x.json"))
    assert inside.returncode != 0 and "inside the repository" in inside.stderr
