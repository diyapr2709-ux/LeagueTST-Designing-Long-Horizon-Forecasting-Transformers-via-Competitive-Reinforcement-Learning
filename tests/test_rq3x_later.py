"""scripts/rq3x_later.py (A40, the scorer) on fabricated records and a synthetic later store only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from leaguetst.external import later, rq3x_config as rc
from leaguetst.external.tasks import build_task_splits, load_task_values

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts"))

import rq3x_fixtures as fx  # noqa: E402
import rq3x_later  # noqa: E402
from test_external_tasks import External, reference_dir  # noqa: E402,F401 (a fixture)


@pytest.fixture
def sw(tmp_path, reference_dir, monkeypatch):
    return fx.scored_world(tmp_path, External, reference_dir, monkeypatch)


def run(sw, *extra):
    return rq3x_later.main(["--stage", "train", "--root", str(sw["root"]), "--runs", *sw["runs_args"], *extra])


def test_scorer_rescores_on_the_cpu_and_scores_the_later_segment_once(sw):
    assert run(sw) == 0
    task = sw["train_task"]
    doc = json.loads((sw["root"] / rc.LATER_JSON / f"{task}.json").read_text())
    assert doc["later"]["read"] and doc["later"]["rows"] == 140 and doc["later"]["windows"] == 117
    assert doc["later"]["half_windows"] == {"later_1": 47, "later_2": 47}
    assert doc["git_hash"] == fx.git(sw["root"], "rev-parse", "HEAD").strip()
    assert set(doc["inputs_sha256"]) >= {"families.json", "results/external/ledger.jsonl"}
    table = {c["config_id"]: c for c in doc["checkpoints"] if c["kind"] == "table"}
    pt = {(c["config_id"], c["seed"]): c for c in doc["checkpoints"] if c["kind"] == "pt42"}
    assert len(table) == 8 and len(pt) == 12 and all(c["usable"] for c in doc["checkpoints"])
    first, second = sw["small"][0], sw["small"][1]
    assert table[first]["checkpoint_ok"] is False and "SHA-256" in table[first]["later_items"]
    assert table[second]["within_tolerance"] is False and "later_mse" not in table[second]
    assert pt[("patchtst42_short_in1", 2026)]["checkpoint_ok"] is False
    # Independent re-score of one checkpoint on both segments.
    cid = sw["small"][2]
    c = table[cid]
    assert later.within_tolerance(c["cpu_val_mse"], c["best_val_mse"])
    values = np.load(Path(sw["rq3x"]["later"]["store_root"]) / task / "later.npy")
    datasets, standardizer, manifest = build_task_splits(sw["tasks_root"] / task, ("val",))
    _, raw = load_task_values(sw["tasks_root"] / task)
    later_set = later.later_dataset(standardizer.transform(raw), standardizer.transform(values), 104, 24)
    from leaguetst.search import configs_by_id

    ckpt = sw["runs"] / "XT" / f"{task}_T24_s2021" / "ckpt" / f"{cid}.pt"
    scored = later.score(ckpt, configs_by_id()[cid].to_dict(), datasets["val"].n_vars, 104, 24,
                         {"val": datasets["val"], "later": later_set}, 16)
    assert c["later_mse"] == pytest.approx(scored["later"]["mse"], rel=1e-12)
    halves = later.half_windows(140, 24, 117)
    assert c["later_1_mse"] == pytest.approx(scored["later"]["per_window"][halves["later_1"]].mean(), rel=1e-12)
    arr = Path(c["later_array"]["path"])
    assert arr.stat().st_mode & 0o777 == 0o444 and fx.sha256_file(arr) == c["later_array"]["sha256"]
    assert str(arr).startswith(sw["rq3x"]["later"]["scores_root"]) and arr.name == f"{cid}_s2021.npy"
    assert np.allclose(np.load(arr), scored["later"]["per_window"])
    assert np.allclose(np.load(c["val_array"]["path"]), scored["val"]["per_window"])
    reads = later.AccessLog(sw["root"] / rc.ACCESS_LOG).reads(task)
    assert len(reads) == 1 and reads[0]["caller"]["role"] == "scorer"
    # Once per stage: a second run scores nothing and reads nothing.
    assert run(sw) == 0
    assert len(later.AccessLog(sw["root"] / rc.ACCESS_LOG).reads(task)) == 1
    assert not (sw["root"] / "results" / "runs").exists()
    ledger = (sw["root"] / rc.EXTERNAL_LEDGER).read_text()
    assert "later" not in ledger


def test_scorer_relaunch_after_a_failed_run(sw, monkeypatch):
    calls = {"n": 0}
    real = later.score

    def crash(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("simulated crash")
        return real(*args, **kwargs)

    monkeypatch.setattr(rq3x_later, "score", crash)
    with pytest.raises(RuntimeError):
        run(sw)
    task = sw["train_task"]
    assert not (sw["root"] / rc.LATER_JSON / f"{task}.json").exists()
    monkeypatch.setattr(rq3x_later, "score", real)
    assert run(sw) == 1  # no relaunch named: the loader refuses the read; the task stops and nothing is written
    assert not (sw["root"] / rc.LATER_JSON / f"{task}.json").exists()
    line = later.AccessLog(sw["root"] / rc.ACCESS_LOG).reads(task)[0]["line_id"]
    assert run(sw, "--relaunch", f"{task}=0000000000000000") == 1  # a wrong id stops it too
    assert not (sw["root"] / rc.LATER_JSON / f"{task}.json").exists()
    assert run(sw, "--relaunch", f"{task}={line}") == 0
    assert (sw["root"] / rc.LATER_JSON / f"{task}.json").exists()


def test_scorer_refuses_without_final_v2_or_a_quoted_owner_decision(sw):
    fx.git(sw["root"], "rm", "-q", "prereg/final_v2.json")
    fx.commit_all(sw["root"], "no final_v2")
    assert run(sw) == 1
    assert run(sw, "--final-v2-decision", "made up 2026-12-09") == 1
    assert run(sw, "--final-v2-decision", "8 Dec 2026") == 1  # a bare date (code verifier F3)
    a40_line = 'Owner, 2026-12-09: "Stage T may run before prereg/final_v2.json is committed, says this amendment line."'
    assert run(sw, "--final-v2-decision", a40_line) == 1  # not under a dated "## Owner decision" heading
    assert run(sw, "--final-v2-decision", fx.DECISION_T) == 0


def test_scorer_refuses_the_held_out_stage_without_the_release_file(sw):
    assert rq3x_later.main(["--stage", "heldout", "--root", str(sw["root"]), "--runs", *sw["runs_args"]]) == 1
    (sw["root"] / rc.RELEASE).write_text(json.dumps({"decision": "fixture"}))
    fx.commit_all(sw["root"], "release")
    assert rq3x_later.main(["--stage", "heldout", "--root", str(sw["root"]), "--runs", *sw["runs_args"]]) == 0
    doc = json.loads((sw["root"] / rc.LATER_JSON / f"{sw['held_task']}.json").read_text())
    assert doc["later"]["read"] and all(c["reason"].startswith("missing") for c in doc["checkpoints"])


def test_a_task_without_a_store_or_a_logged_build_refusal_writes_nothing(tmp_path, reference_dir):
    """Code verifier F7: only families.json's refusal and a registered build refusal become the family's refusal."""
    w = fx.world(tmp_path, External, reference_dir)
    fx.write_families(w, fx.families_for(w))
    for t in (w["train_task"], w["held_task"]):
        fx.pinning_spec(w, t)
    (w["root"] / "prereg").mkdir()
    (w["root"] / "prereg" / "final_v2.json").write_text("{}")
    (w["root"] / rc.EXTERNAL_LEDGER).write_text("")
    fx.commit_all(w["root"])
    assert rq3x_later.main(["--stage", "train", "--root", str(w["root"])]) == 1
    assert not (w["root"] / rc.LATER_JSON).exists()
    assert later.AccessLog(w["root"] / rc.ACCESS_LOG).lines()[-1]["outcome"] == "refused"


def test_a_registered_build_refusal_is_written_with_its_reason(tmp_path, reference_dir):
    w = fx.world(tmp_path, External, reference_dir, later_nan=True)  # fam_a_short's later rows are all missing
    fx.write_families(w, fx.families_for(w))
    specs = {t: fx.pinning_spec(w, t) for t in (w["train_task"], w["held_task"])}
    task = "fam_a_short"
    with pytest.raises(later.LaterRowsRefused, match="missing-data cap"):
        later.build_later(task, [specs[task]], external_root=w["ext"].root, tasks_root=w["tasks_root"],
                          reference_dir=reference_dir, root=w["root"], held_out_manifest=w["held"], git_hash=fx.COMMIT)
    build = later.AccessLog(w["root"] / rc.ACCESS_LOG).last_build(task)
    assert build["outcome"] == "refused" and build["kind"] == "registered"
    (w["root"] / "prereg").mkdir()
    (w["root"] / "prereg" / "final_v2.json").write_text("{}")
    (w["root"] / rc.RELEASE).write_text("{}")
    (w["root"] / rc.EXTERNAL_LEDGER).write_text("")
    fx.commit_all(w["root"])
    stage = "train" if task == w["train_task"] else "heldout"
    assert rq3x_later.main(["--stage", stage, "--root", str(w["root"])]) == 0
    doc = json.loads((w["root"] / rc.LATER_JSON / f"{task}.json").read_text())
    assert not doc["later"]["read"] and "missing-data cap" in doc["later"]["refused"]
    assert "Refusals, item 2" in doc["later"]["refused"]


def test_an_operational_build_refusal_is_not_written(tmp_path, reference_dir):
    w = fx.world(tmp_path, External, reference_dir)
    fx.write_families(w, fx.families_for(w))
    task = w["train_task"]
    spec = fx.pinning_spec(w, task)
    uncommitted = w["root"] / "results" / "external" / "specs" / "XT_uncommitted.json"
    uncommitted.write_text(spec.read_text())
    with pytest.raises(later.LaterRefused):
        later.build_later(task, [uncommitted], external_root=w["ext"].root, tasks_root=w["tasks_root"],
                          reference_dir=reference_dir, root=w["root"], held_out_manifest=w["held"], git_hash=fx.COMMIT)
    assert later.AccessLog(w["root"] / rc.ACCESS_LOG).last_build(task)["kind"] == "operational"
    uncommitted.unlink()
    (w["root"] / "prereg").mkdir()
    (w["root"] / "prereg" / "final_v2.json").write_text("{}")
    (w["root"] / rc.EXTERNAL_LEDGER).write_text("")
    fx.commit_all(w["root"])
    assert rq3x_later.main(["--stage", "train", "--root", str(w["root"])]) == 1
    assert not (w["root"] / rc.LATER_JSON / f"{task}.json").exists()


def test_scorer_refuses_a_dirty_worktree(sw):
    (sw["root"] / "leaguetst").mkdir()
    (sw["root"] / "leaguetst" / "x.py").write_text("")
    assert run(sw) == 1


def test_scorer_writes_nothing_when_the_task_folder_differs_from_the_pinned_manifest(sw):
    import os

    manifest = sw["tasks_root"] / sw["train_task"] / "MANIFEST.json"
    os.chmod(manifest, 0o644)
    manifest.write_text(manifest.read_text().replace('"task"', '"task" ', 1))
    assert run(sw) == 1
    assert not (sw["root"] / rc.LATER_JSON / f"{sw['train_task']}.json").exists()


def test_scorer_writes_nothing_when_a_record_file_differs_from_its_ledger_row(sw):
    path = sw["runs"] / "RQ3X_PT42" / f"{sw['train_task']}_T24_s2022" / "records" / "patchtst42_short_in0.json"
    record = json.loads(path.read_text())
    record["best_val_mse"] += 1.0
    path.write_text(json.dumps(record))
    assert run(sw) == 1
    assert not (sw["root"] / rc.LATER_JSON).exists()
    assert later.AccessLog(sw["root"] / rc.ACCESS_LOG).reads(sw["train_task"]) == []
