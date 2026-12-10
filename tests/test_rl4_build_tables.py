"""scripts/rl4_build_tables.py on synthetic benchmark files only (no real data, no network)."""

from __future__ import annotations

import csv
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from leaguetst.rl4 import env as E
from leaguetst.rl4 import guard as G
from leaguetst.rl4 import tables as T
from tests.rl4_fixtures import HELD_SPACE, fixture_guard, heldout_like

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("rl4_build_tables", ROOT / "scripts" / "rl4_build_tables.py")
BT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BT)


# Synthetic external folder in every benchmark's layout.

def _hpob_space(rng, n, dims, onehot=0):
    X = rng.random((n, dims))
    if onehot:
        X[:, :onehot] = (rng.random((n, onehot)) < 0.5).astype(float)
    y = (0.6 + 0.3 * X[:, -1] - 0.2 * (X[:, -2] - 0.5) ** 2 + 0.01 * rng.normal(size=n)).reshape(-1, 1)
    return {"X": X.tolist(), "y": y.tolist()}


def write_external(root: Path, lcb_tasks=("alpha", "beta", "gamma", "covid-like", "flu_cases"),
                   lcbench: bool = False) -> Path:
    """Synthetic files in each benchmark's layout. Without ``lcbench`` the LCBench file is a tripwire that fails
    any parse, so a build that opens it while its registration gate is closed cannot pass."""
    rng = np.random.default_rng(0)
    files = []
    hp = root / BT.HPOB_DIR
    hp.mkdir(parents=True)
    train = {"5970": {"31": _hpob_space(rng, 500, 5, 1), "3": _hpob_space(rng, 450, 5), "257": _hpob_space(rng, 450, 5)},
             "4796": {"31": _hpob_space(rng, 300, 2)}, "7607": {"9983": _hpob_space(rng, 450, 5)}}
    val = {"5970": {"6": _hpob_space(rng, 500, 5)}}
    test = {"5970": {"9983": _hpob_space(rng, 400, 5)}, "4796": {"10101": _hpob_space(rng, 300, 2)}}
    for name, body in (("meta-train-dataset.json", train), ("meta-validation-dataset.json", val),
                       ("meta-test-dataset.json", test)):
        (hp / name).write_text(json.dumps(body))
        files.append(hp / name)
    lcb = root / BT.LCBENCH_FILE
    lcb.parent.mkdir(parents=True)
    body = {}
    for t, task in enumerate(lcb_tasks):
        configs = {}
        for c in range(320):
            cfg = {"batch_size": int(rng.integers(16, 512)), "learning_rate": float(10 ** rng.uniform(-4, -1)),
                   "momentum": float(rng.uniform(0.1, 0.99)), "num_layers": int(rng.integers(1, 5)),
                   "max_units": int(rng.integers(64, 1024)), "optimizer": "sgd", "activation": "relu"}
            q = 0.2 + abs(math.log10(cfg["learning_rate"]) + 2.5) * 0.3 + rng.normal(0, 0.02)
            curve = [q + 1.0 / (e + 1) for e in range(12)]
            if c == 7:
                curve[5:] = [float("nan")] * 7
            configs[str(c)] = {"config": cfg,
                               "log": {"epoch": list(range(12)), "Train/val_cross_entropy": curve,
                                       "Train/test_cross_entropy": [9.0] * 12, "Train/val_accuracy": [50.0] * 12,
                                       "time": list(range(12))},
                               "results": {"final_val_cross_entropy": curve[-1], "final_test_accuracy": 1.0,
                                           "OpenML_task_id": 1000 + t, "budget": 11, "seed": 1}}
        body[task] = configs
    lcb.write_text(json.dumps(body) if lcbench else "TRIPWIRE: deferred family, never parse")
    files.append(lcb)
    for rel in BT.PD1_FILES:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt") as f:
            for task in (("cifar10", "wide_resnet", 256), ("mnist", "simple_cnn", 2048)):
                for i in range(400):
                    lr = float(10 ** rng.uniform(-5, 1))
                    best = float("nan") if lr > 3 else 0.1 + 0.05 * abs(math.log10(lr) + 2) + 0.01 * rng.random()
                    f.write(json.dumps({"dataset": task[0], "model": task[1], "hps.batch_size": task[2],
                                        "trial_dir": f"{rel}/{task[0]}/{i}", "status": "done",
                                        "hps.lr_hparams.initial_value": lr,
                                        "hps.opt_hparams.momentum": float(rng.uniform(0, 1)),
                                        "hps.lr_hparams.power": float(rng.uniform(0.1, 2)),
                                        "hps.lr_hparams.decay_steps_factor": float(rng.uniform(0.01, 0.99)),
                                        "best_valid/error_rate": best, "test/error_rate": [0.5]}) + "\n")
        files.append(path)
    csv_layout = {
        "fcnet": (["hp_a", "hp_b", "hp_c"], "metric_error", lambda: [int(rng.integers(3)), int(rng.integers(3)), "relu"]),
        "xgboost": (["hp_eta", "hp_subsample", "hp_depth"], "metric_error",
                    lambda: [float(rng.random()), float(rng.random()), int(rng.integers(8))]),
        "nb201": (["hp_x0", "hp_x1", "hp_x2"], "metric_error", lambda: [int(rng.integers(5)) for _ in range(3)]),
        "deepar": (["hp_num_layers", "hp_lr", "hp_dropout"], "metric_CRPS",
                   lambda: [int(rng.integers(1, 4)), float(rng.random()), float(rng.random())]),
    }
    for family, (cols, metric, draw) in csv_layout.items():
        path = root / BT.CSV_FAMILIES[family]["file"]
        path.parent.mkdir(parents=True, exist_ok=True)
        extra = ["arch_str"] if family == "nb201" else []
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols + extra + [metric, "blackbox", "task"])
            for task in ("north", "south"):
                for _ in range(250):
                    w.writerow(draw() + (["|op|"] if extra else []) + [float(rng.random()), family, task])
        files.append(path)
    manifest = {"lookup_benchmarks": [{"files": {str(p.relative_to(root)): {"sha256": BT.sha256_file(p)}}}
                                      for p in files]}
    (root / "MANIFEST.json").write_text(json.dumps(manifest))
    return root


def open_gate(family):
    return {**BT.GATES[family], "passed": True, "commit_time": "2026-12-08T12:58:24-05:00"}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The whole pipeline, run twice into two folders (determinism), on the synthetic external folder, with the
    LCBench registration gate open."""
    base = tmp_path_factory.mktemp("rl4build")
    ext = write_external(base / "external", lcbench=True)
    outs = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(BT, "gate_status", open_gate)
        for name in ("out1", "out2"):
            out = base / name
            argv = ["--external", str(ext), "--out", str(out), "--workers", "1"]
            BT.main(["tier-a", *argv, "--note", "synthetic fixture"])
            BT.main(["tier-b", *argv, "--tier-b-scale", "0.004"])
            BT.main(["teachers", *argv, "--teacher-groups", "6"])
            BT.main(["verify", *argv])
            outs.append(out)
    return ext, outs


def rows_by_id(manifest):
    return {r["id"]: r for r in manifest["tier_a"]}


# Units.

def test_prebinning_matches_from_records():
    rng = np.random.default_rng(1)
    records = [{"a": float(rng.random()), "b": int(rng.integers(3)), "c": float(rng.normal()), "value": float(rng.random())}
               for _ in range(300)]
    kw = dict(table_id="t", dataset="d", source="s", source_sha256="0" * 64, metric="m", metric_split="validation")
    raw = T.from_records(records, ["a", "b", "c"], "value", **kw)
    codes = BT.bin_columns({f: [r[f] for r in records] for f in "abc"}, "abc")
    pre = [{**{f: codes[f][i] for f in "abc"}, "value": r["value"]} for i, r in enumerate(records)]
    binned = T.from_records(pre, ["a", "b", "c"], "value", **kw)
    assert binned.content_digest() == raw.content_digest()
    assert binned.params["merged"] == raw.params["merged"]


def test_dedupe_keeps_first_row_per_cell_and_curves():
    rng = np.random.default_rng(2)
    cols = {"a": [float(x) for x in rng.random(600)], "b": [float(x) for x in rng.random(600)],
            "c": [int(x) for x in rng.integers(0, 3, 600)]}
    keep = BT.dedupe_cells(cols, ["a", "b", "c"], list(range(600)))
    assert keep == sorted(keep) and keep[0] == 0
    sub = {f: [cols[f][i] for i in keep] for f in cols}
    codes = BT.bin_columns(sub, list(cols))
    cells = {tuple(codes[f][j] for f in cols) for j in range(len(keep))}
    assert len(cells) == len(keep)
    records = [{**{f: codes[f][j] for f in cols}, "value": 1.0 + j, "cost": 5, "curve": [2.0 + j, 1.0 + j, 1.0 + j, 1.0 + j, 1.0 + j]}
               for j in range(len(keep))]
    t = T.from_records(records, list(cols), "value", table_id="t", dataset="d", source="s", source_sha256="0" * 64,
                       metric="m", metric_split="validation", cost_key="cost", curve_key="curve")
    assert t.params["merged"] == 0 and t.has_curves


def test_table_file_round_trip_and_determinism(tmp_path):
    space = T.Space.product({"p": [0, 1, 2], "q": ["u", "v"], "r": [0.5, 1.5, 2.5]})
    sur = T.surrogate_table(space, 11, "tbp-t-0000", T.SurrogatePrior(seeds=(2, 2), diverge_rate=(0.2, 0.2)))
    data = BT.table_bytes(sur)
    assert data == BT.table_bytes(sur)
    path = tmp_path / "t.npz"
    path.write_bytes(data)
    back = BT.load_table(path)
    assert back.content_digest() == sur.content_digest()
    assert back.latent == sur.latent and back.n_diverged == sur.n_diverged
    cid = sur.space.ids[0]
    assert back.obs[cid] == sur.obs[cid]
    assert back.provenance == sur.provenance and back.has_curves == sur.has_curves


def test_hpob_test_ids_from_keys(tmp_path):
    path = tmp_path / "test.json"
    path.write_text('{"5970": {"9983": {"X": [[0.1, 0.2]], "y": [[0.5]]}, "31": {"X": [[1.0]], "y": [[0.7]]}},'
                    ' "4796":{"10101":{"X":[[0.3]],"y":[[0.1]]}}}')
    assert BT.hpob_test_ids(path) == {"4796": ["10101"], "5970": ["31", "9983"]}


@pytest.mark.parametrize("table_id,ok", [("hpob-5970-31", True), ("lcb-Fashion-MNIST", True), ("lcb-settle", False),
                                         ("pd1-fluid", False), ("x-ILI", False), ("pd1-ettm2", False),
                                         ("tbp-t-0001", True)])
def test_id_words(table_id, ok):
    assert (BT.id_reason(table_id) is None) is ok


def test_value_copy_of_a_held_out_table_is_refused():
    """Positive control: a candidate whose records copy a held-out table (here the fixtures' stand-in) is refused
    by the guard's value rules on the build path."""
    held = heldout_like()
    BT._WORKER.clear()
    BT._WORKER.update({"guard": fixture_guard(), "held": BT.HeldOutTests({}, "f" * 64)})
    cids = list(held.space.ids)
    columns = {f: [held.space.choices[c][f] for c in cids] for f in held.space.fields}
    spec = {"table_id": "pd1-copy-1", "family": "pd1", "benchmark": "PD1", "task": "copy", "dataset": "pd1-copy",
            "sources": [], "provenance_source": {"path": "x", "sha256": "0" * 64}, "columns": columns,
            "fields": list(held.space.fields), "values": [held.true_value(c) for c in cids], "costs": None,
            "curves": None, "minimise": True, "metric": "m", "metric_split": "validation", "charge_unit": "lookup",
            "dedupe": False, "side": None, "description": "copy", "extra": {}}
    BT._WORKER["guard"] = G.HeldOutGuard(BT._WORKER["guard"].fingerprints,
                                         G.ProvenanceAllowlist(sources=frozenset({"0" * 64})))
    row = BT.check_candidate(spec)
    assert row["status"] == "refused" and row["reason_class"].startswith("value_"), row["reason"]


def test_hpob_meta_test_refusal_rule():
    held = BT.HeldOutTests({"5970": ["9983"]}, "a" * 64)
    space = T.Space.product({"x0": [0, 1, 2], "x1": [0, 1]})
    vals = {c: [1.0 + i] for i, c in enumerate(space.ids)}
    obs = {c: T.seed_observations(v, [1]) for c, v in vals.items()}
    prov = T.Provenance(tier="A", builder="converter.from_records", source="s", source_sha256="b" * 64, metric="m",
                        metric_split="cv")
    t = T.Table("hpob-5970-9983", "d", space, obs, prov, 1, params={"hpob_space": "5970", "hpob_task": "9983"})
    assert "RQ1-T" in held.reason(t)
    t2 = T.Table("x", "d", space, obs, replace_sha(prov, "a" * 64), 1)
    assert "meta-test file" in held.reason(t2)
    other = T.Table("hpob-7607-9983", "d", space, obs, prov, 1, params={"hpob_space": "7607", "hpob_task": "9983"})
    assert "another search space" in held.reason(other)
    assert BT.HeldOutTests({"5970": ["9983"]}, "a" * 64, rule="pairs").reason(other) is None
    assert "RQ1-T" in BT.HeldOutTests({"5970": ["9983"]}, "a" * 64, rule="pairs").reason(t)


def replace_sha(prov, sha):
    from dataclasses import replace

    return replace(prov, source_sha256=sha, root_sha256=sha)


# The whole pipeline on the synthetic folder.

def test_tier_a_refusals_drops_and_kept(built):
    _, (out, _) = built
    m = json.loads((out / "MANIFEST.json").read_text())
    rows = rows_by_id(m)
    assert rows["hpob-5970-31"]["status"] == "kept" and rows["hpob-5970-31"]["metric_kind"] == "cv"
    assert rows["hpob-5970-257"]["reason_class"] == "metric_unstated"
    assert rows["hpob-4796-31"]["status"] == "dropped" and rows["hpob-4796-31"]["reason_class"].startswith("size_")
    assert not any(r["id"] in ("hpob-5970-9983", "hpob-4796-10101") for r in m["tier_a"])
    held = m["held_out"]["hpob_meta_test"]
    assert held["tasks"] == ["9983", "10101"] and held["rule"] == "tasks"
    shared = rows["hpob-7607-9983"]
    assert shared["status"] == "refused" and shared["reason_class"] == "hpob_meta_test" and shared["shares_meta_test_task"]
    assert "configs" not in shared  # refused before its values were converted
    assert held["train_val_tables_on_test_task_ids"] == 1
    for family, cls in (("nb201", "metric_test"), ("deepar", "metric_test"), ("fcnet", "metric_unstated"),
                        ("xgboost", "metric_unstated")):
        fam = [r for r in m["tier_a"] if r["family"] == family]
        assert fam and all(r["status"] == "refused" and r["reason_class"] == cls for r in fam)
    gate = m["gates"]["lcbench"]
    assert gate["passed"] and gate["first_read_after_commit"] and gate["first_read"] and gate["commit"].startswith("78ebde3e")
    assert m["notes"] == ["synthetic fixture"] and m["summary"]["deferred_families"] == []
    assert rows["lcb-flu_cases"]["reason_class"] == "id_word"
    assert rows["lcb-covid-like"]["reason_class"] == "name"
    lcb = rows["lcb-alpha"]
    assert lcb["status"] == "kept" and lcb["has_curves"] and lcb["charge_unit"] == "epoch"
    assert lcb["full_run_epochs"] == 11 and lcb["merged"] == 0 and lcb["deduplicated"] >= 0
    assert "optimizer" in lcb["constant_fields_dropped"]
    table = BT.load_table(out / lcb["file"])
    assert table.has_curves and all(len(o.val_curve) == 11 for v in table.obs.values() for o in v.values())
    pd1 = rows["pd1-cifar10-wide_resnet-256"]
    assert pd1["status"] == "kept" and pd1["configs"] >= 200 and pd1["n_diverged"] > 0
    for r in m["tier_a"]:
        if r["status"] == "kept":
            assert r["configs"] >= BT.MIN_CONFIGS and len(r["fields"]) >= BT.MIN_FIELDS
            assert BT.id_reason(r["id"]) is None
    s = m["summary"]
    assert s["refusals_by_reason"]["metric_test"] == 4 and s["candidates"] == len(m["tier_a"])


def test_tables_load_and_pass_the_guard(built):
    ext, (out, _) = built
    m = json.loads((out / "MANIFEST.json").read_text())
    guard = BT.make_guard(ext / "MANIFEST.json", [m["held_out"]["hpob_meta_test"]["sha256"]])
    for r in m["tier_a"]:
        if r["status"] == "kept":
            t = BT.load_table(out / r["file"])
            assert t.content_digest() == r["content_digest"] and guard.reason(t) is None
            assert t.provenance.metric_split in ("validation", "cv")


def test_split_drawn_and_recorded(built):
    _, (out, _) = built
    m = json.loads((out / "MANIFEST.json").read_text())
    rows = rows_by_id(m)
    assert rows["hpob-5970-6"]["split"] == "meta_val" and rows["hpob-5970-31"]["split"] == "train"
    assert m["split"]["draws"]["pd1"]["meta_val"]
    kept = [r for r in m["tier_a"] if r["family"] == "lcbench" and r["status"] == "kept"]
    assert sum(r["split"] == "meta_val" for r in kept) == 2
    assert m["split"]["draws"]["lcbench"]["seed"] == BT.derive_seed("split:lcbench")


def test_lcbench_stays_closed_without_its_registration_commit(tmp_path, monkeypatch, built):
    """With the RQ2-LCB commit absent from the checkout, no LCBench file is opened (the file is a tripwire), the
    family is one deferred row, its split draw waits with its seed recorded, and the other draws do not move."""
    monkeypatch.setitem(BT.GATES, "lcbench", {**BT.GATES["lcbench"], "commit": "0" * 40})
    ext = write_external(tmp_path / "ext", lcbench=False)
    BT.main(["tier-a", "--external", str(ext), "--out", str(tmp_path / "out"), "--workers", "1",
             "--families", "pd1", "lcbench"])
    m = json.loads((tmp_path / "out" / "MANIFEST.json").read_text())
    lcb = [r for r in m["tier_a"] if r["family"] == "lcbench"]
    assert len(lcb) == 1 and lcb[0]["status"] == "deferred" and lcb[0]["files_opened"] == []
    assert "not in this checkout" in lcb[0]["reason"] and not m["gates"]["lcbench"]["passed"]
    assert m["summary"]["deferred_families"] == ["lcbench"]
    draw = m["split"]["draws"]["lcbench"]
    assert draw["status"] == "deferred" and draw["meta_val"] == [] and draw["seed"] == BT.derive_seed("split:lcbench")
    full = json.loads((built[1][0] / "MANIFEST.json").read_text())
    assert m["split"]["draws"]["pd1"] == full["split"]["draws"]["pd1"]


def test_gate_reads_only_the_commit():
    status = BT.gate_status("lcbench")
    assert status["passed"] or "not in this checkout" in status["reason"]


def test_tier_b_recipe_regenerates(built):
    _, (out, _) = built
    m = json.loads((out / "MANIFEST.json").read_text())
    entries = m["tier_b"]["entries"]
    kinds = {(e["kind"], e["split"]) for e in entries}
    assert kinds == {("patchtst", "train"), ("patchtst", "meta_val"), ("tier_a", "train"), ("tier_a", "meta_val")}
    sides = {r["id"]: r["split"] for r in m["tier_a"] if r["status"] == "kept"}
    BT._WORKER.clear()
    BT._WORKER.update({"out": str(out), "cache": {}})
    for e in entries:
        if e["kind"] == "tier_a":
            assert sides[e["space"]] == e["split"]
        t = BT.tier_b_table(e)
        assert t.provenance.builder == "generator.surrogate" and t.params["seed"] == e["seed"]
    assert m["verify"]["passed"]


def test_teacher_episodes(built):
    ext, (out, _) = built
    m = json.loads((out / "MANIFEST.json").read_text())
    path = out / m["teachers"]["file"]
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 6 * len(BT.TEACHER_MEMBERS) == m["teachers"]["episodes"]
    train = {r["id"] for r in m["tier_a"] if r["status"] == "kept" and r["split"] == "train"}
    train |= {e["table_id"] for e in m["tier_b"]["entries"] if e["split"] == "train"}
    for rec in records:
        assert rec["table"] in train and rec["split"] == "train" and rec["table_id"].startswith("tab")
        assert rec["budget"] in (25.0, 50.0) and rec["budget_total"] == pytest.approx(rec["budget"], abs=0.05)
        assert rec["epochs_charged"] <= rec["budget"] * rec["full_run_epochs"] + 1e-9
        assert 0.0 <= rec["terminal_reward"] <= 1.0
        assert len(rec["steps"]) <= 64 and all(len(s["proposals"]) == 1 for s in rec["steps"])
        assert [s["n_history"] for s in rec["steps"]] == sorted(s["n_history"] for s in rec["steps"])
    trajs = BT.load_trajectories(path)
    assert len(trajs) == len(records) and trajs[0].steps[-1][0].history
    rows = BT.trajectory_steps(records[0])
    assert rows[0]["observation"]["history"] == [] and rows[-1]["step"] == len(records[0]["steps"]) - 1
    # The critic's ruling: tables x 4 TPE searches, distinct tables, one budget per table, best 2 kept per table.
    assert all(rec["teacher"] == "tpe" and rec["git"] == m["teachers"]["git"] for rec in records)
    by_table = {}
    for rec in records:
        by_table.setdefault(rec["table_id"], []).append(rec)
    assert len(by_table) == 6 == m["teachers"]["tables"]
    for recs in by_table.values():
        assert len(recs) == 4 and len({r["budget"] for r in recs}) == 1
        ranked = sorted(recs, key=lambda r: (-r["terminal_reward"], r["episode_id"]))
        assert [r["selected"] for r in ranked] == [True, True, False, False]
    selected = [json.loads(line) for line in (out / m["teachers"]["selected_file"]).read_text().splitlines()]
    assert len(selected) == 12 == m["teachers"]["selected"] and all(r["selected"] for r in selected)


def test_teacher_accounting_replays_through_the_oracle(built):
    """Re-running a recorded episode's proposals through env.Episode (replay.Oracle) reproduces its history."""
    ext, (out, _) = built
    m = json.loads((out / "MANIFEST.json").read_text())
    rec = json.loads((out / m["teachers"]["file"]).read_text().splitlines()[0])
    lookup = {r["id"]: r for r in m["tier_a"] if r["status"] == "kept"}
    entries = {e["table_id"]: e for e in m["tier_b"]["entries"]}
    BT._WORKER.clear()
    BT._WORKER.update({"out": str(out), "cache": {}})
    table = BT.load_table(out / lookup[rec["table"]]["file"]) if rec["tier"] == "A" else BT.tier_b_table(entries[rec["table"]])
    from leaguetst.rl4.anonymize import View

    labels = rec["view"]["labels"]
    names = rec["view"]["names"]
    fields = table.space.fields
    to_label = tuple({_restore(table, f, v): lab for v, lab in labels[f]} for f in fields)
    view = View(fields, tuple(names[f] for f in fields), to_label,
                tuple(tuple(rec["fields"][names[f]]) for f in fields), rec["view"]["anonymised"], rec["view"]["order"])
    episode = E.Episode(table, rec["budget"], rec["teacher_seed"], view, idle_limit=8)
    for s in rec["steps"]:
        obs = episode.observation()
        assert [[c, v, e] for c, v, e in obs.history] == rec["history"][:s["n_history"]]
        episode.step(s["proposals"])


def _restore(table, field, value):
    for v in table.space.domains[field]:
        if v == value and type(v) is type(value) or (isinstance(v, float) and isinstance(value, (int, float)) and v == value):
            return v
    raise KeyError(value)


def test_teacher_refuses_non_training_tables(built):
    ext, (out, _) = built
    m = json.loads((out / "MANIFEST.json").read_text())
    val = next(r for r in m["tier_a"] if r["status"] == "kept" and r["split"] == "meta_val")
    BT._WORKER.clear()
    BT._WORKER.update({"out": str(out), "cache": {}, "lookup": {val["id"]: {**val}},
                       "held": BT.HeldOutTests({}, "f" * 64)})
    with pytest.raises(RuntimeError, match="not a training-side table"):
        BT._load_training_table({"table_id": val["id"], "tier": "A"})
    plan = BT.teacher_plan(m, 10)
    assert len({g["table_id"] for g in plan}) == 10
    with pytest.raises(SystemExit, match="training side holds"):
        BT.teacher_plan(m, 10_000)
    train = {r["id"] for r in m["tier_a"] if r["status"] == "kept" and r["split"] == "train"}
    train |= {e["table_id"] for e in m["tier_b"]["entries"] if e["split"] == "train"}
    assert all(g["table_id"] in train for g in plan)


def test_pipeline_is_deterministic(built):
    _, (a, b) = built
    ma, mb = (json.loads((d / "MANIFEST.json").read_text()) for d in (a, b))
    for key in ("tier_a", "tier_b", "held_out", "rules"):
        assert ma[key] == mb[key]
    assert ma["split"]["draws"] == mb["split"]["draws"]
    assert ma["teachers"]["sha256"] == mb["teachers"]["sha256"]
    for r in ma["tier_a"]:
        if r["status"] == "kept":
            assert hashlib.sha256((a / r["file"]).read_bytes()).hexdigest() == \
                   hashlib.sha256((b / r["file"]).read_bytes()).hexdigest()


def test_output_inside_repo_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="inside the repository"):
        BT.main(["verify", "--out", str(ROOT / "results" / "rl4_tables")])
