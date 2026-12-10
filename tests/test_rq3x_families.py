"""scripts/rq3x_families.py (A40, Families; E1 and E2) on fake splits and synthetic sources only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from leaguetst.external import isolation as iso, rq3x_config as rc
from leaguetst.external.split import split_digest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts"))

import rq3x_families as rf  # noqa: E402
import rq3x_fixtures as fx  # noqa: E402
from test_external_tasks import ETT2_ENTRY, External, reference_dir  # noqa: E402,F401 (a fixture)

CLASSES = [("isolated", "long"), ("isolated", "short"), ("not_isolated", "long"), ("not_isolated", "short")]


def reference_order(candidates: dict[str, tuple[str, str]], seed: int) -> list[str]:
    """The rule written out again: one generator per group; one permutation per non-empty class, also of size one."""
    rng = np.random.default_rng(seed)
    order = []
    for cls in CLASSES:
        members = sorted(n for n, c in candidates.items() if c == cls)
        if members:
            order += list(np.array(members)[rng.permutation(len(members))])
    return order


@pytest.mark.parametrize("group", [
    {"b": ("isolated", "long")},
    {"a": ("isolated", "long"), "b": ("isolated", "long"), "c": ("isolated", "long")},
    {"a": ("not_isolated", "long"), "b": ("isolated", "short"), "c": ("isolated", "long"), "d": ("isolated", "long")},
    {"x": ("isolated", "short"), "y": ("not_isolated", "short"), "z": ("not_isolated", "short"), "w": ("isolated", "long")},
])
def test_draw_order_reproduces_the_seeded_rule(group):
    order, draws = rf.draw_order(group, 20261208)
    assert order == reference_order(group, 20261208)
    assert [tuple(d["class"]) for d in draws] == [c for c in CLASSES if c in group.values()]
    for d in draws:
        assert d["order"] == [d["sorted"][i] for i in d["permutation"]] and d["sorted"] == sorted(d["sorted"])


def test_a_class_of_one_still_consumes_one_permutation_call():
    """(isolated, long) has one member; its permutation(1) call moves the generator before the next class (E1)."""
    group = {"solo": ("isolated", "long"), "p": ("isolated", "short"), "q": ("isolated", "short"), "r": ("isolated", "short")}
    order, _ = rf.draw_order(group, 20261208)
    rng = np.random.default_rng(20261208)
    rng.permutation(1)
    expected = ["solo"] + list(np.array(["p", "q", "r"])[rng.permutation(3)])
    assert order == expected


def bf(task, file, offset, rows, val_end, shape="long", rows_per_file=10000) -> iso.BlockFields:
    t, h = (336, 336) if shape == "long" else (104, 24)
    return iso.BlockFields(task=task, shape=shape, input_len=t, horizon=h, files=(file,), rows_per_file=(rows_per_file,),
                           aggregate_rows=1, lead=0, fill="none", offset=offset, rows=rows,
                           train_end=int(rows * 0.6), val_end=val_end)


@pytest.fixture
def fake():
    """Three groups on a fake split; an ablation task outside every group still counts for isolation."""
    fields = {
        "a_long": bf("a_long", "raw/f1/x.csv", 0, 5000, 4000),     # later 4000..5000 hits b_long's used rows
        "b_long": bf("b_long", "raw/f1/x.csv", 4500, 1000, 800),   # used 4500..5300, later 5300..5500
        "c_short": bf("c_short", "raw/f2/y.csv", 0, 700, 560, "short"),  # later 560..700 hits z_ablation's used rows
        "d_long": bf("d_long", "raw/f3/d.csv", 0, 5000, 4000),
        "e_long": bf("e_long", "raw/f4/e.csv", 0, 5000, 4000),
        "x_short": bf("x_short", "raw/f5/x.csv", 0, 700, 560, "short"),
        "z_ablation": bf("z_ablation", "raw/f2/y.csv", 600, 1000, 900, rows_per_file=10000),
    }
    groups = {"g1": ["a_long", "b_long", "c_short"], "g2": ["d_long", "e_long"], "g3": ["x_short"]}
    config = {"tasks": [{"name": n, "file": f.files[0], "shape": f.shape, "channel_seed": i, "block_seed": i}
                        for i, (n, f) in enumerate(fields.items())],
              "split": {"groups": groups}}
    rq3x = fx.registration(**{"groups.training_side": ["g1", "g3"], "groups.held_out": ["g2"],
                              "groups.counted": ["g1", "g2"], "groups.control": ["g3"], "never_used": {}})
    return fields, config, rq3x


def test_select_walks_the_seeded_order_and_records_refusals(fake):
    fields, config, rq3x = fake
    calls = []

    def build_check(task):
        calls.append(task)
        return (task not in ("b_long", "x_short"), "content check" if task == "b_long" else "deny guard")

    out = rf.select(rq3x, config, fields, {}, build_check)["groups"]
    g1 = out["g1"]
    classes = {c["task"]: tuple(c["class"]) for c in g1["candidates"]}
    assert classes == {"a_long": ("not_isolated", "long"), "b_long": ("isolated", "long"),
                       "c_short": ("not_isolated", "short")}  # z_ablation is outside every group yet counts
    assert [w["task"] for w in g1["walk"]] == ["b_long", "a_long"]
    assert g1["task"] == "a_long" and "not isolated" in g1["later_refused"]
    assert g1["refusals"] == [{"task": "b_long", "reason": "train-and-validation build refused (content check)"}]
    assert g1["later_segment"]["source_rows"] == [{"file": "raw/f1/x.csv", "start": 4000, "end": 5000}]
    shared = next(c for c in g1["candidates"] if c["task"] == "a_long")["shared"]
    assert [s["task"] for s in shared] == ["b_long"]
    g2 = out["g2"]
    expected = reference_order({"d_long": ("isolated", "long"), "e_long": ("isolated", "long")}, 20261208)
    assert [w["task"] for w in g2["walk"]] == expected[:1] and g2["task"] == expected[0]
    assert "later_refused" not in g2 and g2["side"] == "heldout" and g2["role"] == "counted"
    g3 = out["g3"]
    assert g3["task"] is None and g3["role"] == "control" and "every candidate failed" in g3["family_refused"]
    for g in out.values():
        for name, spec in g["task_specs"].items():
            assert spec["sha256"] == iso.spec_sha256(spec["entry"])
    assert "x_short" in calls


def test_select_refuses_groups_other_than_the_registration_and_never_used_tasks(fake):
    fields, config, rq3x = fake
    bad = json.loads(json.dumps(rq3x))
    bad["groups"]["held_out"] = []
    with pytest.raises(ValueError, match="registration"):
        rf.select(bad, config, fields, {}, lambda t: (True, ""))
    never = json.loads(json.dumps(rq3x))
    never["never_used"] = {"d_long": "fixture"}
    with pytest.raises(ValueError, match="never uses"):
        rf.select(never, config, fields, {}, lambda t: (True, ""))


def test_no_isolated_candidate_chooses_the_first_by_shape_and_draw(fake):
    fields, config, rq3x = fake
    fields = dict(fields)
    fields["q_long"] = bf("q_long", "raw/f1/x.csv", 0, 6000, 6000)  # outside every group; uses rows 0..6000
    out = rf.select(rq3x, config, fields, {}, lambda t: (True, ""))["groups"]["g1"]
    order = reference_order({"a_long": ("not_isolated", "long"), "b_long": ("not_isolated", "long"),
                             "c_short": ("not_isolated", "short")}, 20261208)
    assert out["task"] == order[0] and out["later_refused"]


def test_preconditions_refuse_uncommitted_dirty_wrong_digest_or_existing(tmp_path, reference_dir):
    w = fx.world(tmp_path, External, reference_dir)
    root, rq3x, config = w["root"], w["rq3x"], w["config"]
    out = root / rc.FAMILIES
    assert rf.preconditions(root, rq3x, config, out) == []
    (root / "configs" / "rq3x.json").write_text(json.dumps({**rq3x, "note": "edited"}))
    assert any("uncommitted" in p for p in rf.preconditions(root, rq3x, config, out))
    fx.commit_all(root)
    (root / "scripts").mkdir()
    (root / "scripts" / "x.py").write_text("")
    assert any("uncommitted changes under" in p for p in rf.preconditions(root, rq3x, config, out))
    fx.commit_all(root)
    wrong = json.loads(json.dumps(rq3x))
    wrong["split"]["sha256"] = "0" * 64
    assert any("digest" in p for p in rf.preconditions(root, wrong, config, out))
    out.parent.mkdir(parents=True)
    out.write_text("{}")
    assert any("written once" in p for p in rf.preconditions(root, rq3x, config, out))


def test_main_writes_families_once_from_block_fields_only(tmp_path, reference_dir, capsys):
    w = fx.world(tmp_path, External, reference_dir)
    argv = ["--root", str(w["root"]), "--trainval-dir", str(reference_dir)]
    assert rf.main(argv) == 0
    families = json.loads((w["root"] / rc.FAMILIES).read_text())
    assert families["split"]["sha256"] == split_digest(w["config"]["split"])
    assert families["git_hash"] == fx.git(w["root"], "rev-parse", "HEAD").strip()
    assert set(families["inputs_sha256"]) == {"configs/rq3x.json", "configs/external_tasks.json",
                                              "external MANIFEST.json", "data/trainval/MANIFEST.json"}
    for group, entry in families["groups"].items():
        assert entry["task"] and entry["later_segment"]["rows"] == 140 and entry["draws"]
        assert entry["candidates"][0]["later_rows"] == entry["later_segment"]["source_rows"]
    assert set(families["tasks"]) == {"fam_a_short", "fam_h_short"}
    text = json.dumps(families)
    assert "train_stats" not in text and "max_abs_r" not in text and "cells_per_channel" not in text
    assert rf.main(argv) == 1  # written once
    assert "written once" in capsys.readouterr().err


def jena_world(tmp_path, reference_dir, per_file=None, pin_sha=None, ablation=False):
    """A Jena roof task over two appended daily files, optionally an ablation task on its own file, and a synthetic
    inspection log (the real log's structure); the scratch registration pins the log's digest unless told otherwise."""
    from leaguetst.external.split import make_split

    ext = External(tmp_path / "external")
    values = fx.short_values(900, 8)
    a = ext.add_csv("raw/jena_roof_raw", "r1.csv", [f"c{j}" for j in range(8)], values[:450], frequency="1d")
    b = ext.add_csv("raw/jena_roof_raw", "r2.csv", [f"c{j}" for j in range(8)], values[450:])
    specs = [{"name": "roof_short", "file": a, "append_files": [b], "shape": "short", "channel_seed": 1, "block_seed": 2}]
    if ablation:
        e = ext.add_csv("raw/ETTh2", "ETTh2_cut.csv", [f"e{j}" for j in range(7)], values[:, :7], name="ETTh2",
                        **ETT2_ENTRY)
        specs.append({"name": "etth2_long_ablation", "file": e, "shape": "long", "channel_seed": 9, "block_seed": 0,
                      "ablation_only": True})
    per_file = per_file if per_file is not None else {
        "r1.csv": {"first": "2003-01-01 00:00:00", "last": "2003-01-04 02:50:00", "rows": 450},
        "r2.csv": {"first": "2003-01-04 03:00:00", "last": "2003-01-07 05:50:00", "rows": 450}}
    log = ext.root / "logs" / "jena_roof_raw.inspect.json"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps({"n_files": 2, "rows_total": 900, "per_file": per_file, "n_gaps_gt_10min": 5}))
    split = make_split(specs, {"grp_r": ["roof_short"]}, {}, seed=7, per_stratum=1)
    config = {"external_root": str(ext.root), "tasks_root": str(tmp_path / "tasks"), "tasks": specs, "split": split}
    rq3x = fx.registration(**{"split.sha256": split_digest(split), "split.seed": 7, "groups.training_side": ["grp_r"],
                              "groups.held_out": [], "groups.counted": ["grp_r"], "groups.control": [], "never_used": {},
                              "isolation.jena_roof_raw_times.sha256": pin_sha or fx.sha256_file(log)})
    root = fx.scratch_repo(tmp_path, rq3x, config)
    return root, log


def test_main_takes_the_roof_files_times_from_the_pinned_inspection_log(tmp_path, reference_dir):
    root, log = jena_world(tmp_path, reference_dir)
    assert rf.main(["--root", str(root), "--trainval-dir", str(reference_dir)]) == 0
    families = json.loads((root / rc.FAMILIES).read_text())
    times = families["jena_times"]["raw/jena_roof_raw/r1.csv"]
    assert times["source"] == f"inspection log {fx.sha256_file(log)[:12]}" and times["rows"] == times["reader_rows"] == 450
    assert families["inputs_sha256"]["logs/jena_roof_raw.inspect.json"] == fx.sha256_file(log)
    assert "n_gaps_gt_10min" not in json.dumps(families)  # nothing else of the log is read


def test_main_refuses_another_log_digest_or_a_missing_name(tmp_path, reference_dir, capsys):
    root, _ = jena_world(tmp_path / "a", reference_dir, pin_sha="c" * 64)
    assert rf.main(["--root", str(root), "--trainval-dir", str(reference_dir)]) == 1
    assert "not the pinned" in capsys.readouterr().err and not (root / rc.FAMILIES).exists()
    root, _ = jena_world(tmp_path / "b", reference_dir,
                         per_file={"r1.csv": {"first": "2003-01-01 00:00:00", "last": "2003-01-04 02:50:00", "rows": 450}})
    assert rf.main(["--root", str(root), "--trainval-dir", str(reference_dir)]) == 1
    assert "r2.csv" in capsys.readouterr().err and not (root / rc.FAMILIES).exists()


def test_main_stops_when_a_log_row_count_is_off_the_reader_by_more_than_144(tmp_path, reference_dir, capsys):
    per_file = {"r1.csv": {"first": "2003-01-01 00:00:00", "last": "2003-01-04 02:50:00", "rows": 450 + 145},
                "r2.csv": {"first": "2003-01-04 03:00:00", "last": "2003-01-07 05:50:00", "rows": 450}}
    root, _ = jena_world(tmp_path / "a", reference_dir, per_file=per_file)
    assert rf.main(["--root", str(root), "--trainval-dir", str(reference_dir)]) == 1
    assert "the reader counts 450" in capsys.readouterr().err and not (root / rc.FAMILIES).exists()
    per_file["r1.csv"]["rows"] = 450 + 144
    root, _ = jena_world(tmp_path / "b", reference_dir, per_file=per_file)
    assert rf.main(["--root", str(root), "--trainval-dir", str(reference_dir)]) == 0
    assert "within 144 rows" in capsys.readouterr().out


def test_main_records_both_counts_and_the_fallback_when_only_the_readers_count_crosses_144(tmp_path, reference_dir):
    """Amendment A40, note 1 (J1), end to end: r1's timestamps imply 250 rows; the log says 350, the reader counts 450."""
    per_file = {"r1.csv": {"first": "2003-01-01 00:00:00", "last": "2003-01-02 17:30:00", "rows": 350},
                "r2.csv": {"first": "2003-01-04 03:00:00", "last": "2003-01-07 05:50:00", "rows": 450}}
    root, _ = jena_world(tmp_path, reference_dir, per_file=per_file)
    assert rf.main(["--root", str(root), "--trainval-dir", str(reference_dir)]) == 0
    times = json.loads((root / rc.FAMILIES).read_text())["jena_times"]
    r1, r2 = times["raw/jena_roof_raw/r1.csv"], times["raw/jena_roof_raw/r2.csv"]
    assert (r1["expected_rows"], r1["rows"], r1["reader_rows"], r1["whole_file"]) == (250, 350, 450, True)
    assert (r2["rows"], r2["reader_rows"], r2["whole_file"]) == (450, 450, False)


def test_main_stops_on_a_timestamp_in_another_form(tmp_path, reference_dir, capsys):
    per_file = {"r1.csv": {"first": "01.01.2003 00:00:00", "last": "2003-01-04 02:50:00", "rows": 450},
                "r2.csv": {"first": "2003-01-04 03:00:00", "last": "2003-01-07 05:50:00", "rows": 450}}
    root, _ = jena_world(tmp_path, reference_dir, per_file=per_file)
    assert rf.main(["--root", str(root), "--trainval-dir", str(reference_dir)]) == 1
    assert "is not %Y-%m-%d %H:%M:%S" in capsys.readouterr().err and not (root / rc.FAMILIES).exists()


def test_ablation_tasks_are_never_read_and_have_no_block_fields(tmp_path, reference_dir, monkeypatch):
    from leaguetst.external import isolation

    real = isolation.block_fields
    seen = []
    monkeypatch.setattr(isolation, "block_fields", lambda spec, *a, **k: seen.append((spec.name, k)) or real(spec, *a, **k))
    root, _ = jena_world(tmp_path, reference_dir, ablation=True)
    assert rf.main(["--root", str(root), "--trainval-dir", str(reference_dir)]) == 0
    families = json.loads((root / rc.FAMILIES).read_text())
    assert [name for name, _ in seen] == ["roof_short"] and all("allow_ett2" not in k for _, k in seen)
    assert "etth2_long_ablation" not in families["tasks"]
    assert families["tasks_not_read"]["etth2_long_ablation"]["files"] == ["raw/ETTh2/ETTh2_cut.csv"]
