"""A40 R1 to R9 on synthetic fixtures: later rows, the logged loader, metadata and isolation, checkpoints, specs, cap.

No real external file, task folder, later row or table record is read.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from leaguetst.external import guard, isolation as iso, jobs, later, rq3x_config as rc, rq3x_guard
from leaguetst.external.split import split_digest
from leaguetst.external.tasks import SHAPES, TaskSpec, build_task, build_task_splits, choose_block
from leaguetst.search import configs_by_id
from leaguetst.table import recipe

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts"))

import rq3x_fixtures as fx  # noqa: E402
from test_external_tasks import TINY, External, reference_dir, row_values  # noqa: E402,F401 (a fixture)

PY = sys.executable


def fields(**kw) -> iso.BlockFields:
    base = dict(task="t", shape="long", input_len=336, horizon=336, files=("raw/x/a.csv",), rows_per_file=(10000,),
                aggregate_rows=1, lead=0, fill="none", offset=0, rows=5000, train_end=3000, val_end=4000)
    base.update(kw)
    return iso.BlockFields(**base)


# ---------------------------------------------------------------------------------------------- R3: row mapping

def test_row_mapping_plain_block():
    f = fields()
    assert iso.source_intervals(f, "used") == [{"file": "raw/x/a.csv", "start": 0, "end": 4000}]
    assert iso.source_intervals(f, "later") == [{"file": "raw/x/a.csv", "start": 4000, "end": 5000}]


def test_row_mapping_aggregation_and_seeded_offset():
    f = fields(aggregate_rows=6, offset=100, rows=1000, val_end=800, rows_per_file=(60000,))
    assert iso.source_intervals(f, "used") == [{"file": "raw/x/a.csv", "start": 600, "end": 5400}]
    assert iso.source_intervals(f, "later") == [{"file": "raw/x/a.csv", "start": 5400, "end": 6600}]


def test_row_mapping_leading_drop_counts_before_the_drop_and_ffill_extends_to_the_lead():
    # E2: aggregated row a counted before the drop; block row r is aggregated row lead + offset + r.
    plain = fields(aggregate_rows=2, lead=5, offset=10, rows=100, val_end=80, rows_per_file=(1000,), fill="zero")
    assert iso.aggregated_interval(plain, "used") == (15, 95)
    assert iso.source_intervals(plain, "used") == [{"file": "raw/x/a.csv", "start": 30, "end": 190}]
    ffill = fields(aggregate_rows=2, lead=5, offset=10, rows=100, val_end=80, rows_per_file=(1000,), fill="ffill")
    assert iso.aggregated_interval(ffill, "used") == (5, 95)  # down to aggregated row lead, not to 0
    assert iso.source_intervals(ffill, "used") == [{"file": "raw/x/a.csv", "start": 10, "end": 190}]
    assert iso.source_intervals(ffill, "later") == [{"file": "raw/x/a.csv", "start": 190, "end": 230}]


def test_row_mapping_appended_files_split_per_file():
    f = fields(files=("raw/j/a.csv", "raw/j/b.csv"), rows_per_file=(100, 50), rows=150, val_end=120, offset=0)
    assert iso.source_intervals(f, "used") == [{"file": "raw/j/a.csv", "start": 0, "end": 100},
                                              {"file": "raw/j/b.csv", "start": 0, "end": 20}]
    assert iso.source_intervals(f, "later") == [{"file": "raw/j/b.csv", "start": 20, "end": 50}]


def test_common_file_isolation_is_row_arithmetic():
    a = fields(task="a", offset=0, rows=5000, val_end=4000)
    b = fields(task="b", offset=4500, rows=1000, val_end=800, rows_per_file=(10000,))  # used rows 4500..5300
    c = fields(task="c", offset=5000, rows=1000, val_end=800)  # used rows 5000..5800
    out = iso.isolation("a", {"a": a, "b": b, "c": c}, {})
    assert not out["isolated"] and [h["task"] for h in out["shared"]] == ["b"]
    assert iso.isolation("a", {"a": a, "c": c}, {})["isolated"]
    other = fields(task="o", files=("raw/y/z.csv",))
    assert iso.isolation("a", {"a": a, "o": other}, {})["compared"] == []  # no common file, not the Jena pair


# ---------------------------------------------------------------------------- R3: through make-task's code path

@pytest.fixture
def ext(tmp_path) -> External:
    return External(tmp_path / "external")


def test_block_fields_follow_make_task_on_capped_aggregated_ffill_appended_sources(ext, tmp_path, reference_dir):
    held = tmp_path / "held.json"
    held.write_text(json.dumps({"datasets": {}}))
    values = row_values(3000, 9)
    values[:7, 2] = np.nan  # a leading gap: ffill drops rows before every channel has a value
    values[1500:1510, 1] = np.nan
    rel = ext.add_csv("raw/ff", "a.csv", [f"v{j}" for j in range(9)], values, frequency="10min")
    rel2 = ext.add_csv("raw/ff", "b.csv", [f"v{j}" for j in range(9)], row_values(1000, 9) + 3000)
    rel_agg = ext.add_csv("raw/agg", "a.csv", [f"v{j}" for j in range(9)], row_values(6000, 9), frequency="10min")
    specs = [
        {"name": "agg_capped", "file": rel_agg, "shape": "long", "aggregate_rows": 2, "channel_seed": 1,
         "block_seed": 5, "max_train_windows": 400},
        {"name": "ffill_capped", "file": rel, "append_files": [rel2], "shape": "long", "fill": "ffill",
         "channel_seed": 2, "block_seed": 9, "max_train_windows": 400},
        {"name": "plain", "file": rel, "shape": "long", "fill": "ffill", "channel_seed": 3, "block_seed": 0},
    ]
    for entry in specs:
        spec = TaskSpec.from_dict(entry)
        f = iso.block_fields(spec, ext.root, repo_root=tmp_path / "repo", held_out_manifest=held)
        manifest = build_task(spec, ext.root, tmp_path / "tasks", repo_root=tmp_path / "repo", held_out_manifest=held,
                              reference_dir=reference_dir, dry_run=True)
        assert (f.offset, f.rows, f.train_end, f.val_end) == (manifest["block"]["offset"], manifest["block"]["rows"],
                                                             manifest["train_end"], manifest["val_end"])
        assert f.lead == manifest["missing"]["leading_rows_dropped"] and f.aggregate_rows == spec.aggregate_rows
        assert sum(f.rows_per_file) == manifest["block"]["source_rows"]
        shape = SHAPES[spec.shape]
        offset, rows, capped = choose_block(manifest["block"]["rows_after_leading_drop"], shape, spec.max_train_windows,
                                            spec.block_seed)
        assert (f.offset, f.rows) == (offset, rows)
    capped = iso.block_fields(TaskSpec.from_dict(specs[0]), ext.root, repo_root=tmp_path / "repo", held_out_manifest=held)
    assert capped.offset > 0  # a capped block at its seeded offset
    ff = iso.block_fields(TaskSpec.from_dict(specs[1]), ext.root, repo_root=tmp_path / "repo", held_out_manifest=held)
    assert ff.lead == 7 and ff.files == (rel, rel2) and ff.rows_per_file == (3000, 1000)


def test_forward_fill_across_a_block_start_reads_rows_before_the_offset(ext, tmp_path, reference_dir):
    """fill_kept carries values from before the offset, so an ffill task's used rows start at its file start."""
    held = tmp_path / "held.json"
    held.write_text(json.dumps({"datasets": {}}))
    values = row_values(4000, 9)
    spec_entry = {"name": "ff", "shape": "long", "fill": "ffill", "channel_seed": 1, "block_seed": 3,
                  "max_train_windows": 400}
    rel = ext.add_csv("raw/ff0", "a.csv", [f"v{j}" for j in range(9)], values)
    probe = iso.block_fields(TaskSpec.from_dict({**spec_entry, "file": rel}), ext.root, repo_root=tmp_path / "repo",
                             held_out_manifest=held)
    assert probe.offset > 10
    values[probe.offset - 3: probe.offset + 2, :] = np.nan  # missing at the block start
    rel = ext.add_csv("raw/ff1", "a.csv", [f"v{j}" for j in range(9)], values)
    spec = TaskSpec.from_dict({**spec_entry, "file": rel})
    f = iso.block_fields(spec, ext.root, repo_root=tmp_path / "repo", held_out_manifest=held)
    assert f.offset == probe.offset
    manifest = build_task(spec, ext.root, tmp_path / "tasks", repo_root=tmp_path / "repo", held_out_manifest=held,
                          reference_dir=reference_dir)
    kept = np.load(tmp_path / "tasks" / "ff" / "trainval.npy")
    channel = manifest["channels"]["selected"][0]
    source_row = kept[0, 0] - 1000 * int(channel[1:])
    assert source_row == f.offset - 4  # the block's first row came from a row before the offset
    assert iso.source_intervals(f, "used")[0]["start"] == 0 <= source_row


# ---------------------------------------------------------------------------------------- R3: the Jena time map

def jena_manifest(first_a="2020-01-01 00:10:00", last_a="2021-01-01 00:00:00", rows_a=52696):
    """The external MANIFEST.json's structure: the roof files carry sha256 and bytes only (code verifier, section 6)."""
    return {"datasets": [
        {"name": "Weather (Jena, 2020)", "folder": "raw/weather_jena", "frequency": "10min", "rows": rows_a,
         "first_timestamp_kept": first_a, "last_timestamp_kept": last_a, "files": {"weather.csv": {"sha256": "x"}}},
        {"name": "Jena roof", "folder": "raw/jena_roof_raw", "frequency": "10min", "rows": 999,
         "first_timestamp_kept": "2003-01-01 00:00:00", "last_timestamp_kept": "2025-12-31 23:50:00",
         "files": {"mpi_roof_2021a.csv": {"sha256": "y", "bytes": 1}, "mpi_roof_2021b.csv": {"sha256": "z", "bytes": 1}}}]}


ROOF = {"mpi_roof_2021a.csv": {"first": "2021-01-02 00:00:00", "last": "2021-01-11 23:50:00", "rows": 1440},
        "mpi_roof_2021b.csv": {"first": "2021-07-01 00:00:00", "last": "2021-12-31 23:50:00", "rows": 100}}


def inspection_log(root: Path, per_file: dict) -> tuple[dict, Path]:
    """A synthetic logs/jena_roof_raw.inspect.json with the real log's structure, and its pin."""
    log = {"n_files": len(per_file), "rows_total": sum(v["rows"] for v in per_file.values()), "first": "x", "last": "y",
           "header_variants": [], "step_seconds_top": [], "n_gaps_gt_10min": 3, "duplicate_timestamps": 1,
           "backward_steps": 0, "missing_-9999_by_col": {}, "per_file": per_file}
    path = root / "logs" / "jena_roof_raw.inspect.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(log))
    pin = {**rc.load_rq3x()["isolation"]["jena_roof_raw_times"], "sha256": fx.sha256_file(path)}
    return pin, path


def test_the_registration_pins_the_inspection_log():
    pin = rc.load_rq3x()["isolation"]["jena_roof_raw_times"]
    assert pin["path"] == "logs/jena_roof_raw.inspect.json" and pin["section"] == "per_file"
    assert pin["sha256"] == "c4cad1b9ea148e093d989d6b80abd06fca577bd605eb805a855ea11b6e1b1a12"
    assert pin["fields"] == ["first", "last", "rows"] and pin["timestamp_format"] == iso.TIME_FORMAT


def test_the_pinned_log_loader_reads_per_file_only_at_the_pinned_digest(tmp_path):
    pin, path = inspection_log(tmp_path, ROOF)
    roof, digest = iso.load_roof_times(tmp_path, pin)
    assert roof == ROOF and digest == pin["sha256"]
    with pytest.raises(iso.MissingTimestamps, match="not the pinned"):
        iso.load_roof_times(tmp_path, {**pin, "sha256": "0" * 64})
    with pytest.raises(iso.MissingTimestamps, match="missing"):
        iso.load_roof_times(tmp_path / "nowhere", pin)


def test_jena_row_to_time_mapping_whole_file_fallback_and_widening():
    m = jena_manifest()
    a = iso.file_times(m, "raw/weather_jena/weather.csv")
    assert a["source"] == "MANIFEST entry (one file)" and not a["whole_file"]
    b = iso.file_times(m, "raw/jena_roof_raw/mpi_roof_2021a.csv", ROOF, "c4cad1b9ea14" + "0" * 52)
    assert b["source"] == "inspection log c4cad1b9ea14" and b["expected_rows"] == 1440 and not b["whole_file"]
    whole = iso.file_times(m, "raw/jena_roof_raw/mpi_roof_2021b.csv", ROOF)
    assert whole["whole_file"]  # 100 rows against about 26,500 expected: off by more than 144
    start, end = iso.interval_span(b, 6, 12)
    assert start == datetime(2021, 1, 2, 1, 0) and end == datetime(2021, 1, 2, 1, 50)
    assert iso.interval_span(whole, 0, 1) == (datetime(2021, 7, 1), datetime(2021, 12, 31, 23, 50))
    # Widening: each span by a day on both sides, so spans less than two days apart intersect.
    t = datetime(2021, 1, 1)
    assert iso.spans_intersect((t, t), (t + timedelta(hours=47), t + timedelta(hours=50)))
    assert not iso.spans_intersect((t, t), (t + timedelta(days=2, minutes=10), t + timedelta(days=3)))
    # The pair: weather.csv's used rows (2020) against a roof task's later rows starting on 2021-01-02.
    times = {"raw/weather_jena/weather.csv": a, "raw/jena_roof_raw/mpi_roof_2021a.csv": b}
    later = [{"file": "raw/jena_roof_raw/mpi_roof_2021a.csv", "start": 0, "end": 100}]
    used = [{"file": "raw/weather_jena/weather.csv", "start": 0, "end": 52696}]
    assert iso.jena_hits(later, used, times)  # 2021-01-01 00:00 and 2021-01-02 00:00 are within the widening
    used_early = [{"file": "raw/weather_jena/weather.csv", "start": 0, "end": 40000}]  # ends 2020-10-06
    assert not iso.jena_hits(later, used_early, times)


def test_jena_times_refuse_a_missing_name_field_or_format():
    m = jena_manifest()
    with pytest.raises(iso.MissingTimestamps, match="per_file"):
        iso.file_times(m, "raw/jena_roof_raw/mpi_roof_2021a.csv", {})  # no log, or no entry for the name
    with pytest.raises(iso.MissingTimestamps):
        iso.file_times(m, "raw/jena_roof_raw/mpi_roof_2021a.csv", {"mpi_roof_2021a.csv": {"first": "2021-01-02 00:00:00",
                                                                                         "last": "2021-01-11 23:50:00"}})
    with pytest.raises(iso.MissingTimestamps, match="is not"):
        iso.file_times(m, "raw/jena_roof_raw/mpi_roof_2021a.csv",
                       {"mpi_roof_2021a.csv": {"first": "02.01.2021 00:00:00", "last": "2021-01-11 23:50:00", "rows": 9}})
    two = jena_manifest()
    two["datasets"][0]["files"]["other.csv"] = {"sha256": "q"}
    with pytest.raises(iso.MissingTimestamps, match="one-file"):
        iso.file_times(two, "raw/weather_jena/weather.csv")  # the dataset fields describe one file only


def test_row_counts_beyond_144_stop_and_smaller_ones_are_printed():
    times = iso.jena_times(jena_manifest(), ["raw/weather_jena/weather.csv", "raw/jena_roof_raw/mpi_roof_2021a.csv"],
                           ROOF, "s" * 64)
    stops, notes = iso.row_count_problems(times, {"raw/weather_jena/weather.csv": 52696 + 10,
                                                  "raw/jena_roof_raw/mpi_roof_2021a.csv": 1440})
    assert stops == [] and len(notes) == 1 and times["raw/weather_jena/weather.csv"]["reader_rows"] == 52706
    stops, _ = iso.row_count_problems(times, {"raw/weather_jena/weather.csv": 52696,
                                              "raw/jena_roof_raw/mpi_roof_2021a.csv": 1440 + 145})
    assert len(stops) == 1 and "mpi_roof_2021a.csv" in stops[0]


def test_whole_file_fallback_when_only_the_readers_count_crosses_144():
    """Amendment A40, note 1 (J1): recorded count 100 rows off the timestamps, reader's 200 off, 100 apart."""
    roof = {"mpi_roof_2021a.csv": {"first": "2021-01-02 00:00:00", "last": "2021-01-11 23:50:00", "rows": 1440 + 100}}
    times = iso.jena_times(jena_manifest(), ["raw/jena_roof_raw/mpi_roof_2021a.csv"], roof, "s" * 64)
    t = times["raw/jena_roof_raw/mpi_roof_2021a.csv"]
    assert t["expected_rows"] == 1440 and not t["whole_file"]  # the recorded count alone stays within 144
    stops, notes = iso.row_count_problems(times, {"raw/jena_roof_raw/mpi_roof_2021a.csv": 1440 + 200})
    assert stops == [] and len(notes) == 1  # the two counts are 100 apart: no stop
    assert t["whole_file"] and t["rows"] == 1540 and t["reader_rows"] == 1640 and t["whole_file_rule"] == iso.WHOLE_FILE_RULE
    assert iso.interval_span(t, 0, 1) == (datetime(2021, 1, 2), datetime(2021, 1, 11, 23, 50))  # the whole span
    within = iso.jena_times(jena_manifest(), ["raw/jena_roof_raw/mpi_roof_2021a.csv"], roof, "s" * 64)
    iso.row_count_problems(within, {"raw/jena_roof_raw/mpi_roof_2021a.csv": 1440 + 144})
    assert not within["raw/jena_roof_raw/mpi_roof_2021a.csv"]["whole_file"]  # 144 off is not more than 144
    weather = iso.jena_times(jena_manifest(), ["raw/weather_jena/weather.csv"])
    stops, _ = iso.row_count_problems(weather, {"raw/weather_jena/weather.csv": 52696 + 145})
    assert stops and "MANIFEST entry" in stops[0]  # the 144-row stop covers weather.csv against its MANIFEST entry


def test_isolation_uses_the_jena_pair_across_files():
    m = jena_manifest()
    roof = fields(task="roof", files=("raw/jena_roof_raw/mpi_roof_2021a.csv",), rows_per_file=(1440,), rows=1440,
                  train_end=800, val_end=1000)
    weather = fields(task="weather", files=("raw/weather_jena/weather.csv",), rows_per_file=(52696,), rows=52696,
                     train_end=30000, val_end=40000)
    times = iso.jena_times(m, iso.jena_files([roof, weather]), ROOF)
    assert iso.isolation("roof", {"roof": roof, "weather": weather}, times)["isolated"]  # 2020-10 vs 2021-01-09
    late = fields(task="weather", files=("raw/weather_jena/weather.csv",), rows_per_file=(52696,), rows=52696,
                  train_end=30000, val_end=52696)  # used to 2021-01-01
    out = iso.isolation("roof", {"roof": roof, "weather": late}, times)
    assert out["isolated"]  # roof's later rows start 2021-01-08 22:40, more than two days after
    early_roof = fields(task="roof", files=("raw/jena_roof_raw/mpi_roof_2021a.csv",), rows_per_file=(1440,), rows=1440,
                        train_end=10, val_end=20)
    assert not iso.isolation("roof", {"roof": early_roof, "weather": late}, times)["isolated"]


def test_only_tasks_that_can_share_rows_with_a_candidate_are_read():
    files = {"cand": ("raw/a/x.csv",), "sibling": ("raw/a/x.csv",), "etth2_long_ablation": ("raw/ETTh2/e.csv",),
             "roof": ("raw/jena_roof_raw/r.csv",), "lone": ("raw/b/y.csv",)}
    candidates = {"cand"}
    assert [t for t in files if iso.needs_fields(t, files, candidates)] == ["cand", "sibling", "roof"]


# --------------------------------------------------------------------------- R8: make-task refuses a later overlap

def families_with_later(task: str, file: str, start: int, end: int, jena_span=None, jena_times=None) -> dict:
    return {"groups": {"g": {"task": task, "later_segment": {"source_rows": [{"file": file, "start": start, "end": end}],
                                                             "jena_span": jena_span}}},
            "jena_times": jena_times or {}}


def test_registered_later_hits_and_the_refused_family_is_not_listed():
    f = fields(task="new", offset=0, rows=5000, val_end=4000)
    assert iso.registered_later_hits(f, families_with_later("x", "raw/x/a.csv", 3990, 4100))
    assert not iso.registered_later_hits(f, families_with_later("x", "raw/x/a.csv", 4000, 4100))
    refused = families_with_later("x", "raw/x/a.csv", 3990, 4100)
    refused["groups"]["g"]["later_refused"] = "not isolated"
    assert not iso.registered_later_hits(f, refused)


def test_make_task_jena_check_reads_the_times_families_json_recorded():
    times = iso.jena_times(jena_manifest(), ["raw/weather_jena/weather.csv", "raw/jena_roof_raw/mpi_roof_2021a.csv"],
                           ROOF, "s" * 64)
    roof = fields(task="roof", files=("raw/jena_roof_raw/mpi_roof_2021a.csv",), rows_per_file=(1440,), rows=1440,
                  train_end=800, val_end=1000)
    span = iso.later_spans(roof, times)
    later = iso.source_intervals(roof, "later")[0]
    families = families_with_later("roof", later["file"], later["start"], later["end"], span, times)
    weather_late = fields(task="w", files=("raw/weather_jena/weather.csv",), rows_per_file=(52696,), rows=52696,
                          train_end=30000, val_end=52696)
    assert not iso.registered_later_hits(weather_late, families)  # ends 2021-01-01, later starts 2021-01-08 22:40
    longer = fields(task="w", files=("raw/weather_jena/weather.csv",), rows_per_file=(60000,), rows=60000,
                    train_end=30000, val_end=60000)
    assert iso.registered_later_hits(longer, families)[0]["jena_time_spans"]
    unrecorded = families_with_later("roof", later["file"], later["start"], later["end"], span,
                                     {"raw/jena_roof_raw/mpi_roof_2021a.csv": times["raw/jena_roof_raw/mpi_roof_2021a.csv"]})
    with pytest.raises(iso.MissingTimestamps, match="records no times"):
        iso.registered_later_hits(weather_late, unrecorded)


def test_make_task_check_fails_closed_and_never_reads_a_task_that_cannot_meet_a_segment(monkeypatch):
    import external_table

    families = families_with_later("x", "raw/x/a.csv", 10, 20)
    calls = []
    monkeypatch.setattr(iso, "block_fields", lambda *a, **k: calls.append(a) or (_ for _ in ()).throw(OSError("gone")))
    ablation = TaskSpec(name="etth2_long_ablation", file="raw/ETTh2/e.csv", shape="long", channel_seed=0, block_seed=0,
                        ablation_only=True)
    external_table.check_registered_later(ablation, "/nowhere", families, False)
    assert calls == []  # reads no file of a registered later segment: not read at all
    sharing = TaskSpec(name="s", file="raw/x/a.csv", shape="long", channel_seed=0, block_seed=0)
    with pytest.raises(ValueError, match="fails closed"):
        external_table.check_registered_later(sharing, "/nowhere", families, False)


def test_make_task_refuses_a_task_whose_used_rows_intersect_a_registered_later_segment(ext, tmp_path, reference_dir):
    rel = ext.add_csv("raw/synth", "a.csv", [f"v{j}" for j in range(9)], row_values(3000, 9))
    config = {"external_root": str(ext.root), "tasks_root": str(tmp_path / "tasks"),
              "tasks": [{"name": "s_long", "file": rel, "shape": "long", "channel_seed": 1, "block_seed": 0}]}
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(config))
    fam = tmp_path / "families.json"
    base = [PY, str(ROOT / "scripts" / "external_table.py"), "make-task", "--config", str(cfg), "--task", "s_long",
            "--trainval-dir", str(reference_dir), "--families", str(fam), "--dry-run"]
    fam.write_text(json.dumps(families_with_later("other", rel, 2390, 2500)))  # s_long uses rows 0 to 2400
    done = subprocess.run(base, capture_output=True, text=True, cwd=ROOT)
    assert done.returncode == 1 and "registered later segment" in done.stderr
    fam.write_text(json.dumps(families_with_later("other", rel, 2400, 3000)))
    done = subprocess.run(base, capture_output=True, text=True, cwd=ROOT)
    assert done.returncode == 0, done.stderr


# ----------------------------------------------------------------------------------- R1: the later-row builder

@pytest.fixture
def w(tmp_path, reference_dir):
    return fx.world(tmp_path, External, reference_dir)


def build(w, task=None, **kw):
    task = task or w["train_task"]
    return later.build_later(task, [kw.pop("spec", None) or fx.pinning_spec(w, task)], external_root=w["ext"].root,
                             tasks_root=w["tasks_root"], reference_dir=w["reference"], root=w["root"],
                             held_out_manifest=w["held"], git_hash=fx.COMMIT, **kw)


def test_builder_writes_block_rows_val_end_to_b_read_only_outside_the_repository(w):
    fx.write_families(w, fx.families_for(w))
    manifest = build(w)
    task = w["train_task"]
    store = Path(w["rq3x"]["later"]["store_root"]) / task
    values = np.load(store / "later.npy")
    block = manifest["block"]
    assert values.shape == (block["rows"] - block["val_end"], len(manifest["channels"]))
    assert manifest["rows"] == 140 and manifest["windows"] == 140 - 24 + 1
    assert manifest["halves"] == {"later_1": 47, "later_2": 47}
    raw = fx.short_values(700, 8, 3)
    cols = [int(c[1:]) for c in manifest["channels"]]
    assert np.allclose(values, raw[block["val_end"]:block["rows"]][:, cols])  # the rows after validation, in order
    for name in ("later.npy", "LATER_MANIFEST.json"):
        assert (store / name).stat().st_mode & 0o777 == 0o444
    assert set(manifest) >= {"missing", "content_check", "files", "rows", "windows", "pinned"}
    assert "train_stats" not in manifest and "mean" not in json.dumps(manifest["missing"])
    log = later.AccessLog(w["root"] / rc.ACCESS_LOG).lines()
    assert log[-1]["event"] == "build" and log[-1]["outcome"] == "written" and log[-1]["registration"] == "A40"
    with pytest.raises(later.LaterRefused, match="written once"):
        build(w)


def test_builder_refuses_without_the_owner_rule1_line_or_uncommitted(tmp_path, reference_dir):
    w = fx.world(tmp_path, External, reference_dir)
    fx.write_families(w, fx.families_for(w))
    plan = w["root"] / "docs" / "PLAN.md"
    plan.write_text(plan.read_text().replace("Rule 1 covers only ETTh1's and ILI's test split", "Rule one"))
    with pytest.raises(later.LaterRefused, match="uncommitted|rule 1"):
        build(w)
    fx.commit_all(w["root"])
    with pytest.raises(later.LaterRefused, match="rule 1"):
        build(w)
    assert later.AccessLog(w["root"] / rc.ACCESS_LOG).lines()[-1]["outcome"] == "refused"


def test_builder_refuses_a_task_not_isolated_or_not_a_family_task(w):
    fx.write_families(w, fx.families_for(w, isolated=False))
    with pytest.raises(later.LaterRefused, match="refused in families.json"):
        build(w)
    with pytest.raises(later.LaterRefused):
        build(w, task="no_such_task", spec=fx.pinning_spec(w, w["train_task"]))


def test_builder_refuses_rows_that_differ_from_the_pinned_trainval(w):
    fx.write_families(w, fx.families_for(w))
    spec = fx.pinning_spec(w, w["train_task"])
    rel = "raw/daily_a/a.csv"
    path = w["ext"].root / rel
    text = path.read_text().splitlines()
    cells = text[10].split(",")
    text[10] = ",".join([cells[0]] + [str(float(c) + 1.0) for c in cells[1:]])  # one training row changes, not the spec
    path.write_text("\n".join(text) + "\n")
    entry = next(e for e in w["ext"].entries if e["folder"] == "raw/daily_a")
    entry["files"]["a.csv"]["sha256"] = fx.sha256_file(path)
    w["ext"].write()
    with pytest.raises(later.LaterRefused, match="differ from the pinned trainval.npy"):
        build(w, spec=spec)


def test_builder_refuses_later_rows_above_the_missing_cap(tmp_path, reference_dir):
    w = fx.world(tmp_path, External, reference_dir, later_nan=True)
    fx.write_families(w, fx.families_for(w))
    with pytest.raises(later.LaterRefused, match="missing-data cap"):
        build(w)


def test_later_rows_refuse_non_finite_and_content_copies(reference_dir):
    f = fields(shape="short", input_len=104, horizon=24, rows=300, train_end=210, val_end=240, rows_per_file=(300,))
    values = np.arange(300 * 2, dtype=np.float64).reshape(300, 2)
    values[250, 0] = np.nan
    with pytest.raises(later.LaterRefused, match="finiteness"):
        later.later_rows(values, f, TaskSpec(name="t", file="raw/x/a.csv", shape="short", channel_seed=0, block_seed=0),
                         0.1)
    from leaguetst.data.datasets import load_benchmark_frame

    ett = load_benchmark_frame(str(reference_dir), "ETTh1").to_numpy()[:300, :1]
    with pytest.raises(guard.DeniedSource):
        later.content_check(["c"], ett, reference_dir)


def test_builder_keeps_the_store_outside_the_tasks_root(w):
    fx.write_families(w, fx.families_for(w))
    with pytest.raises(later.LaterRefused, match="outside the tasks root"):
        build(w, store_root=w["tasks_root"] / "later")


# ---------------------------------------------------------------------------------------------- R2: the loader

@pytest.fixture
def built(w):
    fx.write_families(w, fx.families_for(w))
    build(w)
    build(w, task=w["held_task"])
    return w


def read(w, task=None, role="scorer", **kw):
    return later.load_later(task or w["train_task"], role, root=w["root"], git_hash=kw.pop("git_hash", fx.COMMIT), **kw)


def test_loader_logs_before_returning_and_allows_one_scorer_read(built):
    values, manifest = read(built)
    lines = later.AccessLog(built["root"] / rc.ACCESS_LOG).lines()
    assert lines[-1]["event"] == "read" and lines[-1]["outcome"] == "returned" and lines[-1]["caller"]["role"] == "scorer"
    assert set(lines[-1]) >= {"time", "git_hash", "caller", "task", "registration", "heldout_release_exists"}
    assert values.shape[0] == manifest["rows"]
    with pytest.raises(later.LaterRefused, match="once already"):
        read(built)
    assert later.AccessLog(built["root"] / rc.ACCESS_LOG).lines()[-1]["outcome"] == "refused"


def test_loader_one_relaunch_at_the_same_commit_naming_the_failed_read(built):
    read(built)
    first = later.AccessLog(built["root"] / rc.ACCESS_LOG).reads(built["train_task"])[0]["line_id"]
    with pytest.raises(later.LaterRefused, match="not this task's scorer read"):
        read(built, relaunch="0" * 16)
    with pytest.raises(later.LaterRefused, match="failed run's commit"):
        read(built, relaunch=first, git_hash="b" * 40)
    read(built, relaunch=first)
    with pytest.raises(later.LaterRefused, match="relaunch is spent"):
        read(built, relaunch=first)


def test_loader_refuses_a_relaunch_when_the_failed_run_wrote_its_output(built):
    read(built)
    first = later.AccessLog(built["root"] / rc.ACCESS_LOG).reads(built["train_task"])[0]["line_id"]
    out = built["root"] / rc.LATER_JSON / f"{built['train_task']}.json"
    out.parent.mkdir(parents=True)
    out.write_text("{}")
    with pytest.raises(later.LaterRefused, match="wrote its output"):
        read(built, relaunch=first)


def test_loader_allows_the_verifier_once(built):
    read(built, role="verifier")
    with pytest.raises(later.LaterRefused, match="verifier has read"):
        read(built, role="verifier")
    with pytest.raises(later.LaterRefused, match="role"):
        read(built, role="analysis")


def test_loader_refuses_a_held_out_task_without_the_release_file(built):
    with pytest.raises(later.LaterRefused, match="held-out task without"):
        read(built, task=built["held_task"])
    (built["root"] / rc.RELEASE).write_text(json.dumps({"decision": "fixture"}))
    values, _ = read(built, task=built["held_task"])
    assert len(values) and later.AccessLog(built["root"] / rc.ACCESS_LOG).lines()[-1]["heldout_release_exists"]


def test_loader_refuses_a_task_not_in_families_and_a_tampered_store(built):
    with pytest.raises(later.LaterRefused, match="not a family task"):
        read(built, task="other_task")
    store = Path(built["rq3x"]["later"]["store_root"]) / built["train_task"] / "later.npy"
    os.chmod(store, 0o644)
    with pytest.raises(later.LaterRefused, match="writable"):
        read(built)
    assert later.AccessLog(built["root"] / rc.ACCESS_LOG).reads(built["train_task"]) == []


def test_later_windows_start_at_val_end_minus_l_and_halves_exclude_straddlers():
    trainval = np.arange(300, dtype=np.float64)[:, None]
    later_rows = np.arange(300, 360, dtype=np.float64)[:, None]
    ds = later.later_dataset(trainval, later_rows, 104, 24)
    assert len(ds) == 60 - 24 + 1
    x, y = ds[0]
    assert float(x[0, 0]) == 300 - 104 and float(y[0, 0]) == 300  # inputs from val_end - L, targets after val_end
    halves = later.half_windows(60, 24, len(ds))
    assert list(halves["later_1"]) == list(range(0, 7)) and list(halves["later_2"]) == list(range(30, 37))
    assert not set(range(7, 30)) & (set(halves["later_1"]) | set(halves["later_2"]))


# --------------------------------------------------------------------------------------------- R4: checkpoints

def test_a_saved_checkpoint_rescores_to_its_best_val_mse(ext, tmp_path, reference_dir):
    from leaguetst.external.table import run_task_entry

    held = tmp_path / "held.json"
    held.write_text(json.dumps({"datasets": {}}))
    rel = ext.add_csv("raw/daily", "d.csv", [f"d{j}" for j in range(7)], fx.short_values(400, 7), frequency="1d")
    spec = TaskSpec.from_dict({"name": "ck_short", "file": rel, "shape": "short", "channel_seed": 0, "block_seed": 0})
    build_task(spec, ext.root, tmp_path / "tasks", repo_root=tmp_path / "repo", held_out_manifest=held,
               reference_dir=reference_dir)
    training = {**recipe("ILI", epochs=3, patience=3)}
    record = run_task_entry(item="T", task_dir=tmp_path / "tasks" / "ck_short", seed=1, config_key="tiny",
                            model_config=TINY, training=training, device=torch.device("cpu"),
                            checkpoint_path=tmp_path / "ckpt" / "tiny.pt", perwindow_path=tmp_path / "pw" / "tiny.npy")
    datasets, _, manifest = build_task_splits(tmp_path / "tasks" / "ck_short", ("val",))
    scored = later.score(tmp_path / "ckpt" / "tiny.pt", TINY, datasets["val"].n_vars, 104, 24, datasets,
                         training["batch_size"])["val"]
    assert later.within_tolerance(scored["mse"], record["best_val_mse"])
    assert np.allclose(scored["per_window"], np.load(tmp_path / "pw" / "tiny.npy"), rtol=1e-5)
    assert fx.sha256_file(tmp_path / "ckpt" / "tiny.pt") == record["checkpoint_sha256"]


def test_tolerance_scales_above_one():
    assert later.within_tolerance(1.0 + 9e-7, 1.0) and not later.within_tolerance(1.0 + 2e-6, 1.0)
    assert later.within_tolerance(50.0 + 4e-5, 50.0) and not later.within_tolerance(50.0 + 6e-5, 50.0)
    assert later.within_tolerance(0.2 + 9e-7, 0.2) and not later.within_tolerance(0.2 + 2e-6, 0.2)


def test_retention_checks_every_checkpoint_and_perwindow_of_family_tasks(tmp_path):
    def record(folder: Path, item: str, task: str, key: str, payload: bytes) -> None:
        (folder / "ckpt").mkdir(parents=True, exist_ok=True)
        (folder / "perwindow").mkdir(exist_ok=True)
        (folder / "records").mkdir(exist_ok=True)
        (folder / "ckpt" / f"{key}.pt").write_bytes(payload)
        (folder / "perwindow" / f"{key}.npy").write_bytes(payload + b"p")
        (folder / "records" / f"{key}.json").write_text(json.dumps({
            "item": item, "dataset": task, "checkpoint": f"{key}.pt", "perwindow": f"{key}.npy",
            "checkpoint_sha256": fx.sha256_file(folder / "ckpt" / f"{key}.pt"),
            "perwindow_sha256": fx.sha256_file(folder / "perwindow" / f"{key}.npy")}))

    xt = tmp_path / "XT" / "fam_T24_s2021"
    record(xt, "XT", "fam", "c1", b"one")
    record(xt, "XT", "fam", "c2", b"two")
    record(tmp_path / "XT" / "other_T24_s2021", "XT", "other", "c3", b"three")
    ok = later.retention_problems({"XT": tmp_path / "XT"}, ["fam"])
    assert ok["ok"] and ok["records"] == 2 and ok["files_checked"] == 4
    (xt / "ckpt" / "c2.pt").write_bytes(b"changed")
    (xt / "perwindow" / "c1.npy").unlink()
    bad = later.retention_problems({"XT": tmp_path / "XT"}, ["fam"])
    assert not bad["ok"] and len(bad["problems"]) == 2
    assert not later.retention_problems({"E1": tmp_path / "XT"}, ["fam"])["ok"]
    remote = {"XT/fam_T24_s2021/ckpt/c1.pt": fx.sha256_file(xt / "ckpt" / "c1.pt"),
              "XT/fam_T24_s2021/ckpt/c2.pt": "0" * 64, "XT/fam_T24_s2021/ckpt/c9.pt": "1" * 64}
    assert later.zaratan_deletable(remote, tmp_path) == ["XT/fam_T24_s2021/ckpt/c1.pt"]
    verify = tmp_path / "repo" / rc.VERIFY
    verify.mkdir(parents=True)
    assert not later.mac_deletion_allowed(tmp_path / "repo")
    (verify / "rq3x_train_verified").write_text("x")
    assert not later.mac_deletion_allowed(tmp_path / "repo")
    (verify / "rq3x_heldout_verified").write_text("x")
    assert later.mac_deletion_allowed(tmp_path / "repo")


# ------------------------------------------------------------------------------- R5, R6, R7, R9: specs and cap

def test_yardstick_ids_re_derive_from_configs_by_id_and_the_seeded_pair_draw():
    """configs/rq3x.json's 32 ids: 148 s296 twin pairs keyed by architecture and dropout in order of first
    appearance; numpy.random.default_rng(20261207).choice(148, 16, replace=False)."""
    rq3x = rc.load_rq3x()
    table = configs_by_id()
    s296 = [cid for cid, c in table.items() if c.n_heads == 4 and c.dropout in (0.0, 0.2)]
    pairs: dict[tuple, dict[bool, str]] = {}
    for cid in s296:
        c = table[cid]
        pairs.setdefault((c.patch_len, c.stride, c.n_layers, c.d_model, c.ff_ratio, c.dropout), {})[c.instance_norm] = cid
    keys = list(pairs)
    assert len(keys) == 148 and all(len(v) == 2 for v in pairs.values())
    drawn = np.random.default_rng(rq3x["runs"]["yardstick"]["pair_draw_seed"]).choice(148, 16, replace=False)
    ids = {pairs[keys[i]][flag] for i in drawn for flag in (True, False)}
    assert set(rq3x["runs"]["yardstick"]["config_ids"]) == ids
    assert jobs.subset_ids("y16") == [c for c in s296 if c in ids] == rq3x["runs"]["yardstick"]["config_ids"]


def test_pt42_configs_are_the_yaml_with_instance_norm_on_and_off():
    for shape, dataset in (("long", "ETTh1"), ("short", "ILI")):
        from leaguetst.table import patchtst42_config

        configs = jobs.pt42_configs(shape)
        assert list(configs) == [f"patchtst42_{shape}_in1", f"patchtst42_{shape}_in0"]
        base = patchtst42_config(dataset)
        assert configs[f"patchtst42_{shape}_in1"] == {**base, "instance_norm": True}
        assert configs[f"patchtst42_{shape}_in0"] == {**base, "instance_norm": False}
        assert jobs.pt42_recipe(dataset) == recipe(dataset, epochs=100, patience=100)


@pytest.fixture
def plan_world(tmp_path, reference_dir, monkeypatch):
    """A world whose registration is the real one with this world's split, for jobs.rq3x_registration."""
    w = fx.world(tmp_path, External, reference_dir)
    families = fx.families_for(w)
    monkeypatch.setattr(jobs, "rq3x_registration", lambda: w["rq3x"])
    return SimpleNamespace(w=w, families=families, dirs=[w["tasks_root"] / w["train_task"]],
                           pilot={"long": 4.2, "short_per_window": 0.001})


def test_plan_pt42_packs_one_shard_of_20_runs_per_task_with_the_100_epoch_recipe(plan_world):
    w = plan_world.w
    spec = jobs.plan_rq3x_spec("RQ3X_PT42", plan_world.dirs, w["split"], plan_world.families, seeds=range(2021, 2031))
    assert spec["subset"] == "pt42" and spec["gpu"] == "mig" and spec["array_size"] == 1
    shard = spec["shards"][0]
    assert len(shard["runs"]) == 20 and {r["config_id"] for r in shard["runs"]} == set(jobs.pt42_configs("short"))
    assert spec["tasks"][w["train_task"]]["training"] == recipe("ILI", epochs=100, patience=100)
    windows = spec["tasks"][w["train_task"]]["train_windows"]
    seconds = 20 * 100 * 0.38 * windows / 549
    assert spec["estimate"]["shard_seconds"] == [round(seconds, 1)]
    assert spec["estimate"]["worst_case_su"] == round(jobs.booking([seconds])["worst_case_su"], 2)
    with pytest.raises(ValueError, match="seeds"):
        jobs.plan_rq3x_spec("RQ3X_PT42", plan_world.dirs, w["split"], plan_world.families, seeds=[2031])
    with pytest.raises(ValueError, match="exactly the registered seeds"):
        jobs.plan_rq3x_spec("RQ3X_PT42", plan_world.dirs, w["split"], plan_world.families, seeds=range(2021, 2030))
    with pytest.raises(ValueError, match="MIG"):
        jobs.plan_rq3x_spec("RQ3X_PT42", plan_world.dirs, w["split"], plan_world.families, seeds=range(2021, 2031),
                            gpu="a100")
    with pytest.raises(ValueError, match="already in another RQ3X_PT42 spec"):
        jobs.plan_rq3x_spec("RQ3X_PT42", plan_world.dirs, w["split"], plan_world.families, seeds=range(2021, 2031),
                            existing=[spec])
    assert jobs.rq3x_spec_names(spec) == {"RQ3X_PT42_short.json"}


def test_plan_refuses_a_task_that_is_not_a_family_task(plan_world):
    families = json.loads(json.dumps(plan_world.families))
    for group in families["groups"].values():
        group["task"] = None
    with pytest.raises(ValueError, match="not a family task"):
        jobs.plan_rq3x_spec("RQ3X_PT42", plan_world.dirs, plan_world.w["split"], families, seeds=range(2021, 2031))


def test_plan_y16_takes_exactly_the_32_yardstick_ids_at_a_yardstick_seed(plan_world):
    w = plan_world.w
    spec = jobs.plan_rq3x_spec("RQ3X_Y16", plan_world.dirs, w["split"], plan_world.families, seed=2022,
                               pilot=plan_world.pilot)
    assert spec["shards"][0]["config_ids"] == w["rq3x"]["runs"]["yardstick"]["config_ids"]
    assert spec["tasks"][w["train_task"]]["training"] == recipe("ILI")
    with pytest.raises(ValueError, match="yardstick runs at seeds"):
        jobs.plan_rq3x_spec("RQ3X_Y16", plan_world.dirs, w["split"], plan_world.families, seed=2021,
                            pilot=plan_world.pilot)
    with pytest.raises(ValueError, match="pilot"):
        jobs.plan_rq3x_spec("RQ3X_Y16", plan_world.dirs, w["split"], plan_world.families, seed=2022)


def test_rq3x_cap_counts_every_capped_spec_and_one_relaunch():
    def spec(item, su, largest):
        return {"item": item, "estimate": {"worst_case_su": su, "largest_shard_su": largest}}

    out = jobs.rq3x_cap(spec("RQ3X_PT42", 100.0, 24.5), [spec("RQ3X_Y16", 200.0, 12.25), spec("XT", 900.0, 99.0)],
                        500.0)
    assert out["bookings_su"] == 300.0 and out["one_relaunch_su"] == 24.5 and out["total_su"] == 324.5
    with pytest.raises(ValueError, match="would pass 500"):
        jobs.rq3x_cap(spec("RQ3X_PT42", 260.0, 24.5), [spec("RQ3X_Y16", 220.0, 12.25)], 500.0)
    assert jobs.booking([7661.0])["worst_case_su"] == 24.5  # A40's planning arithmetic: 3.5 h booked per long family


def test_booking_is_array_size_times_the_largest_shard_limit_as_zrun_books():
    """Short tasks of different training windows give shards of different lengths; zrun books one --time for all."""
    short_small, short_large = 0.38 * 300 / 549 * 2000, 0.38 * 2000 / 549 * 2000
    out = jobs.booking([short_small, short_large])
    alone = jobs.booking([short_large])
    assert out["largest_shard_su"] == alone["largest_shard_su"] == alone["worst_case_su"]
    assert out["worst_case_su"] == 2 * alone["worst_case_su"] and out["suggested_time"] == alone["suggested_time"]
    assert out["worst_case_su"] > jobs.booking([short_small])["worst_case_su"] + alone["worst_case_su"] - 1e-9


def test_rq3x_specs_go_only_to_the_specs_folder_under_registered_names(tmp_path):
    import external_table

    args = SimpleNamespace(item="RQ3X_PT42", subset="pt42", out=str(tmp_path / "RQ3X_PT42_long.json"))
    with pytest.raises(SystemExit, match="only to results/external/specs"):
        external_table.plan_rq3x(args, {}, [], [], tmp_path)
    y16 = {"item": "RQ3X_Y16", "shape": "long", "seed": 2022, "tasks": {"a": {}, "b": {}}}
    assert jobs.rq3x_spec_names(y16) == {"RQ3X_Y16_s2022.json", "RQ3X_Y16_s2022_long.json"}
    s296 = {"item": "RQ3X_S296", "shape": "long", "seed": 2021, "tasks": {"pems03_long": {}}}
    assert jobs.rq3x_spec_names(s296) == {"RQ3X_S296_s2021.json", "RQ3X_S296_s2021_pems03_long.json"}


def test_owner_decisions_need_a_full_quoted_line_of_a_dated_owner_decision_block(tmp_path):
    root = fx.scratch_repo(tmp_path, fx.registration())
    assert rc.owner_decision_problem(fx.DECISION_T, ["final_v2"], root) == ""
    assert rc.owner_decision_problem("* " + fx.DECISION_T, ["final_v2"], root) == ""
    assert "60 characters" in rc.owner_decision_problem("8 Dec 2026", ["final_v2"], root)  # a bare date
    a40_line = 'Owner, 2026-12-09: "Stage T may run before prereg/final_v2.json is committed, says this amendment line."'
    assert "Owner decision" in rc.owner_decision_problem(a40_line, ["final_v2"], root)  # under the A40 heading
    assert "not a full line" in rc.owner_decision_problem(fx.DECISION_T[:-10], ["final_v2"], root)
    assert "does not name" in rc.owner_decision_problem(fx.DECISION_T, ["RQ3X_S296"], root)
    s296 = ("RQ3X_S296 may run for the family task fam_a_short at seed 2021, outside the 500 SU cap, as the owner "
            "decided today.")
    assert rc.owner_decision_problem(s296, ["RQ3X_S296", "fam_a_short"], root) == ""
    assert "does not name" in rc.owner_decision_problem(s296, ["RQ3X_S296", "pems03_long"], root)
    assert rc.stage_gate(root, "train", "8 Dec 2026")  # refused
    assert rc.stage_gate(root, "train", fx.DECISION_T) == ""


def test_plan_s296_needs_the_owner_decision_and_an_uncovered_task(plan_world):
    w = plan_world.w
    with pytest.raises(ValueError, match="owner"):
        jobs.plan_rq3x_spec("RQ3X_S296", plan_world.dirs, w["split"], plan_world.families, seed=2021,
                            pilot=plan_world.pilot)
    with pytest.raises(ValueError, match="XT covers"):
        jobs.plan_rq3x_spec("RQ3X_S296", plan_world.dirs, w["split"], plan_world.families, seed=2021,
                            pilot=plan_world.pilot, owner_decision="Owner, 2026-12-09", xt_covered=[w["train_task"]])
    spec = jobs.plan_rq3x_spec("RQ3X_S296", plan_world.dirs, w["split"], plan_world.families, seed=2021,
                               pilot=plan_world.pilot, owner_decision="Owner, 2026-12-09")
    assert sum(len(s["config_ids"]) for s in spec["shards"]) == 296 and spec["owner_decision"]


def test_shard_job_pt42_refuses_other_configs_recipes_and_devices(plan_world, monkeypatch):
    w = plan_world.w
    spec = jobs.plan_rq3x_spec("RQ3X_PT42", plan_world.dirs, w["split"], plan_world.families, seeds=range(2021, 2031))
    job, entries = jobs.shard_job(spec, 0, w["tasks_root"], w["split"], "mig-1g.5gb")
    assert sorted(job["runs"]) == sorted([[k, s] for k in jobs.pt42_configs("short") for s in range(2021, 2031)])
    assert len(job["runs"]) == 20
    assert dict(entries) == jobs.pt42_configs("short")
    with pytest.raises(ValueError, match="runs on mig"):
        jobs.shard_job(spec, 0, w["tasks_root"], w["split"], "a100")
    bad = json.loads(json.dumps(spec))
    bad["shards"][0]["model_configs"]["patchtst42_short_in0"]["d_model"] = 32
    with pytest.raises(ValueError, match="not PatchTST/42's config"):
        jobs.shard_job(bad, 0, w["tasks_root"], w["split"])
    bad = json.loads(json.dumps(spec))
    bad["tasks"][w["train_task"]]["training"]["epochs"] = 30
    with pytest.raises(ValueError, match="recipe"):
        jobs.shard_job(bad, 0, w["tasks_root"], w["split"])
    bad = json.loads(json.dumps(spec))
    bad["gpu"] = "a100"
    with pytest.raises(ValueError, match="MIG"):
        jobs.shard_job(bad, 0, w["tasks_root"], w["split"])


def test_run_trains_each_pt42_seed_into_its_own_folder(plan_world, monkeypatch, tmp_path):
    import external_table
    from leaguetst.external import table

    w = plan_world.w
    spec = jobs.plan_rq3x_spec("RQ3X_PT42", plan_world.dirs, w["split"], plan_world.families, seeds=range(2021, 2031))
    spec_path = tmp_path / "pt42.json"
    spec_path.write_text(json.dumps(spec))
    calls = []
    monkeypatch.setattr(table, "run_task_entries",
                        lambda job, entries, out_dir, device, timing_path=None: calls.append(
                            (job["seed"], [k for k, _ in entries], Path(out_dir).name)) or {"done": len(entries)})
    monkeypatch.setattr(external_table, "load_split", lambda path: w["split"])
    args = SimpleNamespace(index=0, spec=str(spec_path), tasks_root=str(w["tasks_root"]), config=None, device="cpu",
                           runs_root=str(tmp_path / "runs"))
    assert external_table.run(args) == 0
    task = w["train_task"]
    assert calls == [(s, ["patchtst42_short_in0", "patchtst42_short_in1"], f"{task}_T24_s{s}") for s in range(2021, 2031)]


def test_later_scoring_runs_on_the_mac_only(monkeypatch):
    import platform

    monkeypatch.setattr(platform, "system", lambda: "Linux")
    with pytest.raises(later.LaterRefused, match="Mac only"):
        later.require_mac_cpu()


# --------------------------------------------------------------------------------------------- R8: the firewall

def imports_of(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module)
            out |= {f"{node.module}.{a.name}" for a in node.names}
    return out


LATER_IMPORTERS = {"leaguetst/external/later.py", "scripts/rq3x_later.py", "scripts/external_table.py"}


def test_only_the_scorer_and_the_builder_import_the_later_loader_and_rl4_never_does():
    offenders = []
    for path in sorted(list((ROOT / "leaguetst").rglob("*.py")) + list((ROOT / "scripts").rglob("*.py"))):
        rel = path.relative_to(ROOT).as_posix()
        if rel in LATER_IMPORTERS:
            continue
        if any(m == "leaguetst.external.later" or m.startswith("leaguetst.external.later.") for m in imports_of(path)):
            offenders.append(rel)
    assert offenders == []
    rl4 = ROOT / "leaguetst" / "rl4"
    for path in sorted(rl4.rglob("*.py")) if rl4.exists() else []:
        assert not any("external.later" in m for m in imports_of(path)), path


def test_the_table_and_search_path_never_loads_the_later_module():
    code = ("import sys; import leaguetst.external.table, leaguetst.external.jobs, leaguetst.external.tasks, "
            "leaguetst.external.isolation, leaguetst.external.rq3x_guard, leaguetst.search, leaguetst.table; "
            "assert 'leaguetst.external.later' not in sys.modules")
    done = subprocess.run([PY, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    from leaguetst.data.trainval import TestSplitLocked

    with pytest.raises(TestSplitLocked):
        build_task_splits("/nonexistent", ("train", "test"))


def test_rq3x_guard_is_standard_library_only_and_matches_the_registration():
    mods = imports_of(ROOT / "leaguetst" / "external" / "rq3x_guard.py")
    assert not any(m.startswith("leaguetst") for m in mods)
    rq3x = rc.load_rq3x()
    assert set(rq3x_guard.LATER_ROOTS) == {rq3x["later"]["store_root"], rq3x["later"]["scores_root"]}
    assert set(rq3x_guard.RQ3X_ITEMS) == set(jobs.RQ3X_ITEMS)


def test_rl_firewall_refuses_rq3x_rows_and_paths(tmp_path):
    for item in ("RQ3X_S296", "RQ3X_Y16", "RQ3X_PT42"):
        with pytest.raises(rq3x_guard.RQ3XFirewall):
            rq3x_guard.refuse_rq3x_rows([{"item": "XT"}, {"item": item}])
    assert rq3x_guard.refuse_rq3x_rows([{"item": "XT"}, {"item": "XT_PILOT"}]) == [{"item": "XT"}, {"item": "XT_PILOT"}]
    for path in ("results/rq3x/families.json", "./results/rq3x/later/t.json", "/Users/diyap/leaguetst_external/later/t",
                 "/Users/diyap/leaguetst_external/later_scores/t/XT/k.npy", "/tmp/x/later.npy", "x/LATER_MANIFEST.json",
                 str(ROOT / "results" / "rq3x" / "rq3x_train.json")):
        with pytest.raises(rq3x_guard.RQ3XFirewall):
            rq3x_guard.refuse_rq3x_path(path, repo_root=ROOT)
    rq3x_guard.refuse_rq3x_path("results/external/ledger.jsonl", repo_root=ROOT)
    rq3x_guard.refuse_rq3x_path("/Users/diyap/leaguetst_external/tasks/t/trainval.npy", repo_root=ROOT)


def test_remote_scan_finds_later_files(tmp_path):
    (tmp_path / "a" / "later_scores" / "t").mkdir(parents=True)
    (tmp_path / "a" / "later_scores" / "t" / "k.npy").write_bytes(b"x")
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "later.npy").write_bytes(b"x")
    (tmp_path / "b" / "LATER_MANIFEST.json").write_text("{}")
    (tmp_path / "c" / "results" / "rq3x" / "later").mkdir(parents=True)
    (tmp_path / "c" / "results" / "rq3x" / "later" / "t.json").write_text("{}")
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "trainval.npy").write_bytes(b"x")
    assert rq3x_guard.later_files(tmp_path) == ["a/later_scores/t/k.npy", "b/LATER_MANIFEST.json", "b/later.npy",
                                                "c/results/rq3x/later/t.json"]


@pytest.mark.skipif(not (ROOT / "leaguetst" / "rl4").exists(), reason="leaguetst/rl4 is not on this branch")
def test_rl4_tables_call_the_rq3x_firewall():
    """A40 R8: the RL table builder and every attempt-4 provenance allowlist refuse RQ3X rows and paths."""
    rl4 = ROOT / "leaguetst" / "rl4"
    assert any("leaguetst.external.rq3x_guard" in imports_of(p) or
               any(m.startswith("leaguetst.external.rq3x_guard") for m in imports_of(p)) for p in rl4.rglob("*.py"))


def test_scorer_never_writes_to_the_ledger_or_runs():
    import rq3x_later

    for bad in ("results/runs/XT/x.json", "results/external/ledger.jsonl", "results/runs"):
        with pytest.raises(SystemExit):
            rq3x_later.check_output_path(ROOT / bad, ROOT)
    rq3x_later.check_output_path(ROOT / "results" / "rq3x" / "later" / "t.json", ROOT)


def test_the_committed_split_still_has_the_registered_digest():
    config = json.loads((ROOT / "configs" / "external_tasks.json").read_text())
    assert split_digest(config["split"]) == rc.load_rq3x()["split"]["sha256"]


def test_pilot_identity_paths_match_the_registration():
    from leaguetst.external import rq3x_records

    assert list(rq3x_records.PILOT_IDENTITY_PATHS) == rc.load_rq3x()["runs"]["twin_table"]["pilot_identity_paths"]
