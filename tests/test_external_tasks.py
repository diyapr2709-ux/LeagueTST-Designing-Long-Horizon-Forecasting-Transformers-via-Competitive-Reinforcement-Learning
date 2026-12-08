"""External task folders and the deny guard, on synthetic fixtures only."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from leaguetst.data.datasets import load_benchmark_frame
from leaguetst.data import trainval as trainval_module
from leaguetst.data.trainval import make_trainval
from leaguetst.external import guard
from leaguetst.external.table import run_task_entries
from leaguetst.external.tasks import (
    MAX_TRAIN_WINDOWS,
    SHAPES,
    TaskSpec,
    aggregate,
    build_task,
    build_task_splits,
    check_task,
    max_block_rows,
    step_minutes,
)
from leaguetst.external.readers import forward_fill, leading_missing_rows
from leaguetst.ledger import row_from_record
from leaguetst.table import recipe, run_entries

TINY = {
    "patch_len": 8, "stride": 4, "n_layers": 1, "n_heads": 2, "d_model": 16,
    "ff_ratio": 1, "dropout": 0.0, "instance_norm": True, "channel_mode": "independent",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_values(n_rows: int, n_cols: int) -> np.ndarray:
    """Column j holds row + 1000 j, so any channel tells which source row a value came from."""
    return np.arange(n_rows, dtype=np.float64)[:, None] + 1000.0 * np.arange(n_cols)[None, :]


ETT2_ENTRY = {"role": "ablation_only", "cut_applied": "kept rows before 2017-10-24 00:00:00",
              "last_timestamp_kept": "2017-10-23 23:00:00", "firewall_decision": "ALLOWED WITH CUT; ABLATION ONLY"}


class External:
    """A synthetic external root: raw files plus a MANIFEST.json that declares them.

    Files added under one folder join one dataset entry; entries default to role main_training and an
    ALLOWED firewall decision, as the real manifest records them.
    """

    def __init__(self, root: Path):
        self.root = root
        self.entries: list[dict] = []
        self.extra: dict = {}
        root.mkdir(parents=True, exist_ok=True)

    def add_csv(self, folder: str, file: str, columns: list[str], values: np.ndarray, frequency: str = "1h",
                date: list | None = None, **entry) -> str:
        frame = pd.DataFrame(values, columns=columns)
        frame.insert(0, "date", date if date is not None else pd.date_range("2001-01-01", periods=len(values), freq="h"))
        path = self.root / folder / file
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
        return self._declare(folder, file, path, frequency, entry)

    def add_frame(self, folder: str, file: str, frame: pd.DataFrame, frequency: str = "1h", **entry) -> str:
        path = self.root / folder / file
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
        return self._declare(folder, file, path, frequency, entry)

    def add_text(self, folder: str, file: str, text: str, frequency: str, **entry) -> str:
        path = self.root / folder / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return self._declare(folder, file, path, frequency, entry)

    def add_tsf(self, folder: str, file: str, series: list[tuple[str, str, np.ndarray]], frequency: str = "1d",
                extra: str | None = None, **entry) -> str:
        lines = ["# synthetic", "@relation synth", "@attribute series_name string"]
        if extra:
            lines.append(f"@attribute {extra} string")
        lines += ["@attribute start_timestamp date", "@frequency daily", "@missing false", "@data"]
        for name, start, values in series:
            attrs = [name] + ([f"{extra}_{name}"] if extra else []) + [start]
            lines.append(":".join(attrs) + ":" + ",".join(repr(float(v)) for v in values))
        path = self.root / folder / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n")
        return self._declare(folder, file, path, frequency, entry)

    def _declare(self, folder, file, path, frequency, entry) -> str:
        declared = {file: {"sha256": sha(path), "bytes": path.stat().st_size}}
        same = [e for e in self.entries if e["folder"] == folder]
        if same:
            same[0]["files"].update(declared)
            same[0].update(entry)
        else:
            defaults = {"role": "main_training", "firewall_decision": "ALLOWED: synthetic"}
            self.entries.append({"name": entry.pop("name", folder), "folder": folder, "frequency": frequency,
                                 "files": declared, **defaults, **entry})
        self.write()
        return f"{folder}/{file}"

    def write(self) -> None:
        (self.root / "MANIFEST.json").write_text(json.dumps({"datasets": self.entries, **self.extra}))


@pytest.fixture
def ext(tmp_path) -> External:
    return External(tmp_path / "external")


REFERENCE: dict[str, Path] = {}
ETT_COLUMNS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
ILI_COLUMNS = ["% WEIGHTED ILI", "%UNWEIGHTED ILI", "AGE 0-4", "AGE 5-24", "ILITOTAL", "NUM. OF PROVIDERS", "OT"]


@pytest.fixture(scope="session")
def reference_dir(tmp_path_factory) -> Path:
    """Train and validation copies of noise-like stand-ins for ETTh1 and ILI, for the content check.

    Noise keeps the shared smooth synthetic benchmarks (and the ramps used here) far from the references, so
    only a real copy correlates; the copies tested below are cut from these files.
    """
    rng = np.random.default_rng(99)
    src = tmp_path_factory.mktemp("reference_src")
    for rel, columns, rows, freq in (("ETT-small/ETTh1.csv", ETT_COLUMNS, 17420, "h"),
                                     ("illness/national_illness.csv", ILI_COLUMNS, 966, "W")):
        values = rng.normal(size=(rows, len(columns))) + np.linspace(0, 2, rows)[:, None] + 20.0
        frame = pd.DataFrame(values, columns=columns)
        frame.insert(0, "date", pd.date_range("2016-07-01", periods=rows, freq=freq))
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(src / rel, index=False)
    out = tmp_path_factory.mktemp("reference_trainval")
    make_trainval(src, out)
    return out


@pytest.fixture(autouse=True)
def _reference(reference_dir):
    REFERENCE["dir"] = reference_dir


@pytest.fixture
def held_out(tmp_path) -> Path:
    path = tmp_path / "held_out_manifest.json"
    path.write_text(json.dumps({"datasets": {"ETTh1": {"sha256": "a" * 64, "source_sha256": "b" * 64}}}))
    return path


def build(spec: dict, ext: External, tmp_path: Path, held_out: Path, **kwargs) -> dict:
    defaults = {"channel_seed": 1, "block_seed": 2}
    return build_task(TaskSpec.from_dict({**defaults, **spec}), ext.root, tmp_path / "tasks",
                      repo_root=tmp_path / "repo", held_out_manifest=held_out,
                      **{"reference_dir": REFERENCE["dir"], **kwargs})


def long_source(ext: External, rows: int = 4000, cols: int = 9, folder: str = "raw/synth") -> str:
    return ext.add_csv(folder, "synth.csv", [f"v{j}" for j in range(cols)], row_values(rows, cols))


# ---------------------------------------------------------------- deny guard

DENIED_TASK_NAMES = ["ETTh1_long", "ETTm1_long", "ILI_short", "national_illness", "influenza_weekly", "flu_weekly",
                     "fluview_short", "ILINet_short", "covid_daily", "pneumonia_weekly", "respiratory_weekly",
                     "kdd_cup_2018_beijing"]


@pytest.mark.parametrize("name", DENIED_TASK_NAMES)
def test_denied_dataset_names_are_refused(name, ext, tmp_path, held_out):
    rel = long_source(ext)
    with pytest.raises(guard.DeniedSource):
        build({"name": name, "file": rel, "shape": "long"}, ext, tmp_path, held_out)
    assert not (tmp_path / "tasks").exists()


@pytest.mark.parametrize("folder", ["raw/ETTh1", "raw/illness", "raw/ETTm1", "raw/fluview", "raw/covid_deaths"])
def test_denied_file_paths_are_refused(folder, ext, tmp_path, held_out):
    rel = long_source(ext, folder=folder)
    with pytest.raises(guard.DeniedSource):
        build({"name": "renamed", "file": rel, "shape": "long"}, ext, tmp_path, held_out)
    assert not (tmp_path / "tasks").exists()


DENIED_COLUMNS = ["ETTh1_OT", "ETTm1", "% WEIGHTED ILI", "ILITOTAL", "national_illness", "Influenza A", "flu",
                  "FluView", "ILINet_total", "covid_cases", "PNEUMONIA", "no influenza", "fluid", "flux"]


@pytest.mark.parametrize("column", DENIED_COLUMNS)
def test_denied_columns_are_refused(column, ext, tmp_path, held_out):
    columns = [f"v{j}" for j in range(8)] + [column]
    rel = ext.add_csv("raw/synth", "synth.csv", columns, row_values(4000, 9))
    with pytest.raises(guard.DeniedSource):
        build({"name": "synth_long", "file": rel, "shape": "long"}, ext, tmp_path, held_out)
    assert not (tmp_path / "tasks").exists()


DENIED_ENTRIES = [
    ("name", "ETTh1"),
    ("name", "ETTm1 (15 minutes)"),
    ("source_url", "https://example.org/illness/national_illness.csv"),
    ("upstream", "CDC FluView ILINet, national"),
    ("upstream", "WHO influenza surveillance"),
    ("variable_names", ["OT", "%UNWEIGHTED ILI"]),
    ("source_repo", "Monash covid_deaths"),
    ("variables_detail", "flu counts per state"),
]


@pytest.mark.parametrize("field,value", DENIED_ENTRIES)
def test_denied_manifest_entries_are_refused(field, value, ext, tmp_path, held_out):
    rel = ext.add_csv("raw/synth", "synth.csv", [f"v{j}" for j in range(9)], row_values(4000, 9), **{field: value})
    with pytest.raises(guard.DeniedSource):
        build({"name": "synth_long", "file": rel, "shape": "long"}, ext, tmp_path, held_out)
    assert not (tmp_path / "tasks").exists()


def test_free_text_manifest_fields_and_lookalike_names_pass(ext, tmp_path, held_out):
    rel = ext.add_csv("raw/synth", "synth.csv", ["Mobility", "fuel", "daily", "tilt", "v4", "v5", "v6", "v7"],
                      row_values(4000, 8), cut_reason="overlaps the ETTh1 test window",
                      firewall_decision="ALLOWED: unrelated to ILI")
    manifest = build({"name": "synth_long", "file": rel, "shape": "long"}, ext, tmp_path, held_out)
    assert manifest["ablation_only"] is False


@pytest.mark.parametrize("name", ["ETTh2", "ETTm2"])
def test_ett2_needs_the_ablation_flag(name, ext, tmp_path, held_out):
    rel = ext.add_csv(f"raw/{name}", f"{name}_cut.csv", ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"],
                      row_values(4000, 7), name=name, **ETT2_ENTRY)
    spec = {"name": f"{name.lower()}_long_ablation", "file": rel, "shape": "long"}
    with pytest.raises(guard.DeniedSource, match="ablation flag"):
        build(spec, ext, tmp_path, held_out)
    assert not (tmp_path / "tasks").exists()
    manifest = build(spec, ext, tmp_path, held_out, allow_ett2=True)
    assert manifest["ablation_only"] is True
    task_dir = tmp_path / "tasks" / spec["name"]
    with pytest.raises(guard.DeniedSource):
        check_task(task_dir)
    assert check_task(task_dir, allow_ett2=True)["task"] == spec["name"]


def test_ablation_only_spec_needs_the_flag(ext, tmp_path, held_out):
    rel = long_source(ext)
    with pytest.raises(guard.DeniedSource, match="ablation-only"):
        build({"name": "synth_long", "file": rel, "shape": "long", "ablation_only": True}, ext, tmp_path, held_out)
    manifest = build({"name": "synth_long", "file": rel, "shape": "long", "ablation_only": True}, ext, tmp_path,
                     held_out, allow_ett2=True)
    with pytest.raises(guard.DeniedSource, match="ablation-only"):
        check_task(tmp_path / "tasks" / "synth_long")
    assert manifest["ablation_only"] is True


def test_a_renamed_copy_of_a_held_out_file_is_refused_by_digest(ext, tmp_path):
    rel = long_source(ext)
    held = tmp_path / "held.json"
    held.write_text(json.dumps({"datasets": {"ILI": {"sha256": "c" * 64, "source_sha256": sha(ext.root / rel)}}}))
    with pytest.raises(guard.DeniedSource, match="held-out"):
        build({"name": "synth_long", "file": rel, "shape": "long"}, ext, tmp_path, held)


def test_the_repository_manifest_holds_the_held_out_digests():
    digests = guard.held_out_digests()
    assert len(digests) == 4 and all(len(d) == 64 for d in digests)


def test_paths_inside_the_repository_are_refused(ext, tmp_path, held_out):
    rel = long_source(ext)
    spec = TaskSpec.from_dict({"name": "synth_long", "file": rel, "shape": "long", "channel_seed": 1, "block_seed": 2})
    with pytest.raises(guard.DeniedSource, match="inside the repository"):
        build_task(spec, ext.root, tmp_path / "tasks", repo_root=ext.root.parent, held_out_manifest=held_out)
    with pytest.raises(guard.DeniedSource, match="inside the repository"):
        build_task(spec, ext.root, guard.REPO_ROOT / "data" / "external", held_out_manifest=held_out)


def test_undeclared_or_changed_files_are_refused(ext, tmp_path, held_out):
    rel = long_source(ext)
    (ext.root / "raw" / "synth" / "other.csv").write_bytes((ext.root / rel).read_bytes())
    with pytest.raises(ValueError, match="not declared"):
        build({"name": "synth_long", "file": "raw/synth/other.csv", "shape": "long"}, ext, tmp_path, held_out)
    with open(ext.root / rel, "a") as handle:
        handle.write("2099-01-01,1,2,3,4,5,6,7,8,9\n")
    with pytest.raises(ValueError, match="differs from the external manifest"):
        build({"name": "synth_long", "file": rel, "shape": "long"}, ext, tmp_path, held_out)


VERIFIER_NAMES = ["fluview", "ILINet", "FluNet", "covid", "COVID-19", "nationalillness", "national_illness", "ILITOTAL",
                  "ETT-h1", "ETT_h1", "ETTh1T336", "ETTm1", "transformer_oil_temperature", "xfluy", "Bird_Influenza_H5",
                  "fluid_flow", "INFLUENZA", "ＥＴＴｈ" + "1", "ETTh１"]


@pytest.mark.parametrize("name", VERIFIER_NAMES)
def test_names_that_passed_the_prototype_guard_are_refused(name, ext, tmp_path, held_out):
    assert guard.match(name)
    rel = long_source(ext)
    # A non-ASCII task name is refused earlier, by the task-name rule; either refusal writes nothing.
    with pytest.raises((guard.DeniedSource, ValueError)):
        build({"name": name, "file": rel, "shape": "long"}, ext, tmp_path, held_out)
    rel = ext.add_csv("raw/cols", "cols.csv", [f"v{j}" for j in range(6)] + [name], row_values(4000, 7))
    with pytest.raises(guard.DeniedSource):
        build({"name": "renamed_long", "file": rel, "shape": "long"}, ext, tmp_path, held_out)
    assert not (tmp_path / "tasks").exists()


def disguises() -> dict[str, tuple[str, callable]]:
    """Disguised copies of the reference files: (reference, function of the reference frame to one channel)."""
    def shift_log(v, base=np.e):
        return np.log(v - v.min() + 1.0) / np.log(base)

    rng = np.random.default_rng(5)
    walk = rng.normal(size=12000).cumsum()
    return {
        "rescaled, offset, rounded, float32": ("ETTh1", lambda f: np.round((f["OT"] * 3.1 + 7).to_numpy(np.float32), 1)),
        "log": ("ETTh1", lambda f: shift_log(f["HUFL"].to_numpy())),
        "log10": ("ETTh1", lambda f: shift_log(f["LULL"].to_numpy(), 10)),
        "2,000 rows inside a random walk": ("ETTh1", lambda f: np.r_[walk[:3000], f["OT"].to_numpy()[5000:7000] * 0.5,
                                                                      walk[5000:9000]]),
        "renamed whole channel": ("ILI", lambda f: f["ILITOTAL"].to_numpy()),
        "every second week": ("ILI", lambda f: f["OT"].to_numpy()[1::2]),
        "every second week from the first": ("ILI", lambda f: f["AGE 0-4"].to_numpy()[0::2] * 10),
        "log of a rescaled copy": ("ILI", lambda f: shift_log(f["% WEIGHTED ILI"].to_numpy() * 50)),
    }


@pytest.mark.parametrize("label", list(disguises()))
def test_disguised_copies_are_refused_by_content(label, ext, tmp_path, held_out):
    reference, make = disguises()[label]
    copy = np.asarray(make(load_benchmark_frame(REFERENCE["dir"], reference)), dtype=np.float64)
    others = row_values(len(copy), 6)
    frequency, shape = ("1h", "long") if reference == "ETTh1" else ("7d", "short")
    rel = ext.add_csv("raw/innocent", "innocent.csv", [f"v{j}" for j in range(6)] + ["sensor"],
                      np.c_[others, copy], frequency=frequency)
    with pytest.raises(guard.DeniedSource, match="correlates at"):
        build({"name": "innocent", "file": rel, "shape": shape}, ext, tmp_path, held_out)
    assert not (tmp_path / "tasks").exists()


def test_real_looking_series_pass_and_the_largest_correlation_is_recorded(ext, tmp_path, held_out):
    rng = np.random.default_rng(3)
    values = rng.normal(size=(5000, 7)).cumsum(axis=0) + np.sin(np.arange(5000) / 24 * 2 * np.pi)[:, None]
    rel = ext.add_csv("raw/walks", "walks.csv", [f"w{j}" for j in range(7)], values)
    manifest = build({"name": "walks_long", "file": rel, "shape": "long"}, ext, tmp_path, held_out)
    check = manifest["content_check"]
    assert set(check["max_abs_r"]) == {"ETTh1", "ILI"} and max(check["max_abs_r"].values()) < check["threshold"] == 0.98
    assert check["worst"]["r"] == max(check["max_abs_r"].values()) and check["windows"] == {"ETTh1": 1440, "ILI": 208}


def test_the_content_check_fails_closed_without_the_references(ext, tmp_path, held_out):
    rel = long_source(ext)
    with pytest.raises(guard.DeniedSource, match="content check needs"):
        build({"name": "synth_long", "file": rel, "shape": "long"}, ext, tmp_path, held_out,
              reference_dir=tmp_path / "empty")
    tampered = tmp_path / "tampered"
    for path in REFERENCE["dir"].rglob("*"):
        if path.is_file():
            target = tampered / path.relative_to(REFERENCE["dir"])
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
    with open(tampered / "illness" / "national_illness.csv", "a") as handle:
        handle.write("2099-01-01,1,2,3,4,5,6,7\n")
    with pytest.raises(guard.DeniedSource, match="content check needs"):
        build({"name": "synth_long", "file": rel, "shape": "long"}, ext, tmp_path, held_out, reference_dir=tampered)
    assert not (tmp_path / "tasks").exists()


def test_only_listed_files_are_read_and_never_an_archive(ext, tmp_path, held_out):
    frame = pd.DataFrame(row_values(3000, 7), columns=[f"c{j}" for j in range(7)])
    rel = ext.add_frame("raw/aq", "PRSA_Data/PRSA_Data_Station.csv", frame)
    import zipfile

    archive = ext.root / "raw" / "aq" / "beijing.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("data.csv", "date,close\n2001-01-01,1\n")
        bundle.writestr("test.csv", "date,close\n2001-01-01,1\n")
    ext._declare("raw/aq", "beijing.zip", archive, "1h", {})
    for stray in ("data.csv", "test.csv"):  # on disk beside the listed files, but not in the manifest
        (ext.root / "raw" / "aq" / stray).write_text("date,close\n" + "2001-01-01,1\n" * 3000)
        with pytest.raises(ValueError, match="not declared"):
            build({"name": "stray_long", "file": f"raw/aq/{stray}", "shape": "long"}, ext, tmp_path, held_out)
    with pytest.raises(guard.DeniedSource, match="archive"):
        build({"name": "zip_long", "file": "raw/aq/beijing.zip", "shape": "long"}, ext, tmp_path, held_out)
    assert not (tmp_path / "tasks").exists()
    assert build({"name": "aq_long", "file": rel, "shape": "long", "drop_columns": []}, ext, tmp_path, held_out)


def test_a_negated_mention_passes_only_in_the_dataset_name(ext, tmp_path, held_out):
    rel = ext.add_csv("raw/tycho", "t.csv", [f"v{j}" for j in range(7)], row_values(4000, 7),
                      name="Project Tycho Level 1 (US weekly counts; no influenza)")
    manifest = build({"name": "tycho_long", "file": rel, "shape": "long"}, ext, tmp_path, held_out)
    assert manifest["source"]["dataset"].endswith("no influenza)")
    assert check_task(tmp_path / "tasks" / "tycho_long")["task"] == "tycho_long"
    for field, value in (("name", "Tycho influenza counts"), ("name", "no influenza; ILINet"),
                         ("name", "no ETTh1"), ("name", "non ILI"), ("name", "without covid"),
                         ("name", "excluding ETTh1"), ("name", "no_etth1"), ("name", "no influenza, no ILI"),
                         ("upstream", "no influenza"), ("variable_names", ["no flu"])):
        other = External(tmp_path / f"ext_{field}_{len(value)}")
        rel = other.add_csv("raw/tycho", "t.csv", [f"v{j}" for j in range(7)], row_values(4000, 7), **{field: value})
        with pytest.raises(guard.DeniedSource):
            build({"name": "tycho_long", "file": rel, "shape": "long"}, other, tmp_path / field, held_out)


@pytest.mark.parametrize("entry,flag,message", [
    ({"role": None}, True, "has role"),
    ({"role": "lookup"}, True, "has role"),
    ({"role": "ablation_only"}, False, "ablation_only"),
    ({"firewall_decision": "DENIED: respiratory"}, True, "firewall decision"),
    ({"firewall_decision": "skip"}, True, "firewall decision"),
])
def test_roles_and_firewall_decisions_are_enforced(entry, flag, message, ext, tmp_path, held_out):
    rel = ext.add_csv("raw/synth", "synth.csv", [f"v{j}" for j in range(7)], row_values(4000, 7), **entry)
    with pytest.raises(guard.DeniedSource, match=message):
        build({"name": "synth_long", "file": rel, "shape": "long"}, ext, tmp_path, held_out, allow_ett2=flag)
    assert not (tmp_path / "tasks").exists()


def test_an_ablation_only_role_marks_the_task_whatever_its_name(ext, tmp_path, held_out):
    rel = ext.add_csv("raw/sister", "sister.csv", [f"v{j}" for j in range(7)], row_values(4000, 7), **ETT2_ENTRY)
    manifest = build({"name": "sister_long", "file": rel, "shape": "long"}, ext, tmp_path, held_out, allow_ett2=True)
    assert manifest["ablation_only"] is True and manifest["source"]["role"] == "ablation_only"
    with pytest.raises(guard.DeniedSource, match="ablation-only"):
        check_task(tmp_path / "tasks" / "sister_long")


@pytest.mark.parametrize("change", [
    {"last_timestamp_kept": "2017-10-24 00:00:00"},
    {"last_timestamp_kept": "2018-06-26 19:00:00"},
    {"last_timestamp_kept": None},
    {"cut_applied": ""},
])
def test_ett2_must_be_recorded_as_cut_before_the_held_out_window(change, ext, tmp_path, held_out):
    rel = ext.add_csv("raw/ETTh2", "ETTh2_cut.csv", ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"],
                      row_values(4000, 7), name="ETTh2", **{**ETT2_ENTRY, **change})
    with pytest.raises(guard.DeniedSource, match="cut before 2017-10-24"):
        build({"name": "etth2_long_ablation", "file": rel, "shape": "long"}, ext, tmp_path, held_out, allow_ett2=True)
    main = External(tmp_path / "main")
    rel = main.add_csv("raw/ETTh2", "ETTh2_cut.csv", [f"v{j}" for j in range(7)], row_values(4000, 7),
                       name="ETTh2", **{**ETT2_ENTRY, "role": "main_training", **change})
    with pytest.raises(guard.DeniedSource, match="cut before 2017-10-24"):
        build({"name": "etth2_long_ablation", "file": rel, "shape": "long"}, main, tmp_path / "m", held_out,
              allow_ett2=True)


def test_the_uncut_original_of_a_cut_file_is_refused_by_digest(ext, tmp_path, held_out):
    rel = long_source(ext)
    ext.add_csv("raw/ETTh2", "ETTh2_cut.csv", [f"v{j}" for j in range(7)], row_values(3000, 7), name="ETTh2",
                original_file={"sha256": sha(ext.root / rel), "status": "deleted immediately after cut"}, **ETT2_ENTRY)
    with pytest.raises(guard.DeniedSource, match="uncut original"):
        build({"name": "synth_long", "file": rel, "shape": "long"}, ext, tmp_path, held_out)


def test_lookup_benchmarks_and_unverified_manifests_are_refused(ext, tmp_path, held_out):
    rel = long_source(ext)
    table = ext.root / "raw" / "lookup" / "fcnet" / "fcnet.csv"
    table.parent.mkdir(parents=True)
    table.write_text("config,error\n1,0.5\n")
    ext.extra = {"lookup_benchmarks": [{"name": "fcnet", "folder": "raw/lookup/fcnet",
                                        "files": {"fcnet.csv": {"sha256": sha(table)}}}]}
    ext.write()
    with pytest.raises(ValueError, match="lookup benchmark"):
        build({"name": "fcnet_long", "file": "raw/lookup/fcnet/fcnet.csv", "shape": "long"}, ext, tmp_path, held_out)
    ext.extra = {"verification": {"problems": ["raw/synth/synth.csv: size differs"]}}
    ext.write()
    with pytest.raises(ValueError, match="verification lists problems"):
        build({"name": "synth_long", "file": rel, "shape": "long"}, ext, tmp_path, held_out)
    ext.extra = {"verification": {"problems": []}}
    ext.write()
    assert build({"name": "synth_long", "file": rel, "shape": "long"}, ext, tmp_path, held_out)["rows"] > 0


# ---------------------------------------------------------------- splits, cap, channels

def test_only_train_and_validation_rows_are_written(ext, tmp_path, held_out):
    rel = long_source(ext, rows=6000)
    manifest = build({"name": "synth_long", "file": rel, "shape": "long", "max_train_windows": 1000}, ext,
                     tmp_path, held_out)
    stored = np.load(tmp_path / "tasks" / "synth_long" / "trainval.npy")
    block = manifest["block"]
    rows = stored[:, 0] - 1000.0 * int(manifest["channels"]["selected"][0][1:])
    assert block["capped"] and block["offset"] > 0
    assert stored.shape == (manifest["val_end"], 7) == (manifest["rows"], 7)
    assert np.array_equal(rows, np.arange(block["offset"], block["offset"] + manifest["val_end"]))
    assert manifest["test_rows_not_written"] == block["rows"] - manifest["val_end"] > 0
    assert sorted(os.listdir(tmp_path / "tasks" / "synth_long")) == ["MANIFEST.json", "trainval.npy"]


def test_long_and_short_splits_follow_the_benchmark_ratios(ext, tmp_path, held_out):
    long_rel = long_source(ext, rows=3000)
    long_m = build({"name": "synth_long", "file": long_rel, "shape": "long"}, ext, tmp_path, held_out)
    assert (long_m["train_end"], long_m["val_end"]) == (int(3000 * 0.6), 3000 - int(3000 * 0.2))
    assert (long_m["input_len"], long_m["horizon"], long_m["recipe_dataset"]) == (336, 336, "ETTh1")
    short_rel = ext.add_csv("raw/weekly", "weekly.csv", [f"w{j}" for j in range(7)], row_values(966, 7), frequency="7d")
    short_m = build({"name": "synth_short", "file": short_rel, "shape": "short"}, ext, tmp_path, held_out)
    assert (short_m["train_end"], short_m["val_end"]) == (676, 773)  # ILI's own borders on 966 rows
    assert (short_m["input_len"], short_m["horizon"], short_m["recipe_dataset"]) == (104, 24, "ILI")
    assert short_m["windows"] == {"train": 676 - 104 - 24 + 1, "val": 773 - 676 - 24 + 1}


@pytest.mark.parametrize("shape", ["long", "short"])
def test_the_training_window_cap(shape):
    shape = SHAPES[shape]
    for cap in (1000, MAX_TRAIN_WINDOWS):
        rows = max_block_rows(shape, cap)
        windows = int(rows * shape.train_frac) - shape.input_len - shape.horizon + 1
        more = int((rows + 1) * shape.train_frac) - shape.input_len - shape.horizon + 1
        assert windows <= cap < more
    with pytest.raises(ValueError):
        TaskSpec.from_dict({"name": "x", "file": "raw/x.csv", "shape": "long", "channel_seed": 1, "block_seed": 1,
                            "max_train_windows": MAX_TRAIN_WINDOWS + 1})


def test_a_long_series_is_capped_at_8000_training_windows(ext, tmp_path, held_out):
    rel = long_source(ext, rows=30000, cols=3)
    manifest = build({"name": "synth_long", "file": rel, "shape": "long"}, ext, tmp_path, held_out)
    assert MAX_TRAIN_WINDOWS - 2 <= manifest["windows"]["train"] <= MAX_TRAIN_WINDOWS
    assert manifest["block"]["capped"] and len(manifest["channels"]["selected"]) == 3


def test_channels_are_at_most_seven_seeded_and_recorded(ext, tmp_path, held_out):
    rel = ext.add_csv("raw/wide", "wide.csv", [f"c{j}" for j in range(20)], row_values(3000, 20))
    first = build({"name": "a_long", "file": rel, "shape": "long", "channel_seed": 5}, ext, tmp_path, held_out)
    again = build({"name": "b_long", "file": rel, "shape": "long", "channel_seed": 5}, ext, tmp_path, held_out)
    other = build({"name": "c_long", "file": rel, "shape": "long", "channel_seed": 6}, ext, tmp_path, held_out)
    chosen = first["channels"]["selected"]
    assert len(chosen) == 7 and chosen == again["channels"]["selected"] != other["channels"]["selected"]
    assert chosen == sorted(chosen, key=lambda c: int(c[1:]))
    assert first["channels"]["seed"] == 5 and first["channels"]["pool_size"] == 20
    pooled = build({"name": "d_long", "file": rel, "shape": "long", "channel_pool": ["c1", "c3", "c19"]}, ext,
                   tmp_path, held_out)
    assert pooled["channels"]["selected"] == ["c1", "c3", "c19"]


def test_block_offset_is_seeded_and_recorded(ext, tmp_path, held_out):
    rel = long_source(ext, rows=8000, cols=2)
    spec = {"file": rel, "shape": "long", "max_train_windows": 1000}
    a = build({**spec, "name": "a_long", "block_seed": 11}, ext, tmp_path, held_out)
    b = build({**spec, "name": "b_long", "block_seed": 11}, ext, tmp_path, held_out)
    c = build({**spec, "name": "c_long", "block_seed": 12}, ext, tmp_path, held_out)
    assert a["block"]["offset"] == b["block"]["offset"] != c["block"]["offset"]
    assert a["block"]["seed"] == 11 and "default_rng(block_seed)" in a["block"]["rule"]


def test_dates_are_never_parsed(ext, tmp_path, held_out):
    values = row_values(3000, 7)
    columns = [f"v{j}" for j in range(7)]
    rel = ext.add_csv("raw/a", "a.csv", columns, values, date=["not a date"] * 3000)
    shuffled = list(pd.date_range("2001-01-01", periods=3000, freq="h").astype(str))[::-1]
    rel_b = ext.add_csv("raw/b", "b.csv", columns, values, date=shuffled)
    build({"name": "a_long", "file": rel, "shape": "long"}, ext, tmp_path, held_out)
    build({"name": "b_long", "file": rel_b, "shape": "long"}, ext, tmp_path, held_out)
    a = np.load(tmp_path / "tasks" / "a_long" / "trainval.npy")
    assert np.array_equal(a, np.load(tmp_path / "tasks" / "b_long" / "trainval.npy"))
    assert np.array_equal(a, values[: len(a)])


def test_rows_are_aggregated_by_row_order():
    values = np.arange(14, dtype=np.float64).reshape(7, 2)
    assert np.array_equal(aggregate(values, 3), np.array([[2.0, 3.0], [8.0, 9.0]]))
    assert aggregate(values, 1) is values


def test_short_tasks_need_daily_or_weekly_steps(ext, tmp_path, held_out):
    rel = ext.add_csv("raw/hourly", "hourly.csv", [f"v{j}" for j in range(7)], row_values(24 * 1000, 7), frequency="1h")
    with pytest.raises(ValueError, match="60-minute steps"):
        build({"name": "hourly_short", "file": rel, "shape": "short"}, ext, tmp_path, held_out)
    manifest = build({"name": "daily_short", "file": rel, "shape": "short", "aggregate_rows": 24}, ext, tmp_path,
                     held_out)
    assert manifest["step_minutes"] == 1440 and manifest["rows"] == 1000 - int(1000 * 0.2)
    monthly = ext.add_csv("raw/monthly", "monthly.csv", [f"v{j}" for j in range(7)], row_values(900, 7), frequency="1M")
    with pytest.raises(ValueError, match="frequency"):
        build({"name": "monthly_short", "file": monthly, "shape": "short"}, ext, tmp_path, held_out)
    daily = ext.add_csv("raw/daily", "daily.csv", [f"v{j}" for j in range(7)], row_values(3000, 7), frequency="1d")
    with pytest.raises(ValueError, match="long task"):
        build({"name": "daily_long", "file": daily, "shape": "long"}, ext, tmp_path, held_out)


def test_missing_values_in_kept_rows_are_refused(ext, tmp_path, held_out):
    values = row_values(3000, 7)
    values[10, :] = np.nan
    rel = ext.add_csv("raw/gaps", "gaps.csv", [f"v{j}" for j in range(7)], values)
    with pytest.raises(ValueError, match="missing or infinite"):
        build({"name": "gaps_long", "file": rel, "shape": "long"}, ext, tmp_path, held_out)


def test_tsf_sources(ext, tmp_path, held_out):
    series = [(f"T{i}", "2001-01-01 00-00-00", np.arange(900 + i, dtype=np.float64) + i) for i in range(9)]
    rel = ext.add_tsf("raw/tsf", "daily.tsf", series, extra="state")
    manifest = build({"name": "tsf_short", "file": rel, "shape": "short", "format": "tsf"}, ext, tmp_path, held_out)
    assert len(manifest["channels"]["selected"]) == 7
    assert manifest["channels"]["truncated_to"] == min(manifest["channels"]["series_lengths"]) == manifest["block"]["source_rows"]
    assert manifest["channels"]["selected"][0].startswith("T") and "(state_T" in manifest["channels"]["selected"][0]
    late = series[:6] + [("T9", "2001-02-01 00-00-00", np.arange(950.0))]
    rel = ext.add_tsf("raw/tsf2", "daily.tsf", late)
    with pytest.raises(ValueError, match="different times"):
        build({"name": "tsf2_short", "file": rel, "shape": "short", "format": "tsf"}, ext, tmp_path, held_out)
    flu = series[:6] + [("influenza_T9", "2001-01-01 00-00-00", np.arange(950.0))]
    rel = ext.add_tsf("raw/tsf3", "daily.tsf", flu)
    with pytest.raises(guard.DeniedSource):
        build({"name": "tsf3_short", "file": rel, "shape": "short", "format": "tsf"}, ext, tmp_path, held_out)


def test_headerless_gzip_matrices(ext, tmp_path, held_out):
    import gzip

    values = row_values(12000, 10)
    path = ext.root / "raw" / "matrix" / "matrix.txt.gz"
    path.parent.mkdir(parents=True)
    path.write_bytes(gzip.compress("\n".join(",".join(repr(float(v)) for v in row) for row in values).encode() + b"\n"))
    rel = ext._declare("raw/matrix", "matrix.txt.gz", path, "10min", {})
    spec = {"name": "matrix_long", "file": rel, "shape": "long", "header": False, "aggregate_rows": 6}
    with pytest.raises(ValueError, match="drop_columns"):
        build(spec, ext, tmp_path, held_out)
    manifest = build({**spec, "drop_columns": []}, ext, tmp_path, held_out)
    chosen = [int(c) for c in manifest["channels"]["selected"]]
    stored = np.load(tmp_path / "tasks" / "matrix_long" / "trainval.npy")
    assert manifest["step_minutes"] == 60 and manifest["block"]["rows_after_aggregation"] == 2000
    assert np.array_equal(stored, aggregate(values[:, chosen], 6)[: manifest["val_end"]])


def test_rebuilding_is_idempotent_and_never_overwrites(ext, tmp_path, held_out):
    rel = long_source(ext)
    first = build({"name": "synth_long", "file": rel, "shape": "long"}, ext, tmp_path, held_out)
    assert build({"name": "synth_long", "file": rel, "shape": "long"}, ext, tmp_path, held_out) == first
    with pytest.raises(FileExistsError):
        build({"name": "synth_long", "file": rel, "shape": "long", "channel_seed": 9}, ext, tmp_path, held_out)


def test_manifest_frequencies_in_words_and_units():
    assert step_minutes("weekly (epi weeks)") == 10080 and step_minutes("daily") == 1440
    assert step_minutes("1d (as indexed)") == 1440 and step_minutes("30min") == 30 and step_minutes("5min") == 5
    for text in ("1M", "monthly", "", "half-hourly"):
        with pytest.raises(ValueError):
            step_minutes(text)


def test_spec_fields_are_checked_and_round_trip():
    base = {"name": "x", "file": "raw/x.csv", "shape": "long", "channel_seed": 1, "block_seed": 1}
    for bad in ({"format": "long_csv"}, {"format": "tsf", "append_files": ["raw/y.tsf"]}, {"fill": "mean"},
                {"time_column": "week"}, {"append_files": ["raw/x.csv"]}, {"append_files": ["../y.csv"]},
                {"max_missing_fraction": 1.5}, {"format": "xlsx"}):
        with pytest.raises(ValueError):
            TaskSpec.from_dict({**base, **bad})
    spec = TaskSpec.from_dict({**base, "format": "long_csv", "time_column": "w", "series_column": "s",
                               "value_column": "v", "filters": {"disease": "MEASLES", "loc_type": "STATE"},
                               "na_strings": ["\\N"], "missing_values": [-9999], "fill": "ffill"})
    assert TaskSpec.from_dict(spec.to_dict()) == spec
    assert spec.to_dict()["filters"] == {"disease": "MEASLES", "loc_type": "STATE"}


def test_missing_cells_are_aggregated_over_present_values_and_filled_forward():
    values = np.array([[1.0, np.nan], [3.0, np.nan], [np.nan, 4.0], [np.nan, np.nan], [5.0, 6.0], [7.0, 8.0]])
    assert np.array_equal(aggregate(values, 2), np.array([[2.0, np.nan], [np.nan, 4.0], [6.0, 7.0]]), equal_nan=True)
    assert leading_missing_rows(values) == 2 and leading_missing_rows(np.full((3, 2), np.nan)) == 3
    filled = forward_fill(values)
    assert np.array_equal(filled[:, 0], [1.0, 3.0, 3.0, 3.0, 5.0, 7.0])
    assert np.array_equal(filled[:, 1], [np.nan, np.nan, 4.0, 4.0, 6.0, 8.0], equal_nan=True)


def test_sentinels_and_na_strings_are_filled_from_earlier_rows_only(ext, tmp_path, held_out):
    values = row_values(3000, 7)
    values[:3, 2] = -9999.0  # leading gap in one channel: those rows are dropped
    values[100:104, 0] = -9999.0
    values[2900, 5] = -9999.99  # a test row of the block: never filled or counted
    rel = ext.add_csv("raw/jena", "j.csv", [f"v{j}" for j in range(7)], values, frequency="10min")
    spec = {"name": "jena_long", "file": rel, "shape": "long", "missing_values": [-9999, -9999.99]}
    with pytest.raises(ValueError, match="missing or infinite"):
        build(spec, ext, tmp_path, held_out)
    manifest = build({**spec, "fill": "ffill"}, ext, tmp_path, held_out)
    stored = np.load(tmp_path / "tasks" / "jena_long" / "trainval.npy")
    expected = values[3:].copy()
    expected[97:101, 0] = expected[96, 0]
    assert manifest["missing"]["leading_rows_dropped"] == 3 and manifest["block"]["rows_after_leading_drop"] == 2997
    assert np.array_equal(stored, expected[: manifest["val_end"]])
    assert manifest["missing"]["cells_per_channel"] == [4, 0, 0, 0, 0, 0, 0] and manifest["val_end"] < 2897
    assert manifest["missing"]["longest_run_per_channel"][0] == 4
    with pytest.raises(ValueError, match="max_missing_fraction"):
        build({**spec, "name": "strict_long", "fill": "ffill", "max_missing_fraction": 0.001}, ext, tmp_path, held_out)
    zero = build({**spec, "name": "zero_long", "fill": "zero"}, ext, tmp_path, held_out)
    assert zero["missing"]["leading_rows_dropped"] == 0
    assert (np.load(tmp_path / "tasks" / "zero_long" / "trainval.npy")[:3, 2] == 0.0).all()


def test_nested_station_files_with_calendar_and_text_columns(ext, tmp_path, held_out):
    n = 3000
    frame = pd.DataFrame({"No": np.arange(1, n + 1), "year": 2013, "month": 3, "day": 1, "hour": np.arange(n) % 24})
    for j, column in enumerate(["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]):
        frame[column] = np.arange(n, dtype=np.float64) + 1000.0 * j
    frame.loc[50, "PM2.5"] = np.nan  # written as an empty cell, read as missing
    frame["wd"] = "NNW"
    frame["station"] = "Aotizhongxin"
    rel = ext.add_frame("raw/aq", "PRSA_Data/PRSA_Data_Aotizhongxin.csv", frame, frequency="1h")
    drop = ["No", "year", "month", "day", "hour", "wd", "station"]
    with pytest.raises(ValueError, match="non-numeric"):
        build({"name": "aq_long", "file": rel, "shape": "long", "drop_columns": drop[:-1], "fill": "ffill",
               "channel_pool": ["PM2.5", "station"]}, ext, tmp_path, held_out)
    manifest = build({"name": "aq_long", "file": rel, "shape": "long", "drop_columns": drop, "fill": "ffill",
                      "channel_seed": 3}, ext, tmp_path, held_out)
    assert manifest["channels"]["pool_size"] == 11 and len(manifest["channels"]["selected"]) == 7
    assert not set(manifest["channels"]["selected"]) & set(drop)
    assert manifest["source"]["files"][0]["file"] == rel


def test_files_of_one_dataset_follow_each_other_on_common_columns(ext, tmp_path, held_out):
    first = row_values(2000, 6)
    second = row_values(2500, 7) + 2000.0  # rows continue; this file adds a seventh column
    names = [f"v{j}" for j in range(6)]
    rel_a = ext.add_csv("raw/roof", "roof_2004a.csv", names, first, frequency="10min")
    rel_b = ext.add_csv("raw/roof", "roof_2004b.csv", names[::-1] + ["CO2"], np.c_[second[:, 5::-1], second[:, 6]],
                        frequency="10min")
    manifest = build({"name": "roof_long", "file": rel_a, "append_files": [rel_b], "shape": "long"}, ext, tmp_path,
                     held_out)
    assert manifest["channels"]["selected"] == names and manifest["channels"]["rows_per_file"] == [2000, 2500]
    stored = np.load(tmp_path / "tasks" / "roof_long" / "trainval.npy")
    assert np.array_equal(stored, np.r_[first, second[:, :6]][: manifest["val_end"]])
    assert [f["file"] for f in manifest["source"]["files"]] == [rel_a, rel_b]
    other = ext.add_csv("raw/elsewhere", "x.csv", names, first, frequency="10min")
    with pytest.raises(ValueError, match="one dataset"):
        build({"name": "mixed_long", "file": rel_a, "append_files": [other], "shape": "long"}, ext, tmp_path, held_out)


def tycho_frame(weeks: list[int], states: list[str], disease: str = "MEASLES") -> pd.DataFrame:
    """Long records: cases = 100 * state index + week position."""
    rows = [{"epi_week": w, "state": s[:2], "loc": s, "loc_type": "STATE", "disease": disease,
             "cases": float(100 * i + k)} for k, w in enumerate(weeks) for i, s in enumerate(states)]
    return pd.DataFrame(rows)


def test_long_format_records_are_pivoted_by_their_integer_time_key(ext, tmp_path, held_out):
    weeks = [192801 + 100 * (k // 52) + k % 52 for k in range(1000)]
    states = [f"STATE{i:02d}" for i in range(9)]
    frame = pd.concat([tycho_frame(weeks, states), tycho_frame(weeks[:300], states[:3], "PERTUSSIS")])
    frame = frame.sample(frac=1.0, random_state=0).reset_index(drop=True)  # file order is not time order
    frame = frame[~((frame["loc"] == "STATE01") & (frame["epi_week"] == weeks[10]) & (frame["disease"] == "MEASLES"))]
    frame["cases"] = frame["cases"].astype(object)
    frame.loc[(frame["loc"] == "STATE02") & (frame["epi_week"] == weeks[20]), "cases"] = "\\N"
    rel = ext.add_frame("raw/tycho", "tycho.csv", frame, frequency="weekly (epi weeks)")
    spec = {"name": "measles_short", "file": rel, "shape": "short", "format": "long_csv", "time_column": "epi_week",
            "series_column": "loc", "value_column": "cases", "filters": {"disease": "MEASLES", "loc_type": "STATE"},
            "drop_columns": [], "channel_seed": 4}
    with pytest.raises(ValueError, match="non-numeric"):
        build({**spec, "fill": "ffill"}, ext, tmp_path, held_out)
    manifest = build({**spec, "na_strings": ["\\N"], "fill": "ffill"}, ext, tmp_path, held_out)
    chosen = manifest["channels"]["selected"]
    assert manifest["channels"]["pool_size"] == 9 and manifest["channels"]["time_keys"] == 1000
    assert chosen == sorted(chosen) and manifest["step_minutes"] == 10080
    expected = np.array([[100.0 * int(s[-2:]) + k for s in chosen] for k in range(1000)])
    for state, week in (("STATE01", 10), ("STATE02", 20)):
        if state in chosen:
            expected[week, chosen.index(state)] = expected[week - 1, chosen.index(state)]
    assert np.array_equal(np.load(tmp_path / "tasks" / "measles_short" / "trainval.npy"), expected[: manifest["val_end"]])
    assert (manifest["train_end"], manifest["val_end"]) == (700, 800)


def test_the_coverage_rule_looks_only_at_keys_that_can_be_training_rows(ext, tmp_path, held_out):
    weeks = list(range(300001, 301001))
    states = [f"STATE{i}" for i in range(9)]
    frame = tycho_frame(weeks, states)
    late = (frame["loc"] == "STATE0") & (frame["epi_week"] < weeks[100])  # misses 10% of the early weeks
    gappy_val = (frame["loc"] == "STATE1") & (frame["epi_week"].isin(weeks[700:800]))  # misses validation weeks only
    frame = frame[~(late | gappy_val)].reset_index(drop=True)
    rel = ext.add_frame("raw/tycho", "tycho.csv", frame, frequency="weekly")
    spec = {"name": "t_short", "file": rel, "shape": "short", "format": "long_csv", "time_column": "epi_week",
            "series_column": "loc", "value_column": "cases", "filters": {"disease": "MEASLES"}, "fill": "ffill",
            "pool_min_coverage": 0.95, "max_missing_fraction": 1.0}
    manifest = build(spec, ext, tmp_path, held_out, dry_run=True)
    assert manifest["channels"]["pool_before_coverage"] == 9 and manifest["channels"]["pool_size"] == 8
    assert manifest["channels"]["coverage_keys"] == 700 and "STATE0" not in manifest["channels"]["selected"]
    with pytest.raises(ValueError, match="aggregate_rows"):
        TaskSpec.from_dict({**spec, "aggregate_rows": 2, "channel_seed": 1, "block_seed": 1})
    with pytest.raises(ValueError, match="long_csv"):
        TaskSpec.from_dict({"name": "x", "file": rel, "shape": "short", "channel_seed": 1, "block_seed": 1,
                            "pool_min_coverage": 0.5})
    with pytest.raises(ValueError, match="not cut to a block"):
        build({**spec, "max_train_windows": 100}, ext, tmp_path, held_out, dry_run=True)


@pytest.mark.parametrize("change,message", [
    ("flu", "deny list"), ("duplicate", "more than one record"), ("text_week", "integers"), ("nothing", "no records"),
])
def test_long_format_refusals(change, message, ext, tmp_path, held_out):
    weeks = list(range(200001, 200001 + 1000))
    frame = tycho_frame(weeks, [f"STATE{i}" for i in range(7)])
    filters = {"disease": "MEASLES"}
    if change == "flu":  # a denied category anywhere in the file refuses it, whatever the filter keeps
        frame = pd.concat([frame, tycho_frame(weeks[:5], ["STATE0"], "INFLUENZA")])
    elif change == "duplicate":
        frame = pd.concat([frame, frame.iloc[:1]])
    elif change == "text_week":
        frame["epi_week"] = frame["epi_week"].astype(str) + "w"
    else:
        filters = {"disease": "MUMPS"}
    rel = ext.add_frame("raw/tycho", "tycho.csv", frame, frequency="weekly")
    with pytest.raises(ValueError, match=message):
        build({"name": "t_short", "file": rel, "shape": "short", "format": "long_csv", "time_column": "epi_week",
               "series_column": "loc", "value_column": "cases", "filters": filters}, ext, tmp_path, held_out)
    assert not (tmp_path / "tasks").exists()


def test_parquet_list_columns(ext, tmp_path, held_out):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rows, sensors = 3000, 12
    flow = row_values(rows, sensors)
    table = pa.table({"timestep": pa.array(np.arange(rows, dtype=np.int32)),
                      "flow": pa.array(list(flow)), "speed": pa.array(list(-flow))})
    path = ext.root / "raw" / "PEMS08" / "PEMS08_series.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(table, path)
    rel = ext._declare("raw/PEMS08", "PEMS08_series.parquet", path, "5min", {})
    spec = {"name": "pems08_long", "file": rel, "shape": "long", "format": "parquet",
            "drop_columns": ["timestep", "speed"], "channel_seed": 8}
    manifest = build(spec, ext, tmp_path, held_out)
    chosen = [int(name[5:-1]) for name in manifest["channels"]["selected"]]
    assert manifest["channels"]["pool_size"] == sensors and manifest["channels"]["column_widths"] == {"flow": sensors}
    assert all(name.startswith("flow[") for name in manifest["channels"]["selected"])
    assert np.array_equal(np.load(tmp_path / "tasks" / "pems08_long" / "trainval.npy"),
                          flow[: manifest["val_end"], chosen])
    with pytest.raises(ValueError, match="drop_columns"):
        build({**spec, "name": "x_long", "drop_columns": ["date"]}, ext, tmp_path, held_out)


def test_a_dry_run_writes_nothing(ext, tmp_path, held_out):
    rel = long_source(ext)
    manifest = build({"name": "synth_long", "file": rel, "shape": "long"}, ext, tmp_path, held_out, dry_run=True)
    assert manifest["dry_run"] is True and "train_stats" not in manifest and "files" not in manifest
    assert manifest["windows"]["train"] > 0 and not (tmp_path / "tasks").exists()


# ---------------------------------------------------------------- reading a task back

def test_scaling_uses_training_rows_only(ext, tmp_path, held_out):
    values = row_values(3000, 7) * 0.01 + np.sin(np.arange(3000))[:, None]
    other = values.copy()
    other[2000:] += 50.0  # validation and test rows differ, training rows do not
    rel_a = ext.add_csv("raw/a", "a.csv", [f"v{j}" for j in range(7)], values)
    rel_b = ext.add_csv("raw/b", "b.csv", [f"v{j}" for j in range(7)], other)
    a = build({"name": "a_long", "file": rel_a, "shape": "long"}, ext, tmp_path, held_out)
    build({"name": "b_long", "file": rel_b, "shape": "long"}, ext, tmp_path, held_out)
    sets_a, scaler_a, _ = build_task_splits(tmp_path / "tasks" / "a_long")
    sets_b, scaler_b, _ = build_task_splits(tmp_path / "tasks" / "b_long")
    assert np.allclose(scaler_a.mean, values[: a["train_end"]].mean(axis=0))
    assert np.array_equal(scaler_a.mean, scaler_b.mean) and np.array_equal(scaler_a.scale, scaler_b.scale)
    assert torch.equal(sets_a["train"].values, sets_b["train"].values)
    assert len(sets_a["train"]) == a["windows"]["train"] and len(sets_a["val"]) == a["windows"]["val"]


def test_the_test_split_is_locked(ext, tmp_path, held_out):
    build({"name": "synth_long", "file": long_source(ext), "shape": "long"}, ext, tmp_path, held_out)
    with pytest.raises(trainval_module.TestSplitLocked):
        build_task_splits(tmp_path / "tasks" / "synth_long", splits=("train", "test"))


def test_tampered_task_folders_are_refused(ext, tmp_path, held_out):
    build({"name": "synth_long", "file": long_source(ext), "shape": "long"}, ext, tmp_path, held_out)
    task = tmp_path / "tasks" / "synth_long"
    (task / "test.npy").write_bytes(b"")
    with pytest.raises(ValueError, match="holds only"):
        check_task(task)
    (task / "test.npy").unlink()
    values = task / "trainval.npy"
    os.chmod(values, 0o644)
    stored = np.load(values)
    stored[0, 0] += 1.0
    np.save(values, stored)
    with pytest.raises(ValueError, match="differs from the task manifest"):
        check_task(task)
    manifest = task / "MANIFEST.json"
    os.chmod(manifest, 0o644)
    edited = json.loads(manifest.read_text())
    edited["task"] = "ILI_renamed"
    manifest.write_text(json.dumps(edited))
    with pytest.raises(guard.DeniedSource):
        check_task(task)


# ---------------------------------------------------------------- same training as the table path

def test_an_external_short_task_trains_exactly_like_the_ili_table(synthetic_data_dir, trainval_dir, ext, tmp_path,
                                                                    held_out):
    header, body = (synthetic_data_dir / "illness" / "national_illness.csv").read_text().split("\n", 1)
    assert header.split(",")[-1] == "OT"  # the benchmark loader keeps OT last, as the task does
    renamed = ",".join(["date"] + [f"c{j}" for j in range(6)] + ["OT"])
    rel = ext.add_text("raw/weekly", "weekly.csv", renamed + "\n" + body, frequency="7d")
    manifest = build({"name": "weekly_short", "file": rel, "shape": "short"}, ext, tmp_path, held_out)
    task_dir = tmp_path / "tasks" / "weekly_short"
    assert np.array_equal(np.load(task_dir / "trainval.npy"), load_benchmark_frame(trainval_dir, "ILI").to_numpy())
    assert (manifest["train_end"], manifest["val_end"]) == (676, 773)

    training = recipe("ILI", epochs=2, patience=10)
    table_job = {"item": "T", "dataset": "ILI", "horizon": 24, "seed": 3, "trainval_dir": str(trainval_dir),
                 "training": training, "git_hash": "test"}
    ext_job = {"item": "T", "task_dir": str(task_dir), "seed": 3, "training": training, "git_hash": "test"}
    assert run_entries(table_job, [("tiny", TINY)], tmp_path / "table", "cpu")["done"] == 1
    assert run_task_entries(ext_job, [("tiny", TINY)], tmp_path / "ext", "cpu", tmp_path / "timing.jsonl")["done"] == 1
    table_record = json.loads((tmp_path / "table" / "records" / "tiny.json").read_text())
    ext_record = json.loads((tmp_path / "ext" / "records" / "tiny.json").read_text())
    assert set(table_record) < set(ext_record)
    assert ext_record["best_val_mse"] == pytest.approx(table_record["best_val_mse"], rel=1e-6)
    assert [h["val_mse"] for h in ext_record["history"]] == pytest.approx([h["val_mse"] for h in table_record["history"]], rel=1e-6)
    assert np.allclose(np.load(tmp_path / "ext" / "perwindow" / "tiny.npy"),
                       np.load(tmp_path / "table" / "perwindow" / "tiny.npy"), rtol=1e-5)
    for key in ("horizon", "input_len", "n_params", "budget", "training", "best_epoch", "epochs_run"):
        assert ext_record[key] == table_record[key]
    assert ext_record["dataset"] == "weekly_short" and ext_record["external_task"]["shape"] == "short"
    assert row_from_record(ext_record, "test")["dataset"] == "weekly_short"
    timing = [json.loads(x) for x in (tmp_path / "timing.jsonl").read_text().splitlines()]
    assert len(timing) == 1 and timing[0]["config_id"] == "tiny" and timing[0]["wall_seconds"] > 0
