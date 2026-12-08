"""External forecasting tasks: the train and validation rows of a public dataset, cut like the two benchmarks.

``build_task`` reads one or more files below the external root (paths from the config, never inside the
repository), runs the deny guard (leaguetst.external.guard) before anything is written, and writes a task
folder holding ``trainval.npy`` (float64, rows by channels) and ``MANIFEST.json`` (SHA-256 per file, the
borders and every seeded choice). Rules:

* Every source file must be declared under one forecasting dataset of the external MANIFEST.json (not a
  lookup benchmark), match its SHA-256, and pass the dataset's role, firewall and cut checks.
* Rows keep the file's order (files listed in ``append_files`` follow ``file``). Dates are never parsed:
  date and calendar columns are dropped by name and no calendar feature exists. A long-format file is
  pivoted on an integer time key that only orders its rows. ``aggregate_rows`` > 1 averages consecutive,
  non-overlapping groups of rows, again by row order only.
* Missing cells (empty or NA strings, ``na_strings``, numeric ``missing_values`` such as -9999) are NaN.
  With ``fill`` "ffill" each takes the last earlier value of its channel (leading rows before every
  channel has a value are dropped first); with "zero" it becomes 0; with "none" the build is refused.
  A channel more than ``max_missing_fraction`` missing in the kept rows refuses the build.
* At most seven channels, drawn with ``numpy.random.default_rng(channel_seed)`` from the channel pool
  and kept in pool order. A long-format pool may first be cut to series that report at
  ``pool_min_coverage`` of the time keys that can only be training rows (readers.COVERAGE_RULE).
* At most 8,000 training windows. A longer series is cut to one contiguous block, the longest whose
  training split holds no more windows, at an offset drawn with ``numpy.random.default_rng(block_seed)``.
* Two shapes. "long" (steps of an hour or less, input 336, horizon 336) splits the block 60/20/20, ETTh1's
  12/4/4 months as a ratio; "short" (daily or weekly steps, input 104, horizon 24) splits it 70/10/20
  like ILI. Borders use the arithmetic of leaguetst.data.datasets.split_borders.
* Before a row is written, every chosen channel's kept rows are compared with ETTh1 and ILI by value
  (leaguetst.external.fingerprint); a disguised copy is refused and the largest correlation recorded.
* Only train and validation rows are written. The block's test rows are never written, filled, checked
  or used for a statistic; the manifest records how many there were.

``build_task_splits`` and ``build_task_loaders`` read a task folder back for training: the folder and
its digest are checked, the guard runs again, the standardizer is fitted on the training rows only, and
asking for the test split raises TestSplitLocked.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from leaguetst.data.datasets import Standardizer, WindowDataset
from leaguetst.data.device_loader import DeviceWindowLoader
from leaguetst.data.trainval import TRAINVAL_SPLITS, TestSplitLocked, trainval_borders
from leaguetst.external import guard
from leaguetst.external.fingerprint import content_check
from leaguetst.external.readers import (  # noqa: F401 (aggregate and choose_channels are part of this module's API)
    CHANNEL_RULE,
    FILL_RULES,
    MAX_CHANNELS,
    aggregate,
    choose_channels,
    forward_fill,
    leading_missing_rows,
    longest_runs,
    mark_missing,
    read_channels,
)
from leaguetst.utils import atomic_write, save_json, sha256_file

MAX_TRAIN_WINDOWS = 8000
REFERENCE_DIR = guard.REPO_ROOT / "data" / "trainval"
DEFAULT_MAX_MISSING = 0.1
VALUES_FILE = "trainval.npy"
MANIFEST_NAME = "MANIFEST.json"
EXTERNAL_MANIFEST = "MANIFEST.json"
TASK_KIND = "leaguetst_external_task"
FORMATS = ("csv", "tsf", "long_csv", "parquet")
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
STEP = re.compile(r"^\s*(\d+)\s*(min|h|d|w)(?![a-z])", re.IGNORECASE)
STEP_WORD = re.compile(r"^\s*(hourly|daily|weekly)(?![a-z])", re.IGNORECASE)
STEP_MINUTES = {"min": 1, "h": 60, "d": 1440, "w": 10080, "hourly": 60, "daily": 1440, "weekly": 10080}
DAY, WEEK = 1440, 10080


@dataclass(frozen=True)
class Shape:
    """Window lengths, split ratios and the reference dataset whose audited recipe a task trains with."""

    name: str
    input_len: int
    horizon: int
    train_frac: float
    test_frac: float
    recipe_dataset: str

    def step_ok(self, minutes: int) -> bool:
        """Long tasks take steps of an hour or less; short tasks take daily or weekly steps."""
        return minutes <= 60 if self.name == "long" else minutes in (DAY, WEEK)


SHAPES = {
    "long": Shape("long", input_len=336, horizon=336, train_frac=0.6, test_frac=0.2, recipe_dataset="ETTh1"),
    "short": Shape("short", input_len=104, horizon=24, train_frac=0.7, test_frac=0.2, recipe_dataset="ILI"),
}

BLOCK_RULE = ("longest block whose training split holds at most max_train_windows windows, at offset "
              "numpy.random.default_rng(block_seed).integers(0, rows - block + 1); offset 0 and no draw when "
              "the series is shorter")
FILL_TEXT = {
    "none": "no fill; a missing cell in the kept rows refuses the build",
    "ffill": "leading rows before every channel has a value are dropped; each later missing cell takes the "
             "channel's last earlier value, using rows before the block's end only",
    "zero": "each missing cell in the kept rows becomes 0",
}


def _relative(path: str, what: str) -> None:
    parts = Path(path).parts
    if not isinstance(path, str) or Path(path).is_absolute() or ".." in parts or not parts:
        raise ValueError(f"{what} {path!r} must be a path relative to the external root")


@dataclass(frozen=True)
class TaskSpec:
    """One task as the config states it. ``file`` and ``append_files`` are relative to the external root."""

    name: str
    file: str
    shape: str
    channel_seed: int
    block_seed: int
    format: str = "csv"
    append_files: tuple[str, ...] = ()
    header: bool = True
    encoding: str = "utf-8"
    drop_columns: tuple[str, ...] = ("date",)
    channel_pool: tuple[str, ...] = ()
    time_column: str = ""
    series_column: str = ""
    value_column: str = ""
    filters: tuple[tuple[str, str], ...] = ()
    na_strings: tuple[str, ...] = ()
    missing_values: tuple[float, ...] = ()
    fill: str = "none"
    max_missing_fraction: float = DEFAULT_MAX_MISSING
    pool_min_coverage: float = 0.0
    aggregate_rows: int = 1
    max_train_windows: int = MAX_TRAIN_WINDOWS
    ablation_only: bool = False
    note: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not NAME.match(self.name):
            raise ValueError(f"task name {self.name!r} must be letters, digits, '_', '-' or '.'")
        for path in (self.file, *self.append_files):
            _relative(path, "task file")
        if len(set((self.file, *self.append_files))) != 1 + len(self.append_files):
            raise ValueError("a file is listed twice")
        if self.shape not in SHAPES:
            raise ValueError(f"shape {self.shape!r} is not one of {sorted(SHAPES)}")
        if self.format not in FORMATS:
            raise ValueError(f"format {self.format!r} is not one of {list(FORMATS)}")
        if self.append_files and self.format != "csv":
            raise ValueError("append_files is for csv sources only")
        long_fields = (self.time_column, self.series_column, self.value_column)
        if self.format == "long_csv" and not all(long_fields):
            raise ValueError("a long_csv task needs time_column, series_column and value_column")
        if self.format != "long_csv" and (any(long_fields) or self.filters):
            raise ValueError("time_column, series_column, value_column and filters are for long_csv sources only")
        if self.fill not in FILL_RULES:
            raise ValueError(f"fill {self.fill!r} is not one of {list(FILL_RULES)}")
        if not 0.0 <= float(self.max_missing_fraction) <= 1.0:
            raise ValueError("max_missing_fraction must be between 0 and 1")
        if not 0.0 <= float(self.pool_min_coverage) <= 1.0:
            raise ValueError("pool_min_coverage must be between 0 and 1")
        if self.pool_min_coverage and (self.format != "long_csv" or self.aggregate_rows != 1):
            raise ValueError("pool_min_coverage is for long_csv sources without aggregate_rows only")
        for key in ("channel_seed", "block_seed", "aggregate_rows", "max_train_windows"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{key} must be a non-negative integer")
        if self.aggregate_rows < 1:
            raise ValueError("aggregate_rows must be at least 1")
        if not 1 <= self.max_train_windows <= MAX_TRAIN_WINDOWS:
            raise ValueError(f"max_train_windows must be between 1 and {MAX_TRAIN_WINDOWS}")

    @property
    def files(self) -> tuple[str, ...]:
        return (self.file, *self.append_files)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "TaskSpec":
        known = set(cls.__dataclass_fields__)
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"unknown task spec fields {sorted(unknown)}")
        values = dict(values)
        for key in ("append_files", "drop_columns", "channel_pool", "na_strings"):
            if key in values:
                values[key] = tuple(str(v) for v in values[key])
        if "missing_values" in values:
            values["missing_values"] = tuple(float(v) for v in values["missing_values"])
        if "filters" in values:
            values["filters"] = tuple(sorted((str(k), str(v)) for k, v in dict(values["filters"]).items()))
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        out = {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}
        out["filters"] = dict(self.filters)
        return out


def step_minutes(frequency: str) -> int:
    """Minutes per row of a manifest frequency such as '10min', '1h', '1d' or 'weekly'; months are refused."""
    text = str(frequency or "")
    found = STEP.match(text)
    if found:
        return int(found.group(1)) * STEP_MINUTES[found.group(2).lower()]
    found = STEP_WORD.match(text)
    if found:
        return STEP_MINUTES[found.group(1).lower()]
    raise ValueError(f"frequency {frequency!r} is not in minutes, hours, days or weeks")


def read_external_manifest(external_root: Path) -> dict[str, Any]:
    """The external MANIFEST.json, refused when its own verification lists problems."""
    path = external_root / EXTERNAL_MANIFEST
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; every source file must be declared there")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    problems = (manifest.get("verification") or {}).get("problems")
    if problems:
        raise ValueError(f"{path}: its verification lists problems {problems[:3]}; re-run tools/build_manifest.py")
    return manifest


def source_entry(manifest: dict[str, Any], rel_file: str) -> tuple[dict[str, Any], str]:
    """The forecasting dataset entry that declares ``rel_file``, and the file's key in its ``files``."""
    rel = Path(rel_file)
    for entry in manifest.get("datasets", []):
        if not entry.get("folder"):
            continue  # an entry without a folder matches no file
        folder = Path(entry["folder"])
        if folder in rel.parents:
            key = rel.relative_to(folder).as_posix()
            if key in (entry.get("files") or {}):
                return entry, key
    for entry in manifest.get("lookup_benchmarks", []):
        if Path(entry.get("folder", "")) in rel.parents:
            raise ValueError(f"{rel_file} belongs to a lookup benchmark ({entry.get('name', '')}), not a forecasting dataset")
    raise ValueError(f"{rel_file} is not declared under any forecasting dataset of the external MANIFEST.json")


def max_block_rows(shape: Shape, max_train_windows: int) -> int:
    """The most rows a block may have so that its training split holds at most ``max_train_windows`` windows."""
    limit = max_train_windows + shape.input_len + shape.horizon - 1
    rows = int((limit + 1) / shape.train_frac) + 2
    while int(rows * shape.train_frac) > limit:
        rows -= 1
    return rows


def choose_block(n_rows: int, shape: Shape, max_train_windows: int, seed: int) -> tuple[int, int, bool]:
    """(offset, rows, capped) of the block (BLOCK_RULE)."""
    cap = max_block_rows(shape, max_train_windows)
    if n_rows <= cap:
        return 0, n_rows, False
    return int(np.random.default_rng(seed).integers(0, n_rows - cap + 1)), cap, True


def block_borders(n_rows: int, shape: Shape) -> tuple[int, int]:
    """(train_end, val_end) of a block, with the ratio arithmetic of split_borders."""
    train_end = int(n_rows * shape.train_frac)
    val_end = n_rows - int(n_rows * shape.test_frac)
    return train_end, val_end


def window_counts(train_end: int, val_end: int, shape: Shape) -> dict[str, int]:
    """Training and validation windows, as leaguetst.data.trainval.window_counts counts them."""
    return {"train": train_end - shape.input_len - shape.horizon + 1, "val": (val_end - train_end) - shape.horizon + 1}


def check_sources(
    spec: TaskSpec,
    external_root: Path,
    allow_ett2: bool,
    held_out_manifest: str | Path,
) -> tuple[dict[str, Any], list[Path], list[dict[str, str]]]:
    """Every check on the source files before a byte of data is read; returns the entry, paths and digests."""
    manifest = read_external_manifest(external_root)
    entries, paths, digests = [], [], []
    for rel in spec.files:
        path = (external_root / rel).resolve()
        if external_root not in path.parents:
            raise ValueError(f"{rel} resolves outside the external root {external_root}")
        guard.check_not_archive(rel)
        entry, key = source_entry(manifest, rel)
        entries.append(entry)
        guard.check_entry(entry, allow_ett2)
        guard.check_role(entry, allow_ett2)
        digest = sha256_file(path)
        if digest != entry["files"][key].get("sha256"):
            raise ValueError(f"{path}: SHA-256 {digest[:12]} differs from the external manifest")
        guard.check_digest(digest, held_out_manifest)
        guard.check_uncut(digest, manifest)
        paths.append(path)
        digests.append({"file": rel, "sha256": digest})
    if len({id(e) for e in entries}) != 1:
        raise ValueError("every file of a task must belong to one dataset of the external manifest")
    return entries[0], paths, digests


def fill_kept(values: np.ndarray, offset: int, end: int, spec: TaskSpec) -> tuple[np.ndarray, dict[str, Any]]:
    """The kept rows ``values[offset:end]`` with missing cells handled by ``spec.fill``, and the record of it.

    Rows from ``end`` on (the block's test rows and anything after) are never read here.
    """
    kept = values[offset:end]
    missing = np.isnan(kept)
    counts = missing.sum(axis=0)
    if spec.fill == "ffill":
        kept = forward_fill(values[:end])[offset:end]
    elif spec.fill == "zero":
        kept = np.where(missing, 0.0, kept)
    fractions = counts / max(1, len(kept))
    if spec.fill != "none" and (fractions > spec.max_missing_fraction).any():
        worst = int(fractions.argmax())
        raise ValueError(f"{spec.name}: channel {worst} is {fractions[worst]:.1%} missing in the kept rows, above "
                         f"max_missing_fraction {spec.max_missing_fraction}")
    record = {"fill": spec.fill, "rule": FILL_TEXT[spec.fill], "na_strings": list(spec.na_strings),
              "missing_values": list(spec.missing_values), "cells_per_channel": counts.astype(int).tolist(),
              "longest_run_per_channel": longest_runs(missing), "max_missing_fraction": spec.max_missing_fraction}
    return np.ascontiguousarray(kept, dtype=np.float64), record


def build_task(
    spec: TaskSpec,
    external_root: str | Path,
    tasks_root: str | Path,
    *,
    allow_ett2: bool = False,
    git_hash: str = "",
    repo_root: str | Path = guard.REPO_ROOT,
    held_out_manifest: str | Path = guard.REPO_TRAINVAL_MANIFEST,
    reference_dir: str | Path = REFERENCE_DIR,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Build one task folder under ``tasks_root`` and return its manifest.

    Every guard runs before anything is written, the content check last: the kept rows of every chosen
    channel against the train and validation copies of ETTh1 and ILI in ``reference_dir``
    (leaguetst.external.fingerprint). A folder that already exists is left as it is when it holds the
    same values; otherwise the build is refused. With ``dry_run`` every check and every step runs but
    nothing is written and the manifest carries no statistics of the rows.
    """
    if spec.ablation_only and not allow_ett2:
        raise guard.DeniedSource(f"task {spec.name} is ablation-only; it needs the ETTh2/ETTm2 ablation flag")
    guard.check_names([spec.name, *(part for rel in spec.files for part in Path(rel).parts)], "task name or file",
                      allow_ett2)
    external_root = guard.check_outside_repo(external_root, "external root", repo_root)
    tasks_root = guard.check_outside_repo(tasks_root, "tasks root", repo_root)
    entry, paths, digests = check_sources(spec, external_root, allow_ett2, held_out_manifest)
    shape = SHAPES[spec.shape]
    minutes = step_minutes(entry.get("frequency", "")) * spec.aggregate_rows
    if not shape.step_ok(minutes):
        raise ValueError(f"a {shape.name} task cannot have {minutes}-minute steps (long: at most 60; short: a day or a week)")

    names, values, pool_note = read_channels(paths, spec, allow_ett2, shape.train_frac)
    source_rows = len(values)
    values = aggregate(mark_missing(values, spec.missing_values), spec.aggregate_rows)
    aggregated_rows = len(values)
    lead = leading_missing_rows(values) if spec.fill == "ffill" else 0
    values = values[lead:]
    offset, block_rows, capped = choose_block(len(values), shape, spec.max_train_windows, spec.block_seed)
    if spec.pool_min_coverage and capped:
        raise ValueError(f"{spec.name}: pool_min_coverage looks at the first training share of the whole series, "
                         "which is the training split only when the series is not cut to a block")
    train_end, val_end = block_borders(block_rows, shape)
    if train_end <= shape.input_len:
        raise ValueError(f"{spec.name}: the training split ({train_end} rows) is not longer than the input window")
    counts = window_counts(train_end, val_end, shape)
    if counts["train"] < 1 or counts["val"] < 1:
        raise ValueError(f"{spec.name}: {counts} windows; the series is too short for a {shape.name} task")
    kept, missing_record = fill_kept(values, offset, offset + val_end, spec)
    if not np.isfinite(kept).all():
        raise ValueError(f"{spec.name}: missing or infinite values in the train and validation rows "
                         f"(fill {spec.fill!r})")
    missing_record["leading_rows_dropped"] = lead
    content = content_check(names, kept, reference_dir)
    role = entry.get("role", "")
    ablation = spec.ablation_only or role == "ablation_only" or guard.is_ett2(entry) or any(
        guard.match(n) == guard.ETT2_LABEL for n in (spec.name, *spec.files))

    manifest = {
        "kind": TASK_KIND,
        "task": spec.name,
        "spec": spec.to_dict(),
        "shape": shape.name,
        "input_len": shape.input_len,
        "horizon": shape.horizon,
        "recipe_dataset": shape.recipe_dataset,
        "split": {"train_frac": shape.train_frac, "test_frac": shape.test_frac,
                  "rule": "train_end = int(block * train_frac); val_end = block - int(block * test_frac)"},
        "step_minutes": minutes,
        "source": {
            "dataset": entry.get("name", ""),
            "folder": entry.get("folder", ""),
            "files": digests,
            "format": spec.format,
            "role": role,
            "frequency": entry.get("frequency", ""),
            "licence": entry.get("licence", ""),
            "firewall_decision": entry.get("firewall_decision", ""),
        },
        "channels": {"selected": names, "seed": spec.channel_seed, "rule": CHANNEL_RULE, **pool_note},
        "aggregate_rows": spec.aggregate_rows,
        "missing": missing_record,
        "content_check": content,
        "block": {"source_rows": source_rows, "rows_after_aggregation": aggregated_rows,
                  "rows_after_leading_drop": len(values), "rows": block_rows, "offset": offset, "capped": capped,
                  "seed": spec.block_seed, "rule": BLOCK_RULE, "max_train_windows": spec.max_train_windows},
        "rows": val_end,
        "train_end": train_end,
        "val_end": val_end,
        "test_rows_not_written": block_rows - val_end,
        "windows": counts,
        "ablation_only": bool(ablation),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_hash": git_hash,
    }
    if dry_run:
        return {**manifest, "dry_run": True}

    out = tasks_root / spec.name
    values_path, manifest_path = out / VALUES_FILE, out / MANIFEST_NAME
    if out.exists():
        return _existing(out, kept)
    out.mkdir(parents=True)

    def write_values(target: Path) -> None:
        with open(target, "wb") as handle:
            np.save(handle, kept, allow_pickle=False)

    atomic_write(values_path, write_values)
    train = kept[:train_end]
    manifest["train_stats"] = {"mean": train.mean(axis=0).tolist(), "std": train.std(axis=0).tolist(),
                               "min": train.min(axis=0).tolist(), "max": train.max(axis=0).tolist()}
    manifest["files"] = {VALUES_FILE: {"sha256": sha256_file(values_path), "bytes": values_path.stat().st_size,
                                       "shape": list(kept.shape), "dtype": "float64"}}
    save_json(manifest, manifest_path)
    for item in (values_path, manifest_path):
        os.chmod(item, 0o444)
    return manifest


def _existing(out: Path, kept: np.ndarray) -> dict[str, Any]:
    """The manifest of an existing task folder when it holds exactly ``kept``; otherwise refuse."""
    manifest_path = out / MANIFEST_NAME
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        stored = np.load(out / VALUES_FILE, allow_pickle=False)
        if stored.shape == kept.shape and np.array_equal(stored, kept):
            return manifest
    raise FileExistsError(f"{out} exists with other content; remove it by hand to rebuild")


def read_task_manifest(task_dir: str | Path) -> dict[str, Any]:
    path = Path(task_dir) / MANIFEST_NAME
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; build the task with scripts/external_table.py make-task")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("kind") != TASK_KIND:
        raise ValueError(f"{path} is not an external task manifest")
    return manifest


def check_task(task_dir: str | Path, allow_ett2: bool = False) -> dict[str, Any]:
    """Guard and digest checks of a task folder; returns its manifest.

    The folder must hold exactly MANIFEST.json and trainval.npy, the values file must match its
    digest, and the names in the manifest must pass the deny guard again.
    """
    task_dir = Path(task_dir)
    manifest = read_task_manifest(task_dir)
    source = manifest.get("source", {})
    files = [f.get("file", "") for f in source.get("files", [])]
    guard.check_names([manifest["task"], source.get("folder", ""), *files, *manifest["channels"]["selected"]],
                      "task manifest", allow_ett2)
    guard.check_names([source.get("dataset", "")], "task manifest", allow_ett2, negation=True)
    if (manifest.get("ablation_only") or source.get("role") == "ablation_only") and not allow_ett2:
        raise guard.DeniedSource(f"task {manifest['task']} is ablation-only; it needs the ETTh2/ETTm2 ablation flag")
    present = sorted(p.name for p in task_dir.iterdir())
    if present != sorted([MANIFEST_NAME, VALUES_FILE]):
        raise ValueError(f"{task_dir} holds {present}; a task folder holds only {MANIFEST_NAME} and {VALUES_FILE}")
    digest = sha256_file(task_dir / VALUES_FILE)
    if digest != manifest["files"][VALUES_FILE]["sha256"]:
        raise ValueError(f"{task_dir / VALUES_FILE}: SHA-256 {digest[:12]} differs from the task manifest")
    return manifest


def load_task_values(task_dir: str | Path, allow_ett2: bool = False) -> tuple[dict[str, Any], np.ndarray]:
    """The checked manifest and the unscaled train and validation rows of a task."""
    manifest = check_task(task_dir, allow_ett2)
    values = np.load(Path(task_dir) / VALUES_FILE, allow_pickle=False)
    expected = (int(manifest["rows"]), len(manifest["channels"]["selected"]))
    if values.shape != expected or values.dtype != np.float64 or int(manifest["rows"]) != int(manifest["val_end"]):
        raise ValueError(f"{task_dir}: values {values.shape} {values.dtype}, manifest says {expected} float64")
    return manifest, values


def build_task_splits(
    task_dir: str | Path,
    splits: tuple[str, ...] = TRAINVAL_SPLITS,
    allow_ett2: bool = False,
) -> tuple[dict[str, WindowDataset], Standardizer, dict[str, Any]]:
    """Train and validation window datasets of a task, scaled with training-row statistics only."""
    for split in splits:
        if split == "test":
            raise TestSplitLocked("external tasks hold no test rows; the test split is never on the search path")
        if split not in TRAINVAL_SPLITS:
            raise ValueError(f"unknown split {split!r}")
    manifest, values = load_task_values(task_dir, allow_ett2)
    input_len, horizon = int(manifest["input_len"]), int(manifest["horizon"])
    borders = trainval_borders(manifest, input_len)
    standardizer = Standardizer.fit(values[borders["train"][0] : borders["train"][1]])
    scaled = standardizer.transform(values)
    datasets = {s: WindowDataset(scaled[borders[s][0] : borders[s][1]], input_len, horizon) for s in splits}
    return datasets, standardizer, manifest


def build_task_loaders(
    task_dir: str | Path,
    batch_size: int,
    seed: int,
    device: torch.device,
    allow_ett2: bool = False,
) -> tuple[dict[str, DeviceWindowLoader], Standardizer, dict[str, Any]]:
    """Shuffled drop-last training batches and ordered, complete validation batches, as build_trainval_loaders."""
    datasets, standardizer, manifest = build_task_splits(task_dir, allow_ett2=allow_ett2)
    generator = torch.Generator().manual_seed(seed)
    loaders = {
        "train": DeviceWindowLoader(datasets["train"], batch_size, True, True, device, generator),
        "val": DeviceWindowLoader(datasets["val"], batch_size, False, False, device),
    }
    return loaders, standardizer, manifest
