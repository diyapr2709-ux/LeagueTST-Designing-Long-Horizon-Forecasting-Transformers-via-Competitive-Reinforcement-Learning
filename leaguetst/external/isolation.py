"""A40 R3: a task's block fields through make-task's code path, and the isolation of later segments.

``derive`` runs the steps of leaguetst.external.tasks.build_task, in the same order and with the same
functions, up to the block borders: the deny guard, the source checks (manifest, digests, roles), the
reader, the missing-value marks, aggregation, the leading drop of ffill tasks, the seeded block and the
borders. It writes nothing. ``block_fields`` returns only the block fields (offset, rows, train_end,
val_end, aggregate_rows, leading rows dropped, fill rule, file list and the source rows of each file):
no statistic of any row. tasks.py is not edited, so XT_PILOT's commit and XT's stay identical there
(A40, Runs per family (a)).

Row mapping (A40 families-file rule, item 3, as E2 states it). Rows are concatenated in file-list order;
aggregated row a, counted before the leading drop, covers source rows [a x aggregate_rows,
(a + 1) x aggregate_rows) of the concatenation. The leading drop removes aggregated rows 0 to lead - 1,
and block row r is aggregated row lead + offset + r. A task's used rows are block rows 0 to val_end - 1;
for ffill tasks they extend down to aggregated row lead (fill_kept forward-fills from the first row
after the leading drop). Its later rows are block rows val_end to B - 1. Intervals are half-open and
given per file in that file's own row numbers.

Isolation (A40, Later segment, Isolated). (i) Tasks that read a common file share rows when their
intervals in that file intersect. (ii) For the Jena same-series pair, weather_jena/weather.csv against
the jena_roof_raw files, each source row maps to its file's first timestamp plus 10 minutes times its row
offset (Amendment A40, note 1: a jena_roof_raw file's first and last timestamps and row count come
from per_file of logs/jena_roof_raw.inspect.json at the SHA-256 configs/rq3x.json pins; weather.csv's from
its one-file MANIFEST entry); a file whose recorded row count or the reader's (note 1, J1) differs from
(last - first) / 10 minutes + 1 by more than 144 rows maps every row to the file's whole [first, last]
span. A row set's span runs from its earliest to its latest mapped time; two row sets share rows when
their spans, each widened by one day on both sides, intersect. No timestamp column is read.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from leaguetst.external import guard
from leaguetst.external.readers import aggregate, leading_missing_rows, mark_missing, read_channels
from leaguetst.external.tasks import (
    SHAPES,
    TaskSpec,
    block_borders,
    build_task,
    check_sources,
    choose_block,
    read_external_manifest,
    source_entry,
    step_minutes,
    window_counts,
)

JENA_SIDE_A = ("raw/weather_jena/weather.csv",)
JENA_SIDE_B_FOLDER = "raw/jena_roof_raw/"
STEP = timedelta(minutes=10)
ROW_TOLERANCE = 144
WIDEN = timedelta(days=1)
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"  # Amendment A40, note 1: timestamps are read as YYYY-MM-DD HH:MM:SS
DATASET_TIME_KEYS = ("first_timestamp_kept", "last_timestamp_kept", "rows")
LOG_TIME_KEYS = ("first", "last", "rows")


class MissingTimestamps(ValueError):
    """The external MANIFEST.json gives no per-file first and last timestamp and row count for a Jena-pair file."""


@dataclass(frozen=True)
class BlockFields:
    """The block fields of one task (A40, Families, Rule) and nothing computed from its values."""

    task: str
    shape: str
    input_len: int
    horizon: int
    files: tuple[str, ...]
    rows_per_file: tuple[int, ...]
    aggregate_rows: int
    lead: int
    fill: str
    offset: int
    rows: int
    train_end: int
    val_end: int

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["files"], out["rows_per_file"] = list(self.files), list(self.rows_per_file)
        out["leading_rows_dropped"] = out.pop("lead")
        return out

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "BlockFields":
        values = dict(values)
        values["lead"] = values.pop("leading_rows_dropped")
        values["files"] = tuple(values["files"])
        values["rows_per_file"] = tuple(int(v) for v in values["rows_per_file"])
        return cls(**values)


def derive(
    spec: TaskSpec,
    external_root: str | Path,
    *,
    allow_ett2: bool = False,
    repo_root: str | Path = guard.REPO_ROOT,
    held_out_manifest: str | Path = guard.REPO_TRAINVAL_MANIFEST,
) -> tuple[BlockFields, list[str], np.ndarray]:
    """make-task's steps up to the borders (tasks.build_task, same order); returns the fields, names and rows.

    The rows are the aggregated values after the leading drop (the array build_task cuts its block from).
    Only the builder of later rows (leaguetst.external.later) uses them; ``block_fields`` drops them.
    """
    if spec.ablation_only and not allow_ett2:
        raise guard.DeniedSource(f"task {spec.name} is ablation-only; it needs the ETTh2/ETTm2 ablation flag")
    guard.check_names([spec.name, *(part for rel in spec.files for part in Path(rel).parts)], "task name or file",
                      allow_ett2)
    external_root = guard.check_outside_repo(external_root, "external root", repo_root)
    entry, paths, _ = check_sources(spec, external_root, allow_ett2, held_out_manifest)
    shape = SHAPES[spec.shape]
    minutes = step_minutes(entry.get("frequency", "")) * spec.aggregate_rows
    if not shape.step_ok(minutes):
        raise ValueError(f"a {shape.name} task cannot have {minutes}-minute steps (long: at most 60; short: a day or a week)")
    names, values, pool_note = read_channels(paths, spec, allow_ett2, shape.train_frac)
    source_rows = len(values)
    values = aggregate(mark_missing(values, spec.missing_values), spec.aggregate_rows)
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
    rows_per_file = tuple(int(r) for r in pool_note.get("rows_per_file", [source_rows]))
    if sum(rows_per_file) != source_rows or len(rows_per_file) != len(spec.files):
        raise ValueError(f"{spec.name}: rows per file {rows_per_file} do not add up to the {source_rows} source rows")
    fields = BlockFields(task=spec.name, shape=shape.name, input_len=shape.input_len, horizon=shape.horizon,
                         files=tuple(spec.files), rows_per_file=rows_per_file, aggregate_rows=int(spec.aggregate_rows),
                         lead=int(lead), fill=spec.fill, offset=int(offset), rows=int(block_rows),
                         train_end=int(train_end), val_end=int(val_end))
    return fields, names, values


def block_fields(spec: TaskSpec, external_root: str | Path, **kwargs: Any) -> BlockFields:
    """R3's metadata function: the block fields of ``spec`` through make-task's code path; no row, no statistic."""
    fields, _, _ = derive(spec, external_root, **kwargs)
    return fields


BUILD_CATEGORIES = (
    ("content check", lambda e: isinstance(e, guard.DeniedSource) and "correlates at" in str(e)),
    ("deny guard", lambda e: isinstance(e, guard.DeniedSource)),
    ("missing-data cap", lambda e: "max_missing_fraction" in str(e)),
    ("missing or infinite values", lambda e: "missing or infinite values" in str(e)),
    ("source file", lambda e: isinstance(e, (FileNotFoundError, OSError))),
)


def build_passes(spec: TaskSpec, external_root: str | Path, reference_dir: str | Path, *, scratch_root: str | Path,
                 **kwargs: Any) -> tuple[bool, str]:
    """Whether the train-and-validation build passes every guard, the content check and the missing-data cap.

    tasks.build_task runs with dry_run (nothing written); only pass or fail and a category of the refusal
    are returned, never the refusal's text, which can name a statistic (a correlation, a missing share).
    """
    try:
        build_task(spec, external_root, scratch_root, reference_dir=reference_dir, dry_run=True, **kwargs)
    except Exception as error:  # every refusal of the build is a failed candidate
        for name, test in BUILD_CATEGORIES:
            if test(error):
                return False, name
        return False, f"refused ({type(error).__name__})"
    return True, ""


# ------------------------------------------------------------------------------------------- row intervals

def aggregated_interval(fields: BlockFields, which: str) -> tuple[int, int]:
    """Half-open aggregated-row interval (counted before the leading drop) of the used or later rows."""
    start = fields.lead + fields.offset
    if which == "used":
        return (fields.lead if fields.fill == "ffill" else start), start + fields.val_end
    if which == "later":
        return start + fields.val_end, start + fields.rows
    raise ValueError(f"which must be 'used' or 'later', not {which!r}")


def per_file(fields: BlockFields, start: int, end: int) -> list[dict[str, Any]]:
    """The half-open concatenated source-row interval [start, end) as intervals in each file's own rows."""
    out, first = [], 0
    for name, rows in zip(fields.files, fields.rows_per_file):
        low, high = max(start, first), min(end, first + rows)
        if low < high:
            out.append({"file": name, "start": low - first, "end": high - first})
        first += rows
    return out


def source_intervals(fields: BlockFields, which: str) -> list[dict[str, Any]]:
    """Per-file source-row intervals of the used rows or the later rows (E2's mapping)."""
    a0, a1 = aggregated_interval(fields, which)
    return per_file(fields, a0 * fields.aggregate_rows, a1 * fields.aggregate_rows)


def rows_intersect(x: Iterable[dict[str, Any]], y: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pairs of intervals in a common file that share a row."""
    hits = []
    for a in x:
        for b in y:
            if a["file"] == b["file"] and max(a["start"], b["start"]) < min(a["end"], b["end"]):
                hits.append({"file": a["file"], "x": [a["start"], a["end"]], "y": [b["start"], b["end"]]})
    return hits


# ------------------------------------------------------------------------------------ the Jena same-series pair

def jena_side(rel: str) -> str:
    """'a' for weather_jena/weather.csv, 'b' for a jena_roof_raw file, '' otherwise."""
    if rel in JENA_SIDE_A:
        return "a"
    if rel.startswith(JENA_SIDE_B_FOLDER):
        return "b"
    return ""


def parse_time(text: Any) -> datetime:
    """A timestamp as YYYY-MM-DD HH:MM:SS; anything else is refused."""
    try:
        return datetime.strptime(str(text).strip(), TIME_FORMAT)
    except ValueError:
        raise MissingTimestamps(f"timestamp {text!r} is not {TIME_FORMAT}") from None


def load_roof_times(external_root: str | Path, pin: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], str]:
    """per_file of the pinned inspection log (configs/rq3x.json isolation.jena_roof_raw_times) and its SHA-256.

    The log is read only at the pinned SHA-256; only first, last and rows of each per_file entry are returned.
    """
    path = Path(external_root) / pin["path"]
    if not path.is_file():
        raise MissingTimestamps(f"{path} is missing; the Jena roof files' times come only from it")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != pin["sha256"]:
        raise MissingTimestamps(f"{path}: SHA-256 {digest[:12]} is not the pinned {pin['sha256'][:12]}")
    section = json.loads(path.read_text(encoding="utf-8")).get(pin.get("section", "per_file"))
    if not isinstance(section, dict):
        raise MissingTimestamps(f"{path}: no {pin.get('section', 'per_file')} section")
    keys = tuple(pin.get("fields", LOG_TIME_KEYS))
    return {name: {k: entry.get(k) for k in keys} for name, entry in section.items() if isinstance(entry, dict)}, digest


def file_times(manifest: dict[str, Any], rel: str, roof_times: dict[str, dict[str, Any]] | None = None,
               roof_sha256: str = "") -> dict[str, Any]:
    """First and last timestamp and row count of one Jena-pair file (metadata only; no timestamp column is read).

    A raw/jena_roof_raw file: per_file[<file name>] of the pinned inspection log (``roof_times``). weather.csv: the
    first_timestamp_kept, last_timestamp_kept and rows of its MANIFEST entry, which declares that one file only.
    A missing name, field or entry raises MissingTimestamps.
    """
    side = jena_side(rel)
    if side == "b":
        entry = (roof_times or {}).get(Path(rel).name)
        if not entry or any(entry.get(k) is None for k in LOG_TIME_KEYS):
            raise MissingTimestamps(f"{rel}: per_file of the pinned inspection log has no first, last and rows for "
                                    f"{Path(rel).name}")
        first, last, rows, where = entry["first"], entry["last"], entry["rows"], f"inspection log {roof_sha256[:12]}"
    elif side == "a":
        entry, _ = source_entry(manifest, rel)
        if len(entry.get("files") or {}) != 1 or any(entry.get(k) is None for k in DATASET_TIME_KEYS):
            raise MissingTimestamps(f"{rel}: its MANIFEST entry is not a one-file entry with first_timestamp_kept, "
                                    "last_timestamp_kept and rows")
        first, last, rows, where = (entry["first_timestamp_kept"], entry["last_timestamp_kept"], entry["rows"],
                                    "MANIFEST entry (one file)")
    else:
        raise MissingTimestamps(f"{rel} is not a Jena-pair file")
    if isinstance(rows, bool) or not isinstance(rows, int):
        raise MissingTimestamps(f"{rel}: rows {rows!r} is not an integer")
    first_t, last_t = parse_time(first), parse_time(last)
    if last_t < first_t or rows < 1:
        raise MissingTimestamps(f"{rel}: first {first}, last {last}, rows {rows} do not describe a file")
    expected = (last_t - first_t) / STEP + 1
    return {"file": rel, "first": first_t.isoformat(sep=" "), "last": last_t.isoformat(sep=" "), "rows": rows,
            "expected_rows": expected, "whole_file": abs(rows - expected) > ROW_TOLERANCE, "source": where}


def interval_span(times: dict[str, Any], start: int, end: int) -> tuple[datetime, datetime]:
    """Times of the rows [start, end) of one file: first + 10 minutes x offset, or the whole file's span."""
    first, last = parse_time(times["first"]), parse_time(times["last"])
    if times["whole_file"]:
        return first, last
    return first + start * STEP, first + (end - 1) * STEP


def row_set_span(intervals: list[dict[str, Any]], times: dict[str, dict[str, Any]]) -> tuple[datetime, datetime] | None:
    """The span (earliest to latest mapped time) of a row set given as per-file intervals; None when empty."""
    spans = [interval_span(times[i["file"]], i["start"], i["end"]) for i in intervals if i["end"] > i["start"]]
    if not spans:
        return None
    return min(s[0] for s in spans), max(s[1] for s in spans)


def widened(span: tuple[datetime, datetime]) -> tuple[datetime, datetime]:
    return span[0] - WIDEN, span[1] + WIDEN


def spans_intersect(x: tuple[datetime, datetime], y: tuple[datetime, datetime]) -> bool:
    """Whether two spans, each widened by one day on both sides, intersect."""
    (a0, a1), (b0, b1) = widened(x), widened(y)
    return a0 <= b1 and b0 <= a1


def jena_files(fields: Iterable[BlockFields]) -> list[str]:
    """Every Jena-pair file read by the given tasks, in first-seen order."""
    out: list[str] = []
    for f in fields:
        out += [rel for rel in f.files if jena_side(rel) and rel not in out]
    return out


def jena_times(manifest: dict[str, Any], files: Iterable[str], roof_times: dict[str, dict[str, Any]] | None = None,
               roof_sha256: str = "") -> dict[str, dict[str, Any]]:
    return {rel: file_times(manifest, rel, roof_times, roof_sha256) for rel in files}


def reader_rows(fields: Iterable[BlockFields]) -> dict[str, int]:
    """Each file's source row count as make-task's reader counted it (the block fields' rows per file)."""
    out: dict[str, int] = {}
    for f in fields:
        for rel, rows in zip(f.files, f.rows_per_file):
            if out.setdefault(rel, int(rows)) != int(rows):
                raise MissingTimestamps(f"{rel}: two tasks count {out[rel]} and {rows} source rows")
    return out


WHOLE_FILE_RULE = "max(|recorded rows - expected|, |reader rows - expected|) > 144"


def row_count_problems(times: dict[str, dict[str, Any]], counted: dict[str, int]) -> tuple[list[str], list[str]]:
    """(stops, notes): a Jena file whose recorded row count differs from the reader's by more than 144 rows stops the
    families script; a smaller difference is only printed.

    It also sets each file's whole-file fallback from both counts (Amendment A40, note 1, J1): the file takes its whole
    [first, last] span when either the recorded count or the reader's differs from (last - first) / 10 minutes + 1 by
    more than 144 rows. Both counts and the flag are kept in the times families.json records.
    """
    stops, notes = [], []
    for rel, t in sorted(times.items()):
        reader = int(counted[rel])
        diff = abs(int(t["rows"]) - reader)
        t["reader_rows"] = reader
        t["whole_file"] = max(abs(int(t["rows"]) - t["expected_rows"]), abs(reader - t["expected_rows"])) > ROW_TOLERANCE
        t["whole_file_rule"] = WHOLE_FILE_RULE
        if diff > ROW_TOLERANCE:
            stops.append(f"{rel}: {t['source']} gives {t['rows']} rows, the reader counts {counted[rel]}")
        elif diff:
            notes.append(f"{rel}: {t['source']} gives {t['rows']} rows, the reader counts {counted[rel]}")
    return stops, notes


def jena_hits(x_later: list[dict[str, Any]], y_used: list[dict[str, Any]],
              times: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Cross-file Jena rows shared between X's later rows and Y's used rows (one side against the other)."""
    hits = []
    for side, other in (("a", "b"), ("b", "a")):
        xs = [i for i in x_later if jena_side(i["file"]) == side]
        ys = [i for i in y_used if jena_side(i["file"]) == other]
        x_span, y_span = row_set_span(xs, times), row_set_span(ys, times)
        if x_span and y_span and spans_intersect(x_span, y_span):
            hits.append({"x_side": side, "x_span": [t.isoformat(sep=" ") for t in x_span],
                         "y_span": [t.isoformat(sep=" ") for t in y_span], "widened_days": WIDEN.days})
    return hits


def isolation(task: str, fields: dict[str, BlockFields], times: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """X's later rows against every other task's used rows: the intervals compared and every shared row."""
    x = fields[task]
    later = source_intervals(x, "later")
    x_sides = {jena_side(f) for f in x.files} - {""}
    compared, hits = [], []
    for name in sorted(fields):
        if name == task:
            continue
        y = fields[name]
        shares_file = bool(set(x.files) & set(y.files))
        y_sides = {jena_side(f) for f in y.files} - {""}
        jena_pair = any(s != o for s in x_sides for o in y_sides)
        if not (shares_file or jena_pair):
            continue  # no common file and not the Jena pair: no source row can be shared
        used = source_intervals(y, "used")
        common = rows_intersect(later, used) if shares_file else []
        cross = jena_hits(later, used, times) if jena_pair else []
        compared.append({"task": name, "used": used, "common_file": shares_file, "jena_pair": jena_pair,
                         "shares_rows": bool(common or cross)})
        if common or cross:
            hits.append({"task": name, "common_file_rows": common, "jena_time_spans": cross})
    return {"isolated": not hits, "later": later, "compared": compared, "shared": hits}


def later_spans(task_fields: BlockFields, times: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """The later rows' span for the Jena pair, recorded in families.json for make-task's refusal (R8)."""
    later = source_intervals(task_fields, "later")
    out = {}
    for side in ("a", "b"):
        span = row_set_span([i for i in later if jena_side(i["file"]) == side], times)
        if span:
            out[side] = [t.isoformat(sep=" ") for t in span]
    return out or None


def spec_sha256(entry: dict[str, Any]) -> str:
    """SHA-256 of a task's entry in the tasks section, as canonical JSON."""
    return hashlib.sha256(json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def registered_later_hits(fields: BlockFields, families: dict[str, Any]) -> list[dict[str, Any]]:
    """R8: the later segments listed in families.json that a task's used rows would intersect.

    Every family whose later reading is not refused lists its later rows (per-file intervals and, for the
    Jena pair, the later span). A task whose used rows share a row with any of them is refused at make-task.
    Jena-pair times are those families.json recorded (``jena_times``); a Jena file it does not record is refused.
    """
    used = source_intervals(fields, "used")
    jena_used = [i for i in used if jena_side(i["file"])]
    recorded = families.get("jena_times") or {}
    hits = []
    for entry in later_segments(families):
        common = rows_intersect(entry["later"], used)
        cross = []
        if entry.get("jena_later_span") and jena_used:
            missing = sorted({i["file"] for i in jena_used} - set(recorded))
            if missing:
                raise MissingTimestamps(f"families.json records no times for {missing}")
            times = {i["file"]: recorded[i["file"]] for i in jena_used}
            for side, span in entry["jena_later_span"].items():
                other = "b" if side == "a" else "a"
                y = row_set_span([i for i in jena_used if jena_side(i["file"]) == other], times)
                x = (parse_time(span[0]), parse_time(span[1]))
                if y and spans_intersect(x, y):
                    cross.append({"later_span": span, "used_span": [t.isoformat(sep=" ") for t in y]})
        if common or cross:
            hits.append({"family_task": entry["task"], "common_file_rows": common, "jena_time_spans": cross})
    return hits


def later_segments(families: dict[str, Any]) -> list[dict[str, Any]]:
    """The later segments families.json lists (chosen tasks whose later reading is not refused)."""
    out = []
    for group in (families.get("groups") or {}).values():
        chosen = group.get("task")
        segment = group.get("later_segment")
        if chosen and segment and not group.get("later_refused"):
            out.append({"task": chosen, "later": segment["source_rows"], "jena_later_span": segment.get("jena_span")})
    return out


def read_manifest(external_root: str | Path) -> dict[str, Any]:
    return read_external_manifest(Path(external_root))


def needs_fields(task: str, files: dict[str, tuple[str, ...]], candidates: set[str]) -> bool:
    """Whether a task's block fields are needed for isolation (F2): a candidate, or a task that reads a file a
    candidate reads, or holds a Jena-pair file. Others share no source row with any candidate, from their file lists
    alone, and are not read (the ETTh2 and ETTm2 ablation tasks among them)."""
    if task in candidates or any(jena_side(rel) for rel in files[task]):
        return True
    return any(set(files[task]) & set(files[c]) for c in candidates if c != task)
