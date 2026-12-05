"""Readers for the external file formats, and the row-order steps that follow them.

Formats: ``csv`` (one column per channel, one or more files whose rows follow each other), ``tsf``
(Monash: one series per line), ``long_csv`` (one record per time key and series, such as Project Tycho)
and ``parquet`` (list columns, one element per sensor, such as the STSGCN PEMS files). Every reader runs
the deny guard on every name it meets (column names, tsf attributes, the category values of a long file)
before it reads values, chooses at most seven channels with the seeded rule, and returns the chosen
names, their values in the file's row order (float64, NaN where a cell is missing) and notes for the
task manifest. No reader parses a date.

Only numpy and pandas are imported (pyarrow only when a Parquet file is read), so these functions run
without torch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from leaguetst.external import guard

MAX_CHANNELS = 7
CHANNEL_RULE = ("numpy.random.default_rng(channel_seed).choice(pool size, min(7, pool size), replace=False), "
                "sorted to pool order")
LONG_ROW_RULE = ("one row per distinct time key of the filtered records, keys in ascending integer order; "
                 "a channel with no record at a key is missing there")
COVERAGE_RULE = ("a series joins the pool when it has a value at no less than pool_min_coverage of the first "
                 "int(keys * train_frac) time keys; with one row per key and no block cut, those keys can only fall "
                 "in the training split or the dropped leading rows, so no validation or test key is looked at")
FILL_RULES = ("none", "ffill", "zero")


def choose_channels(pool_size: int, seed: int) -> list[int]:
    """Positions in the pool of the chosen channels (CHANNEL_RULE)."""
    if pool_size < 1:
        raise ValueError("the channel pool is empty")
    size = min(MAX_CHANNELS, pool_size)
    return sorted(int(i) for i in np.random.default_rng(seed).choice(pool_size, size=size, replace=False))


def restrict_pool(available: list[str], channel_pool: tuple[str, ...], what: str) -> list[str]:
    """``available`` cut to the names in ``channel_pool`` (all of ``available`` when it is empty)."""
    if not channel_pool:
        return available
    missing = sorted(set(channel_pool) - set(available))
    if missing:
        raise ValueError(f"{what}: channel_pool names {missing} are not channels of the source")
    return [name for name in available if name in channel_pool]


def to_float(frame: pd.DataFrame, what: str) -> np.ndarray:
    try:
        return frame.to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{what}: non-numeric values in the chosen channels ({error})") from error


def csv_header(path: Path, header: bool, encoding: str) -> list[str]:
    """Column names of a CSV (or '0', '1', ... when it has no header row)."""
    frame = pd.read_csv(path, nrows=1, header=0 if header else None, encoding=encoding)
    return [str(c) for c in frame.columns]


def read_wide_csv(paths: list[Path], spec: Any, allow_ett2: bool) -> tuple[list[str], np.ndarray, dict[str, Any]]:
    """Channels of one or more CSV files whose rows follow each other in the listed order.

    The pool is the columns every file holds, in the first file's order, without ``drop_columns``.
    """
    headers = []
    for path in paths:
        header = csv_header(path, spec.header, spec.encoding)
        guard.check_names(header, "column", allow_ett2)
        if len(set(header)) != len(header):
            raise ValueError(f"{path}: duplicate column names")
        absent = [c for c in spec.drop_columns if c not in header]
        if absent:
            raise ValueError(f"{path}: drop_columns {absent} are not columns of the file")
        headers.append(header)
    common = set.intersection(*(set(h) for h in headers))
    available = [name for name in headers[0] if name in common and name not in spec.drop_columns]
    available = restrict_pool(available, spec.channel_pool, str(paths[0]))
    chosen = [available[i] for i in choose_channels(len(available), spec.channel_seed)]
    blocks, rows = [], []
    for path, header in zip(paths, headers):
        positions = [header.index(name) for name in chosen]
        frame = pd.read_csv(path, header=0 if spec.header else None, encoding=spec.encoding, usecols=positions,
                            na_values=list(spec.na_strings) or None)
        frame.columns = [str(c) for c in frame.columns]
        blocks.append(to_float(frame[chosen], str(path)))
        rows.append(len(frame))
    note = {"pool_size": len(available), "files": len(paths), "rows_per_file": rows}
    return chosen, np.concatenate(blocks, axis=0), note


def read_tsf(path: Path, encoding: str) -> tuple[list[str], list[dict[str, str]], list[np.ndarray]]:
    """Attributes, per-series attribute values and values of a Monash .tsf file ('?' becomes NaN)."""
    attributes: list[str] = []
    series_attrs: list[dict[str, str]] = []
    series_values: list[np.ndarray] = []
    in_data = False
    with open(path, encoding=encoding) as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if not in_data:
                low = line.lower()
                if low.startswith("@attribute"):
                    attributes.append(line.split()[1])
                elif low.startswith("@data"):
                    in_data = True
                continue
            parts = line.split(":")
            if len(parts) != len(attributes) + 1:
                raise ValueError(f"{path}: a series line has {len(parts) - 1} attributes, the header {len(attributes)}")
            series_attrs.append(dict(zip(attributes, parts[:-1])))
            series_values.append(np.array([np.nan if v.strip() == "?" else float(v) for v in parts[-1].split(",")]))
    if not in_data or not series_values:
        raise ValueError(f"{path}: no @data section or no series")
    return attributes, series_attrs, series_values


def tsf_channel_name(attrs: dict[str, str]) -> str:
    """'T1' or 'T1 (NSW)': the series name and its other non-time attributes."""
    others = [v for k, v in attrs.items() if k not in ("series_name", "start_timestamp")]
    name = attrs.get("series_name", "series")
    return f"{name} ({', '.join(others)})" if others else name


def read_tsf_channels(path: Path, spec: Any, allow_ett2: bool) -> tuple[list[str], np.ndarray, dict[str, Any]]:
    """Channels of a .tsf file. The chosen series must share one start and are cut to the shortest."""
    attributes, series_attrs, series_values = read_tsf(path, spec.encoding)
    guard.check_names(attributes, "tsf attribute", allow_ett2)
    for attrs in series_attrs:
        guard.check_names([v for k, v in attrs.items() if k != "start_timestamp"], "tsf series attribute", allow_ett2)
    all_names = [tsf_channel_name(a) for a in series_attrs]
    if len(set(all_names)) != len(all_names):
        raise ValueError(f"{path}: two series share a name")
    available = restrict_pool(all_names, spec.channel_pool, str(path))
    chosen = [all_names.index(available[i]) for i in choose_channels(len(available), spec.channel_seed)]
    starts = {series_attrs[i].get("start_timestamp") for i in chosen}
    if len(starts) > 1:
        raise ValueError(f"{path}: the chosen series start at different times; aligning them would need dates")
    lengths = [len(series_values[i]) for i in chosen]
    rows = min(lengths)
    note = {"pool_size": len(available), "series_lengths": lengths, "truncated_to": rows}
    return [all_names[i] for i in chosen], np.stack([series_values[i][:rows] for i in chosen], axis=1), note


def read_long_csv(
    path: Path, spec: Any, allow_ett2: bool, train_frac: float = 1.0,
) -> tuple[list[str], np.ndarray, dict[str, Any]]:
    """Channels of a long-format CSV: one record per (time key, series), pivoted to rows by channels.

    Records are first cut to ``filters`` (column, value). The time key must hold integers whose order is
    the time order (Tycho's yyyyww epi week); it orders rows and is never turned into a feature. Every
    distinct value of the series column and of each filter column, in the whole file, passes the guard.
    With ``spec.pool_min_coverage`` > 0 a series joins the pool only when it has a value at that share of
    the first ``train_frac`` of the time keys (COVERAGE_RULE); later keys are not looked at.
    """
    header = csv_header(path, True, spec.encoding)
    guard.check_names(header, "column", allow_ett2)
    filters = dict(spec.filters)
    needed = [spec.time_column, spec.series_column, spec.value_column, *filters]
    absent = [c for c in needed if c not in header]
    if absent:
        raise ValueError(f"{path}: columns {absent} are not in the file")
    categories = [spec.series_column, *filters]
    frame = pd.read_csv(path, usecols=list(dict.fromkeys(needed)), encoding=spec.encoding,
                        dtype={c: str for c in categories}, na_values=list(spec.na_strings) or None)
    for column in categories:
        guard.check_names(sorted(frame[column].dropna().unique()), f"value of column {column}", allow_ett2)
    guard.check_names(filters.values(), "filter value", allow_ett2)
    for column, value in filters.items():
        frame = frame[frame[column] == value]
    if frame.empty:
        raise ValueError(f"{path}: no records match the filters {filters}")
    if not pd.api.types.is_integer_dtype(frame[spec.time_column]):
        raise ValueError(f"{path}: time column {spec.time_column} must hold integers (an ordered key such as yyyyww)")
    if frame[spec.series_column].isna().any():
        raise ValueError(f"{path}: records without a {spec.series_column}")
    available = restrict_pool(sorted(frame[spec.series_column].unique()), spec.channel_pool, str(path))
    keys = np.sort(frame[spec.time_column].unique())
    coverage_note: dict[str, Any] = {}
    if spec.pool_min_coverage > 0:
        early = keys[: int(len(keys) * train_frac)]
        present = frame[frame[spec.time_column].isin(early) & frame[spec.value_column].notna()]
        share = present.groupby(spec.series_column)[spec.time_column].nunique() / max(1, len(early))
        before = len(available)
        available = [name for name in available if share.get(name, 0.0) >= spec.pool_min_coverage]
        coverage_note = {"pool_min_coverage": spec.pool_min_coverage, "coverage_keys": int(len(early)),
                         "pool_before_coverage": before, "coverage_rule": COVERAGE_RULE}
    chosen = [available[i] for i in choose_channels(len(available), spec.channel_seed)]
    picked = frame[frame[spec.series_column].isin(chosen)]
    if picked.duplicated([spec.time_column, spec.series_column]).any():
        raise ValueError(f"{path}: more than one record for a time key and series")
    table = picked.pivot(index=spec.time_column, columns=spec.series_column, values=spec.value_column)
    values = to_float(table.reindex(index=keys, columns=chosen), str(path))
    note = {"pool_size": len(available), "records": int(len(frame)), "time_keys": int(len(keys)),
            "filters": filters, "row_rule": LONG_ROW_RULE, **coverage_note}
    return chosen, values, note


def read_parquet_lists(path: Path, spec: Any, allow_ett2: bool) -> tuple[list[str], np.ndarray, dict[str, Any]]:
    """Channels of a Parquet file whose columns are numbers or equal-width lists of numbers.

    A list column ``flow`` of width N gives channels ``flow[0]`` .. ``flow[N-1]``; columns in
    ``drop_columns`` (a time-step index, say) are not read.
    """
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as error:
        raise ValueError("reading Parquet needs pyarrow (requirements-ablations.txt pins pyarrow==26.0.1)") from error
    schema = pq.read_schema(path)
    guard.check_names(schema.names, "column", allow_ett2)
    absent = [c for c in spec.drop_columns if c not in schema.names]
    if absent:
        raise ValueError(f"{path}: drop_columns {absent} are not columns of the file")
    kept = [name for name in schema.names if name not in spec.drop_columns]
    table = pq.read_table(path, columns=kept)
    matrices, names, widths = [], [], {}
    for name in kept:
        column = table.column(name).combine_chunks()
        if pa.types.is_list(column.type) or pa.types.is_large_list(column.type) or pa.types.is_fixed_size_list(column.type):
            if column.null_count or len(column) == 0:
                raise ValueError(f"{path}: column {name} has missing lists or no rows")
            if pa.types.is_fixed_size_list(column.type):
                width = int(column.type.list_size)
            else:
                lengths = np.asarray(column.value_lengths())
                if (lengths != lengths[0]).any():
                    raise ValueError(f"{path}: the lists of column {name} differ in length")
                width = int(lengths[0])
            flat = column.flatten().to_numpy(zero_copy_only=False).astype(np.float64)
            matrices.append(flat.reshape(len(column), width))
            names += [f"{name}[{i}]" for i in range(width)]
            widths[name] = width
        elif pa.types.is_integer(column.type) or pa.types.is_floating(column.type):
            matrices.append(column.to_numpy(zero_copy_only=False).astype(np.float64)[:, None])
            names.append(name)
            widths[name] = 1
        else:
            raise ValueError(f"{path}: column {name} is neither numeric nor a list of numbers")
    guard.check_names(names, "channel", allow_ett2)
    values = np.concatenate(matrices, axis=1)
    available = restrict_pool(names, spec.channel_pool, str(path))
    chosen = [names.index(available[i]) for i in choose_channels(len(available), spec.channel_seed)]
    note = {"pool_size": len(available), "column_widths": widths}
    return [names[i] for i in chosen], values[:, chosen], note


READERS = {"csv": read_wide_csv, "tsf": read_tsf_channels, "long_csv": read_long_csv, "parquet": read_parquet_lists}


def read_channels(
    paths: list[Path], spec: Any, allow_ett2: bool, train_frac: float = 1.0,
) -> tuple[list[str], np.ndarray, dict[str, Any]]:
    """Dispatch on ``spec.format``; only csv takes more than one file."""
    if spec.format == "csv":
        return read_wide_csv(paths, spec, allow_ett2)
    if len(paths) != 1:
        raise ValueError(f"format {spec.format} reads one file")
    if spec.format == "long_csv":
        return read_long_csv(paths[0], spec, allow_ett2, train_frac)
    return READERS[spec.format](paths[0], spec, allow_ett2)


def mark_missing(values: np.ndarray, sentinels: tuple[float, ...]) -> np.ndarray:
    """A copy of ``values`` with every sentinel cell (such as Jena's -9999) set to NaN."""
    values = np.array(values, dtype=np.float64)
    if sentinels:
        values[np.isin(values, np.asarray(sentinels, dtype=np.float64))] = np.nan
    return values


def aggregate(values: np.ndarray, rows: int) -> np.ndarray:
    """Means of consecutive groups of ``rows`` rows over their present cells; an incomplete last group is dropped.

    A group with no present cell in a channel is missing (NaN) there.
    """
    if rows == 1:
        return values
    n = len(values) // rows
    groups = values[: n * rows].reshape(n, rows, values.shape[1])
    present = ~np.isnan(groups)
    counts = present.sum(axis=1)
    sums = np.where(present, groups, 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts > 0, sums / counts, np.nan)


def leading_missing_rows(values: np.ndarray) -> int:
    """Rows before every channel has had a present value (all rows when a channel never has one)."""
    present = ~np.isnan(values)
    if not present.any(axis=0).all():
        return len(values)
    return int(present.argmax(axis=0).max())


def forward_fill(values: np.ndarray) -> np.ndarray:
    """Each missing cell takes the channel's last earlier present value; leading gaps stay missing."""
    present = ~np.isnan(values)
    index = np.where(present, np.arange(len(values))[:, None], 0)
    np.maximum.accumulate(index, axis=0, out=index)
    return values[index, np.arange(values.shape[1])[None, :]]


def longest_runs(missing: np.ndarray) -> list[int]:
    """Longest run of consecutive missing rows in each channel."""
    out = []
    for column in missing.T:
        best = run = 0
        for flag in column:
            run = run + 1 if flag else 0
            best = max(best, run)
        out.append(int(best))
    return out
