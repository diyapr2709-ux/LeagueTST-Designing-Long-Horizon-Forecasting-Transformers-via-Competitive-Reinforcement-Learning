"""Attempt 4's training data and its training bundle (A42.5; A42.23 CG15 to CG18 and CG29).

Every stage writes outside the repository, by default into /Users/diyap/leaguetst_external/tables/v2/ (v1 of 8 Dec
and its 2,000 early teacher episodes are set aside, ISSUES 8 Dec, and never read):

    tier-a    CG15. Tier A tables through tables.from_records by A42.5's converter rule (numeric fields with more than
              4 values binned at quartiles of the configuration values, a score to maximise flipped, the records of
              one cell kept as its draws; a table is kept with at least 100 cells), each through the full held-out
              guard (HeldOutGuard with the committed fingerprints) before it is written:
              * HPO-B v3: meta-train tables go to the pool, meta-validation tables to V. The split files list every
                (search space, task); the converter refuses a pair its side's file does not list and any meta-test
                pair, and never converts the meta-test file (its keys only are read, for the refusal and A43's
                count). Every HPO-B table carries metric_split "unstated", admitted by A42.5's HPO-B-only flag
                (guard.ProvenanceAllowlist.unstated_sources). --hpob-rule tasks also refuses a meta-train or
                meta-validation table whose task id is a meta-test task in another space (not A42.5's rule).
              * LCBench data_2k_lw, only once A41's items 1 to 3 are committed (lcbench_gate): read through
                leaguetst.lcbench (every key containing "test" dropped at parse), validation cross-entropy at epoch
                50 as the value, epochs 1 to 50 as the curve, charged 50 epochs.
              * PD1: best validation error rate, with the validation error-rate curve when every trial has one;
                test keys dropped at parse.
              * NAS-Bench-201, icml-deepar, FCNet and XGBoost: refused (test or unstated metric, no flag), never
                opened.
    tier-c    CG17. XT's training-side Tier C tables (seed 2021, subset s296) from the external ledger's XT rows and
              each task's manifest: the committed split is checked by its digest, a task off the training side is
              refused, RQ3X rows and paths are refused (A40 R8), and each table carries its task's content check.
    teachers  CG18. leaguetst.rl4.teachers on the training side (pool and Tier B), with the full guard. Runs only
              with --a42-commit naming a commit in this checkout (A42's opening paragraph); nobody runs it before.
    bundle    the training bundle: pool and V table files, pool.json, v.json, tier_b.json, the Tier C source
              digests, the external MANIFEST, the teacher rows when given; then guard.build_bundle_record (CG29) and
              guard.write_bundle_files_manifest (to --bundle-manifest, default the committed path).

No GPU, network or API; nothing per table is printed (A40, Order), only counts. The script never opens data/,
results/final/ or results/revalidation/; the guard's pinned fingerprint file is its only contact with ETTh1 or ILI.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from leaguetst.external.rq3x_guard import refuse_rq3x_path, refuse_rq3x_rows  # noqa: E402
from leaguetst.rl4 import guard as G  # noqa: E402
from leaguetst.rl4 import tables as T  # noqa: E402
from leaguetst.rl4.freeze import write_hidden  # noqa: E402
from leaguetst.rl4.tablefile import dumps, load_table, plain, table_bytes  # noqa: E402

EXTERNAL_ROOT = Path("/Users/diyap/leaguetst_external")
DEFAULT_OUT = EXTERNAL_ROOT / "tables" / "v2"
BINS = 4
MIN_CELLS = 100

HPOB_DIR = "raw/lookup/hpob/hpob-data"
HPOB_FILES = {"pool": f"{HPOB_DIR}/meta-train-dataset.json", "v": f"{HPOB_DIR}/meta-validation-dataset.json",
              "test": f"{HPOB_DIR}/meta-test-dataset.json"}
HPOB_RULES = ("pairs", "tasks")
LCBENCH_FILE = "raw/lookup/lcbench_lw/data_2k_lw.json"
LCBENCH_EPOCHS = 50
A41_ITEMS = ("configs/rq2lcb.json", "results/rq2lcb/alignment.json", "leaguetst/lcbench/parse.py",
             "leaguetst/lcbench/stream.py", "scripts/rq2lcb_convert.py", "results/verify/RQ2LCB/code_verify.md")
"""A41's 'Committed before the first value' items 1 to 3 (amendment and config, alignment, code with its verifier)."""
PD1_FILES = tuple(f"raw/lookup/pd1/pd1/pd1_{kind}_results.jsonl.gz"
                  for kind in ("matched_phase0", "matched_phase1", "unmatched_phase0", "unmatched_phase1"))
PD1_FIELDS = {"lr_initial": "hps.lr_hparams.initial_value", "momentum": "hps.opt_hparams.momentum",
              "decay_power": "hps.lr_hparams.power", "decay_steps_factor": "hps.lr_hparams.decay_steps_factor"}
REFUSED_FAMILIES = {
    "nb201": "the NAS-Bench-201 CSV export holds test accuracy only (A42.5: refused, no flag)",
    "deepar": "icml-deepar holds GluonTS test-set scores only (A42.5: refused, no flag)",
    "fcnet": "FCNet's metric split is unstated (A42.5: refused, no flag)",
    "xgboost": "the XGBoost tables' metric split is unstated (A42.5: refused, no flag)"}

TIER_C_SPLIT_SHA256 = "4f6adb0ae9a15b9be438a8eb0e401244c434ea3869630f01b234f39219932d86"
"""The committed split's digest, pinned by the committed XT_PILOT spec (results/external/specs/XT_PILOT_s2021.json)."""
TIER_C_SEED, TIER_C_CONFIGS = 2021, 296
V_SURROGATE_SEEDS = tuple(range(2_000_000_000, 2_000_000_100))
V_SEARCH_SEEDS = (900, 901, 902, 903)


def sha256_file(path: str | Path) -> str:
    return T.file_sha256(path)


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)


def git_label() -> str:
    head = git("rev-parse", "HEAD").stdout.strip()
    dirty = git("status", "--porcelain", "--", "scripts/rl4_build_tables.py", "leaguetst/rl4").stdout.strip()
    return f"{head}-dirty" if dirty else head


# HPO-B (CG15).

def object_keys(path: str | Path) -> dict[str, list[str]]:
    """A HPO-B file's (search space -> task ids), read from the object keys at depths 1 and 2 only; X and y are
    never decoded."""
    text = Path(path).read_text()
    depth, space, out = 0, None, {}
    for m in re.finditer(r'"([^"]*)"\s*:\s*\{|\{|\}', text):
        if m.group(0) == "}":
            depth -= 1
            continue
        depth += 1
        if m.group(1) is not None:
            if depth == 2:
                space = m.group(1)
                out.setdefault(space, [])
            elif depth == 3:
                out[space].append(m.group(1))
    return {s: sorted(ds, key=lambda x: (len(x), x)) for s, ds in sorted(out.items(), key=lambda kv: (len(kv[0]), kv[0]))}


def hpob_refusal(space: str, task: str, side: str, lists: Mapping[str, Mapping[str, Sequence[str]]],
                 rule: str = "pairs") -> str | None:
    """Why the converter refuses a HPO-B (search space, task) for a side ("pool" for meta-train, "v" for
    meta-validation): its side's split file does not list it, the meta-test lists it, or (rule "tasks") its task id
    is a meta-test task in another space."""
    if rule not in HPOB_RULES:
        raise ValueError(f"unknown HPO-B rule {rule!r}")
    if side not in ("pool", "v"):
        return f"HPO-B side {side!r} never becomes a training or V table (meta-test is RQ1-T's)"
    if str(task) not in {str(t) for t in lists[side].get(str(space), ())}:
        return f"HPO-B {space}/{task} is not listed in the {side} split file"
    if str(task) in {str(t) for t in lists["test"].get(str(space), ())}:
        return f"HPO-B {space}/{task} is a meta-test pair (RQ1-T's)"
    if rule == "tasks" and str(task) in {str(t) for ts in lists["test"].values() for t in ts}:
        return f"HPO-B task {task} is a meta-test task in another search space (rule 'tasks')"
    return None


def hpob_table(space: str, task: str, X: np.ndarray, y: np.ndarray, side: str,
               lists: Mapping[str, Mapping[str, Sequence[str]]], source: Mapping[str, str], rule: str = "pairs") -> T.Table:
    """One HPO-B v3 table by the converter rule: accuracy maximised (flipped), metric split unstated."""
    reason = hpob_refusal(space, task, side, lists, rule)
    if reason:
        raise G.HeldOutTableError(reason)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    if X.ndim != 2 or len(X) != len(y) or not np.all(np.isfinite(X)):
        raise ValueError(f"HPO-B {space}/{task}: X is not a finite matrix with one row per y")
    fields = [f"x{j}" for j in range(X.shape[1]) if len(np.unique(X[:, j])) > 1]
    records = [{**{f: float(X[i, int(f[1:])]) for f in fields}, "accuracy": float(y[i])} for i in range(len(y))]
    table = T.from_records(records, fields, "accuracy", table_id=f"hpob-{space}-{task}", dataset=f"openml-task-{task}",
                           source=source["path"], source_sha256=source["sha256"],
                           metric="accuracy (OpenML runs; flipped so lower is better)", metric_split="unstated",
                           minimise=False, bins=BINS, description=f"HPO-B v3 search space {space} on OpenML task {task}")
    table.params.update({"hpob_space": str(space), "hpob_task": str(task), "side": side, "pool_source": "hpob",
                         "constant_fields_dropped": X.shape[1] - len(fields)})
    return table


def _xy_hook(pairs: list[tuple[str, Any]]) -> Any:
    keys = {k for k, _ in pairs}
    if keys == {"X", "y"}:
        d = dict(pairs)
        return np.asarray(d["X"], dtype=float), np.asarray(d["y"], dtype=float).reshape(-1)
    return dict(pairs)


def read_hpob(root: Path, shas: set[str], rule: str = "pairs") -> tuple[list[tuple[T.Table | None, dict, str | None]],
                                                                         dict]:
    """Every listed meta-train and meta-validation pair as (table or None, row, the "tasks" rule's refusal or None),
    and the split lists. Tables are converted under A42.5's "pairs" rule; the stricter "tasks" rule is applied after
    the size rule (keep_or_refuse), so the overlap counts are the same under both rules."""
    sources = {side: source(root, rel, shas) for side, rel in HPOB_FILES.items()}
    lists = {side: object_keys(root / rel) for side, rel in HPOB_FILES.items()}
    test_tasks = {t for ts in lists["test"].values() for t in ts}
    out = []
    for side in ("pool", "v"):
        with open(root / HPOB_FILES[side]) as handle:
            data = json.load(handle, object_pairs_hook=_xy_hook)
        for space in sorted(data, key=lambda s: (len(s), s)):
            for task in sorted(data[space], key=lambda d: (len(d), d)):
                row = {"id": f"hpob-{space}-{task}", "family": "hpob", "side": side, "task": f"{space}/{task}",
                       "hpob_space": str(space), "hpob_task": str(task), "meta_test_task": str(task) in test_tasks}
                strict = hpob_refusal(space, task, side, lists, rule) if rule == "tasks" else None
                try:
                    X, y = data[space][task]
                    out.append((hpob_table(space, task, X, y, side, lists, sources[side], "pairs"), row, strict))
                except (G.HeldOutTableError, ValueError) as error:
                    out.append((None, {**row, "status": "refused", "reason": str(error), "passes": False}, None))
    summary = {"rule": rule, "files": {side: s for side, s in sources.items()},
               "pairs": {side: sum(len(v) for v in lists[side].values()) for side in lists}, "lists": lists}
    return out, summary


def hpob_overlap(rows: Sequence[Mapping[str, Any]], lists: Mapping[str, Mapping[str, Sequence[str]]],
                 rule: str) -> dict:
    """The critic's note item 1, from ids only and after the size rule: the pool and V tables whose OpenML task is a
    meta-test task in another search space, the meta-test pairs and meta-test tasks with at least one such pool table
    ([m] in A43.7's sentence is meta_test_pairs_with_a_pool_table), and the HPO-B rule used."""
    passing = [r for r in rows if r.get("family") == "hpob" and r.get("passes") and r.get("meta_test_task")]
    pool_tasks = {r["hpob_task"] for r in passing if r["side"] == "pool"}
    test_pairs = [(s, t) for s, ts in lists["test"].items() for t in ts]
    return {"rule": rule, "pool_tables_on_meta_test_tasks": sum(r["side"] == "pool" for r in passing),
            "v_tables_on_meta_test_tasks": sum(r["side"] == "v" for r in passing),
            "meta_test_pairs": len(test_pairs),
            "meta_test_pairs_with_a_pool_table": sum(t in pool_tasks for _, t in test_pairs),
            "meta_test_tasks_with_a_pool_table": len(pool_tasks & {t for _, t in test_pairs})}


def a43_m(manifest_path: str | Path) -> int:
    """[m] of A43.7's HPO-B sentence: meta-test pairs on a task that appears in training under another search space,
    read from the tier-a manifest."""
    return int(json.loads(Path(manifest_path).read_text())["tier_a"]["hpob_overlap"]["meta_test_pairs_with_a_pool_table"])


# LCBench (CG15).

def lcbench_gate() -> dict:
    """LCBench is read only once A41's items 1 to 3 are committed: every item tracked in this checkout, unchanged."""
    missing = [p for p in A41_ITEMS if git("ls-files", "--error-unmatch", p).returncode != 0]
    changed = git("status", "--porcelain", "--", *A41_ITEMS).stdout.strip()
    return {"items": list(A41_ITEMS), "passed": not missing and not changed, "missing": missing,
            "changed": bool(changed)}


def lcbench_tables(path: str | Path, tasks: Sequence[str], names: Sequence[str],
                   source_sha256: str, rel: str = LCBENCH_FILE) -> list[T.Table]:
    """One table per task: the seven hyperparameters, validation cross-entropy at epoch 50 as the value and epochs
    1 to 50 as the curve, charged 50 epochs; test keys never leave the parser (leaguetst.lcbench.stream)."""
    from leaguetst.lcbench.parse import read_lw
    from leaguetst.lcbench.stream import iter_configs

    pinned: dict[str, str] = {}
    with open(path, encoding="utf-8") as handle:
        lw = read_lw(iter_configs(handle), list(tasks), list(names), pinned, values=True)
    out = []
    for task in tasks:
        t = lw[task]
        order = np.argsort(t.ids, kind="stable")
        records = [{**dict(zip(names, t.hp[i])), "val_ce_epoch50": t.val[i][LCBENCH_EPOCHS - 1],
                    "curve": t.val[i][:LCBENCH_EPOCHS], "cost": LCBENCH_EPOCHS} for i in order]
        table = T.from_records(records, list(names), "val_ce_epoch50", table_id=f"lcb-{task}", dataset=f"lcbench-{task}",
                               source=rel, source_sha256=source_sha256,
                               metric="validation cross-entropy at epoch 50 (LCBench data_2k_lw)",
                               metric_split="validation", bins=BINS, cost_key="cost", curve_key="curve",
                               full_run_epochs=LCBENCH_EPOCHS, description=f"LCBench data_2k_lw task {task}")
        table.params.update({"pool_source": "lcbench", "side": "pool", "task": task})
        out.append(table)
    return out


# PD1 (CG15).

def _no_test(pairs: list[tuple[str, Any]]) -> dict:
    return {k: v for k, v in pairs if "test" not in k.lower()}


def pd1_tables(root: Path, shas: set[str]) -> tuple[list[T.Table], int]:
    """One table per (dataset, model, batch size), the four files combined: best validation error rate, with the
    validation error-rate curve when every trial of the table has one; trials missing a hyperparameter dropped."""
    sources = [source(root, rel, shas) for rel in PD1_FILES]
    by_task: dict[tuple, list[dict]] = {}
    dropped = 0
    for src in sources:
        with gzip.open(root / src["path"], "rt") as handle:
            for line in handle:
                r = json.loads(line, object_pairs_hook=_no_test)
                hp = {name: r.get(col) for name, col in PD1_FIELDS.items()}
                if any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) for v in hp.values()):
                    dropped += 1
                    continue
                best = r.get("best_valid/error_rate")
                curve = r.get("valid/error_rate")
                by_task.setdefault((str(r["dataset"]), str(r["model"]), int(r["hps.batch_size"])), []).append(
                    {**hp, "error": float(best) if isinstance(best, (int, float)) else math.nan,
                     "curve": [float(v) if v is not None else math.nan for v in curve] if isinstance(curve, list) else None,
                     "trial": str(r.get("trial_dir", ""))})
    prov = sources[-1]
    out = []
    for key in sorted(by_task):
        dataset, model, batch = key
        rows = sorted(by_task[key], key=lambda r: r["trial"])
        curves = all(r["curve"] for r in rows)
        table = T.from_records(rows, list(PD1_FIELDS), "error", table_id=f"pd1-{dataset}-{model}-{batch}",
                               dataset=f"pd1-{dataset}-{model}-{batch}",
                               source=" + ".join(s["path"] for s in sources), source_sha256=prov["sha256"],
                               metric="best validation error rate (best_valid/error_rate)",
                               metric_split="validation", bins=BINS, curve_key="curve" if curves else None,
                               description=f"PD1 {dataset} {model} batch {batch}: validation error rate")
        table.params.update({"pool_source": "pd1", "side": "pool", "task": f"{dataset}|{model}|{batch}",
                             "pd1_sources": [dict(s) for s in sources]})
        out.append(table)
    return out, dropped


def source(root: Path, rel: str, shas: set[str]) -> dict[str, str]:
    sha = sha256_file(root / rel)
    if sha not in shas:
        raise SystemExit(f"{rel}: sha256 {sha[:12]} is not in the external MANIFEST.json")
    return {"path": rel, "sha256": sha}


# Checking and writing one table.

def full_guard(external_manifest: Path, extra_sources: Iterable[str] = ()) -> G.HeldOutGuard:
    """HeldOutGuard with the committed fingerprints; registered sources from the external MANIFEST (HPO-B's
    unstated-metric allowance and its meta-test refusal included) plus the given Tier C source digests."""
    allow = G.ProvenanceAllowlist.from_manifest(external_manifest)
    allow = replace(allow, sources=allow.sources | frozenset(extra_sources), held_out_tasks=frozenset(held_out_tasks()))
    return G.HeldOutGuard.default(allow)


def keep_or_refuse(table: T.Table, guard: G.HeldOutGuard, out: Path, folder: str, also_refuse: str | None = None,
                   extra: Mapping[str, Any] | None = None) -> dict:
    """The table's manifest row: refused by the guard, dropped under 100 cells, refused by ``also_refuse`` (the
    "tasks" rule, after the size rule; "passes" stays true for the counts), or kept and written."""
    row = {**dict(extra or {}), "id": table.table_id, "family": table.params.get("pool_source"),
           "side": table.params.get("side"),
           "cells": len(table.space), "fields": len(table.space.fields), "records": table.params.get("records"),
           "draws_max": table.params.get("draws_max"), "has_curves": table.has_curves,
           "metric_split": table.provenance.metric_split, "source": table.provenance.source}
    reason = guard.reason(table)
    if reason:
        return {**row, "status": "refused", "reason": reason, "passes": False}
    if len(table.space) < MIN_CELLS:
        return {**row, "status": "dropped", "reason": f"{len(table.space)} cells, under {MIN_CELLS} (A42.5)",
                "passes": False}
    if also_refuse:
        return {**row, "status": "refused", "reason": also_refuse, "passes": True}
    data = table_bytes(table)
    path = out / folder / f"{re.sub(r'[^A-Za-z0-9._-]+', '_', table.table_id)}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {**row, "status": "kept", "passes": True, "file": str(path.relative_to(out)),
            "content_digest": table.content_digest(), "file_sha256": hashlib.sha256(data).hexdigest()}


def write_manifest(out: Path, section: str, body: Any) -> dict:
    path = out / "MANIFEST.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    manifest[section] = plain(body)
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        cell = out.setdefault(f"{r.get('family')}:{r.get('side')}", {})
        cell[r["status"]] = cell.get(r["status"], 0) + 1
    return out


def stage_tier_a(args: argparse.Namespace) -> dict:
    root, out = Path(args.external), Path(args.out)
    ext_manifest = root / "MANIFEST.json"
    listed = G.ProvenanceAllowlist.from_manifest(ext_manifest)
    shas = set(listed.sources | listed.refused_sources)  # file identity; the meta-test file's keys only are read
    guard = full_guard(ext_manifest)
    rows, notes, overlap = [], {}, None
    families = args.families or ["hpob", "lcbench", "pd1", *REFUSED_FAMILIES]
    for family in families:
        if family in REFUSED_FAMILIES:
            rows.append({"id": f"{family}:*", "family": family, "side": None, "status": "refused",
                         "reason": REFUSED_FAMILIES[family], "opened": False})
        elif family == "hpob":
            built, hpob = read_hpob(root, shas, args.hpob_rule)
            hpob_rows = [keep_or_refuse(t, guard, out, "tier_a/hpob", strict, r) if t is not None else r
                         for t, r, strict in built]
            rows += hpob_rows
            notes["hpob"] = {k: v for k, v in hpob.items() if k != "lists"}
            overlap = hpob_overlap(hpob_rows, hpob["lists"], args.hpob_rule)
        elif family == "lcbench":
            gate = lcbench_gate()
            notes["lcbench"] = gate
            if not gate["passed"]:
                rows.append({"id": "lcbench:*", "family": "lcbench", "side": None, "status": "deferred",
                             "reason": "A41's items 1 to 3 are not all committed in this checkout"})
                continue
            src = source(root, LCBENCH_FILE, shas)
            names = args.lcbench_names or _lcbench_config()["hyperparameters"]["names"]
            tasks = args.lcbench_tasks or _lcbench_tasks()
            rows += [keep_or_refuse(t, guard, out, "tier_a/lcbench")
                     for t in lcbench_tables(root / LCBENCH_FILE, tasks, names, src["sha256"])]
        elif family == "pd1":
            tables, notes["pd1_dropped_trials"] = pd1_tables(root, shas)
            rows += [keep_or_refuse(t, guard, out, "tier_a/pd1") for t in tables]
    body = {"git": git_label(), "rules": {"bins": BINS, "min_cells": MIN_CELLS, "hpob_rule": args.hpob_rule},
            "external_manifest_sha256": sha256_file(ext_manifest), "fingerprints_sha256": guard.fingerprints_sha256,
            "notes": notes, "tables": sorted(rows, key=lambda r: (str(r["family"]), r["id"])), "counts": counts(rows),
            "hpob_overlap": overlap}
    write_manifest(out, "tier_a", body)
    print(json.dumps({"tier_a": body["counts"]}, sort_keys=True))
    return body


def _lcbench_config() -> dict:
    from leaguetst.lcbench.schema import load_config

    return load_config()


def _lcbench_tasks() -> list[str]:
    from leaguetst.lcbench.schema import manifest_tasks

    return manifest_tasks(_lcbench_config())


# Tier C (CG17).

def check_split(split: Mapping[str, Any], pinned: str = TIER_C_SPLIT_SHA256) -> None:
    from leaguetst.external.split import split_digest

    if split_digest(dict(split)) != pinned:
        raise G.HeldOutTableError("the split's digest is not the one the committed XT_PILOT spec pins")


def tier_c_table(task: str, rows: Sequence[Mapping[str, Any]], task_manifest: Mapping[str, Any],
                 split: Mapping[str, Any], source_path: str, pinned: str = TIER_C_SPLIT_SHA256) -> T.Table:
    """One training-side Tier C table: the split checked by its digest, the task on the training side, XT's seed-2021
    s296 rows only (RQ3X rows and paths refused, A40 R8), and the task manifest's content check (below 0.98)."""
    from leaguetst.external.split import side_of

    check_split(split, pinned)
    side = side_of(dict(split), task)
    if side != "train":
        raise G.HeldOutTableError(f"task {task} is on the {side} side of the committed split; never training data")
    rows = refuse_rq3x_rows(list(rows), "rl4 Tier C builder")
    refuse_rq3x_path(source_path, "rl4 Tier C builder")
    rows = [r for r in rows if r.get("item") == "XT" and int(r.get("seed", -1)) == TIER_C_SEED and r.get("dataset") == task]
    if len({r["config_id"] for r in rows}) != TIER_C_CONFIGS:
        raise G.HeldOutTableError(f"task {task}: {len({r['config_id'] for r in rows})} XT seed-{TIER_C_SEED} configs, "
                                  f"not s296's {TIER_C_CONFIGS}")
    check = dict(task_manifest.get("content_check") or {})
    worst = float((check.get("worst") or {}).get("r", math.nan))
    if not worst < 0.98:
        raise G.HeldOutTableError(f"task {task}: its manifest's content-check maximum {worst} is not below 0.98")
    digest = hashlib.sha256(dumps(sorted(rows, key=lambda r: (r["config_id"], r["seed"]))).encode()).hexdigest()
    table = T.from_patchtst_records(rows, table_id=f"tierc-{task}", dataset=task, source=f"{source_path}#XT/{task}",
                                    source_sha256=digest, tier="C",
                                    series_check={"passed": True, "checker": G.EXTERNAL_CONTENT_CHECK,
                                                  "threshold": 0.98, "max_r": worst},
                                    description=f"XT Tier C table {task} (seed {TIER_C_SEED}, s296)")
    table.params.update({"pool_source": "tier_c", "side": "pool", "task": task})
    return table


def stage_tier_c(args: argparse.Namespace) -> dict:
    out = Path(args.out)
    cfg = json.loads((ROOT / "configs" / "external_tasks.json").read_text())
    split = cfg["split"]
    ledger = Path(args.tier_c_ledger)
    rows = [json.loads(line) for line in ledger.read_text().splitlines() if line.strip()]
    tasks_root = Path(args.tier_c_tasks)
    sources, out_rows = [], []
    guard = full_guard(Path(args.external) / "MANIFEST.json")
    for task in sorted({r.get("dataset") for r in rows if r.get("item") == "XT"}):
        manifest = json.loads((tasks_root / task / "manifest.json").read_text())
        try:
            table = tier_c_table(task, rows, manifest, split, str(ledger))
        except G.HeldOutTableError as error:
            out_rows.append({"id": f"tierc-{task}", "family": "tier_c", "side": None, "status": "refused",
                             "reason": str(error)})
            continue
        sources.append(table.provenance.source_sha256)
        guard.allowlist = replace(guard.allowlist, sources=guard.allowlist.sources | {table.provenance.source_sha256})
        out_rows.append(keep_or_refuse(table, guard, out, "tier_c"))
    body = {"git": git_label(), "split_sha256": TIER_C_SPLIT_SHA256, "tables": out_rows, "sources": sorted(sources),
            "counts": counts(out_rows)}
    write_manifest(out, "tier_c", body)
    print(json.dumps({"tier_c": body["counts"]}, sort_keys=True))
    return body


# Teachers (CG18).

def a42_commit_problem(commit: str | None) -> str | None:
    """Why ``commit`` is not A42's registration: it must be a commit, an ancestor of HEAD, and add A42's heading to
    docs/PLAN.md (A42's opening paragraph lets the teacher episodes run only between its two commits)."""
    if not commit or git("cat-file", "-e", f"{commit}^{{commit}}").returncode != 0:
        return "--a42-commit names no commit in this checkout"
    if git("merge-base", "--is-ancestor", commit, "HEAD").returncode != 0:
        return f"{commit} is not an ancestor of HEAD"
    added = git("show", "--format=", commit, "--", "docs/PLAN.md").stdout
    if not any(line.startswith("+## Amendment A42 ") for line in added.splitlines()):
        return f"{commit} does not add '## Amendment A42' to docs/PLAN.md"
    return None


def built_tables(out: Path, side: str) -> list[T.Table]:
    manifest = json.loads((out / "MANIFEST.json").read_text())
    tables = []
    for section in ("tier_a", "tier_c"):
        for row in manifest.get(section, {}).get("tables", []):
            if row["status"] == "kept" and row["side"] == side:
                table = load_table(out / row["file"])
                table.params["pool_source"] = row["family"]
                tables.append(table)
    return tables


def teacher_core(out: Path, external: Path):
    """The training side as the teacher sees it: the built pool (by source) and Tier B by the sampler's two-step space
    rule (as make_core), MAIN_V4's reward, anonymise_share 0.5, and the full guard."""
    from leaguetst.rl4 import objective
    from leaguetst.rl4.core import Core, TableSampler

    pool = built_tables(out, "pool")
    manifest = json.loads((out / "MANIFEST.json").read_text())
    guard = full_guard(external / "MANIFEST.json", manifest.get("tier_c", {}).get("sources", []))
    sampler = TableSampler([T.patchtst_space()], pool=pool)
    return Core(sampler, [], guard, objective.MAIN_V4, anonymise_share=0.5, seed=0)


def stage_teachers(args: argparse.Namespace) -> dict:
    from leaguetst.rl4.teachers import run_teachers

    problem = a42_commit_problem(args.a42_commit)
    if problem:
        raise SystemExit(f"refused: teacher episodes run only after A42's commit ({problem})")
    out = Path(args.out)
    body = run_teachers(teacher_core(out, Path(args.external)), out / "teachers")
    body["a42_commit"] = args.a42_commit
    write_manifest(out, "teachers", body)
    print(json.dumps({"teachers": {k: body[k] for k in ("tables", "episodes", "selected_episodes", "R")}}))
    return body


# The training bundle (CG29 with CG15 to CG18).

def held_out_tasks(split: Mapping[str, Any] | None = None) -> list[str]:
    """The committed split's tasks that never become training data: A43's held-out groups and the ablation tasks."""
    split = split or json.loads((ROOT / "configs" / "external_tasks.json").read_text())["split"]
    check_split(split)
    groups = split["groups"]
    return sorted({t for g in split["held_out"] for t in groups[g]} | set(split.get("ablation") or []))


def build_bundle(out: Path, bundle: Path, external: Path, bundle_manifest: Path, teachers: Path | None = None) -> dict:
    """Pack the training bundle and record its guard pass: tables/ (pool and V Tier A), pool.json, v.json,
    tier_b.json, tier_c_sources.json, the external MANIFEST, the teacher rows when given; then
    guard.build_bundle_record over every file table and guard.write_bundle_files_manifest."""
    if bundle.exists() and any(bundle.iterdir()):
        raise SystemExit(f"{bundle} is not empty; a bundle is built once into a new folder")
    manifest = json.loads((out / "MANIFEST.json").read_text())
    rule = manifest.get("tier_a", {}).get("rules", {}).get("hpob_rule")
    if rule != "pairs":
        raise SystemExit(f"refused: the tier-a manifest used HPO-B rule {rule!r}; the registered rule is 'pairs' "
                         "(the critic's note to A42 and A43, item 1)")
    (bundle / "tables").mkdir(parents=True, exist_ok=True)
    lists: dict[str, list[dict]] = {"pool": [], "v": []}
    file_tables = []
    for section in ("tier_a", "tier_c"):
        for row in manifest.get(section, {}).get("tables", []):
            if row["status"] != "kept" or row["side"] not in lists:
                continue
            name = f"tables/{Path(row['file']).name}"
            shutil.copyfile(out / row["file"], bundle / name)
            table = load_table(bundle / name)
            file_tables.append(table)
            lists[row["side"]].append({"file": name, "source": row["family"], "table_id": table.table_id,
                                       "content_digest": table.content_digest()})
    (bundle / "pool.json").write_text(json.dumps({"tables": lists["pool"]}, indent=1, sort_keys=True) + "\n")
    (bundle / "v.json").write_text(json.dumps({"tables": lists["v"], "surrogate_seeds": list(V_SURROGATE_SEEDS),
                                               "search_seeds": list(V_SEARCH_SEEDS)}, indent=1, sort_keys=True) + "\n")
    from leaguetst.rl4.core import M_SEED_BASE, TRAIN_SEED_LIMIT

    (bundle / "tier_b.json").write_text(json.dumps(
        {"generator": "leaguetst.rl4.tables.surrogate_table", "prior": plain(asdict(T.SurrogatePrior())),
         "training_seeds": f"drawn by the training generator below {TRAIN_SEED_LIMIT}",
         "m_seeds": f"{M_SEED_BASE} + 1000 x policy seed + i", "v_seeds": [V_SURROGATE_SEEDS[0], V_SURROGATE_SEEDS[-1]]},
        indent=1, sort_keys=True) + "\n")
    tier_c = sorted(manifest.get("tier_c", {}).get("sources", []))
    (bundle / G.TIER_C_SOURCES).write_text(json.dumps({"sha256": tier_c, "held_out_tasks": held_out_tasks()},
                                                      indent=1) + "\n")
    shutil.copyfile(external / "MANIFEST.json", bundle / G.EXTERNAL_MANIFEST)
    if teachers is not None:
        for name in ("teacher_rows.jsonl", "teachers.json"):
            shutil.copyfile(teachers / name, bundle / name)
    allow = G.ProvenanceAllowlist.from_manifest(external / "MANIFEST.json")
    allow = replace(allow, sources=allow.sources | frozenset(tier_c), held_out_tasks=frozenset(held_out_tasks()))
    record = G.build_bundle_record(file_tables, bundle, allow)
    files = G.write_bundle_files_manifest(bundle, bundle_manifest)
    return {"pool": len(lists["pool"]), "v": len(lists["v"]), "recorded": len(record["tables"]),
            "files": len(files["files"]), "manifest": str(bundle_manifest)}


def stage_bundle(args: argparse.Namespace) -> dict:
    body = build_bundle(Path(args.out), Path(args.bundle), Path(args.external), Path(args.bundle_manifest),
                        Path(args.teachers) if args.teachers else None)
    print(json.dumps({"bundle": body}, sort_keys=True))
    return body


def main(argv: Sequence[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("stage", choices=("tier-a", "tier-c", "teachers", "bundle"))
    p.add_argument("--external", default=str(EXTERNAL_ROOT))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--families", nargs="*", default=None)
    p.add_argument("--hpob-rule", default="pairs", choices=HPOB_RULES,
                   help="pairs: A42.5 (the split files' meta-train and meta-validation pairs); tasks: stricter")
    p.add_argument("--lcbench-tasks", nargs="*", default=None, help="tests only: the task list")
    p.add_argument("--lcbench-names", nargs="*", default=None, help="tests only: the hyperparameter names")
    p.add_argument("--tier-c-ledger", default=str(ROOT / "results" / "external" / "ledger.jsonl"))
    p.add_argument("--tier-c-tasks", default=str(EXTERNAL_ROOT / "tasks"))
    p.add_argument("--a42-commit", default=None)
    p.add_argument("--bundle", default=None)
    p.add_argument("--bundle-manifest", default=str(G.BUNDLE_MANIFEST))
    p.add_argument("--teachers", default=None)
    args = p.parse_args(argv)
    out = Path(args.out).resolve()
    if out == ROOT or ROOT in out.parents:
        raise SystemExit(f"{out} is inside the repository; training data stays outside it")
    return {"tier-a": stage_tier_a, "tier-c": stage_tier_c, "teachers": stage_teachers,
            "bundle": stage_bundle}[args.stage](args)


if __name__ == "__main__":
    main()
