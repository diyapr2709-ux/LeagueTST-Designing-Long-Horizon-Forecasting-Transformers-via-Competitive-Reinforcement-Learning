"""Training data for RQ1's fourth attempt: Tier A tables, their split, the Tier B recipe and teacher episodes.

Every stage writes outside the repository, by default into /Users/diyap/leaguetst_external/tables/v1/:

    tier-a    every lookup benchmark in the external folder becomes candidate tables (leaguetst.rl4.tables
              from_records, numeric fields with more than 4 values binned at quantiles). Each candidate meets the
              held-out guard (names, provenance, mandatory fingerprints, metric) before anything is written; HPO-B's
              meta-test is refused outright (its ids are read from the file's keys, never its values). A table is
              kept with at least 200 configs and at least 3 fields after binning. The train / meta-validation split
              is drawn by a fixed seed per benchmark family and written into MANIFEST.json in the same stage, before
              any training stage can read it. LCBench is gated (GATES): it is opened only when the RQ2-LCB
              registration commit exists in this checkout and its commit time has passed; the first read time is
              recorded. Without the commit, LCBench stays a "deferred" row.
    tier-b    the Tier B recipe: seeds and generator parameters of surrogate tables over the PatchTST feasible space
              and over Tier A spaces (training spaces for training entries, meta-validation spaces for validation
              entries). Each entry is generated once here, guarded and digested, so it regenerates exactly later.
    teachers  TPE (Optuna, multivariate) and regularized-evolution searches on training-side tables only, at budgets
              25 and 50 full-run equivalents, through leaguetst.rl4.core.Core.teacher_episode (replay.Oracle
              accounting, the registered MAIN_V4 reward), written as JSONL trajectories with their seeds.
    verify    reload every Tier A table and regenerate every Tier B entry; digests must match the manifest.
    all       tier-a, tier-b, teachers, verify.

Rebuild everything (about 10 minutes on 8 workers):

    .venv/bin/python scripts/rl4_build_tables.py all --workers 8

The script imports only leaguetst.rl4.tables, guard, baselines, env, core and interfaces, plus the registered preset
in leaguetst.rl4.objective (the teacher's reward must be the student's). No GPU, no network, no API. It never opens
data/, results/final/ or results/revalidation/; the guard's fingerprints file is the only contact with ETTh1 or ILI.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import multiprocessing as mp
import re
import sys
import time
import types
import zipfile
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from leaguetst.rl4 import baselines as B  # noqa: E402
from leaguetst.rl4 import core as C  # noqa: E402
from leaguetst.rl4 import env as E  # noqa: E402
from leaguetst.rl4 import guard as G  # noqa: E402
from leaguetst.rl4 import tables as T  # noqa: E402
from leaguetst.rl4.interfaces import Observation, StepOutput, Trajectory  # noqa: E402

EXTERNAL_ROOT = Path("/Users/diyap/leaguetst_external")
DEFAULT_OUT = EXTERNAL_ROOT / "tables" / "v1"
FORMAT = "rl4-table-npz-v1"
VERSION = "v1"

BINS = 4
MIN_CONFIGS = 200
MIN_FIELDS = 3
BASE_SEED = 20261208
BANNED_ID_WORDS = ("ett", "ili", "flu", "etth", "ettm", "illness")

# Tier B recipe counts (see docs/rl4_tables.md for the reasons).
TIER_B_COUNTS = {("patchtst", "train"): 2000, ("patchtst", "meta_val"): 100,
                 ("tier_a", "train"): 1000, ("tier_a", "meta_val"): 50}
TIER_B_ATTEMPTS = 20

# Teacher plan: groups of episodes on one training table at one budget (3 TPE, 1 RE each).
TEACHER_GROUPS = 500
TEACHER_MEMBERS = ("tpe", "tpe", "tpe", "tpe")  # the attempt-4 critic: 500 training tables x 4 TPE searches
TEACHER_KEEP = 2  # best 2 per table kept for SFT (the critic's ruling)
TEACHER_BUDGETS = (25.0, 50.0)
TEACHER_K = 1
TEACHER_TIER_A_SHARE = 0.5

HPOB_DIR = "raw/lookup/hpob/hpob-data"
HPOB_FILES = {"train": f"{HPOB_DIR}/meta-train-dataset.json", "meta_val": f"{HPOB_DIR}/meta-validation-dataset.json"}
HPOB_TEST_FILE = f"{HPOB_DIR}/meta-test-dataset.json"
LCBENCH_FILE = "raw/lookup/lcbench_lw/data_2k_lw.json"
PD1_FILES = tuple(f"raw/lookup/pd1/pd1/pd1_{kind}_results.jsonl.gz"
                  for kind in ("matched_phase0", "matched_phase1", "unmatched_phase0", "unmatched_phase1"))
PD1_PROVENANCE_FILE = PD1_FILES[3]
PD1_FIELDS = {"lr_initial": "hps.lr_hparams.initial_value", "momentum": "hps.opt_hparams.momentum",
              "decay_power": "hps.lr_hparams.power", "decay_steps_factor": "hps.lr_hparams.decay_steps_factor"}

# OpenML estimation procedure of every HPO-B task id (OpenML task list API, cached 2026-12-05 by the plan verifier):
# 1 = 10-fold cross-validation, 2 = 5 times 2-fold, 3 = 10 times 10-fold; 6 is a holdout procedure not resolved
# offline, so its tables are labelled "unstated" (refused by default). Any id missing here is "unstated" too.
HPOB_ESTIMATION = {tid: 1 for tid in (
    "1 2 3 6 10 11 12 14 15 16 18 20 21 22 23 24 26 28 29 30 31 32 33 34 36 37 41 42 43 45 47 49 50 53 57 58 59 219 "
    "2068 2071 2073 2074 2075 2076 2077 2079 3011 3021 3022 3481 3485 3492 3493 3494 3497 3510 3512 3542 3543 3549 "
    "3550 3555 3560 3561 3567 3570 3577 3578 3580 3585 3591 3599 3613 3614 3620 3647 3658 3709 3713 3724 3729 3731 "
    "3736 3758 3763 3765 3784 3799 3818 3820 3837 3846 3849 3854 3859 3866 3889 3891 3896 3899 3902 3903 3904 3913 "
    "3917 3918 3919 3949 3950 3951 3954 6566 7293 7295 7592 9889 9903 9905 9906 9910 9911 9914 9946 9952 9957 9967 "
    "9970 9971 9976 9977 9978 9979 9980 9983 10093 10101 14951 14952 14964 14965 14966 14968 14971 34536 34537 34539 "
    "125920 125921 125922 125923 125966 125968 125969 145677 145682 145685 145804 145833 145834 145836 145839 145847 "
    "145848 145853 145854 145855 145857 145862 145872 145878 145953 145972 145976 145979 146012 146064 146065 146066 "
    "146082 146085 146803").split()}
HPOB_ESTIMATION.update({"257": 6, "269": 6, "272": 6, "282": 6, "1793": 2, "1898": 3, "1902": 3, "1917": 3,
                        "1919": 3, "1939": 3})
CV_PROCEDURES = {1, 2, 3}


# Small helpers.

def derive_seed(label: str, base: int = BASE_SEED) -> int:
    """A 31-bit seed fixed by (base seed, label)."""
    return int(hashlib.sha256(f"{int(base)}:{label}".encode()).hexdigest()[:8], 16) % (2**31 - 1)


def sha256_file(path: str | Path) -> str:
    return T.file_sha256(path)


def plain(value: Any) -> Any:
    """JSON-ready Python scalars and containers (numpy scalars become Python ones)."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def dumps(obj: Any) -> str:
    return json.dumps(plain(obj), sort_keys=True, separators=(",", ":"), allow_nan=True)


def canonical_id(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())


def id_reason(table_id: str) -> str | None:
    """Why a table id may not be used: it contains a word of a held-out series."""
    flat = canonical_id(table_id)
    hits = [w for w in BANNED_ID_WORDS if w in flat]
    return f"its id contains {hits}" if hits else None


def safe_id(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text))


def git_label() -> str:
    """HEAD with -dirty when this script has uncommitted changes (CLAUDE.md rule 7)."""
    from leaguetst.utils.githash import checked_git_hash

    try:
        return checked_git_hash(ROOT, ("scripts/rl4_build_tables.py",))
    except SystemExit as error:  # no checkout (a copy): record why
        return f"unknown ({error})"


def rl4_digests() -> dict[str, str]:
    """sha256 of every leaguetst/rl4 module this build depends on (the snapshot the tables were made with)."""
    base = Path(T.__file__).parent
    names = ("tables.py", "guard.py", "baselines.py", "env.py", "core.py", "interfaces.py", "anonymize.py",
             "rewards.py", "objective.py", "league.py", "heldout_fingerprints.json")
    return {n: sha256_file(base / n) for n in names if (base / n).exists()}


# Binning, exactly as tables.from_records does it.

def bin_column(column: Sequence[Any], bins: int = BINS) -> list[Any]:
    """Quantile codes 0..bins-1 for a numeric column with more than ``bins`` distinct values, else the column."""
    numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in column)
    if numeric and len(set(column)) > bins:
        edges = np.unique(np.quantile(np.asarray(column, dtype=float), np.linspace(0, 1, bins + 1)[1:-1]))
        return [int(c) for c in np.searchsorted(edges, np.asarray(column, dtype=float), side="right")]
    return list(column)


def as_list(values: Any) -> list[Any]:
    """Python scalars (an array's .tolist(), else a list)."""
    return values.tolist() if isinstance(values, np.ndarray) else list(values)


def bin_columns(columns: Mapping[str, Sequence[Any]], fields: Sequence[str]) -> dict[str, list[Any]]:
    return {f: bin_column(columns[f]) for f in fields}


def dedupe_cells(columns: Mapping[str, Sequence[Any]], fields: Sequence[str], order: Sequence[int]) -> list[int]:
    """Rows to keep so that no two share a binned cell: in each occupied cell the row that comes first in
    ``order`` (the benchmark's own config order, never a value) stays; binning is redone on the kept rows until no
    cell holds two. Keeps the curves that from_records drops whenever it averages a cell."""
    keep = list(order)
    while True:
        sub = {f: [columns[f][i] for i in keep] for f in fields}
        codes = bin_columns(sub, fields)
        seen: set[tuple] = set()
        kept = []
        for j, i in enumerate(keep):
            cell = tuple(codes[f][j] for f in fields)
            if cell not in seen:
                seen.add(cell)
                kept.append(i)
        if len(kept) == len(keep):
            return keep
        keep = kept


# Table files: one deterministic .npz per table (no pickles), loadable into a tables.Table.

def _npz_bytes(arrays: Mapping[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(arrays):
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            data = io.BytesIO()
            np.lib.format.write_array(data, np.ascontiguousarray(arrays[name]), allow_pickle=False)
            zf.writestr(info, data.getvalue())
    return buf.getvalue()


def table_bytes(table: T.Table) -> bytes:
    """The table as a deterministic .npz: value codes per config, observations per (config, seed), curves, and a
    JSON header (fields, domains, provenance, params, content digest)."""
    space = table.space
    fields = list(space.fields)
    codes = np.array([space.index_tuple(c) for c in space.ids], dtype=np.int32).reshape(len(space), len(fields))
    obs_config, obs_seed, best, epochs, val_len, val, train_len, train = [], [], [], [], [], [], [], []
    for i, cid in enumerate(space.ids):
        for seed, o in sorted(table.obs[cid].items()):
            obs_config.append(i)
            obs_seed.append(int(seed))
            best.append(float(o.best))
            epochs.append(int(o.epochs_run))
            val_len.append(len(o.val_curve))
            val.extend(float(v) for v in o.val_curve)
            train_len.append(len(o.train_curve))
            train.extend(float(v) for v in o.train_curve)
    meta = {"format": FORMAT, "table_id": table.table_id, "dataset": table.dataset, "fields": fields,
            "domains": [list(space.domains[f]) for f in fields], "provenance": asdict(table.provenance),
            "full_run_epochs": int(table.full_run_epochs), "has_curves": bool(table.has_curves),
            "noise_sd": float(table.noise_sd), "description": table.description, "params": table.params,
            "n_diverged": int(table.n_diverged), "content_digest": table.content_digest(),
            "has_latent": table.latent is not None}
    arrays = {"meta": np.frombuffer(dumps(meta).encode(), dtype=np.uint8), "codes": codes,
              "obs_config": np.array(obs_config, dtype=np.int32), "obs_seed": np.array(obs_seed, dtype=np.int64),
              "best": np.array(best, dtype=np.float64), "epochs": np.array(epochs, dtype=np.int32),
              "val_len": np.array(val_len, dtype=np.int32), "val": np.array(val, dtype=np.float64),
              "train_len": np.array(train_len, dtype=np.int32), "train": np.array(train, dtype=np.float64)}
    if table.latent is not None:
        arrays["latent"] = np.array([table.latent[c] for c in space.ids], dtype=np.float64)
    return _npz_bytes(arrays)


def load_table(path: str | Path, check: bool = True) -> T.Table:
    """A tables.Table from a file table_bytes wrote; refuses a file whose content digest differs from its header."""
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(bytes(arrays["meta"]).decode())
    if meta.get("format") != FORMAT:
        raise ValueError(f"{path}: not an {FORMAT} file")
    fields, domains = meta["fields"], meta["domains"]
    ids, choices = [], {}
    for row in arrays["codes"]:
        choice = {f: domains[j][int(row[j])] for j, f in enumerate(fields)}
        cid = T.config_key(choice, fields)
        ids.append(cid)
        choices[cid] = choice
    obs: dict[str, dict[int, Any]] = {cid: {} for cid in ids}
    v_end = np.cumsum(arrays["val_len"])
    t_end = np.cumsum(arrays["train_len"])
    for j in range(len(arrays["best"])):
        val = arrays["val"][v_end[j] - arrays["val_len"][j]:v_end[j]]
        train = arrays["train"][t_end[j] - arrays["train_len"][j]:t_end[j]]
        obs[ids[int(arrays["obs_config"][j])]][int(arrays["obs_seed"][j])] = T.Observation(
            tuple(float(v) for v in val), tuple(float(v) for v in train), float(arrays["best"][j]),
            int(arrays["epochs"][j]))
    prov = dict(meta["provenance"])
    prov["lineage"] = tuple(prov.get("lineage") or ())
    latent = None
    if meta.get("has_latent"):
        latent = {cid: float(v) for cid, v in zip(ids, arrays["latent"])}
    table = T.Table(table_id=meta["table_id"], dataset=meta["dataset"], space=T.Space(fields, choices), obs=obs,
                    provenance=T.Provenance(**prov), full_run_epochs=int(meta["full_run_epochs"]),
                    has_curves=bool(meta["has_curves"]), latent=latent, noise_sd=float(meta["noise_sd"]),
                    description=meta["description"], params=dict(meta["params"]))
    table.n_diverged = int(meta["n_diverged"])
    if check and table.content_digest() != meta["content_digest"]:
        raise ValueError(f"{path}: content digest differs from its header")
    return table


def space_digest(space: T.Space) -> str:
    body = [list(space.fields), [list(space.domains[f]) for f in space.fields], list(space.ids)]
    return hashlib.sha256(dumps(body).encode()).hexdigest()


# The guard.

def hpob_test_ids(path: str | Path) -> dict[str, list[str]]:
    """HPO-B meta-test (search space -> task ids), read from the file's object keys only: keys followed by an
    object at depth 1 (spaces) and 2 (tasks). The X and y lists are never decoded."""
    text = Path(path).read_text()
    depth, space, out = 0, None, {}
    for m in re.finditer(r'"([^"]*)"\s*:\s*\{|\{|\}', text):
        token = m.group(0)
        if token == "}":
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


HPOB_RULES = ("tasks", "pairs")


class HeldOutTests:
    """HPO-B's meta-test, held out of all training, selection and checkpoint choice (RQ1-T).

    HPO-B v3 splits (search space, OpenML task) pairs, so a meta-test task id also appears in meta-train and
    meta-validation under other search spaces. Rule "tasks" (the default) refuses every table on a meta-test task
    id, in any space; rule "pairs" (HPO-B's official protocol, only by a dated decision) refuses the meta-test pairs
    alone. Either way a table from the meta-test file itself is refused.
    """

    def __init__(self, test_ids: Mapping[str, Sequence[str]], test_sha256: str, rule: str = "tasks"):
        if rule not in HPOB_RULES:
            raise ValueError(f"unknown HPO-B held-out rule {rule!r}")
        self.pairs = {(str(s), str(d)) for s, ds in test_ids.items() for d in ds}
        self.tasks = {str(d) for ds in test_ids.values() for d in ds}
        self.sha256 = test_sha256
        self.rule = rule

    def task_reason(self, space: str, task: str) -> str | None:
        if (str(space), str(task)) in self.pairs:
            return f"HPO-B pair {space}/{task} is in the meta-test (held out for RQ1-T)"
        if self.rule == "tasks" and str(task) in self.tasks:
            return (f"HPO-B task {task} is in the meta-test under another search space (held out for RQ1-T, "
                    "rule 'tasks')")
        return None

    def reason(self, table: T.Table) -> str | None:
        prov = table.provenance
        if prov.root_sha256 and prov.root_sha256 == self.sha256:
            return "built from HPO-B's meta-test file (held out for RQ1-T)"
        task = str(table.params.get("hpob_task", ""))
        return self.task_reason(str(table.params.get("hpob_space", "")), task) if task else None


def make_guard(external_manifest: str | Path, refuse_sha256: Iterable[str] = (), allow_unstated: bool = False,
               fingerprints: Sequence[G.TableFingerprint] | None = None) -> G.HeldOutGuard:
    """A's guard with the pinned fingerprints and the external MANIFEST's files as the only registered sources,
    minus the held-out files (HPO-B's meta-test)."""
    allow = G.ProvenanceAllowlist.from_manifest(external_manifest)
    allow = G.ProvenanceAllowlist(sources=frozenset(allow.sources - set(refuse_sha256)))
    if fingerprints is None:
        return G.HeldOutGuard.default(allow, allow_unstated_metric=allow_unstated)
    return G.HeldOutGuard(fingerprints, allow, allow_unstated_metric=allow_unstated)


def reason_class(reason: str) -> str:
    """A short class for a refusal reason (for counts)."""
    checks = (("RQ1-T", "hpob_meta_test"), ("its id contains", "id_word"), ("names a series", "name"),
              ("deployment target", "provenance"), ("is not registered", "provenance"),
              ("is not a registered file", "provenance"), ("must record its seed", "provenance"),
              ("Tier C table", "provenance"), ("test metric", "metric_test"), ("is unstated", "metric_unstated"))
    for text, label in checks:
        if text in reason:
            return label
    match = re.match(r"(M1|M2|U1|U2|U3):", reason)
    return f"value_{match.group(1)}" if match else "other"


def value_summary(table: T.Table, fingerprints: Sequence[G.TableFingerprint]) -> dict[str, float]:
    """The guard's value statistics, worst case over held-out tables and over table and converter input."""
    rep = G.value_report(table, fingerprints)
    m1 = [abs(s["m1_rho"]) for s in rep.values() if s["matched"] >= G.MIN_MATCHED]
    return {"max_abs_m1": max(m1) if m1 else None, "max_u1_hits": max(s["u1_hits"] for s in rep.values()),
            "min_u2_gap": min(s["u2_gap"] for s in rep.values()), "min_u3_gap": min(s["u3_gap"] for s in rep.values()),
            "max_matched": max(s["matched"] for s in rep.values())}


# Readers: each returns candidate specs (plain data a worker turns into a table).

def _source(root: Path, rel: str, manifest_sha: Mapping[str, str]) -> dict[str, str]:
    path = root / rel
    sha = sha256_file(path)
    if sha not in manifest_sha:
        raise SystemExit(f"{rel}: sha256 {sha[:12]} is not in the external MANIFEST.json")
    return {"path": rel, "sha256": sha}


def manifest_shas(external_manifest: Path) -> set[str]:
    return set(G.ProvenanceAllowlist.from_manifest(external_manifest).sources)


def _hpob_hook(pairs: list[tuple[str, Any]]) -> Any:
    keys = [k for k, _ in pairs]
    if keys == ["X", "y"] or set(keys) == {"X", "y"}:
        d = dict(pairs)
        return (np.asarray(d["X"], dtype=float), np.asarray(d["y"], dtype=float).reshape(-1))
    return dict(pairs)


def read_hpob(root: Path, side: str, shas: set[str], held: HeldOutTests, limit: int = 0) -> list[dict]:
    src = _source(root, HPOB_FILES[side], shas)
    with open(root / src["path"]) as f:
        data = json.load(f, object_pairs_hook=_hpob_hook)
    specs = []
    for space in sorted(data, key=lambda s: (len(s), s)):
        for task in sorted(data[space], key=lambda d: (len(d), d)):
            if (space, task) in held.pairs:
                raise SystemExit(f"HPO-B {side} holds the meta-test pair {space}/{task}: refusing to build")
            X, y = data[space][task]
            if not (np.all(np.isfinite(X)) and len(X) == len(y)):
                raise SystemExit(f"HPO-B {space}/{task}: non-finite X or a length mismatch")
            procedure = HPOB_ESTIMATION.get(task)
            split = "cv" if procedure in CV_PROCEDURES else "unstated"
            columns = {f"x{j}": np.ascontiguousarray(X[:, j]) for j in range(X.shape[1])}
            specs.append({
                "table_id": f"hpob-{space}-{task}", "family": "hpob", "benchmark": "HPO-B v3", "task": f"{space}/{task}",
                "dataset": f"openml-task-{task}", "sources": [src], "provenance_source": src, "columns": columns,
                "fields": list(columns), "values": y, "costs": None, "curves": None, "minimise": False,
                "metric": "accuracy (OpenML predictive accuracy, maximised; flipped to lower is better)",
                "metric_split": split, "charge_unit": "lookup", "dedupe": False, "side": side,
                "description": f"HPO-B v3 search space {space} on OpenML task {task}: accuracy",
                "extra": {"hpob_space": space, "hpob_task": task, "hpob_split": side,
                          "openml_estimation_procedure": procedure},
            })
            if limit and len(specs) >= limit:
                return specs
    return specs


def _lcbench_hook(pairs: list[tuple[str, Any]]) -> Any:
    keys = {k for k, _ in pairs}
    if "Train/val_cross_entropy" in keys:  # a per-epoch log: keep the validation curve and the epoch labels only
        return {k: v for k, v in pairs if k in ("Train/val_cross_entropy", "epoch")}
    if "final_val_cross_entropy" in keys:  # final results: drop every metric (test ones included)
        return {k: v for k, v in pairs if k in ("OpenML_task_id", "budget", "seed")}
    return dict(pairs)


def read_lcbench(root: Path, shas: set[str], limit: int = 0) -> list[dict]:
    src = _source(root, LCBENCH_FILE, shas)
    with open(root / src["path"]) as f:
        data = json.load(f, object_pairs_hook=_lcbench_hook)
    specs = []
    for task in sorted(data):
        configs = data[task]
        order = sorted(configs, key=lambda c: (len(c), c))
        keys = sorted({k for c in order for k in configs[c]["config"]})
        columns = {k: [configs[c]["config"].get(k) for c in order] for k in keys}
        values, costs, curves = [], [], []
        for c in order:
            log = configs[c]["log"]
            curve = [float(v) if v is not None else math.nan
                     for v, e in zip(log["Train/val_cross_entropy"], log["epoch"]) if int(e) >= 1]
            finite = [v for v in curve if math.isfinite(v)]
            values.append(min(finite) if finite else math.nan)
            costs.append(len(curve))
            curves.append(curve)
        task_ids = sorted({configs[c]["results"].get("OpenML_task_id") for c in order}, key=str)
        specs.append({
            "table_id": f"lcb-{safe_id(task)}", "family": "lcbench", "benchmark": "LCBench data_2k_lw", "task": task,
            "dataset": f"lcbench-{safe_id(task)}", "sources": [src], "provenance_source": src, "columns": columns,
            "fields": keys, "values": values, "costs": costs, "curves": curves, "minimise": True,
            "metric": "validation cross-entropy, best epoch (Train/val_cross_entropy, epochs 1 onward)",
            "metric_split": "validation", "charge_unit": "epoch", "dedupe": True, "side": None,
            "description": f"LCBench data_2k_lw task {task}: validation cross-entropy per epoch",
            "extra": {"openml_task_ids": task_ids, "source_config_ids": order},
        })
        if limit and len(specs) >= limit:
            break
    return specs


def read_pd1(root: Path, shas: set[str], limit: int = 0) -> list[dict]:
    sources = [_source(root, rel, shas) for rel in PD1_FILES]
    by_task: dict[tuple, dict[str, list]] = {}
    missing: dict[tuple, int] = {}
    for src in sources:
        with gzip.open(root / src["path"], "rt") as f:
            for line in f:
                r = json.loads(line)
                key = (str(r["dataset"]), str(r["model"]), int(r["hps.batch_size"]))
                hp = {name: r.get(col) for name, col in PD1_FIELDS.items()}
                if any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) for v in hp.values()):
                    missing[key] = missing.get(key, 0) + 1
                    continue
                cell = by_task.setdefault(key, {"rows": [], "files": set()})
                best = r.get("best_valid/error_rate")
                cell["rows"].append((str(r.get("trial_dir", "")), hp,
                                     float(best) if isinstance(best, (int, float)) else math.nan))
                cell["files"].add(src["path"])
    prov = next(s for s in sources if s["path"] == PD1_PROVENANCE_FILE)
    specs = []
    for key in sorted(by_task):
        dataset, model, batch = key
        rows = sorted(by_task[key]["rows"], key=lambda r: r[0])
        columns = {name: [r[1][name] for r in rows] for name in PD1_FIELDS}
        task = f"{dataset}|{model}|{batch}"
        specs.append({
            "table_id": f"pd1-{safe_id(dataset)}-{safe_id(model)}-{batch}", "family": "pd1", "benchmark": "PD1",
            "task": task, "dataset": f"pd1-{safe_id(dataset)}-{safe_id(model)}-{batch}",
            "sources": [s for s in sources if s["path"] in by_task[key]["files"]], "provenance_source": prov,
            "columns": columns, "fields": list(PD1_FIELDS), "values": [r[2] for r in rows], "costs": None,
            "curves": None, "minimise": True,
            "metric": "best validation error rate (best_valid/error_rate)", "metric_split": "validation",
            "charge_unit": "lookup", "dedupe": False, "side": None,
            "description": f"PD1 {dataset} {model} batch {batch}: best validation error rate, phases and matched sets combined",
            "extra": {"dropped_missing_hparams": missing.get(key, 0)},
        })
        if limit and len(specs) >= limit:
            break
    return specs


CSV_FAMILIES = {
    "fcnet": {"file": "raw/lookup/fcnet/FCNET.csv", "benchmark": "FCNet (Syne Tune CSV export)", "value": "metric_error",
              "minimise": True, "metric_split": "unstated",
              "metric": "error (metric_error; the export does not state validation or test)", "exclude": ()},
    "xgboost": {"file": "raw/lookup/xgboost_hpo/XGBoost.csv", "benchmark": "XGBoost offline evaluations",
                "value": "metric_error", "minimise": True, "metric_split": "unstated",
                "metric": "classification error (metric_error; the export does not state validation or test)",
                "exclude": ()},
    "nb201": {"file": "raw/lookup/nasbench201_csv/nas_bench102-v2.csv", "benchmark": "NAS-Bench-201 CSV export",
              "value": "metric_error", "minimise": True, "metric_split": "test",
              "metric": "error = 100 - test accuracy (the export has no validation column)", "exclude": ("arch_str",)},
    "deepar": {"file": "raw/lookup/icml_deepar/DeepAR.csv", "benchmark": "Syne Tune icml-deepar",
               "value": "metric_CRPS", "minimise": True, "metric_split": "test",
               "metric": "CRPS on the GluonTS test sets (no validation column)", "exclude": ()},
}


def _number(text: str) -> Any:
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def read_csv_family(root: Path, family: str, shas: set[str], limit: int = 0) -> list[dict]:
    spec = CSV_FAMILIES[family]
    src = _source(root, spec["file"], shas)
    by_task: dict[str, list[dict]] = {}
    with open(root / src["path"], newline="") as f:
        for row in csv.DictReader(f):
            by_task.setdefault(row["task"], []).append(row)
    out = []
    for task in sorted(by_task):
        rows = by_task[task]
        hp = sorted(k for k in rows[0] if k.startswith("hp_") and k not in spec["exclude"])
        columns = {k[3:]: [_number(r[k]) for r in rows] for k in hp}
        values = [float(r[spec["value"]]) if r[spec["value"]] not in ("", "nan", "NaN") else math.nan for r in rows]
        out.append({
            "table_id": f"{family}-{safe_id(task)}", "family": family, "benchmark": spec["benchmark"], "task": task,
            "dataset": f"{family}-{safe_id(task)}", "sources": [src], "provenance_source": src, "columns": columns,
            "fields": list(columns), "values": values, "costs": None, "curves": None, "minimise": spec["minimise"],
            "metric": spec["metric"], "metric_split": spec["metric_split"], "charge_unit": "lookup", "dedupe": False,
            "side": None, "description": f"{spec['benchmark']} task {task}", "extra": {},
        })
        if limit and len(out) >= limit:
            break
    return out


FAMILIES = ("hpob", "lcbench", "pd1", "fcnet", "xgboost", "nb201", "deepar")

# Families opened only after a registration commit. LCBench: a separate registered study (RQ2-LCB, A41) uses it,
# and no LCBench value may be read before that registration is committed (coordinator, 8 Dec; committed on main as
# 78ebde3e). Without the commit the family stays a "deferred" row, and its meta-validation draw (two tasks by
# derive_seed("split:lcbench") over the sorted kept ids, draw_split) waits; per-family seeds leave the other
# families' draws unchanged either way.
GATES = {"lcbench": {"commit": "78ebde3ed0a8ab525f8f165a8ef3b2363afa7df4",
                     "what": "RQ2-LCB (A41) registration on main",
                     "why": "a separate registered study uses LCBench; no LCBench value is read before its commit"}}


def gate_status(family: str) -> dict:
    """Whether a gated family may be opened: its registration commit exists in this checkout and its commit time
    is in the past. Never opens a data file."""
    import subprocess
    from datetime import datetime, timezone

    gate = dict(GATES[family])
    try:
        got = subprocess.run(["git", "log", "-1", "--format=%cI", gate["commit"]], cwd=ROOT, capture_output=True,
                             text=True)
    except OSError as error:
        return {**gate, "passed": False, "reason": f"git unavailable ({error}); {family} stays deferred"}
    stamp = got.stdout.strip()
    if got.returncode != 0 or not stamp:
        return {**gate, "passed": False,
                "reason": f"{gate['what']} commit {gate['commit'][:8]} is not in this checkout; {family} stays deferred"}
    commit_time = datetime.fromisoformat(stamp)
    if datetime.now(timezone.utc) <= commit_time:
        return {**gate, "passed": False, "commit_time": stamp, "reason": "the clock is before the commit time"}
    return {**gate, "passed": True, "commit_time": stamp}


def deferred_row(family: str, reason: str) -> dict:
    return {"id": f"{family}:*", "family": family, "status": "deferred", "reason": reason,
            "reason_class": "deferred", "files_opened": []}


def read_family(family: str, root: Path, shas: set[str], held: HeldOutTests, limit: int = 0) -> list[dict]:
    if family == "hpob":
        return read_hpob(root, "train", shas, held, limit) + read_hpob(root, "meta_val", shas, held, limit)
    if family == "lcbench":
        return read_lcbench(root, shas, limit)
    if family == "pd1":
        return read_pd1(root, shas, limit)
    return read_csv_family(root, family, shas, limit)


# Building one candidate (runs in a worker).

_WORKER: dict[str, Any] = {}


def _init_worker(guard_args: dict, held_args: dict, out: str | None = None) -> None:
    _WORKER["guard"] = make_guard(**guard_args)
    _WORKER["held"] = HeldOutTests(**held_args)
    _WORKER["out"] = out
    _WORKER["cache"] = {}


def build_table(spec: Mapping[str, Any]) -> tuple[T.Table, dict]:
    """The candidate's table (binned as from_records bins) and what the manifest needs to say about its making."""
    fields = list(spec["fields"])
    columns = {f: as_list(spec["columns"][f]) for f in fields}
    values = as_list(spec["values"])
    n = len(values)
    rows = list(range(n))
    deduplicated = 0
    if spec["dedupe"]:
        varying = [f for f in fields if len(set(bin_column(columns[f]))) >= 2]
        rows = dedupe_cells(columns, varying, rows)
        deduplicated = n - len(rows)
    sub = {f: [columns[f][i] for i in rows] for f in fields}
    codes = bin_columns(sub, fields)
    kept = [f for f in fields if len(set(codes[f])) >= 2]
    records = []
    for j, i in enumerate(rows):
        r = {f: codes[f][j] for f in kept}
        r["value"] = values[i]
        if spec["costs"] is not None:
            r["cost"] = spec["costs"][i]
        if spec["curves"] is not None:
            r["curve"] = spec["curves"][i]
        records.append(r)
    prov = spec["provenance_source"]
    table = T.from_records(
        records, kept, "value", table_id=spec["table_id"], dataset=spec["dataset"], source=prov["path"],
        source_sha256=prov["sha256"], metric=spec["metric"], metric_split=spec["metric_split"],
        minimise=spec["minimise"], bins=BINS, cost_key="cost" if spec["costs"] is not None else None,
        curve_key="curve" if spec["curves"] is not None else None, description=spec["description"])
    if spec["dedupe"] and table.params.get("merged"):
        raise RuntimeError(f"{spec['table_id']}: cells merged after deduplication")
    for k, v in spec["extra"].items():
        if k != "source_config_ids":
            table.params[k] = v
    table.params.update({"benchmark": spec["benchmark"], "family": spec["family"], "task": spec["task"],
                         "binned_fields": [f for f in kept if codes[f] != sub[f]],
                         "dropped_constant_fields": [f for f in fields if f not in kept]})
    making = {"records": n, "deduplicated": deduplicated, "merged": int(table.params.get("merged", 0)),
              "constant_fields_dropped": [f for f in fields if f not in kept]}
    if spec["dedupe"]:
        order = spec["extra"].get("source_config_ids")
        if order is not None:
            making["kept_source_ids_sha256"] = hashlib.sha256(dumps([order[i] for i in rows]).encode()).hexdigest()
    return table, making


def check_candidate(spec: Mapping[str, Any]) -> dict:
    """Build one candidate, run every refusal rule, and return its manifest row (and file bytes when kept)."""
    guard: G.HeldOutGuard = _WORKER["guard"]
    held: HeldOutTests = _WORKER["held"]
    row = {"id": spec["table_id"], "family": spec["family"], "benchmark": spec["benchmark"], "task": spec["task"],
           "sources": spec["sources"], "provenance_source": spec["provenance_source"]["path"],
           "metric": spec["metric"], "metric_kind": spec["metric_split"], "charge_unit": spec["charge_unit"],
           "official_side": spec.get("side")}
    reason = id_reason(spec["table_id"])
    if reason:
        return {**row, "status": "refused", "reason": reason, "reason_class": "id_word"}
    extra = spec.get("extra", {})
    if "hpob_task" in extra:
        row["shares_meta_test_task"] = str(extra["hpob_task"]) in held.tasks
        reason = held.task_reason(extra["hpob_space"], extra["hpob_task"])
        if reason:  # refused before its values are converted
            return {**row, "status": "refused", "reason": reason, "reason_class": "hpob_meta_test"}
    try:
        table, making = build_table(spec)
    except ValueError as error:
        return {**row, "status": "dropped", "reason": f"no table: {error}", "reason_class": "empty"}
    row.update(making)
    row.update({"configs": len(table.space), "fields": {f: len(table.space.domains[f]) for f in table.space.fields},
                "seeds": max(len(table.obs[c]) for c in table.space.ids), "full_run_epochs": table.full_run_epochs,
                "has_curves": table.has_curves, "n_diverged": table.n_diverged})
    reason = held.reason(table) or guard.reason(table)
    if reason:
        return {**row, "status": "refused", "reason": reason, "reason_class": reason_class(reason)}
    if len(table.space) < MIN_CONFIGS or len(table.space.fields) < MIN_FIELDS:
        why = (f"{len(table.space)} configs and {len(table.space.fields)} fields after binning "
               f"(needs at least {MIN_CONFIGS} and {MIN_FIELDS})")
        cls = "size_configs" if len(table.space) < MIN_CONFIGS else "size_fields"
        return {**row, "status": "dropped", "reason": why, "reason_class": cls}
    data = table_bytes(table)
    row.update({"status": "kept", "content_digest": table.content_digest(),
                "file_sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                "guard_values": value_summary(table, guard.fingerprints)})
    return {**row, "_bytes": data}


def _pool(workers: int, init_args: tuple) -> Any:
    ctx = mp.get_context("spawn")
    return ctx.Pool(processes=max(1, workers), initializer=_init_worker, initargs=init_args)


def _map(fn: Callable, items: Sequence, workers: int, init_args: tuple, chunksize: int = 1) -> list:
    if workers <= 1:
        _init_worker(*init_args)
        return [fn(x) for x in items]
    with _pool(workers, init_args) as pool:
        return list(pool.imap(fn, items, chunksize=chunksize))


# The split.

def draw_split(kept: Sequence[Mapping[str, Any]], seed_label: str = "split") -> dict[str, Any]:
    """Meta-validation tables per family, drawn by a seed fixed per family over ids sorted by name (never by value):
    HPO-B keeps its own validation split, LCBench gives two tasks, every other family max(1, round(10%))."""
    by_family: dict[str, list[str]] = {}
    for row in kept:
        by_family.setdefault(row["family"], []).append(row["id"])
    sides: dict[str, str] = {}
    draws: dict[str, Any] = {}
    for family in sorted(by_family):
        ids = sorted(by_family[family])
        if family == "hpob":
            official = {r["id"]: r["official_side"] for r in kept if r["family"] == "hpob"}
            for tid in ids:
                sides[tid] = "meta_val" if official[tid] == "meta_val" else "train"
            draws[family] = {"rule": "HPO-B v3's own meta-validation split", "seed": None,
                             "meta_val": [t for t in ids if sides[t] == "meta_val"]}
            continue
        n_val = 2 if family == "lcbench" else max(1, int(round(0.1 * len(ids))))
        n_val = min(n_val, max(0, len(ids) - 1)) if len(ids) > 1 else 0
        seed = derive_seed(f"{seed_label}:{family}")
        rng = np.random.default_rng(seed)
        chosen = sorted(ids[int(i)] for i in rng.choice(len(ids), size=n_val, replace=False)) if n_val else []
        for tid in ids:
            sides[tid] = "meta_val" if tid in chosen else "train"
        draws[family] = {"rule": "two tasks" if family == "lcbench" else "max(1, round(0.1 x tables))",
                         "seed": seed, "candidates": len(ids), "meta_val": chosen}
    return {"sides": sides, "draws": draws}


# Stage: Tier A.

def stage_tier_a(args: argparse.Namespace) -> dict:
    start = time.time()
    root, out = Path(args.external), Path(args.out)
    ext_manifest = root / "MANIFEST.json"
    shas = manifest_shas(ext_manifest)
    test_src = _source(root, HPOB_TEST_FILE, shas)
    test_ids = hpob_test_ids(root / test_src["path"])
    held_args = {"test_ids": test_ids, "test_sha256": test_src["sha256"], "rule": args.hpob_heldout}
    held = HeldOutTests(**held_args)
    guard_args = {"external_manifest": str(ext_manifest), "refuse_sha256": [test_src["sha256"]],
                  "allow_unstated": bool(args.allow_unstated_metric)}
    families = args.families or list(FAMILIES)
    gates: dict[str, dict] = {}
    rows: list[dict] = []
    for family in families:
        if family in GATES:
            gates[family] = gate_status(family)
            if not gates[family]["passed"]:
                rows.append(deferred_row(family, gates[family]["reason"]))
                print(f"[tier-a] {family}: {gates[family]['reason']}", flush=True)
                continue
            from datetime import datetime

            gates[family]["first_read"] = datetime.now().astimezone().isoformat(timespec="seconds")
            gates[family]["first_read_after_commit"] = True
            print(f"[tier-a] {family}: gate passed (commit {GATES[family]['commit'][:8]} at "
                  f"{gates[family]['commit_time']}); first read {gates[family]['first_read']}", flush=True)
        t0 = time.time()
        specs = read_family(family, root, shas, held, args.limit)
        results = _map(check_candidate, specs, args.workers, (guard_args, held_args))
        for r in results:
            data = r.pop("_bytes", None)
            if data is not None:
                path = out / "tier_a" / r["family"] / f"{r['id']}.npz"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                r["file"] = str(path.relative_to(out))
            rows.append(r)
        print(f"[tier-a] {family}: {len(specs)} candidates, {sum(r['status'] == 'kept' for r in results)} kept "
              f"({time.time() - t0:.0f} s)", flush=True)
    kept = [r for r in rows if r["status"] == "kept"]
    split = draw_split(kept)
    for r in rows:
        r["split"] = split["sides"].get(r["id"]) if r["status"] == "kept" else None
    for family in sorted(gates):
        if not gates[family]["passed"]:
            split["draws"][family] = {
                "status": "deferred", "meta_val": [], "seed": derive_seed(f"split:{family}"),
                "rule": "when admitted: two tasks drawn by numpy default_rng(seed).choice over the sorted kept ids, "
                        "without replacement (draw_split); other families' draws do not change"}
    manifest = {
        "version": VERSION, "format": FORMAT, "created_by": "scripts/rl4_build_tables.py", "git": git_label(),
        "rl4_sha256": rl4_digests(), "guard_fingerprint_sha256": G.FINGERPRINT_SHA256,
        "external_manifest_sha256": sha256_file(ext_manifest), "base_seed": BASE_SEED,
        "rules": {"bins": BINS, "min_configs": MIN_CONFIGS, "min_fields": MIN_FIELDS,
                  "banned_id_words": list(BANNED_ID_WORDS), "allow_unstated_metric": bool(args.allow_unstated_metric),
                  "allow_test_metric": False},
        "held_out": {"hpob_meta_test": {"file": test_src["path"], "sha256": test_src["sha256"],
                                        "n_tables": sum(len(v) for v in test_ids.values()),
                                        "tasks": sorted(held.tasks, key=lambda x: (len(x), x)),
                                        "space_tasks": test_ids,
                                        "rule": args.hpob_heldout,
                                        "rule_text": ("tasks: every table on a meta-test task id is refused, in any "
                                                      "search space" if args.hpob_heldout == "tasks" else
                                                      "pairs: the meta-test (space, task) pairs are refused (HPO-B's "
                                                      "official protocol)") + "; the meta-test file is never built",
                                        "train_val_tables_on_test_task_ids": sum(
                                            bool(r.get("shares_meta_test_task")) for r in rows),
                                        "train_val_tables_on_test_task_ids_by_side": {
                                            side: sum(bool(r.get("shares_meta_test_task")) and
                                                      r.get("official_side") == side for r in rows)
                                            for side in ("train", "meta_val")}},
                     "guard": "leaguetst.rl4.guard (ETTh1_T336, ILI_T24 fingerprints, pinned sha256)"},
        "families": families, "limit_per_family": args.limit, "gates": gates,
        "notes": list(args.note or []),
        "tier_a": sorted(rows, key=lambda r: (r["family"], r["id"])),
        "split": {"seed_label": "split", "draws": split["draws"],
                  "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                  "note": "drawn before any training stage; teachers and Tier B read it from here"},
        "timing": {"tier_a_seconds": round(time.time() - start, 1)},
    }
    manifest["summary"] = summarise(manifest, out)
    write_manifest(out, manifest)
    return manifest


def summarise(manifest: Mapping[str, Any], out: Path) -> dict:
    rows = manifest.get("tier_a", [])
    per: dict[str, dict[str, Any]] = {}
    refusals: dict[str, int] = {}
    drops: dict[str, int] = {}
    for r in rows:
        p = per.setdefault(r["family"], {"candidates": 0, "kept": 0, "train": 0, "meta_val": 0, "refused": 0,
                                         "dropped": 0, "refused_by": {}, "dropped_by": {}})
        if r["status"] == "deferred":
            p["deferred"] = r["reason"]
            continue
        p["candidates"] += 1
        if r["status"] == "kept":
            p["kept"] += 1
            p[r["split"]] += 1
        elif r["status"] == "refused":
            p["refused"] += 1
            p["refused_by"][r["reason_class"]] = p["refused_by"].get(r["reason_class"], 0) + 1
            refusals[r["reason_class"]] = refusals.get(r["reason_class"], 0) + 1
        else:
            p["dropped"] += 1
            p["dropped_by"][r["reason_class"]] = p["dropped_by"].get(r["reason_class"], 0) + 1
            drops[r["reason_class"]] = drops.get(r["reason_class"], 0) + 1
    tier_a_bytes = sum(f.stat().st_size for f in (out / "tier_a").rglob("*.npz")) if (out / "tier_a").exists() else 0
    summary = {"per_family": per, "refusals_by_reason": refusals, "drops_by_reason": drops,
               "kept": sum(p["kept"] for p in per.values()), "tier_a_bytes": tier_a_bytes,
               "candidates": sum(r["status"] != "deferred" for r in rows),
               "deferred_families": sorted(r["family"] for r in rows if r["status"] == "deferred")}
    tb = manifest.get("tier_b")
    if tb:
        summary["tier_b"] = {f"{e['kind']}:{e['split']}": 0 for e in tb["entries"]}
        for e in tb["entries"]:
            summary["tier_b"][f"{e['kind']}:{e['split']}"] += 1
        summary["tier_b_refused_attempts"] = sum(len(e["refused_attempts"]) for e in tb["entries"])
    return summary


def write_manifest(out: Path, manifest: Mapping[str, Any]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "MANIFEST.json").write_text(json.dumps(plain(manifest), indent=1, sort_keys=True) + "\n")


def read_manifest(out: Path) -> dict:
    path = Path(out) / "MANIFEST.json"
    if not path.exists():
        raise SystemExit(f"{path}: run the tier-a stage first")
    return json.loads(path.read_text())


# Stage: Tier B recipe.

PRIOR = T.SurrogatePrior()


def tier_b_slots(manifest: Mapping[str, Any], counts: Mapping[tuple[str, str], int] = TIER_B_COUNTS) -> list[dict]:
    """The recipe's slots: kind, split, index, the space each draws over and its candidate seeds (fixed per slot)."""
    kept = [r for r in manifest["tier_a"] if r["status"] == "kept"]
    files = {r["id"]: r["file"] for r in kept}
    by_side: dict[str, dict[str, list[str]]] = {}
    for r in kept:
        by_side.setdefault(r["split"], {}).setdefault(r["family"], []).append(r["id"])
    slots = []
    for (kind, split), n in sorted(counts.items()):
        for i in range(n):
            label = f"tier_b:{kind}:{split}:{i}"
            space = "patchtst"
            if kind == "tier_a":
                families = sorted(by_side.get(split, {}))
                if not families:
                    break
                rng = np.random.default_rng(derive_seed(f"{label}:space"))
                family = families[int(rng.integers(len(families)))]
                ids = sorted(by_side[split][family])
                space = ids[int(rng.integers(len(ids)))]
            prefix = "tbp" if kind == "patchtst" else "tba"
            slots.append({"kind": kind, "split": split, "index": i, "space": space, "space_file": files.get(space),
                          "table_id": f"{prefix}-{'t' if split == 'train' else 'v'}-{i:04d}",
                          "seeds": [derive_seed(f"{label}:seed:{a}") for a in range(TIER_B_ATTEMPTS)]})
    return slots


def _space(name: str, file: str | None) -> T.Space:
    """The PatchTST feasible space, or a Tier A table's space (cached per worker)."""
    cache = _WORKER.setdefault("cache", {})
    if name not in cache:
        cache[name] = T.patchtst_space() if name == "patchtst" else load_table(Path(_WORKER["out"]) / file).space
    return cache[name]


def make_surrogate(slot: Mapping[str, Any], seed: int) -> T.Table:
    return T.surrogate_table(_space(slot["space"], slot.get("space_file")), int(seed), slot["table_id"], PRIOR,
                             description="Tier B surrogate (rl4 recipe v1)")


def check_slot(slot: Mapping[str, Any]) -> dict:
    """Generate the slot's surrogate at its first seed the guard accepts; record every refused seed."""
    guard: G.HeldOutGuard = _WORKER["guard"]
    refused = []
    for seed in slot["seeds"]:
        table = make_surrogate(slot, seed)
        reason = id_reason(table.table_id) or guard.reason(table)
        if reason:
            refused.append({"seed": seed, "reason": reason, "reason_class": reason_class(reason)})
            continue
        space = table.space
        return {"kind": slot["kind"], "split": slot["split"], "index": slot["index"], "table_id": slot["table_id"],
                "space": slot["space"], "space_file": slot.get("space_file"), "space_digest": space_digest(space),
                "seed": int(seed),
                "refused_attempts": refused, "configs": len(space), "fields": len(space.fields),
                "seeds_per_config": int(table.params["seeds"]), "full_run_epochs": table.full_run_epochs,
                "n_diverged": table.n_diverged, "content_digest": table.content_digest(),
                "guard_values": value_summary(table, guard.fingerprints)}
    raise RuntimeError(f"{slot['table_id']}: every candidate seed was refused: {refused[-1]['reason']}")


def stage_tier_b(args: argparse.Namespace) -> dict:
    start = time.time()
    out = Path(args.out)
    manifest = read_manifest(out)
    counts = TIER_B_COUNTS if not args.tier_b_scale else {k: max(1, int(round(v * args.tier_b_scale)))
                                                           for k, v in TIER_B_COUNTS.items()}
    slots = tier_b_slots(manifest, counts)
    held = manifest["held_out"]["hpob_meta_test"]
    guard_args = {"external_manifest": str(Path(args.external) / "MANIFEST.json"), "refuse_sha256": [held["sha256"]],
                  "allow_unstated": bool(manifest["rules"]["allow_unstated_metric"])}
    held_args = {"test_ids": held["space_tasks"], "test_sha256": held["sha256"], "rule": held["rule"]}
    entries = _map(check_slot, slots, args.workers, (guard_args, held_args, str(out)), chunksize=8)
    manifest["tier_b"] = {
        "git": git_label(), "generator": "leaguetst.rl4.tables.surrogate_table", "prior": asdict(PRIOR), "counts":
            {f"{k}:{s}": n for (k, s), n in sorted(counts.items())},
        "attempts_per_slot": TIER_B_ATTEMPTS, "seed_rule": "seed of slot (kind, split, i), attempt a = "
                                                          "derive_seed('tier_b:<kind>:<split>:<i>:seed:<a>')",
        "space_rule": "PatchTST feasible space (tables.patchtst_space), or a Tier A table's space on the same side "
                      "of the split, drawn family first then table by derive_seed('tier_b:tier_a:<split>:<i>:space')",
        "entries": entries, "patchtst_space_digest": space_digest(T.patchtst_space()),
        "never_fitted_to": "ETTh1 or ILI: the prior is tables.SurrogatePrior's fixed defaults",
        "note": "Tier A spaces are drawn among the families kept in this manifest; admitting a deferred family "
                "later is a new build (the tier-a stage rewrites the manifest), so this recipe stays as written",
    }
    manifest["timing"]["tier_b_seconds"] = round(time.time() - start, 1)
    manifest["summary"] = summarise(manifest, out)
    write_manifest(out, manifest)
    print(f"[tier-b] {len(entries)} entries, {manifest['summary']['tier_b_refused_attempts']} refused seeds "
          f"({time.time() - start:.0f} s)", flush=True)
    return manifest


def tier_b_table(entry: Mapping[str, Any], check: bool = True) -> T.Table:
    """Regenerate a recipe entry (inside a worker initialised with the output folder)."""
    table = make_surrogate(entry, entry["seed"])
    if check and table.content_digest() != entry["content_digest"]:
        raise ValueError(f"{entry['table_id']}: regenerated digest differs from the recipe")
    return table


# Stage: teacher episodes.

def reward_spec(budget: float):
    """The registered MAIN_V4 reward; budget-25 searches pick at 25 only."""
    from leaguetst.rl4 import objective

    spec = objective.MAIN_V4.reward
    return spec if float(budget) == max(spec.pick_budgets) else replace(spec, pick_budgets=(float(budget),))


def teacher_plan(manifest: Mapping[str, Any], groups: int = TEACHER_GROUPS) -> list[dict]:
    """One group per distinct training-side table (never a repeat): n_A = min(training Tier A tables,
    max(round(share x groups), groups - Tier B training entries)) Tier A tables (all of them when the target exceeds
    the pool, else a seeded draw without replacement), the rest Tier B training entries drawn without replacement;
    the tables are shuffled by the same seed and budgets alternate 25, 50 over that order. Each group has a view
    seed, a core seed and one search seed per member (critic: 500 tables x 4 TPE searches, best 2 kept)."""
    rng = np.random.default_rng(derive_seed("teachers"))
    family = {r["id"]: r["family"] for r in manifest["tier_a"] if r["status"] == "kept"}
    pool_a = sorted(r["id"] for r in manifest["tier_a"] if r["status"] == "kept" and r["split"] == "train")
    pool_b = sorted(e["table_id"] for e in manifest["tier_b"]["entries"] if e["split"] == "train")
    if groups > len(pool_a) + len(pool_b):
        raise SystemExit(f"{groups} teacher tables asked for; the training side holds {len(pool_a) + len(pool_b)}")
    n_a = min(len(pool_a), max(int(round(TEACHER_TIER_A_SHARE * groups)), groups - len(pool_b)))
    chosen_a = pool_a if n_a == len(pool_a) else sorted(pool_a[int(i)] for i in rng.choice(len(pool_a), n_a, replace=False))
    chosen_b = sorted(pool_b[int(i)] for i in rng.choice(len(pool_b), groups - n_a, replace=False))
    items = [("A", t) for t in chosen_a] + [("B", t) for t in chosen_b]
    plan = []
    for g, j in enumerate(rng.permutation(len(items))):
        tier, table_id = items[int(j)]
        plan.append({"group": g, "tier": tier, "family": family.get(table_id, "tier_b"), "table_id": table_id,
                     "budget": TEACHER_BUDGETS[g % len(TEACHER_BUDGETS)],
                     "view_seed": int(rng.integers(2**31 - 1)), "core_seed": int(rng.integers(2**31 - 1)),
                     "members": [{"teacher": name, "seed": int(rng.integers(2**31 - 1))} for name in TEACHER_MEMBERS]})
    return plan


def mark_selected(records: list[dict], keep: int = None) -> None:
    """Mark the best ``keep`` episodes of each table by terminal return, ties by episode id (the order of
    leaguetst.rl4.llm.sft.select_episodes, so keep_fraction 0.5 there selects the same rows)."""
    keep = TEACHER_KEEP if keep is None else keep
    by_table: dict[str, list[dict]] = {}
    for rec in records:
        by_table.setdefault(rec["table_id"], []).append(rec)
    for recs in by_table.values():
        ranked = sorted(recs, key=lambda r: (-r["terminal_reward"], r["episode_id"]))
        for i, rec in enumerate(ranked):
            rec["selected"] = i < keep


def make_teacher(name: str):
    return {"tpe": B.OptunaTPE, "re": B.RegularizedEvolution}[name]()


def episode_record(traj: Trajectory, *, group: Mapping[str, Any], member: Mapping[str, Any], episode_id: str,
                   table: T.Table, view: Any) -> dict:
    """One trajectory as one JSON line. Every step's observation is a prefix of the last one's history, so the
    history is stored once and each step keeps its length; ``trajectory_steps`` rebuilds the per-step rows."""
    steps = traj.steps
    last: Observation = steps[-1][0] if steps else None
    history = list(last.history) if last is not None else []
    rows = []
    for i, (obs, out) in enumerate(steps):
        n = len(obs.history)
        if list(obs.history) != history[:n]:
            raise RuntimeError(f"{episode_id}: step {i}'s history is not a prefix of the last one's")
        rows.append({"step": i, "budget_used": float(obs.budget_used), "n_history": n,
                     "proposals": [plain(dict(c)) for c in out.proposals],
                     "step_reward": float(traj.step_rewards[i]) if i < len(traj.step_rewards) else 0.0})
    first = steps[0][0] if steps else None
    return {
        "episode_id": episode_id, "teacher": member["teacher"], "teacher_seed": member["seed"],
        "group": group["group"], "group_seed_rule": "Core.teacher_episode(group_seed = teacher_seed)",
        "view_seed": group["view_seed"], "core_seed": group["core_seed"], "budget": group["budget"], "k": TEACHER_K,
        "table_id": traj.table_id, "table": table.table_id, "tier": group["tier"], "family": group["family"],
        "split": "train", "content_digest": table.content_digest(),
        "view": {"anonymised": bool(view.anonymised), "order": view.order,
                 "names": dict(zip(view.real_fields, view.names)),
                 "labels": {f: [[plain(v), plain(lab)] for v, lab in m.items()] for f, m in zip(view.real_fields, view.to_label)}},
        "fields": {n: plain(list(d)) for n, d in (first.fields.items() if first is not None else [])},
        "budget_total": float(first.budget_total) if first is not None else float(group["budget"]),
        "full_run_epochs": int(table.full_run_epochs), "partial_allowed": bool(getattr(first, "partial_allowed", False)),
        "anonymised": bool(first.anonymised) if first is not None else False,
        "history": [[plain(dict(c)), float(s), float(e)] for c, s, e in history],
        "steps": rows, "terminal_reward": float(traj.terminal_reward), "epochs_charged": float(traj.epochs_charged),
    }


def trajectory_steps(record: Mapping[str, Any]) -> list[dict]:
    """The per-step rows of leaguetst.rl4.llm.sft.episode_rows (one row per step, full observation each)."""
    rows = []
    for s in record["steps"]:
        obs = {"table_id": record["table_id"], "fields": record["fields"],
               "history": record["history"][:s["n_history"]], "budget_used": s["budget_used"],
               "budget_total": record["budget_total"], "anonymised": record["anonymised"]}
        rows.append({"teacher": record["teacher"], "episode_id": record["episode_id"], "table_id": record["table_id"],
                     "step": s["step"], "terminal_return": record["terminal_reward"],
                     "k": max(len(s["proposals"]), 1), "observation": obs, "proposals": s["proposals"]})
    return rows


def load_trajectories(path: str | Path) -> list[Trajectory]:
    """interfaces.Trajectory objects (with interfaces.Observation steps) from a teacher JSONL file."""
    out = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        steps = []
        for s in rec["steps"]:
            hist = [(dict(c), float(v), float(e)) for c, v, e in rec["history"][:s["n_history"]]]
            obs = Observation(rec["table_id"], {f: list(d) for f, d in rec["fields"].items()}, hist,
                              float(s["budget_used"]), float(rec["budget_total"]), bool(rec["anonymised"]))
            steps.append((obs, StepOutput([dict(c) for c in s["proposals"]])))
        out.append(Trajectory(rec["table_id"], steps, float(rec["terminal_reward"]),
                              [float(s["step_reward"]) for s in rec["steps"]], float(rec["epochs_charged"])))
    return out


def _load_training_table(group: Mapping[str, Any]) -> T.Table:
    lookup = _WORKER["lookup"]
    info = lookup[group["table_id"]]
    if info.get("split") != "train":
        raise RuntimeError(f"{group['table_id']} is not a training-side table")
    if group["tier"] == "A":
        table = load_table(Path(_WORKER["out"]) / info["file"])
        if table.content_digest() != info["content_digest"]:
            raise RuntimeError(f"{group['table_id']}: digest differs from the manifest")
    else:
        table = tier_b_table(info)
    reason = _WORKER["held"].reason(table)
    if reason:
        raise RuntimeError(f"{group['table_id']}: {reason}")
    return table


def run_group(group: Mapping[str, Any]) -> list[dict]:
    """A group's teacher searches through Core (guard check, view, replay.Oracle accounting, MAIN_V4 reward)."""
    table = _load_training_table(group)
    preset = types.SimpleNamespace(name=f"teacher_b{int(group['budget'])}", reward=reward_spec(group["budget"]),
                                   league=None)
    core = C.Core(lambda n, update, rng: [table], [], _WORKER["guard"], preset, seed=group["core_seed"])
    [shown] = core.training_tables(1, 0, np.random.default_rng(group["view_seed"]))
    view = core.view_of(shown)
    out = []
    for j, member in enumerate(group["members"]):
        traj = core.teacher_episode(shown, make_teacher(member["teacher"]), member["seed"], k=TEACHER_K)
        episode_id = f"g{group['group']:04d}-{j}-{member['teacher']}-b{int(group['budget'])}"
        out.append(episode_record(traj, group=group, member=member, episode_id=episode_id, table=table, view=view))
    return out


def _init_teacher_worker(guard_args: dict, held_args: dict, out: str, lookup: dict) -> None:
    _init_worker(guard_args, held_args, out)
    _WORKER["lookup"] = lookup


def stage_teachers(args: argparse.Namespace) -> dict:
    start = time.time()
    out = Path(args.out)
    manifest = read_manifest(out)
    if "tier_b" not in manifest:
        raise SystemExit("run the tier-b stage first")
    groups = args.teacher_groups or TEACHER_GROUPS
    plan = teacher_plan(manifest, groups)
    lookup = {r["id"]: {"file": r["file"], "split": r["split"], "content_digest": r["content_digest"]}
              for r in manifest["tier_a"] if r["status"] == "kept"}
    lookup.update({e["table_id"]: {**e} for e in manifest["tier_b"]["entries"]})
    held = manifest["held_out"]["hpob_meta_test"]
    guard_args = {"external_manifest": str(Path(args.external) / "MANIFEST.json"), "refuse_sha256": [held["sha256"]],
                  "allow_unstated": bool(manifest["rules"]["allow_unstated_metric"])}
    held_args = {"test_ids": held["space_tasks"], "test_sha256": held["sha256"], "rule": held["rule"]}
    init = (guard_args, held_args, str(out), lookup)
    results = []
    if args.workers <= 1:
        _init_teacher_worker(*init)
        results = [run_group(g) for g in plan]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=args.workers, initializer=_init_teacher_worker, initargs=init) as pool:
            for i, group in enumerate(pool.imap(run_group, plan, chunksize=1), 1):
                results.append(group)
                if i % 25 == 0 or i == len(plan):
                    print(f"[teachers] {i}/{len(plan)} groups ({time.time() - start:.0f} s)", flush=True)
    records = [rec for group in results for rec in group]
    label = git_label()
    for rec in records:
        rec["git"] = label
    mark_selected(records)
    path = out / "episodes" / "teacher_episodes.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(dumps(rec) + "\n" for rec in records))
    chosen = out / "episodes" / "teacher_episodes_selected.jsonl"
    chosen.write_text("".join(dumps(rec) + "\n" for rec in records if rec["selected"]))
    counts: dict[str, int] = {}
    for rec in records:
        key = f"{rec['teacher']}:b{int(rec['budget'])}:{rec['tier']}{':selected' if rec['selected'] else ''}"
        counts[key] = counts.get(key, 0) + 1
    manifest["teachers"] = {
        "git": label, "rl4_sha256": rl4_digests(),
        "file": str(path.relative_to(out)), "sha256": sha256_file(path), "bytes": path.stat().st_size,
        "selected_file": str(chosen.relative_to(out)), "selected_sha256": sha256_file(chosen),
        "selected_bytes": chosen.stat().st_size, "selected": sum(r["selected"] for r in records),
        "keep_rule": f"best {TEACHER_KEEP} of each table's {len(TEACHER_MEMBERS)} searches by terminal return, ties "
                     "by episode id (as leaguetst.rl4.llm.sft.select_episodes with keep_fraction 0.5)",
        "episodes": len(records), "groups": len(plan), "members": list(TEACHER_MEMBERS),
        "budgets": list(TEACHER_BUDGETS), "k": TEACHER_K, "tier_a_share": TEACHER_TIER_A_SHARE,
        "counts": counts, "tables": len({g["table_id"] for g in plan}), "plan_seed": derive_seed("teachers"),
        "tables_by_family": {f: sum(g["family"] == f for g in plan) for f in sorted({g["family"] for g in plan})},
        "plan": plan, "steps": sum(len(r["steps"]) for r in records),
        "reward": {"preset": "leaguetst.rl4.objective.MAIN_V4", "fields": asdict(reward_spec(50.0)),
                   "budget_25_pick_budgets": [25.0]},
        "teachers": {"tpe": "leaguetst.rl4.baselines.OptunaTPE() (multivariate, 10 startup)"},
        "ruling": "attempt-4 critic: 2,000 TPE teacher episodes as 500 training tables x 4 episodes, best 2 per table",
        "path": "leaguetst.rl4.core.Core.teacher_episode (env.Episode on replay.Oracle; 64-step cap; idle limit 8)",
        "pool": "training-side Tier A tables and Tier B training entries only (never meta-validation, HPO-B "
                "meta-test, ETTh1 or ILI)",
    }
    manifest["timing"]["teachers_seconds"] = round(time.time() - start, 1)
    write_manifest(out, manifest)
    print(f"[teachers] {len(records)} episodes in {len(plan)} groups ({time.time() - start:.0f} s)", flush=True)
    return manifest


# Stage: verify.

def _verify_a(item: tuple[str, str]) -> str | None:
    path, digest = item
    table = load_table(Path(_WORKER["out"]) / path)
    return None if table.content_digest() == digest else f"{path}: digest differs"


def _verify_b(entry: Mapping[str, Any]) -> str | None:
    try:
        tier_b_table(entry)
    except ValueError as error:
        return str(error)
    return None


def stage_verify(args: argparse.Namespace) -> dict:
    start = time.time()
    out = Path(args.out)
    manifest = read_manifest(out)
    held = manifest["held_out"]["hpob_meta_test"]
    guard_args = {"external_manifest": str(Path(args.external) / "MANIFEST.json"), "refuse_sha256": [held["sha256"]],
                  "allow_unstated": bool(manifest["rules"]["allow_unstated_metric"])}
    held_args = {"test_ids": held["space_tasks"], "test_sha256": held["sha256"], "rule": held["rule"]}
    kept = [r for r in manifest["tier_a"] if r["status"] == "kept"]
    problems = []
    for r in kept:
        if sha256_file(out / r["file"]) != r["file_sha256"]:
            problems.append(f"{r['file']}: file sha256 differs")
    problems += [p for p in _map(_verify_a, [(r["file"], r["content_digest"]) for r in kept], args.workers,
                                 (guard_args, held_args, str(out)), chunksize=4) if p]
    entries = manifest.get("tier_b", {}).get("entries", [])
    problems += [p for p in _map(_verify_b, entries, args.workers, (guard_args, held_args, str(out)), chunksize=8) if p]
    teachers = manifest.get("teachers")
    if teachers and sha256_file(out / teachers["file"]) != teachers["sha256"]:
        problems.append("teacher episodes: file sha256 differs")
    if teachers and sha256_file(out / teachers["selected_file"]) != teachers["selected_sha256"]:
        problems.append("selected teacher episodes: file sha256 differs")
    manifest["verify"] = {"git": git_label(), "tier_a_tables": len(kept), "tier_b_entries": len(entries),
                          "problems": problems,
                          "passed": not problems, "seconds": round(time.time() - start, 1)}
    write_manifest(out, manifest)
    print(f"[verify] {len(kept)} Tier A tables, {len(entries)} Tier B entries: "
          f"{'PASS' if not problems else 'FAIL ' + str(problems[:5])}", flush=True)
    if problems:
        raise SystemExit(1)
    return manifest


def write_summary_md(out: Path) -> None:
    """A short human-readable summary next to the manifest (every number from MANIFEST.json)."""
    m = read_manifest(out)
    s = summarise(m, out)
    lines = ["# rl4 tables v1 (generated by scripts/rl4_build_tables.py; numbers from MANIFEST.json)", "",
             f"git {m['git']}; guard fingerprints sha256 {m['guard_fingerprint_sha256']}", "",
             "| family | candidates | kept | train | meta_val | refused | dropped |", "|---|---|---|---|---|---|---|"]
    for fam, p in sorted(s["per_family"].items()):
        if "deferred" in p:
            lines.append(f"| {fam} | {p['deferred']} | | | | | |")
            continue
        lines.append(f"| {fam} | {p['candidates']} | {p['kept']} | {p['train']} | {p['meta_val']} | "
                     f"{p['refused']} {p['refused_by'] or ''} | {p['dropped']} {p['dropped_by'] or ''} |")
    lines += ["", f"Refusals by reason: {s['refusals_by_reason']}", f"Drops by reason: {s['drops_by_reason']}",
              f"Tier A bytes on disk: {s['tier_a_bytes']}"]
    if "tier_b" in s:
        lines.append(f"Tier B entries: {s['tier_b']}; refused seeds: {s['tier_b_refused_attempts']}")
    if "teachers" in m:
        t = m["teachers"]
        lines.append(f"Teacher episodes: {t['episodes']} in {t['groups']} groups on {t['tables']} tables "
                     f"({t['tables_by_family']}); {t['selected']} selected ({t['keep_rule']}); {t['counts']}; "
                     f"{t['bytes']} bytes, selected {t['selected_bytes']} bytes")
    if "verify" in m:
        lines.append(f"Verify: {'PASS' if m['verify']['passed'] else 'FAIL'}")
    lines.append(f"Timing (s): {m['timing']}")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")


# Command line.

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("tier-a", "tier-b", "teachers", "verify", "all"))
    parser.add_argument("--external", default=str(EXTERNAL_ROOT), help="the external data folder")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="where tables and episodes go (outside the repo)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--families", nargs="*", choices=FAMILIES, default=None)
    parser.add_argument("--limit", type=int, default=0, help="at most N candidates per file (smoke runs)")
    parser.add_argument("--tier-b-scale", type=float, default=0.0, help="scale the recipe counts (smoke runs)")
    parser.add_argument("--teacher-groups", type=int, default=0, help="teacher groups (default 500)")
    parser.add_argument("--note", action="append", default=[],
                        help="a disclosure or decision to record verbatim in the manifest's notes (repeatable)")
    parser.add_argument("--hpob-heldout", choices=HPOB_RULES, default="tasks",
                        help="tasks (default): refuse every table on a meta-test task id; pairs: HPO-B's official "
                             "pair split (only by a dated decision)")
    parser.add_argument("--allow-unstated-metric", action="store_true",
                        help="admit tables whose metric split is unstated (only by a dated decision)")
    args = parser.parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    if out == ROOT or ROOT in out.parents:
        raise SystemExit(f"{out} is inside the repository; tables and episodes stay outside it")
    args.out = str(out)
    stages = ("tier-a", "tier-b", "teachers", "verify") if args.stage == "all" else (args.stage,)
    for stage in stages:
        {"tier-a": stage_tier_a, "tier-b": stage_tier_b, "teachers": stage_teachers, "verify": stage_verify}[stage](args)
        write_summary_md(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
