"""Config subsets and Slurm job specs for external tables.

Subsets are nested sub-grids of the 2,368 feasible configs (leaguetst.search.configs_by_id). Each holds
every one of the 74 architectures (patch length, stride, layers, width, ff ratio) equally often:

* pilot (74): n_heads 4, dropout 0.2, instance norm on; one config per architecture;
* s296: n_heads 4, dropout 0.0 or 0.2, instance norm on or off;
* s592: n_heads 4, dropout 0.0, 0.1, 0.2 or 0.3, instance norm on or off;
* all: the 2,368 configs.

n_heads is PatchTST/42's 4. Since pilot is inside s296, s296 inside s592 and s592 inside all, a record
trained for a smaller subset is also a record of every larger one.

A spec packs configs into shards, one Slurm array task each. A table spec holds one shape (long or
short) so that one time limit fits every shard, and puts at least MIN_PER_TASK (100) configs in every
shard; the pilot spec puts the 74 pilot configs of one of the split's three pilot tasks in each shard,
always logs wall time per config, and is refused above PILOT_SU_CAP. Configs are dealt to a task's shards
round robin in grid order, so every shard gets a similar mix of cheap and costly configs. The spec pins
the committed split's digest (leaguetst.external.split), each task's side, manifest digest and the
audited recipe; the runner refuses a split, task folder or recipe that differs, and a task outside the
split never gets a spec.

``check_runs`` applies the pilot's pass criteria to fetched records (docs/external_tables.md).

A40 (RQ3X) adds two subsets for its own items, planned by ``plan_rq3x_spec`` on family tasks only: y16, the 32
yardstick config ids of configs/rq3x.json (R6), and pt42, PatchTST/42's yaml config with instance_norm true and
false under recipe(<reference>, 100, 100), one shard of 2 configs x the seeds per task (R5; MIN_PER_TASK applies
to table specs only). Every RQ3X spec pins MIG (R7), and the bookings of all RQ3X_Y16 and RQ3X_PT42 specs plus
one relaunch stay within configs/rq3x.json's su_cap_booked (R9).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from leaguetst.external.split import side_of, split_digest
from leaguetst.external.tasks import MANIFEST_NAME, VALUES_FILE, check_task
from leaguetst.search import configs_by_id
from leaguetst.table import TABLE_EPOCHS, TABLE_PATIENCE, recipe
from leaguetst.utils import sha256_file
from leaguetst.utils.githash import COMMIT

SPEC_KIND = "leaguetst_external_table_spec"
ARCH_FIELDS = ("patch_len", "stride", "n_layers", "d_model", "ff_ratio")
SUBSETS: dict[str, dict[str, tuple[Any, ...]]] = {
    "pilot": {"n_heads": (4,), "dropout": (0.2,), "instance_norm": (True,)},
    "s296": {"n_heads": (4,), "dropout": (0.0, 0.2), "instance_norm": (True, False)},
    "s592": {"n_heads": (4,), "dropout": (0.0, 0.1, 0.2, 0.3), "instance_norm": (True, False)},
    "all": {},
}
SUBSET_SIZES = {"pilot": 74, "s296": 296, "s592": 592, "all": 2368}
MIN_PER_TASK = 100
PILOT_PER_TASK = 74

# Planning estimates only, replaced by the pilot's measured times: slice seconds per config on one
# A100 1g.5gb MIG slice from the PICK_E4B jobs (ETTh1 T=336 for long, ILI T=24 for short), Slurm task
# start-up seconds (the upper end of 110 to 200 s), the MIG rate in SU per hour, and the margin on the
# time limit.
EST_SECONDS_PER_CONFIG = {"long": 83.0, "short": 18.0}
EST_TASK_START_SECONDS = 200.0
MIG_SU_PER_HOUR = 7.0
GPU_SU_PER_HOUR = {"mig": MIG_SU_PER_HOUR, "a100": 48.0, "h100": 144.0}  # zrun's billing per GPU type
DEFAULT_GPU = "mig"  # tables are launch-bound: a MIG slice is the cheapest per config
TIME_MARGIN = 1.5
PILOT_SU_CAP = 75.0  # the owner's approval for the external pilot on MIG slices (5 Dec)


def subset_ids(subset: str) -> list[str]:
    """Config ids of a subset, in grid order (y16: the 32 yardstick ids of configs/rq3x.json, A40 R6)."""
    if subset == "y16":
        return yardstick_ids()
    if subset not in SUBSETS:
        raise ValueError(f"subset {subset!r} is not one of {sorted(SUBSETS)}")
    rule = SUBSETS[subset]
    ids = [cid for cid, c in configs_by_id().items() if all(getattr(c, f) in values for f, values in rule.items())]
    if len(ids) != SUBSET_SIZES[subset]:
        raise AssertionError(f"subset {subset} has {len(ids)} configs, expected {SUBSET_SIZES[subset]}")
    return ids


def architecture(config_id: str) -> tuple:
    """The architecture fields of a config."""
    config = configs_by_id()[config_id]
    return tuple(getattr(config, f) for f in ARCH_FIELDS)


def deal(ids: list[str], n_shards: int) -> list[list[str]]:
    """Round-robin split of ``ids`` into ``n_shards`` lists."""
    return [ids[i::n_shards] for i in range(n_shards)]


def time_limit(seconds: float) -> str:
    """HH:MM:SS, rounded up to a quarter hour."""
    quarters = max(1, math.ceil(seconds / 900))
    minutes = quarters * 15
    return f"{minutes // 60:02d}:{minutes % 60:02d}:00"


def plan_spec(
    item: str,
    task_dirs: Iterable[str | Path],
    subset: str,
    seed: int,
    split: dict[str, Any],
    per_task: int = MIN_PER_TASK,
    log_timing: bool = False,
    allow_ett2: bool = False,
    gpu: str = DEFAULT_GPU,
) -> dict[str, Any]:
    """A job spec for ``subset`` on every task in ``task_dirs`` at one seed.

    Every task must be in the committed ``split``; the spec pins the split's digest and each task's side.
    A table spec holds one shape. The pilot spec holds exactly the split's three pilot tasks (any shapes)
    and is refused when its worst case passes PILOT_SU_CAP. ``gpu`` (MIG by default) is pinned in the spec; its
    billing sets the worst case, and the runner refuses a device of another type.
    """
    if gpu not in GPU_SU_PER_HOUR:
        raise ValueError(f"gpu {gpu!r} is not one of {sorted(GPU_SU_PER_HOUR)}")
    check_split_shape(split)
    ids = subset_ids(subset)
    if subset == "pilot":
        per_task, log_timing = PILOT_PER_TASK, True
    elif per_task < MIN_PER_TASK:
        raise ValueError(f"a table spec packs at least {MIN_PER_TASK} configs per Slurm task, not {per_task}")
    tasks: dict[str, dict[str, Any]] = {}
    shards: list[dict[str, Any]] = []
    for task_dir in task_dirs:
        task_dir = Path(task_dir)
        name = task_dir.name
        side = side_of(split, name)  # before the folder is read: a task outside the split gets no spec
        manifest = check_task(task_dir, allow_ett2)
        if manifest["task"] != name:
            raise ValueError(f"{task_dir} holds task {manifest['task']}")
        if name in tasks:
            raise ValueError(f"task {name} is listed twice")
        tasks[name] = {
            "shape": manifest["shape"],
            "side": side,
            "input_len": int(manifest["input_len"]),
            "horizon": int(manifest["horizon"]),
            "recipe_dataset": manifest["recipe_dataset"],
            "manifest_sha256": sha256_file(task_dir / MANIFEST_NAME),
            "ablation_only": bool(manifest.get("ablation_only")),
            "training": recipe(manifest["recipe_dataset"], epochs=TABLE_EPOCHS, patience=TABLE_PATIENCE),
        }
        n_shards = max(1, len(ids) // per_task)
        for part in deal(ids, n_shards):
            shards.append({"index": len(shards), "task": name, "config_ids": part})
    if not tasks:
        raise ValueError("no task given")
    shapes = sorted({t["shape"] for t in tasks.values()})
    if subset == "pilot":
        pilot = list((split.get("pilot") or {}).get("tasks", []))
        if sorted(tasks) != sorted(pilot):
            raise ValueError(f"the pilot spec holds the split's pilot tasks {pilot}, not {sorted(tasks)}")
    elif len(shapes) != 1:
        raise ValueError(f"a table spec holds one shape (one time limit fits every shard); got {shapes}")
    seconds = max(TIME_MARGIN * (len(s["config_ids"]) * EST_SECONDS_PER_CONFIG[tasks[s["task"]]["shape"]]
                                 + EST_TASK_START_SECONDS) for s in shards)
    limit = time_limit(seconds)
    hours = int(limit[:2]) + int(limit[3:5]) / 60
    worst = round(len(shards) * hours * GPU_SU_PER_HOUR[gpu], 1)
    if subset == "pilot" and worst > PILOT_SU_CAP:
        raise ValueError(f"the pilot's worst case {worst} SU on {gpu} passes the approved cap of {PILOT_SU_CAP} SU")
    return {
        "kind": SPEC_KIND,
        "item": item,
        "subset": subset,
        "seed": int(seed),
        "shape": shapes[0] if len(shapes) == 1 else "mixed",
        "n_configs_per_task": len(ids),
        "per_task_min": per_task,
        "log_timing": bool(log_timing),
        "allow_ett2_ablation": bool(allow_ett2),
        "gpu": gpu,
        "split": {"sha256": split_digest(split), "seed": int(split["seed"])},
        "tasks": tasks,
        "shards": shards,
        "array_size": len(shards),
        "estimate": {
            "basis": "planning estimate from the PICK_E4B MIG jobs; replace with the pilot's timing logs",
            "su_per_hour": GPU_SU_PER_HOUR[gpu],
            "seconds_per_config": {s: EST_SECONDS_PER_CONFIG[s] for s in shapes},
            "largest_shard": max(len(s["config_ids"]) for s in shards),
            "suggested_time": limit,
            "worst_case_su": worst,
        },
    }


def check_split_shape(split: dict[str, Any]) -> None:
    """Refuse a split section without the fields a spec pins."""
    missing = [k for k in ("seed", "per_stratum", "groups", "train", "held_out") if k not in (split or {})]
    if missing:
        raise ValueError(f"no committed split (fields {missing} missing); draw it with leaguetst.external.split first")


def load_spec(path: str | Path) -> dict[str, Any]:
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    if spec.get("kind") != SPEC_KIND:
        raise ValueError(f"{path} is not an external table spec")
    return spec


def shard_job(
    spec: dict[str, Any], index: int, tasks_root: str | Path, split: dict[str, Any], device_label: str = "",
) -> tuple[dict[str, Any], list[tuple[str, dict]]]:
    """The worker job and the (config_id, model_config) entries of one shard, after every check.

    Refuses a device whose zrun label (``ZRUN_DEVICE_LABEL``, such as mig-1g.5gb) is not the spec's GPU
    type, a split other than the one the spec pinned, a task folder whose manifest differs from the one
    the spec pinned, a task the guard denies, a recipe other than the audited table recipe, and a config
    outside the spec's subset.
    """
    gpu = spec.get("gpu", DEFAULT_GPU)
    if device_label and not device_label.lower().startswith(gpu):
        raise ValueError(f"the spec runs on {gpu}; this task got {device_label}")
    if str(spec.get("item", "")).startswith("RQ3X_") and gpu != "mig":
        raise ValueError("every RQ3X spec pins MIG (A40 R7)")
    if not 0 <= index < len(spec["shards"]):
        raise ValueError(f"shard {index} is outside 0..{len(spec['shards']) - 1}")
    shard = spec["shards"][index]
    name = shard["task"]
    task = spec["tasks"][name]
    check_split_shape(split)
    if split_digest(split) != spec.get("split", {}).get("sha256"):
        raise ValueError("the config's split differs from the one the spec pinned; a split never changes once a spec exists")
    if side_of(split, name) != task.get("side"):
        raise ValueError(f"task {name} is on side {side_of(split, name)} of the split, the spec says {task.get('side')}")
    task_dir = Path(tasks_root) / name
    allow_ett2 = bool(spec.get("allow_ett2_ablation", False))
    check_task(task_dir, allow_ett2)
    digest = sha256_file(task_dir / MANIFEST_NAME)
    if digest != task["manifest_sha256"]:
        raise ValueError(f"{task_dir}: manifest SHA-256 {digest[:12]} is not the one the spec pinned")
    if spec["subset"] == "pt42":
        return pt42_shard_job(spec, shard, task, task_dir, allow_ett2)
    audited = recipe(task["recipe_dataset"], epochs=TABLE_EPOCHS, patience=TABLE_PATIENCE)
    if task["training"] != audited:
        raise ValueError(f"task {name}: the spec's training settings are not the audited table recipe {audited}")
    allowed = set(subset_ids(spec["subset"]))
    outside = [c for c in shard["config_ids"] if c not in allowed]
    if outside:
        raise ValueError(f"shard {index}: configs outside subset {spec['subset']}: {outside[:5]}")
    table = configs_by_id()
    entries = [(cid, table[cid].to_dict()) for cid in shard["config_ids"]]
    job = {"item": spec["item"], "dataset": name, "horizon": task["horizon"], "seed": int(spec["seed"]),
           "training": audited, "task_dir": str(task_dir), "allow_ett2_ablation": allow_ett2,
           "workers": 1, "threads_per_worker": 4}
    return job, entries


def sacct_su(paths: Iterable[str | Path]) -> dict[int, float]:
    """SU per Slurm array index (billing x elapsed seconds / 3600, relaunches summed) from zaratan_sacct.json files."""
    out: dict[int, float] = defaultdict(float)
    for path in paths:
        for rows in json.loads(Path(path).read_text(encoding="utf-8")).values():
            for row in rows:
                job = str(row.get("JobID", ""))
                if "." in job or "_" not in job or not job.rsplit("_", 1)[1].isdigit():
                    continue
                out[int(job.rsplit("_", 1)[1])] += float(row["billing"]) * float(row["elapsed"]) / 3600
    return dict(out)


def summarize_timing(
    paths: Iterable[str | Path], summaries: Iterable[str | Path] = (), sacct: Iterable[str | Path] = (),
) -> dict[str, Any]:
    """Cost per task from pilot timing logs, and the SU it implies for each subset on MIG slices.

    ``summaries`` are the shard summary files the runner writes; their start-up seconds (process start
    to the first config) are spread over the configs of a table shard of MIN_PER_TASK configs. With
    zrun's ``zaratan_sacct.json`` files the measured SU of each shard (billing x elapsed) is reported
    beside the estimate, per task and per config.
    """
    lines = defaultdict(list)
    for path in paths:
        for text in Path(path).read_text(encoding="utf-8").splitlines():
            if text.strip():
                line = json.loads(text)
                lines[line["task"]].append(line)
    startup = defaultdict(list)
    shard_task: dict[int, str] = {}
    for path in summaries:
        summary = json.loads(Path(path).read_text(encoding="utf-8"))
        startup[summary["task"]].append(float(summary["startup_seconds"]))
        if "shard" in summary:
            shard_task[int(summary["shard"])] = summary["task"]
    measured: dict[str, float] = defaultdict(float)
    for index, su in sacct_su(sacct).items():
        if index in shard_task:
            measured[shard_task[index]] += su
    out = {}
    for task, rows in sorted(lines.items()):
        wall = sum(r["wall_seconds"] for r in rows) / len(rows)
        start = sum(startup[task]) / len(startup[task]) if startup[task] else EST_TASK_START_SECONDS
        per_config = wall + start / MIN_PER_TASK
        su = per_config * MIG_SU_PER_HOUR / 3600
        out[task] = {
            "configs": len(rows),
            "mean_wall_seconds": round(wall, 2),
            "mean_epochs": round(sum(r["epochs_run"] for r in rows) / len(rows), 2),
            "startup_seconds": round(start, 1),
            "devices": sorted({r.get("device_label") or r.get("gpu") or "" for r in rows}),
            "su_per_config_mig": round(su, 4),
            "su_per_table_mig": {s: round(su * n, 1) for s, n in SUBSET_SIZES.items()},
            "note": "pilot configs only (n_heads 4, dropout 0.2, instance norm on); a table's cost scales with its "
                    "mean epochs, which may differ for instance norm off",
        }
        if task in measured:
            out[task]["measured_su"] = round(measured[task], 3)
            out[task]["measured_su_per_config"] = round(measured[task] / len(rows), 4)
    return out


PILOT_CHECKS = ("complete", "finite_val_mse", "recipe", "git_hash", "no_test_rows", "su_reported")


def check_runs(spec: dict[str, Any], runs_dir: str | Path, tasks_root: str | Path) -> dict[str, Any]:
    """The pilot's pass criteria on fetched records (docs/external_tables.md), one verdict per check.

    complete: every config of every shard has a record and none failed. finite_val_mse: the best and
    every per-epoch validation MSE are finite, the curve has one entry per epoch run and its minimum is
    the best. recipe: the spec's and every record's training settings are the audited table recipe, with
    the task's input length and horizon. git_hash: every record carries one clean 40-character commit.
    no_test_rows: every record names the pinned task manifest, and each task folder holds only train and
    validation rows (MANIFEST.json and trainval.npy, rows = val_end, test rows counted but not written).
    su_reported: zrun's sacct file gives the measured SU of every shard.
    """
    runs_dir, tasks_root = Path(runs_dir), Path(tasks_root)
    records = {}
    for path in sorted(runs_dir.rglob("records/*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("item") == spec["item"] and int(record.get("seed", -1)) == int(spec["seed"]):
            records[(record["dataset"], record["config_id"])] = record
    expected = [(s["task"], c) for s in spec["shards"] for c in s["config_ids"]]
    problems: dict[str, list[str]] = defaultdict(list)
    problems["complete"] += [f"no record for {k}" for k in expected if k not in records]
    problems["complete"] += [f"failed: {p.name}" for p in sorted(runs_dir.rglob("failed/*.json"))]
    hashes = set()
    for key in expected:
        record = records.get(key)
        if record is None:
            continue
        task = spec["tasks"][key[0]]
        curve = [h.get("val_mse") for h in record.get("history", [])]
        finite = bool(curve) and all(isinstance(v, (int, float)) and math.isfinite(v) for v in curve)
        finite = finite and isinstance(record.get("best_val_mse"), (int, float)) and math.isfinite(record["best_val_mse"])
        whole = (finite and not record.get("diverged") and len(curve) == record.get("epochs_run")
                 and [h.get("epoch") for h in record["history"]] == list(range(1, len(curve) + 1))
                 and 1 <= int(record.get("best_epoch", 0)) <= len(curve)
                 and curve[int(record["best_epoch"]) - 1] == record["best_val_mse"] == min(curve))
        if not whole:
            problems["finite_val_mse"].append(f"{key}: best {record.get('best_val_mse')}, curve of {len(curve)} epochs")
        audited = recipe(task["recipe_dataset"], epochs=TABLE_EPOCHS, patience=TABLE_PATIENCE)
        if record.get("training") != audited or task.get("training") != audited or \
                (record.get("input_len"), record.get("horizon")) != (task["input_len"], task["horizon"]):
            problems["recipe"].append(f"{key}: training settings or window lengths differ from the audited recipe")
        if (record.get("external_task") or {}).get("manifest_sha256") != task["manifest_sha256"]:
            problems["no_test_rows"].append(f"{key}: the record names another task manifest")
        hashes.add(str(record.get("git_hash", "")))
    if len(hashes) > 1 or not all(COMMIT.match(h) for h in hashes):
        problems["git_hash"].append(f"git hashes {sorted(hashes)[:3]}: not one clean 40-character commit")
    allow_ett2 = bool(spec.get("allow_ett2_ablation"))
    for name, task in spec["tasks"].items():
        folder = tasks_root / name
        try:
            manifest = check_task(folder, allow_ett2)
        except (OSError, ValueError) as error:
            problems["no_test_rows"].append(f"{name}: {error}")
            continue
        rows = len(np.load(folder / VALUES_FILE, mmap_mode="r", allow_pickle=False))
        block = manifest["block"]["rows"]
        if sha256_file(folder / MANIFEST_NAME) != task["manifest_sha256"] or not (
                rows == int(manifest["rows"]) == int(manifest["val_end"])
                and int(manifest["test_rows_not_written"]) == block - int(manifest["val_end"]) > 0):
            problems["no_test_rows"].append(f"{name}: {rows} rows on disk, manifest val_end {manifest['val_end']}, "
                                            f"block {block}, test rows not written {manifest['test_rows_not_written']}")
    summaries = sorted(runs_dir.rglob("timing/shard*_summary.json"))
    sacct = sorted(runs_dir.rglob("zaratan_sacct.json"))
    measured = sacct_su(sacct)
    cost = summarize_timing(sorted(runs_dir.rglob("timing/shard*.jsonl")), summaries, sacct)
    absent = [s["index"] for s in spec["shards"] if s["index"] not in measured]
    if absent:
        problems["su_reported"].append(f"no measured SU (zaratan_sacct.json) for shards {absent}")
    checks = {name: {"pass": not problems[name], "problems": problems[name][:10]} for name in PILOT_CHECKS}
    return {"pass": all(c["pass"] for c in checks.values()), "checks": checks, "records": len(records),
            "expected": len(expected), "measured_su_total": round(sum(measured.values()), 3),
            "measured_su_per_config": round(sum(measured.values()) / max(1, len(records)), 4), "cost": cost}


# ------------------------------------------------------------------------------------ A40 (RQ3X): y16, pt42, cap

RQ3X_ITEMS = {"RQ3X_S296": "s296", "RQ3X_Y16": "y16", "RQ3X_PT42": "pt42"}
RQ3X_CAPPED = ("RQ3X_Y16", "RQ3X_PT42")
# A40, Compute: the 30 Nov planning values. Seconds per epoch on long tasks (PatchTST/42 and grid configs), and
# on short tasks 0.38 s per epoch for ILI T=24's 549 training windows, scaled by the task's training windows.
PLAN_SECONDS_PER_EPOCH_LONG = 3.99
PLAN_SECONDS_PER_EPOCH_SHORT = 0.38
PLAN_SHORT_WINDOWS = 549


def rq3x_registration() -> dict[str, Any]:
    from leaguetst.external.rq3x_config import load_rq3x

    return load_rq3x()


def yardstick_ids(registration: dict[str, Any] | None = None) -> list[str]:
    """The 32 yardstick config ids of configs/rq3x.json (A40 R6), in grid order, all inside s296."""
    ids = list((registration or rq3x_registration())["runs"]["yardstick"]["config_ids"])
    s296 = subset_ids("s296")
    if len(ids) != 32 or len(set(ids)) != 32 or not set(ids) <= set(s296):
        raise ValueError("configs/rq3x.json must list 32 distinct s296 config ids for the yardstick")
    return [cid for cid in s296 if cid in set(ids)]


def pt42_configs(shape: str, registration: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """PatchTST/42's two configs for a shape (A40 R5): the yaml model_config with instance_norm true and false."""
    from leaguetst.table import patchtst42_config

    pt42 = (registration or rq3x_registration())["runs"]["pt42"]
    base = patchtst42_config({"long": "ETTh1", "short": "ILI"}[shape])
    on_key, off_key = pt42["keys"][shape]
    return {on_key: {**base, "instance_norm": True}, off_key: {**base, "instance_norm": False}}


def pt42_recipe(recipe_dataset: str, registration: dict[str, Any] | None = None) -> dict[str, Any]:
    """recipe(<reference dataset>, 100, 100), the audited recipe E6 and RQ3C used."""
    pt42 = (registration or rq3x_registration())["runs"]["pt42"]
    return recipe(recipe_dataset, epochs=int(pt42["epochs"]), patience=int(pt42["patience"]))


def pt42_shard_job(spec: dict[str, Any], shard: dict[str, Any], task: dict[str, Any], task_dir: Path,
                   allow_ett2: bool) -> tuple[dict[str, Any], list[tuple[str, dict]]]:
    """A PatchTST/42 shard: its two configs and its (config, seed) runs; any other config, recipe or seed is refused."""
    registration = rq3x_registration()
    audited = pt42_recipe(task["recipe_dataset"], registration)
    if task["training"] != audited:
        raise ValueError(f"task {shard['task']}: the spec's training settings are not PatchTST/42's recipe {audited}")
    configs = pt42_configs(task["shape"], registration)
    seeds = set(int(s) for s in registration["runs"]["pt42"]["seeds"])
    runs = [(str(r["config_id"]), int(r["seed"])) for r in shard.get("runs", [])]
    if not runs or any(c not in configs or s not in seeds for c, s in runs) or len(set(runs)) != len(runs):
        raise ValueError(f"shard {shard['index']}: runs outside PatchTST/42's two configs and registered seeds")
    for key, config in (shard.get("model_configs") or {}).items():
        if configs.get(key) != config:
            raise ValueError(f"shard {shard['index']}: {key} is not PatchTST/42's config")
    job = {"item": spec["item"], "dataset": shard["task"], "horizon": task["horizon"], "seed": None,
           "runs": [[c, s] for c, s in runs], "training": audited, "task_dir": str(task_dir),
           "allow_ett2_ablation": allow_ett2, "workers": 1, "threads_per_worker": 4}
    return job, [(key, configs[key]) for key in sorted({c for c, _ in runs})]


def planned_seconds_per_epoch(shape: str, train_windows: int, pilot: dict[str, float] | None = None) -> float:
    """A40, Compute: seconds per epoch of one run on a task; the pilot's values replace the planning values when given."""
    if shape == "long":
        return float(pilot["long"]) if pilot and "long" in pilot else PLAN_SECONDS_PER_EPOCH_LONG
    if pilot and "short_per_window" in pilot:
        return float(pilot["short_per_window"]) * train_windows
    return PLAN_SECONDS_PER_EPOCH_SHORT * train_windows / PLAN_SHORT_WINDOWS


def pilot_seconds(timing_paths: Iterable[str | Path], tasks_root: str | Path) -> dict[str, float]:
    """The pilot's largest per-config mean seconds per epoch per shape (short: per training window).

    Only the task and seconds_per_epoch fields of the timing lines are read; the pilot tasks' manifests give
    their shape and training windows.
    """
    out: dict[str, float] = {}
    windows: dict[str, tuple[str, int]] = {}
    for path in timing_paths:
        for text in Path(path).read_text(encoding="utf-8").splitlines():
            if not text.strip():
                continue
            line = json.loads(text)
            task, seconds = line["task"], line.get("seconds_per_epoch")
            if seconds is None:
                continue
            if task not in windows:
                manifest = check_task(Path(tasks_root) / task)
                windows[task] = (manifest["shape"], int(manifest["windows"]["train"]))
            shape, train = windows[task]
            key, value = ("long", float(seconds)) if shape == "long" else ("short_per_window", float(seconds) / train)
            out[key] = max(out.get(key, 0.0), value)
    if not out:
        raise ValueError("no seconds_per_epoch in the pilot's timing logs")
    return out


def booking(shard_seconds: list[float], gpu: str = "mig") -> dict[str, Any]:
    """The booking as zrun makes it: one --time for every array task, the largest shard's limit (1.5 x (planned
    seconds + start-up), rounded up to a quarter hour), so worst case = array size x that limit x the GPU's rate."""
    limit = time_limit(TIME_MARGIN * (max(shard_seconds) + EST_TASK_START_SECONDS))
    hours = int(limit[:2]) + int(limit[3:5]) / 60
    per_task = round(hours * GPU_SU_PER_HOUR[gpu], 2)
    return {"worst_case_su": round(len(shard_seconds) * per_task, 2), "largest_shard_su": per_task,
            "suggested_time": limit, "shard_seconds": [round(s, 1) for s in shard_seconds],
            "rule": "array size x the largest shard's time limit x the GPU's SU per hour (zrun books one --time)"}


def rq3x_cap(new: dict[str, Any], existing: Iterable[dict[str, Any]], cap: float) -> dict[str, Any]:
    """A40 R9: the bookings of every RQ3X_Y16 and RQ3X_PT42 spec plus one relaunch (the largest shard) stay <= cap."""
    specs = [s for s in existing if s.get("item") in RQ3X_CAPPED] + [new]
    total = sum(float(s["estimate"]["worst_case_su"]) for s in specs)
    relaunch = max(float(s["estimate"]["largest_shard_su"]) for s in specs)
    out = {"cap_su": cap, "bookings_su": round(total, 2), "one_relaunch_su": relaunch,
           "total_su": round(total + relaunch, 2), "specs": len(specs),
           "rule": "sum of the worst-case bookings of every RQ3X_Y16 and RQ3X_PT42 spec plus one relaunch of the "
                   "largest shard, on MIG"}
    if out["total_su"] > cap:
        raise ValueError(f"RQ3X cap: {out['total_su']} SU booked (one relaunch included) would pass {cap} SU (A40 R9)")
    return out


def plan_rq3x_spec(
    item: str,
    task_dirs: Iterable[str | Path],
    split: dict[str, Any],
    families: dict[str, Any],
    *,
    seed: int | None = None,
    seeds: Iterable[int] = (),
    existing: Iterable[dict[str, Any]] = (),
    pilot: dict[str, float] | None = None,
    gpu: str = "mig",
    owner_decision: str = "",
    xt_covered: Iterable[str] = (),
) -> dict[str, Any]:
    """A job spec for an RQ3X item on family tasks (A40 R5, R6, R7, R9).

    RQ3X_Y16: subset y16, one seed per spec, the 32 yardstick configs in one shard per task. RQ3X_PT42: subset
    pt42, one shard per task of PatchTST/42's two configs at every given seed, recipe(<reference>, 100, 100).
    RQ3X_S296: subset s296 at seed 2021 with the table packing, only with the owner's dated decision and only for a
    family task XT does not cover. Every spec pins MIG. Y16 and PT42 specs are refused when every RQ3X booking,
    one relaunch included, would pass configs/rq3x.json's su_cap_booked.
    """
    registration = rq3x_registration()
    if item not in RQ3X_ITEMS:
        raise ValueError(f"item {item!r} is not one of {sorted(RQ3X_ITEMS)}")
    if gpu != "mig":
        raise ValueError("every RQ3X spec pins MIG (A40 R7)")
    subset = RQ3X_ITEMS[item]
    check_split_shape(split)
    if split_digest(split) != registration["split"]["sha256"]:
        raise ValueError("the split differs from the one configs/rq3x.json pins")
    if (families.get("split") or {}).get("sha256") != registration["split"]["sha256"]:
        raise ValueError("families.json pins another split")
    family_tasks = {g["task"]: name for name, g in (families.get("groups") or {}).items() if g.get("task")}
    existing = list(existing)
    if subset == "pt42":
        seeds = sorted(int(s) for s in seeds)
        allowed = sorted(int(s) for s in registration["runs"]["pt42"]["seeds"])
        if seeds != allowed:
            raise ValueError(f"a PatchTST/42 spec runs exactly the registered seeds {allowed} (20 runs per shard)")
    elif subset == "y16":
        if seed not in [int(s) for s in registration["runs"]["yardstick"]["seeds"]]:
            raise ValueError(f"the yardstick runs at seeds {registration['runs']['yardstick']['seeds']}, not {seed}")
    else:
        if seed != int(registration["runs"]["twin_table"]["seed"]):
            raise ValueError("RQ3X_S296 runs at seed 2021 only")
        if not owner_decision:
            raise ValueError("RQ3X_S296 needs a dated owner decision before its spec is planned (A40 R9)")
    if subset in ("y16", "s296") and not pilot:
        raise ValueError("the pilot's timing logs set s for grid configs (A40, Compute); pass them")
    ids = subset_ids(subset) if subset != "pt42" else []
    tasks: dict[str, dict[str, Any]] = {}
    shards: list[dict[str, Any]] = []
    seconds: list[float] = []
    for task_dir in task_dirs:
        task_dir = Path(task_dir)
        name = task_dir.name
        side = side_of(split, name)
        if name not in family_tasks:
            raise ValueError(f"task {name} is not a family task in families.json")
        if subset == "s296" and name in set(xt_covered):
            raise ValueError(f"XT covers {name} at seed 2021; RQ3X_S296 is only for a family task XT does not cover")
        held = [s for s in existing if s.get("item") == item and name in s.get("tasks", {})
                and (subset == "pt42" or int(s.get("seed") or -1) == int(seed))]
        if held:
            raise ValueError(f"task {name} is already in another {item} spec" + ("" if subset == "pt42" else f" at seed {seed}"))
        manifest = check_task(task_dir)
        if manifest["task"] != name or name in tasks:
            raise ValueError(f"{task_dir}: task {manifest['task']} given twice or under another name")
        shape = manifest["shape"]
        train_windows = int(manifest["windows"]["train"])
        training = (pt42_recipe(manifest["recipe_dataset"], registration) if subset == "pt42"
                    else recipe(manifest["recipe_dataset"], epochs=TABLE_EPOCHS, patience=TABLE_PATIENCE))
        tasks[name] = {"shape": shape, "side": side, "group": family_tasks[name], "input_len": int(manifest["input_len"]),
                       "horizon": int(manifest["horizon"]), "recipe_dataset": manifest["recipe_dataset"],
                       "manifest_sha256": sha256_file(task_dir / MANIFEST_NAME), "ablation_only": False,
                       "training": training, "train_windows": train_windows}
        if subset == "pt42":
            configs = pt42_configs(shape, registration)
            runs = [{"config_id": key, "seed": s} for s in seeds for key in configs]
            shards.append({"index": len(shards), "task": name, "runs": runs, "model_configs": configs})
            seconds.append(len(runs) * int(training["epochs"]) * planned_seconds_per_epoch(shape, train_windows))
        else:
            per_epoch = planned_seconds_per_epoch(shape, train_windows, pilot)
            for part in ([ids] if subset == "y16" else deal(ids, max(1, len(ids) // MIN_PER_TASK))):
                shards.append({"index": len(shards), "task": name, "config_ids": part})
                seconds.append(len(part) * int(training["epochs"]) * per_epoch)
    if not tasks:
        raise ValueError("no task given")
    shapes = sorted({t["shape"] for t in tasks.values()})
    if len(shapes) != 1:
        raise ValueError(f"an RQ3X spec holds one shape (one time limit fits every shard); got {shapes}")
    estimate = booking(seconds, gpu)
    estimate.update({"basis": "A40 planning values (3.99 s per epoch long; 0.38 s x W / 549 short), the pilot's largest "
                              "per-config mean seconds per epoch for grid configs when given; every run at its cap",
                     "pilot_seconds_per_epoch": pilot or {}, "su_per_hour": GPU_SU_PER_HOUR[gpu],
                     "largest_shard": max(len(s.get("config_ids", s.get("runs", []))) for s in shards)})
    spec = {"kind": SPEC_KIND, "item": item, "subset": subset, "seed": None if subset == "pt42" else int(seed),
            "seeds": list(seeds) if subset == "pt42" else [int(seed)], "shape": shapes[0],
            "n_configs_per_task": 2 if subset == "pt42" else len(ids), "per_task_min": None, "log_timing": True,
            "allow_ett2_ablation": False, "gpu": gpu, "registration": "A40",
            "split": {"sha256": split_digest(split), "seed": int(split["seed"])}, "tasks": tasks, "shards": shards,
            "array_size": len(shards), "estimate": estimate}
    if item in RQ3X_CAPPED:
        spec["rq3x_cap"] = rq3x_cap(spec, existing, float(registration["su_cap_booked"]))
    else:
        spec["owner_decision"] = owner_decision
        spec["rq3x_cap"] = {"note": "RQ3X_S296 is outside the 500 SU cap; it needs the owner's dated decision (A40 R9)"}
    return spec


def rq3x_spec_names(spec: dict[str, Any]) -> set[str]:
    """A40's registered file names for an RQ3X spec (code verifier F5): RQ3X_Y16_s<seed>[_<shape>].json,
    RQ3X_PT42_<shape>.json, RQ3X_S296_s2021[_<task>].json (the task only for a one-task spec)."""
    item, shape = spec["item"], spec["shape"]
    if item == "RQ3X_PT42":
        return {f"RQ3X_PT42_{shape}.json"}
    if item == "RQ3X_Y16":
        return {f"RQ3X_Y16_s{spec['seed']}.json", f"RQ3X_Y16_s{spec['seed']}_{shape}.json"}
    tasks = list(spec["tasks"])
    return {"RQ3X_S296_s2021.json"} | ({f"RQ3X_S296_s2021_{tasks[0]}.json"} if len(tasks) == 1 else set())
