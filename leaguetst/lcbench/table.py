"""One LCBench task as a sampled table: derived arrays, label, eligible ids, seed SD, unit cube and the snap.

The derived file of a task (scripts/rq2lcb_convert.py) holds, in ascending integer id order, lw's seven
hyperparameters, validation and training cross-entropy at epochs 1 to 50 and model_parameters, and 3seed's
budget-50 validation cross-entropy per seed with whether that id's config block equals lw's. No test field.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from leaguetst.lcbench.align import BRANCH_ALIGNED, BRANCH_NOT_ALIGNED
from leaguetst.lcbench.schema import LAST_EPOCH, StopRun, is_test_name
from leaguetst.search.replay import BudgetExhausted, Observation

ARRAYS = ("ids", "hp", "val_ce", "train_ce", "model_parameters", "three_seed_ids", "three_seed_val_ce",
          "three_seed_config_equal")


@dataclass
class TaskData:
    task: str
    ids: np.ndarray  # (n,) int64, ascending
    hp: np.ndarray  # (n, 7) raw hyperparameters in configs/rq2lcb.json's order
    val: np.ndarray  # (n, 50) lw validation cross-entropy, epochs 1 to 50
    train: np.ndarray  # (n, 50) lw training cross-entropy, epochs 1 to 50
    model_parameters: np.ndarray  # (n,)
    ts_ids: np.ndarray  # (m,) int64, ascending: 3seed ids with a budget-50 block
    ts_val: np.ndarray  # (m, 3) budget-50 final validation cross-entropy, seeds 1 to 3; nan where absent
    ts_equal: np.ndarray  # (m,) bool: the 3seed budget-50 config block equals lw's for the same id

    @property
    def final(self) -> np.ndarray:
        """lw's epoch-50 validation cross-entropy (LCBench has no early stopping or restore)."""
        return self.val[:, LAST_EPOCH - 1]


def check_arrays(arrays: dict[str, np.ndarray], where: str) -> None:
    """The derived arrays: exactly the expected names, none of them a test field, consistent shapes and id order."""
    names = set(arrays)
    tests = sorted(n for n in names if is_test_name(n))
    if tests:
        raise StopRun(f"{where}: test field(s) {tests} in the derived arrays")
    if names != set(ARRAYS):
        raise StopRun(f"{where}: derived arrays {sorted(names)} differ from the expected {sorted(ARRAYS)}")
    n, m = len(arrays["ids"]), len(arrays["three_seed_ids"])
    shapes = {"hp": (n, 7), "val_ce": (n, LAST_EPOCH), "train_ce": (n, LAST_EPOCH), "model_parameters": (n,),
              "three_seed_val_ce": (m, 3), "three_seed_config_equal": (m,)}
    for name, shape in shapes.items():
        if arrays[name].shape != shape:
            raise StopRun(f"{where}: {name} has shape {arrays[name].shape}, expected {shape}")
    for name in ("ids", "three_seed_ids"):
        ids = arrays[name]
        if len(ids) > 1 and not np.all(np.diff(ids) > 0):
            raise StopRun(f"{where}: {name} is not in strictly ascending integer order")


def load_task(path: Path, task: str) -> TaskData:
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    check_arrays(arrays, str(path))
    return TaskData(task, arrays["ids"].astype(np.int64), arrays["hp"], arrays["val_ce"], arrays["train_ce"],
                    arrays["model_parameters"], arrays["three_seed_ids"].astype(np.int64), arrays["three_seed_val_ce"],
                    arrays["three_seed_config_equal"].astype(bool))


def label(data: TaskData, branch: str) -> np.ndarray:
    """The label (true value) per lw id, by the alignment branch.

    Aligned: the mean of the three budget-50 seeds for ids whose 3seed config block equals lw's and whose three
    seeds are finite; nan otherwise (so the id is not eligible). Not aligned: lw's epoch-50 value.
    """
    if branch == BRANCH_NOT_ALIGNED:
        return data.final.copy()
    if branch != BRANCH_ALIGNED:
        raise ValueError(f"unknown branch {branch!r}")
    out = np.full(len(data.ids), np.nan)
    rows = {int(c): i for i, c in enumerate(data.ts_ids)}
    for i, cid in enumerate(data.ids):
        j = rows.get(int(cid))
        if j is not None and data.ts_equal[j] and np.all(np.isfinite(data.ts_val[j])):
            out[i] = float(np.mean(data.ts_val[j]))
    return out


def seed_sd(data: TaskData) -> float:
    """s_t: root mean, over the task's 3seed configs with all three budget-50 seeds finite, of their ddof-1 variance."""
    full = data.ts_val[np.all(np.isfinite(data.ts_val), axis=1)]
    if len(full) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(np.var(full, axis=1, ddof=1))))


def eligible(data: TaskData, lab: np.ndarray) -> np.ndarray:
    """Eligible ids (ascending): finite lw validation and training cross-entropy at epochs 1 to 50 and a finite label."""
    ok = np.all(np.isfinite(data.val), axis=1) & np.all(np.isfinite(data.train), axis=1) & np.isfinite(lab)
    return data.ids[ok]


def coincidence_share(data: TaskData, ids: np.ndarray, tol: float) -> float:
    """Share of ``ids`` whose lw epoch-50 value is within ``tol`` (absolute) of one of their 3seed budget-50 values.

    Reported, never used to choose anything (A41, Stated now). An id without a 3seed block counts as no match.
    """
    if len(ids) == 0:
        return float("nan")
    row = {int(c): i for i, c in enumerate(data.ids)}
    ts_row = {int(c): j for j, c in enumerate(data.ts_ids)}
    hits = 0
    for cid in ids:
        j = ts_row.get(int(cid))
        if j is None:
            continue
        seeds = data.ts_val[j]
        seeds = seeds[np.isfinite(seeds)]
        if np.any(np.abs(seeds - data.final[row[int(cid)]]) <= tol):
            hits += 1
    return hits / len(ids)


def cube(hp: np.ndarray, names: list[str], log_scale: list[str]) -> np.ndarray:
    """The unit cube: log for the log-scale hyperparameters, then each coordinate scaled to [0, 1] by its minimum and
    maximum over all of the task's configs (config values only). A constant coordinate cannot be scaled and stops."""
    x = np.array(hp, dtype=float, copy=True)
    for j, name in enumerate(names):
        if name in log_scale:
            if np.any(x[:, j] <= 0):
                raise StopRun(f"hyperparameter {name} has a non-positive value and cannot be log-scaled")
            x[:, j] = np.log(x[:, j])
    low, high = x.min(axis=0), x.max(axis=0)
    flat = [names[j] for j in range(len(names)) if not high[j] > low[j]]
    if flat:
        raise StopRun(f"constant cube coordinate(s) {flat}: cannot be scaled to [0, 1]")
    return (x - low) / (high - low)


def preflight(data: TaskData, eligible_ids: np.ndarray, cfg: dict[str, Any]) -> None:
    """Checks on one task before its referee is fitted or any search runs (dated note to A41, verifier R7).

    E2's recipe takes the log of the epoch-50 validation cross-entropy (the referee's target) and of the validation
    cross-entropy at epochs 1 to k (its features), and the TPE tell takes the log of the epoch-50 value, so every
    eligible id must have both above 0 for k up to the largest k in the grid. The unit cube needs every coordinate to
    vary over the task's configs and every log-scale hyperparameter to be positive. Any failure stops the whole run with
    the task and the count, before anything is written; no task is replaced or skipped.
    """
    rows = np.searchsorted(data.ids, eligible_ids)
    k_max = max(cfg["referee"]["k_grid"])
    bad_final = int(np.sum(~(data.final[rows] > 0)))
    bad_early = int(np.sum(np.any(~(data.val[rows, :k_max] > 0), axis=1)))
    if bad_final or bad_early:
        raise StopRun(f"{data.task}: {bad_final} eligible ids have a non-positive epoch-50 validation cross-entropy and "
                      f"{bad_early} a non-positive one at epochs 1 to {k_max}; the logs of E2's recipe and of the TPE "
                      "tell are undefined there")
    try:
        cube(data.hp, cfg["hyperparameters"]["names"], cfg["hyperparameters"]["log_scale"])
    except StopRun as stop:
        raise StopRun(f"{data.task}: {stop.reason}") from None


class CubeSpace:
    """The search space of one task: its eligible ids (ascending) and their cube points."""

    def __init__(self, ids: np.ndarray, points: np.ndarray, names: list[str]):
        self.ids = [int(c) for c in ids]
        self.id_set = set(self.ids)
        self.index = {c: i for i, c in enumerate(self.ids)}
        self.points = np.asarray(points, dtype=float)
        self.names = list(names)

    def point(self, cid: int) -> np.ndarray:
        return self.points[self.index[cid]]

    def snap(self, point, seen: set[int]) -> int:
        """The eligible config not yet looked up that is nearest to ``point`` in the cube (Euclidean distance,
        exact ties to the smaller id). Raises BudgetExhausted when every config was looked up."""
        d = np.sqrt(np.sum((self.points - np.asarray(point, dtype=float)) ** 2, axis=1))
        if seen:
            d[[self.index[c] for c in seen]] = np.inf
        i = int(np.argmin(d))
        if not np.isfinite(d[i]):
            raise BudgetExhausted
        return self.ids[i]


class OracleTable:
    """What leaguetst.search.replay.Oracle reads: one observation per config, its full run of 50 epochs, valued at
    lw's epoch-50 validation cross-entropy (one seed, no added noise)."""

    def __init__(self, ids, values, epochs: int):
        self.obs = {int(c): {0: Observation((float(v),), (), float(v), int(epochs))} for c, v in zip(ids, values)}


def space_for(data: TaskData, eligible_ids: np.ndarray, cfg: dict[str, Any]) -> CubeSpace:
    names = cfg["hyperparameters"]["names"]
    points = cube(data.hp, names, cfg["hyperparameters"]["log_scale"])
    rows = np.searchsorted(data.ids, eligible_ids)
    return CubeSpace(eligible_ids, points[rows], names)
