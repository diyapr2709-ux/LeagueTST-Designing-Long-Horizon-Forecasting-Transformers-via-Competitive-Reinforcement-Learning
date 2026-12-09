"""Read LCBench config objects (already stripped of test keys by leaguetst.lcbench.stream) into per-task records.

Two readers, one per file. Each takes an iterable of (task, config_id, object), so tests feed synthetic
LCBench-shaped objects and the scripts feed leaguetst.lcbench.stream.iter_configs.

With ``values=False`` a reader touches only what the alignment check may touch (A41, "Alignment check"): task
names, config ids, config blocks, budget keys, key names, curve lengths and the epoch index field. With
``values=True`` it also reads the pinned validation and training fields and model_parameters (rq2lcb_convert.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from leaguetst.lcbench.schema import LAST_EPOCH, StopRun, config_id, hp_vector, number, pin


@dataclass
class LwTask:
    ids: list[int] = field(default_factory=list)
    hp: list[list[float]] = field(default_factory=list)
    epoch_index: tuple[int, int] | None = None
    curve_lengths: set[int] = field(default_factory=set)
    val: list[list[float]] = field(default_factory=list)
    train: list[list[float]] = field(default_factory=list)
    model_parameters: list[float] = field(default_factory=list)


@dataclass
class ThreeSeedTask:
    ids: list[int] = field(default_factory=list)  # ids with a block at the budget used
    hp: list[list[float]] = field(default_factory=list)
    ids_without_budget: int = 0
    seed_keys: set[str] = field(default_factory=set)
    val: list[list[float]] = field(default_factory=list)  # per id, the seeds in the config's order; nan if absent


def _keep_pin(pinned: dict[str, str], name: str, key: str, where: str) -> None:
    """The pinned key must be the same in every config of every task."""
    if pinned.setdefault(name, key) != key:
        raise StopRun(f"{where}: {name} is {key!r} here but {pinned[name]!r} elsewhere")


def epoch_index(epochs: Any, where: str) -> tuple[int, int]:
    """The curve index of epoch 1 and of epoch 50.

    Each of epochs 1 to 50 must occur exactly once in the epoch field, at consecutive indices (epoch e at the
    index of epoch 1 plus e - 1), so that "epochs 1 to k" is a slice of the curve; otherwise the epoch index
    cannot be identified and the run stops (A41).
    """
    if not isinstance(epochs, list):
        raise StopRun(f"{where}: the epoch field is not a list")
    values = [number(e) for e in epochs]
    first = None
    for e in range(1, LAST_EPOCH + 1):
        at = [i for i, v in enumerate(values) if v == e]
        if len(at) != 1:
            raise StopRun(f"{where}: epoch {e} occurs {len(at)} times in the epoch field; the epoch index cannot be identified")
        if first is None:
            first = at[0]
        elif at[0] != first + e - 1:
            raise StopRun(f"{where}: epoch {e} is not at the index of epoch 1 plus {e - 1}; the epoch index cannot be identified")
    return first, first + LAST_EPOCH - 1


def _floats(values: Any, where: str) -> list[float]:
    if not isinstance(values, list):
        raise StopRun(f"{where}: a curve is not a list")
    return [number(v) for v in values]


def read_lw(items: Iterable[tuple[str, str, dict]], tasks: list[str], names: list[str], pinned: dict[str, str],
            values: bool = False) -> dict[str, LwTask]:
    """Per listed task: config ids, hyperparameter vectors, the epoch index and curve lengths (and, with
    ``values``, validation and training cross-entropy at epochs 1 to 50 and model_parameters).

    ``pinned`` is filled with the keys found by suffix (or, when it already holds them, checked against them).
    Tasks not listed are read past and ignored. A listed task missing from the file stops the run.
    """
    wanted = set(tasks)
    out: dict[str, LwTask] = {}
    for task, cid, obj in items:
        if task not in wanted:
            continue
        where = f"lw {task}/{cid}"
        t = out.setdefault(task, LwTask())
        t.ids.append(config_id(cid, where))
        for block in ("config", "log", "results"):
            if not isinstance(obj.get(block), dict):
                raise StopRun(f"{where}: no {block!r} object (expected layout dataset -> config_id -> {{config, log, results}})")
        t.hp.append(hp_vector(obj["config"], names, where))
        log, results = obj["log"], obj["results"]
        keys = {"lw_val_cross_entropy": pin(log, "val_cross_entropy", where + "/log"),
                "lw_train_cross_entropy": pin(log, "train_cross_entropy", where + "/log"),
                "lw_epoch": pin(log, "epoch", where + "/log"),
                "lw_model_parameters": pin(results, "model_parameters", where + "/results")}
        for name, key in keys.items():
            _keep_pin(pinned, name, key, where)
        lengths = {len(log[keys[n]]) if isinstance(log[keys[n]], list) else -1
                   for n in ("lw_val_cross_entropy", "lw_train_cross_entropy", "lw_epoch")}
        if len(lengths) != 1 or -1 in lengths:
            raise StopRun(f"{where}: the validation, training and epoch fields are not lists of one length")
        t.curve_lengths |= lengths
        index = epoch_index(log[keys["lw_epoch"]], where)
        if t.epoch_index is None:
            t.epoch_index = index
        elif t.epoch_index != index:
            raise StopRun(f"lw {task}: epoch 1 or epoch 50 is at another curve index in config {cid}; "
                          "the epoch index cannot be identified for the task")
        if values:
            first, last = index
            t.val.append(_floats(log[keys["lw_val_cross_entropy"]], where)[first:last + 1])
            t.train.append(_floats(log[keys["lw_train_cross_entropy"]], where)[first:last + 1])
            t.model_parameters.append(number(results[keys["lw_model_parameters"]]))
    missing = [t for t in tasks if t not in out]
    if missing:
        raise StopRun(f"listed task(s) absent from the lw file: {missing}")
    return out


def read_three_seed(items: Iterable[tuple[str, str, dict]], tasks: list[str], names: list[str], budget: str,
                    seeds: list[str], pinned: dict[str, str], values: bool = False) -> dict[str, ThreeSeedTask]:
    """Per listed task: the ids with a block at ``budget``, its hyperparameter vector and its seed keys (and, with
    ``values``, each seed's validation cross-entropy, nan where the seed is absent).

    Layout expected: dataset -> config_id -> budget -> {config, results: {seed: record}}; other keys in a budget
    block (a per-seed log) are not read. A seed key outside ``seeds`` stops the run.
    """
    wanted, allowed = set(tasks), set(seeds)
    out: dict[str, ThreeSeedTask] = {}
    for task, cid, obj in items:
        if task not in wanted:
            continue
        where = f"3seed {task}/{cid}"
        t = out.setdefault(task, ThreeSeedTask())
        number_id = config_id(cid, where)
        block = obj.get(budget)
        if block is None:
            t.ids_without_budget += 1
            continue
        if not isinstance(block, dict) or not isinstance(block.get("config"), dict) or not isinstance(block.get("results"), dict):
            raise StopRun(f"{where}: budget {budget!r} is not an object with 'config' and 'results' objects")
        extra = set(block["results"]) - allowed
        if extra:
            raise StopRun(f"{where}: seed key(s) {sorted(extra)} outside the expected {seeds}")
        t.ids.append(number_id)
        t.hp.append(hp_vector(block["config"], names, where + f"/{budget}"))
        t.seed_keys |= set(block["results"])
        row = []
        for seed in seeds:
            record = block["results"].get(seed)
            if record is None:
                row.append(float("nan"))
                continue
            if not isinstance(record, dict):
                raise StopRun(f"{where}/{budget}/results/{seed}: not an object")
            key = pin(record, "val_cross_entropy", f"{where}/{budget}/results/{seed}")
            _keep_pin(pinned, "three_seed_val_cross_entropy", key, where)
            if values:
                row.append(number(record[key]))
        if values:
            t.val.append(row)
    missing = [t for t in tasks if t not in out]
    if missing:
        raise StopRun(f"listed task(s) absent from the 3seed file: {missing}")
    return out

