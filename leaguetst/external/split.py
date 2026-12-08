"""Training and held-out sides of the external tasks, drawn once with a fixed seed, and the pilot's tasks.

Tasks are grouped by source family: tasks cut from one dataset, or from datasets that share a station, a
city or a sensor network, form one group, and a whole group goes to one side, so no held-out table shares
a source with a training table. Groups are stratified by the shapes their tasks hold (long, short or
both). ``draw_split`` holds out ``per_stratum`` groups of each stratum, never a stratum's last group,
drawn with ``numpy.random.default_rng(seed)`` over the strata in sorted order and each stratum's groups
in sorted order (SPLIT_RULE).

The split lives in configs/external_tasks.json under "split" and is committed before any table is built.
``check_split`` re-draws it from its seed and groups and refuses any difference; every config task must be
in a group, in "ablation" (the ETTh2/ETTm2 arm, outside the draw) or in "excluded" with a reason. Its
digest is pinned in every job spec, so a split edited after a spec exists is refused when planning and
when running.

``draw_pilot`` picks the pilot's three tasks from the training side, one long, one short and one more,
each from a different group, with ``numpy.random.default_rng(pilot seed)`` (PILOT_RULE).
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Any

import numpy as np

SIDES = ("train", "held_out")
SPLIT_RULE = ("strata = groups keyed by the sorted set of their tasks' shapes; for each stratum in sorted order, "
              "numpy.random.default_rng(seed).choice(len(stratum), min(per_stratum, len(stratum) - 1), "
              "replace=False) over its sorted groups goes to held_out (one generator for all strata); the rest train")
PILOT_RULE = ("rng = numpy.random.default_rng(pilot seed); over the sorted training-side tasks: one long task, then "
              "one short task from another group, then one task of either shape from a third group, each by "
              "rng.integers over the candidates")


def task_groups(split: dict[str, Any]) -> dict[str, str]:
    """Task name to group name; refuses a task listed in two groups."""
    owner: dict[str, str] = {}
    for group, tasks in split["groups"].items():
        for task in tasks:
            if task in owner:
                raise ValueError(f"task {task} is in groups {owner[task]} and {group}")
            owner[task] = group
    return owner


def draw_split(groups: dict[str, list[str]], shapes: dict[str, str], seed: int, per_stratum: int = 1) -> dict[str, list[str]]:
    """The training and held-out groups (SPLIT_RULE)."""
    strata: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for group in sorted(groups):
        if not groups[group]:
            raise ValueError(f"group {group} has no task")
        strata[tuple(sorted({shapes[t] for t in groups[group]}))].append(group)
    rng = np.random.default_rng(seed)
    held: list[str] = []
    for key in sorted(strata):
        members = strata[key]
        size = min(per_stratum, len(members) - 1)
        if size > 0:
            held += [members[int(i)] for i in rng.choice(len(members), size=size, replace=False)]
    return {"train": sorted(set(groups) - set(held)), "held_out": sorted(held)}


def draw_pilot(split: dict[str, Any], shapes: dict[str, str], seed: int) -> list[str]:
    """The pilot's three tasks (PILOT_RULE)."""
    owner = task_groups(split)
    train = sorted(t for t, g in owner.items() if g in split["train"])
    rng = np.random.default_rng(seed)
    picked: list[str] = []
    for shape in ("long", "short", None):
        used = {owner[t] for t in picked}
        candidates = [t for t in train if owner[t] not in used and (shape is None or shapes[t] == shape)]
        if not candidates:
            raise ValueError(f"no training-side task of shape {shape or 'any'} outside groups {sorted(used)}")
        picked.append(candidates[int(rng.integers(len(candidates)))])
    return picked


def check_split(split: dict[str, Any], tasks: list[dict[str, Any]]) -> None:
    """Refuse a split that is not exactly the seeded draw over the config's tasks."""
    shapes = {t["name"]: t["shape"] for t in tasks}
    ablation = sorted(t["name"] for t in tasks if t.get("ablation_only"))
    owner = task_groups(split)
    excluded = dict(split.get("excluded") or {})
    unknown = sorted((set(owner) | set(excluded) | set(split.get("ablation") or [])) - set(shapes))
    if unknown:
        raise ValueError(f"the split names tasks the config does not hold: {unknown}")
    if sorted(split.get("ablation") or []) != ablation:
        raise ValueError(f"the split's ablation list must be the config's ablation-only tasks {ablation}")
    for task in shapes:
        places = [task in owner, task in excluded, task in ablation]
        if sum(places) != 1:
            raise ValueError(f"task {task} must be in exactly one group, in excluded or in ablation")
    if any(not str(reason).strip() for reason in excluded.values()):
        raise ValueError("every excluded task needs a reason")
    drawn = draw_split(split["groups"], shapes, int(split["seed"]), int(split["per_stratum"]))
    for side in SIDES:
        if sorted(split[side]) != drawn[side]:
            raise ValueError(f"the split's {side} side {sorted(split[side])} is not the seeded draw {drawn[side]}")
    pilot = split.get("pilot") or {}
    if pilot and list(pilot.get("tasks", [])) != draw_pilot(split, shapes, int(pilot["seed"])):
        raise ValueError(f"the split's pilot tasks {pilot.get('tasks')} are not the seeded draw")


def split_digest(split: dict[str, Any]) -> str:
    """SHA-256 of the split in canonical JSON."""
    return hashlib.sha256(json.dumps(split, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def side_of(split: dict[str, Any], task: str) -> str:
    """'train', 'held_out' or 'ablation'; refuses a task outside the split."""
    if task in (split.get("ablation") or []):
        return "ablation"
    group = task_groups(split).get(task)
    for side in SIDES:
        if group in split[side]:
            return side
    reason = (split.get("excluded") or {}).get(task)
    raise ValueError(f"task {task} is not in the committed split" + (f" (excluded: {reason})" if reason else ""))


def make_split(tasks: list[dict[str, Any]], groups: dict[str, list[str]], excluded: dict[str, str], seed: int,
               per_stratum: int, pilot_seed: int | None = None) -> dict[str, Any]:
    """A complete split section for the config: the draw, the pilot draw when a pilot seed is given, both rules."""
    shapes = {t["name"]: t["shape"] for t in tasks}
    split = {"seed": seed, "per_stratum": per_stratum, "rule": SPLIT_RULE, "groups": groups, "excluded": excluded,
             "ablation": sorted(t["name"] for t in tasks if t.get("ablation_only")),
             **draw_split(groups, shapes, seed, per_stratum)}
    if pilot_seed is not None:
        split["pilot"] = {"seed": pilot_seed, "rule": PILOT_RULE, "tasks": draw_pilot(split, shapes, pilot_seed)}
    check_split(split, tasks)
    return split
