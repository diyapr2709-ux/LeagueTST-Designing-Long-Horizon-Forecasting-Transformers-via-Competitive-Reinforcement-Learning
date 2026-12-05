"""The seeded training and held-out split of the external tasks, and the pilot's draw."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from leaguetst.external.split import (
    check_split,
    draw_pilot,
    draw_split,
    make_split,
    side_of,
    split_digest,
    task_groups,
)
from leaguetst.external.tasks import TaskSpec

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "external_tasks.json"

TASKS = ([{"name": f"l{i}", "shape": "long"} for i in range(4)] + [{"name": f"s{i}", "shape": "short"} for i in range(4)]
         + [{"name": f"b{i}_long", "shape": "long"} for i in range(3)] + [{"name": f"b{i}_short", "shape": "short"}
                                                                          for i in range(3)]
         + [{"name": "etth2_long_ablation", "shape": "long", "ablation_only": True}])
GROUPS = {**{f"g_l{i}": [f"l{i}"] for i in range(4)}, **{f"g_s{i}": [f"s{i}"] for i in range(4)},
          **{f"g_b{i}": [f"b{i}_long", f"b{i}_short"] for i in range(3)}}
SHAPES = {t["name"]: t["shape"] for t in TASKS}


def test_the_draw_is_seeded_and_stratified_by_shape():
    first = draw_split(GROUPS, SHAPES, seed=11, per_stratum=1)
    assert first == draw_split(dict(reversed(list(GROUPS.items()))), SHAPES, seed=11, per_stratum=1)
    assert sorted(first["train"] + first["held_out"]) == sorted(GROUPS) and not set(first["train"]) & set(first["held_out"])
    held = first["held_out"]
    assert len(held) == 3 and sum(g.startswith("g_l") for g in held) == sum(g.startswith("g_s") for g in held) == 1
    assert sum(g.startswith("g_b") for g in held) == 1
    draws = {tuple(draw_split(GROUPS, SHAPES, seed=s)["held_out"]) for s in range(20)}
    assert len(draws) > 1  # the seed decides
    two = draw_split(GROUPS, SHAPES, seed=11, per_stratum=5)
    assert all(sum(g.startswith(p) for g in two["train"]) >= 1 for p in ("g_l", "g_s", "g_b"))  # never a stratum's last


def test_the_pilot_is_drawn_from_the_training_side_one_long_one_short_three_groups():
    split = make_split(TASKS, GROUPS, {}, seed=11, per_stratum=1, pilot_seed=5)
    pilot = split["pilot"]["tasks"]
    owner = task_groups(split)
    assert [SHAPES[t] for t in pilot[:2]] == ["long", "short"] and len({owner[t] for t in pilot}) == 3
    assert all(owner[t] in split["train"] for t in pilot) and all(side_of(split, t) == "train" for t in pilot)
    assert pilot == draw_pilot(split, SHAPES, 5)


@pytest.mark.parametrize("edit,message", [
    (lambda s: s.update(train=s["train"][1:], held_out=sorted(s["held_out"] + s["train"][:1])), "seeded draw"),
    (lambda s: s.update(seed=12), "seeded draw"),
    (lambda s: s["groups"]["g_l0"].append("s0"), "groups"),
    (lambda s: s["groups"]["g_l0"].append("zz"), "does not hold"),
    (lambda s: s["groups"].pop("g_s3"), "exactly one"),
    (lambda s: s.update(excluded={"s3": ""}), "exactly one|reason"),
    (lambda s: s.update(ablation=[]), "ablation"),
    (lambda s: s["pilot"].update(tasks=list(reversed(s["pilot"]["tasks"]))), "pilot"),
])
def test_an_edited_split_is_refused(edit, message):
    split = make_split(TASKS, GROUPS, {}, seed=11, per_stratum=1, pilot_seed=5)
    edited = json.loads(json.dumps(split))
    edit(edited)
    with pytest.raises(ValueError, match=message):
        check_split(edited, TASKS)
    assert split_digest(edited) != split_digest(split)


def test_sides_and_excluded_tasks():
    groups = {k: v for k, v in GROUPS.items() if k != "g_s3"}
    split = make_split(TASKS, groups, {"s3": "refused by the missing-data cap"}, seed=11, per_stratum=1)
    assert side_of(split, "etth2_long_ablation") == "ablation"
    assert {side_of(split, t) for t in SHAPES if t not in ("s3", "etth2_long_ablation")} == {"train", "held_out"}
    with pytest.raises(ValueError, match="missing-data cap"):
        side_of(split, "s3")
    with pytest.raises(ValueError, match="not in the committed split"):
        side_of(split, "nowhere")


def test_the_committed_config_holds_its_seeded_split():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    specs = [TaskSpec.from_dict(t) for t in config["tasks"]]
    split = config["split"]
    check_split(split, config["tasks"])
    shapes = {s.name: s.shape for s in specs}
    owner = task_groups(split)
    for side in ("train", "held_out"):
        assert {shapes[t] for t, g in owner.items() if g in split[side]} == {"long", "short"}
    pilot = split["pilot"]["tasks"]
    assert len(pilot) == 3 and [shapes[t] for t in pilot[:2]] == ["long", "short"]
    assert all(side_of(split, t) == "train" for t in pilot) and len({owner[t] for t in pilot}) == 3
    assert sorted(split["ablation"]) == sorted(s.name for s in specs if s.ablation_only)
    assert all(not s.ablation_only for s in specs if s.name in owner)
