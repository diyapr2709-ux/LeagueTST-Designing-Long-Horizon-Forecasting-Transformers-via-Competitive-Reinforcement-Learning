"""A41's alignment check, before any value: config-block agreement between lw and 3seed, epoch index, pinned keys.

Touches task names, config ids, config blocks, budget keys, key names, curve lengths and the epoch field only
(leaguetst.lcbench.parse with values=False). Per task: the share of lw config ids whose seven hyperparameters equal
the 3seed budget-50 block of the same id within 1e-12 relative, and the curve index of epoch 1 and of epoch 50.

Branch, fixed by A41 before any value: "aligned" when every task's share is at least 0.99; the label is then the
mean over the three seeds of the budget-50 final validation cross-entropy (ids with all three seeds finite);
otherwise the label is lw's epoch-50 validation cross-entropy.
"""

from __future__ import annotations

from typing import Any

from leaguetst.lcbench.parse import LwTask, ThreeSeedTask
from leaguetst.lcbench.schema import PINS, StopRun, hp_equal

BRANCH_ALIGNED = "three_seed_mean"
BRANCH_NOT_ALIGNED = "lw_epoch50"


def equal_ids(lw: LwTask, ts: ThreeSeedTask, rel_tol: float) -> set[int]:
    """lw ids whose hyperparameter vector equals the 3seed budget-50 vector of the same id."""
    blocks = dict(zip(ts.ids, ts.hp))
    return {cid for cid, hp in zip(lw.ids, lw.hp) if cid in blocks and hp_equal(hp, blocks[cid], rel_tol)}


def alignment(lw: dict[str, LwTask], ts: dict[str, ThreeSeedTask], tasks: list[str], pinned: dict[str, str],
              cfg: dict[str, Any]) -> dict[str, Any]:
    """The alignment record (results/rq2lcb/alignment.json without the run fields)."""
    a = cfg["alignment"]
    missing = [name for name, _, _ in PINS if name not in pinned]
    if missing:
        raise StopRun(f"no key was pinned for {missing}")
    out_tasks = {}
    for task in tasks:
        l, t = lw[task], ts[task]
        if l.epoch_index is None:
            raise StopRun(f"lw {task}: no config, so the epoch index cannot be identified")
        same = equal_ids(l, t, a["equal_rel_tol"])
        out_tasks[task] = {
            "lw_ids": len(l.ids),
            "lw_id_range": [min(l.ids), max(l.ids)],
            "three_seed_ids_at_budget": len(t.ids),
            "three_seed_ids_without_budget": t.ids_without_budget,
            "three_seed_seed_keys": sorted(t.seed_keys),
            "equal_ids": len(same),
            "equal_share": len(same) / len(l.ids),
            "epoch_1_index": l.epoch_index[0],
            "epoch_50_index": l.epoch_index[1],
            "curve_lengths": sorted(l.curve_lengths),
        }
    aligned = all(v["equal_share"] >= a["aligned_if_share_at_least"] for v in out_tasks.values())
    return {
        "kind": "leaguetst_rq2lcb_alignment",
        "amendment": "A41 (RQ2-LCB), docs/PLAN.md",
        "reads": a["reads"] + ", the epoch index field and key names",
        "keys": {name: {"object": where, "suffix": suffix, "key": pinned[name]} for name, where, suffix in PINS},
        "equal_rel_tol": a["equal_rel_tol"],
        "aligned_if_share_at_least": a["aligned_if_share_at_least"],
        "aligned": aligned,
        "branch": BRANCH_ALIGNED if aligned else BRANCH_NOT_ALIGNED,
        "label": a["label_if_aligned"] if aligned else a["label_if_not_aligned"],
        "min_equal_share": min(v["equal_share"] for v in out_tasks.values()),
        "tasks": out_tasks,
    }
