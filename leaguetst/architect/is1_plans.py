"""Plans for IS1 (docs/prereg_IS1.md), run by scripts/is1_run.py on one CUDA GPU with runner.run_plan.

IS1 trains E4b's version-2 code on a table and deploys it on that same table and on relabelled copies of it. It copies
leaguetst.architect.e4b_plans.target_plan with source = target and changes no pinned file: llm2.train reads the
table from job["rows"] and the prompt's dataset from job["dataset"], so source = target needs no change to llm2.py.

Arms on table X (policy seed 100 + s for search seed s, as E4b):

    league2     IS:  version 2 with relabelling, trained on relabelled episodes of X
    norelabel2  MEM: version 2 without relabelling, trained on X as is

Deployments at search seed s, each with E4b's budget (100 full-run equivalents):

    real      X itself                                   is1_<arm>_<X>
    heldout   a held-out relabelled copy of X            is1_<arm>_<X>_heldout
    heldtwin  that copy with its instance-norm map swapped is1_<arm>_<X>_heldtwin

Every IS and every MEM policy is deployed on all three (MEM on the copies is the manipulation check); the untrained
model searches both copies (is1_qwen_prompted_v2_<X>_heldout and _heldtwin). A copy is an ordinary llm2.search job
whose rows are the copy's rows (config c holds the seeds, curves and epochs of config mapping[c], the convention of
league2.relabel_table), so llm2.search runs unchanged.

The held-out copy of search seed s is league2.relabelling drawn from its own generator,
np.random.default_rng([HELDOUT_STREAM, TABLE_CODE[X], s]), over the fields llm2 relabels (architectures, n_heads,
dropout, instance_norm), with the instance-norm map swapped on odd seeds; its twin swaps the instance-norm map
again, so each seed's two copies carry both maps. Training draws come from np.random.default_rng(100 + s), a
different seed sequence, so a held-out architecture permutation is never a training one by construction (a
coincidence needs two equal draws of a permutation of 74 architectures, probability below 1e-100). The
instance-norm map cannot be held out (two values); the pair of copies is the answer to that (critic B2).

Records carry item "IS1" and run names with the is1_ prefix (E4b's are grpo_<arm>_<source>_seed<n>), and land under
--root (results/is1), never under results/search/ or results/e4b/.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

from leaguetst.architect import e4b_plans
from leaguetst.architect.league2 import relabelling
from leaguetst.architect.runner import HORIZON, MODEL, REVISION
from leaguetst.search.replay import Space

ITEM = "IS1"
ARMS = ("league2", "norelabel2")  # from e4b_plans.V2_ARMS
POLICY_SEED_BASE = 100  # policy seed 100 + s, as E4b
HELDOUT_STREAM = 41_120_312  # entropy of the held-out copy stream (registered; a policy stream is one integer)
TABLE_CODE = {"ILI": 1, "ETTh1": 2}
COPIES = ("real", "heldout", "heldtwin")


def run_name(arm: str, table: str, seed: int) -> str:
    """Training run name: is1_<arm>_<table>_seed<100 + s>."""
    return f"is1_{arm}_{table}_seed{POLICY_SEED_BASE + seed}"


def method_name(arm: str, table: str, copy: str = "real") -> str:
    """Method on the deployed table; arm "prompted" is the untrained model (on copies only)."""
    base = f"is1_qwen_prompted_v2_{table}" if arm == "prompted" else f"is1_{arm}_{table}"
    return base if copy == "real" else f"{base}_{copy}"


def heldout_mapping(space: Space, table: str, seed: int) -> dict[str, str]:
    """The held-out copy of search seed ``seed`` on ``table`` (config c shows config mapping[c])."""
    rng = np.random.default_rng([HELDOUT_STREAM, TABLE_CODE[table], int(seed)])
    return relabelling(space, rng, swap_instance_norm=bool(seed % 2))


def twin_of(space: Space, cid: str) -> str:
    choice = space.choices[cid]
    return space.to_id({**choice, "instance_norm": not choice["instance_norm"]})


def copy_mapping(space: Space, table: str, seed: int, copy: str) -> dict[str, str]:
    if copy == "real":
        return {c: c for c in space.ids}
    held = heldout_mapping(space, table, seed)
    if copy == "heldout":
        return held
    if copy == "heldtwin":  # config c shows what its instance-norm twin shows in the held-out copy
        return {c: held[twin_of(space, c)] for c in space.ids}
    raise ValueError(f"unknown copy {copy}")


def instance_norm_swapped(mapping: dict[str, str], space: Space) -> bool:
    """Whether the copy shows instance-norm-off configs the observations of instance-norm-on ones."""
    off = next(c for c in space.ids if not space.choices[c]["instance_norm"])
    return bool(space.choices[mapping[off]]["instance_norm"])


def mapping_hash(mapping: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(sorted(mapping.items())).encode()).hexdigest()


def relabel_rows(rows: list[dict[str, Any]], mapping: dict[str, str]) -> list[dict[str, Any]]:
    """Rows of the copy in which config c holds every row of config mapping[c] (its own model config kept)."""
    by_config: dict[str, list[dict[str, Any]]] = {}
    configs: dict[str, Any] = {}
    for row in rows:
        by_config.setdefault(row["config_id"], []).append(row)
        configs[row["config_id"]] = row["model_config"]
    if set(mapping) != set(by_config) or set(mapping.values()) != set(by_config):
        raise ValueError("the relabelling must be a bijection of the table's configs")
    return [{**row, "config_id": c, "model_config": configs[c]} for c in sorted(mapping) for row in by_config[mapping[c]]]


def copies_of(rows: list[dict[str, Any]], table: str, seed: int) -> dict[str, dict[str, Any]]:
    """Per copy: its mapping, rows, hash and instance-norm map, for search seed ``seed``."""
    space = Space(sorted({r["config_id"] for r in rows}))
    out = {}
    for copy in COPIES:
        mapping = copy_mapping(space, table, seed, copy)
        out[copy] = {"mapping": mapping, "rows": rows if copy == "real" else relabel_rows(rows, mapping),
                     "sha256": mapping_hash(mapping), "instance_norm_swapped": instance_norm_swapped(mapping, space)}
    return out


def target_plan(table: str, arms: list[str], seeds: list[int], prompted: bool, *, adapters_root: str, per_gpu: int,
                backend: str, device: str, rows: list, noise: float, steps: int = e4b_plans.STEPS,
                episode_budget: int | None = None, deploy_budget: int = e4b_plans.DEPLOY_BUDGET, model: str = MODEL,
                revision: str = REVISION) -> dict[str, Any]:
    """Training on ``table`` and deployment on ``table`` and its two copies for ``arms`` and ``seeds``.

    ``prompted`` adds the untrained model on both copies of each seed. ``episode_budget`` and ``deploy_budget`` are
    changed only by the smoke run. The plan's "copies" list every copy's hash for the copies log.
    """
    unknown = [a for a in arms if a not in ARMS]
    if unknown:
        raise ValueError(f"unknown arms {unknown}; known {ARMS}")
    common = {"model": model, "revision": revision, "git_hash": e4b_plans.git_hash(), "per_gpu": per_gpu,
              "backend": backend, "device": device, "item": ITEM}
    search = {**common, "dataset": table, "horizon": HORIZON[table], "budget": deploy_budget, "noise_sd": noise,
              "code": "v2", "group": 8, "temperature": 1.0}
    train_jobs, search_jobs, copies_log = [], [], []
    for s in seeds:
        copies = copies_of(rows, table, s)
        copies_log += [{"table": table, "seed": s, "copy": c, "sha256": v["sha256"],
                        "instance_norm_swapped": v["instance_norm_swapped"]} for c, v in copies.items()]
        for arm in arms:
            name = run_name(arm, table, s)
            train_jobs.append({**common, "rows": rows, "dataset": table, "horizon": HORIZON[table],
                               "seed": POLICY_SEED_BASE + s, "steps": steps, "lr": 1e-4, "beta": 0.04, "noise_sd": noise,
                               "run_name": name, "out_dir": f"{adapters_root}/{name}", "code": "v2",
                               "episode_budget": episode_budget or e4b_plans.V2_EPISODE_BUDGET,
                               "rivals": e4b_plans.RIVALS[arm], "n_rivals": 4, "relabel": e4b_plans.RELABEL[arm],
                               "group": 8, "temperature": 1.0})
            for copy in COPIES:
                search_jobs.append({**search, "rows": copies[copy]["rows"], "method": method_name(arm, table, copy),
                                    "seeds": [s], "constrained": True, "needs_adapter": name})
        if prompted:
            for copy in ("heldout", "heldtwin"):
                search_jobs.append({**search, "rows": copies[copy]["rows"], "method": method_name("prompted", table, copy),
                                    "seeds": [s]})
    return {"item": ITEM, "name": f"{table}_T{HORIZON[table]}", "per_gpu": per_gpu, "train": True,
            "train_jobs": train_jobs, "search_jobs": search_jobs, "copies": copies_log}
