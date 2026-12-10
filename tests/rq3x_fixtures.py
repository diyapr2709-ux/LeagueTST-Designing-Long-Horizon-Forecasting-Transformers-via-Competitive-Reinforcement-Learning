"""Synthetic fixtures for the RQ3X tests (A40): a scratch git repository, a small external world, fabricated records.

Nothing here reads a real external file, task folder, later row or table record. Records are fabricated from
untrained PatchTST weights whose validation MSE is computed on the CPU path, so a record's best_val_mse is exactly
what its checkpoint re-scores to.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch

from leaguetst.external.later import score
from leaguetst.external.split import make_split, split_digest
from leaguetst.external.tasks import MANIFEST_NAME, TaskSpec, build_task, build_task_splits
from leaguetst.ledger import append_rows, row_from_record
from leaguetst.models import ForecasterConfig, PatchTST
from leaguetst.utils import save_state_dict, sha256_file

REPO = Path(__file__).resolve().parents[1]
MIG = "NVIDIA A100-SXM4-40GB MIG 1g.5gb"
COMMIT = "a" * 40
PLAN_TEXT = """# Plan

## Owner decisions on hard rules 1, 5 and 6 (8 Dec 2026, before any RQ3X or RQ2-LCB value)

* Rule 1 covers only ETTh1's and ILI's test split. RQ3X may read the later time segment of each external dataset:
  rows no model or RL run sees, set aside by the pipeline, read once through one logged loader.

## Amendment A40 (RQ3X: instance normalisation across external source families, with a later-segment check)

* Owner, 2026-12-09: "Stage T may run before prereg/final_v2.json is committed, says this amendment line."

## Owner decisions on RQ3X ordering (9 Dec 2026)

* Stage T of RQ3X may be scored and analysed before prereg/final_v2.json is committed; it will not be committed first.
* RQ3X_S296 may run for the family task fam_a_short at seed 2021, outside the 500 SU cap, as the owner decided today.
"""
DECISION_T = ("Stage T of RQ3X may be scored and analysed before prereg/final_v2.json is committed; it will not be "
              "committed first.")


def git(root: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}
    done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, env=env)
    if done.returncode != 0:
        raise RuntimeError(f"git {args}: {done.stderr}")
    return done.stdout


def commit_all(root: Path, message: str = "fixture") -> str:
    git(root, "add", "-A")
    git(root, "commit", "-q", "--allow-empty", "-m", message)
    return git(root, "rev-parse", "HEAD").strip()


def scratch_repo(tmp: Path, rq3x: dict[str, Any], tasks_config: dict[str, Any] | None = None,
                 plan: str = PLAN_TEXT) -> Path:
    """A git repository holding docs/PLAN.md, configs/rq3x.json and configs/external_tasks.json, committed."""
    root = tmp / "repo"
    (root / "docs").mkdir(parents=True)
    (root / "configs").mkdir()
    git(root, "init", "-q")
    (root / "docs" / "PLAN.md").write_text(plan)
    (root / "configs" / "rq3x.json").write_text(json.dumps(rq3x, indent=2))
    if tasks_config is not None:
        (root / "configs" / "external_tasks.json").write_text(json.dumps(tasks_config, indent=2))
    commit_all(root, "registration")
    return root


def registration(**changes: Any) -> dict[str, Any]:
    """The real configs/rq3x.json with the given top-level or dotted changes."""
    config = json.loads((REPO / "configs" / "rq3x.json").read_text())
    for key, value in changes.items():
        target = config
        parts = key.split(".")
        for part in parts[:-1]:
            target = target[part]
        target[parts[-1]] = value
    return config


def short_values(rows: int, cols: int, seed: int = 3) -> np.ndarray:
    """Smooth, seeded daily-like values (no copy of any reference)."""
    rng = np.random.default_rng(seed)
    t = np.arange(rows)[:, None]
    return np.sin(2 * np.pi * t / rng.uniform(7, 60, (1, cols)) + rng.uniform(0, 6, (1, cols))) * 3 + \
        rng.normal(0, 0.3, (rows, cols)) + np.linspace(0, 1, rows)[:, None]


def world(tmp: Path, ext_cls, reference_dir: Path, *, rows: int = 700, rq3x_changes: dict[str, Any] | None = None,
          later_nan: bool = False) -> dict[str, Any]:
    """Two short-shape groups (one training side, one held out) of one task each, built, with a committed repo.

    ``ext_cls`` is tests/test_external_tasks.External. Returns paths and objects the tests need.
    """
    ext = ext_cls(tmp / "external")
    values_a = short_values(rows, 8, 3)
    if later_nan:
        values_a[int(rows * 0.8) + 5:, :] = np.nan  # the later rows (block rows 560 on) almost all missing
    rel_a = ext.add_csv("raw/daily_a", "a.csv", [f"a{j}" for j in range(8)], values_a, frequency="1d",
                        date=list(range(rows)))
    rel_h = ext.add_csv("raw/daily_h", "h.csv", [f"h{j}" for j in range(8)], short_values(rows, 8, 4), frequency="1d",
                        date=list(range(rows)))
    specs = [{"name": "fam_a_short", "file": rel_a, "shape": "short", "channel_seed": 1, "block_seed": 2,
              "fill": "ffill"},
             {"name": "fam_h_short", "file": rel_h, "shape": "short", "channel_seed": 3, "block_seed": 4}]
    groups = {"grp_a": ["fam_a_short"], "grp_h": ["fam_h_short"]}
    split = make_split(specs, groups, {}, seed=7, per_stratum=1)
    train_groups, held_groups = split["train"], split["held_out"]
    config = {"external_root": str(ext.root), "tasks_root": str(tmp / "tasks"), "tasks": specs, "split": split}
    changes = {"split.sha256": split_digest(split), "split.seed": 7,
               "groups.training_side": train_groups, "groups.held_out": held_groups,
               "groups.counted": sorted(train_groups + held_groups), "groups.control": [],
               "never_used": {}, "later.store_root": str(tmp / "later_store"),
               "later.scores_root": str(tmp / "later_scores"), **(rq3x_changes or {})}
    rq3x = registration(**changes)
    held = tmp / "held.json"
    held.write_text(json.dumps({"datasets": {}}))
    for spec in specs:
        build_task(TaskSpec.from_dict(spec), ext.root, tmp / "tasks", repo_root=tmp / "repo",
                   held_out_manifest=held, reference_dir=reference_dir)
    root = scratch_repo(tmp, rq3x, config)
    return {"root": root, "ext": ext, "config": config, "rq3x": rq3x, "tasks_root": tmp / "tasks", "held": held,
            "reference": reference_dir, "split": split, "train_task": groups[train_groups[0]][0],
            "held_task": groups[held_groups[0]][0], "tmp": tmp}


def families_for(w: dict[str, Any], isolated: bool = True) -> dict[str, Any]:
    """families.json for a world, through scripts/rq3x_families.select on derived block fields (builds all pass)."""
    import sys

    sys.path.insert(0, str(REPO / "scripts"))
    import rq3x_families

    from leaguetst.external import isolation as iso

    fields = {t["name"]: iso.block_fields(TaskSpec.from_dict(t), w["ext"].root, repo_root=w["root"],
                                          held_out_manifest=w["held"]) for t in w["config"]["tasks"]}
    result = rq3x_families.select(w["rq3x"], w["config"], fields, {}, lambda task: (True, ""))
    if not isolated:
        for group in result["groups"].values():
            group["later_refused"] = "not isolated"
    return {"kind": "leaguetst_rq3x_families", "git_hash": COMMIT,
            "split": {"sha256": split_digest(w["config"]["split"]), "seed": 7},
            "tasks": {n: f.to_dict() for n, f in fields.items()}, **result}


def write_families(w: dict[str, Any], families: dict[str, Any]) -> Path:
    path = w["root"] / "results" / "rq3x" / "families.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(families, indent=2, sort_keys=True))
    commit_all(w["root"], "families")
    return path


def pinning_spec(w: dict[str, Any], task: str, item: str = "XT", name: str | None = None) -> Path:
    """A committed table spec pinning ``task``'s manifest (the fields R1 and the scripts read)."""
    from leaguetst.table import recipe

    manifest = json.loads((w["tasks_root"] / task / MANIFEST_NAME).read_text())
    spec = {"kind": "leaguetst_external_table_spec", "item": item, "subset": "s296", "seed": 2021, "gpu": "mig",
            "split": {"sha256": split_digest(w["config"]["split"]), "seed": 7},
            "tasks": {task: {"shape": manifest["shape"], "side": "train", "input_len": manifest["input_len"],
                             "horizon": manifest["horizon"], "recipe_dataset": manifest["recipe_dataset"],
                             "manifest_sha256": sha256_file(w["tasks_root"] / task / MANIFEST_NAME),
                             "training": recipe(manifest["recipe_dataset"])}},
            "shards": []}
    path = w["root"] / "results" / "external" / "specs" / (name or f"{item}_{task}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec, indent=2, sort_keys=True))
    commit_all(w["root"], "spec")
    return path


def fabricate(w: dict[str, Any], task: str, item: str, key: str, seed: int, model_config: dict[str, Any],
              training: dict[str, Any], runs_root: Path, *, best_epoch: int = 3, epochs: int = 5,
              offset: float = 0.0) -> dict[str, Any]:
    """One record as run_task_entries writes it, from untrained weights; best_val_mse is the CPU re-score (+ offset)."""
    task_dir = w["tasks_root"] / task
    datasets, _, manifest = build_task_splits(task_dir, ("val",))
    out = runs_root / item / f"{task}_T{manifest['horizon']}_s{seed}"
    torch.manual_seed(seed * 1000 + sum(map(ord, key)))
    model = PatchTST(ForecasterConfig.from_dict(model_config), datasets["val"].n_vars, manifest["input_len"],
                     manifest["horizon"])
    ckpt = out / "ckpt" / f"{key}.pt"
    ckpt_sha = save_state_dict(model.state_dict(), ckpt)
    scored = score(ckpt, model_config, datasets["val"].n_vars, manifest["input_len"], manifest["horizon"],
                   {"val": datasets["val"]}, int(training["batch_size"]))["val"]
    best = scored["mse"] + offset
    pw = out / "perwindow" / f"{key}.npy"
    pw.parent.mkdir(parents=True, exist_ok=True)
    np.save(pw, scored["per_window"].astype(np.float32))
    curve = [best + 0.1 * abs(e - best_epoch) for e in range(1, epochs + 1)]
    history = [{"epoch": e, "val_mse": v, "train_loss": 1.0, "seconds": 1.0, "lr": 1e-3} for e, v in enumerate(curve, 1)]
    record = {"item": item, "dataset": task, "horizon": manifest["horizon"], "input_len": manifest["input_len"],
              "seed": seed, "config_id": key, "model_config": model_config, "n_params": 1, "budget": None,
              "training": training, "best_val_mse": best, "best_epoch": best_epoch, "epochs_run": epochs,
              "diverged": False, "train_seconds": 1.0, "history": history, "val": {"mse": best},
              "checkpoint": ckpt.name, "checkpoint_sha256": ckpt_sha, "perwindow": pw.name,
              "perwindow_sha256": sha256_file(pw), "git_hash": COMMIT,
              "external_task": {"name": task, "shape": manifest["shape"], "recipe_dataset": manifest["recipe_dataset"],
                                "manifest_sha256": sha256_file(task_dir / MANIFEST_NAME),
                                "values_sha256": manifest["files"]["trainval.npy"]["sha256"]},
              "environment": {"device": "cuda", "gpu": MIG, "finished_at": "2026-12-09T00:00:00+00:00"}}
    (out / "records").mkdir(parents=True, exist_ok=True)
    (out / "records" / f"{key}.json").write_text(json.dumps(record))
    append_rows([row_from_record(record, "fixture")], w["root"] / "results" / "external" / "ledger.jsonl")
    return record


def copy_tree(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst)


def small_subset() -> tuple[list[str], list[str]]:
    """Eight s296 configs (two architectures x the four settings) and four yardstick ids (two twin pairs)."""
    from leaguetst.external.jobs import subset_ids
    from leaguetst.search import configs_by_id

    table = configs_by_id()
    arch = lambda c: (c.patch_len, c.stride, c.n_layers, c.d_model, c.ff_ratio)  # noqa: E731
    archs: list[tuple] = []
    for cid in subset_ids("s296"):
        c = table[cid]
        if c.d_model == 16 and c.n_layers == 1 and arch(c) not in archs:
            archs.append(arch(c))
        if len(archs) == 2:
            break
    small = [cid for cid in subset_ids("s296") if arch(table[cid]) in archs]
    yard = [cid for cid in small if (arch(table[cid]), table[cid].dropout) in ((archs[0], 0.0), (archs[1], 0.2))]
    return small, yard


PT42_SEEDS = [2021, 2022, 2023, 2024, 2025, 2026]


def scored_world(tmp: Path, ext_cls, reference_dir: Path, monkeypatch) -> dict[str, Any]:
    """A world with families.json, pinning specs, fabricated XT, RQ3X_Y16 and RQ3X_PT42 records and the training-side
    family's later store; twin table and yardstick cut to eight and four configs (rq3x_records.subset_ids patched).

    Tampered on purpose: the first table config's checkpoint (SHA-256 off), the second table config's best_val_mse
    (+1e-3, off the CPU re-score), and the seed-2026 instance-norm-on PatchTST/42 checkpoint.
    """
    from leaguetst.external import rq3x_records as rr
    from leaguetst.external.jobs import pt42_configs, pt42_recipe
    from leaguetst.external.later import build_later
    from leaguetst.search import configs_by_id
    from leaguetst.table import recipe

    small, yard = small_subset()
    monkeypatch.setattr(rr, "subset_ids", lambda name: list(small) if name == "s296" else [])
    w = world(tmp, ext_cls, reference_dir, rq3x_changes={"runs.pt42.seeds": PT42_SEEDS, "runs.yardstick.config_ids": yard,
                                                          "statistics.top_n": 2})
    write_families(w, families_for(w))
    specs = {t: pinning_spec(w, t) for t in (w["train_task"], w["held_task"])}
    (w["root"] / "prereg").mkdir()
    (w["root"] / "prereg" / "final_v2.json").write_text("{}")
    commit_all(w["root"], "final_v2")
    runs = tmp / "runs"
    task = w["train_task"]
    table = configs_by_id()
    for i, cid in enumerate(small):
        cap = bool(table[cid].instance_norm) and table[cid].dropout == 0.0
        fabricate(w, task, "XT", cid, 2021, table[cid].to_dict(), recipe("ILI"), runs,
                  offset=1e-3 if i == 1 else 0.0, best_epoch=30 if cap else 3, epochs=30 if cap else 5)
    for s in (2022, 2023):
        for cid in yard:
            fabricate(w, task, "RQ3X_Y16", cid, s, table[cid].to_dict(), recipe("ILI"), runs)
    for s in PT42_SEEDS:
        for key, config in pt42_configs("short").items():
            fabricate(w, task, "RQ3X_PT42", key, s, config, pt42_recipe("ILI"), runs, best_epoch=40, epochs=60)
    folder = runs / "XT" / f"{task}_T24_s2021" / "ckpt"
    (folder / f"{small[0]}.pt").write_bytes((folder / f"{small[0]}.pt").read_bytes() + b"tampered")
    pt_folder = runs / "RQ3X_PT42" / f"{task}_T24_s2026" / "ckpt"
    (pt_folder / "patchtst42_short_in1.pt").write_bytes((pt_folder / "patchtst42_short_in1.pt").read_bytes() + b"x")
    for t in (task, w["held_task"]):
        build_later(t, [specs[t]], external_root=w["ext"].root, tasks_root=w["tasks_root"], reference_dir=reference_dir,
                    root=w["root"], held_out_manifest=w["held"], git_hash=COMMIT)
    runs_args = [f"{item}={runs / item}" for item in ("XT", "RQ3X_Y16", "RQ3X_PT42")]
    return {**w, "small": small, "yard": yard, "runs": runs, "runs_args": runs_args, "specs": specs}
