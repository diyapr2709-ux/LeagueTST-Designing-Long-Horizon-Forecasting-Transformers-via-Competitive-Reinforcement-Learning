"""RQ2-LCB (A41): convert LCBench's two files into one derived array file per task, once.

Writes /Users/diyap/leaguetst_external/derived/lcbench/<task>.npz and derived/lcbench/MANIFEST.json (configs/rq2lcb.json
inputs.derived_root; outside the repository, since LCBench's licence is inferred). Per task, in ascending integer id
order: lw's seven hyperparameters (configs/rq2lcb.json's order), validation and training cross-entropy at epochs 1 to
50 (the curve slice that results/rq2lcb/alignment.json identifies), model_parameters, and 3seed's budget-50 validation
cross-entropy for seeds 1, 2 and 3 (nan where absent) with whether that id's config block equals lw's. Only the keys
alignment.json pinned are read; every key containing "test" (any case) is dropped by the decoder at parse time, and the
written arrays are re-opened and checked for test fields before anything is moved into place.

Stops and writes nothing when: alignment.json is missing or disagrees with configs/rq2lcb.json, the inputs or the
files (task order, keys, epoch index or config agreement); an input fails its SHA-256 check; a listed task is absent; a
test field is found in the derived arrays; the derived folder already exists (the conversion runs once); or this
script, leaguetst/lcbench, configs/rq2lcb.json or results/rq2lcb/alignment.json has uncommitted changes.

Example:
    python scripts/rq2lcb_convert.py
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaguetst.lcbench.align import alignment  # noqa: E402
from leaguetst.lcbench.parse import read_lw, read_three_seed  # noqa: E402
from leaguetst.lcbench.schema import (CONFIG_PATH, StopRun, check_inputs, hp_equal, load_config,  # noqa: E402
                                      manifest_tasks, require_clean, sha256_file)
from leaguetst.lcbench.stream import iter_configs, open_lw, open_zip_member  # noqa: E402
from leaguetst.lcbench.table import ARRAYS, check_arrays  # noqa: E402
from leaguetst.utils.githash import checked_git_hash  # noqa: E402

DIRTY_PATHS = ("scripts/rq2lcb_convert.py", "leaguetst/lcbench", "configs/rq2lcb.json", "results/rq2lcb/alignment.json")


def checked_alignment(path: Path, cfg: dict, tasks: list[str], inputs: dict) -> dict:
    if not path.exists():
        raise StopRun(f"{path} is missing: run scripts/rq2lcb_align.py first")
    record = json.loads(path.read_text())
    if record.get("kind") != "leaguetst_rq2lcb_alignment":
        raise StopRun(f"{path} is not an RQ2-LCB alignment record")
    if record.get("task_order") != tasks:
        raise StopRun(f"{path}: task order differs from configs/rq2lcb.json")
    for which in ("lw", "three_seed"):
        if record["inputs"][which]["sha256"] != inputs[which]["sha256"]:
            raise StopRun(f"{path}: {which} digest differs from the input's")
    if record.get("config", {}).get("sha256") != sha256_file(CONFIG_PATH):
        raise StopRun(f"{path} was written under another configs/rq2lcb.json")
    return record


def task_arrays(lw, three, rel_tol: float, n_hp: int, n_seeds: int) -> dict[str, np.ndarray]:
    """The derived arrays of one task from a values=True lw record and 3seed record, in ascending id order."""
    order = np.argsort(np.asarray(lw.ids, dtype=np.int64), kind="stable")
    ids = np.asarray(lw.ids, dtype=np.int64)[order]
    hp = np.asarray(lw.hp, dtype=float).reshape(len(lw.ids), n_hp)[order]
    lw_hp = {int(c): row for c, row in zip(ids, hp)}
    ts_order = np.argsort(np.asarray(three.ids, dtype=np.int64), kind="stable")
    ts_ids = np.asarray(three.ids, dtype=np.int64)[ts_order]
    ts_hp = np.asarray(three.hp, dtype=float).reshape(len(three.ids), n_hp)[ts_order]
    return {
        "ids": ids,
        "hp": hp,
        "val_ce": np.asarray(lw.val, dtype=float).reshape(len(lw.ids), -1)[order],
        "train_ce": np.asarray(lw.train, dtype=float).reshape(len(lw.ids), -1)[order],
        "model_parameters": np.asarray(lw.model_parameters, dtype=float)[order],
        "three_seed_ids": ts_ids,
        "three_seed_val_ce": np.asarray(three.val, dtype=float).reshape(len(three.ids), n_seeds)[ts_order],
        "three_seed_config_equal": np.array([int(c) in lw_hp and hp_equal(list(lw_hp[int(c)]), list(row), rel_tol)
                                             for c, row in zip(ts_ids, ts_hp)], dtype=bool).reshape(len(ts_ids)),
    }


def run(cfg: dict, alignment_path: Path, git_hash: str) -> dict:
    require_clean(git_hash, DIRTY_PATHS)
    derived = Path(cfg["inputs"]["derived_root"])
    if derived.exists():
        raise StopRun(f"{derived} exists; the conversion runs once")
    tasks = manifest_tasks(cfg)
    inputs = check_inputs(cfg)
    record = checked_alignment(alignment_path, cfg, tasks, inputs)
    pinned = {name: v["key"] for name, v in record["keys"].items()}
    names = cfg["hyperparameters"]["names"]
    ts = cfg["inputs"]["three_seed"]
    with open_lw(Path(inputs["lw"]["path"])) as handle:
        lw = read_lw(iter_configs(handle), tasks, names, pinned, values=True)
    with open_zip_member(Path(inputs["three_seed"]["path"]), ts["member"]) as handle:
        three = read_three_seed(iter_configs(handle), tasks, names, ts["budget_used"], ts["seeds"], pinned, values=True)
    if set(pinned) != set(record["keys"]) or any(pinned[k] != v["key"] for k, v in record["keys"].items()):
        raise StopRun("a key found now differs from alignment.json's")
    again = alignment(lw, three, tasks, pinned, cfg)
    for task in tasks:
        a, b = record["tasks"][task], again["tasks"][task]
        for field in ("lw_ids", "equal_ids", "epoch_1_index", "epoch_50_index", "three_seed_ids_at_budget"):
            if a[field] != b[field]:
                raise StopRun(f"{task}: {field} differs from alignment.json ({a[field]} recorded, {b[field]} now)")
    tmp = derived.parent / f".{derived.name}.tmp-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    files = {}
    try:
        for task in tasks:
            arrays = task_arrays(lw[task], three[task], cfg["alignment"]["equal_rel_tol"], len(names), len(ts["seeds"]))
            check_arrays(arrays, task)
            path = tmp / f"{task}.npz"
            np.savez(path, **arrays)
            with np.load(path, allow_pickle=False) as z:
                check_arrays({k: z[k] for k in z.files}, str(path))
            files[f"{task}.npz"] = {"task": task, "sha256": sha256_file(path), "ids": int(len(arrays["ids"])),
                                    "three_seed_ids": int(len(arrays["three_seed_ids"]))}
        manifest = {"kind": "leaguetst_rq2lcb_derived", "amendment": "A41 (RQ2-LCB), docs/PLAN.md",
                    "git_hash": git_hash, "inputs": inputs,
                    "alignment": {"path": str(alignment_path), "sha256": sha256_file(alignment_path),
                                  "branch": record["branch"]},
                    "config": {"path": str(CONFIG_PATH.relative_to(ROOT)), "sha256": sha256_file(CONFIG_PATH)},
                    "keys": pinned, "arrays": list(ARRAYS), "task_order": tasks, "files": files,
                    "note": "validation and training fields, config vectors and model_parameters only; no test field"}
        (tmp / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
        tmp.rename(derived)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()
    cfg = load_config()
    manifest = run(cfg, ROOT / cfg["outputs"]["alignment"], checked_git_hash(ROOT, DIRTY_PATHS))
    print(f"wrote {cfg['inputs']['derived_root']}: {len(manifest['files'])} task files and MANIFEST.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
