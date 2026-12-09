"""A40 (RQ3X): score saved checkpoints on the Mac CPU, on validation and on the later segment; once per stage.

For each family task of the stage (train: the training-side families and the exchange_fx control; heldout: the
RL-held-out families, only once results/rq3x/heldout_release.json exists), the checkpoints of (a), the s296 twin
table at seed 2021 (XT, XT_PILOT or RQ3X_S296 by precedence of existence), and of (c), PatchTST/42 with instance
normalisation on and off at seeds 2021 to 2030 (RQ3X_PT42), are:

1. checked against their records' SHA-256 (Refusals, item 4: a mismatch leaves the later items, counted);
2. re-scored on validation on the Mac CPU (torch, float32, leaguetst.models.PatchTST from the checkpoint, windows in
   order, complete batches, no drop_last); a re-score off best_val_mse by more than 1e-6 x max(1, best_val_mse) leaves
   the later items, counted;
3. scored on the later segment, when the family's later reading is not refused, with the later rows read once
   through leaguetst.external.later's logged loader (one relaunch: --relaunch TASK=LOG_LINE_ID at the same commit,
   only for a task whose run wrote no output), scaled with the task's training-row standardizer; whole segment and
   the descriptive halves.

Outputs: results/rq3x/later/<task>.json (per checkpoint: SHA-256, CPU validation MSE, later MSE whole and per half,
array digests; the git hash and every input's SHA-256) and per-window arrays under
/Users/diyap/leaguetst_external/later_scores/<task>/<item>/<key>_s<seed>.npy (later) and ..._val.npy (CPU
validation), outside the repository, files 0444. Never writes to results/external/ledger.jsonl or results/runs/.

Stage T runs only after prereg/final_v2.json is committed, or with --final-v2-decision quoting the owner's dated
decision from committed docs/PLAN.md.

    .venv/bin/python scripts/rq3x_later.py --stage train --runs XT=results/runs/XT XT_PILOT=<pilot folder> ...
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaguetst.external import guard  # noqa: E402
from leaguetst.external import rq3x_config as rc  # noqa: E402
from leaguetst.external import rq3x_records as rr  # noqa: E402
from leaguetst.external.later import (  # noqa: E402
    AccessLog,
    LaterRefused,
    half_windows,
    later_dataset,
    load_later,
    require_mac_cpu,
    score,
    within_tolerance,
)
from leaguetst.external.tasks import MANIFEST_NAME, build_task_splits, load_task_values  # noqa: E402
from leaguetst.utils import sha256_file  # noqa: E402

FORBIDDEN_OUTPUTS = (Path("results") / "runs", rc.EXTERNAL_LEDGER)


class TaskStopped(RuntimeError):
    """A task the scorer stops without writing anything for it (an operational refusal of the later read)."""


def check_output_path(path: Path, root: Path) -> None:
    """A40 R8: the scorer never writes to results/external/ledger.jsonl or results/runs/."""
    resolved = Path(path).resolve()
    for bad in FORBIDDEN_OUTPUTS:
        target = (root / bad).resolve()
        if resolved == target or target in resolved.parents:
            raise SystemExit(f"{path}: the scorer never writes under {bad}")


def write_array(path: Path, values: np.ndarray, replace: bool) -> str:
    """Write a per-window array, read-only; refuses to overwrite unless this is the logged relaunch."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not replace:
            raise SystemExit(f"{path} exists; per-window arrays are written once (a relaunch may replace them)")
        os.chmod(path, 0o644)
        path.unlink()
    with open(path, "wb") as handle:
        np.save(handle, np.asarray(values, dtype=np.float64), allow_pickle=False)
    os.chmod(path, 0o444)
    return sha256_file(path)


def score_task(group: str, task: str, entry: dict[str, Any], *, root: Path, rq3x: dict[str, Any],
               records: rr.Records, specs: dict[str, dict[str, Any]], tasks_root: Path, scores_root: Path,
               relaunch: str, git_hash: str, stage: str) -> dict[str, Any]:
    """Score one family task; returns its output document (written by the caller)."""
    spec_list = list(specs.values())
    manifest_sha256, gpu = rr.manifest_digest(spec_list, task)
    task_dir = tasks_root / task
    if sha256_file(task_dir / MANIFEST_NAME) != manifest_sha256:
        raise SystemExit(f"{task}: the task folder's manifest differs from the one the specs pin; nothing written")
    spec_task = next(s["tasks"][task] for s in spec_list if task in s.get("tasks", {}))
    if "shape" not in spec_task:
        raise SystemExit(f"{task}: the pinning spec does not state the task's shape")
    checkpoints, notes = rr.family_checkpoints(records, task, spec_task, manifest_sha256, rq3x, root)
    notes = {"xt_pilot_used": notes["xt_pilot_used"]}
    datasets, standardizer, manifest = build_task_splits(task_dir, ("val",))
    _, raw = load_task_values(task_dir)
    input_len, horizon = int(manifest["input_len"]), int(manifest["horizon"])
    n_vars = datasets["val"].n_vars
    later_doc: dict[str, Any] = {"read": False}
    later_set = None
    build = AccessLog(root / rc.ACCESS_LOG).last_build(task)
    if entry.get("later_refused"):
        later_doc["refused"] = entry["later_refused"]
    elif build and build["outcome"] == "refused" and build.get("kind") == "registered":
        later_doc["refused"] = f"later rows refused at build (A40, Refusals, item 2): {build['reason']}"
    else:
        # Only the two registered refusals above are written (code verifier F7). Any other loader refusal (no store,
        # a second read, a wrong relaunch id) stops this task and writes nothing for it.
        try:
            values, later_manifest = load_later(task, "scorer", relaunch=relaunch, root=root,
                                                store_root=rq3x["later"]["store_root"], git_hash=git_hash)
        except LaterRefused as error:
            raise TaskStopped(f"{task}: {error}; nothing written for this task") from error
        else:
            scaled = standardizer.transform(raw)
            later_set = later_dataset(scaled, standardizer.transform(values), input_len, horizon)
            halves = half_windows(len(values), horizon, len(later_set))
            later_doc = {"read": True, "rows": int(len(values)), "windows": int(len(later_set)),
                         "halves": {k: [int(v[0]), int(v[-1])] if len(v) else [] for k, v in halves.items()},
                         "half_windows": {k: int(len(v)) for k, v in halves.items()},
                         "manifest_sha256": later_manifest["files"]["later.npy"]["sha256"],
                         "access_line_id": _last_read_line(root, task)}
    tolerance = float(rq3x["statistics"]["cpu_rescore_tolerance"]["absolute"])
    rows = []
    for c in checkpoints:
        out = {k: c.get(k) for k in ("kind", "config_id", "seed", "item", "usable", "reason")}
        if not c["usable"]:
            rows.append(out)
            continue
        row = c["row"]
        out["best_val_mse"] = float(row["best_val_mse"])
        out["best_epoch"] = int(row["best_epoch"])
        out["checkpoint_sha256"] = row["checkpoint_sha256"]
        path = Path(c["checkpoint"])
        if not path.is_file() or sha256_file(path) != row["checkpoint_sha256"]:
            out["checkpoint_ok"] = False
            out["later_items"] = "left: checkpoint SHA-256 differs from its record (Refusals, item 4)"
            rows.append(out)
            continue
        out["checkpoint_ok"] = True
        sets = {"val": datasets["val"]}
        if later_set is not None:
            sets["later"] = later_set
        scored = score(path, c["model_config"], n_vars, input_len, horizon, sets, int(c["training"]["batch_size"]))
        key = f"{c['config_id']}_s{c['seed']}"
        folder = scores_root / task / c["item"]
        out["cpu_val_mse"] = scored["val"]["mse"]
        out["within_tolerance"] = within_tolerance(scored["val"]["mse"], row["best_val_mse"], tolerance)
        out["val_array"] = {"path": str(folder / f"{key}_val.npy"),
                            "sha256": write_array(folder / f"{key}_val.npy", scored["val"]["per_window"], bool(relaunch))}
        if not out["within_tolerance"]:
            out["later_items"] = "left: CPU validation re-score off best_val_mse beyond 1e-6 x max(1, value) (item 4)"
        elif "later" in scored:
            per_window = scored["later"]["per_window"]
            out["later_mse"] = scored["later"]["mse"]
            for name, index in half_windows(later_doc["rows"], horizon, len(per_window)).items():
                out[f"{name}_mse"] = float(per_window[index].mean()) if len(index) else None
            out["later_array"] = {"path": str(folder / f"{key}.npy"),
                                  "sha256": write_array(folder / f"{key}.npy", per_window, bool(relaunch))}
        rows.append(out)
    return {"kind": "leaguetst_rq3x_later", "registration": rc.REGISTRATION, "stage": stage, "group": group,
            "task": task, "input_len": input_len, "horizon": horizon, "git_hash": git_hash, "later": later_doc,
            "notes": notes, "checkpoints": rows, "device": "Mac CPU, torch float32",
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def _last_read_line(root: Path, task: str) -> str:
    reads = AccessLog(root / rc.ACCESS_LOG).reads(task)
    return reads[-1]["line_id"] if reads else ""


def preflight(tasks: list, *, records: rr.Records, specs: dict[str, dict[str, Any]], tasks_root: Path,
              rq3x: dict[str, Any], root: Path) -> None:
    """Refusals, item 5, before anything is written: every task's pinned manifest, its folder and its record files."""
    spec_list = list(specs.values())
    for _, task, _ in tasks:
        manifest_sha256, _ = rr.manifest_digest(spec_list, task)
        if sha256_file(tasks_root / task / MANIFEST_NAME) != manifest_sha256:
            raise rr.InputMismatch(f"{task}: the task folder's manifest differs from the one the specs pin")
        spec_task = next(s["tasks"][task] for s in spec_list if task in s.get("tasks", {}))
        rr.family_checkpoints(records, task, spec_task, manifest_sha256, rq3x, root)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=rc.STAGES)
    parser.add_argument("--runs", nargs="*", default=[],
                        help="ITEM=FOLDER of fetched records, ckpt/ and perwindow/ (default results/runs/ITEM)")
    parser.add_argument("--tasks-root", help="default: configs/external_tasks.json's tasks_root")
    parser.add_argument("--relaunch", nargs="*", default=[], help="TASK=LOG_LINE_ID of the failed scorer read")
    parser.add_argument("--final-v2-decision", default="", help="stage T: the owner's dated decision, quoted from PLAN")
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    require_mac_cpu()
    rq3x = rc.load_rq3x(root)
    problems = [p for p in (rc.git_problem(rc.CONFIG, root), rc.clean_problem(root),
                            rc.stage_gate(root, args.stage, args.final_v2_decision)) if p]
    from leaguetst.utils.githash import checked_git_hash

    git_hash = checked_git_hash(root, ("leaguetst", "scripts"))
    if git_hash.endswith("-dirty"):
        problems.append("the worktree is not clean")
    if not (root / rc.EXTERNAL_LEDGER).is_file():
        problems.append(f"{rc.EXTERNAL_LEDGER} is missing")
    if problems:
        print("refused, nothing written: " + "; ".join(problems), file=sys.stderr)
        return 1
    families = rc.load_families(root)
    config = json.loads((root / rc.TASKS_CONFIG).read_text(encoding="utf-8"))
    tasks_root = Path(args.tasks_root or config["tasks_root"])
    scores_root = guard.check_outside_repo(rq3x["later"]["scores_root"], "later-score root", root)
    runs = {item: Path(folder) for item, folder in rc.parse_pairs(args.runs, "--runs").items()}
    roots = {item: runs.get(item, root / "results" / "runs" / item) for item in rr.ALL_ITEMS}
    relaunch = rc.parse_pairs(args.relaunch, "--relaunch")
    records = rr.Records(root / rc.EXTERNAL_LEDGER, roots)
    if records.duplicates:
        print(f"refused, nothing written: the ledger holds conflicting rows {records.duplicates[:3]}", file=sys.stderr)
        return 1
    specs = rr.load_specs(root / rc.SPECS)
    inputs = {"families.json": sha256_file(root / rc.FAMILIES), str(rc.EXTERNAL_LEDGER): sha256_file(root / rc.EXTERNAL_LEDGER),
              **{f"specs/{k}": v["_sha256"] for k, v in specs.items()}}
    tasks = rc.stage_tasks(families, rq3x, args.stage)
    try:
        preflight(tasks, records=records, specs=specs, tasks_root=tasks_root, rq3x=rq3x, root=root)
    except rr.InputMismatch as error:
        print(f"refused, nothing written: {error}", file=sys.stderr)
        return 1
    written = 0
    stopped: list[str] = []
    for group, task, entry in tasks:
        out = root / rc.LATER_JSON / f"{task}.json"
        check_output_path(out, root)
        if out.exists():
            print(f"{task}: scored already ({out}); a stage is scored once")
            continue
        try:
            document = score_task(group, task, entry, root=root, rq3x=rq3x, records=records, specs=specs,
                                  tasks_root=tasks_root, scores_root=scores_root, relaunch=relaunch.get(task, ""),
                                  git_hash=git_hash, stage=args.stage)
        except TaskStopped as error:
            stopped.append(str(error))
            print(f"stopped: {error}", file=sys.stderr)
            continue
        document["inputs_sha256"] = inputs
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(document, indent=2, sort_keys=True, default=rc.jsonable) + "\n", encoding="utf-8")
        written += 1
        usable = sum(1 for c in document["checkpoints"] if c.get("usable"))
        print(f"{task}: {usable} usable checkpoints of {len(document['checkpoints'])}; later "
              + ("read" if document["later"]["read"] else f"refused ({document['later'].get('refused')})"))
    print(f"wrote {written} file(s) under {rc.LATER_JSON}")
    return 1 if stopped else 0


if __name__ == "__main__":
    raise SystemExit(main())
