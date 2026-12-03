"""Train the named arms of one arms file at several horizons and seeds in one process (A35, item RQ3C).

The arms file has the layout modal_app.final reads: {"dataset", "epochs", "patience", "arms": [{"name",
"model_config", "seeds"}]}. Every (horizon, seed) pair gets the same record layout as scripts/run_local.py
and the Modal jobs (results/runs/<item>/<dataset>_T<horizon>_s<seed>/records, ckpt, perwindow), the same
worker (leaguetst.table.worker_main) and the same recipe (leaguetst.table.recipe with the file's epochs and
patience). One process trains every pair it is given, so the environment is imported once per cluster task;
a record that exists is skipped, so a relaunch resumes.

The arm functions are Soumitra's from his 3 Dec run_local.py change (5e97caa1), moved here because
scripts/run_local.py is pinned by docs/e4b.sha256 and docs/is1.sha256 and must not change before IS1 ends.

    python scripts/rq3_control_run.py --item RQ3C --arms-file configs/rq3_control_etth1.json \
        --horizons 96 --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def arm_entries(path: Path, dataset: str, seed: int) -> list[tuple[str, dict]]:
    """The (name, model_config) pairs of every arm in ``path`` that lists ``seed``, in file order.

    Arm names are the record keys, so they must be distinct; the dataset must match.
    """
    spec = json.loads(Path(path).read_text())
    if spec.get("dataset") != dataset:
        raise SystemExit(f"{path}: dataset {spec.get('dataset')!r} is not {dataset!r}")
    names = [arm["name"] for arm in spec["arms"]]
    if len(set(names)) != len(names):
        raise SystemExit(f"{path}: duplicate arm names")
    return [(arm["name"], dict(arm["model_config"])) for arm in spec["arms"]
            if int(seed) in [int(s) for s in arm["seeds"]]]


def arm_recipe_args(path: Path, epochs: int, patience: int) -> tuple[int, int]:
    """The spec's epochs and patience when it gives them, else the given defaults."""
    spec = json.loads(Path(path).read_text())
    return int(spec.get("epochs", epochs)), int(spec.get("patience", patience))


def arm_seeds(path: Path) -> list[int]:
    """Every seed any arm lists, ascending."""
    spec = json.loads(Path(path).read_text())
    return sorted({int(s) for arm in spec["arms"] for s in arm["seeds"]})


def parse_horizons(text: str) -> list[int]:
    horizons = [int(h) for h in text.split(",") if h.strip()]
    if not horizons or len(set(horizons)) != len(horizons) or any(h <= 0 for h in horizons):
        raise SystemExit(f"--horizons must list distinct positive integers, got {text!r}")
    return horizons


def parse_seeds(text: str) -> list[int] | None:
    """A comma-separated seed list, or None for every seed the arms list (A35 addendum 3: seed blocks per task)."""
    if not text:
        return None
    seeds = [int(x) for x in text.split(",") if x.strip()]
    if not seeds or len(set(seeds)) != len(seeds):
        raise SystemExit(f"--seeds must list distinct integers, got {text!r}")
    return seeds


def plan(path: Path, dataset: str, horizons: list[int],
         seeds: list[int] | None = None) -> list[tuple[int, int, list[tuple[str, dict]]]]:
    """(horizon, seed, entries) for every pair with at least one arm, horizons outer, seeds ascending.

    ``seeds`` restricts the pairs to those seeds; a seed no arm lists is refused.
    """
    listed = arm_seeds(path)
    if seeds is not None:
        unknown = sorted(set(seeds) - set(listed))
        if unknown:
            raise SystemExit(f"--seeds names seeds no arm lists: {unknown}")
    out = []
    for horizon in horizons:
        for seed in (sorted(seeds) if seeds is not None else listed):
            entries = arm_entries(path, dataset, seed)
            if entries:
                out.append((horizon, seed, entries))
    return out


def git_hash() -> str:
    """HEAD (with -dirty when leaguetst/ or configs/ changed), or a checked LEAGUETST_GIT_HASH on a copy without .git."""
    from leaguetst.utils.githash import checked_git_hash

    return checked_git_hash(ROOT, ("leaguetst", "configs"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--item", required=True)
    parser.add_argument("--arms-file", required=True)
    parser.add_argument("--horizons", required=True, help="comma-separated forecast horizons, e.g. 96,192")
    parser.add_argument("--seeds", default="", help="comma-separated seeds to train (default: every seed the arms list)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and train nothing")
    args = parser.parse_args()

    path = Path(args.arms_file)
    dataset = json.loads(path.read_text())["dataset"]
    horizons = parse_horizons(args.horizons)
    epochs, patience = arm_recipe_args(path, 100, 100)
    todo = plan(path, dataset, horizons, parse_seeds(args.seeds))
    print(f"{args.item} {dataset}: {len(todo)} (horizon, seed) pairs, {sum(len(e) for _, _, e in todo)} runs, "
          f"epochs {epochs}, patience {patience}, device {args.device}", flush=True)
    if args.dry_run:
        for horizon, seed, entries in todo:
            print(f"  T={horizon} seed {seed}: {', '.join(name for name, _ in entries)}")
        return 0

    from leaguetst.table import recipe, worker_main

    sha = git_hash()
    training = recipe(dataset, epochs=epochs, patience=patience)
    totals = {"done": 0, "skipped": 0, "failed": 0}
    start = time.time()
    for horizon, seed, entries in todo:
        out_dir = ROOT / "results" / "runs" / args.item / f"{dataset}_T{horizon}_s{seed}"
        (out_dir / "records").mkdir(parents=True, exist_ok=True)
        job = {"item": args.item, "dataset": dataset, "horizon": horizon, "seed": seed, "training": training,
               "git_hash": sha, "workers": 1, "threads_per_worker": 4, "trainval_dir": str(ROOT / "data" / "trainval")}
        print(f"{args.item} {dataset} T={horizon} seed {seed}: {len(entries)} configs on {args.device}, git {sha}",
              flush=True)
        result = worker_main(job, entries, str(out_dir), args.device)
        for key in totals:
            totals[key] += int(result.get(key, 0))
        print(f"  {result} after {time.time() - start:.0f} s", flush=True)
    totals["seconds"] = round(time.time() - start, 1)
    print(totals, flush=True)
    return 0 if not totals["failed"] else 1


if __name__ == "__main__":
    sys.exit(main())
