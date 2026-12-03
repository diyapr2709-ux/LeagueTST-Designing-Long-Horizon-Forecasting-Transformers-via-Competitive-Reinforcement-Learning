"""Train named arms (an E6-style spec) on this machine with the audited recipe, outside Modal.

The spec is the JSON layout modal_app.final reads: {"dataset", "epochs", "patience", "arms": [{"name",
"model_config", "seeds"}]}. One call trains, at one (horizon, seed), every arm that lists that seed, through the
same worker (leaguetst.table.worker_main), recipe (leaguetst.table.recipe) and record layout
(results/runs/<item>/<dataset>_T<horizon>_s<seed>/records and ckpt) as the Modal jobs and scripts/run_local.py,
which this script imports and does not change (run_local.py is pinned by docs/e4b.sha256 and docs/is1.sha256).
Records reach the ledger with scripts/collect_runs.py --no-download.

    python scripts/run_arms.py --item E6C --dataset ETTh1 --horizon 336 --seed 2021 \
        --arms-file configs/rq3_control_etth1.json --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_local import git_hash  # noqa: E402


def arm_entries(path: Path, dataset: str, seed: int) -> list[tuple[str, dict]]:
    """The (name, model_config) pairs of every arm in ``path`` that lists ``seed``, in file order.

    Arm names are the record keys, so they must be distinct; the spec's dataset must match.
    """
    spec = json.loads(Path(path).read_text())
    if spec.get("dataset") != dataset:
        raise SystemExit(f"{path}: dataset {spec.get('dataset')!r} is not {dataset!r}")
    names = [arm["name"] for arm in spec["arms"]]
    if len(set(names)) != len(names):
        raise SystemExit(f"{path}: duplicate arm names")
    return [(arm["name"], dict(arm["model_config"])) for arm in spec["arms"] if int(seed) in [int(s) for s in arm["seeds"]]]


def arm_recipe_args(path: Path, epochs: int, patience: int) -> tuple[int, int]:
    """The spec's epochs and patience when it gives them, else the fallbacks."""
    spec = json.loads(Path(path).read_text())
    return int(spec.get("epochs", epochs)), int(spec.get("patience", patience))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--item", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arms-file", required=True)
    parser.add_argument("--epochs", type=int, default=100, help="used only when the spec gives none")
    parser.add_argument("--patience", type=int, default=100, help="used only when the spec gives none")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    from leaguetst.table import recipe, worker_main

    entries = arm_entries(Path(args.arms_file), args.dataset, args.seed)
    if not entries:
        raise SystemExit(f"no arm in {args.arms_file} lists seed {args.seed}")
    epochs, patience = arm_recipe_args(Path(args.arms_file), args.epochs, args.patience)
    out_dir = ROOT / "results" / "runs" / args.item / f"{args.dataset}_T{args.horizon}_s{args.seed}"
    (out_dir / "records").mkdir(parents=True, exist_ok=True)
    job = {"item": args.item, "dataset": args.dataset, "horizon": args.horizon, "seed": args.seed,
           "training": recipe(args.dataset, epochs=epochs, patience=patience), "git_hash": git_hash(),
           "workers": 1, "threads_per_worker": args.threads, "trainval_dir": str(ROOT / "data" / "trainval")}
    print(f"{args.item} {args.dataset} T={args.horizon} seed {args.seed}: {[k for k, _ in entries]} on {args.device}, "
          f"{epochs} epochs, git {job['git_hash']}", flush=True)
    start = time.time()
    totals = worker_main(job, entries, str(out_dir), args.device)
    totals["seconds"] = round(time.time() - start, 1)
    print(totals, flush=True)
    return 0 if not totals.get("failed") else 1


if __name__ == "__main__":
    sys.exit(main())
