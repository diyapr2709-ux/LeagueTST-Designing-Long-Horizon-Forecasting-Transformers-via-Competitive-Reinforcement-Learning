"""Train listed table configs on this machine (Apple MPS or CPU) with the audited recipe.

The same worker as the Modal jobs (leaguetst.table.worker_main), the same record layout
(results/runs/<item>/<dataset>_T<horizon>_s<seed>/records and ckpt), the same recipe
(leaguetst.table.recipe), one worker process. Records then reach the ledger with
scripts/collect_runs.py --no-download. The record carries device "mps" (or "cpu") and an
empty gpu name, so a reader can always tell these runs from the Modal ones.

    .venv/bin/python scripts/run_local.py --item PICK --dataset ILI --horizon 24 --seed 4001 \
        --ids-file results/picks/ILI_T24_ids_2.txt
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def git_hash() -> str:
    """HEAD (with -dirty when leaguetst/ or configs/ changed); a cluster copy without .git passes LEAGUETST_GIT_HASH."""
    if os.environ.get("LEAGUETST_GIT_HASH"):
        return os.environ["LEAGUETST_GIT_HASH"]
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "leaguetst", "configs"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    return head + ("-dirty" if dirty else "")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--item", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--ids-file", required=True)
    parser.add_argument("--limit", type=int, default=0, help="train only the first N ids (bridge checks)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    import torch

    from leaguetst.search import configs_by_id
    from leaguetst.table import recipe, worker_main

    if args.device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS is not available on this machine")
    table = configs_by_id()
    keys = [k.strip() for k in Path(args.ids_file).read_text().split() if k.strip()]
    unknown = [k for k in keys if k not in table]
    if unknown:
        raise SystemExit(f"unknown config ids: {unknown[:5]}")
    if args.limit:
        keys = keys[: args.limit]
    entries = [(k, table[k].to_dict()) for k in keys]
    out_dir = ROOT / "results" / "runs" / args.item / f"{args.dataset}_T{args.horizon}_s{args.seed}"
    (out_dir / "records").mkdir(parents=True, exist_ok=True)
    job = {"item": args.item, "dataset": args.dataset, "horizon": args.horizon, "seed": args.seed,
           "training": recipe(args.dataset, epochs=args.epochs, patience=args.patience), "git_hash": git_hash(),
           "workers": 1, "threads_per_worker": 4, "trainval_dir": str(ROOT / "data" / "trainval")}
    print(f"{args.item} {args.dataset} T={args.horizon} seed {args.seed}: {len(entries)} configs on {args.device}, "
          f"git {job['git_hash']}", flush=True)
    start = time.time()
    totals = worker_main(job, entries, str(out_dir), args.device)
    totals["seconds"] = round(time.time() - start, 1)
    print(totals, flush=True)
    return 0 if not totals.get("failed") else 1


if __name__ == "__main__":
    sys.exit(main())
