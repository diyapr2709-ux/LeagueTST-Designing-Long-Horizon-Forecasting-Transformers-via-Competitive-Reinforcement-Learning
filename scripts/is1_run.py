"""IS1 runs on one CUDA GPU (docs/prereg_IS1.md): in-sample GRPO training and deployment on a table and its copies.

One call runs one table for a range of search seeds and the listed arms: each policy is trained on the table (or, for
a seed adopted from E4b, taken from results/is1/adopted.json and $IS1_ADAPTERS; scripts/is1_adopt.py) and deployed
frozen on the table, its held-out relabelled copy and that copy's instance-norm twin at the same search
seed; --prompted adds the untrained model on both copies. The driver is leaguetst.architect.runner.run_plan with
E4b's executor (scripts/e4b_run.py: execute, check_gpu, parse_seeds), unchanged.

Outputs, under --root (default results/is1):
    search/<table>_T<h>/<arms>_s<first>-<last>/   training.jsonl, errors.jsonl, starts.jsonl, copies.jsonl,
                                                  preflight.json, *_runs.jsonl (one folder per block and shard)
    adapters/<run name>/                          LoRA adapters (not committed; --adapters puts them elsewhere)
    smoke/<table>_T<h>/                           the smoke run (not used by the analysis)

Examples:
    python scripts/is1_run.py smoke --table ETTh1 --backend zaratan:diya
    python scripts/is1_run.py run --table ETTh1 --seeds 0-1 --arms league2 --prompted --backend zaratan:diya
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from e4b_run import check_gpu, execute, parse_seeds  # noqa: E402
from is1_adopt import check_plan, inside_repository  # noqa: E402
from leaguetst.architect import is1_plans, runner  # noqa: E402


def folder_name(arms: list[str], prompted: bool, seeds: list[int]) -> str:
    """One folder per block and shard, so two blocks of the same seeds never share a driver lock or a log."""
    return f"{'+'.join(arms)}{'+prompted' if prompted else ''}_s{seeds[0]}-{seeds[-1]}"


def build(args, seeds: list[int], arms: list[str], prompted: bool, adapters: Path, **overrides) -> dict:
    rows = runner.table_rows(args.table)
    return is1_plans.target_plan(args.table, arms, seeds, prompted, adapters_root=str(adapters), per_gpu=args.per_gpu,
                                 backend=args.backend, device=args.device, rows=rows, noise=runner.noise_sd(rows),
                                 **overrides)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "smoke"))
    parser.add_argument("--table", required=True, choices=sorted(runner.HORIZON))
    parser.add_argument("--seeds", default="0-1")
    parser.add_argument("--arms", default="league2,norelabel2")
    parser.add_argument("--prompted", action="store_true", help="also run the untrained model on both copies of each seed")
    parser.add_argument("--per-gpu", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--backend", required=True, help="where this runs, recorded in every job (zaratan:<login>)")
    parser.add_argument("--root", default=str(ROOT / "results" / "is1"))
    parser.add_argument("--adapters", help="where LoRA adapters go (default <root>/adapters)")
    parser.add_argument("--preflight", help="the preflight JSON of this job (scripts/is1_preflight.py), copied beside the records")
    args = parser.parse_args(argv)
    check_gpu(args.per_gpu, args.device)
    root = Path(args.root)
    adapters = Path(args.adapters) if args.adapters else root / "adapters"
    if inside_repository(adapters):
        raise SystemExit(f"adapters at {adapters} would sit inside the git tree; give --adapters \"$IS1_ADAPTERS\" on scratch")
    start = time.time()
    if args.command == "smoke":
        # Every code path at a small size (3 steps, 300-epoch episodes and deployments), timed for the SU check.
        plan = build(args, [0], list(is1_plans.ARMS), True, adapters / "smoke", steps=3, episode_budget=300,
                     deploy_budget=300)
        out = root / "smoke" / plan["name"]
    else:
        seeds = parse_seeds(args.seeds)
        arms = [a for a in args.arms.split(",") if a]
        plan = build(args, seeds, arms, args.prompted, adapters)
        out = root / "search" / plan["name"] / folder_name(arms, args.prompted, seeds)
        # Adopted E4b policies (results/is1/adopted.json, written before any deployment) are deployed, not trained.
        adopted = check_plan(plan, root)
        if adopted:
            print(f"adopted, not trained: {', '.join(adopted)}", flush=True)
        if (root / "adopted.json").exists():  # binds this folder to the adopted.json it launched with
            out.mkdir(parents=True, exist_ok=True)
            (out / "adopted.sha256").write_text(hashlib.sha256((root / "adopted.json").read_bytes()).hexdigest() + "\n")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "copies.jsonl", "a", encoding="utf-8") as handle:
        handle.write("".join(json.dumps(c) + "\n" for c in plan["copies"]))
    if args.preflight:
        (out / "preflight.json").write_text(Path(args.preflight).read_text())
    for job in plan["train_jobs"] + plan["search_jobs"]:
        job["starts_log"] = str(out / "starts.jsonl")  # a policy trained twice shows up as retried (A29, D7)
    print(f"{args.command} {args.table}: {len(plan['train_jobs'])} training and {len(plan['search_jobs'])} search jobs, "
          f"git {plan['train_jobs'][0]['git_hash']}, output {out}", flush=True)
    runner.run_plan(plan, out, execute)
    print(f"done in {time.time() - start:.0f}s; results in {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
