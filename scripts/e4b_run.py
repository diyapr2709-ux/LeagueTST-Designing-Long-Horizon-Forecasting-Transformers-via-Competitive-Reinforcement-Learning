"""E4b runs on one CUDA GPU (Zaratan A100, docs/prereg_E4b.md): GRPO training, deployment, prompted search.

One call runs one target table for a range of search seeds: every arm's
policy is trained on the other table and deployed frozen on the target at
the same search seed, and the prompted base model searches the target. The
driver loop is leaguetst.architect.runner.run_plan (E4's: a relaunch keeps
finished adapters and deployed seeds, an on-policy stop is never retrained,
a lock refuses a second launch on the same output). Each job runs in its own
process, ``--per-gpu`` at a time.

Outputs, under --root (default results/e4b):
    search/<target>_T<h>/s<first>-<last>/   training.jsonl, errors.jsonl, *_runs.jsonl
    adapters/<run name>/                    LoRA adapters (not committed; --adapters puts them elsewhere)
    smoke/...                               the smoke run (not used by the analysis)

Examples:
    python scripts/e4b_run.py smoke --target ILI --backend zaratan
    python scripts/e4b_run.py run --target ILI --seeds 0-4 --arms league2,league_e4,none2,norelabel2 --prompted --backend zaratan
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaguetst.architect import e4b_plans, runner  # noqa: E402

PEAK_GB = 8.0


def parse_seeds(text: str) -> list[int]:
    if "-" in text:
        low, high = text.split("-")
        return list(range(int(low), int(high) + 1))
    return [int(s) for s in text.split(",")]


def execute(kind: str, batches: list):
    """Each batch in parallel processes on the GPU, one batch after another."""
    from leaguetst.architect.llm2 import run_job

    context = mp.get_context("spawn")
    for batch in batches:
        try:
            with context.Pool(len(batch)) as pool:
                yield pool.starmap(run_job, [(kind, job) for job in batch])
        except Exception as error:  # the driver logs it with the batch's run names
            yield error


def check_gpu(per_gpu: int, device: str) -> None:
    import torch

    if not device.startswith("cuda"):
        return
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA GPU found")
    free, total = (x / 2**30 for x in torch.cuda.mem_get_info(0))
    print(f"GPU: {torch.cuda.get_device_name(0)}, {free:.1f} of {total:.1f} GB free, {per_gpu} job(s) at a time", flush=True)
    if per_gpu * PEAK_GB > free:
        raise SystemExit(f"{per_gpu} jobs need about {per_gpu * PEAK_GB:.0f} GB free; lower --per-gpu")


def build(args, seeds: list[int], arms: list[str], prompted: bool, root: Path, **overrides) -> dict:
    source = e4b_plans.other(args.target)
    rows_source, rows_target = runner.table_rows(source), runner.table_rows(args.target)
    adapters = Path(args.adapters) if args.adapters else root / "adapters"
    return e4b_plans.target_plan(args.target, arms, seeds, prompted, adapters_root=str(adapters),
                                 per_gpu=args.per_gpu, backend=args.backend, device=args.device, rows_source=rows_source,
                                 rows_target=rows_target, noise_source=runner.noise_sd(rows_source),
                                 noise_target=runner.noise_sd(rows_target), **overrides)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "smoke"))
    parser.add_argument("--target", required=True, choices=sorted(runner.HORIZON))
    parser.add_argument("--seeds", default="0-9")
    parser.add_argument("--arms", default="league2,league_e4")
    parser.add_argument("--prompted", action="store_true", help="also run qwen_prompted_v2 at each seed")
    parser.add_argument("--per-gpu", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--backend", required=True, help="where this runs, recorded in every job (Zaratan: zaratan)")
    parser.add_argument("--root", default=str(ROOT / "results" / "e4b"))
    parser.add_argument("--adapters", help="where LoRA adapters go (default <root>/adapters; on Zaratan node-local "
                                           "storage, so the fetch does not copy about 70 MB per policy)")
    args = parser.parse_args()
    check_gpu(args.per_gpu, args.device)
    root = Path(args.root)
    start = time.time()
    if args.command == "smoke":
        # Registered smoke (docs/prereg_E4b.md): every code path at a small size, timed for the SU projection.
        plan = build(args, [0], list(e4b_plans.ARMS), True, root / "smoke", steps=3, episode_budget=300, deploy_budget=300)
        out = root / "smoke" / plan["name"]
    else:
        seeds = parse_seeds(args.seeds)
        plan = build(args, seeds, [a for a in args.arms.split(",") if a], args.prompted, root)
        out = root / "search" / plan["name"] / f"s{seeds[0]}-{seeds[-1]}"
    out.mkdir(parents=True, exist_ok=True)
    for job in plan["train_jobs"] + plan["search_jobs"]:
        job["starts_log"] = str(out / "starts.jsonl")  # a policy trained twice shows up as retried (A29, D7)
    print(f"{args.command} {args.target}: {len(plan['train_jobs'])} training and {len(plan['search_jobs'])} search jobs, "
          f"git {plan['search_jobs'][0]['git_hash']}, output {out}", flush=True)
    runner.run_plan(plan, out, execute)
    print(f"done in {time.time() - start:.0f}s; results in {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
