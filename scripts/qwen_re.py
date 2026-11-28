"""K4 fallback (amendment A33): regularized evolution with Qwen as the mutation step, on a local GPU.

Runs leaguetst.architect.qwen_re on a table (ledger item E1) at the replay
budget of amendment A3 (100 full-run equivalents), with the oracle, budget,
observation noise and random streams of scripts/replay.py, so search seed s
starts from the same initial population as RE's seed s. Each finished seed
is appended to <out>/K4F/<dataset>_T<horizon>/qwen_re_runs.jsonl in the
replay record layout plus the mutation counts; a relaunch skips seeds
already written. scripts/replay.py --item K4F --summarize-only then writes
the descriptive in-table summary, and scripts/picks.py collects the picks.

Example:
    python scripts/qwen_re.py --dataset ILI --horizon 24 --seeds 0-9 --device mps
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from leaguetst.architect.qwen_re import MutationLog, QwenMutator, regularized_evolution_llm  # noqa: E402
from leaguetst.architect.runner import MODEL, REVISION  # noqa: E402
from leaguetst.ledger import read_rows  # noqa: E402
from leaguetst.search.replay import FULL_RUN_EPOCHS, Space, Table, run_method  # noqa: E402
from replay import BUDGETS, observation_noise  # noqa: E402

METHOD = "qwen_re"


def parse_seeds(text: str) -> list[int]:
    if "-" in text:
        low, high = text.split("-")
        return list(range(int(low), int(high) + 1))
    return [int(s) for s in text.split(",")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--seeds", default="0-9")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--item", default="K4F", help="output item folder under results/search (smoke tests use another)")
    parser.add_argument("--budget-runs", type=int, default=BUDGETS[-1], help="budget in full-run equivalents")
    parser.add_argument("--out", default=str(ROOT / "results" / "search"))
    args = parser.parse_args()

    import torch

    torch.manual_seed(0)
    rows = [r for r in read_rows(ROOT / "results" / "ledger.jsonl") if r["item"] == "E1" and r["dataset"] == args.dataset
            and int(r["horizon"]) == args.horizon]
    table = Table(rows)
    space = Space(table.ids)
    noise = observation_noise(table)
    out_dir = Path(args.out) / args.item / f"{args.dataset}_T{args.horizon}"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{METHOD}_runs.jsonl"
    done = {json.loads(line)["seed"] for line in path.read_text().splitlines() if line.strip()} if path.exists() else set()
    git_hash = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    mutator = QwenMutator(MODEL, REVISION, args.device, args.dataset, args.horizon, space)
    for seed in parse_seeds(args.seeds):
        if seed in done:
            continue
        torch.manual_seed(seed)
        log = MutationLog()
        start = time.time()
        oracle = run_method(regularized_evolution_llm(mutator, log), table, space, args.budget_runs * FULL_RUN_EPOCHS, seed, noise)
        record = {"method": METHOD, "seed": seed, "k": 1, "noise_sd": noise, "spent": oracle.spent, "lookups": len(oracle.charged),
                  "trace": oracle.trace, "charges": [list(c) for c in oracle.charges], "mutation_calls": log.calls,
                  "model_children": log.model_children, "fallbacks": log.fallbacks, "reasons": log.reasons, "seconds": time.time() - start,
                  "device": args.device, "machine": platform.machine(), "torch": torch.__version__, "model": MODEL,
                  "revision": REVISION, "git_hash": git_hash}
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(f"{args.dataset} seed {seed}: {len(oracle.charged)} lookups, {log.model_children} model children, "
              f"{log.fallbacks} fallbacks, {record['seconds']:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
