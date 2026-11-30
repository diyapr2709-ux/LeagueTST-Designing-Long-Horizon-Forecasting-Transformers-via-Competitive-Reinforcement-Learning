"""Split an E4b pick list into parts for a zrun MIG array (one part and one fresh seed per task).

Reads results/e4b/picks/<setting>_ids_<batch>.txt (written by scripts/e4b_analysis.py collect), writes
results/e4b/picks/parts/<setting>_b<batch>_part<k>.txt round-robin, and prints the command whose task t trains part
t // 2 at seed 4001 + t % 2 with scripts/run_local.py under item PICK_E4B. The parts sit outside the glob that
collect reads, so they never count as a new batch.

    python scripts/e4b_pick_parts.py --dataset ETTh1 --batch 1 --parts 20
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HORIZON = {"ILI": 24, "ETTh1": 336}


def split(ids: list[str], parts: int) -> list[list[str]]:
    return [ids[k::parts] for k in range(parts) if ids[k::parts]]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=sorted(HORIZON))
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--parts", type=int, required=True)
    args = parser.parse_args()
    setting = f"{args.dataset}_T{HORIZON[args.dataset]}"
    ids = [line.strip() for line in (ROOT / "results" / "e4b" / "picks" / f"{setting}_ids_{args.batch}.txt").read_text().split()
           if line.strip()]
    folder = ROOT / "results" / "e4b" / "picks" / "parts"
    folder.mkdir(parents=True, exist_ok=True)
    chunks = split(ids, args.parts)
    for k, chunk in enumerate(chunks):
        (folder / f"{setting}_b{args.batch}_part{k}.txt").write_text("\n".join(chunk) + "\n")
    print(f"{len(ids)} configs in {len(chunks)} parts; array size {2 * len(chunks)}")
    print(f"'P=$((ZRUN_TASK / 2)); SEED=$((4001 + ZRUN_TASK % 2)); python scripts/run_local.py --item PICK_E4B "
          f"--dataset {args.dataset} --horizon {HORIZON[args.dataset]} --seed $SEED --device cuda "
          f"--ids-file results/e4b/picks/parts/{setting}_b{args.batch}_part$P.txt'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
