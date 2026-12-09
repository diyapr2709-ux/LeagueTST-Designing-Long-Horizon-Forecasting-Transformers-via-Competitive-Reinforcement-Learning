"""RQ2-LCB (A41): the alignment check, before any value. Writes results/rq2lcb/alignment.json.

Reads, from data_2k_lw.json and bench_full.json (streamed from its zip, never extracted), task names, config ids,
config blocks, budget keys, key names, curve lengths and the epoch index field; no metric value
(leaguetst.lcbench.parse with values=False). Test keys are dropped by the decoder at parse time.

Records, per task: the share of lw config ids whose seven hyperparameters equal the 3seed budget-50 block of the
same id within 1e-12 relative, and the curve index of epoch 1 and of epoch 50; globally: the exact keys used for
validation cross-entropy, training cross-entropy, model_parameters and the epoch index (each the single key ending
in the suffix, in every config of every task; critic R.6), whether every task reaches 99% (the branch) and the git
hash. The layout and seed-key strings of configs/rq2lcb.json are expectations: a structure that differs stops.

Stops and writes nothing when: an input fails its SHA-256 check; a listed task is absent from either file; a key
match is not unique; the epoch field does not identify epoch 1 and epoch 50 in every task; alignment.json exists; or
this script, leaguetst/lcbench or configs/rq2lcb.json has uncommitted changes (one run at a clean commit).

Example:
    python scripts/rq2lcb_align.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaguetst.lcbench.align import alignment  # noqa: E402
from leaguetst.lcbench.parse import read_lw, read_three_seed  # noqa: E402
from leaguetst.lcbench.schema import (CONFIG_PATH, StopRun, check_inputs, load_config, manifest_tasks,  # noqa: E402
                                      require_clean, sha256_file)
from leaguetst.lcbench.stream import iter_configs, open_lw, open_zip_member  # noqa: E402
from leaguetst.utils.githash import checked_git_hash  # noqa: E402

DIRTY_PATHS = ("scripts/rq2lcb_align.py", "leaguetst/lcbench", "configs/rq2lcb.json")


def run(cfg: dict, out: Path, git_hash: str) -> dict:
    require_clean(git_hash, DIRTY_PATHS)
    if out.exists():
        raise StopRun(f"{out} exists; the alignment check runs once")
    tasks = manifest_tasks(cfg)
    inputs = check_inputs(cfg)
    names = cfg["hyperparameters"]["names"]
    ts = cfg["inputs"]["three_seed"]
    pinned: dict[str, str] = {}
    with open_lw(Path(inputs["lw"]["path"])) as handle:
        lw = read_lw(iter_configs(handle), tasks, names, pinned, values=False)
    with open_zip_member(Path(inputs["three_seed"]["path"]), ts["member"]) as handle:
        three = read_three_seed(iter_configs(handle), tasks, names, ts["budget_used"], ts["seeds"], pinned, values=False)
    record = alignment(lw, three, tasks, pinned, cfg)
    record.update({"git_hash": git_hash, "inputs": inputs,
                   "config": {"path": str(CONFIG_PATH.relative_to(ROOT)), "sha256": sha256_file(CONFIG_PATH)},
                   "task_order": tasks})
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=1) + "\n")
    tmp.rename(out)
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=None, help="default: configs/rq2lcb.json outputs.alignment")
    args = parser.parse_args()
    cfg = load_config()
    out = Path(args.out) if args.out else ROOT / cfg["outputs"]["alignment"]
    record = run(cfg, out, checked_git_hash(ROOT, DIRTY_PATHS))
    print(f"wrote {out}: branch {record['branch']} (aligned: {record['aligned']}); keys "
          + ", ".join(f"{k}={v['key']}" for k, v in record["keys"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
