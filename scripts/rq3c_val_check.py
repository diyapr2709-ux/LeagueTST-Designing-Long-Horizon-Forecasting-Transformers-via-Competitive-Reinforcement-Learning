"""A35 addendum 1 fallback check: re-score every RQ3C checkpoint on the validation windows (validation only).

Before final_v2 is written, every RQ3C run's checkpoint must reproduce its recorded validation MSE within 1e-6 through
the NumPy path that scripts/eval_test.py's preflight uses (leaguetst.eval.rescore.load_numpy_state and
validation_windows, leaguetst.eval.numpy_model.numpy_patchtst_forward in chunks of 256, the same tolerance). If any run
fails or is missing, final_v2 is not built and RQ3C is reported as validation-only (A35 addendum 1). Nothing here reads
a test row: only data/trainval is opened. Writes results/verify/RQ3C/preflight_val.json.

    python scripts/rq3c_val_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

INPUT_LEN = {"ETTh1": 336, "ILI": 104}  # as scripts/eval_test.py
VAL_TOLERANCE = 1e-6  # as scripts/eval_test.py
CHUNK = 256  # as scripts/eval_test.py numpy_forecast


def checkpoint(row: dict) -> Path:
    """The checkpoint path scripts/build_prereg_spec.py registers for a row."""
    return ROOT / "results" / "runs" / row["item"] / f"{row['dataset']}_T{row['horizon']}_s{row['seed']}" / "ckpt" / f"{row['config_id']}.pt"


def check_rows(rows: list[dict], rescore: Callable[[dict], float], tolerance: float = VAL_TOLERANCE) -> dict:
    """Re-score every row with ``rescore`` and compare with its recorded val.mse; a raised error is a failure."""
    runs, problems = [], []
    for row in rows:
        entry = {"config_id": row["config_id"], "horizon": int(row["horizon"]), "seed": int(row["seed"]),
                 "registered": float(row["val"]["mse"])}
        try:
            entry["rescored"] = float(rescore(row))
            entry["gap"] = abs(entry["rescored"] - entry["registered"])
            entry["ok"] = entry["gap"] <= tolerance
        except Exception as error:  # any failure keeps RQ3C out of final_v2
            entry.update({"rescored": None, "gap": None, "ok": False, "error": repr(error)})
        if not entry["ok"]:
            problems.append(f"{entry['config_id']} T={entry['horizon']} seed {entry['seed']}: "
                            + (entry.get("error") or f"gap {entry['gap']:.3e} > {tolerance:g}"))
        runs.append(entry)
    gaps = [r["gap"] for r in runs if r["gap"] is not None]
    return {"runs": runs, "problems": problems, "n": len(runs), "passed": len(runs) - len(problems),
            "worst_gap": max(gaps) if gaps else None, "tolerance": tolerance, "pass": bool(runs) and not problems}


def numpy_rescore(row: dict) -> float:
    """Validation MSE of a checkpoint through the eval_test preflight's NumPy path."""
    from leaguetst.eval.numpy_model import numpy_patchtst_forward
    from leaguetst.eval.rescore import load_numpy_state, validation_windows

    horizon = int(row["horizon"])
    state = load_numpy_state(checkpoint(row), row["checkpoint_sha256"])
    inputs, targets = validation_windows(ROOT / "data" / "trainval", row["dataset"], INPUT_LEN[row["dataset"]], horizon)
    preds = np.concatenate([numpy_patchtst_forward(state, row["model_config"], inputs[i:i + CHUNK], horizon)
                            for i in range(0, len(inputs), CHUNK)])
    return float(((preds - targets) ** 2).mean())


def main() -> int:
    from leaguetst.ledger import read_rows
    from leaguetst.utils.githash import checked_git_hash

    rows = [r for r in read_rows(ROOT / "results" / "ledger.jsonl") if r["item"] == "RQ3C"]
    result = check_rows(rows, numpy_rescore)
    result["git_hash"] = checked_git_hash(ROOT, ("leaguetst", "scripts"))
    out = ROOT / "results" / "verify" / "RQ3C" / "preflight_val.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(f"RQ3C validation re-score: {result['passed']} of {result['n']} within {VAL_TOLERANCE:g}, worst gap "
          f"{result['worst_gap']:.3e}; {'PASS' if result['pass'] else 'FAIL'}; wrote {out.relative_to(ROOT)}")
    for p in result["problems"]:
        print("  " + p)
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
