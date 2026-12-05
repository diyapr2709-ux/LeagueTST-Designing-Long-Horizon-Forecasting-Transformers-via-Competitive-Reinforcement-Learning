"""A39: seed-level selection optimism of table_best at its selection horizon (validation, descriptive).

From the E6 ledger rows at the selection horizons, ETTh1 T=336 (table_best, patchtst42, table_best_revin_on) and
ILI T=24 (table_best, patchtst42): per run, the best validation MSE in epochs 1 to 30 (min of val_curve[:30], the
A23 column; selection used a 30-epoch cap), with the run's final best_val_mse beside it. Per arm, the mean over
seeds 2024 to 2030 minus the mean over seeds 2021 to 2023, with a Welch 95% interval (Welch-Satterthwaite degrees of
freedom, scipy.stats.t). patchtst42 and the twin are controls for any seed-block effect. table_best's E1 values at
seeds 2021 to 2023 (the E1 rows of table_best's config_id at that horizon) are printed beside for reference. Arms,
horizons and seeds are fixed here, not options; other horizons are not read.

    python scripts/selection_optimism.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaguetst.ledger import read_rows  # noqa: E402
from leaguetst.models.config import ForecasterConfig  # noqa: E402
from leaguetst.search.feasible import config_id  # noqa: E402

ARMS = {("ETTh1", 336): ("table_best", "patchtst42", "table_best_revin_on"), ("ILI", 24): ("table_best", "patchtst42")}
SELECTED = "table_best"
SELECTION_SEEDS = (2021, 2022, 2023)
FRESH_SEEDS = tuple(range(2024, 2031))
EPOCHS = 30
LEVEL = 0.95
OUTPUT = ROOT / "results" / "optimism" / "selection_seeds.json"


def best_in_cap(row: dict, epochs: int = EPOCHS) -> float:
    """The lowest validation MSE in epochs 1 to ``epochs``: report.py's A23 column, min of val_curve[:epochs].

    Refused when that part of the curve is empty or holds a non-finite value.
    """
    curve = [float(v) for v in (row.get("val_curve") or [])[:epochs]]
    if not curve or not all(math.isfinite(v) for v in curve):
        raise SystemExit(f"{row['config_id']} seed {row['seed']}: no finite validation curve in epochs 1 to {epochs}")
    return min(curve)


def welch(selection: list[float], fresh: list[float], level: float = LEVEL) -> dict:
    """mean(fresh) minus mean(selection) with a two-sided Welch t interval (Welch-Satterthwaite df)."""
    a, b = np.asarray(selection, dtype=float), np.asarray(fresh, dtype=float)
    if a.size < 2 or b.size < 2:
        raise SystemExit("a Welch interval needs at least two values per block")
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    if va + vb == 0:
        raise SystemExit("both seed blocks have zero variance: the Welch interval is not defined")
    df = (va + vb) ** 2 / (va ** 2 / (a.size - 1) + vb ** 2 / (b.size - 1))
    half = float(stats.t.ppf(0.5 + level / 2, df)) * math.sqrt(va + vb)
    diff = float(b.mean() - a.mean())
    return {"selection_mean": float(a.mean()), "fresh_mean": float(b.mean()), "diff": diff, "se": math.sqrt(va + vb),
            "df": float(df), "level": level, "low": diff - half, "high": diff + half}


def arm_runs(rows: list[dict], dataset: str, horizon: int, arm: str) -> list[dict]:
    """The arm's E6 rows at one setting, exactly one per seed 2021 to 2030 and one model config, in seed order."""
    runs = [r for r in rows if r["item"] == "E6" and r["dataset"] == dataset and int(r["horizon"]) == horizon
            and r["config_id"] == arm]
    seeds = sorted(int(r["seed"]) for r in runs)
    if seeds != sorted(SELECTION_SEEDS + FRESH_SEEDS):
        raise SystemExit(f"E6 {arm} {dataset} T={horizon}: expected one row per seed 2021 to 2030, found seeds {seeds}")
    if len({json.dumps(r["model_config"], sort_keys=True) for r in runs}) != 1:
        raise SystemExit(f"E6 {arm} {dataset} T={horizon}: the model config differs between seeds")
    return sorted(runs, key=lambda r: int(r["seed"]))


def e1_reference(rows: list[dict], dataset: str, horizon: int, cid: str) -> dict:
    """E1 best_val_mse of one config at seeds 2021 to 2023 (the first appended row per seed), for reference only."""
    values, counts = {}, {}
    for seed in SELECTION_SEEDS:
        found = [r for r in rows if r["item"] == "E1" and r["dataset"] == dataset and int(r["horizon"]) == horizon
                 and r["config_id"] == cid and int(r["seed"]) == seed]
        counts[str(seed)] = len(found)
        values[str(seed)] = float(found[0]["best_val_mse"]) if found else None
    present = [v for v in values.values() if v is not None]
    return {"config_id": cid, "values": values, "rows_per_seed": counts,
            "mean": float(np.mean(present)) if len(present) == len(SELECTION_SEEDS) else None}


def analyse(rows: list[dict]) -> dict:
    """Per selection horizon and arm: seed values, both seed-block differences and table_best's E1 reference."""
    out = {}
    for (dataset, horizon), arms in ARMS.items():
        setting = {}
        for arm in arms:
            runs = arm_runs(rows, dataset, horizon, arm)
            cid = config_id(ForecasterConfig(**runs[0]["model_config"]))
            per_seed = {str(r["seed"]): {"best_in_epochs_1_30": best_in_cap(r), "final": float(r["best_val_mse"]),
                                         "gpu": r.get("gpu") or r.get("device") or "unknown", "row_id": r["row_id"]}
                        for r in runs}
            block = lambda seeds, key: [per_seed[str(s)][key] for s in seeds]
            entry = {"config_id": cid, "selected": arm == SELECTED, "seeds": per_seed,
                     "best_in_epochs_1_30": welch(block(SELECTION_SEEDS, "best_in_epochs_1_30"),
                                                  block(FRESH_SEEDS, "best_in_epochs_1_30")),
                     "final": welch(block(SELECTION_SEEDS, "final"), block(FRESH_SEEDS, "final"))}
            if arm == SELECTED:
                entry["e1_reference"] = e1_reference(rows, dataset, horizon, cid)
            setting[arm] = entry
        out[f"{dataset}_T{horizon}"] = {"dataset": dataset, "horizon": horizon, "arms": setting}
    return out


def main() -> int:
    rows = [r for r in read_rows(ROOT / "results" / "ledger.jsonl") if r["item"] in ("E1", "E6")]
    from leaguetst.utils.githash import checked_git_hash

    result = {"selection_seeds": list(SELECTION_SEEDS), "fresh_seeds": list(FRESH_SEEDS), "epochs": EPOCHS,
              "level": LEVEL, "settings": analyse(rows), "git_hash": checked_git_hash(ROOT, ("leaguetst", "scripts"))}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    for name, setting in result["settings"].items():
        for arm, entry in setting["arms"].items():
            w = entry["best_in_epochs_1_30"]
            print(f"{name} {arm:20s} fresh minus selection {w['diff']:+.4f} [{w['low']:+.4f}, {w['high']:+.4f}]")
    print(f"wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
