"""Fresh-seed values of search runs' picks (A3, and A25's ETTh1-target E4 tests).

A run's pick at budget b is its incumbent after spending b full-run
equivalents (30 epochs each), with the table's no-incumbent rule, exactly
as scripts/picks.py computes it. Its fresh value is the mean validation MSE
of that config over the two fresh seeds (4001 and 4002, ledger item PICK).
One value per search run, so per-run values feed the same two-sample
seed-level permutation test as the AUC comparisons (A25).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from leaguetst.search.replay import FULL_RUN_EPOCHS, Table, load_runs, no_incumbent_value, regret_from_trace

FRESH_SEEDS = (4001, 4002)
FRESH_PREFIX = "fresh@"


def is_fresh_metric(metric: Any) -> bool:
    return isinstance(metric, str) and metric.startswith(FRESH_PREFIX)


def fresh_budget(metric: str) -> int:
    return int(metric[len(FRESH_PREFIX):])


def fresh_means(pick_rows: Iterable[dict[str, Any]]) -> dict[str, float]:
    """Config id -> mean best validation MSE over the fresh seeds, for configs with every fresh seed."""
    by_config: dict[str, dict[int, float]] = defaultdict(dict)
    for row in pick_rows:
        by_config[row["config_id"]][int(row["seed"])] = float(row["best_val_mse"])
    return {c: float(np.mean([v[s] for s in FRESH_SEEDS])) for c, v in by_config.items() if all(s in v for s in FRESH_SEEDS)}


def run_pick(run: dict[str, Any], table: Table, budget_runs: int) -> str | None:
    _, cid = regret_from_trace(run["trace"], table, budget_runs * FULL_RUN_EPOCHS, no_incumbent_value(table))
    return cid


def method_values(table: Table, runs: list[dict[str, Any]], fresh: dict[str, float], method: str, budget_runs: int) -> list[float]:
    """One fresh value per run of ``method``, in search-seed order; refuses if any pick lacks fresh seeds."""
    chosen = sorted((r for r in runs if r["method"] == method), key=lambda r: int(r["seed"]))
    if not chosen:
        raise KeyError(f"no runs of {method}")
    values = []
    for run in chosen:
        cid = run_pick(run, table, budget_runs)
        if cid is None or cid not in fresh:
            raise ValueError(f"{method} seed {run['seed']}: pick {cid} at {budget_runs} has no fresh-seed runs")
        values.append(fresh[cid])
    return values


def fresh_claim_values(table: Table, runs_dir: Path, pick_rows: Iterable[dict[str, Any]], method: str, baseline: str,
                       metric: str) -> tuple[list[float], list[float]]:
    """a_values and b_values of a fresh-seed comparison at the budget named by ``metric`` ("fresh@25")."""
    runs = load_runs(Path(runs_dir))
    fresh = fresh_means(pick_rows)
    budget = fresh_budget(metric)
    return method_values(table, runs, fresh, method, budget), method_values(table, runs, fresh, baseline, budget)
