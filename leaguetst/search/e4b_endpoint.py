"""E4b's primary endpoint, shared by scripts/e4b_analysis.py and gate G4 (docs/prereg_E4b.md).

Per search run: its picks at budgets 25 and 50 (the incumbent after that
many full-run equivalents, scripts/picks.py's rule), each scored by its mean
validation MSE over the fresh seeds 4001 and 4002 retrained on the E4b
hardware (ledger item PICK_E4B); the endpoint is the mean of the two. Arms
are paired by search seed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from leaguetst.search.fresh import fresh_means, run_pick
from leaguetst.search.replay import Table

PICK_ITEM = "PICK_E4B"
BUDGETS = (25, 50)
METRIC = "fresh@25+50"


def load_runs_tree(path: Path) -> list[dict[str, Any]]:
    """Every run record in any *_runs.jsonl under ``path`` (E4b writes one folder per seed shard)."""
    runs = []
    for file in sorted(Path(path).rglob("*_runs.jsonl")):
        runs += [json.loads(line) for line in file.read_text().splitlines() if line.strip()]
    return runs


def method_runs(runs: list[dict[str, Any]], method: str) -> dict[int, dict[str, Any]]:
    """Runs of one method keyed by search seed; refuses a seed that appears twice."""
    out: dict[int, dict[str, Any]] = {}
    for run in runs:
        if run["method"] != method:
            continue
        seed = int(run["seed"])
        if seed in out:
            raise ValueError(f"{method} has two runs at search seed {seed}")
        out[seed] = run
    return out


def endpoint(run: dict[str, Any], table: Table, fresh: dict[str, float], budgets: Iterable[int] = BUDGETS) -> float:
    """Mean over budgets of the pick's fresh-seed value; refuses a pick without fresh seeds."""
    values = []
    for b in budgets:
        cid = run_pick(run, table, b)
        if cid is None or cid not in fresh:
            raise ValueError(f"{run['method']} seed {run['seed']}: pick {cid} at {b} has no fresh-seed runs")
        values.append(fresh[cid])
    return float(np.mean(values))


def picks_of(run: dict[str, Any], table: Table, budgets: Iterable[int] = BUDGETS) -> list[str]:
    return [c for c in (run_pick(run, table, b) for b in budgets) if c is not None]


def paired_values(table: Table, runs_a: list[dict], runs_b: list[dict], pick_rows: Iterable[dict], method: str,
                  baseline: str, seeds: Iterable[int], budgets: Iterable[int] = BUDGETS) -> tuple[list[float], list[float], list[int]]:
    """Endpoint values of ``method`` and ``baseline`` on the registered seeds both arms completed, in seed order."""
    return paired_from_fresh(table, runs_a, runs_b, fresh_means(pick_rows), method, baseline, seeds, budgets)


def paired_from_fresh(table: Table, runs_a: list[dict], runs_b: list[dict], fresh: dict[str, float], method: str,
                      baseline: str, seeds: Iterable[int], budgets: Iterable[int] = BUDGETS) -> tuple[list[float], list[float], list[int]]:
    """As :func:`paired_values`, from fresh-seed means already computed."""
    budgets = tuple(budgets)
    a_runs, b_runs = method_runs(runs_a, method), method_runs(runs_b, baseline)
    common = [s for s in sorted(set(seeds)) if s in a_runs and s in b_runs]
    a = [endpoint(a_runs[s], table, fresh, budgets) for s in common]
    b = [endpoint(b_runs[s], table, fresh, budgets) for s in common]
    return a, b, common
