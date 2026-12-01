"""AB7 part 1, headroom audit (docs/prereg_ablations.md, Amendment AB7, (a) to (c)). Descriptive, post hoc. CPU.

X, per table: the mean fresh-seed validation MSE of random search's picks (ledger item PICK, seeds 4001 and 4002;
E3 random search, seeds 0 to 29, picks at budgets 25 and 50 by scripts/picks.py's rule) minus a near-oracle level,
in the registered pooled seed SD and in raw MSE, at budget 25, budget 50 and their mean (the E4b endpoint).
  primary: the mean E3b seed-3001 value of the 5 configs with the lowest E1 Table.true_value among the 64 with an
  E3b row;
  sensitivity, optimistic (no patience-10 stop): E6 table_best, the mean over its E6 seeds other than 2021 to 2023
  of each seed's lowest validation value in epochs 1 to 30.
Interval: 95% percentile bootstrap, 4000 resamples, seed 0, resampling the search seeds and, independently, the
near-oracle's configs or seeds.
Y: the detectable differences committed before AB7 (results/e4b/power.json at the E4b endpoint, the ST-power.json
pick rows at budgets 25 and 50). Class: exists, absent or undetermined, as registered.

Part (d) is not computed: its registered text leaves the choices listed under part_d in the output open.
Ledger rows are kept or skipped on their item field alone, so no PICK_E4B row is used, and nothing under
results/e4b/search/, results/e4b/picks/ or results/zaratan/ is opened (tests/test_ab7_headroom.py).

    .venv/bin/python scripts/ablations/headroom.py
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, provenance, setting, sha256, write_json  # noqa: E402

import picks  # noqa: E402  (common puts scripts/ on the path)
from leaguetst.search.replay import Table, load_runs  # noqa: E402

TABLES = (("ETTh1", 336), ("ILI", 24))
# The registered unit (AB7 (a)): the pooled seed SD as docs/REPORT_DRAFT.md prints it.
POOLED_SD = {"ETTh1": 0.0132, "ILI": 0.009787}
BUDGETS = (25, 50)
MEAN_ENDPOINT = "mean_25_50"
ENDPOINTS = ("25", "50", MEAN_ENDPOINT)
SEARCH_SEEDS = list(range(30))
ITEMS = ("E1", "E3b", "E6", "PICK")
E3B_SEED, E3B_CONFIGS, TOP = 3001, 64, 5
E6_ARM, E6_SELECTING_SEEDS, E6_EPOCHS = "table_best", (2021, 2022, 2023), 30
RESAMPLES, BOOT_SEED, QUANTILES = 4000, 0, (0.025, 0.975)
ST_POWER = "results/ablations/ST-power.json"
E4B_POWER = "results/e4b/power.json"
OUTPUT = "results/ablations/AB7-headroom.json"

# Fixed sentences, docs/novelty_plan_2026-12-01.md section 5, N1 (filled by the class at the E4b endpoint).
N1 = {
    "exists": "the table's near-best configs beat random search's picks on fresh seeds by more than E4b's "
              "registered primary test detects at 80% power (descriptive, post hoc audit)",
    "absent": "even the table's near-best configs beat random search's picks on fresh seeds by less than E4b's "
              "registered primary tests detect, so even a near-perfect optimizer would have had under 80% power for "
              "a registered rejection at these budgets (descriptive, post hoc audit)",
    "undetermined": "the descriptive headroom audit cannot tell whether a near-perfect optimizer would have been "
                    "detected",
}

PART_D = {
    "computed": False,
    "reason": "the registered text of (d) leaves these choices open, so nothing is computed until a dated note "
              "fixes them",
    "open_choices": [
        "lookups: E3's noise rule (one of the two remaining seeds drawn per config and search seed, A2) or "
        "holdout_build's noise-free two-seed means (noise 0); the two give different picks",
        "the number of configs in the top q% of 2,368 (23.68, 59.2 and 118.4 before rounding)",
        "what one draw holds: how many near-oracle values (one per search seed?), with or without replacement, "
        "and whether random search's 30 replayed values stay fixed or are resampled",
        "E3's Holm level: the family size (22 tests in docs/claims/E3.json or 36 in the pick family) and which "
        "Holm step",
        "the relabellings per simulated permutation test (permutation_test draws 100,000 at 30 against 30)",
        "how the three held-out seeds combine: power per held seed, or pooled",
        "search seeds needed for 80% power: whether both arms grow, how random search's values beyond 30 are "
        "made (more replays or resampling), the grid of seed counts, and for which q and budget",
        "endpoints: budgets 25 and 50 only, or also their mean",
    ],
}


def random_picks(dataset: str, horizon: int, table: Table) -> dict[int, dict[int, str]]:
    """E3 random search's pick at budgets 25 and 50, per search seed, by scripts/picks.py's incumbent rule."""
    runs = [r for r in load_runs(ROOT / "results" / "search" / "E3" / f"{dataset}_T{horizon}") if r["method"] == "random"]
    if sorted(int(r["seed"]) for r in runs) != SEARCH_SEEDS:
        raise ValueError(f"{dataset}: E3 random search must have exactly seeds 0 to 29")
    chosen: dict[int, dict[int, str]] = {}
    for _, seed, budget, cid in picks.incumbents(runs, table):
        if budget in BUDGETS:
            if cid is None:
                raise ValueError(f"{dataset}: random seed {seed} has no pick at budget {budget}")
            chosen.setdefault(seed, {})[budget] = cid
    return chosen


def primary_oracle(e3b_rows: list[dict], table: Table) -> list[dict[str, Any]]:
    """The 5 configs with the lowest E1 Table.true_value among the 64 with an E3b seed-3001 row, and their E3b values."""
    rows = [r for r in e3b_rows if int(r["seed"]) == E3B_SEED]
    by_id = {r["config_id"]: r for r in rows}
    if len(rows) != E3B_CONFIGS or len(by_id) != E3B_CONFIGS:
        raise ValueError(f"expected {E3B_CONFIGS} distinct E3b configs at seed {E3B_SEED}, found {len(by_id)}")
    ranked = sorted(by_id, key=table.true_value)
    if table.true_value(ranked[TOP - 1]) == table.true_value(ranked[TOP]):
        raise ValueError("a tie at the fifth E1 table mean: the top 5 is not defined")
    return [{"config_id": cid, "e1_true_value": table.true_value(cid), "e1_seeds": sorted(table.obs[cid]),
             "e3b_seed": E3B_SEED, "value": float(by_id[cid]["best_val_mse"]), "device": by_id[cid]["device"],
             "gpu": by_id[cid]["gpu"], "row_id": by_id[cid]["row_id"]} for cid in ranked[:TOP]]


def sensitivity_oracle(e6_rows: list[dict]) -> list[dict[str, Any]]:
    """E6 table_best: per seed outside 2021 to 2023, the lowest validation value in epochs 1 to 30."""
    rows = sorted((r for r in e6_rows if r["config_id"] == E6_ARM and int(r["seed"]) not in E6_SELECTING_SEEDS),
                  key=lambda r: int(r["seed"]))
    if not rows or len({int(r["seed"]) for r in rows}) != len(rows):
        raise ValueError("E6 table_best needs one row per seed")
    out = []
    for r in rows:
        curve = [float(v) for v in r["val_curve"][:E6_EPOCHS]]
        if len(curve) < E6_EPOCHS or not all(math.isfinite(v) for v in curve):
            raise ValueError(f"E6 table_best seed {r['seed']}: fewer than {E6_EPOCHS} finite epochs")
        out.append({"seed": int(r["seed"]), "value": min(curve), "epoch": int(np.argmin(curve)) + 1,
                    "device": r["device"], "gpu": r["gpu"], "row_id": r["row_id"]})
    return out


def endpoint_columns(per_seed: np.ndarray) -> dict[str, np.ndarray]:
    """Each search seed's value at budget 25, at budget 50 and their mean (the E4b endpoint)."""
    return {"25": per_seed[:, 0], "50": per_seed[:, 1], MEAN_ENDPOINT: per_seed.mean(axis=1)}


def x_intervals(per_seed: np.ndarray, oracle: np.ndarray, sd: float) -> dict[str, dict[str, dict[str, float]]]:
    """X at each endpoint with its percentile bootstrap interval, in raw MSE and in pooled seed-SD units.

    ``per_seed`` holds one row per search seed (its pick's fresh value at budgets 25 and 50), ``oracle`` the
    near-oracle's values. One generator with seed 0 per call: the search-seed draws come first, then the
    near-oracle draws, and the three endpoints share them.
    """
    rng = np.random.default_rng(BOOT_SEED)
    seed_draws = rng.integers(0, len(per_seed), (RESAMPLES, len(per_seed)))
    oracle_draws = rng.integers(0, len(oracle), (RESAMPLES, len(oracle)))
    level = oracle[oracle_draws].mean(axis=1)
    out = {}
    for name, column in endpoint_columns(per_seed).items():
        boots = column[seed_draws].mean(axis=1) - level
        x = float(column.mean() - oracle.mean())
        low, high = (float(q) for q in np.quantile(boots, QUANTILES))
        out[name] = {"raw_mse": {"x": x, "low": low, "high": high},
                     "sd_units": {"x": x / sd, "low": low / sd, "high": high / sd}}
    return out


def y_ranges(dataset: str, sd: float) -> dict[str, dict[str, Any]]:
    """Y, the registered detectable differences in pooled seed-SD units, with the exact rows used."""
    out: dict[str, dict[str, Any]] = {}
    rows = json.loads((ROOT / ST_POWER).read_text())["rows"]
    for budget in BUDGETS:
        pattern = re.compile(rf"{re.escape(dataset)} picks: .+ vs random @{budget}")
        used = {r["comparison"]: {"detectable_80": r["detectable_80"], "sd_units": r["detectable_80"] / sd}
                for r in rows if pattern.fullmatch(r["comparison"])}
        if not used:
            raise ValueError(f"no ST-power row for {dataset} at budget {budget}")
        values = [v["sd_units"] for v in used.values()]
        out[str(budget)] = {"source": ST_POWER, "field": "detectable_80 / pooled seed SD", "low": min(values),
                            "high": max(values), "rows": used}
    pairs = json.loads((ROOT / E4B_POWER).read_text())[dataset]["pairs"]
    if len(pairs) != 6:
        raise ValueError(f"{dataset}: expected the six pairs of results/e4b/power.json, found {len(pairs)}")
    used = {name: p["detectable_primary_n20_sd_units"] for name, p in pairs.items()}
    out[MEAN_ENDPOINT] = {"source": E4B_POWER, "field": "detectable_primary_n20_sd_units", "low": min(used.values()),
                          "high": max(used.values()), "rows": used}
    return out


def classify(low: float, high: float, y_low: float, y_high: float) -> str:
    """(c): exists if X's lower end is at least the largest Y, absent if its upper end is below the smallest Y."""
    if low >= y_high:
        return "exists"
    if high < y_low:
        return "absent"
    return "undetermined"


def combine(primary: str, sensitivity: str) -> str:
    """(c): undetermined when the primary and sensitivity readings disagree."""
    return primary if primary == sensitivity else "undetermined"


def device_counts(rows: list[dict]) -> dict[str, int]:
    """Rows per device and GPU name, for example "cuda NVIDIA A10G" or "mps"."""
    return dict(sorted(Counter(f"{r['device']} {r['gpu']}".strip() for r in rows).items()))


def pick_devices(chosen: dict[int, dict[int, str]], pick_rows: list[dict]) -> dict[str, Any]:
    """Device and GPU of every PICK row behind random search's picks, and their counts per budget."""
    budgets_of: dict[str, set[int]] = {}
    for by_budget in chosen.values():
        for budget, cid in by_budget.items():
            budgets_of.setdefault(cid, set()).add(budget)
    used = sorted((r for r in pick_rows if r["config_id"] in budgets_of and int(r["seed"]) in picks.FRESH_SEEDS),
                  key=lambda r: (r["config_id"], int(r["seed"])))
    listed = [{"config_id": r["config_id"], "seed": int(r["seed"]), "device": r["device"], "gpu": r["gpu"],
               "row_id": r["row_id"], "budgets": sorted(budgets_of[r["config_id"]])} for r in used]
    counts = {"all": device_counts(listed)}
    for budget in BUDGETS:
        counts[str(budget)] = device_counts([r for r in listed if budget in r["budgets"]])
    return {"rows": listed, "counts": counts}


def row_digest(rows: list[dict]) -> str:
    return hashlib.sha256("\n".join(sorted(r["row_id"] for r in rows)).encode()).hexdigest()


def audit(dataset: str, horizon: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Parts (a) to (c) for one table, and the ledger rows it read (counts and row-id digests by item)."""
    sd = POOLED_SD[dataset]
    rows = {item: picks.ledger(item, dataset, horizon) for item in ITEMS}
    table = Table(rows["E1"])
    chosen = random_picks(dataset, horizon, table)
    fresh = picks.fresh_values(dataset, horizon)
    missing = sorted({cid for by_budget in chosen.values() for cid in by_budget.values() if cid not in fresh})
    if missing:
        raise ValueError(f"{dataset}: random picks without both fresh seeds: {missing}")
    per_seed = np.array([[fresh[chosen[s][b]] for b in BUDGETS] for s in SEARCH_SEEDS])
    primary = primary_oracle(rows["E3b"], table)
    sensitivity = sensitivity_oracle(rows["E6"])
    oracles = {"primary": np.array([c["value"] for c in primary]), "sensitivity": np.array([s["value"] for s in sensitivity])}
    x = {name: x_intervals(per_seed, values, sd) for name, values in oracles.items()}
    y = y_ranges(dataset, sd)
    classes = {}
    for endpoint in ENDPOINTS:
        each = {name: classify(x[name][endpoint]["sd_units"]["low"], x[name][endpoint]["sd_units"]["high"],
                               y[endpoint]["low"], y[endpoint]["high"]) for name in x}
        classes[endpoint] = {"class": combine(each["primary"], each["sensitivity"]), **each}
    result = {
        "dataset": dataset, "horizon": horizon, "pooled_seed_sd": sd, "table_seed_sd": table.seed_sd(),
        "random_search": {
            "item": "E3", "method": "random", "search_seeds": SEARCH_SEEDS, "fresh_item": "PICK",
            "fresh_seeds": list(picks.FRESH_SEEDS),
            "picks": {str(b): {str(s): chosen[s][b] for s in SEARCH_SEEDS} for b in BUDGETS},
            "values": {name: column.tolist() for name, column in endpoint_columns(per_seed).items()},
            "mean": {name: float(column.mean()) for name, column in endpoint_columns(per_seed).items()},
            "devices": pick_devices(chosen, rows["PICK"]),
        },
        "near_oracle": {
            "primary": {"rule": "ledger item E3b, seed 3001: the 5 configs with the lowest E1 Table.true_value "
                                "among the 64 with an E3b row", "configs": primary, "level": float(oracles["primary"].mean()),
                        "device_counts": device_counts(primary)},
            "sensitivity": {"rule": "E6 table_best: mean over its E6 seeds other than 2021 to 2023 of each seed's "
                                    "lowest val_curve value in epochs 1 to 30",
                            "label": "optimistic: no patience-10 stop", "config_id": E6_ARM,
                            "seeds": sensitivity, "level": float(oracles["sensitivity"].mean()),
                            "device_counts": device_counts(sensitivity)},
        },
        "x": x, "y": y, "class": classes, "n1_sentence": N1[classes[MEAN_ENDPOINT]["class"]],
    }
    read = {"rows": {item: len(rows[item]) for item in ITEMS}, "row_ids_sha256": {item: row_digest(rows[item]) for item in ITEMS}}
    return result, read


def inputs() -> list[str]:
    files = [ST_POWER, E4B_POWER, "scripts/picks.py"]
    for dataset, horizon in TABLES:
        files += sorted(str(p.relative_to(ROOT)) for p in (ROOT / "results" / "search" / "E3" / f"{dataset}_T{horizon}").glob("*_runs.jsonl"))
    return files


def compute() -> dict[str, Any]:
    tables, ledger = {}, {}
    for dataset, horizon in TABLES:
        tables[setting(dataset)], ledger[setting(dataset)] = audit(dataset, horizon)
    meta = provenance(__file__)
    meta["inputs_sha256"] = {path: sha256(ROOT / path) for path in inputs()}
    # The ledger file's own digest would cover rows of items AB7 never reads, so the rows read are fingerprinted.
    meta["ledger"] = {"path": "results/ledger.jsonl", "items_read": list(ITEMS), "kept_by": "item field only",
                      "by_table": ledger}
    return {"analysis": "AB7 part 1, headroom audit", "descriptive": True, "post_hoc": True,
            "registration": "docs/prereg_ablations.md, Amendment AB7, Part 1 (a) to (c)",
            "bootstrap": {"method": "percentile", "level": 0.95, "resamples": RESAMPLES, "seed": BOOT_SEED,
                          "resampled": "search seeds and, independently, the near-oracle's configs or seeds; one "
                                       "generator per table and reading, search-seed draws first, shared by the endpoints"},
            "endpoints": {"25": "budget 25", "50": "budget 50", MEAN_ENDPOINT: "mean of budgets 25 and 50 (the E4b endpoint)"},
            "tables": tables, "part_d": PART_D, "provenance": meta}


def main() -> int:
    write_json(ROOT / OUTPUT, compute())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
