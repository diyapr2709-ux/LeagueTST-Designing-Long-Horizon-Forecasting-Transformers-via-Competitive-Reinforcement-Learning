"""AB7 part (d) and the attempt-4 reachability check. Descriptive, post hoc. CPU.

docs/prereg_ablations.md, Amendment AB7, Part 1 (d), with the AB7 part (d) note of 8 Dec 2026, which fixes every
choice used here before any value was computed.

(d) ILI, in-table, held out (registered by AB7; the note fixes its open choices). For each held seed h in 2021, 2022
and 2023: random search is replayed on the other two seeds under E3's rule (each lookup sees one of the two, drawn
per search seed and config; noise 0), search seeds 0 to 999, to 50 full-run equivalents. Its pick at budgets 25 and
50 is scored at seed h. A near-oracle pick is a config drawn uniformly from the top 24, 59 or 118 configs (q = 1, 2.5
or 5% of 2,368) by the mean of the other two seeds, scored at seed h. One simulated experiment: n near-oracle values
and n random-search values, each drawn with replacement; E3's two-sided permutation test (100,000 relabellings, the
observed labelling counted); it counts when p <= 0.05 / 22 (E3's first Holm step) and the near-oracle's mean is lower.
2,000 experiments per cell, seed 7. Power per held seed, and its mean over the three; search seeds needed for 80%.

(x) Exploratory, not AB7's registered text; for planning RQ1's fourth attempt only. Power at the endpoint the critic
proposed (docs/verdicts/RQ1_attempt4_plan.md, 2.3): 100 search seeds per arm, two-sided sign-flip test at 0.0125.
Comparators: E3's random search, TPE, RE and ASHA, picks at budgets 25 and 50, mean value at PICK seeds 4001 and
4002, mean of the two budgets (AB7 (a)'s values for random search). A hypothetical policy lands a near-oracle pick
(AB7 (a)'s primary or sensitivity values) with probability pi and otherwise a random-search pick.

Ledger rows are kept or skipped on their item field alone (scripts/picks.py), so no PICK_E4B row is used, and nothing
under results/e4b/search/, results/e4b/picks/ or results/zaratan/ is opened (tests/test_ab7_partd.py).

    .venv/bin/python scripts/ablations/headroom_d.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, provenance, setting, sha256, write_json  # noqa: E402

import picks  # noqa: E402  (common puts scripts/ on the path)
from plateau import noise_free_rows  # noqa: E402
from leaguetst.search.replay import (  # noqa: E402
    FULL_RUN_EPOCHS, Space, Table, load_runs, no_incumbent_value, random_search, regret_from_trace, run_method,
)

OUTPUT = "results/ablations/AB7-partd.json"
SUMMARY = "results/ablations/AB7-partd.md"
HEADROOM = "results/ablations/AB7-headroom.json"
POOLED_SD = {"ETTh1": 0.0132, "ILI": 0.009787}
BUDGETS = (25, 50)
MEAN_ENDPOINT = "mean_25_50"
ENDPOINTS = ("25", "50", MEAN_ENDPOINT)
SEED = 7

# (d)
D_DATASET, D_HORIZON = "ILI", 24
HELD_SEEDS = (2021, 2022, 2023)
TABLE_SIZE = 2368
QS = (1.0, 2.5, 5.0)
POOL_SEEDS = 1000
E3_SEEDS = 30
REGISTERED_N = 30
E3_ALPHA, E3_FAMILY = 0.05, 22
LEVELS = {"holm_first_step": E3_ALPHA / E3_FAMILY, "holm_last_step": E3_ALPHA}
PRIMARY_LEVEL = "holm_first_step"
DRAWS = 2000
RELABELLINGS = 100_000
N_GRID = (10, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300)
TARGET = 0.80
CHUNK_ROWS = 20_000
CHUNK_DRAWS = 250

# (x)
X_TABLES = (("ETTh1", 336), ("ILI", 24))
X_N, X_ALPHA = 100, 0.0125
X_COMPARATORS = ("random", "tpe", "re", "asha")
X_PI = tuple(round(0.1 * i, 1) for i in range(11))
X_READINGS = ("primary", "sensitivity")
SIGN_FLIPS = 100_000


# Tests, vectorised over simulated experiments

def top_n(q: float, size: int = TABLE_SIZE) -> int:
    """The number of configs in the top q% of ``size``: q% of size rounded to the nearest integer (24, 59, 118)."""
    return int(np.floor(q / 100 * size + 0.5))


def relabellings(n_a: int, total: int, count: int, seed: list[int], chunk: int = CHUNK_ROWS) -> list[np.ndarray]:
    """``count`` random relabellings of ``total`` pooled values, in chunks; a row's ones mark the n_a values of arm a."""
    rng = np.random.default_rng(seed)
    out, left = [], count
    while left:
        rows = min(chunk, left)
        out.append((np.argsort(rng.random((rows, total)), axis=1) < n_a).astype(np.float64))
        left -= rows
    return out


def permutation_p(a: np.ndarray, b: np.ndarray, labels: list[np.ndarray]) -> np.ndarray:
    """leaguetst.eval.stats.permutation_test's Monte Carlo branch, for many experiments at once.

    ``a`` and ``b`` are (experiments, n) arrays of the two arms. Two-sided on the difference in means, the observed
    labelling counted, permutation_test's tolerance; one relabelling set shared by every experiment.
    """
    n_a, n_b = a.shape[1], b.shape[1]
    pooled = np.concatenate([a, b], axis=1)
    total = pooled.sum(axis=1)
    observed = a.mean(axis=1) - b.mean(axis=1)
    bound = np.abs(observed) - 1e-12 * np.maximum(1.0, np.abs(observed))
    extreme = np.zeros(len(a))
    count = 0
    for chunk in labels:
        sum_a = chunk @ pooled.T
        diff = sum_a / n_a - (total - sum_a) / n_b
        extreme += (np.abs(diff) >= bound).sum(axis=0)
        count += len(chunk)
    return (extreme + 1) / (count + 1)


def sign_flips(n: int, count: int, seed: list[int], chunk: int = CHUNK_ROWS) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out, left = [], count
    while left:
        rows = min(chunk, left)
        out.append(rng.choice((1.0, -1.0), size=(rows, n)))
        left -= rows
    return out


def signflip_p(d: np.ndarray, signs: list[np.ndarray]) -> np.ndarray:
    """scripts/e4b_analysis.py's signflip_mc (two-sided, observed counted) for (experiments, n) paired differences."""
    observed = np.abs(d.mean(axis=1))
    extreme = np.zeros(len(d))
    count = 0
    for chunk in signs:
        extreme += (np.abs(chunk @ d.T) / d.shape[1] >= observed - 1e-12).sum(axis=0)
        count += len(chunk)
    return (extreme + 1) / (count + 1)


def in_chunks(fn, *arrays: np.ndarray, size: int = CHUNK_DRAWS) -> np.ndarray:
    """Apply ``fn`` to row blocks of equal-length arrays (bounds the memory of the relabelling products)."""
    return np.concatenate([fn(*(x[i:i + size] for x in arrays)) for i in range(0, len(arrays[0]), size)])


# (d): ILI, in-table, held out

def search_table(rows: list[dict], held: int, noise_free: bool = False) -> Table:
    """The table a held-out search looks up: every row but seed ``held`` (two seeds, or their means)."""
    kept = [r for r in rows if int(r["seed"]) != held]
    return Table(noise_free_rows(kept) if noise_free else kept)


def replay_picks(search: Table, seeds: range) -> list[dict[int, str | None]]:
    """Random search, run_method as E3 runs it (noise 0 on a multi-seed table), and its pick at budgets 25 and 50."""
    space = Space(search.ids)
    fallback = no_incumbent_value(search)
    out = []
    for seed in seeds:
        oracle = run_method(random_search, search, space, max(BUDGETS) * FULL_RUN_EPOCHS, seed, 0.0)
        out.append({b: regret_from_trace(oracle.trace, search, b * FULL_RUN_EPOCHS, fallback)[1] for b in BUDGETS})
    return out


def check_e3_harness(full: Table, e3_runs: list[dict]) -> int:
    """Random search replayed on the full table at seeds 0 to 29 must reproduce E3's traces up to 50 full-run equivalents."""
    space = Space(full.ids)
    limit = max(BUDGETS) * FULL_RUN_EPOCHS
    by_seed = {int(r["seed"]): r for r in e3_runs if r["method"] == "random"}
    if sorted(by_seed) != list(range(E3_SEEDS)):
        raise ValueError("E3 random search must have exactly seeds 0 to 29")
    for seed in range(E3_SEEDS):
        oracle = run_method(random_search, full, space, limit, seed, 0.0)
        mine = [[int(s), c] for s, c in oracle.trace if s <= limit]
        theirs = [[int(s), c] for s, c in by_seed[seed]["trace"] if s <= limit]
        if mine != theirs or float(by_seed[seed]["noise_sd"]) != 0.0:
            raise ValueError(f"random search seed {seed} does not reproduce E3's trace up to {limit} epochs")
    return E3_SEEDS


def held_values(full: Table, held: int, sd: float) -> tuple[dict[str, float], float]:
    """Each config's value at seed ``held`` minus the best config's value there, in pooled seed-SD units, and the
    fallback for a run with no pick (the mean of those values)."""
    raw = {cid: full.obs[cid][held].best for cid in full.ids}
    best = min(raw.values())
    values = {cid: (v - best) / sd for cid, v in raw.items()}
    return values, float(np.mean(list(values.values())))


def pool_values(chosen: list[dict[int, str | None]], values: dict[str, float], fallback: float) -> dict[str, np.ndarray]:
    per = np.array([[values[c[b]] if c[b] else fallback for b in BUDGETS] for c in chosen])
    return {"25": per[:, 0], "50": per[:, 1], MEAN_ENDPOINT: per.mean(axis=1)}


def near_oracle(search: Table, values: dict[str, float], q: float) -> tuple[list[str], np.ndarray]:
    """The top q% by the mean of the search table's seeds (ties by config id), and their values at the held seed."""
    ranked = sorted(search.ids, key=lambda c: (search.true_value(c), c))[:top_n(q, len(search.ids))]
    return ranked, np.array([values[c] for c in ranked])


def simulate_d(oracle: np.ndarray, pool: np.ndarray, n: int, labels: list[np.ndarray], seed: list[int],
               draws: int = DRAWS) -> dict[str, float]:
    """Power of E3's test for n near-oracle picks against n random-search values, at each level of LEVELS."""
    rng = np.random.default_rng(seed)
    a = oracle[rng.integers(0, len(oracle), (draws, n))]
    b = pool[rng.integers(0, len(pool), (draws, n))]
    p = in_chunks(lambda x, y: permutation_p(x, y, labels), a, b)
    wins = a.mean(axis=1) < b.mean(axis=1)
    return {name: float(np.mean((p <= level) & wins)) for name, level in LEVELS.items()}


def digest(chosen: list[dict[int, str | None]]) -> str:
    lines = [f"{s}:{b}:{c[b]}" for s, c in enumerate(chosen) for b in BUDGETS]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def describe(x: np.ndarray) -> dict[str, float]:
    return {"mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0, "n": int(len(x))}


def part_d(rows: list[dict], e3_runs: list[dict], pool_seeds: int = POOL_SEEDS, n_grid: tuple[int, ...] = N_GRID,
           draws: int = DRAWS, relabelling_count: int = RELABELLINGS) -> dict[str, Any]:
    sd = POOLED_SD[D_DATASET]
    full = Table(rows)
    if len(full.ids) != TABLE_SIZE or any(sorted(full.obs[c]) != list(HELD_SEEDS) for c in full.ids):
        raise ValueError(f"{D_DATASET}: expected {TABLE_SIZE} configs, each at seeds {HELD_SEEDS}")
    reproduced = check_e3_harness(full, e3_runs)
    worlds: dict[int, dict[str, Any]] = {}
    for held in HELD_SEEDS:
        search = search_table(rows, held)
        values, fallback = held_values(full, held, sd)
        chosen = replay_picks(search, range(pool_seeds))
        noise_free = replay_picks(search_table(rows, held, noise_free=True), range(pool_seeds))
        oracles = {q: near_oracle(search, values, q) for q in QS}
        worlds[held] = {"values": values, "fallback": fallback, "pool": pool_values(chosen, values, fallback),
                        "pool_noise_free": pool_values(noise_free, values, fallback), "oracles": oracles,
                        "chosen": chosen, "noise_free": noise_free}

    power: dict[str, Any] = {level: {} for level in LEVELS}
    sensitivity: dict[str, Any] = {"e3_seeds_only": {level: {} for level in LEVELS},
                                   "noise_free_lookups": {level: {} for level in LEVELS}}
    for n in n_grid:
        labels = relabellings(n, 2 * n, relabelling_count, [SEED, 0, n])
        for qi, q in enumerate(QS):
            for ei, endpoint in enumerate(ENDPOINTS):
                cells = {}
                for held in HELD_SEEDS:
                    w = worlds[held]
                    cell_seed = [SEED, 2, held, qi, ei, n]
                    cells[held] = simulate_d(w["oracles"][q][1], w["pool"][endpoint], n, labels, cell_seed, draws)
                    if n == REGISTERED_N:
                        e3_only = simulate_d(w["oracles"][q][1], w["pool"][endpoint][:E3_SEEDS], n, labels,
                                             [SEED, 4, held, qi, ei, n], draws)
                        nf = simulate_d(w["oracles"][q][1], w["pool_noise_free"][endpoint], n, labels,
                                        [SEED, 5, held, qi, ei, n], draws)
                        for level in LEVELS:
                            for name, result in (("e3_seeds_only", e3_only), ("noise_free_lookups", nf)):
                                sensitivity[name][level].setdefault(str(q), {}).setdefault(endpoint, {})[str(held)] = result[level]
                for level in LEVELS:
                    per = {str(h): cells[h][level] for h in HELD_SEEDS}
                    entry = {"by_held_seed": per, "mean": float(np.mean(list(per.values()))),
                             "min": min(per.values()), "max": max(per.values())}
                    power[level].setdefault(str(q), {}).setdefault(endpoint, {})[str(n)] = entry
        del labels
    for name in sensitivity:
        for level in LEVELS:
            for q in sensitivity[name][level]:
                for endpoint, per in sensitivity[name][level][q].items():
                    per["mean"] = float(np.mean([per[str(h)] for h in HELD_SEEDS]))

    needed = {level: {str(q): {e: next((n for n in n_grid if power[level][str(q)][e][str(n)]["mean"] >= TARGET), None)
                               for e in ENDPOINTS} for q in QS} for level in LEVELS}
    effects = {}
    for held in HELD_SEEDS:
        w = worlds[held]
        effects[str(held)] = {
            "random_pool": {e: describe(w["pool"][e]) for e in ENDPOINTS},
            "random_pool_noise_free": {e: describe(w["pool_noise_free"][e]) for e in ENDPOINTS},
            "near_oracle": {str(q): {"configs": len(w["oracles"][q][0]), **describe(w["oracles"][q][1])} for q in QS},
            "advantage": {str(q): {e: float(w["pool"][e].mean() - w["oracles"][q][1].mean()) for e in ENDPOINTS} for q in QS},
            "fallback_picks": int(sum(c[b] is None for c in w["chosen"] for b in BUDGETS)),
            "picks_sha256": digest(w["chosen"]), "noise_free_picks_sha256": digest(w["noise_free"]),
            "pool_values": {e: w["pool"][e].tolist() for e in ENDPOINTS},
        }
    return {"dataset": D_DATASET, "horizon": D_HORIZON, "pooled_seed_sd": sd, "held_seeds": list(HELD_SEEDS),
            "unit": "a config's value at seed h minus the lowest value at seed h over all configs (plateau.py's "
                    "holdout_curve convention), over the pooled seed SD; a constant shift per h, so no power or "
                    "advantage depends on it",
            "top_n": {str(q): top_n(q, len(full.ids)) for q in QS}, "pool_seeds": pool_seeds, "draws": draws,
            "relabellings": relabelling_count, "levels": LEVELS, "primary_level": PRIMARY_LEVEL, "n_grid": list(n_grid),
            "registered_n": REGISTERED_N, "e3_harness_reproduced_seeds": reproduced, "effects": effects,
            "power": power, "seeds_needed_80": needed, "sensitivity_at_registered_n": sensitivity}


# (x): exploratory, the attempt-4 endpoint

def comparator_values(dataset: str, horizon: int, runs: list[dict], table: Table, fresh: dict[str, float]) -> dict[str, np.ndarray]:
    """Per search seed 0 to 29: the mean over budgets 25 and 50 of the pick's mean fresh value, raw MSE."""
    out = {}
    for method in X_COMPARATORS:
        mine = [r for r in runs if r["method"] == method]
        chosen: dict[int, dict[int, str]] = {}
        for _, seed, budget, cid in picks.incumbents(mine, table):
            if budget in BUDGETS:
                if cid is None or cid not in fresh:
                    raise ValueError(f"{dataset} {method} seed {seed}: no fresh value for the pick at budget {budget}")
                chosen.setdefault(seed, {})[budget] = cid
        if sorted(chosen) != list(range(E3_SEEDS)):
            raise ValueError(f"{dataset} {method}: expected search seeds 0 to 29")
        out[method] = np.array([np.mean([fresh[chosen[s][b]] for b in BUDGETS]) for s in range(E3_SEEDS)])
    return out


def simulate_x(comparators: dict[str, np.ndarray], oracle: np.ndarray, pi: float, signs: list[np.ndarray],
               seed: list[int], draws: int = DRAWS, n: int = X_N) -> dict[str, float]:
    """Power of the two-sided sign-flip test at 0.0125, per comparator and jointly (all four in the policy's favour)."""
    rng = np.random.default_rng(seed)
    land = rng.random((draws, n)) < pi
    near = oracle[rng.integers(0, len(oracle), (draws, n))]
    other = comparators["random"][rng.integers(0, len(comparators["random"]), (draws, n))]
    policy = np.where(land, near, other)
    rejected = {}
    for method in X_COMPARATORS:
        values = comparators[method]
        d = values[rng.integers(0, len(values), (draws, n))] - policy
        p = in_chunks(lambda x: signflip_p(x, signs), d)
        rejected[method] = (p <= X_ALPHA) & (d.mean(axis=1) > 0)
    out = {m: float(r.mean()) for m, r in rejected.items()}
    out["all_four"] = float(np.mean(np.logical_and.reduce(list(rejected.values()))))
    return out


def part_x(headroom: dict[str, Any], draws: int = DRAWS, flips: int = SIGN_FLIPS) -> dict[str, Any]:
    signs = sign_flips(X_N, flips, [SEED, 1, X_N])
    out: dict[str, Any] = {}
    for ti, (dataset, horizon) in enumerate(X_TABLES):
        sd = POOLED_SD[dataset]
        table = Table(picks.ledger("E1", dataset, horizon))
        runs = load_runs(ROOT / "results" / "search" / "E3" / f"{dataset}_T{horizon}")
        raw = comparator_values(dataset, horizon, runs, table, picks.fresh_values(dataset, horizon))
        committed = np.array(headroom["tables"][setting(dataset)]["random_search"]["values"][MEAN_ENDPOINT])
        if not np.allclose(raw["random"], committed, rtol=0, atol=1e-12):
            raise ValueError(f"{dataset}: random search's values differ from {HEADROOM}")
        comps = {m: v / sd for m, v in raw.items()}
        near = headroom["tables"][setting(dataset)]["near_oracle"]
        oracles = {"primary": np.array([c["value"] for c in near["primary"]["configs"]]) / sd,
                   "sensitivity": np.array([s["value"] for s in near["sensitivity"]["seeds"]]) / sd}
        readings = {}
        for ri, reading in enumerate(X_READINGS):
            oracle = oracles[reading]
            grid = {}
            for pi in X_PI:
                expected = {m: float(comps[m].mean() - (pi * oracle.mean() + (1 - pi) * comps["random"].mean()))
                            for m in X_COMPARATORS}
                power = simulate_x(comps, oracle, pi, signs, [SEED, 3, ti, ri, int(round(pi * 10))], draws)
                grid[str(pi)] = {"power": power, "expected_advantage_sd": expected}
            needed = {key: next((pi for pi in X_PI if grid[str(pi)]["power"][key] >= TARGET), None)
                      for key in (*X_COMPARATORS, "all_four")}
            readings[reading] = {"near_oracle": describe(oracle), "grid": grid, "pi_needed_80": needed}
        out[setting(dataset)] = {"pooled_seed_sd": sd, "comparators": {m: describe(v) for m, v in comps.items()},
                                 "comparator_values": {m: v.tolist() for m, v in comps.items()}, "readings": readings}
    return {"label": "exploratory; not AB7's registered text; for planning RQ1's fourth attempt; not a claim",
            "endpoint": "per search seed, the mean over budgets 25 and 50 of the pick's mean validation MSE at PICK "
                        "seeds 4001 and 4002 (two fresh seeds, where the critic proposes four)",
            "test": {"name": "two-sided sign-flip (scripts/e4b_analysis.py signflip_mc)", "n": X_N, "alpha": X_ALPHA,
                     "sign_flips": flips, "draws": draws, "win": "p <= alpha and the policy's mean lower"},
            "policy": "per search seed, with probability pi a near-oracle pick (AB7 (a)'s values), otherwise a random "
                      "search pick (E3's 30 values); every arm resampled with replacement, independently",
            "not_simulated": ["test 1 (against the policy's own SFT start)", "test 3 (against TPE warm-started from "
                              "the training tables)", "the co-conditions (anonymised copy, five policies, policy-level "
                              "interval)"],
            "limits": X_LIMITS,
            "tables": out}


X_LIMITS = [
    "the power of all four classical steps together is an upper bound on the registered sequence's power for such a "
    "policy: tests 1 and 3 and the co-conditions are not simulated and can only lower it",
    "comparator values average two fresh seeds, where the critic proposes four, so their spread is larger than the "
    "fourth attempt's would be",
    "near-oracle values are single-seed: E3b seed 3001 on A10 (primary), or E6 table_best's optimistic reading with no "
    "patience-10 stop (sensitivity)",
    "the policy is a two-point model (a near-oracle pick or a random-search pick), not a model of any trained policy",
    "arms are resampled independently, so the shared Oracle draws of the real design give no pairing gain here",
    "30 committed search seeds per comparator are resampled to 100",
    "this is not the power analysis that item 13 of docs/verdicts/RQ1_attempt4_plan.md asks the registration for",
]


def edge_calls(grid: list, powers: list[float], margin: float = 0.02) -> list[str]:
    """Grid points next to an 80% call whose power lies within ``margin`` of 0.80 (Monte Carlo error at 2,000)."""
    return [str(g) for g, p in zip(grid, powers) if abs(p - TARGET) < margin]


def inputs() -> list[str]:
    files = [HEADROOM, "scripts/picks.py", "scripts/ablations/plateau.py"]
    for dataset, horizon in X_TABLES:
        files += sorted(str(p.relative_to(ROOT)) for p in (ROOT / "results" / "search" / "E3" / f"{dataset}_T{horizon}").glob("*_runs.jsonl"))
    return files


def row_digest(rows: list[dict]) -> str:
    return hashlib.sha256("\n".join(sorted(r["row_id"] for r in rows)).encode()).hexdigest()


def compute() -> dict[str, Any]:
    headroom = json.loads((ROOT / HEADROOM).read_text())
    rows = picks.ledger("E1", D_DATASET, D_HORIZON)
    e3_runs = load_runs(ROOT / "results" / "search" / "E3" / f"{D_DATASET}_T{D_HORIZON}")
    d = part_d(rows, e3_runs)
    x = part_x(headroom)
    meta = provenance(__file__)
    meta["inputs_sha256"] = {path: sha256(ROOT / path) for path in inputs()}
    read = {}
    for dataset, horizon in X_TABLES:
        e1, pick = picks.ledger("E1", dataset, horizon), picks.ledger("PICK", dataset, horizon)
        read[setting(dataset)] = {"rows": {"E1": len(e1), "PICK": len(pick)},
                                  "row_ids_sha256": {"E1": row_digest(e1), "PICK": row_digest(pick)}}
    meta["ledger"] = {"path": "results/ledger.jsonl", "items_read": ["E1", "PICK"], "kept_by": "item field only",
                      "by_table": read}
    return {"analysis": "AB7 part 1 (d), and the note's exploratory attempt-4 reachability check",
            "descriptive": True, "post_hoc": True,
            "registration": "docs/prereg_ablations.md, Amendment AB7, Part 1 (d); AB7 part (d) note (8 Dec 2026)",
            "part_d": d, "attempt4_reachability": x, "provenance": meta}


def summary(result: dict[str, Any]) -> str:
    d, x = result["part_d"], result["attempt4_reachability"]
    lines = ["# AB7 part (d) and the attempt-4 reachability check", "",
             f"Generated from {OUTPUT} by scripts/ablations/headroom_d.py. Descriptive, post hoc; no claim under "
             "CLAUDE.md rule 6 rests on it. Units: pooled seed SD.", "",
             "## (d) ILI, in-table, held out (registered by AB7; choices fixed by the 8 Dec note)", "",
             f"Power of E3's permutation test for near-oracle picks against random search, at E3's first Holm step "
             f"(0.05 / 22), mean over the three held-out seeds (min to max), at n = {d['registered_n']} search seeds per "
             "arm:", "",
             "| top q% (configs) | advantage @25 | @50 | @mean | power @25 | @50 | @mean | seeds for 80% @mean |",
             "|---|---|---|---|---|---|---|---|"]
    for q in QS:
        adv = {e: np.mean([d["effects"][str(h)]["advantage"][str(q)][e] for h in HELD_SEEDS]) for e in ENDPOINTS}
        pw = d["power"][PRIMARY_LEVEL][str(q)]
        cells = [f"{pw[e][str(REGISTERED_N)]['mean']:.2f} ({pw[e][str(REGISTERED_N)]['min']:.2f} to "
                 f"{pw[e][str(REGISTERED_N)]['max']:.2f})" for e in ENDPOINTS]
        need = d["seeds_needed_80"][PRIMARY_LEVEL][str(q)][MEAN_ENDPOINT]
        lines.append(f"| {q:g}% ({d['top_n'][str(q)]}) | {adv['25']:.2f} | {adv['50']:.2f} | {adv[MEAN_ENDPOINT]:.2f} | "
                     + " | ".join(cells) + f" | {need if need is not None else '> ' + str(max(d['n_grid']))} |")
    lines += ["", "Advantage: random search's mean held-seed regret minus the near-oracle's, mean over held seeds. "
              f"Unit: {d['unit']}.", "",
              "Beside it (mean over held seeds, mean endpoint, n = 30): power at Holm's last step (0.05) and the seeds "
              "it needs for 80%; and at the first step, the pool restricted to seeds 0 to 29, and noise-free lookups:", "",
              "| top q% | power at 0.05 | seeds for 80% at 0.05 | pool of seeds 0 to 29 | noise-free lookups |",
              "|---|---|---|---|---|"]
    sens = d["sensitivity_at_registered_n"]
    for q in QS:
        last = d["power"]["holm_last_step"][str(q)][MEAN_ENDPOINT][str(REGISTERED_N)]["mean"]
        need = d["seeds_needed_80"]["holm_last_step"][str(q)][MEAN_ENDPOINT]
        lines.append(f"| {q:g}% | {last:.2f} | {need if need is not None else '> ' + str(max(d['n_grid']))} | "
                     f"{sens['e3_seeds_only'][PRIMARY_LEVEL][str(q)][MEAN_ENDPOINT]['mean']:.2f} | "
                     f"{sens['noise_free_lookups'][PRIMARY_LEVEL][str(q)][MEAN_ENDPOINT]['mean']:.2f} |")
    edges = []
    for q in QS:
        for e in ENDPOINTS:
            powers = [d["power"][PRIMARY_LEVEL][str(q)][e][str(n)]["mean"] for n in d["n_grid"]]
            edges += [f"top {q:g}% @{e}, n = {n}" for n in edge_calls(d["n_grid"], powers)]
    lines += ["", "Within Monte Carlo error of 0.80 (|power - 0.80| < 0.02 at 2,000 experiments), so the seeds-needed "
              "call there could move one grid step: " + ("; ".join(edges) if edges else "none") + ".", "",
              "## (x) Exploratory: power at the critic's proposed attempt-4 endpoint", "",
              f"{x['label']}. {x['endpoint']}. Test: {x['test']['name']}, n = {x['test']['n']}, alpha "
              f"{x['test']['alpha']}. Policy: {x['policy']}. Not simulated: " + "; ".join(x["not_simulated"]) + ".", "",
              "Limits:", ""] + [f"- {limit}" for limit in x["limits"]] + [
              "", "Smallest pi (share of search seeds landing a near-oracle pick) with 80% power:", "",
              "| table | reading | vs random | vs TPE | vs RE | vs ASHA | all four (upper bound) |",
              "|---|---|---|---|---|---|---|"]
    xedges = []
    for name, t in x["tables"].items():
        for reading in X_READINGS:
            need = t["readings"][reading]["pi_needed_80"]
            lines.append(f"| {name} | {reading} | " + " | ".join(
                "not reached" if need[k] is None else f"{need[k]:.1f}" for k in (*X_COMPARATORS, "all_four")) + " |")
            for k in (*X_COMPARATORS, "all_four"):
                powers = [t["readings"][reading]["grid"][str(pi)]["power"][k] for pi in X_PI]
                xedges += [f"{name} {reading} {k}, pi = {pi}" for pi in edge_calls(list(X_PI), powers)]
    lines += ["", "Within Monte Carlo error of 0.80 (the pi call there could move one grid step): "
              + ("; ".join(xedges) if xedges else "none") + ".", "",
              "Power of all four classical steps together, by pi (an upper bound on the registered sequence's power "
              "for such a policy):", "",
              "| table | reading | " + " | ".join(f"{pi:.1f}" for pi in X_PI) + " |",
              "|---|---|" + "---|" * len(X_PI)]
    for name, t in x["tables"].items():
        for reading in X_READINGS:
            g = t["readings"][reading]["grid"]
            lines.append(f"| {name} | {reading} | " + " | ".join(f"{g[str(pi)]['power']['all_four']:.2f}" for pi in X_PI) + " |")
    lines += ["", "Each comparator's mean minus random search's (pooled seed SD, 30 E3 search seeds; negative is better "
              "than random search), its per-seed SD, and the near-oracle's advantage over it at pi = 1:", "",
              "| table | comparator | minus random | per-seed SD | near-oracle advantage, primary | sensitivity |",
              "|---|---|---|---|---|---|"]
    for name, t in x["tables"].items():
        for m in X_COMPARATORS:
            c = t["comparators"]
            adv = [t["readings"][r]["grid"]["1.0"]["expected_advantage_sd"][m] for r in X_READINGS]
            lines.append(f"| {name} | {m} | {c[m]['mean'] - c['random']['mean']:+.2f} | {c[m]['sd']:.2f} | "
                         f"{adv[0]:.2f} | {adv[1]:.2f} |")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    result = compute()
    write_json(ROOT / OUTPUT, result)
    (ROOT / SUMMARY).write_text(summary(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
