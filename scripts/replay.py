"""Replay search methods on one table at a fixed epoch budget.

Each method runs once per search seed with the largest budget; regret at
every smaller budget is read from its incumbent trace. Writes, under
results/search/<item>/<dataset>_T<horizon>/:

    cpu_runs.jsonl   one line per (method, seed) of the CPU methods: trace, charges
    *_runs.jsonl     the same for LLM methods, written by scripts/modal_llm.py
    budget.json   the charges of every run, which gate G5 recounts
    summary.json  regret per method and budget with bootstrap intervals
    summary.md    the same as a table

and docs/claims/<item>.json with each method against random search at the
headline budgets (seed-level permutation test, Holm over the file), which
gate G4 recomputes.

Example:
    python scripts/replay.py --item E3 --table E1 --dataset ILI --horizon 24 --seeds 30
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaguetst.eval.stats import holm, permutation_test  # noqa: E402
from leaguetst.search.fresh import fresh_claim_values, is_fresh_metric  # noqa: E402
from leaguetst.sensitivity import worst_case_test  # noqa: E402
from leaguetst.ledger import read_rows  # noqa: E402
from leaguetst.search.replay import (  # noqa: E402
    FULL_RUN_EPOCHS, METHODS, Space, Table, claim_values, load_runs, no_incumbent_value, portfolio, regret_from_trace,
    run_method, tpe,
)

BUDGETS = (10, 25, 50, 100)
HEADLINE = (25, 50)


def iqm(values: np.ndarray) -> float:
    values = np.sort(np.asarray(values))
    n = len(values)
    return float(values[n // 4 : n - n // 4].mean()) if n >= 4 else float(values.mean())


def bootstrap_mean(values: np.ndarray, n: int = 4000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    means = values[rng.integers(0, len(values), (n, len(values)))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def transfer_methods(source: Table, target: Table, name: str, warm: int = 10) -> dict:
    """Non-RL controls for the transfer test (amendment A13), built from the source table's ranking."""
    order = [c for c in sorted(source.ids, key=source.true_value) if c in set(target.ids)]
    return {f"portfolio_from_{name}": lambda k=1: portfolio(order),
            f"tpe_warm_from_{name}": lambda k=1: tpe(warm_start=order[:warm])}


def observation_noise(table: Table) -> float:
    """Noise added to lookups when most configs have one seed (ETTh1): the pooled seed SD."""
    single = sum(len(table.obs[c]) == 1 for c in table.ids) / len(table.ids)
    return table.seed_sd() if single > 0.5 else 0.0


def make_claim(table: Table, out_dir: Path, name: str, method: str, baseline: str, metric, family: str, source: dict) -> dict:
    a, b = claim_values(table, out_dir, method, baseline, metric)
    return {"name": name, "family": family, "a_values": a, "b_values": b, "lower_is_better": True,
            "p": permutation_test(np.array(a), np.array(b))["p"],
            "source": {**source, "method": method, "baseline": baseline, "metric": metric}}


def make_fresh_claim(table: Table, out_dir: Path, pick_rows: list[dict], name: str, method: str, baseline: str,
                     budget: int, family: str, source: dict) -> dict:
    """A25: a comparison on fresh-seed picks (one value per search run: its pick's mean over seeds 4001 and 4002)."""
    metric = f"fresh@{budget}"
    a, b = fresh_claim_values(table, out_dir, pick_rows, method, baseline, metric)
    return {"name": name, "family": family, "a_values": a, "b_values": b, "lower_is_better": True,
            "p": permutation_test(np.array(a), np.array(b))["p"],
            "source": {**source, "method": method, "baseline": baseline, "metric": metric, "pick_item": "PICK"}}


def not_run_claim(name: str, method: str, baseline: str, metric, family: str, source: dict) -> dict:
    """A registered test whose arm was not run: it keeps its family's Holm size as not rejected (p 1; A30, AB1)."""
    return {"name": name, "family": family, "a_values": [], "b_values": [], "lower_is_better": True, "p": 1.0,
            "not_run": True, "source": {**source, "method": method, "baseline": baseline, "metric": metric}}


def k7_passes(dataset: str, horizon: int) -> bool:
    path = ROOT / "results" / "e3b" / f"{dataset}_T{horizon}.json"
    return json.loads(path.read_text()).get("k7_pass", True) if path.exists() else True


def assign_wins(claims: list[dict]) -> None:
    """Holm within each family, then the K7 fallback (A31) for each claim from its own table.

    A not-run test enters Holm with p 1 and is never a win. The K7 fallback covers in-table comparisons
    only: fresh-seed comparisons are what the fallback prescribes, so they keep their Holm decision.
    Until 29 Nov the fallback was applied only to the table being summarised, so summarising a second
    table recomputed the first table's wins without it (logged in docs/ISSUES.md).
    """
    for family in sorted({c["family"] for c in claims}):
        members = [c for c in claims if c["family"] == family]
        rejected = holm({c["name"]: c["p"] for c in members})
        for claim in members:
            if claim.get("not_run"):
                claim["claims_win"] = False
                continue
            claim["claims_win"] = bool(rejected[claim["name"]] and np.mean(claim["a_values"]) < np.mean(claim["b_values"]))
            source = claim["source"]
            if not is_fresh_metric(source.get("metric")) and not k7_passes(source["dataset"], int(source["horizon"])):
                claim["k7_fallback"] = True
                claim["claims_win"] = False


# A29: E4 runs counted as retried. Commit 22111daa named the J1 runs killed when Modal disabled the workspace;
# its reconciliation (678c4390) leaves batch 12, grpo_league_ILI_seed109 and grpo_none_ILI_seed108, i.e.
# deployment seeds 9 and 8 on ETTh1 (the same list as scripts/independent/e4_analysis.py).
RETRIED = {"grpo_league_from_ILI": (9,), "grpo_none_from_ILI": (8,)}


def add_worst_case(claims: list[dict]) -> None:
    """A26 and A29, beside each E4 test (never instead of it).

    Every failed or retried seed of the arm under test takes the worst value observed in either arm, and
    the comparator's the best (leaguetst.sensitivity); a seed missing below an arm's highest seed counts as
    failed. Holm runs within each family on these p-values, a not-run test entering at p 1.
    """
    e4 = [c for c in claims if c["family"].startswith("E4 ")]
    for claim in e4:
        if claim.get("not_run"):
            claim["worst_case"] = {"p": 1.0}
            continue
        source = claim["source"]
        runs = load_runs(ROOT / source["runs_dir"])

        def arm(method: str, values: list[float]) -> dict:
            seeds = sorted(int(r["seed"]) for r in runs if r["method"] == method)
            if len(seeds) != len(values):
                raise ValueError(f"{claim['name']}: {method} has {len(seeds)} runs for {len(values)} values")
            by_seed = dict(zip(seeds, values))
            failed = set(RETRIED.get(method, ())) | {s for s in range(max(seeds) + 1) if s not in by_seed}
            return {s: (None if s in failed else by_seed.get(s)) for s in range(max(seeds) + 1)}

        test, comparator = arm(source["method"], claim["a_values"]), arm(source["baseline"], claim["b_values"])
        result = worst_case_test(test, comparator)
        claim["worst_case"] = {"failed_or_retried": {"test": [s for s, v in test.items() if v is None],
                                                     "comparator": [s for s, v in comparator.items() if v is None]},
                               "diff": result["worst_case"]["diff"], "p": result["worst_case"]["p"]}
    for family in sorted({c["family"] for c in e4}):
        members = [c for c in e4 if c["family"] == family]
        rejected = holm({c["name"]: c["worst_case"]["p"] for c in members})
        for claim in members:
            wc = claim["worst_case"]
            wc["rejected_after_holm"] = bool(rejected[claim["name"]])
            wc["win"] = bool(not claim.get("not_run") and not claim.get("k7_fallback") and rejected[claim["name"]]
                             and wc["diff"] < 0)


def by_seed(runs: list[dict], method: str, values: list[float]) -> dict[int, float]:
    """Claim values keyed by search seed (claims list them in seed order)."""
    seeds = sorted(int(r["seed"]) for r in runs if r["method"] == method)
    if len(seeds) != len(values):
        raise ValueError(f"{method}: {len(seeds)} runs for {len(values)} values")
    return dict(zip(seeds, values))


def add_paired_interval(claims: list[dict], resamples: int = 4000, rng_seed: int = 0) -> None:
    """Rule 6, beside each computed E4 test (critic's E4 review, 29 Nov); descriptive, the registered p stays primary.

    paired_interval: the mean of a minus b over the search seeds both arms ran, paired by seed (the same
    oracle seed draws; the seed is the resampled block, as A33), 95% percentile bootstrap. welch_p: Welch's
    unequal-variance t test on all values, because the arms' spreads differ (10 against 30 seeds).
    """
    from scipy.stats import ttest_ind

    for claim in claims:
        if not claim["family"].startswith("E4 ") or claim.get("not_run"):
            continue
        source = claim["source"]
        runs = load_runs(ROOT / source["runs_dir"])
        a, b = by_seed(runs, source["method"], claim["a_values"]), by_seed(runs, source["baseline"], claim["b_values"])
        seeds = sorted(set(a) & set(b))
        diff = np.array([a[s] - b[s] for s in seeds])
        rng = np.random.default_rng(rng_seed)
        boots = diff[rng.integers(0, len(diff), (resamples, len(diff)))].mean(axis=1)
        claim["paired_interval"] = {"seeds": seeds, "mean_diff": float(diff.mean()), "low": float(np.quantile(boots, 0.025)),
                                    "high": float(np.quantile(boots, 0.975)), "resamples": resamples, "rng_seed": rng_seed}
        claim["welch_p"] = float(ttest_ind(claim["a_values"], claim["b_values"], equal_var=False).pvalue)


def run_cpu_methods(table: Table, space: Space, methods: list[str], seeds: int, out_dir: Path, k: int,
                    extra: dict | None = None, filename: str = "cpu_runs.jsonl") -> None:
    max_budget = BUDGETS[-1] * FULL_RUN_EPOCHS
    factories = {**METHODS, **(extra or {})}
    noise = observation_noise(table)
    path = out_dir / filename
    with open(path, "w", encoding="utf-8") as handle:
        for method in methods:
            start = time.time()
            for seed in range(seeds):
                oracle = run_method(factories[method](k=k), table, space, max_budget, seed, noise)
                handle.write(json.dumps({"method": method, "seed": seed, "k": k, "noise_sd": noise, "spent": oracle.spent, "lookups": len(oracle.charged),
                                         "trace": oracle.trace, "charges": [list(c) for c in oracle.charges]}) + "\n")
            print(f"{method:18s} {seeds} seeds in {time.time() - start:.1f}s", flush=True)


def summarize(table: Table, space: Space, out_dir: Path, item: str, table_item: str, dataset: str, horizon: int) -> str:
    sigma = table.seed_sd()
    max_budget = BUDGETS[-1] * FULL_RUN_EPOCHS
    fallback = no_incumbent_value(table)
    grid = list(range(FULL_RUN_EPOCHS, max_budget + 1, FULL_RUN_EPOCHS))
    arch_best: dict[tuple, float] = defaultdict(lambda: float("inf"))
    for cid in table.ids:
        arch = space.architecture(cid)
        arch_best[arch] = min(arch_best[arch], table.true_value(cid))

    runs = load_runs(out_dir)
    budget_runs, by_method = [], defaultdict(list)
    for run in runs:
        trace = [tuple(t) for t in run["trace"]]
        seed = int(run["seed"])
        run["regret"], run["incumbent"], run["arch_regret"], run["heldout"] = {}, {}, {}, {}
        for b in BUDGETS:
            regret, cid = regret_from_trace(trace, table, b * FULL_RUN_EPOCHS, fallback, seed)
            run["regret"][b], run["incumbent"][b] = regret, cid
            run["heldout"][b] = table.heldout_value(cid, seed)[1] if cid else True
            run["arch_regret"][b] = (arch_best[space.architecture(cid)] - table.best_true) if cid else fallback - table.best_true
        run["regret_auc_sd"] = float(np.mean([regret_from_trace(trace, table, g, fallback, seed)[0] for g in grid]) / sigma)
        by_method[run["method"]].append(run)
        budget_runs.append({"method": run["method"], "seed": run["seed"], "spent": run["spent"], "charges": run["charges"]})
    (out_dir / "budget.json").write_text(json.dumps({"table_item": table_item, "dataset": dataset, "horizon": horizon,
                                                     "budget_epochs": max_budget, "runs": budget_runs}) + "\n")

    plateau = sum(table.true_value(c) <= table.best_true + sigma for c in table.ids)
    summary = {"table": {"configs": len(table.ids), "best_true": table.best_true, "best_id": table.best_id, "seed_sd_pooled": sigma,
                         "within_one_sd_of_best": plateau, "observation_noise_sd": observation_noise(table),
                         "reference_seeds": table.reference_seeds, "diverged_rows": table.n_diverged,
                         "architectures": len(arch_best)}, "methods": {}}
    for method, group in by_method.items():
        entry = {"seeds": len(group)}
        for b in BUDGETS:
            values = np.array([r["regret"][b] for r in group]) / sigma
            low, high = bootstrap_mean(values)
            entry[str(b)] = {"mean_sd": float(values.mean()), "low": low, "high": high, "median_sd": float(np.median(values)),
                             "iqm_sd": iqm(values), "heldout_share": float(np.mean([r["heldout"][b] for r in group])),
                             "arch_mean_sd": float(np.mean([r["arch_regret"][b] for r in group]) / sigma)}
        entry["auc_sd"] = float(np.mean([r["regret_auc_sd"] for r in group]))
        summary["methods"][method] = entry
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    in_sample = observation_noise(table) > 0 or any(not all(r["heldout"].values()) for r in runs)
    lines = [f"# {item} replay on {table_item} {dataset} T={horizon}", "",
             f"{len(table.ids)} configs, {len(arch_best)} architectures, pooled seed SD {sigma:.4g}; "
             f"{plateau} configs lie within one SD of the best multi-seed mean.",
             ("Regret of the incumbent in pooled seed-SD units, scored on the seeds the search never saw where the "
              "incumbent has them and in-sample otherwise (held-out share per budget in summary.json)" if in_sample else
              "Regret of the incumbent, scored on the seeds the search never saw, in pooled seed-SD units") +
             ": mean over search seeds with a 95% bootstrap interval. Budgets in full-run equivalents of 30 epochs. "
             "AUC is the mean regret over budgets 1 to 100.", "",
             "| method | seeds | " + " | ".join(f"@{b}" for b in BUDGETS) + " | AUC |",
             "|---|---|" + "---|" * (len(BUDGETS) + 1)]
    for method, entry in sorted(summary["methods"].items(), key=lambda kv: kv[1]["auc_sd"]):
        cells = [f"{entry[str(b)]['mean_sd']:.2f} [{entry[str(b)]['low']:.2f}, {entry[str(b)]['high']:.2f}]" for b in BUDGETS]
        lines.append(f"| {method} | {entry['seeds']} | " + " | ".join(cells) + f" | {entry['auc_sd']:.2f} |")

    claims = []
    # K7 (PLAN): when the E3b validation-to-test check failed on this table, RQ1 is stated for the table only,
    # so no in-table comparison is recorded as a win (fallback applied 23 Nov; written here on 27 Nov, A31).
    e3b_path = ROOT / "results" / "e3b" / f"{dataset}_T{horizon}.json"
    k7_pass = json.loads(e3b_path.read_text()).get("k7_pass", True) if e3b_path.exists() else True
    if not k7_pass and not in_sample:
        lines.append("")
        lines.append("K7 failed on this table (results/e3b): comparisons are recorded, but no in-table win is claimed; "
                     "RQ1 is stated for the table only and tested on the pick reseeds.")
    if in_sample:
        # ETTh1: regret is in-sample for one-seed configs, so no in-table claim is written here;
        # ETTh1 comparisons come from the pick reseeds only (A18). For E4, A25 scores the ETTh1-target
        # tests on the deployments' fresh-seed picks at budgets 25 and 50, in the registered families.
        lines.append("")
        if item == "E4":
            lines.append("No in-table claims from this table (in-sample, A18); the ETTh1-target E4 tests are scored on "
                         "fresh-seed picks at budgets 25 and 50 (A25) in docs/claims/E4.json.")
            pick_rows = [r for r in read_rows(ROOT / "results" / "ledger.jsonl") if r["item"] == "PICK"
                         and r["dataset"] == dataset and int(r["horizon"]) == horizon]
            source = {"runs_dir": str(out_dir.relative_to(ROOT)), "table_item": table_item, "dataset": dataset, "horizon": horizon}
            for league in sorted(m for m in by_method if m.startswith("grpo_league_from_")):
                origin = league.split("_from_")[1]
                families = {"E4 family 1 transfer": [f"portfolio_from_{origin}", f"tpe_warm_from_{origin}"],
                            "E4 family 2 league": [f"grpo_none_from_{origin}", f"grpo_uniform_from_{origin}"]}
                for family, baselines in families.items():
                    for baseline in baselines:
                        for b in HEADLINE:
                            name = f"{dataset} T{horizon} {league} vs {baseline} fresh @{b}"
                            if baseline in by_method:
                                claims.append(make_fresh_claim(table, out_dir, pick_rows, name, league, baseline, b, family, source))
                            else:
                                claims.append(not_run_claim(name, league, baseline, f"fresh@{b}", family, source))
        else:
            lines.append("No claims from this table: incumbents are scored in-sample; see the pick reseeds.")
    else:
        source = {"runs_dir": str(out_dir.relative_to(ROOT)), "table_item": table_item, "dataset": dataset, "horizon": horizon}
        if item == "E3" and "random" in by_method:
            for method in by_method:
                if method == "random":
                    continue
                for b in HEADLINE:
                    claims.append(make_claim(table, out_dir, f"{dataset} T{horizon} {method} vs random @{b}", method, "random",
                                             b, "E3 vs random", source))
            # Family 3 of docs/prereg_E4.md also registers prompted Qwen against TPE, Holm with the
            # CPU comparisons; it was missing until 28 Nov (critic E3 N1, logged in docs/ISSUES.md).
            for qwen in [m for m in by_method if m.startswith("qwen_prompted")]:
                if "tpe" in by_method:
                    for b in HEADLINE:
                        claims.append(make_claim(table, out_dir, f"{dataset} T{horizon} {qwen} vs tpe @{b}", qwen, "tpe",
                                                 b, "E3 vs random", source))
        if item == "E4":
            for league in [m for m in by_method if m.startswith("grpo_league_from_")]:
                origin = league.split("_from_")[1]
                families = {"E4 family 1 transfer": [f"portfolio_from_{origin}", f"tpe_warm_from_{origin}"],
                            "E4 family 2 league": [f"grpo_none_from_{origin}", f"grpo_uniform_from_{origin}"]}
                for family, baselines in families.items():
                    for baseline in baselines:
                        name = f"{dataset} T{horizon} {league} vs {baseline} AUC"
                        if baseline in by_method:
                            claims.append(make_claim(table, out_dir, name, league, baseline, "auc", family, source))
                        else:
                            # A30: J3 (the uniform arm) not run, so this test counts as not rejected.
                            claims.append(not_run_claim(name, league, baseline, "auc", family, source))
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    if claims:
        claims_path = ROOT / "docs" / "claims" / f"{item}.json"
        existing = json.loads(claims_path.read_text())["claims"] if claims_path.exists() else []
        merged = [c for c in existing if not c["name"].startswith(f"{dataset} T{horizon} ")] + claims
        assign_wins(merged)
        add_worst_case(merged)
        add_paired_interval(merged)
        claims_path.parent.mkdir(parents=True, exist_ok=True)
        claims_path.write_text(json.dumps({"claims": merged}, indent=1) + "\n")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--item", default="E3")
    parser.add_argument("--table", default="E1")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--k", type=int, help="screening epoch; defaults to E2's choice in results/fidelity")
    parser.add_argument("--summarize-only", action="store_true", help="recompute summaries from the runs files")
    parser.add_argument("--transfer-from", help="DATASET:HORIZON of a source table; runs only the transfer controls")
    parser.add_argument("--ledger", default=str(ROOT / "results" / "ledger.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "results" / "search"))
    args = parser.parse_args()

    rows = [r for r in read_rows(args.ledger) if r["item"] == args.table and r["dataset"] == args.dataset
            and int(r["horizon"]) == args.horizon]
    if not rows:
        print("no table rows")
        return 1
    table = Table(rows)
    space = Space(table.ids)
    out_dir = Path(args.out) / args.item / f"{args.dataset}_T{args.horizon}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.transfer_from:
        source_name, source_horizon = args.transfer_from.split(":")
        source = Table([r for r in read_rows(args.ledger) if r["item"] == args.table and r["dataset"] == source_name
                        and int(r["horizon"]) == int(source_horizon)])
        extra = transfer_methods(source, table, source_name)
        run_cpu_methods(table, space, list(extra), args.seeds, out_dir, 1, extra, f"transfer_from_{source_name}_runs.jsonl")
    elif not args.summarize_only:
        k = args.k
        if k is None:
            k = json.loads((ROOT / "results" / "fidelity" / f"{args.dataset}_T{args.horizon}.json").read_text())["chosen_k"]
        run_cpu_methods(table, space, args.methods, args.seeds, out_dir, k)
    print(summarize(table, space, out_dir, args.item, args.table, args.dataset, args.horizon))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
