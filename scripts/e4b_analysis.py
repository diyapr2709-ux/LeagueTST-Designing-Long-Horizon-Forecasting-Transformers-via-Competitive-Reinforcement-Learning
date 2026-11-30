"""E4b analysis as registered in docs/prereg_E4b.md.

    collect   list, per target table, the distinct picks at budgets 25 and 50 of every run the analysis compares
              that have no fresh-seed rows under ledger item PICK_E4B yet (results/e4b/picks/<setting>_ids_<n>.txt);
              they are trained at seeds 4001 and 4002 on the E4b hardware with scripts/run_local.py
    analyze   the registered tests and the descriptive checks: results/e4b/analysis.json, results/e4b/summary.md,
              docs/claims/E4b.json (gate G4) and results/e4b/search/<setting>/budget.json (gate G5)

Endpoint (leaguetst.search.e4b_endpoint): per search run, the mean over budgets 25 and 50 of its pick's mean
validation MSE at the fresh seeds. Arms are paired by search seed: sign-flip permutation test on the mean
difference, a bootstrap interval over seeds (the seed is the block), Holm within each family.

Examples:
    python scripts/e4b_analysis.py collect --dataset ILI
    python scripts/e4b_analysis.py analyze
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaguetst.architect.e4b_plans import other  # noqa: E402
from leaguetst.eval.paired import paired_bootstrap, paired_permutation_test  # noqa: E402
from leaguetst.eval.stats import holm  # noqa: E402
from leaguetst.ledger import read_rows  # noqa: E402
from leaguetst.search.e4b_endpoint import (  # noqa: E402
    BUDGETS, METRIC, PICK_ITEM, load_runs_tree, method_runs, paired_from_fresh, paired_values, picks_of,
)
from leaguetst.search.fresh import fresh_means  # noqa: E402
from leaguetst.search.replay import FULL_RUN_EPOCHS, Space, Table, no_incumbent_value, run_metric  # noqa: E402
from leaguetst.sensitivity import worst_case  # noqa: E402

TARGETS = {"ILI": 24, "ETTh1": 336}
REGISTERED_SEEDS = tuple(range(20))
TEN = tuple(range(10))  # qwen_prompted (E3), E4's Modal league arm and none2 ran search seeds 0 to 9
MIN_PAIRS = 5  # CLAUDE.md rule 6
OUT = ROOT / "results" / "e4b"
CLAIMS = ROOT / "docs" / "claims" / "E4b.json"


def setting(dataset: str) -> str:
    return f"{dataset}_T{TARGETS[dataset]}"


def arm_dirs(dataset: str) -> dict[str, Path]:
    """Where each compared method's runs live (E4b's own runs never sit under results/search/)."""
    src, name = other(dataset), setting(dataset)
    e4b, e3, e4 = OUT / "search" / name, ROOT / "results" / "search" / "E3" / name, ROOT / "results" / "search" / "E4" / name
    return {f"grpo_league2_from_{src}": e4b, f"grpo_none2_from_{src}": e4b, f"grpo_league_e4_from_{src}": e4b,
            "qwen_prompted_v2": e4b, "re": e3, "tpe": e3, "qwen_prompted": e3, f"grpo_league_from_{src}": e4}


def registered_tests(dataset: str, seeds: tuple[int, ...]) -> list[tuple[str, str, str, tuple[int, ...]]]:
    """(family, method, baseline, seeds) of every registered test on this target table."""
    src = other(dataset)
    test = f"grpo_league2_from_{src}"
    primary = [("E4b primary", test, b, seeds) for b in (f"grpo_league_e4_from_{src}", "qwen_prompted_v2", "re", "tpe")]
    attribution = [("E4b attribution", "qwen_prompted_v2", "qwen_prompted", tuple(s for s in seeds if s in TEN)),
                   ("E4b attribution", test, f"grpo_none2_from_{src}", tuple(s for s in seeds if s in TEN))]
    return primary + attribution


def ledger(item: str, dataset: str) -> list[dict]:
    return [r for r in read_rows(ROOT / "results" / "ledger.jsonl") if r["item"] == item and r["dataset"] == dataset
            and int(r["horizon"]) == TARGETS[dataset]]


def load_all(dataset: str) -> dict[str, list[dict]]:
    """Runs per runs directory, each read once."""
    cache: dict[Path, list[dict]] = {}
    for path in set(arm_dirs(dataset).values()):
        cache[path] = load_runs_tree(path) if path.exists() else []
    return {str(p): runs for p, runs in cache.items()}


TRAIN_NAME = re.compile(r"^grpo_(?P<arm>.+)_(?P<source>ILI|ETTh1)_seed(?P<seed>\d+)$")
SEARCH_NAME = re.compile(r"^(?P<method>.+):(?P<seed>\d+)$")


def failed_seeds(dataset: str, method: str) -> set[int]:
    """Search seeds whose policy training or deployment errored or stopped (errors.jsonl in any shard): failed (A26)."""
    base = OUT / "search" / setting(dataset)
    out = set()
    for path in base.rglob("errors.jsonl") if base.exists() else []:
        for line in path.read_text().splitlines():
            for name in json.loads(line).get("run_names", []) if line.strip() else []:
                train, search = TRAIN_NAME.match(name), SEARCH_NAME.match(name)
                if train and method == f"grpo_{train['arm']}_from_{train['source']}":
                    out.add(int(train["seed"]) - 100)
                elif search and search["method"] == method:
                    out.add(int(search["seed"]))
    return out


def comparison(table: Table, runs: dict[str, list[dict]], dirs: dict[str, Path], pick_rows: list[dict], family: str,
               method: str, baseline: str, seeds: tuple[int, ...], dataset: str) -> dict[str, Any]:
    name = f"{dataset} T{TARGETS[dataset]} {method} vs {baseline} {METRIC}"
    rel = lambda p: str(p.relative_to(ROOT))  # noqa: E731
    source = {"runs_dir_a": rel(dirs[method]), "runs_dir_b": rel(dirs[baseline]), "table_item": "E1", "dataset": dataset,
              "horizon": TARGETS[dataset], "method": method, "baseline": baseline, "metric": METRIC, "pick_item": PICK_ITEM,
              "seeds": list(seeds), "test": "paired_signflip"}
    a, b, common = paired_values(table, runs[str(dirs[method])], runs[str(dirs[baseline])], pick_rows, method, baseline, seeds)
    claim = {"name": name, "family": family, "lower_is_better": True, "source": source}
    if len(common) < MIN_PAIRS:
        return {**claim, "a_values": [], "b_values": [], "seeds": common, "p": 1.0, "not_run": True,
                "reason": f"{len(common)} completed pairs, fewer than {MIN_PAIRS}"}
    test = paired_permutation_test(a, b)
    interval = paired_bootstrap(a, b)
    # A26 style: a registered seed the arm under test lacks (or that failed) takes the worst value seen in either
    # arm, the comparator's the best; then the same paired test.
    by_a = dict(zip(common, a))
    by_b = dict(zip(common, b))
    fail_a, fail_b = failed_seeds(dataset, method), failed_seeds(dataset, baseline)
    present_a = set(method_runs(runs[str(dirs[method])], method))
    present_b = set(method_runs(runs[str(dirs[baseline])], baseline))
    test_values = {s: (None if s in fail_a or s not in present_a else by_a.get(s)) for s in seeds}
    comp_values = {s: (None if s in fail_b or s not in present_b else by_b.get(s)) for s in seeds}
    if any(v is None for v in [*test_values.values(), *comp_values.values()]):
        wa, wb = worst_case(test_values, comp_values)
        worst = {"failed_or_missing": {"test": sorted(s for s, v in test_values.items() if v is None),
                                       "comparator": sorted(s for s, v in comp_values.items() if v is None)},
                 "diff": float(np.mean(wa - wb)), "p": paired_permutation_test(wa, wb)["p"]}
    else:
        worst = {"failed_or_missing": {"test": [], "comparator": []}, "diff": test["diff"], "p": test["p"]}
    return {**claim, "a_values": a, "b_values": b, "seeds": common, "p": test["p"], "paired_interval": interval,
            "worst_case": worst}


def assign_wins(claims: list[dict]) -> None:
    """Holm within each family (a not-run test enters at p 1); a win needs a rejection, a lower mean and an
    interval below 0. The worst case gets its own Holm within the family."""
    for family in sorted({c["family"] for c in claims}):
        members = [c for c in claims if c["family"] == family]
        rejected = holm({c["name"]: c["p"] for c in members})
        worst = holm({c["name"]: c.get("worst_case", {}).get("p", 1.0) for c in members})
        for c in members:
            c["rejected_after_holm"] = bool(rejected[c["name"]]) and not c.get("not_run")
            c["claims_win"] = bool(c["rejected_after_holm"] and np.mean(c["a_values"]) < np.mean(c["b_values"])
                                   and c["paired_interval"]["high"] < 0)
            if "worst_case" in c:
                c["worst_case"]["rejected_after_holm"] = bool(worst[c["name"]])
                c["worst_case"]["win"] = bool(worst[c["name"]] and c["worst_case"]["diff"] < 0)


def per_budget(table: Table, runs: dict[str, list[dict]], dirs: dict[str, Path], fresh: dict[str, float], method: str,
               baseline: str, seeds: tuple[int, ...]) -> dict[str, Any]:
    """Descriptive: the same paired comparison at budget 25 and at budget 50 separately."""
    out = {}
    for b in BUDGETS:
        a, bb, common = paired_from_fresh(table, runs[str(dirs[method])], runs[str(dirs[baseline])], fresh, method,
                                          baseline, seeds, budgets=(b,))
        if len(common) >= 2:
            out[str(b)] = {"n": len(common), **paired_bootstrap(a, bb)}
    return out


def mechanism(table: Table, space: Space, runs: list[dict]) -> dict[str, Any]:
    """Where an arm's lookups land: instance-norm share, table rank, architecture rank, waste."""
    values = {c: table.true_value(c) for c in table.ids}
    rank = {c: i for i, c in enumerate(sorted(table.ids, key=values.get))}
    on_share = float(np.mean([space.choices[c]["instance_norm"] for c in table.ids if rank[c] < 100]))
    good = on_share > 0.5
    arch_scores: dict[tuple, list[float]] = defaultdict(list)
    for c in table.ids:
        if space.choices[c]["instance_norm"] == good:
            arch_scores[space.architecture(c)].append(np.log(values[c]))
    arch_rank = {a: i for i, a in enumerate(sorted(arch_scores, key=lambda a: np.mean(arch_scores[a])))}
    per_run = []
    for run in runs:
        full = [c[0] for c in run["charges"] if c[3] == "full"]
        per_run.append({"seed": int(run["seed"]), "revin_on": float(np.mean([space.choices[c]["instance_norm"] for c in full])),
                        "median_rank": float(np.median([rank[c] for c in full])),
                        "median_arch_rank": float(np.median([arch_rank[space.architecture(c)] for c in full])),
                        "lookups": len(full), "proposals": run.get("proposals"),
                        "wasted": run.get("repeats", 0) + run.get("invalid", 0) + run.get("repaired", 0),
                        "duplicates": run.get("duplicates")})
    keys = ("revin_on", "median_rank", "median_arch_rank", "lookups")
    return {"runs": len(per_run), "table_top100_revin_on_share": on_share,
            **{k: float(np.mean([r[k] for r in per_run])) for k in keys},
            "wasted_share": float(np.sum([r["wasted"] for r in per_run]) / max(1, np.sum([r["proposals"] or 0 for r in per_run]))),
            "per_seed": per_run}


def training_summary(dataset: str) -> dict[str, Any]:
    """Health of the policies trained for this target (training.jsonl and errors.jsonl in every shard)."""
    base = OUT / "search" / setting(dataset)
    records = [json.loads(line) for path in base.rglob("training.jsonl") for line in path.read_text().splitlines()
               if line.strip()] if base.exists() else []
    errors = [json.loads(line) for path in base.rglob("errors.jsonl") for line in path.read_text().splitlines()
              if line.strip()] if base.exists() else []
    out: dict[str, Any] = {"errors": [{"phase": e.get("phase"), "run_names": e.get("run_names"), "error": e.get("error", "")[:200]}
                                      for e in errors]}
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_arm[r["job"]["run_name"].rsplit("_", 2)[0]].append(r)
    for arm, recs in sorted(by_arm.items()):
        logs = [s for r in recs for s in r["log"]]
        first = [np.mean([s["kl"] for s in r["log"][:10]]) for r in recs]
        last = [np.mean([s["kl"] for s in r["log"][-10:]]) for r in recs]
        entry = {"policies": len(recs), "updates_per_policy": float(np.mean([len(r["log"]) for r in recs])),
                 "episodes_per_policy": float(np.mean([r["episodes"] for r in recs])),
                 "kl_first10": float(np.mean(first)), "kl_last10": float(np.mean(last)),
                 "seconds_per_policy": float(np.mean([r["seconds"] for r in recs]))}
        if logs and "zero_variance" in logs[0]:
            entry.update({"zero_variance_share": float(np.mean([s["zero_variance"] for s in logs])),
                          "rivals_changed_share": float(np.mean([s["rivals_changed"] for s in logs])),
                          "invalid": int(np.sum([s["invalid"] for s in logs])),
                          "duplicate_share": float(np.sum([s["duplicates"] for s in logs]) / max(1, 8 * len(logs))),
                          "entropy_first10": float(np.mean([np.mean([s["entropy"] for s in r["log"][:10]]) for r in recs])),
                          "entropy_last10": float(np.mean([np.mean([s["entropy"] for s in r["log"][-10:]]) for r in recs]))})
        else:
            entry["repeat_rate"] = float(np.mean([s["repeat_rate"] for s in logs])) if logs else None
        out[arm] = entry
    return out


def write_budget(dataset: str, runs: list[dict]) -> None:
    """The charges of every E4b run on this table, which gate G5 recounts from the ledger."""
    path = OUT / "search" / setting(dataset) / "budget.json"
    path.write_text(json.dumps({"table_item": "E1", "dataset": dataset, "horizon": TARGETS[dataset],
                                "budget_epochs": 100 * FULL_RUN_EPOCHS,
                                "runs": [{"method": r["method"], "seed": r["seed"], "spent": r["spent"], "charges": r["charges"]}
                                         for r in runs]}) + "\n")


def bridge(dataset: str, table: Table) -> dict[str, Any]:
    """Descriptive: configs with fresh seeds on both backends, PICK_E4B minus PICK, in pooled seed-SD units."""
    new, old = fresh_means(ledger(PICK_ITEM, dataset)), fresh_means(ledger("PICK", dataset))
    shared = sorted(set(new) & set(old))
    if len(shared) < 2:
        return {"configs": len(shared)}
    sigma = table.seed_sd()
    diff = np.array([new[c] - old[c] for c in shared]) / sigma
    boots = diff[np.random.default_rng(0).integers(0, len(diff), (4000, len(diff)))].mean(axis=1)
    return {"configs": len(shared), "mean_sd": float(diff.mean()), "low": float(np.quantile(boots, 0.025)),
            "high": float(np.quantile(boots, 0.975)), "pooled_seed_sd": sigma}


def collect(dataset: str, seeds: tuple[int, ...]) -> int:
    table = Table(ledger("E1", dataset))
    dirs = arm_dirs(dataset)
    runs = load_all(dataset)
    done = set(fresh_means(ledger(PICK_ITEM, dataset)))
    wanted = set()
    for method, path in dirs.items():
        allowed = TEN if method in ("qwen_prompted", f"grpo_league_from_{other(dataset)}") else seeds
        for seed, run in method_runs(runs[str(path)], method).items():
            if seed in allowed:
                wanted |= set(picks_of(run, table))
    picks_dir = OUT / "picks"
    picks_dir.mkdir(parents=True, exist_ok=True)
    listed = set()
    for path in picks_dir.glob(f"{setting(dataset)}_ids_*.txt"):
        listed |= set(path.read_text().split())
    new = sorted(wanted - done - listed)
    batch = len(list(picks_dir.glob(f"{setting(dataset)}_ids_*.txt"))) + 1
    if new:
        path = picks_dir / f"{setting(dataset)}_ids_{batch}.txt"
        path.write_text("\n".join(new) + "\n")
        print(f"{len(new)} picks to train in {path}")
    else:
        print("no new picks")
    return 0


def analyze(seeds: tuple[int, ...]) -> int:
    result: dict[str, Any] = {"seeds": list(seeds), "metric": METRIC, "pick_item": PICK_ITEM, "targets": {}}
    claims: list[dict] = []
    for dataset in TARGETS:
        table = Table(ledger("E1", dataset))
        space = Space(table.ids)
        dirs = arm_dirs(dataset)
        runs = load_all(dataset)
        pick_rows = ledger(PICK_ITEM, dataset)
        fresh = fresh_means(pick_rows)
        e4b_runs = runs[str(OUT / "search" / setting(dataset))]
        if not e4b_runs:
            result["targets"][dataset] = {"status": "no E4b runs"}
            continue
        write_budget(dataset, e4b_runs)
        entry: dict[str, Any] = {"comparisons": [], "per_budget": {}, "in_table": {}, "mechanism": {}}
        for family, method, baseline, test_seeds in registered_tests(dataset, seeds):
            if not method_runs(runs[str(dirs[method])], method) or not method_runs(runs[str(dirs[baseline])], baseline):
                claims.append({"name": f"{dataset} T{TARGETS[dataset]} {method} vs {baseline} {METRIC}", "family": family,
                               "a_values": [], "b_values": [], "seeds": [], "p": 1.0, "not_run": True,
                               "reason": "an arm has no runs", "lower_is_better": True,
                               "source": {"dataset": dataset, "horizon": TARGETS[dataset], "method": method,
                                          "baseline": baseline, "metric": METRIC, "test": "paired_signflip"}})
                continue
            claims.append(comparison(table, runs, dirs, pick_rows, family, method, baseline, test_seeds, dataset))
            entry["per_budget"][f"{method} vs {baseline}"] = per_budget(table, runs, dirs, fresh, method, baseline, test_seeds)
        src = other(dataset)
        descriptive = [(f"grpo_league2_from_{src}", "qwen_prompted", TEN),
                       (f"grpo_league_e4_from_{src}", f"grpo_league_from_{src}", TEN),
                       (f"grpo_league_e4_from_{src}", "qwen_prompted_v2", seeds)]
        entry["descriptive"] = {}
        for method, baseline, test_seeds in descriptive:
            if method_runs(runs[str(dirs[method])], method) and method_runs(runs[str(dirs[baseline])], baseline):
                a, b, common = paired_values(table, runs[str(dirs[method])], runs[str(dirs[baseline])], pick_rows, method,
                                             baseline, test_seeds)
                if len(common) >= 2:
                    entry["descriptive"][f"{method} vs {baseline}"] = paired_bootstrap(a, b)
        sigma, fallback = table.seed_sd(), no_incumbent_value(table)
        for method, path in dirs.items():
            arm = list(method_runs(runs[str(path)], method).values())
            arm = [r for r in arm if int(r["seed"]) in seeds]
            if not arm:
                continue
            entry["in_table"][method] = {str(m): float(np.mean([run_metric(r, table, m, fallback, sigma) for r in arm]))
                                         for m in (25, 50, "auc")}
            entry["in_table"][method]["seeds"] = len(arm)
            entry["mechanism"][method] = mechanism(table, space, arm)
        entry["training"] = training_summary(dataset)
        entry["pick_backend_bridge"] = bridge(dataset, table)
        result["targets"][dataset] = entry
    assign_wins(claims)
    for dataset, entry in result["targets"].items():
        if "comparisons" in entry:
            entry["comparisons"] = [c["name"] for c in claims if c["source"]["dataset"] == dataset]
    result["claims"] = claims
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    CLAIMS.parent.mkdir(parents=True, exist_ok=True)
    CLAIMS.write_text(json.dumps({"claims": claims}, indent=1) + "\n")
    (OUT / "summary.md").write_text("\n".join(summary_lines(result)) + "\n")
    print("\n".join(summary_lines(result)))
    return 0


def summary_lines(result: dict[str, Any]) -> list[str]:
    lines = ["# E4b (docs/prereg_E4b.md)", "",
             f"Endpoint: mean over budgets 25 and 50 of the pick's validation MSE at fresh seeds 4001 and 4002 "
             f"({PICK_ITEM}); lower is better. Paired by search seed: sign-flip permutation p, bootstrap interval over "
             "seeds, Holm within each family; worst case with failed or missing seeds imputed against the arm under test.",
             "", "| comparison | family | pairs | mean diff [95% interval] | p | Holm | win | worst-case p |",
             "|---|---|---|---|---|---|---|---|"]
    for c in result["claims"]:
        if c.get("not_run"):
            lines.append(f"| {c['name']} | {c['family']} | 0 | not run ({c.get('reason', '')}) | 1 | no | no | |")
            continue
        iv = c["paired_interval"]
        lines.append(f"| {c['name']} | {c['family']} | {len(c['seeds'])} | {iv['mean_diff']:+.4f} [{iv['low']:+.4f}, "
                     f"{iv['high']:+.4f}] | {c['p']:.4g} | {'reject' if c['rejected_after_holm'] else 'no'} | "
                     f"{'yes' if c['claims_win'] else 'no'} | {c['worst_case']['p']:.4g} |")
    return lines


def power() -> int:
    """Before any E4b run: the paired difference E4b can detect, from E3's existing picks (item PICK, not E4b's).

    For each table, the per-seed endpoint of RE and TPE (seeds 0-19) and of prompted Qwen and RE (seeds 0-9), the
    SD of their paired differences, and the difference a two-sided test at the first Holm threshold (0.05/8) detects
    with 80% power, by the normal approximation, at 10 and 20 paired seeds.
    """
    from scipy.stats import norm

    out: dict[str, Any] = {"alpha": 0.05 / 8, "power": 0.8, "pick_item": "PICK", "note": "normal approximation"}
    z = norm.ppf(1 - out["alpha"] / 2) + norm.ppf(out["power"])
    for dataset in TARGETS:
        table = Table(ledger("E1", dataset))
        runs = load_runs_tree(ROOT / "results" / "search" / "E3" / setting(dataset))
        rows = ledger("PICK", dataset)
        entry = {}
        for a, b, seeds in (("re", "tpe", tuple(range(20))), ("qwen_prompted", "re", TEN)):
            x, y, common = paired_values(table, runs, runs, rows, a, b, seeds)
            sd = float(np.std(np.array(x) - np.array(y), ddof=1))
            entry[f"{a} - {b}"] = {"pairs": len(common), "sd_paired_diff": sd,
                                   "detectable_10": float(z * sd / np.sqrt(10)), "detectable_20": float(z * sd / np.sqrt(20)),
                                   "pooled_seed_sd": table.seed_sd()}
        out[dataset] = entry
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "power.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("collect", "analyze", "power"))
    parser.add_argument("--dataset", choices=sorted(TARGETS))
    parser.add_argument("--seeds", default="0-19", help="the registered search seeds (0-19, or 0-9 after the cut rule)")
    args = parser.parse_args()
    low, high = (int(x) for x in args.seeds.split("-"))
    seeds = tuple(range(low, high + 1))
    if args.command == "collect":
        datasets = [args.dataset] if args.dataset else list(TARGETS)
        for dataset in datasets:
            collect(dataset, seeds)
        return 0
    if args.command == "power":
        return power()
    return analyze(seeds)


if __name__ == "__main__":
    raise SystemExit(main())
