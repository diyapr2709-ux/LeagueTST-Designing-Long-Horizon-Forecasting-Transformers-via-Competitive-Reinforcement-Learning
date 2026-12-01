"""E4b analysis as registered in docs/prereg_E4b.md and docs/e4b_registration.json.

    collect   list, per target table, the distinct picks at budgets 25 and 50 of every registered run that have no
              fresh-seed rows under ledger item PICK_E4B yet (results/e4b/picks/<setting>_ids_<n>.txt); they are
              trained at seeds 4001 and 4002 on the E4b hardware with scripts/run_local.py
    analyze   the registered tests and the descriptive checks: results/e4b/analysis.json, results/e4b/summary.md,
              docs/claims/E4b.json (gate G4) and results/e4b/search/<setting>/budget.json (gate G5)
    power     before any run: the registered test's power, simulated, with paired-difference SDs from E3's and
              E4's existing picks (item PICK): results/e4b/power.json

Seeds, arms, tests and families come only from docs/e4b_registration.json. collect and analyze refuse an
interim look: every registered E4b run must exist or have failed, unless the registered deadline has passed
(critic B2).

Endpoint (leaguetst.search.e4b_endpoint): per search run, the mean over budgets 25 and 50 of its pick's mean
validation MSE at the fresh seeds. Arms are paired by search seed: sign-flip permutation test on the mean
difference, a bootstrap interval over seeds (the seed is the block), Holm within each registered family.

Examples:
    python scripts/e4b_analysis.py collect
    python scripts/e4b_analysis.py analyze
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaguetst.eval.paired import paired_bootstrap, paired_permutation_test  # noqa: E402
from leaguetst.eval.stats import holm  # noqa: E402
from leaguetst.ledger import read_rows  # noqa: E402
from leaguetst.search import e4b_registry  # noqa: E402
from leaguetst.search.e4b_endpoint import (  # noqa: E402
    BUDGETS, METRIC, PICK_ITEM, arm_values, endpoint, load_runs_tree, method_runs, paired_from_fresh, picks_of,
)
from leaguetst.search.fresh import fresh_means  # noqa: E402
from leaguetst.search.replay import FULL_RUN_EPOCHS, Space, Table, no_incumbent_value, run_metric  # noqa: E402
from leaguetst.sensitivity import worst_case  # noqa: E402

MIN_PAIRS = 5  # CLAUDE.md rule 6
OUT = ROOT / "results" / "e4b"
CLAIMS = ROOT / "docs" / "claims" / "E4b.json"
TRAIN_NAME = re.compile(r"^grpo_(?P<arm>.+)_(?P<source>ILI|ETTh1)_seed(?P<seed>\d+)$")
SEARCH_NAME = re.compile(r"^(?P<method>.+):(?P<seed>\d+)$")


def registration() -> dict[str, Any]:
    return e4b_registry.load(ROOT / "docs" / "e4b_registration.json")


def setting(reg: dict, dataset: str) -> str:
    return f"{dataset}_T{reg['targets'][dataset]['horizon']}"


def ledger(item: str, dataset: str, horizon: int) -> list[dict]:
    return [r for r in read_rows(ROOT / "results" / "ledger.jsonl") if r["item"] == item and r["dataset"] == dataset
            and int(r["horizon"]) == horizon]


def load_dirs(reg: dict, dataset: str) -> dict[str, list[dict]]:
    """Runs per registered runs directory, each read once."""
    out = {}
    for arm in reg["targets"][dataset]["arms"].values():
        if arm["dir"] not in out:
            path = ROOT / arm["dir"]
            out[arm["dir"]] = load_runs_tree(path) if path.exists() else []
    return out


def _errors(reg: dict, dataset: str) -> list[dict]:
    base = OUT / "search" / setting(reg, dataset)
    return [json.loads(line) for path in sorted(base.rglob("errors.jsonl")) for line in path.read_text().splitlines()
            if line.strip()] if base.exists() else []


def _seed_of(name: str, method: str) -> int | None:
    train, search = TRAIN_NAME.match(name), SEARCH_NAME.match(name)
    if train and method == f"grpo_{train['arm']}_from_{train['source']}":
        return int(train["seed"]) - 100
    if search and search["method"] == method:
        return int(search["seed"])
    return None


def failed_seeds(reg: dict, dataset: str, method: str) -> set[int]:
    """Search seeds whose policy training or deployment errored or stopped (errors.jsonl in any shard)."""
    out = set()
    for error in _errors(reg, dataset):
        for name in error.get("run_names", []):
            seed = _seed_of(name, method)
            if seed is not None:
                out.add(seed)
    return out


def retried_seeds(reg: dict, dataset: str, method: str) -> set[int]:
    """Policies whose training started more than once (starts.jsonl in any shard): retried under A29 (D7). Their
    runs stay in the main test and count as failed in the worst case."""
    base = OUT / "search" / setting(reg, dataset)
    starts: dict[str, int] = defaultdict(int)
    for path in sorted(base.rglob("starts.jsonl")) if base.exists() else []:
        for line in path.read_text().splitlines():
            entry = json.loads(line) if line.strip() else None
            if entry and entry["kind"] == "train":
                starts[entry["run_name"]] += 1
    out = set()
    for name, count in starts.items():
        seed = _seed_of(name, method)
        if count > 1 and seed is not None:
            out.add(seed)
    return out


def onpolicy_stops(reg: dict, dataset: str) -> dict[str, Any]:
    """K-E4b-2: on-policy stops per GRPO arm on this target; the arm passes with at most 2."""
    counts: dict[str, set[int]] = defaultdict(set)
    for error in _errors(reg, dataset):
        if "log-probabilities differ" not in error.get("error", ""):
            continue
        for name in error.get("run_names", []):
            train = TRAIN_NAME.match(name)
            if train:
                counts[f"grpo_{train['arm']}_from_{train['source']}"].add(int(train["seed"]) - 100)
    arms = [m for m, a in reg["targets"][dataset]["arms"].items() if a["e4b"] and m.startswith("grpo_")]
    return {m: {"stops": sorted(counts.get(m, set())), "passes": len(counts.get(m, set())) <= 2} for m in arms}


def missing_runs(reg: dict, datasets: list[str] | None = None) -> list[str]:
    """Registered E4b runs that neither exist nor failed (on ``datasets``, or every target)."""
    missing = []
    for dataset, target in reg["targets"].items():
        if datasets and dataset not in datasets:
            continue
        runs = load_dirs(reg, dataset)
        for method, arm in target["arms"].items():
            if not arm["e4b"]:
                continue
            present = set(method_runs(runs[arm["dir"]], method)) | failed_seeds(reg, dataset, method)
            missing += [f"{dataset} {method} seed {s}" for s in arm["seeds"] if s not in present]
    return missing


def refuse_interim_look(reg: dict, now: datetime | None, step: str, datasets: list[str] | None = None) -> None:
    """Critic B2: no pick training and no analysis while registered runs are still out, before the deadline.

    collect may run per target once that target's runs are done (N19): listing picks reads no value; analyze
    always needs every target."""
    missing = missing_runs(reg, datasets)
    now = now or datetime.now(timezone.utc)
    if missing and now < e4b_registry.deadline(reg, "deadline_deployments"):
        raise SystemExit(f"{step} refused: {len(missing)} registered E4b runs neither finished nor failed (first: "
                         f"{missing[0]}); wait until every shard is done or {reg['deadline_deployments']} has passed")


def source_epochs(reg: dict, dataset: str) -> dict[str, float]:
    """Mean source-table training epochs per policy of each GRPO arm (N6); E4's Modal arm from E4's logs."""
    out = {}
    base = OUT / "search" / setting(reg, dataset)
    records = [json.loads(line) for path in base.rglob("training.jsonl") for line in path.read_text().splitlines()
               if line.strip()] if base.exists() else []
    by_method = defaultdict(list)
    for r in records:
        m = TRAIN_NAME.match(r["job"]["run_name"])
        by_method[f"grpo_{m['arm']}_from_{m['source']}"].append(r["training_epochs"])
    e4_log = ROOT / "results" / "runs" / "E4" / f"soumitra_{setting(reg, dataset)}" / "training.jsonl"
    if e4_log.exists():
        source = reg["targets"][dataset]["source"]
        for line in e4_log.read_text().splitlines():
            r = json.loads(line) if line.strip() else None
            if r and r["job"]["rivals"] == "league":
                by_method[f"grpo_league_from_{source}"].append(r["training_epochs"])
    return {m: float(np.mean(v)) for m, v in by_method.items()}


def paired_stats(a: list[float], b: list[float]) -> dict[str, Any]:
    from scipy.stats import wilcoxon

    d = np.array(a) - np.array(b)
    out = {"test": paired_permutation_test(a, b), "interval": paired_bootstrap(a, b), "negative_pairs": int((d < 0).sum()),
           "zero_pairs": int((d == 0).sum())}
    out["wilcoxon_p"] = float(wilcoxon(a, b).pvalue) if np.any(d != 0) else 1.0
    return out


def comparison(reg: dict, table: Table, runs: dict, fresh: dict[str, float], entry: dict, epochs: dict[str, float],
               family: str | None) -> dict[str, Any]:
    dataset, method, baseline, seeds = entry["dataset"], entry["method"], entry["baseline"], entry["seeds"]
    arms = reg["targets"][dataset]["arms"]
    source = {"runs_dir_a": arms[method]["dir"], "runs_dir_b": arms[baseline]["dir"], "table_item": "E1", "dataset": dataset,
              "horizon": reg["targets"][dataset]["horizon"], "method": method, "baseline": baseline, "metric": METRIC,
              "pick_item": PICK_ITEM, "seeds": seeds, "test": "paired_signflip"}
    out = {"name": entry["name"], "lower_is_better": True, "source": source,
           "source_epochs": {method: epochs.get(method, 0.0), baseline: epochs.get(baseline, 0.0)}}
    if family:
        out["family"] = family
    runs_a, runs_b = runs[arms[method]["dir"]], runs[arms[baseline]["dir"]]
    if not method_runs(runs_a, method) or not method_runs(runs_b, baseline):
        return {**out, "a_values": [], "b_values": [], "seeds": [], "p": 1.0, "not_run": True, "reason": "an arm has no runs"}
    a, b, common = paired_from_fresh(table, runs_a, runs_b, fresh, method, baseline, seeds)
    if len(common) < MIN_PAIRS:
        return {**out, "a_values": [], "b_values": [], "seeds": common, "p": 1.0, "not_run": True,
                "reason": f"{len(common)} completed pairs, fewer than {MIN_PAIRS}"}
    stats = paired_stats(a, b)
    out.update({"a_values": a, "b_values": b, "seeds": common, "p": stats["test"]["p"], "paired_interval": stats["interval"],
                "wilcoxon_p": stats["wilcoxon_p"], "negative_pairs": stats["negative_pairs"], "zero_pairs": stats["zero_pairs"]})
    if family:
        # A26 and A29 as registered (D5): every registered seed keeps its real value where the arm has one; a seed the
        # arm under test lacks, failed or retried takes the worst value observed in either arm (over all their
        # seeds), such a seed of the comparator the best; then the same paired test.
        vals_a = arm_values(table, runs_a, fresh, method, seeds)
        vals_b = arm_values(table, runs_b, fresh, baseline, seeds)
        bad_a = failed_seeds(reg, dataset, method) | retried_seeds(reg, dataset, method)
        bad_b = failed_seeds(reg, dataset, baseline) | retried_seeds(reg, dataset, baseline)
        test_values = {s: (None if s in bad_a else vals_a.get(s)) for s in seeds}
        comp_values = {s: (None if s in bad_b else vals_b.get(s)) for s in seeds}
        wa, wb = worst_case(test_values, comp_values)
        out["worst_case"] = {"failed_or_missing": {"test": sorted(s for s, v in test_values.items() if v is None),
                                                   "comparator": sorted(s for s, v in comp_values.items() if v is None)},
                             "retried": {"test": sorted(retried_seeds(reg, dataset, method) & set(seeds)),
                                         "comparator": sorted(retried_seeds(reg, dataset, baseline) & set(seeds))},
                             "diff": float(np.mean(wa - wb)), "p": paired_permutation_test(wa, wb)["p"]}
        per_budget = {}
        for budget in BUDGETS:
            x, y, both = paired_from_fresh(table, runs_a, runs_b, fresh, method, baseline, seeds, budgets=(budget,))
            if len(both) >= 2:
                per_budget[str(budget)] = paired_bootstrap(x, y)
        out["per_budget"] = per_budget
    return out


def assign_wins(claims: list[dict]) -> None:
    """Holm within each registered family (a not-run test enters at p 1); a win needs a rejection, a lower mean and
    an interval below 0. The worst case gets its own Holm within the family."""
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


def mechanism(table: Table, space: Space, runs: list[dict]) -> dict[str, Any] | None:
    """Where an arm's lookups land: instance-norm share, table rank, architecture rank, waste, near-repeats (N3)."""
    values = {c: table.true_value(c) for c in table.ids}
    rank = {c: i for i, c in enumerate(sorted(table.ids, key=values.get))}
    good = float(np.mean([space.choices[c]["instance_norm"] for c in table.ids if rank[c] < 100])) > 0.5
    arch_scores: dict[tuple, list[float]] = defaultdict(list)
    for c in table.ids:
        if space.choices[c]["instance_norm"] == good:
            arch_scores[space.architecture(c)].append(np.log(values[c]))
    arch_rank = {a: i for i, a in enumerate(sorted(arch_scores, key=lambda a: np.mean(arch_scores[a])))}
    per_run = []
    for run in runs:
        full = [c[0] for c in run["charges"] if c[3] == "full"]
        if not full:
            # Addendum 4: a run with no full-fidelity lookup (ASHA charges only partial rungs) has no landing to describe.
            continue
        seen, near = set(), 0
        for cid in full:
            choice = space.choices[cid]
            twin = space.to_id({**choice, "instance_norm": not choice["instance_norm"]})
            siblings = {space.to_id({**choice, "dropout": d}) for d in space.domains["dropout"] if d != choice["dropout"]}
            near += bool(twin in seen or siblings & seen)
            seen.add(cid)
        groups = run.get("groups") or []
        first = [c for c in groups[0] if c] if groups else []
        per_run.append({"seed": int(run["seed"]), "revin_on": float(np.mean([space.choices[c]["instance_norm"] for c in full])),
                        "median_rank": float(np.median([rank[c] for c in full])),
                        "median_arch_rank": float(np.median([arch_rank[space.architecture(c)] for c in full])),
                        "near_repeat_share": near / len(full), "lookups": len(full), "proposals": run.get("proposals"),
                        "wasted": run.get("repeats", 0) + run.get("invalid", 0) + run.get("repaired", 0),
                        "first_group_revin_on": (float(np.mean([space.choices[c]["instance_norm"] for c in first]))
                                                 if first else None)})
    if not per_run:
        return None
    keys = ("revin_on", "median_rank", "median_arch_rank", "lookups", "near_repeat_share")
    proposals = np.sum([r["proposals"] or 0 for r in per_run])
    return {"runs": len(per_run), "good_revin": good, **{k: float(np.mean([r[k] for r in per_run])) for k in keys},
            "wasted_share": float(np.sum([r["wasted"] for r in per_run]) / proposals) if proposals else None,
            "per_seed": per_run}


def training_summary(reg: dict, dataset: str) -> dict[str, Any]:
    """Health of the policies trained for this target, and each policy's last training episode's instance-norm map."""
    base = OUT / "search" / setting(reg, dataset)
    records = [json.loads(line) for path in base.rglob("training.jsonl") for line in path.read_text().splitlines()
               if line.strip()] if base.exists() else []
    errors = [json.loads(line) for path in base.rglob("errors.jsonl") for line in path.read_text().splitlines()
              if line.strip()] if base.exists() else []
    out: dict[str, Any] = {"errors": [{"phase": e.get("phase"), "run_names": e.get("run_names"), "error": e.get("error", "")[:200]}
                                      for e in errors]}
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        m = TRAIN_NAME.match(r["job"]["run_name"])
        by_arm[f"grpo_{m['arm']}_from_{m['source']}"].append(r)
    for method, recs in sorted(by_arm.items()):
        logs = [s for r in recs for s in r["log"]]
        entry = {"policies": len(recs), "updates_per_policy": float(np.mean([len(r["log"]) for r in recs])),
                 "episodes_per_policy": float(np.mean([r["episodes"] for r in recs])),
                 "training_epochs_per_policy": float(np.mean([r["training_epochs"] for r in recs])),
                 "kl_first10": float(np.mean([np.mean([s["kl"] for s in r["log"][:10]]) for r in recs])),
                 "kl_last10": float(np.mean([np.mean([s["kl"] for s in r["log"][-10:]]) for r in recs])),
                 "seconds_per_policy": float(np.mean([r["seconds"] for r in recs]))}
        if logs and "zero_variance" in logs[0]:
            entry.update({"zero_variance_share": float(np.mean([s["zero_variance"] for s in logs])),
                          "rivals_changed_share": float(np.mean([s["rivals_changed"] for s in logs])),
                          "advantage_sd_mean": float(np.mean([s["advantage_sd"] for s in logs if "advantage_sd" in s]))
                          if any("advantage_sd" in s for s in logs) else None,
                          "rivals_corr_mean": (float(np.mean([s["rivals_corr"] for s in logs if s.get("rivals_corr") is not None]))
                                               if any(s.get("rivals_corr") is not None for s in logs) else None),
                          "invalid": int(np.sum([s["invalid"] for s in logs])),
                          "duplicate_share": float(np.sum([s["duplicates"] for s in logs]) / max(1, 8 * len(logs))),
                          "entropy_first10": float(np.mean([np.mean([s["entropy"] for s in r["log"][:10]]) for r in recs])),
                          "entropy_last10": float(np.mean([np.mean([s["entropy"] for s in r["log"][-10:]]) for r in recs]))})
            # N2 and B7: per policy, the share of episodes whose instance-norm labels were swapped, and the last one's map.
            entry["per_policy"] = {}
            for r in recs:
                maps = {}
                for s in r["log"]:
                    maps[s["episode"]] = s["relabelling"]["instance_norm"]
                swapped = [m.get("False") == "True" for _, m in sorted(maps.items())]
                entry["per_policy"][str(int(r["job"]["seed"]) - 100)] = {
                    "episodes": len(swapped), "swapped_share": float(np.mean(swapped)) if swapped else None,
                    "last_episode_swapped": swapped[-1] if swapped else None}
        else:
            entry["repeat_rate"] = float(np.mean([s["repeat_rate"] for s in logs])) if logs else None
        out[method] = entry
    return out


def mechanism_predictions(reg: dict, dataset: str, mech: dict[str, Any], training: dict[str, Any]) -> dict[str, Any]:
    """B7 and addendum 1: instance-norm-on share of lookups, paired by seed, against qwen_prompted_v2."""
    src = reg["targets"][dataset]["source"]
    base = mech.get("qwen_prompted_v2")
    out: dict[str, Any] = {"target_prefers_revin_on": base["good_revin"] if base else None}
    if not base:
        return out
    by_seed = {r["seed"]: r["revin_on"] for r in base["per_seed"]}
    for method, expected_higher in ((f"grpo_league2_from_{src}", out["target_prefers_revin_on"]),
                                    (f"grpo_norelabel2_from_{src}", not out["target_prefers_revin_on"])):
        if method not in mech:
            continue
        pairs = [(r["revin_on"], by_seed[r["seed"]]) for r in mech[method]["per_seed"] if r["seed"] in by_seed]
        if len(pairs) < 2:
            continue
        a, b = [p[0] for p in pairs], [p[1] for p in pairs]
        interval = paired_bootstrap(a, b)
        out[f"{method} minus qwen_prompted_v2"] = {**interval, "predicted_sign": "+" if expected_higher else "-",
                                                    "as_predicted": bool(interval["mean_diff"] > 0) == bool(expected_higher)}
    league2 = f"grpo_league2_from_{src}"
    if league2 in mech and league2 in training and "per_policy" in training[league2]:
        rows = []
        source_prefers_on = not out["target_prefers_revin_on"]
        for r in mech[league2]["per_seed"]:
            policy = training[league2]["per_policy"].get(str(r["seed"]))
            if policy and r["first_group_revin_on"] is not None and policy["last_episode_swapped"] is not None:
                favoured_on = source_prefers_on != policy["last_episode_swapped"]
                rows.append({"seed": r["seed"], "first_group_revin_on": r["first_group_revin_on"],
                             "last_episode_favoured_revin_on": favoured_on})
        out["first_group_vs_last_episode"] = rows
    return out


def write_budget(reg: dict, dataset: str, runs: list[dict]) -> None:
    """The charges of every E4b run on this table, which gate G5 recounts from the ledger."""
    path = OUT / "search" / setting(reg, dataset) / "budget.json"
    path.write_text(json.dumps({"table_item": "E1", "dataset": dataset, "horizon": reg["targets"][dataset]["horizon"],
                                "budget_epochs": 100 * FULL_RUN_EPOCHS,
                                "runs": [{"method": r["method"], "seed": r["seed"], "spent": r["spent"], "charges": r["charges"]}
                                         for r in runs]}) + "\n")


def bridge(pick_rows: list[dict], old_rows: list[dict], table: Table) -> dict[str, Any]:
    """Descriptive: configs with fresh seeds on both backends, PICK_E4B minus PICK, in pooled seed-SD units; and the
    device names behind PICK_E4B (N9: one device type)."""
    devices = sorted({f"{r.get('device', '')} {r.get('gpu', '')}".strip() or "unknown" for r in pick_rows})
    new, old = fresh_means(pick_rows), fresh_means(old_rows)
    shared = sorted(set(new) & set(old))
    out: dict[str, Any] = {"configs": len(shared), "pick_e4b_devices": devices}
    if len(shared) >= 2:
        sigma = table.seed_sd()
        diff = np.array([new[c] - old[c] for c in shared]) / sigma
        boots = diff[np.random.default_rng(0).integers(0, len(diff), (4000, len(diff)))].mean(axis=1)
        out.update({"mean_sd": float(diff.mean()), "low": float(np.quantile(boots, 0.025)),
                    "high": float(np.quantile(boots, 0.975)), "pooled_seed_sd": sigma})
    return out


def collect(now: datetime | None = None, dataset_only: str | None = None) -> int:
    reg = registration()
    refuse_interim_look(reg, now, "collect", [dataset_only] if dataset_only else None)
    for dataset, target in reg["targets"].items():
        if dataset_only and dataset != dataset_only:
            continue
        horizon = target["horizon"]
        table = Table(ledger("E1", dataset, horizon))
        runs = load_dirs(reg, dataset)
        done = set(fresh_means(ledger(PICK_ITEM, dataset, horizon)))
        wanted = set()
        for method, arm in target["arms"].items():
            for seed, run in method_runs(runs[arm["dir"]], method).items():
                if seed in arm["seeds"]:
                    wanted |= set(picks_of(run, table))
        picks_dir = OUT / "picks"
        picks_dir.mkdir(parents=True, exist_ok=True)
        name = setting(reg, dataset)
        listed = set()
        for path in picks_dir.glob(f"{name}_ids_*.txt"):
            listed |= set(path.read_text().split())
        new = sorted(wanted - done - listed)
        if new:
            path = picks_dir / f"{name}_ids_{len(list(picks_dir.glob(f'{name}_ids_*.txt'))) + 1}.txt"
            path.write_text("\n".join(new) + "\n")
            print(f"{dataset}: {len(new)} picks to train in {path}")
        else:
            print(f"{dataset}: no new picks")
    return 0


def picks_without_fresh(reg: dict) -> list[str]:
    """Registered runs whose picks at 25 or 50 have no PICK_E4B seeds yet."""
    out = []
    for dataset, target in reg["targets"].items():
        table = Table(ledger("E1", dataset, target["horizon"]))
        fresh = fresh_means(ledger(PICK_ITEM, dataset, target["horizon"]))
        runs = load_dirs(reg, dataset)
        for method, arm in target["arms"].items():
            for seed, run in method_runs(runs[arm["dir"]], method).items():
                if seed in arm["seeds"] and endpoint(run, table, fresh) is None:
                    out.append(f"{dataset} {method} seed {seed}")
    return out


def analyze(now: datetime | None = None) -> int:
    reg = registration()
    refuse_interim_look(reg, now, "analyze")
    lacking = picks_without_fresh(reg)
    if lacking and (now or datetime.now(timezone.utc)) < e4b_registry.deadline(reg, "deadline_picks"):
        raise SystemExit(f"analyze refused: {len(lacking)} registered runs have picks without PICK_E4B seeds (first: "
                         f"{lacking[0]}); train them or wait until {reg['deadline_picks']}")
    result: dict[str, Any] = {"metric": METRIC, "pick_item": PICK_ITEM, "registration": "docs/e4b_registration.json",
                              "targets": {}, "descriptive": []}
    claims: list[dict] = []
    for dataset, target in reg["targets"].items():
        horizon = target["horizon"]
        table = Table(ledger("E1", dataset, horizon))
        space = Space(table.ids)
        runs = load_dirs(reg, dataset)
        pick_rows = ledger(PICK_ITEM, dataset, horizon)
        fresh = fresh_means(pick_rows)
        epochs = source_epochs(reg, dataset)
        e4b_runs = runs[f"results/e4b/search/{setting(reg, dataset)}"]
        # B1: every registered claim is emitted, also for a target without runs (then not run, p 1 in Holm).
        for entry in [c for c in reg["claims"] if c["dataset"] == dataset]:
            claims.append(comparison(reg, table, runs, fresh, entry, epochs, entry["family"]))
        entry_out: dict[str, Any] = {"status": "runs" if e4b_runs else "no E4b runs", "in_table": {}, "mechanism": {}}
        if e4b_runs:
            write_budget(reg, dataset, e4b_runs)
        for entry in [c for c in reg["descriptive"] if c["dataset"] == dataset]:
            result["descriptive"].append(comparison(reg, table, runs, fresh, entry, epochs, None))
        for claim in [c for c in claims if c["source"]["dataset"] == dataset and not c.get("not_run")]:
            # B6: random search against the same comparator on the same seeds, printed beside each test.
            random_entry = {"name": "", "dataset": dataset, "method": "random", "baseline": claim["source"]["baseline"],
                            "seeds": claim["source"]["seeds"]}
            if claim["source"]["baseline"] != "random" and claim["family"] == e4b_registry.PRIMARY:
                row = comparison(reg, table, runs, fresh, random_entry, epochs, None)
                claim["random_row"] = None if row.get("not_run") else {
                    "mean_diff": row["paired_interval"]["mean_diff"], "low": row["paired_interval"]["low"],
                    "high": row["paired_interval"]["high"], "p": row["p"], "pairs": len(row["seeds"])}
        sigma, fallback = table.seed_sd(), no_incumbent_value(table)
        for method, arm in target["arms"].items():
            chosen = [r for s, r in method_runs(runs[arm["dir"]], method).items() if s in arm["seeds"]]
            if not chosen:
                continue
            entry_out["in_table"][method] = {str(m): float(np.mean([run_metric(r, table, m, fallback, sigma) for r in chosen]))
                                             for m in (25, 50, "auc")}
            entry_out["in_table"][method]["seeds"] = len(chosen)
            described = mechanism(table, space, chosen)
            if described is None:
                entry_out.setdefault("mechanism_not_applicable", []).append(method)
            else:
                entry_out["mechanism"][method] = described
        entry_out["training"] = training_summary(reg, dataset)
        entry_out["k_e4b_2_onpolicy_stops"] = onpolicy_stops(reg, dataset)
        entry_out["picks_without_fresh_seeds"] = [x for x in lacking if x.startswith(f"{dataset} ")]
        entry_out["source_epochs"] = epochs
        entry_out["mechanism_predictions"] = mechanism_predictions(reg, dataset, entry_out["mechanism"], entry_out["training"])
        entry_out["pick_backend_bridge"] = bridge(pick_rows, ledger("PICK", dataset, horizon), table)
        result["targets"][dataset] = entry_out
    power_file = OUT / "power.json"
    scenarios = json.loads(power_file.read_text())["scenarios"] if power_file.exists() else {}
    for c in claims:
        if c.get("not_run"):
            continue
        dataset = c["source"]["dataset"]
        sigma = Table(ledger("E1", dataset, reg["targets"][dataset]["horizon"])).seed_sd()
        d = np.array(c["a_values"]) - np.array(c["b_values"])
        key = "primary_n20" if c["family"] == e4b_registry.PRIMARY else "attribution_n10"
        if key in scenarios and len(d) > 1:
            # N11: the difference this test detects with 80% power, from its own pair SD (pre-run simulation).
            c["detectable_sd_units"] = float(scenarios[key]["detectable_sd_diff"] * d.std(ddof=1) / sigma)
        if "none2" in c["source"]["baseline"]:
            # N17: league2 and none2 share the group part's scale; the rivals' wins still widen league2's advantages.
            training = result["targets"][dataset]["training"]
            c["advantage_sd_mean"] = {m: training.get(m, {}).get("advantage_sd_mean")
                                      for m in (c["source"]["method"], c["source"]["baseline"])}
    assign_wins(claims)
    result["claims"] = claims
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    CLAIMS.parent.mkdir(parents=True, exist_ok=True)
    CLAIMS.write_text(json.dumps({"claims": claims}, indent=1) + "\n")
    (OUT / "summary.md").write_text("\n".join(summary_lines(result)) + "\n")
    print("\n".join(summary_lines(result)))
    return 0


def summary_lines(result: dict[str, Any]) -> list[str]:
    lines = ["# E4b (docs/prereg_E4b.md; designed after E4's result was known)", "",
             f"Endpoint: mean over budgets 25 and 50 of the pick's validation MSE at fresh seeds 4001 and 4002 "
             f"({PICK_ITEM}); lower is better. Paired by search seed: sign-flip permutation p, bootstrap interval over "
             "seeds, Holm within each registered family; worst case with failed or missing seeds imputed against the arm "
             "under test. Beside each primary test, random search against the same comparator on the same seeds.",
             "", "| comparison | family | pairs | mean diff [95% interval] | p | Holm | win | Wilcoxon p | negative pairs | "
             "worst-case p | random vs same comparator |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in result["claims"]:
        if c.get("not_run"):
            lines.append(f"| {c['name']} | {c['family']} | {len(c['seeds'])} | not run ({c.get('reason', '')}) | 1 | no | no | | | | |")
            continue
        iv, rr = c["paired_interval"], c.get("random_row")
        random_cell = f"{rr['mean_diff']:+.4f} [{rr['low']:+.4f}, {rr['high']:+.4f}] p {rr['p']:.3g}" if rr else ""
        lines.append(f"| {c['name']} | {c['family']} | {len(c['seeds'])} | {iv['mean_diff']:+.4f} [{iv['low']:+.4f}, "
                     f"{iv['high']:+.4f}] | {c['p']:.4g} | {'reject' if c['rejected_after_holm'] else 'no'} | "
                     f"{'yes' if c['claims_win'] else 'no'} | {c['wilcoxon_p']:.3g} | {c['negative_pairs']} | "
                     f"{c['worst_case']['p']:.4g} | {random_cell} |")
    lines += ["", "Descriptive (no test):", "", "| comparison | pairs | mean diff [95% interval] | sign-flip p | negative pairs |",
              "|---|---|---|---|---|"]
    for c in result["descriptive"]:
        if c.get("not_run"):
            lines.append(f"| {c['name']} | {len(c['seeds'])} | not run | | |")
            continue
        iv = c["paired_interval"]
        lines.append(f"| {c['name']} | {len(c['seeds'])} | {iv['mean_diff']:+.4f} [{iv['low']:+.4f}, {iv['high']:+.4f}] | "
                     f"{c['p']:.3g} | {c['negative_pairs']} |")
    return lines


def signflip_mc(d: np.ndarray, rng: np.random.Generator, n_perm: int) -> float:
    observed = abs(d.mean())
    signs = rng.choice((1.0, -1.0), size=(n_perm, len(d)))
    return float(((np.abs(signs @ d) / len(d) >= observed - 1e-12).sum() + 1) / (n_perm + 1))


def simulated_power(n: int, alpha: float, effects: np.ndarray, sims: int, n_perm: int, seed: int) -> list[float]:
    """Power of the registered two-sided sign-flip test at level ``alpha`` with n normal paired differences of SD 1."""
    rng = np.random.default_rng(seed)
    return [float(np.mean([signflip_mc(rng.normal(e, 1.0, n), rng, n_perm) <= alpha for _ in range(sims)])) for e in effects]


def detectable(effects: np.ndarray, power: list[float], target: float = 0.8) -> float:
    """The smallest effect (in paired-difference SDs) whose simulated power reaches ``target``, by linear interpolation."""
    for i in range(1, len(effects)):
        if power[i] >= target > power[i - 1]:
            return float(effects[i - 1] + (target - power[i - 1]) * (effects[i] - effects[i - 1]) / (power[i] - power[i - 1]))
    return float("nan")


def power() -> int:
    """Before any E4b run (B6): the registered test's power, simulated, with paired SDs from existing picks (PICK).

    Primary family: 20 pairs at the first Holm level 0.05/8; attribution family: 10 pairs at 0.05/6. Paired SDs: E3's
    random, RE and TPE on all 30 seeds, and E4's league deployments against prompted Qwen, RE and TPE on seeds 0-9.
    Also the observed paired differences among random search, RE and TPE on this endpoint.
    """
    effects = np.round(np.arange(0.2, 2.61, 0.1), 2)
    scenarios = {"primary_n20": (20, 0.05 / 8), "attribution_n10": (10, 0.05 / 6)}
    out: dict[str, Any] = {"pick_item": "PICK", "sims": 1000, "sign_flips": 4000, "effects_in_sd_diff": effects.tolist(),
                           "scenarios": {}}
    for name, (n, alpha) in scenarios.items():
        curve = simulated_power(n, alpha, effects, 1000, 4000, seed=n)
        out["scenarios"][name] = {"n": n, "alpha": alpha, "power": curve, "detectable_sd_diff": detectable(effects, curve)}
    reg = registration()
    for dataset, target in reg["targets"].items():
        horizon, src = target["horizon"], target["source"]
        table = Table(ledger("E1", dataset, horizon))
        sigma = table.seed_sd()
        fresh = fresh_means(ledger("PICK", dataset, horizon))
        e3 = load_runs_tree(ROOT / "results" / "search" / "E3" / setting(reg, dataset))
        e4 = load_runs_tree(ROOT / "results" / "search" / "E4" / setting(reg, dataset))
        entry: dict[str, Any] = {"pooled_seed_sd": sigma, "pairs": {}}
        for a, b, runs_a, runs_b, seeds in (("random", "re", e3, e3, range(30)), ("random", "tpe", e3, e3, range(30)),
                                            ("re", "tpe", e3, e3, range(30)),
                                            (f"grpo_league_from_{src}", "qwen_prompted", e4, e3, range(10)),
                                            (f"grpo_league_from_{src}", "re", e4, e3, range(10)),
                                            (f"grpo_league_from_{src}", "tpe", e4, e3, range(10))):
            x, y, common = paired_from_fresh(table, runs_a, runs_b, fresh, a, b, seeds)
            d = np.array(x) - np.array(y)
            sd = float(d.std(ddof=1))
            entry["pairs"][f"{a} - {b}"] = {
                "n": len(common), "mean_diff": float(d.mean()), "mean_diff_sd_units": float(d.mean() / sigma),
                "sd_diff": sd, "sd_diff_sd_units": sd / sigma,
                "detectable_primary_n20_sd_units": out["scenarios"]["primary_n20"]["detectable_sd_diff"] * sd / sigma,
                "detectable_attribution_n10_sd_units": out["scenarios"]["attribution_n10"]["detectable_sd_diff"] * sd / sigma}
        observed = [abs(v["mean_diff_sd_units"]) for k, v in entry["pairs"].items() if not k.startswith("grpo")]
        smallest = min(v["detectable_primary_n20_sd_units"] for k, v in entry["pairs"].items() if not k.startswith("grpo"))
        entry["largest_observed_gap_random_re_tpe_sd_units"] = float(max(observed))
        entry["smallest_detectable_primary_sd_units"] = float(smallest)
        # D8: the most fresh-seed trainings E4b can need here: the distinct picks of the registered runs that exist,
        # plus two per registered E4b run (each of its picks at 25 and 50 may be new), times the two fresh seeds.
        existing = set()
        for method, arm in target["arms"].items():
            if arm["e4b"]:
                continue
            for seed, run in method_runs(load_runs_tree(ROOT / arm["dir"]), method).items():
                if seed in arm["seeds"]:
                    existing |= set(picks_of(run, table))
        new_runs = sum(len(arm["seeds"]) for arm in target["arms"].values() if arm["e4b"])
        seconds = [float(r["train_seconds"]) for r in ledger("PICK", dataset, horizon) if r.get("train_seconds")]
        entry["picks_bound"] = {"existing_distinct": len(existing), "new_runs": new_runs,
                                "configs_at_most": len(existing) + 2 * new_runs,
                                "trainings_at_most": 2 * (len(existing) + 2 * new_runs),
                                "pick_train_seconds_median": float(np.median(seconds)) if seconds else None,
                                "pick_train_seconds_p90": float(np.quantile(seconds, 0.9)) if seconds else None}
        out[dataset] = entry
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "power.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "effects_in_sd_diff"}, indent=1, sort_keys=True)[:4000])
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("collect", "analyze", "power"))
    parser.add_argument("--dataset", choices=("ILI", "ETTh1"), help="collect: one target, once its runs are done")
    args = parser.parse_args()
    if args.command == "collect":
        return collect(dataset_only=args.dataset)
    if args.command == "power":
        return power()
    return analyze()


if __name__ == "__main__":
    raise SystemExit(main())
