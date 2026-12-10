"""RQ2-LCB (A41): E5's matched-set design on LCBench's 35 tasks, once, at zero GPU.

Per task (leaguetst.lcbench): the label by results/rq2lcb/alignment.json's branch; eligible ids (finite lw validation
and training cross-entropy at epochs 1 to 50 and a finite label; fewer than 1,000 refuses the task); the referee by
E2's recipe (k chosen on 150 configs, trees fitted on the next 300 of default_rng(150)'s permutation); the pool
(eligible minus the 300); the baselines (epoch-k, config-only model, signed parameter count); s_t, the pooled seed SD
of the three budget-50 seeds; and the share of eligible ids whose lw epoch-50 value equals one of their 3seed values
within 1e-9 (reported, selects nothing).

Sets per task: regularised evolution and TPE, search seeds 0 to 9 each, at 100 distinct lookups in the unit cube
with the nearest-eligible snap (leaguetst.lcbench.search). A run's set is its distinct looked-up configs minus the
300 training configs; a run with fewer than five is skipped before it touches the draw generator. Per scored run:
200 quality-matched sets (E5's matched_set on the pool sorted by label; no instance_norm groups) and then 200 plain
random sets of the same size from the pool minus the set, from one numpy.random.default_rng(0) per task consumed in
the order RE seeds 0 to 9, TPE seeds 0 to 9 (E5's stream order).

Metrics per set: Kendall tau-b of the referee's prediction against the label (tau_true) and against lw's epoch-50
value (tau_final); top-2 regret in s_t units with A24 addendum 4's exact random-pair regret R and the excess; label SD
(ddof 1), the share of pairs closer than s_t and tau over the pairs at least s_t apart; tau against the label of
epoch-k, of the config-only model and of the signed parameter count; referee minus epoch-k.

Statistics, unit = task (leaguetst.lcbench.stats): per task and method, the mean over scored runs of each metric on
the search-like sets and of search-like minus the mean of its matched and of its plain draws (a method with fewer than
five scored runs has no task value, counted). For tau_true, T1 RE minus matched, T2 TPE minus matched, T3 RE minus
plain, T4 TPE minus plain: exact two-sided Wilcoxon signed-rank (zeros dropped and counted), Holm at 0.05, the
Hodges-Lehmann estimate and its distribution-free 95% interval (the test readings); beside each, a paired percentile
bootstrap over tasks of the mean difference (4,000 resamples, seed 0) that no reading uses. Matched non-inferiority:
the lower end of the 97.5% Hodges-Lehmann interval of search-like minus matched lies above -0.05. Readings: A41's
fixed rule per method (RE reads T3 and T1, TPE reads T4 and T2); every bullet whose condition holds is recorded, and
one is selected by the precedence of A41 note 1 (a Holm rejection of the matched test first, then a rejection of
the plain test, then "no plain rejection"). The narrowness word (A41 note 1, D2) is decided by the uncorrected
distribution-free 95% Hodges-Lehmann interval of the per-task log ratio of label SD, search-like over plain: "narrower
than" below 0, "wider than" above 0, otherwise "not shown to be narrower than"; never by the point estimate. The
sentence texts are A41 note 1's (scripts/report.py rq2lcb_sentences).

Refusals (printed with reasons; nothing relaxed, no task replaced): an input or derived file failing its SHA-256
check, a test field in the derived arrays, an alignment record that does not match, uncommitted changes in the code,
config, exposure record or alignment.json (one run at a clean commit), or, on any scored task, a non-positive epoch-50
validation cross-entropy, a non-positive one at epochs 1 to 3 or a constant cube coordinate (A41 note 1) stops the
script before it writes anything; a task with fewer than 1,000 eligible ids is refused; a method with fewer than
refusals.min_scored_runs (5) scored runs on a task has no value there.

Prior exposure (A41, Stated now): read from the committed configs/rq2lcb_exposure.json, never from the command line;
"seen" puts "registered after LCBench summary values were seen" on every sentence.

Outputs (written once, together, at the end): results/rq2lcb/per_task.json and results/rq2lcb/summary.json, with the
git hash, input digests, package versions, k per task and every refusal. Per-set metrics only: no curve, config
value, config id or test field (each search-like set is recorded as the SHA-256 of its sorted ids, as the draws are).

Example (detached, CLAUDE.md "Long jobs"):
    nohup python scripts/rq2lcb.py --workers 4 --status /tmp/rq2lcb.status > rq2lcb.log 2>&1 &
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from e5_readability import pair_spread, random_pair_regret  # noqa: E402
from leaguetst.lcbench import referee as referee_mod  # noqa: E402
from leaguetst.lcbench import stats  # noqa: E402
from leaguetst.lcbench.schema import (CONFIG_PATH, StopRun, check_inputs, load_config, manifest_tasks,  # noqa: E402
                                      require_clean, sha256_file)
from leaguetst.lcbench.search import method_for, run_search  # noqa: E402
from leaguetst.lcbench.table import (coincidence_share, eligible, label, load_task, preflight, seed_sd,  # noqa: E402
                                     space_for)
from leaguetst.utils.githash import checked_git_hash  # noqa: E402

METHODS = ("regularized_evolution", "tpe")
KINDS = ("matched", "plain")
METRICS = ("tau_true", "tau_final", "top2_regret_sd", "random_pair_regret_sd", "excess_sd", "label_sd",
           "near_tie_share", "tau_separated", "tau_epoch_k", "tau_config_only", "tau_param_count",
           "referee_minus_epoch_k")
EXPOSURE_PATH = ROOT / "configs" / "rq2lcb_exposure.json"
DIRTY_PATHS = ("scripts/rq2lcb.py", "scripts/e5_readability.py", "leaguetst/lcbench", "leaguetst/search/replay.py",
               "configs/rq2lcb.json", "configs/rq2lcb_exposure.json", "results/rq2lcb/alignment.json")


def tau(x, y) -> float:
    return float(kendalltau(x, y)[0])


class TaskContext:
    """What every set of one task is scored with: the referee, its baselines, the label and the matching order."""

    def __init__(self, data, lab: np.ndarray, ref: referee_mod.Referee, s_t: float, nearest: int):
        row = {int(c): i for i, c in enumerate(data.ids)}
        self.label = {c: float(lab[row[c]]) for c in ref.pool}
        self.final = {c: float(data.final[row[c]]) for c in ref.pool}
        self.ref, self.s_t, self.nearest = ref, s_t, nearest
        self.pool = list(ref.pool)  # ascending integer ids
        # E5's matched_set with one group (no instance_norm on LCBench): the pool sorted by label, ties by id.
        self.members = sorted(self.pool, key=self.label.get)
        self.pos = {c: i for i, c in enumerate(self.members)}

    def matched_set(self, proposed: list[int], rng: np.random.Generator) -> list[int]:
        """scripts/e5_referee.py's matched_set, line for line, with one group."""
        members, nearest = self.members, self.nearest
        taken, pick = set(proposed), set()
        for c in proposed:
            i = self.pos[c]
            near = [x for x in members[max(0, i - 3 * nearest): i + 3 * nearest + 1] if x not in taken and x not in pick]
            if not near:  # every neighbour is taken: widen to the whole group
                near = [x for x in members if x not in taken and x not in pick]
            near.sort(key=lambda x: abs(self.pos[x] - i))
            pick.add(near[int(rng.integers(min(nearest, len(near))))])
        return sorted(pick)

    def plain_set(self, others: list[int], size: int, rng: np.random.Generator) -> list[int]:
        """e5_referee.py's plain draw: sorted(rng.choice(others, size, replace=False))."""
        return sorted(int(x) for x in rng.choice(others, size, replace=False))

    def metrics(self, ids: list[int]) -> dict[str, float]:
        r, s = self.ref, self.s_t
        pred = [r.predicted[c] for c in ids]
        lab = [self.label[c] for c in ids]
        top2 = sorted(ids, key=r.predicted.get)[:2]
        regret = (min(self.label[c] for c in top2) - min(lab)) / s
        pair_r = random_pair_regret(lab, s)
        near, separated = pair_spread(pred, lab, s)
        out = {"tau_true": tau(pred, lab), "tau_final": tau(pred, [self.final[c] for c in ids]),
               "top2_regret_sd": float(regret), "random_pair_regret_sd": pair_r, "excess_sd": float(regret - pair_r),
               "label_sd": float(np.std(lab, ddof=1)), "near_tie_share": near, "tau_separated": separated,
               "tau_epoch_k": tau([r.epoch_k[c] for c in ids], lab),
               "tau_config_only": tau([r.config_only[c] for c in ids], lab),
               "tau_param_count": tau([r.param_score[c] for c in ids], lab)}
        out["referee_minus_epoch_k"] = out["tau_true"] - out["tau_epoch_k"]
        return out


def draws_digest(sets: list[list[int]]) -> str:
    return hashlib.sha256(json.dumps(sets, separators=(",", ":")).encode()).hexdigest()


def score_runs(ctx: TaskContext, runs: list[tuple[str, int, list[int]]], train: set[int], cfg: dict) -> dict:
    """E5's per-run loop on one task: one default_rng(0), runs in the given order, matched then plain per run."""
    c = cfg["comparison_sets"]
    rng = np.random.default_rng(0)
    out: dict[str, dict] = {m: {"runs": [], "skipped": []} for m in METHODS}
    for method, seed, looked in runs:
        proposed = sorted(x for x in set(looked) if x not in train)
        if len(proposed) < cfg["search"]["min_set_size"]:
            out[method]["skipped"].append({"seed": seed, "n": len(proposed)})
            continue
        taken = set(proposed)
        others = [x for x in ctx.pool if x not in taken]
        matched = [ctx.matched_set(proposed, rng) for _ in range(c["n_matched"])]
        plain = [ctx.plain_set(others, len(proposed), rng) for _ in range(c["n_plain"])]
        entry = {"seed": seed, "n": len(proposed), "looked_up": len(looked), "set_ids_sha256": draws_digest([proposed]),
                 "search": ctx.metrics(proposed),
                 "matched_draws_sha256": draws_digest(matched), "plain_draws_sha256": draws_digest(plain)}
        for kind, sets in zip(KINDS, (matched, plain)):
            per_set = [ctx.metrics(x) for x in sets]
            entry[kind] = {m: float(np.mean([v[m] for v in per_set])) for m in METRICS}
        out[method]["runs"].append(entry)
    return out


def task_values(block: dict, min_runs: int) -> dict | None:
    """Per method on one task: the mean over scored runs of each metric on the search-like sets and of search-like
    minus matched and minus plain; None (missing, counted) with fewer than ``min_runs`` scored runs."""
    runs = block["runs"]
    if len(runs) < min_runs:
        return None
    out = {"runs": len(runs), "search": {}, "diff": {k: {} for k in KINDS}, "comparison": {k: {} for k in KINDS}}
    for m in METRICS:
        own = np.array([r["search"][m] for r in runs])
        out["search"][m] = float(np.mean(own))
        for kind in KINDS:
            other = np.array([r[kind][m] for r in runs])
            out["comparison"][kind][m] = float(np.mean(other))
            out["diff"][kind][m] = float(np.mean(own - other))
    return out


def analyse_task(task: str, path: str, branch: str, cfg: dict) -> dict[str, Any]:
    """Everything of one task; deterministic, so tasks can run in any order or process."""
    t0 = time.time()
    data = load_task(Path(path), task)
    lab = label(data, branch)
    elig = eligible(data, lab)
    record: dict[str, Any] = {"task": task, "n_ids": int(len(data.ids)), "n_eligible": int(len(elig))}
    if len(elig) < cfg["eligibility"]["min_eligible_ids"]:
        record["refused"] = (f"{len(elig)} eligible ids, fewer than the registered "
                             f"{cfg['eligibility']['min_eligible_ids']}")
        return record
    preflight(data, elig, cfg)  # before the referee and any search: a stop here writes nothing (dated note, R7)
    s_t = seed_sd(data)
    ref = referee_mod.build(data, elig, cfg)
    space = space_for(data, elig, cfg)
    row = {int(c): i for i, c in enumerate(data.ids)}
    values = {int(c): float(data.final[row[int(c)]]) for c in elig}
    s = cfg["search"]
    runs = []
    for method in METHODS:
        for seed in s["search_seeds"]:
            runs.append((method, seed, run_search(method_for(method, cfg), space, values, s["budget_lookups"], seed)))
    ctx = TaskContext(data, lab, ref, s_t, cfg["comparison_sets"]["matched_nearest"])
    scored = score_runs(ctx, runs, set(ref.train_ids), cfg)
    record.update({
        "seed_sd": s_t,
        "lw_3seed_coincidence_share": coincidence_share(data, elig, cfg["metrics"]["lw_3seed_coincidence_tol"]),
        "k": ref.k, "k_taus": {str(k): v for k, v in ref.k_taus.items()},
        "n_pool": len(ref.pool), "param_count_sign": ref.param_sign, "param_count_tau_train": ref.param_tau_train,
        "train_ids_sha256": draws_digest([sorted(ref.train_ids)]),
        "methods": {}, "seconds": round(time.time() - t0, 1)})
    for method in METHODS:
        # "fewer than five scored runs": configs/rq2lcb.json refusals.min_scored_runs (A41 note 1), not min_set_size
        min_runs = cfg["refusals"]["min_scored_runs"]
        values_m = task_values(scored[method], min_runs)
        record["methods"][method] = {"runs": scored[method]["runs"], "skipped_runs": scored[method]["skipped"],
                                     "value": values_m,
                                     "missing": None if values_m else
                                     f"{len(scored[method]['runs'])} scored runs, fewer than {min_runs}"}
    return record


def direction(test: dict) -> int:
    """Sign of a test's shift: the Hodges-Lehmann estimate's, or T+ against its null mean when that is 0."""
    if test["hl95"]["estimate"] != 0:
        return 1 if test["hl95"]["estimate"] > 0 else -1
    n = test["wilcoxon"]["n_nonzero"]
    return int(np.sign(test["wilcoxon"]["t_plus"] - n * (n + 1) / 4))


def summarise(per_task: dict[str, dict], cfg: dict) -> dict[str, Any]:
    st = cfg["statistics"]
    scored = {t: r for t, r in per_task.items() if "refused" not in r}

    def diffs(method: str, kind: str, metric: str) -> tuple[list[float], list[str]]:
        """Finite per-task differences and the tasks whose value is not finite (counted, never silently dropped)."""
        vals, non_finite = [], []
        for t, r in scored.items():
            v = r["methods"][method]["value"]
            if v is None:
                continue
            if math.isfinite(v["diff"][kind][metric]):
                vals.append(v["diff"][kind][metric])
            else:
                non_finite.append(t)
        return vals, non_finite

    family = {"T1": ("regularized_evolution", "matched"), "T2": ("tpe", "matched"),
              "T3": ("regularized_evolution", "plain"), "T4": ("tpe", "plain")}
    tests = {}
    for name, (method, kind) in family.items():
        d, non_finite = diffs(method, kind, "tau_true")
        boot = st["task_bootstrap"]
        tests[name] = {"method": method, "comparison": kind, "metric": "tau_true", "n_tasks": len(d),
                       "non_finite_tasks": non_finite,
                       "wilcoxon": stats.wilcoxon_exact(d), "hl95": stats.hodges_lehmann(d, 0.95),
                       "bootstrap_mean": stats.bootstrap_mean(d, boot["n_resamples"], boot["seed"], boot["level"]),
                       "bootstrap_use": boot["use"]}
    adjusted = stats.holm({k: v["wilcoxon"]["p"] for k, v in tests.items()}, st["holm_alpha"])
    for name, test in tests.items():
        test.update(adjusted[name])
        test["direction"] = direction(test) if test["n_tasks"] else 0
    non_inferiority = {}
    for method in METHODS:
        d, _ = diffs(method, "matched", "tau_true")
        hl = stats.hodges_lehmann(d, st["non_inferiority_level"])
        non_inferiority[method] = {"hl": hl, "margin": st["non_inferiority_margin"],
                                   "shown": bool(len(d) and stats.non_inferior(hl, st["non_inferiority_margin"]))}
    descriptive = {}
    for method in METHODS:
        descriptive[method] = {}
        for metric in METRICS:
            entry = {}
            own = [r["methods"][method]["value"]["search"][metric] for r in scored.values()
                   if r["methods"][method]["value"] is not None]
            own = [x for x in own if math.isfinite(x)]
            entry["search_quantiles"] = quantiles(own)
            for kind in KINDS:
                d, _ = diffs(method, kind, metric)
                entry[kind] = {"hl95": stats.hodges_lehmann(d, 0.95), "quantiles": quantiles(d),
                               "n_below_zero": int(sum(x < 0 for x in d))}
            descriptive[method][metric] = entry
    spread = {method: spread_reading(scored, method) for method in METHODS}
    readings = {method: reading(method, tests, non_inferiority, descriptive, spread[method]) for method in METHODS}
    n_tasks = {m: sum(1 for r in scored.values() if r["methods"][m]["value"] is not None) for m in METHODS}
    return {"tests": tests, "non_inferiority": non_inferiority, "descriptive": descriptive, "spread": spread,
            "readings": readings, "n_tasks_with_value": n_tasks,
            "power_planning": {"n": len(scored), "detectable_sd_at_0_05": stats.detectable_sd(len(scored), 0.05),
                               "detectable_sd_at_0_0125": stats.detectable_sd(len(scored), 0.0125),
                               "note": "planning arithmetic (normal approximation, efficiency 0.955), not a result"}}


def quantiles(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    q = np.percentile(values, [0, 25, 50, 75, 100])
    return {"n": len(values), "min": float(q[0]), "q1": float(q[1]), "median": float(q[2]), "q3": float(q[3]),
            "max": float(q[4]), "mean": float(np.mean(values))}


def spread_reading(scored: dict[str, dict], method: str) -> dict[str, Any]:
    """The narrowness word (A41 note 1, R3 with the critic's D2). Per task, the ratio of the search-like sets' label SD
    to the plain sets' (each the per-task mean over runs). The word is "narrower than" when the distribution-free 95%
    Hodges-Lehmann interval of the per-task log ratios lies below 0, "wider than" when it lies above 0, otherwise "not
    shown to be narrower than"; the interval is uncorrected and descriptive (no p, no Holm). The median ratio is printed
    beside it, as A41 registers, and chooses nothing."""
    ratios = []
    for r in scored.values():
        v = r["methods"][method]["value"]
        if v is not None:
            own, plain = v["search"]["label_sd"], v["comparison"]["plain"]["label_sd"]
            if math.isfinite(own) and math.isfinite(plain) and own > 0 and plain > 0:
                ratios.append(own / plain)
    hl = stats.hodges_lehmann(np.log(ratios), 0.95)
    if ratios and hl["high"] < 0:
        word = "narrower than"
    elif ratios and hl["low"] > 0:
        word = "wider than"
    else:
        word = "not shown to be narrower than"
    return {"n_tasks": len(ratios), "median_label_sd_ratio": float(np.median(ratios)) if ratios else float("nan"),
            "log_ratio_hl95": hl, "ratio_interval": [math.exp(hl["low"]), math.exp(hl["high"])] if ratios else None,
            "word": word, "narrower": word == "narrower than",
            "rule": ("A41 note 1 (D2): 'narrower than' when the uncorrected 95% Hodges-Lehmann interval of the per-task "
                     "log label-SD ratio lies below 0, 'wider than' when it lies above 0, otherwise 'not shown to be "
                     "narrower than'")}


def select_reading(holding: list[str], plain: str, matched: str, tests: dict) -> str:
    """One reading per method (dated note, verifier R2): a Holm rejection of the matched test first (it asks the
    narrower question, beyond range restriction), then a rejection of the plain test, then "no plain rejection".
    Every holding bullet stays in summary.json; A41's first May-write sentence reports both tests and
    non-inferiority whichever reading is selected."""
    q, p = tests[matched], tests[plain]
    if q["reject"]:
        choice = "matched_drop" if q["direction"] < 0 else f"rejection_search_higher_{matched}"
    elif p["reject"] and p["direction"] < 0:
        choice = ("plain_drop_with_matched_non_inferiority" if "plain_drop_with_matched_non_inferiority" in holding
                  else "plain_drop_unresolved")
    elif p["reject"]:
        choice = f"rejection_search_higher_{plain}"
    else:
        choice = "no_plain_rejection"
    assert choice in holding, (choice, holding)
    return choice


def reading(method: str, tests: dict, non_inferiority: dict, descriptive: dict,
            spread: dict | None = None) -> dict[str, Any]:
    """A41's reading rule (fixed before any value), applied per method: RE reads T3 and T1, TPE reads T4 and T2.
    Every bullet whose condition holds is recorded in the registration's order; one is selected (select_reading)."""
    plain, matched = ("T3", "T1") if method == "regularized_evolution" else ("T4", "T2")
    p, q = tests[plain], tests[matched]
    plain_drop = p["reject"] and p["direction"] < 0
    matched_drop = q["reject"] and q["direction"] < 0
    ni = non_inferiority[method]["shown"]
    epochk = descriptive[method]["tau_epoch_k"]["matched"]["hl95"]
    bullets = []
    if plain_drop and ni:
        bullets.append("plain_drop_with_matched_non_inferiority")
    if plain_drop and not ni and not q["reject"]:
        bullets.append("plain_drop_unresolved")
    if matched_drop:
        bullets.append("matched_drop")
    if not p["reject"]:
        bullets.append("no_plain_rejection")
    for name, test in ((plain, p), (matched, q)):
        if test["reject"] and not test["direction"] < 0:
            bullets.append(f"rejection_search_higher_{name}")
    return {"plain_test": plain, "matched_test": matched, "plain_drop": plain_drop, "matched_drop": matched_drop,
            "non_inferiority_shown": ni,
            "epoch_k_matched_interval_below_zero": bool(epochk["n"] and epochk["high"] < 0),
            "holding": bullets, "selected": select_reading(bullets, plain, matched, tests),
            # A41 note 1, D1: a selected matched drop that is also non-inferior carries the within-margin clause
            "matched_drop_within_margin": bool(matched_drop and ni),
            # A41 note 1, D2: "consistent with range restriction" only when the narrowness word is "narrower than"
            "range_restriction_form": bool(spread is not None and spread["word"] == "narrower than")}


def check_derived(cfg: dict, inputs: dict, alignment_path: Path, tasks: list[str]) -> tuple[dict, dict]:
    derived = Path(cfg["inputs"]["derived_root"])
    manifest_path = Path(cfg["inputs"]["derived_manifest"])
    if not manifest_path.exists():
        raise StopRun(f"{manifest_path} is missing: run scripts/rq2lcb_convert.py first")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("task_order") != tasks:
        raise StopRun("the derived MANIFEST's task order differs from configs/rq2lcb.json")
    for which in ("lw", "three_seed"):
        if manifest["inputs"][which]["sha256"] != inputs[which]["sha256"]:
            raise StopRun(f"the derived MANIFEST's {which} digest differs from the input's")
    if manifest["alignment"]["sha256"] != sha256_file(alignment_path):
        raise StopRun("the derived MANIFEST was converted from another alignment.json")
    alignment = json.loads(alignment_path.read_text())
    if manifest["alignment"]["branch"] != alignment["branch"]:
        raise StopRun("the derived MANIFEST's branch differs from alignment.json's")
    files = {}
    for name, entry in manifest["files"].items():
        path = derived / name
        if sha256_file(path) != entry["sha256"]:
            raise StopRun(f"{path} fails its SHA-256 check")
        files[entry["task"]] = {"path": str(path), "sha256": entry["sha256"]}
    missing = [t for t in tasks if t not in files]
    if missing:
        raise StopRun(f"derived files missing for {missing}")
    for t in tasks:
        load_task(Path(files[t]["path"]), t)  # shape, order and the test-field check, before any value is used
    return manifest, files


def read_exposure(path: Path) -> dict[str, str]:
    """A41's prior-exposure state from the committed record (verifier R8), never from the command line."""
    if not path.exists():
        raise StopRun(f"{path} is missing: commit the prior-exposure record first")
    record = json.loads(path.read_text())
    if record.get("prior_exposure") not in ("seen", "not_seen") or not str(record.get("source", "")).strip():
        raise StopRun(f"{path} must hold prior_exposure 'seen' or 'not_seen' and a non-empty source")
    return {"prior_exposure": record["prior_exposure"], "source": record["source"], "path": shown(path),
            "sha256": sha256_file(path)}


def package_versions() -> dict[str, str]:
    """TPE's proposals and the tree fits depend on these."""
    import optuna
    import scipy
    import sklearn

    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__, "optuna": optuna.__version__}


def shown(path: Path) -> str:
    """A path relative to the repository when it is inside it."""
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=1, help="processes over tasks (results do not depend on it)")
    parser.add_argument("--status", default="", help="a status file rewritten after each task (outside results/)")
    args = parser.parse_args(argv)
    cfg = load_config()
    out_dir = ROOT / Path(cfg["outputs"]["per_task"]).parent
    per_task_path, summary_path = ROOT / cfg["outputs"]["per_task"], ROOT / cfg["outputs"]["summary"]
    for path in (per_task_path, summary_path):
        if path.exists():
            raise StopRun(f"{path} exists; RQ2-LCB runs once")
    git_hash = checked_git_hash(ROOT, DIRTY_PATHS)
    require_clean(git_hash, DIRTY_PATHS)
    exposure = read_exposure(EXPOSURE_PATH)
    tasks = manifest_tasks(cfg)
    inputs = check_inputs(cfg)
    alignment_path = ROOT / cfg["outputs"]["alignment"]
    if not alignment_path.exists():
        raise StopRun(f"{alignment_path} is missing")
    alignment = json.loads(alignment_path.read_text())
    if alignment.get("task_order") != tasks:
        raise StopRun("alignment.json's task order differs from configs/rq2lcb.json")
    _, files = check_derived(cfg, inputs, alignment_path, tasks)
    branch = alignment["branch"]

    def status(text: str) -> None:
        print(text, flush=True)
        if args.status:
            Path(args.status).write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")

    status(f"start: {len(tasks)} tasks, branch {branch}, workers {args.workers}")
    per_task: dict[str, dict] = {}
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as pool:
            futures = {t: pool.submit(analyse_task, t, files[t]["path"], branch, cfg) for t in tasks}
            try:
                for i, t in enumerate(tasks, 1):
                    per_task[t] = futures[t].result()
                    status(f"task {i}/{len(tasks)} done: {t}")
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)  # a stop in one task ends the run without the rest
                raise
    else:
        for i, t in enumerate(tasks, 1):
            per_task[t] = analyse_task(t, files[t]["path"], branch, cfg)
            status(f"task {i}/{len(tasks)} done: {t}")
    refusals = {t: r["refused"] for t, r in per_task.items() if "refused" in r}
    missing = {f"{t}/{m}": r["methods"][m]["missing"] for t, r in per_task.items() if "refused" not in r
               for m in METHODS if r["methods"][m]["missing"]}
    for t, reason in refusals.items():
        print(f"REFUSED task {t}: {reason}")
    for key, reason in missing.items():
        print(f"MISSING value {key}: {reason}")
    head = {"kind": "leaguetst_rq2lcb", "amendment": "A41 (RQ2-LCB), docs/PLAN.md", "git_hash": git_hash,
            "config": {"path": str(CONFIG_PATH.relative_to(ROOT)), "sha256": sha256_file(CONFIG_PATH)},
            "inputs": inputs, "alignment": {"path": shown(alignment_path),
                                            "sha256": sha256_file(alignment_path), "branch": branch,
                                            "label": alignment["label"]},
            "derived": {"manifest": cfg["inputs"]["derived_manifest"],
                        "manifest_sha256": sha256_file(Path(cfg["inputs"]["derived_manifest"])),
                        "files": {t: files[t]["sha256"] for t in tasks}},
            "prior_exposure": exposure["prior_exposure"], "prior_exposure_record": exposure,
            "versions": package_versions(), "task_order": tasks}
    summary = dict(head)
    summary.update({"n_tasks": len(tasks), "n_scored": len(tasks) - len(refusals), "refusals": refusals,
                    "missing_method_values": missing,
                    "k": {t: r.get("k") for t, r in per_task.items()},
                    "seed_sd": {t: r.get("seed_sd") for t, r in per_task.items()},
                    "lw_3seed_coincidence_share": {t: r.get("lw_3seed_coincidence_share") for t, r in per_task.items()},
                    "n_eligible": {t: r["n_eligible"] for t, r in per_task.items()}})
    summary.update(summarise(per_task, cfg))
    out_dir.mkdir(parents=True, exist_ok=True)
    for path, payload in ((per_task_path, dict(head, tasks=per_task)), (summary_path, summary)):
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    for path in (per_task_path, summary_path):
        path.with_suffix(".json.tmp").rename(path)
    status(f"done: wrote {shown(per_task_path)} and {shown(summary_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
