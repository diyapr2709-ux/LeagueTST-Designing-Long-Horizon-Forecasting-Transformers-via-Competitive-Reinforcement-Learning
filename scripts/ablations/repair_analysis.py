"""Analysis of the repaired-GRPO pilot on the Mac (AB3 addenda 5 and 6, 2026-11-28; exploratory). CPU.

Committed before any output of the pilot (item ABL_G_repair_mps) was read; tested on synthetic records only.
Descriptive only: no test and no p value. Wording: "exploratory; motivates a registered A31 arm". Nothing here is
compared with the RTX arms (ABL_*_local) or with the baselines, and nothing is pooled with them.

Arms (addendum 5), each 10 policies (training seeds 100 to 109) x 3 ILI searches (deployment seeds p, p + 10, p + 20):

* R0: AB3's saved 30-step adapters deployed with the RevIN-on decoding trie, no training. An oracle diagnostic
  (addendum 6): the restriction uses knowledge of the ILI table, so its RevIN-off share is 0 by construction.
* R1: centered advantage (no std division, Dr. GRPO) and no update on tied groups (DAPO), 30 steps.
* R2: R1 with the exact forward KL, 30 steps.

References, same Mac: AB3's 30-step arm (grpo_league_from_ETTh1_steps30_mps, the same training seeds, one search
per policy with deployment seed p), the untrained ABL_P_ref_mps (seeds 0 to 29) and, for R0 only, RevIN-on random
search (scripts/ablations/revin_on_reference.py, seeds 0 to 29, addendum 6).

Per arm: ILI held-out AUC (common.by_seed) over the 30 searches and over the 10 policies (a policy's mean over its
searches; the policy is the unit for anything trained), the RevIN-off share of ILI lookups as addendum 4 defines it
(llm_tests.revin_off_share), lookups and repeat and invalid rates (llm_tests.diagnostics), and paired differences:
to AB3's 30-step search of the same training seed at deployment seed p, and to the reference searches of the same
deployment seeds (per policy and per search). For R1, R2 and AB3 (its first 30 steps): updates per policy (30 minus
tied skips minus steps whose episode had no budget left, which log no row), mean |A|, the effective KL weight
beta / mean |A| per update, the KL at the last update and the manipulation check below. AB3 did not log the
advantage; its std-normalised advantage over 8 + r rewards (r rivals, logged) has mean |A| <= sqrt((8 + r) / 8), so
only a floor of its effective beta, beta / sqrt((8 + r) / 8), is given.

Manipulation check (addendum 6, fixed before any output was read): a policy has moved from the base model when the
mean of its logged per-token KL over its last 5 updates (at or before step 30) is at least 0.002 nats; an arm passes
when at least 8 of its 10 policies have moved. AB3's KL is the k3 estimate of the reverse KL on the sampled token, as
is R1's; R2 logs the exact forward KL. Both directions agree to second order for nearby distributions.

Writes results/ablations/LLM-repair.json, and only when every arm is complete (every policy trained or stopped by
the on-policy check, every search present); otherwise it computes nothing and says which arms are incomplete.
Refuses a dirty tree. scripts/ablations/report.py renders the JSON (repair_section).

    .venv/bin/python scripts/ablations/repair_analysis.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, ROOT, by_seed, code_hash, load_table, mean_ci, provenance, read_runs, write_json  # noqa: E402
from llm_tests import diagnostics, revin_off_share, revin_regret, runs_of  # noqa: E402

from leaguetst.architect.runner import ON_POLICY_STOP  # noqa: E402

ITEM = "ABL_G_repair_mps"
SETTING = "ILI_T24"
PILOT = OUT / "mps" / ITEM / SETTING
AB3 = OUT / "mps" / "ABL_G_steps_mps" / SETTING
REF = OUT / "mps" / "ABL_P_ref_mps" / SETTING
REVIN_ON_RUNS = OUT / "revin-on-random" / f"{SETTING}.jsonl"
RESULT = OUT / "LLM-repair.json"

POLICIES, SEARCHES, STEPS, BETA = 10, 3, 30, 0.04
GROUP = 8
KL_THRESHOLD = 0.002      # nats per token, mean over the last KL_WINDOW updates (addendum 6)
KL_WINDOW = 5
MIN_MOVED = 8             # of POLICIES
WORDING = "exploratory; motivates a registered A31 arm"
LABEL = ("exploratory (AB3 addenda 5 and 6); descriptive only, no test, no p value; never pooled with or compared to "
         "the RTX arms or the baselines")

AB3_METHOD = "grpo_league_from_ETTh1_steps30_mps"
AB3_RUN = "grpo_league_ETTh1_seed{seed}"
REF_METHOD = "qwen_prompted_mps"
REVIN_ON_METHOD = "random_revin_on"
ARMS: dict[str, dict[str, Any]] = {
    "R0": {"method": "grpo_league_ab3adapters_from_ETTh1_steps30_revin_mps", "run": None, "kl": None,
           "definition": "AB3's 30-step adapters, RevIN-on decoding trie, no training (oracle diagnostic)"},
    "R1": {"method": "grpo_league_from_ETTh1_steps30_centered_tied_mps", "run": "grpo_league_ETTh1_seed{seed}_centered_tied",
           "kl": "reverse, k3 on the sampled token", "definition": "centered advantage, no update on tied groups, 30 steps"},
    "R2": {"method": "grpo_league_from_ETTh1_steps30_centered_tied_fkl_mps", "run": "grpo_league_ETTh1_seed{seed}_centered_tied_fkl",
           "kl": "forward, exact over the allowed tokens", "definition": "R1 with the exact forward KL, 30 steps"},
}
AB3_KL = "reverse, k3 on the sampled token"


# ---------------------------------------------------------------- small helpers

def _mean(values) -> float | None:
    values = [float(v) for v in values if v is not None]
    return float(np.mean(values)) if values else None


def _median(values) -> float | None:
    values = [float(v) for v in values if v is not None]
    return float(np.median(values)) if values else None


def _ci(values) -> dict[str, float] | None:
    values = [float(v) for v in values]
    return mean_ci(values) if values else None


def _range(values) -> list[float] | None:
    values = [float(v) for v in values if v is not None]
    return [min(values), max(values)] if values else None


def spread(values) -> dict[str, float] | None:
    """Mean, minimum and maximum (for counts per policy)."""
    values = [float(v) for v in values if v is not None]
    return {"n": len(values), "mean": float(np.mean(values)), "min": float(min(values)), "max": float(max(values))} if values else None


def run_names(spec: dict[str, Any]) -> list[str]:
    return [spec["run"].format(seed=100 + p) for p in range(POLICIES)] if spec["run"] else []


def policy_of(run: dict[str, Any]) -> int:
    """The policy a deployment belongs to: the record's ``policy`` field (llm_mps_repaired.deploy), else seed mod 10."""
    return int(run["policy"]) if run.get("policy") is not None else int(run["seed"]) % POLICIES


def expected_seeds(policy: int) -> list[int]:
    """llm_mps_repaired.deployment_seeds: p, p + 10, p + 20."""
    return [policy + POLICIES * k for k in range(SEARCHES)]


def of_method(runs: list[dict[str, Any]], method: str) -> list[dict[str, Any]]:
    return [r for r in runs if r["method"] == method]


# ---------------------------------------------------------------- ILI outcomes

def policy_values(runs: list[dict[str, Any]], method: str, table) -> dict[int, float]:
    """Each policy's mean ILI held-out AUC over its searches (the unit for anything trained)."""
    values = by_seed(runs, method, table)
    groups: dict[int, list[float]] = {}
    for r in of_method(runs, method):
        groups.setdefault(policy_of(r), []).append(values[int(r["seed"])])
    return {p: float(np.mean(v)) for p, v in sorted(groups.items())}


def revin(runs: list[dict[str, Any]], method: str) -> dict[str, Any]:
    """Addendum 4's RevIN-off share of ILI lookups, pooled over the arm's searches and per policy."""
    chosen = of_method(runs, method)
    per_policy = {str(p): revin_off_share([r for r in chosen if policy_of(r) == p]) for p in sorted({policy_of(r) for r in chosen})}
    return {"share_off": revin_off_share(chosen), "per_policy": per_policy}


def differences(diffs: list[float], unit: str) -> dict[str, Any] | None:
    """Mean difference with a t interval (positive = the arm is worse); no test."""
    if not diffs:
        return None
    return {**mean_ci(diffs), "unit": unit, "worse": int(sum(d > 0 for d in diffs)), "better": int(sum(d < 0 for d in diffs)),
            "values": [float(d) for d in diffs]}


def paired_ab3(runs: list[dict[str, Any]], method: str, ab3: dict[int, float], table) -> dict[str, Any]:
    """Against AB3's 30-step search of the same training seed (policy p, deployment seed p)."""
    arm = by_seed(runs, method, table)
    policies = policy_values(runs, method, table)
    same_seed = [arm[p] - ab3[p] for p in range(POLICIES) if p in arm and p in ab3]
    policy_mean = [policies[p] - ab3[p] for p in range(POLICIES) if p in policies and p in ab3]
    return {"same_deployment_seed": differences(same_seed, "policy (training seed 100 + p, deployment seed p)"),
            "policy_mean": differences(policy_mean, "policy (mean of its searches minus AB3's search at seed p)")}


def paired_reference(runs: list[dict[str, Any]], method: str, ref: dict[int, float], table) -> dict[str, Any] | None:
    """Against a reference's searches of the same deployment seeds: per policy (unit) and per search."""
    if not ref:
        return None
    arm = by_seed(runs, method, table)
    chosen = of_method(runs, method)
    per_policy = []
    for p in sorted({policy_of(r) for r in chosen}):
        seeds = [int(r["seed"]) for r in chosen if policy_of(r) == p]
        if all(s in ref for s in seeds):
            per_policy.append(float(np.mean([arm[s] for s in seeds]) - np.mean([ref[s] for s in seeds])))
    per_search = [arm[s] - ref[s] for s in sorted(arm) if s in ref]
    return {"policy": differences(per_policy, "policy (mean of its searches minus the reference's searches of the same seeds)"),
            "search": differences(per_search, "search seed (dependent within a policy)")}


def grouped_reference(ref: dict[int, float]) -> dict[str, float] | None:
    """A reference's AUC averaged over the seeds of each policy (p, p + 10, p + 20), for the policy-level column."""
    groups = [float(np.mean([ref[s] for s in expected_seeds(p)])) for p in range(POLICIES) if all(s in ref for s in expected_seeds(p))]
    return _ci(groups)


# ---------------------------------------------------------------- training

def _updates(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if row.get("loss") is not None and not row.get("skipped")]


def ceiling(row: dict[str, Any]) -> float:
    """Largest mean |A| of AB3's std-normalised advantage on a step: the 8 + r rewards' squared advantages sum to 8 + r."""
    return math.sqrt((GROUP + int(row.get("rivals") or 0)) / GROUP)


def policy_training(record: dict[str, Any], logged_advantage: bool, steps: int = STEPS) -> dict[str, Any]:
    """Updates, skips, KL and the effective KL weight of one policy over its first ``steps`` steps."""
    beta = float(record.get("job", {}).get("beta", BETA))
    rows = [row for row in record["log"] if int(row["step"]) <= steps]
    updates = _updates(rows)
    kl_window = _mean(row["kl"] for row in updates[-KL_WINDOW:])
    out = {"seed": int(record["job"]["seed"]), "run_name": record["job"]["run_name"], "beta": beta,
           "steps_logged": len(rows), "updates": len(updates), "skipped_tied": sum(1 for row in rows if row.get("skipped")),
           "no_budget_steps": steps - len(rows), "kl_last": float(updates[-1]["kl"]) if updates else None,
           "kl_window": kl_window, "moved": kl_window is not None and kl_window >= KL_THRESHOLD,
           "reward_mean_first5": _mean(row.get("reward_mean") for row in rows[:5]),
           "reward_mean_last5": _mean(row.get("reward_mean") for row in rows[-5:]),
           "repeat_rate": _mean(row.get("repeat_rate") for row in rows), "invalid_rate": _mean(row.get("invalid_rate") for row in rows)}
    if logged_advantage:
        adv = [float(row["advantage_abs_mean"]) for row in updates if row.get("advantage_abs_mean") is not None]
        eff = [beta / a for a in adv if a > 0]
        out.update({"advantage_abs_mean": _mean(adv), "effective_beta_median": _median(eff), "effective_beta_range": _range(eff)})
    else:
        out.update({"advantage_abs_mean": None, "advantage_abs_mean_ceiling": max((ceiling(row) for row in updates), default=None),
                    "effective_beta_floor": min((beta / ceiling(row) for row in updates), default=None)})
    return out


def arm_training(records: list[dict[str, Any]], logged_advantage: bool, stopped: list[str] | None = None) -> dict[str, Any]:
    """Per-arm training summary and the manipulation check (policies that moved, out of POLICIES)."""
    per_policy = [policy_training(r, logged_advantage) for r in sorted(records, key=lambda r: int(r["job"]["seed"]))]
    moved = sum(1 for p in per_policy if p["moved"])
    out = {"policies": len(per_policy), "stopped": list(stopped or []), "per_policy": per_policy,
           "updates": spread(p["updates"] for p in per_policy), "skipped_tied": spread(p["skipped_tied"] for p in per_policy),
           "no_budget_steps": spread(p["no_budget_steps"] for p in per_policy),
           "kl_last_median": _median(p["kl_last"] for p in per_policy),
           "kl_window_median": _median(p["kl_window"] for p in per_policy), "kl_window_range": _range(p["kl_window"] for p in per_policy),
           "moved": moved, "manipulation_check": "passed" if moved >= MIN_MOVED else "failed",
           "reward_mean_first5_median": _median(p["reward_mean_first5"] for p in per_policy),
           "reward_mean_last5_median": _median(p["reward_mean_last5"] for p in per_policy)}
    if logged_advantage:
        out.update({"advantage_abs_mean_median": _median(p["advantage_abs_mean"] for p in per_policy),
                    "effective_beta_median": _median(p["effective_beta_median"] for p in per_policy),
                    "effective_beta_range": _range(p["effective_beta_median"] for p in per_policy)})
    else:
        out.update({"advantage_abs_mean_median": None,
                    "advantage_abs_mean_ceiling": max((p["advantage_abs_mean_ceiling"] for p in per_policy if p["advantage_abs_mean_ceiling"] is not None), default=None),
                    "effective_beta_floor": min((p["effective_beta_floor"] for p in per_policy if p["effective_beta_floor"] is not None), default=None),
                    "advantage_note": "not logged; mean |A| <= sqrt((8 + r) / 8) for the std-normalised advantage, r the logged rivals"})
    return out


def per_step(records: list[dict[str, Any]], steps: int = STEPS) -> dict[str, dict[str, Any]]:
    """Medians over policies at each step: KL, mean |A|, effective beta, ETTh1 reward; mean repeat and invalid rates."""
    out = {}
    for s in range(1, steps + 1):
        rows = [(row, float(r.get("job", {}).get("beta", BETA))) for r in records for row in r["log"] if int(row["step"]) == s]
        updates = [(row, b) for row, b in rows if row.get("loss") is not None and not row.get("skipped")]
        adv = [(float(row["advantage_abs_mean"]), b) for row, b in updates if row.get("advantage_abs_mean") is not None]
        out[str(s)] = {"logged": len(rows), "updates": len(updates), "skipped_tied": sum(1 for row, _ in rows if row.get("skipped")),
                       "kl_median": _median(row["kl"] for row, _ in updates),
                       "advantage_abs_mean_median": _median(a for a, _ in adv),
                       "effective_beta_median": _median(b / a for a, b in adv if a > 0),
                       "reward_mean_median": _median(row.get("reward_mean") for row, _ in rows),
                       "repeat_rate_mean": _mean(row.get("repeat_rate") for row, _ in rows),
                       "invalid_rate_mean": _mean(row.get("invalid_rate") for row, _ in rows)}
    return out


# ---------------------------------------------------------------- completeness and the analysis

def stopped_names(errors: list[dict[str, Any]]) -> set[str]:
    """Runs the on-policy check stopped: reported, never retrained (A22), as runner.stopped_runs."""
    return {name for e in errors if ON_POLICY_STOP in e.get("error", "") for name in e.get("run_names", [])}


def completeness(pilot_runs: list[dict[str, Any]], training: list[dict[str, Any]], errors: list[dict[str, Any]]) -> dict[str, Any]:
    """Per arm: every policy trained (or stopped by the on-policy check) and every one of its searches present."""
    stopped = stopped_names(errors)
    trained = {r["job"]["run_name"] for r in training}
    out = {}
    for arm, spec in ARMS.items():
        seeds = {int(r["seed"]) for r in of_method(pilot_runs, spec["method"])}
        missing, halted = [], []
        for p in range(POLICIES):
            name = spec["run"].format(seed=100 + p) if spec["run"] else None
            if name and name in stopped:
                halted.append(name)
                continue
            if name and name not in trained:
                missing.append(f"policy {p}: training")
            missing += [f"policy {p}: search seed {s}" for s in expected_seeds(p) if s not in seeds]
        out[arm] = {"searches": len(seeds), "stopped": halted, "missing": missing, "complete": not missing}
    return out


def analyze(pilot_runs: list[dict[str, Any]], training: list[dict[str, Any]], errors: list[dict[str, Any]],
            ab3_runs: list[dict[str, Any]], ab3_training: list[dict[str, Any]], ref_runs: list[dict[str, Any]],
            revin_runs: list[dict[str, Any]], table) -> dict[str, Any]:
    """The whole block, from records passed in (so tests never touch the pilot's files)."""
    stopped = stopped_names(errors)
    ab3 = by_seed(ab3_runs, AB3_METHOD, table)
    ref = by_seed(ref_runs, REF_METHOD, table)
    rev = by_seed(revin_runs, REVIN_ON_METHOD, table) if revin_runs else {}
    ab3_names = {AB3_RUN.format(seed=100 + p) for p in range(POLICIES)}
    ab3_records = [r for r in ab3_training if r["job"]["run_name"] in ab3_names]
    ref_share = revin_off_share(ref_runs) if ref_runs else float("nan")
    arms = {}
    for arm, spec in ARMS.items():
        method = spec["method"]
        chosen = of_method(pilot_runs, method)
        entry: dict[str, Any] = {
            "method": method, "definition": spec["definition"], "kl": spec["kl"], "searches": len(chosen),
            "auc_searches": _ci(by_seed(chosen, method, table).values()),
            "auc_policies": _ci(policy_values(chosen, method, table).values()),
            "auc_by_policy": {str(p): v for p, v in policy_values(chosen, method, table).items()},
            "revin": revin(chosen, method), "diagnostics": diagnostics(chosen) if chosen else None,
            "vs_ab3_steps30": paired_ab3(chosen, method, ab3, table),
            "vs_untrained_ref": paired_reference(chosen, method, ref, table)}
        shares = [v for v in entry["revin"]["per_policy"].values() if not math.isnan(v)]
        entry["policies_above_untrained_share"] = int(sum(v > ref_share for v in shares)) if shares and not math.isnan(ref_share) else None
        if spec["run"]:
            names = set(run_names(spec))
            records = [r for r in training if r["job"]["run_name"] in names]
            entry["training"] = arm_training(records, True, sorted(stopped & names))
            entry["per_step"] = per_step(records)
        else:
            entry["training"] = None
            entry["vs_revin_on_random"] = paired_reference(chosen, method, rev, table)
        arms[arm] = entry
    references = {
        "AB3 steps30": {"method": AB3_METHOD, "kl": AB3_KL, "searches": len(ab3), "auc_searches": _ci(ab3.values()),
                        "revin": revin(ab3_runs, AB3_METHOD), "diagnostics": diagnostics(of_method(ab3_runs, AB3_METHOD)) if ab3 else None,
                        "training": arm_training(ab3_records, False), "per_step": per_step(ab3_records)},
        "ABL_P_ref_mps": {"method": REF_METHOD, "searches": len(ref), "auc_searches": _ci(ref.values()),
                          "auc_grouped_by_policy_seeds": grouped_reference(ref),
                          "revin": {"share_off": revin_off_share(ref_runs) if ref_runs else None},
                          "diagnostics": diagnostics(ref_runs) if ref_runs else None},
        "RevIN-on random": ({"method": REVIN_ON_METHOD, "searches": len(rev), "auc_searches": _ci(rev.values()),
                             "auc_grouped_by_policy_seeds": grouped_reference(rev),
                             "revin": {"share_off": revin_off_share(revin_runs)},
                             "lookups": _ci(r["lookups"] for r in revin_runs)} if rev else None)}
    return {"label": LABEL, "wording": WORDING, "item": ITEM, "setting": SETTING,
            "design": {"policies": POLICIES, "searches_per_policy": SEARCHES, "steps": STEPS, "beta": BETA},
            "manipulation_check": {"statistic": f"mean logged per-token KL over the last {KL_WINDOW} updates at or before step {STEPS}",
                                   "threshold_nats_per_token": KL_THRESHOLD, "window": KL_WINDOW, "min_moved": MIN_MOVED,
                                   "of": POLICIES},
            "best_regret_by_revin": revin_regret(table), "completeness": completeness(pilot_runs, training, errors),
            "arms": arms, "references": references}


def main() -> int:
    if code_hash().endswith("-dirty"):
        raise SystemExit("scripts/ or leaguetst/ has uncommitted changes; commit before writing results")
    pilot_runs, training, errors = runs_of(PILOT), read_runs(PILOT / "training.jsonl"), read_runs(PILOT / "errors.jsonl")
    status = completeness(pilot_runs, training, errors)
    incomplete = [arm for arm, s in status.items() if not s["complete"]]
    if incomplete:
        raise SystemExit(f"the pilot is not complete ({', '.join(incomplete)}); nothing computed (AB3 addendum 6)")
    table, _ = load_table("ILI")
    ab3_runs, ab3_training, ref_runs = runs_of(AB3), read_runs(AB3 / "training.jsonl"), runs_of(REF)
    revin_runs = read_runs(REVIN_ON_RUNS)
    result = analyze(pilot_runs, training, errors, ab3_runs, ab3_training, ref_runs, revin_runs, table)
    inputs = ["results/ledger.jsonl", *(str(p.relative_to(ROOT)) for folder in (PILOT, AB3, REF) for p in sorted(folder.glob("*.jsonl"))),
              *([str(REVIN_ON_RUNS.relative_to(ROOT))] if REVIN_ON_RUNS.exists() else [])]
    result["provenance"] = provenance(__file__, inputs)
    write_json(RESULT, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
