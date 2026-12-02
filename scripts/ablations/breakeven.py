"""AB7 part 2, break-even accounting (docs/prereg_ablations.md, Amendment AB7, Part 2, and its 2 Dec note).
Descriptive, post hoc. CPU.

Delta*(t, b, K): random search's mean incumbent regret at b full-run equivalents minus its regret at
b + S_g / (30 K), in pooled seed-SD units, E3 harness (scripts/replay.py), search seeds 0 to 29; ILI held out,
ETTh1 in-sample and labelled so; b in {25, 50}, K in {1, 10, 100}. S_g is the mean source-training epochs per
policy of each GRPO arm (E4: results/e4b/diagnosis.json, printed as docs/E4b_diagnosis.md D1; E4b:
targets.<t>.source_epochs of results/e4b/analysis.json). Beside it, the registered E4b rows against random search
as an advantage over the pooled SD ("different endpoint, same unit"), the fixed sentence per arm and target, and the
SU of the E4b jobs from the cluster job manager's verified records, named by job id only.

    .venv/bin/python scripts/ablations/breakeven.py --jobs <folder of the job manager's records, one per job id>
"""

from __future__ import annotations

import argparse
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
from common import ROOT, observation_noise, provenance, setting, sha256, write_json  # noqa: E402
from headroom import POOLED_SD  # noqa: E402  (part 1's registered unit, used as printed)

import picks  # noqa: E402  (common puts scripts/ on the path)
from leaguetst.search.replay import (  # noqa: E402
    FULL_RUN_EPOCHS, Oracle, Space, Table, load_runs, no_incumbent_value, random_search, regret_from_trace, run_method,
)

TARGETS = (("ETTh1", 336, "ILI"), ("ILI", 24, "ETTh1"))  # (target, horizon, source the policies trained on)
E4B_ARMS = ("league2", "league_e4", "none2", "norelabel2")
BUDGETS = (25, 50)
KS = (1, 10, 100)
SEARCH_SEEDS = tuple(range(30))
E3_EPOCHS = 100 * FULL_RUN_EPOCHS
RESAMPLES, BOOT_SEED, QUANTILES = 4000, 0, (0.025, 0.975)
ANALYSIS = "results/e4b/analysis.json"
DIAGNOSIS = "results/e4b/diagnosis.json"
OUTPUT = "results/ablations/AB7-breakeven.json"
SUMMARY = "results/ablations/AB7-breakeven.md"
HARNESS_FILES = ("scripts/replay.py", "leaguetst/search/replay.py", "scripts/picks.py")
JOB_ID = re.compile(r"rl-\d{8}-\d{6}-[A-Za-z0-9-]+")
HARDWARE = "hpc"

# The registered rows against random search (Part 2): name pattern and the sign that turns mean_diff into an advantage.
ADVANTAGE_ROWS = {
    "league2": ("{t} T{h} grpo_league2_from_{src} vs random fresh@25+50", -1),
    "league_e4": ("{t} T{h} random vs grpo_league_e4_from_{src} fresh@25+50", +1),
}
ADVANTAGE_LABEL = "different endpoint, same unit"
# Fixed sentence, docs/prereg_ablations.md AB7 Part 2 (verbatim); the "reaches" form is fixed by the 2 Dec note (6).
BELOW = "below the in-table break-even at every K (different endpoints, descriptive)"


def reaches(ks: list[int]) -> str:
    return f"reaches the in-table break-even at K = {', '.join(str(k) for k in ks)} (different endpoints, descriptive)"


# ---------------------------------------------------------------- arms and S_g

def source_epochs(target: str, source: str, analysis: dict, diagnosis: dict) -> dict[str, dict[str, Any]]:
    """S_g per arm: E4's arms from the diagnosis (policies trained on ``source``), E4b's from the analysis."""
    arms: dict[str, dict[str, Any]] = {}
    for arm, values in sorted(diagnosis["training"][source].items()):
        arms[f"grpo_{arm}_from_{source}"] = {"study": "E4", "s_g": float(values["training_epochs_per_policy"]),
                                             "policies": int(values["policies"]), "from": DIAGNOSIS}
    e4b = analysis["targets"][target]["source_epochs"]
    e4_league = f"grpo_league_from_{source}"
    expected = {f"grpo_{arm}_from_{source}" for arm in E4B_ARMS} | {e4_league}
    if set(e4b) != expected:
        raise ValueError(f"{target}: source_epochs has {sorted(e4b)}, expected {sorted(expected)}")
    if e4_league not in arms or not math.isclose(float(e4b[e4_league]), arms[e4_league]["s_g"], rel_tol=1e-9):
        raise ValueError(f"{target}: {e4_league} in {ANALYSIS} does not equal the diagnosis value")
    for arm in E4B_ARMS:
        name = f"grpo_{arm}_from_{source}"
        arms[name] = {"study": "E4b", "s_g": float(e4b[name]), "from": ANALYSIS}
    return arms


# ---------------------------------------------------------------- the E3 harness

def harness(target: str, horizon: int) -> tuple[list[dict], Table, Space, float]:
    """scripts/replay.py's table, space and lookup noise for one target (every E1 ledger row of it)."""
    rows = picks.ledger("E1", target, horizon)
    table = Table(rows)
    return rows, table, Space(table.ids), observation_noise(table)


def replay(table: Table, space: Space, noise: float, epochs: int) -> list[Oracle]:
    """Random search at every search seed, once, to ``epochs``; every budget is read from these traces."""
    return [run_method(random_search, table, space, epochs, seed, noise) for seed in SEARCH_SEEDS]


def check_e3(oracles: list[Oracle], noise: float, target: str, horizon: int) -> dict[str, Any]:
    """Each replayed trace up to 100 full-run equivalents must equal E3's random run, at the same noise."""
    folder = ROOT / "results" / "search" / "E3" / f"{target}_T{horizon}"
    runs = sorted((r for r in load_runs(folder) if r["method"] == "random"), key=lambda r: int(r["seed"]))
    if [int(r["seed"]) for r in runs] != list(SEARCH_SEEDS):
        raise ValueError(f"{target}: E3 random search must have exactly seeds 0 to 29")
    for run, oracle in zip(runs, oracles):
        if float(run["noise_sd"]) != noise:
            raise ValueError(f"{target} seed {run['seed']}: E3 noise_sd {run['noise_sd']} differs from {noise}")
        mine = [[int(spent), cid] for spent, cid in oracle.trace if spent <= E3_EPOCHS]
        if mine != [[int(spent), cid] for spent, cid in run["trace"]]:
            raise ValueError(f"{target} seed {run['seed']}: the replayed trace differs from E3's random run")
    return {"file": f"results/search/E3/{target}_T{horizon}/cpu_runs.jsonl", "seeds": len(runs),
            "trace_prefix_equal_to_full_runs": E3_EPOCHS // FULL_RUN_EPOCHS, "noise_sd_equal": True}


def regrets(oracles: list[Oracle], table: Table, epochs: float, fallback: float) -> tuple[np.ndarray, list[bool]]:
    """Per-seed regret of the incumbent at ``epochs`` (raw MSE) as E3 scores it, and whether each is held out."""
    values, held = [], []
    for oracle in oracles:
        regret, cid = regret_from_trace(oracle.trace, table, epochs, fallback, oracle.seed)
        values.append(regret)
        held.append(table.heldout_value(cid, oracle.seed)[1] if cid else True)
    return np.array(values), held


def capped(oracles: list[Oracle], space: Space, epochs: float) -> int:
    """Seeds whose run had looked up every config of the table before ``epochs``."""
    return sum(len(o.charged) == len(space.ids) and epochs > o.spent for o in oracles)


def delta_star(base: np.ndarray, extended: np.ndarray, sd: float) -> dict[str, Any]:
    """Mean per-seed regret drop in pooled seed-SD units, with a seed bootstrap shown for information only."""
    diff = (base - extended) / sd
    rng = np.random.default_rng(BOOT_SEED)
    boots = diff[rng.integers(0, len(diff), (RESAMPLES, len(diff)))].mean(axis=1)
    low, high = (float(q) for q in np.quantile(boots, QUANTILES))
    return {"delta": float(diff.mean()), "per_seed": diff.tolist(),
            "interval_info": {"low": low, "high": high, "level": 0.95, "resamples": RESAMPLES, "seed": BOOT_SEED,
                              "method": "percentile bootstrap over search seeds", "enters_no_rule": True}}


# ---------------------------------------------------------------- advantage and sentence

def advantage(row: dict[str, Any], sign: int, sd: float) -> dict[str, Any]:
    """A registered row against random search as the arm's advantage over random, in raw MSE and pooled-SD units."""
    pi = row["paired_interval"]
    if sign < 0:
        value, low, high = -pi["mean_diff"], -pi["high"], -pi["low"]
    else:
        value, low, high = pi["mean_diff"], pi["low"], pi["high"]
    return {"row": row["name"], "advantage_is": "-mean_diff" if sign < 0 else "+mean_diff", "n": pi["n"],
            "p": row["p"], "interval": "the row's paired_interval (95%, 4,000 resamples, seed 0)",
            "raw_mse": {"value": value, "low": low, "high": high},
            "sd_units": {"value": value / sd, "low": low / sd, "high": high / sd}, "label": ADVANTAGE_LABEL}


def sentence(upper: float, d: dict[int, float]) -> dict[str, Any]:
    """The fixed sentence: below at every K if U < D(100); otherwise the K with U >= D(K) (note (6))."""
    if upper < d[100]:
        return {"text": BELOW, "reached": [], "u": upper, "d": d,
                "not_monotone_flag": [k for k in KS if upper >= d[k]]}
    reached = [k for k in KS if upper >= d[k]]
    return {"text": reaches(reached), "reached": reached, "u": upper, "d": d, "not_monotone_flag": []}


def find_row(analysis: dict, name: str) -> dict[str, Any]:
    found = [r for r in analysis["descriptive"] if r.get("name") == name]
    if len(found) != 1:
        raise ValueError(f"expected one row named {name!r} in {ANALYSIS}, found {len(found)}")
    return found[0]


# ---------------------------------------------------------------- SU

def job_records(jobs_dir: Path) -> dict[str, dict[str, Any]]:
    """su_used per job id from the job manager's verified records (one *_verify.json per job folder)."""
    jobs: dict[str, dict[str, Any]] = {}
    for folder in sorted(p for p in Path(jobs_dir).iterdir() if p.is_dir() and JOB_ID.fullmatch(p.name)):
        records = [f for f in sorted(folder.glob("*_verify.json")) if "su_used" in json.loads(f.read_text())]
        if len(records) > 1:
            raise ValueError(f"job {folder.name}: more than one verified record with su_used")
        if records:
            jobs[folder.name] = {"su": float(json.loads(records[0].read_text())["su_used"]), "sha256": sha256(records[0])}
    return jobs


def trained_policies(target: str, horizon: int, source: str) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Job id of every E4b policy deployed on ``target``, by arm and run name, from its training record."""
    by_arm: dict[str, dict[str, str]] = {}
    files = sorted((ROOT / "results" / "e4b" / "search" / f"{target}_T{horizon}").glob("*/training.jsonl"))
    for path in files:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            match = JOB_ID.search(record["adapter"])
            if not match:
                raise ValueError(f"{path.relative_to(ROOT)}: no job id in a training record")
            run = record["job"]["run_name"]
            arm, src, _ = run.rsplit("_", 2)
            if src != source or record["job"]["dataset"] != source:
                raise ValueError(f"{path.relative_to(ROOT)}: {run} was not trained on {source}")
            method = f"{arm}_from_{source}"
            if run in by_arm.setdefault(method, {}):
                raise ValueError(f"{target}: policy {run} has two training records")
            by_arm[method][run] = match.group(0)
    return by_arm, [str(p.relative_to(ROOT)) for p in files]


def su_section(jobs: dict[str, dict[str, Any]], policies: dict[str, dict[str, dict[str, str]]]) -> dict[str, Any]:
    """SU per job, SU per policy for jobs that trained E4b policies, and each arm's mean over its policies."""
    in_job: Counter[str] = Counter(job for arms in policies.values() for runs in arms.values() for job in runs.values())
    missing = sorted(set(in_job) - set(jobs))
    if missing:
        raise ValueError(f"no verified record for jobs {missing}")
    listed = {}
    for job, record in jobs.items():
        entry = {"su": record["su"], "policies_trained": in_job.get(job, 0)}
        if in_job.get(job):
            entry["su_per_policy"] = record["su"] / in_job[job]
        else:
            entry["note"] = "trained no E4b policy; listed per job only"
        listed[job] = entry
    per_arm = {}
    for target, arms in policies.items():
        per_arm[target] = {}
        for method, runs in sorted(arms.items()):
            values = [listed[job]["su_per_policy"] for job in runs.values()]
            per_arm[target][method] = {"policies": len(runs), "su_per_policy": float(np.mean(values)),
                                       "jobs": dict(sorted(Counter(runs.values()).items()))}
    return {"source": "the cluster job manager's verified job records (su_used, one value per job), by job id",
            "hardware": HARDWARE,
            "su_per_policy_rule": "the job's SU divided by the GRPO policies trained in it; the same tasks also "
                                  "deployed every policy and ran the prompted arm, so it is a job average, not split by arm",
            "jobs": listed, "per_arm": per_arm,
            "e4": "E4 trained on Modal; it has no SU"}


# ---------------------------------------------------------------- one target

def target_result(target: str, horizon: int, source: str, analysis: dict, diagnosis: dict) -> tuple[dict, dict]:
    sd = POOLED_SD[target]
    arms = source_epochs(target, source, analysis, diagnosis)
    rows, table, space, noise = harness(target, horizon)
    epochs = math.ceil(max(BUDGETS) * FULL_RUN_EPOCHS + max(a["s_g"] for a in arms.values()))
    oracles = replay(table, space, noise, epochs)
    e3 = check_e3(oracles, noise, target, horizon)
    fallback = no_incumbent_value(table)

    base, held_all = {}, []
    for b in BUDGETS:
        base[b], held = regrets(oracles, table, b * FULL_RUN_EPOCHS, fallback)
        held_all += held
    out_arms: dict[str, Any] = {}
    for method, arm in arms.items():
        cells: dict[str, dict[str, Any]] = {}
        for b in BUDGETS:
            cells[str(b)] = {}
            for k in KS:
                extra = arm["s_g"] / k
                budget = b * FULL_RUN_EPOCHS + extra
                extended, held = regrets(oracles, table, budget, fallback)
                held_all += held
                cell = delta_star(base[b], extended, sd)
                cell.update({"extra_full_runs": extra / FULL_RUN_EPOCHS, "budget_full_runs": budget / FULL_RUN_EPOCHS,
                             "budget_epochs": budget, "regret_at_b_sd": float(base[b].mean() / sd),
                             "regret_at_budget_sd": float(extended.mean() / sd), "heldout_share": float(np.mean(held)),
                             "capped_seeds": capped(oracles, space, budget)})
                cells[str(b)][str(k)] = cell
        d = {k: float(np.mean([cells[str(b)][str(k)]["delta"] for b in BUDGETS])) for k in KS}
        entry = {**arm, "delta_star": cells, "d_mean_over_b": {str(k): v for k, v in d.items()}}
        short = method.removeprefix("grpo_").removesuffix(f"_from_{source}")
        if arm["study"] == "E4b" and short in ADVANTAGE_ROWS:
            pattern, sign = ADVANTAGE_ROWS[short]
            adv = advantage(find_row(analysis, pattern.format(t=target, h=horizon, src=source)), sign, sd)
            entry["advantage"] = adv
            entry["sentence"] = sentence(adv["sd_units"]["high"], d)
        else:
            entry["advantage"] = None
            entry["sentence"] = None
            entry["no_sentence_reason"] = ("E4 arm: Part 2 takes advantage rows from results/e4b/analysis.json only"
                                           if arm["study"] == "E4" else "no registered row against random search")
        out_arms[method] = entry

    in_sample = noise > 0 or not all(held_all)
    result = {
        "target": target, "horizon": horizon, "source": source, "pooled_seed_sd": sd, "table_seed_sd": table.seed_sd(),
        "noise_sd": noise,
        "scoring": ("in-sample: one-seed incumbents are scored on the seed the search saw (scripts/replay.py's label)"
                    if in_sample else "held out: incumbents are scored on the table seeds the search never saw"),
        "e3_check": e3, "replayed_to_epochs": epochs, "configs": len(space.ids),
        "random_search": {str(b): {"regret_sd": float(base[b].mean() / sd)} for b in BUDGETS},
        "arms": out_arms,
    }
    read = {"rows": len(rows), "row_ids_sha256": hashlib.sha256("\n".join(sorted(r["row_id"] for r in rows)).encode()).hexdigest()}
    return result, read


# ---------------------------------------------------------------- all of it

def compute(jobs_dir: Path) -> dict[str, Any]:
    analysis = json.loads((ROOT / ANALYSIS).read_text())
    diagnosis = json.loads((ROOT / DIAGNOSIS).read_text())
    tables, ledger, policies, training_files = {}, {}, {}, []
    for target, horizon, source in TARGETS:
        tables[setting(target)], ledger[setting(target)] = target_result(target, horizon, source, analysis, diagnosis)
        policies[setting(target)], files = trained_policies(target, horizon, source)
        training_files += files
    jobs = job_records(jobs_dir)
    su = su_section(jobs, policies)
    for name, table in tables.items():
        for method, entry in table["arms"].items():
            entry["su"] = su["per_arm"][name].get(method)
    meta = provenance(__file__)
    files = [ANALYSIS, DIAGNOSIS, *HARNESS_FILES, "scripts/ablations/headroom.py",
             *(f"results/search/E3/{t}_T{h}/cpu_runs.jsonl" for t, h, _ in TARGETS), *training_files]
    meta["inputs_sha256"] = {path: sha256(ROOT / path) for path in files}
    meta["job_records_sha256"] = {job: record["sha256"] for job, record in jobs.items()}
    meta["ledger"] = {"path": "results/ledger.jsonl", "items_read": ["E1"], "by_table": ledger}
    return {"analysis": "AB7 part 2, break-even accounting", "descriptive": True, "post_hoc": True,
            "registration": "docs/prereg_ablations.md, Amendment AB7, Part 2, and its 2 Dec 2026 note",
            "unit": "pooled seed SD as printed (part 1): ETTh1 0.0132, ILI 0.009787",
            "budgets": list(BUDGETS), "ks": list(KS), "search_seeds": list(SEARCH_SEEDS),
            "tables": tables, "su": su, "provenance": meta}


# ---------------------------------------------------------------- summary

def _f(value: float) -> str:
    return f"{value:+.3f}"


ADVANTAGE_HEADER = "advantage over random, E4b descriptive row (no test) [95% interval], SD units"
SU_HEADER = ("SU per policy, job average (all E4b policies in the arm's jobs, every arm; includes deployments and the "
             "prompted arm; not an arm cost)")


def _ks(ks: list[int]) -> str:
    return ", ".join(str(k) for k in ks) if ks else "no K"


def sentence_lines(table: dict[str, Any]) -> list[str]:
    """Per arm with a sentence: where its point estimate stands, and the warning when a D(K) is negative."""
    lines = []
    for method, arm in table["arms"].items():
        if arm["sentence"] is None:
            continue
        d = {k: arm["d_mean_over_b"][str(k)] for k in KS}
        value, u = arm["advantage"]["sd_units"]["value"], arm["sentence"]["u"]
        lines.append(f"{method}: point estimate {_f(value)} is below D(K) at K = {_ks([k for k in KS if value < d[k]])}; "
                     f"the sentence compares only the interval's upper end {_f(u)} with D(K).")
        negative = [k for k in KS if d[k] < 0]
        if negative:
            lines.append(f"D(K) is negative at K = {_ks(negative)}: any upper end above it reaches that K, even when the "
                         "whole interval lies below zero.")
    return lines


def target_line(table: dict[str, Any]) -> str:
    """Random search's regret at 25 and 50, and the range of Delta* and of the held-out share over every cell."""
    cells = [c for arm in table["arms"].values() for by_k in arm["delta_star"].values() for c in by_k.values()]
    deltas, shares = [c["delta"] for c in cells], [c["heldout_share"] for c in cells]
    r25, r50 = (table["random_search"][str(b)]["regret_sd"] for b in BUDGETS)
    return (f"Random search's mean regret {r25:.3f} at 25 and {r50:.3f} at 50 full-run equivalents; Delta* over every "
            f"arm, b and K from {_f(min(deltas))} to {_f(max(deltas))}; held-out share of incumbents from "
            f"{min(shares):.2f} to {max(shares):.2f}.")


def summary_md(result: dict[str, Any]) -> str:
    lines = ["# AB7 part 2: break-even accounting (descriptive, post hoc)", "",
             f"Generated by scripts/ablations/breakeven.py from {OUTPUT}; registration: {result['registration']}.",
             "Delta*(b, K): random search's mean incumbent regret at b full-run equivalents minus at b + S_g/(30K), in "
             f"pooled seed-SD units ({result['unit']}), E3 harness, 30 search seeds. D(K) is its mean over b in {{25, 50}}. "
             "The advantage is the E4b descriptive row against random search (no test) at fresh seeds (mean of budgets 25 "
             f"and 50), over the same SD: {ADVANTAGE_LABEL}. Delta*'s seed-bootstrap intervals are in the JSON for "
             "information and are not tests. Delta* is not monotone in K; never compare arms by it.", ""]
    for name, table in result["tables"].items():
        shares = [c["heldout_share"] for arm in table["arms"].values() for by_k in arm["delta_star"].values()
                  for c in by_k.values()]
        scoring = table["scoring"]
        if scoring.startswith("in-sample") and max(shares) > 0:
            scoring = "mostly " + scoring
        lines += [f"## {name} (policies trained on {table['source']})", "",
                  f"Scoring: {scoring}. E3 check: every replayed trace equals E3's random run up to "
                  f"{table['e3_check']['trace_prefix_equal_to_full_runs']} full-run equivalents.", "",
                  target_line(table), "",
                  "| arm | study | S_g (epochs) | Delta* b=25, K=1 / 10 / 100 | Delta* b=50, K=1 / 10 / 100 | D(K), K=1 / 10 / 100 | capped |",
                  "|---|---|---|---|---|---|---|"]
        for method, arm in table["arms"].items():
            cells = arm["delta_star"]
            row = [method, arm["study"], f"{arm['s_g']:.1f}"]
            row += [" / ".join(_f(cells[str(b)][str(k)]["delta"]) for k in KS) for b in BUDGETS]
            row.append(" / ".join(_f(arm["d_mean_over_b"][str(k)]) for k in KS))
            row.append(str(sum(cells[str(b)][str(k)]["capped_seeds"] for b in BUDGETS for k in KS)))
            lines.append("| " + " | ".join(row) + " |")
        lines += ["", f"| arm | {ADVANTAGE_HEADER} | sign-flip p | sentence | {SU_HEADER} |", "|---|---|---|---|---|"]
        for method, arm in table["arms"].items():
            if arm["advantage"] is None:
                continue
            adv = arm["advantage"]["sd_units"]
            su = arm["su"]["su_per_policy"] if arm["su"] else None
            lines.append(f"| {method} | {_f(adv['value'])} [{_f(adv['low'])}, {_f(adv['high'])}] | "
                         f"{arm['advantage']['p']:.2g} | {arm['sentence']['text']} | {'' if su is None else f'{su:.2f}'} |")
        lines += ["", *sentence_lines(table), ""]
    lines += ["## SU by job (hardware label: hpc)", "", result["su"]["su_per_policy_rule"] + ".", "",
              "| job id | SU | E4b policies trained | SU per policy |", "|---|---|---|---|"]
    for job, entry in result["su"]["jobs"].items():
        per = entry.get("su_per_policy")
        lines.append(f"| {job} | {entry['su']:.2f} | {entry['policies_trained']} | {'' if per is None else f'{per:.2f}'} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=Path, required=True,
                        help="folder of the cluster job manager's verified job records, one subfolder per job id")
    args = parser.parse_args(argv)
    write_json(ROOT / OUTPUT, compute(args.jobs))
    # The summary is built from the JSON as written (sorted keys), so anyone can regenerate it from that file alone.
    (ROOT / SUMMARY).write_text(summary_md(json.loads((ROOT / OUTPUT).read_text())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
