"""Independent verifier re-computation of AB7 part 2 (break-even accounting, T1-4).

Written from docs/prereg_ablations.md (Amendment AB7, Part 2, and the "AB7 part 2 note" of 2 Dec 2026) only,
before scripts/ablations/breakeven.py or its test were opened. Uses only the primitives the note names as the
"E3 harness" (leaguetst.search.replay and scripts/replay.py's observation_noise); the ledger reader, the check
against E3's random runs, the S_g extraction, the advantage conversion, the sentence rule and the SU accounting
are written here.

Writes results/verify/AB7/part2/verify_out.json: this script's values, then a value-by-value comparison with
results/ablations/AB7-breakeven.json (the comparison is added by compare(), which maps the builder's keys).

Privacy: job-record folder names, host domains and cluster paths are read from the data at run time and are never
written to the output; jobs appear only by their rl-... ids and the hardware as "hpc".
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True  # write nothing outside results/verify/AB7/part2/
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from leaguetst.search.replay import (  # noqa: E402
    FULL_RUN_EPOCHS, Space, Table, no_incumbent_value, random_search, regret_from_trace, run_method,
)
from replay import observation_noise  # noqa: E402  (scripts/replay.py)

OUT = Path(__file__).resolve().parent / "verify_out.json"
TARGETS = {"ETTh1": 336, "ILI": 24}
SOURCE = {"ETTh1": "ILI", "ILI": "ETTh1"}          # the table each target's policies were trained on
SD_CONST = {"ETTh1": 0.0132, "ILI": 0.009787}       # printed pooled SD constants (AB7 part 1, note (2))
BUDGETS = (25, 50)
KS = (1, 10, 100)
SEEDS = range(30)
E4_ARMS = {"ETTh1": ("league", "none"), "ILI": ("league", "none", "uniform")}   # keyed by the source table
E4B_ARMS = ("league2", "league_e4", "none2", "norelabel2")
ADV_ARMS = ("league2", "league_e4")
JOB_RE = re.compile(r"rl-\d{8}-\d{6}-[^/\s\"']+")
SENT_BELOW = "below the in-table break-even at every K (different endpoints, descriptive)"


def read_e1_rows(dataset: str, horizon: int) -> list[dict]:
    """Own ledger reader: E1 rows of one target and horizon, in file order (nothing else is kept)."""
    rows = []
    with open(ROOT / "results" / "ledger.jsonl", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("item") == "E1" and row.get("dataset") == dataset and int(row.get("horizon")) == horizon:
                rows.append(row)
    return rows


def e3_random_runs(target: str) -> dict[int, dict]:
    path = ROOT / "results" / "search" / "E3" / f"{target}_T{TARGETS[target]}" / "cpu_runs.jsonl"
    runs = {}
    for line in path.read_text().splitlines():
        if line.strip():
            run = json.loads(line)
            if run["method"] == "random":
                runs[int(run["seed"])] = run
    return runs


def s_g() -> dict[str, dict[str, dict]]:
    """S_g per target and arm: E4 from results/e4b/diagnosis.json, E4b from analysis.json targets.<t>.source_epochs."""
    diag = json.loads((ROOT / "results" / "e4b" / "diagnosis.json").read_text())
    analysis = json.loads((ROOT / "results" / "e4b" / "analysis.json").read_text())
    out: dict[str, dict[str, dict]] = {}
    checks = {}
    for target in TARGETS:
        src = SOURCE[target]
        arms = {}
        for arm in E4_ARMS[src]:
            arms[f"grpo_{arm}_from_{src}"] = {"family": "E4", "S_g": float(diag["training"][src][arm]["training_epochs_per_policy"]),
                                              "source": f"results/e4b/diagnosis.json training.{src}.{arm}.training_epochs_per_policy"}
        epochs = analysis["targets"][target]["source_epochs"]
        for arm in E4B_ARMS:
            name = f"grpo_{arm}_from_{src}"
            arms[name] = {"family": "E4b", "S_g": float(epochs[name]),
                          "source": f"results/e4b/analysis.json targets.{target}.source_epochs.{name}"}
        e4_league = f"grpo_league_from_{src}"
        checks[target] = {"analysis_value": float(epochs[e4_league]), "diagnosis_value": arms[e4_league]["S_g"],
                          "equal": float(epochs[e4_league]) == arms[e4_league]["S_g"]}
        out[target] = arms
    return out, checks


def bootstrap(values: np.ndarray, resamples: int = 4000) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    means = values[rng.integers(0, len(values), (resamples, len(values)))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def replay_table(target: str, sg: dict[str, dict]) -> dict:
    horizon = TARGETS[target]
    rows = read_e1_rows(target, horizon)
    table = Table(rows)
    space = Space(table.ids)
    noise = observation_noise(table)
    sd_exact = table.seed_sd()
    const = SD_CONST[target]
    fallback = no_incumbent_value(table)
    budgets = {(name, b, k): b * FULL_RUN_EPOCHS + arm["S_g"] / k for name, arm in sg.items() for b in BUDGETS for k in KS}
    max_budget = max(budgets.values())
    replay_budget = math.ceil(max_budget)
    e3 = e3_random_runs(target)

    traces, exhausted, check = {}, {}, {"seeds": 0, "trace_equal": True, "charges_equal": True, "noise_equal": True,
                                        "e3_budget_epochs": 100 * FULL_RUN_EPOCHS, "mismatched_seeds": []}
    for seed in SEEDS:
        oracle = run_method(random_search, table, space, replay_budget, seed, noise)
        trace = [(int(s), c) for s, c in oracle.trace]
        traces[seed] = trace
        exhausted[seed] = oracle.spent if len(oracle.charged) == len(table.ids) else None
        ref = e3[seed]
        mine = [[s, c] for s, c in trace if s <= 100 * FULL_RUN_EPOCHS]
        theirs = [[int(s), c] for s, c in ref["trace"]]
        mine_charges = []
        total = 0
        for ch in oracle.charges:
            total += ch[2]
            if total > 100 * FULL_RUN_EPOCHS:
                break
            mine_charges.append([ch[0], int(ch[1]), int(ch[2]), ch[3], int(ch[4])])
        ok_t = mine == theirs
        ok_c = mine_charges == [[c[0], int(c[1]), int(c[2]), c[3], int(c[4])] for c in ref["charges"]]
        ok_n = float(ref["noise_sd"]) == float(noise)
        check["seeds"] += 1
        check["trace_equal"] &= ok_t
        check["charges_equal"] &= ok_c
        check["noise_equal"] &= ok_n
        if not (ok_t and ok_c and ok_n):
            check["mismatched_seeds"].append(seed)

    def regret(seed: int, budget: float) -> tuple[float, bool, bool]:
        value, cid = regret_from_trace(traces[seed], table, budget, fallback, seed)
        heldout = table.heldout_value(cid, seed)[1] if cid else True
        capped = exhausted[seed] is not None and exhausted[seed] <= budget
        return value, heldout, capped

    base = {}
    for b in BUDGETS:
        vals = [regret(s, b * FULL_RUN_EPOCHS) for s in SEEDS]
        arr = np.array([v[0] for v in vals])
        base[b] = arr
    random_regret = {str(b): {"mean_sd_const": float(base[b].mean() / const), "mean_sd_exact": float(base[b].mean() / sd_exact),
                              "heldout_share": float(np.mean([regret(s, b * FULL_RUN_EPOCHS)[1] for s in SEEDS]))}
                     for b in BUDGETS}

    arms_out = {}
    for name, arm in sg.items():
        delta = {}
        for b in BUDGETS:
            delta[str(b)] = {}
            for k in KS:
                x = budgets[(name, b, k)]
                ext = [regret(s, x) for s in SEEDS]
                diff = base[b] - np.array([v[0] for v in ext])
                low, high = bootstrap(diff / const)
                delta[str(b)][str(k)] = {
                    "budget_epochs": x, "budget_fre": x / FULL_RUN_EPOCHS, "extra_fre": arm["S_g"] / (FULL_RUN_EPOCHS * k),
                    "delta_sd_const": float(diff.mean() / const), "delta_sd_exact": float(diff.mean() / sd_exact),
                    "boot_low": low, "boot_high": high,
                    "capped_seeds": int(sum(v[2] for v in ext)),
                    "heldout_share_at_extended": float(np.mean([v[1] for v in ext])),
                    "per_seed_diff_mse": diff.tolist(),
                }
        d_const = {str(k): float(np.mean([delta[str(b)][str(k)]["delta_sd_const"] for b in BUDGETS])) for k in KS}
        d_exact = {str(k): float(np.mean([delta[str(b)][str(k)]["delta_sd_exact"] for b in BUDGETS])) for k in KS}
        monotone = {str(b): all(delta[str(b)][str(KS[i])]["delta_sd_const"] >= delta[str(b)][str(KS[i + 1])]["delta_sd_const"]
                                for i in range(len(KS) - 1)) for b in BUDGETS}
        arms_out[name] = {**arm, "delta": delta, "D_const": d_const, "D_exact": d_exact,
                          "monotone_nonincreasing_in_K": monotone,
                          "D_monotone_nonincreasing_in_K": all(d_const[str(KS[i])] >= d_const[str(KS[i + 1])] for i in range(len(KS) - 1)),
                          "negative_delta": [f"b={b},K={k}" for b in BUDGETS for k in KS if delta[str(b)][str(k)]["delta_sd_const"] < 0]}
    return {"horizon": horizon, "rows": len(rows), "configs": len(table.ids), "sd_constant": const, "sd_exact": sd_exact,
            "noise_sd": noise, "scoring": "held out" if target == "ILI" else "in-sample (ETTh1, one-seed incumbents)",
            "max_budget_epochs": max_budget, "replay_budget_epochs": replay_budget, "max_budget_fre": max_budget / FULL_RUN_EPOCHS,
            "exhausted_seeds": sum(v is not None for v in exhausted.values()),
            "e3_check": check, "random_regret": random_regret, "arms": arms_out}


def advantages() -> dict:
    analysis = json.loads((ROOT / "results" / "e4b" / "analysis.json").read_text())
    rows = {r["name"]: r for r in analysis["descriptive"]}
    out = {}
    for target, h in TARGETS.items():
        src = SOURCE[target]
        const = SD_CONST[target]
        out[target] = {}
        name = f"{target} T{h} grpo_league2_from_{src} vs random fresh@25+50"
        pi = rows[name]["paired_interval"]
        out[target][f"grpo_league2_from_{src}"] = {"row": name, "raw": {"value": -pi["mean_diff"], "low": -pi["high"], "high": -pi["low"]}}
        name = f"{target} T{h} random vs grpo_league_e4_from_{src} fresh@25+50"
        pi = rows[name]["paired_interval"]
        out[target][f"grpo_league_e4_from_{src}"] = {"row": name, "raw": {"value": pi["mean_diff"], "low": pi["low"], "high": pi["high"]}}
        for arm, entry in out[target].items():
            entry["sd_const"] = {k: v / const for k, v in entry["raw"].items()}
            entry["label"] = "different endpoint, same unit"
    return out


def sentence(u: float, d: dict[str, float]) -> dict:
    if u < d["100"]:
        flag = [k for k in KS[:-1] if u >= d[str(k)]]
        return {"sentence": SENT_BELOW, "reached_K": [], "flag_nonmonotone_case": bool(flag), "flag_K": flag}
    reached = [k for k in KS if u >= d[str(k)]]
    return {"sentence": "reaches the in-table break-even at K = " + ", ".join(str(k) for k in reached)
            + " (different endpoints, descriptive)", "reached_K": reached, "flag_nonmonotone_case": False, "flag_K": []}


def job_records_folder() -> Path:
    found = []
    for path in sorted((ROOT / "results").iterdir()):
        if path.is_dir() and any(re.match(r"^rl-\d{8}-\d{6}-", p.name) for p in path.iterdir() if p.is_dir()):
            found.append(path)
    if len(found) != 1:
        raise SystemExit(f"expected one job-record folder, found {len(found)}")
    return found[0]


def su_accounting() -> tuple[dict, dict]:
    folder = job_records_folder()
    jobs = {}
    for sub in sorted(folder.iterdir()):
        if not (sub.is_dir() and re.match(r"^rl-\d{8}-\d{6}-", sub.name)):
            continue
        files = sorted(sub.glob("*_verify.json"))
        if len(files) != 1:
            raise SystemExit(f"{sub.name}: {len(files)} verify files")
        rec = json.loads(files[0].read_text())
        jobs[sub.name] = {"su_used": float(rec["su_used"]), "verdict": rec.get("verdict"), "hardware": "hpc"}
    policies: dict[str, list[tuple[str, str]]] = {}
    secrets = {"hosts": set(), "backends": set(), "prefixes": set()}
    for target, h in TARGETS.items():
        for path in sorted(glob.glob(str(ROOT / "results" / "e4b" / "search" / f"{target}_T{h}" / "*" / "training.jsonl"))):
            for line in Path(path).read_text().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                match = JOB_RE.search(rec["adapter"])
                job = match.group(0)
                run_name = rec["job"]["run_name"]
                arm = re.sub(r"_seed\d+$", "", run_name)
                policies.setdefault(job, []).append((target, arm, run_name))
                host = str(rec.get("env", {}).get("host", ""))
                if "." in host:
                    secrets["hosts"].add(host.split(".", 1)[1])
                backend = str(rec.get("env", {}).get("backend", ""))
                if backend:
                    secrets["backends"].add(backend)
                prefix = rec["adapter"][: match.start()].rstrip("/")
                if prefix:
                    secrets["prefixes"].add(prefix)
    for job, info in jobs.items():
        trained = policies.get(job, [])
        info["policies"] = len(trained)
        info["su_per_policy"] = info["su_used"] / len(trained) if trained else None
        info["trained_e4b_policy"] = bool(trained)
    per_arm = {}
    for job, trained in policies.items():
        if job not in jobs:
            raise SystemExit(f"{job}: no verified job record")
        for target, arm, _ in trained:
            entry = per_arm.setdefault(f"{target}:{arm}", {"policies": 0, "su_share": 0.0, "jobs": {}})
            entry["policies"] += 1
            entry["su_share"] += jobs[job]["su_per_policy"]
            entry["jobs"][job] = entry["jobs"].get(job, 0) + 1
    for entry in per_arm.values():
        entry["mean_su_per_policy"] = entry["su_share"] / entry["policies"]
    secrets["folder"] = {folder.name}
    return {"jobs": jobs, "per_arm": per_arm, "hardware": "hpc"}, secrets


def privacy_check(secrets: dict) -> dict:
    """Do files this branch added or changed since origin/main contain any sensitive string? Strings are not echoed."""
    names = subprocess.run(["git", "diff", "--name-only", "origin/main...HEAD"], cwd=ROOT, capture_output=True, text=True,
                           check=True).stdout.split()
    scratch = "/".join(["", "scratch", ""])
    strings = {"job_record_folder_name": sorted(secrets["folder"]), "host_domain": sorted(secrets["hosts"]),
               "cluster_path_prefix": sorted(secrets["prefixes"]), "backend_name": sorted(secrets["backends"]),
               "scratch_path": [scratch]}
    result = {}
    for name in names:
        path = ROOT / name
        if not path.exists():
            result[name] = "deleted"
            continue
        text = path.read_text(errors="replace")
        low = text.lower()
        hits = {kind: sum(low.count(s.lower()) for s in values) for kind, values in strings.items()}
        # also report lines added by this branch that carry a hit (the strings themselves are not written)
        diff = subprocess.run(["git", "diff", "origin/main...HEAD", "--", name], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout
        added = "\n".join(l[1:] for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++")).lower()
        added_hits = {kind: sum(added.count(s.lower()) for s in values) for kind, values in strings.items()}
        result[name] = {"hits_in_file": hits, "hits_in_lines_added_by_branch": added_hits}
    return result


def compare(mine: dict) -> dict:
    """Value-by-value comparison with the builder's results/ablations/AB7-breakeven.json (written after main())."""
    theirs = json.loads((ROOT / "results" / "ablations" / "AB7-breakeven.json").read_text())
    diffs: list[tuple[str, float]] = []
    mismatches: list[str] = []

    def num(label: str, a, b) -> None:
        if a is None or b is None:
            if a is not b:
                mismatches.append(f"{label}: mine {a!r} vs theirs {b!r}")
            return
        d = abs(float(a) - float(b))
        diffs.append((label, d))

    def same(label: str, a, b) -> None:
        if a != b:
            mismatches.append(f"{label}: mine {a!r} vs theirs {b!r}")

    for target, h in TARGETS.items():
        mt, tt = mine["tables"][target], theirs["tables"][f"{target}_T{h}"]
        const = SD_CONST[target]
        same(f"{target}.configs", mt["configs"], tt["configs"])
        num(f"{target}.noise_sd", mt["noise_sd"], tt["noise_sd"])
        num(f"{target}.table_seed_sd", mt["sd_exact"], tt["table_seed_sd"])
        num(f"{target}.pooled_seed_sd", const, tt["pooled_seed_sd"])
        same(f"{target}.replayed_to_epochs", mt["replay_budget_epochs"], tt["replayed_to_epochs"])
        same(f"{target}.e3_check.noise_sd_equal", mt["e3_check"]["noise_equal"], tt["e3_check"]["noise_sd_equal"])
        same(f"{target}.e3_check.seeds", mt["e3_check"]["seeds"], tt["e3_check"]["seeds"])
        same(f"{target}.e3_check.trace_equal(mine)", mt["e3_check"]["trace_equal"] and mt["e3_check"]["charges_equal"], True)
        same(f"{target}.e3_check.prefix_full_runs", 100, tt["e3_check"]["trace_prefix_equal_to_full_runs"])
        for b in BUDGETS:
            num(f"{target}.random_search.{b}", mt["random_regret"][str(b)]["mean_sd_const"], tt["random_search"][str(b)]["regret_sd"])
        same(f"{target}.arm_set", sorted(mt["arms"]), sorted(tt["arms"]))
        for arm, ma in mt["arms"].items():
            ta = tt["arms"][arm]
            num(f"{target}.{arm}.s_g", ma["S_g"], ta["s_g"])
            same(f"{target}.{arm}.study", ma["family"], ta["study"])
            for b in BUDGETS:
                for k in KS:
                    m, t = ma["delta"][str(b)][str(k)], ta["delta_star"][str(b)][str(k)]
                    p = f"{target}.{arm}.delta[{b}][{k}]"
                    num(p + ".delta", m["delta_sd_const"], t["delta"])
                    num(p + ".budget_epochs", m["budget_epochs"], t["budget_epochs"])
                    num(p + ".budget_full_runs", m["budget_fre"], t["budget_full_runs"])
                    num(p + ".extra_full_runs", m["extra_fre"], t["extra_full_runs"])
                    same(p + ".capped_seeds", m["capped_seeds"], t["capped_seeds"])
                    num(p + ".heldout_share", m["heldout_share_at_extended"], t["heldout_share"])
                    num(p + ".interval_low", m["boot_low"], t["interval_info"]["low"])
                    num(p + ".interval_high", m["boot_high"], t["interval_info"]["high"])
                    num(p + ".regret_at_b_sd", mt["random_regret"][str(b)]["mean_sd_const"], t["regret_at_b_sd"])
                    per_seed = np.array(m["per_seed_diff_mse"]) / const
                    num(p + ".per_seed(max)", 0.0, float(np.max(np.abs(per_seed - np.array(t["per_seed"])))))
                    num(p + ".regret_at_budget_sd", mt["random_regret"][str(b)]["mean_sd_const"] - m["delta_sd_const"],
                        t["regret_at_budget_sd"])
            for k in KS:
                num(f"{target}.{arm}.D[{k}]", ma["D_const"][str(k)], ta["d_mean_over_b"][str(k)])
            if arm in mine["advantages"][target]:
                madv, tadv = mine["advantages"][target][arm], ta["advantage"]
                same(f"{target}.{arm}.advantage.row", madv["row"], tadv["row"])
                same(f"{target}.{arm}.advantage.label", madv["label"], tadv["label"])
                for key in ("value", "low", "high"):
                    num(f"{target}.{arm}.advantage.raw.{key}", madv["raw"][key], tadv["raw_mse"][key])
                    num(f"{target}.{arm}.advantage.sd.{key}", madv["sd_const"][key], tadv["sd_units"][key])
                ms, ts = mine["sentences"][target][arm], ta["sentence"]
                same(f"{target}.{arm}.sentence.text", ms["sentence"], ts["text"])
                same(f"{target}.{arm}.sentence.reached", ms["reached_K"], ts["reached"])
                same(f"{target}.{arm}.sentence.flag", ms["flag_K"], ts["not_monotone_flag"])
                num(f"{target}.{arm}.sentence.u", ms["U"], ts["u"])
                for k in KS:
                    num(f"{target}.{arm}.sentence.d[{k}]", ms["D"][str(k)], ts["d"][str(k)])
            else:
                same(f"{target}.{arm}.advantage(none)", None, ta.get("advantage"))
                same(f"{target}.{arm}.sentence(none)", None, ta.get("sentence"))
            # SU per policy by arm (E4b arms only; E4 has no SU)
            key = f"{target}:{re.sub(r'_from_', '_', arm)}"
            if key in mine["su"]["per_arm"]:
                mp, tp = mine["su"]["per_arm"][key], ta["su"]
                same(f"{target}.{arm}.su.policies", mp["policies"], tp["policies"])
                same(f"{target}.{arm}.su.jobs", mp["jobs"], tp["jobs"])
                num(f"{target}.{arm}.su.su_per_policy", mp["mean_su_per_policy"], tp["su_per_policy"])
                tper = theirs["su"]["per_arm"][f"{target}_T{h}"][arm]
                num(f"{target}.{arm}.su.per_arm_block", mp["mean_su_per_policy"], tper["su_per_policy"])
                same(f"{target}.{arm}.su.per_arm_block.jobs", mp["jobs"], tper["jobs"])
            else:
                same(f"{target}.{arm}.su(none)", None, ta.get("su"))
    same("su.job_ids", sorted(mine["su"]["jobs"]), sorted(theirs["su"]["jobs"]))
    for job, mj in mine["su"]["jobs"].items():
        tj = theirs["su"]["jobs"][job]
        num(f"su.{job}.su", mj["su_used"], tj["su"])
        same(f"su.{job}.policies", mj["policies"], tj["policies_trained"])
        num(f"su.{job}.su_per_policy", mj["su_per_policy"], tj.get("su_per_policy"))
    same("su.hardware", "hpc", theirs["su"]["hardware"])
    git_hash = theirs["provenance"]["git_hash"]
    largest = max(diffs, key=lambda x: x[1])
    return {"values_compared": len(diffs), "exact_or_structural_checks_failed": mismatches,
            "largest_abs_difference": {"field": largest[0], "abs_diff": largest[1]},
            "nonzero_differences": sorted([[f, d] for f, d in diffs if d > 0], key=lambda x: -x[1])[:20],
            "provenance_git_hash": git_hash, "provenance_dirty": git_hash.endswith("-dirty"),
            "provenance_ledger_items_read": theirs["provenance"]["ledger"]["items_read"],
            "provenance_ledger_rows": {k: v["rows"] for k, v in theirs["provenance"]["ledger"]["by_table"].items()},
            "mine_ledger_rows": {f"{t}_T{h}": mine["tables"][t]["rows"] for t, h in TARGETS.items()}}


def robustness(out: dict) -> dict:
    """Descriptive only. Margins U - D(K) at both units; and, for information, how often a joint seed bootstrap of
    D(K) (the same resampled search seeds for b = 25 and 50; 4,000 draws, default_rng(0)) would change the sentence."""
    res = {}
    for target in TARGETS:
        const = SD_CONST[target]
        res[target] = {}
        for arm, s in out["sentences"][target].items():
            delta = out["tables"][target]["arms"][arm]["delta"]
            per = {k: np.mean([np.array(delta[str(b)][str(k)]["per_seed_diff_mse"]) for b in BUDGETS], axis=0) / const
                   for k in KS}
            rng = np.random.default_rng(0)
            idx = rng.integers(0, 30, (4000, 30))
            boot = {k: per[k][idx].mean(axis=1) for k in KS}
            u = s["U"]
            texts = []
            for i in range(4000):
                texts.append(sentence(u, {str(k): float(boot[k][i]) for k in KS})["sentence"])
            share_same = float(np.mean([t == s["sentence"] for t in texts]))
            edge = min(KS, key=lambda k: abs(u - s["D"][str(k)]))
            res[target][arm] = {"sentence": s["sentence"], "U": u, "D": s["D"],
                                "U_minus_D100": u - s["D"]["100"], "edge_K": edge, "U_minus_D_edge": u - s["D"][str(edge)],
                                "exact_sd": {"U_minus_D100": s["exact_sd"]["U_minus_D"]["100"],
                                             "sentence_changes": s["changes_with_exact_sd"]},
                                "info_seed_bootstrap_share_same_sentence": share_same}
    # cross-check random search's regret against E3's own summary.json (exact SD there)
    e3 = {}
    for target, h in TARGETS.items():
        summ = json.loads((ROOT / "results" / "search" / "E3" / f"{target}_T{h}" / "summary.json").read_text())
        rnd = summ["methods"]["random"]
        e3[target] = {str(b): {"e3_summary_mean_sd_exact": rnd[str(b)]["mean_sd"],
                               "mine_mean_sd_exact": out["tables"][target]["random_regret"][str(b)]["mean_sd_exact"],
                               "abs_diff": abs(rnd[str(b)]["mean_sd"] - out["tables"][target]["random_regret"][str(b)]["mean_sd_exact"]),
                               "e3_heldout_share": rnd[str(b)].get("heldout_share"),
                               "mine_heldout_share": out["tables"][target]["random_regret"][str(b)]["heldout_share"]}
                     for b in BUDGETS}
    return {"sentences": res, "random_vs_e3_summary": e3}


def md_check() -> dict:
    """Process check only (after the independent values): the committed .md equals the builder's generator on the committed JSON."""
    sys.path.insert(0, str(ROOT / "scripts" / "ablations"))
    import breakeven  # noqa: E402  (imported only here, for summary_md)
    committed = json.loads((ROOT / "results" / "ablations" / "AB7-breakeven.json").read_text())
    md = (ROOT / "results" / "ablations" / "AB7-breakeven.md").read_text()
    regenerated = breakeven.summary_md(committed)
    return {"md_equals_generator_output": regenerated == md,
            "md_same_lines_ignoring_order": sorted(regenerated.splitlines()) == sorted(md.splitlines()),
            "note": "the JSON is written with sort_keys, the .md from the in-memory dict, so table rows can differ in order only"}


def own_files_clean(secrets: dict) -> dict:
    """The verifier's own files carry none of the sensitive strings (checked, never echoed)."""
    strings = [s.lower() for values in secrets.values() for s in values] + ["/".join(["", "scratch", ""])]
    result = {}
    for path in sorted(Path(__file__).resolve().parent.iterdir()):
        if path.is_file():
            text = path.read_text(errors="replace").lower()
            result[path.name] = not any(s in text for s in strings)
    return result


def main() -> int:
    sg, sg_checks = s_g()
    adv = advantages()
    out = {"sg_check_league_e4_equals_diagnosis": sg_checks, "tables": {}, "advantages": adv, "sentences": {}}
    for target in TARGETS:
        out["tables"][target] = replay_table(target, sg[target])
        print(target, "replayed", flush=True)
    for target in TARGETS:
        arms = out["tables"][target]["arms"]
        out["sentences"][target] = {}
        for arm, entry in adv[target].items():
            d_const = arms[arm]["D_const"]
            d_exact = arms[arm]["D_exact"]
            u_const = entry["sd_const"]["high"]
            u_exact = entry["raw"]["high"] / out["tables"][target]["sd_exact"]
            s_const = sentence(u_const, d_const)
            s_exact = sentence(u_exact, d_exact)
            out["sentences"][target][arm] = {
                **s_const, "U": u_const, "D": d_const,
                "U_minus_D": {k: u_const - v for k, v in d_const.items()},
                "exact_sd": {**s_exact, "U": u_exact, "D": d_exact, "U_minus_D": {k: u_exact - v for k, v in d_exact.items()}},
                "changes_with_exact_sd": s_const["sentence"] != s_exact["sentence"],
            }
    su, secrets = su_accounting()
    out["su"] = su
    out["privacy"] = privacy_check(secrets)
    out["comparison"] = compare(out)
    out["robustness"] = robustness(out)
    out["md_check"] = md_check()
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print("own files clean:", own_files_clean(secrets))
    print(json.dumps(out["robustness"], indent=1))
    print(json.dumps(out["md_check"]))
    print(json.dumps({k: v for k, v in out["comparison"].items() if k != "nonzero_differences"}, indent=1))
    print("wrote", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
