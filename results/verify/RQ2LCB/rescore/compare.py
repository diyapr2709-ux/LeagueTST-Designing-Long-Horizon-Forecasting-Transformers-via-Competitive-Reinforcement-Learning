# Item 2 of the RQ2-LCB re-score: compare the verifier's per-task re-score (rescore_tasks.py output) with
# results/rq2lcb/per_task.json, compute every across-task quantity independently (A41 with note 1) and compare
# it with results/rq2lcb/summary.json.
# Usage: python compare.py RESCORE_DIR OUT_JSON
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import indep_core as ic  # noqa: E402

ROOT = ic.ROOT
CFG = json.loads((ROOT / "configs" / "rq2lcb.json").read_text())
METHODS = ("regularized_evolution", "tpe")
FAMILY = {"T1": ("regularized_evolution", "matched"), "T2": ("tpe", "matched"),
          "T3": ("regularized_evolution", "plain"), "T4": ("tpe", "plain")}
READS = {"regularized_evolution": ("T3", "T1"), "tpe": ("T4", "T2")}


class Diff:
    """Maximum absolute difference per named quantity, and every discrete mismatch."""

    def __init__(self):
        self.max, self.mism, self.count = {}, [], {}

    def num(self, name, a, b):
        a, b = float(a), float(b)
        if math.isnan(a) and math.isnan(b):
            d = 0.0
        elif math.isinf(a) or math.isinf(b):
            d = 0.0 if a == b else math.inf
        else:
            d = abs(a - b)
        self.max[name] = max(self.max.get(name, 0.0), d)
        self.count[name] = self.count.get(name, 0) + 1

    def eq(self, name, a, b, where=""):
        self.count[name] = self.count.get(name, 0) + 1
        if a != b:
            self.mism.append({"quantity": name, "where": where, "developer": a, "verifier": b})


def task_value(runs):
    if len(runs) < CFG["refusals"]["min_scored_runs"]:
        return None
    v = {"search": {}, "comparison": {"matched": {}, "plain": {}}, "diff": {"matched": {}, "plain": {}},
         "runs": len(runs)}
    for m in ic.METRICS:
        v["search"][m] = float(np.mean([r["search"][m] for r in runs]))
        for kind in ("matched", "plain"):
            v["comparison"][kind][m] = float(np.mean([r[kind][m] for r in runs]))
            v["diff"][kind][m] = float(np.mean([r["search"][m] - r[kind][m] for r in runs]))
    return v


def quantiles(x):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return None
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return {"min": float(x.min()), "q1": float(q1), "median": float(med), "q3": float(q3), "max": float(x.max()),
            "mean": float(x.mean()), "n": int(len(x))}


def direction(hl, w):
    if hl["estimate"] != 0:
        return 1 if hl["estimate"] > 0 else -1
    null = w["n_nonzero"] * (w["n_nonzero"] + 1) / 4
    return 1 if w["t_plus"] > null else (-1 if w["t_plus"] < null else 0)


def summarise(values: dict[str, dict], order: list[str]) -> dict:
    """values[task][method] -> task value (or None). All across-task statistics, the verifier's own code."""
    out = {"tests": {}, "non_inferiority": {}, "spread": {}, "readings": {}, "descriptive": {}}

    def diffs(method, kind, metric):
        d = [values[t][method]["diff"][kind][metric] for t in order if values[t].get(method)]
        return [x for x in d if math.isfinite(x)]

    p = {}
    for name, (method, kind) in FAMILY.items():
        d = diffs(method, kind, "tau_true")
        w = ic.wilcoxon_exact(d)
        hl = ic.hodges_lehmann(d, 0.95)
        out["tests"][name] = {"n_tasks": len(d), "wilcoxon": w, "hl95": hl, "direction": direction(hl, w),
                              "bootstrap_mean": ic.task_bootstrap(d, CFG["statistics"]["task_bootstrap"]["n_resamples"],
                                                                  CFG["statistics"]["task_bootstrap"]["seed"])}
        p[name] = w["p"] if d else 1.0
    h = ic.holm(p, CFG["statistics"]["holm_alpha"])
    for name in FAMILY:
        out["tests"][name].update(h[name])
    for method in METHODS:
        d = diffs(method, "matched", "tau_true")
        hl = ic.hodges_lehmann(d, CFG["statistics"]["non_inferiority_level"])
        out["non_inferiority"][method] = {"hl": hl, "shown": bool(hl["low"] > -CFG["statistics"]["non_inferiority_margin"])}
        # narrowness word (note 1, R3)
        r = []
        for t in order:
            v = values[t].get(method)
            if not v:
                continue
            a, b = v["search"]["label_sd"], v["comparison"]["plain"]["label_sd"]
            if math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0:
                r.append(a / b)
        lr = [math.log(x) for x in r]
        hl = ic.hodges_lehmann(lr, 0.95)
        word = "narrower than" if hl["high"] < 0 else ("wider than" if hl["low"] > 0 else "not shown to be narrower than")
        out["spread"][method] = {"n_tasks": len(r), "median_label_sd_ratio": float(np.median(r)), "log_ratio_hl95": hl,
                                 "ratio_interval": [math.exp(hl["low"]), math.exp(hl["high"])], "word": word,
                                 "narrower": word == "narrower than"}
        out["descriptive"][method] = {}
        for m in ic.METRICS:
            own = [values[t][method]["search"][m] for t in order if values[t].get(method)]
            own = [x for x in own if math.isfinite(x)]
            e = {"search_quantiles": quantiles(own)}
            for kind in ("matched", "plain"):
                dd = diffs(method, kind, m)
                e[kind] = {"hl95": ic.hodges_lehmann(dd, 0.95), "n_below_zero": int(sum(x < 0 for x in dd)),
                           "quantiles": quantiles(dd)}
            out["descriptive"][method][m] = e
    for method in METHODS:
        plain_t, matched_t = READS[method]
        P, M = out["tests"][plain_t], out["tests"][matched_t]
        ni = out["non_inferiority"][method]["shown"]
        plain_drop = P["reject"] and P["direction"] < 0
        matched_drop = M["reject"] and M["direction"] < 0
        holding = []
        if plain_drop and ni:
            holding.append("plain_drop_with_matched_non_inferiority")
        if plain_drop and not ni and not M["reject"]:
            holding.append("plain_drop_unresolved")
        if matched_drop:
            holding.append("matched_drop")
        if not P["reject"]:
            holding.append("no_plain_rejection")
        for tname, T in ((plain_t, P), (matched_t, M)):
            if T["reject"] and T["direction"] >= 0:
                holding.append(f"rejection_search_higher_{tname}")
        if M["reject"]:
            sel = "matched_drop" if matched_drop else f"rejection_search_higher_{matched_t}"
        elif plain_drop:
            sel = "plain_drop_with_matched_non_inferiority" if ni else "plain_drop_unresolved"
        elif P["reject"]:
            sel = f"rejection_search_higher_{plain_t}"
        else:
            sel = "no_plain_rejection"
        ek = out["descriptive"][method]["tau_epoch_k"]["matched"]["hl95"]
        out["readings"][method] = {
            "holding": holding, "selected": sel, "plain_drop": plain_drop, "matched_drop": matched_drop,
            "non_inferiority_shown": ni, "matched_drop_within_margin": matched_drop and ni,
            "epoch_k_matched_interval_below_zero": bool(ek["high"] < 0),
            "range_restriction_form": plain_drop and ni and out["spread"][method]["word"] == "narrower than",
            "plain_test": plain_t, "matched_test": matched_t}
    n = sum(1 for t in order if any(values[t].get(m) for m in METHODS))
    eff = 0.955
    out["power_planning"] = {"n": n,
                             "detectable_sd_at_0_05": (norm.ppf(0.975) + norm.ppf(0.8)) / math.sqrt(n * eff),
                             "detectable_sd_at_0_0125": (norm.ppf(1 - 0.0125 / 2) + norm.ppf(0.8)) / math.sqrt(n * eff)}
    return out


def compare_summary(dev, mine, D: Diff, tag):
    for name in FAMILY:
        a, b = dev["tests"][name], mine["tests"][name]
        D.eq(f"{tag}.test.n_tasks", a["n_tasks"], b["n_tasks"], name)
        for k in ("n", "n_nonzero", "n_zero", "ties"):
            D.eq(f"{tag}.wilcoxon.{k}", a["wilcoxon"][k], b["wilcoxon"][k], name)
        D.num(f"{tag}.wilcoxon.t_plus", a["wilcoxon"]["t_plus"], b["wilcoxon"]["t_plus"])
        D.num(f"{tag}.wilcoxon.p", a["wilcoxon"]["p"], b["wilcoxon"]["p"])
        D.num(f"{tag}.p_holm", a["p_holm"], b["p_holm"])
        D.eq(f"{tag}.reject", a["reject"], b["reject"], name)
        D.eq(f"{tag}.direction", a["direction"], b["direction"], name)
        for k in ("estimate", "low", "high", "coverage"):
            D.num(f"{tag}.hl95.{k}", a["hl95"][k], b["hl95"][k])
        for k in ("mean", "low", "high"):
            D.num(f"{tag}.bootstrap.{k}", a["bootstrap_mean"][k], b["bootstrap_mean"][k])
    for method in METHODS:
        a, b = dev["non_inferiority"][method], mine["non_inferiority"][method]
        for k in ("estimate", "low", "high", "coverage"):
            D.num(f"{tag}.hl975.{k}", a["hl"][k], b["hl"][k])
        D.eq(f"{tag}.non_inferiority.shown", a["shown"], b["shown"], method)
        a, b = dev["spread"][method], mine["spread"][method]
        D.eq(f"{tag}.spread.n_tasks", a["n_tasks"], b["n_tasks"], method)
        D.num(f"{tag}.spread.median_ratio", a["median_label_sd_ratio"], b["median_label_sd_ratio"])
        for k in ("estimate", "low", "high"):
            D.num(f"{tag}.spread.log_ratio_hl95.{k}", a["log_ratio_hl95"][k], b["log_ratio_hl95"][k])
        for i in (0, 1):
            D.num(f"{tag}.spread.ratio_interval", a["ratio_interval"][i], b["ratio_interval"][i])
        D.eq(f"{tag}.spread.word", a["word"], b["word"], method)
        D.eq(f"{tag}.spread.narrower", a["narrower"], b["narrower"], method)
        a, b = dev["readings"][method], mine["readings"][method]
        for k in ("selected", "plain_drop", "matched_drop", "non_inferiority_shown", "matched_drop_within_margin",
                  "epoch_k_matched_interval_below_zero", "range_restriction_form", "plain_test", "matched_test"):
            D.eq(f"{tag}.readings.{k}", a[k], b[k], method)
        D.eq(f"{tag}.readings.holding(set)", sorted(a["holding"]), sorted(b["holding"]), method)
        for m in ic.METRICS:
            a, b = dev["descriptive"][method][m], mine["descriptive"][method][m]
            for k in ("min", "q1", "median", "q3", "max", "mean"):
                D.num(f"{tag}.descriptive.search_quantiles", a["search_quantiles"][k], b["search_quantiles"][k])
            D.eq(f"{tag}.descriptive.search_n", a["search_quantiles"]["n"], b["search_quantiles"]["n"], f"{method}.{m}")
            for kind in ("matched", "plain"):
                for k in ("estimate", "low", "high"):
                    D.num(f"{tag}.descriptive.hl95", a[kind]["hl95"][k], b[kind]["hl95"][k])
                D.eq(f"{tag}.descriptive.n_below_zero", a[kind]["n_below_zero"], b[kind]["n_below_zero"],
                     f"{method}.{m}.{kind}")
                for k in ("min", "q1", "median", "q3", "max", "mean"):
                    D.num(f"{tag}.descriptive.diff_quantiles", a[kind]["quantiles"][k], b[kind]["quantiles"][k])
                D.eq(f"{tag}.descriptive.diff_n", a[kind]["quantiles"]["n"], b[kind]["quantiles"]["n"], f"{method}.{m}")
    for k in ("n", "detectable_sd_at_0_05", "detectable_sd_at_0_0125"):
        D.num(f"{tag}.power_planning.{k}", dev["power_planning"][k], mine["power_planning"][k])


def main(rescore_dir, out_path):
    pt = json.loads((ROOT / "results" / "rq2lcb" / "per_task.json").read_text())
    sm = json.loads((ROOT / "results" / "rq2lcb" / "summary.json").read_text())
    order = CFG["tasks"]["names"]
    D = Diff()
    mine_values, dev_values, searches_rerun = {}, {}, []
    for task in order:
        f = Path(rescore_dir) / f"{task}.json"
        dev = pt["tasks"][task]
        dev_values[task] = {m: dev["methods"][m]["value"] for m in METHODS}
        if not f.exists():
            D.mism.append({"quantity": "missing verifier task file", "where": task})
            continue
        me = json.loads(f.read_text())
        searches_rerun.append(task)
        for k in ("k", "n_eligible", "n_ids", "n_pool", "train_ids_sha256"):
            D.eq(f"task.{k}", dev[k], me[k], task)
        for k in ("seed_sd", "param_count_tau_train", "param_count_sign", "lw_3seed_coincidence_share"):
            D.num(f"task.{k}", dev[k], me[k])
        for kk in ("1", "2", "3"):
            D.num("task.k_taus", dev["k_taus"][kk], me["k_taus"][kk])
        D.eq("task.k_vs_summary", sm["k"][task], me["k"], task)
        D.num("task.seed_sd_vs_summary", sm["seed_sd"][task], me["seed_sd"])
        D.eq("task.n_eligible_vs_summary", sm["n_eligible"][task], me["n_eligible"], task)
        D.num("task.coincidence_vs_summary", sm["lw_3seed_coincidence_share"][task], me["lw_3seed_coincidence_share"])
        D.eq("task.preflight_nonpositive", 0, me["preflight_nonpositive"], task)
        D.eq("task.preflight_cube_ok", True, me["preflight_cube_ok"], task)
        D.eq("task.permutation_forms_agree", True, me["perm_forms_agree"], task)
        D.eq("task.no_test_array", [], [a for a in me["arrays"] if "test" in a.lower()], task)
        mine_values[task] = {}
        for m in METHODS:
            drs, mrs = dev["methods"][m]["runs"], me["methods"][m]["runs"]
            D.eq("method.scored_runs", len(drs), len(mrs), f"{task}.{m}")
            D.eq("method.skipped_runs", len(dev["methods"][m]["skipped_runs"]), len(me["methods"][m]["skipped"]),
                 f"{task}.{m}")
            for a, b in zip(drs, mrs):
                w = f"{task}.{m}.seed{a['seed']}"
                D.eq("run.seed", a["seed"], b["seed"], w)
                for k in ("n", "looked_up", "set_ids_sha256", "matched_draws_sha256", "plain_draws_sha256"):
                    D.eq(f"run.{k}", a[k], b[k], w)
                acct = b["accounting"]
                D.eq("run.oracle_accounting", True, acct["spent"] == 5000 and acct["charges"] == 100
                     and acct["distinct"] == 100 and acct["all_50"], w)
                D.num("run.R_closed_vs_enumeration", 0.0, b["R_enum_diff"])
                for kind in ("search", "matched", "plain"):
                    for q in ic.METRICS:
                        D.num(f"run.{kind}.{q}", a[kind][q], b[kind][q])
            v = task_value(mrs)
            mine_values[task][m] = v
            dv = dev["methods"][m]["value"]
            D.eq("method.missing", dev["methods"][m]["missing"] is None, v is not None, f"{task}.{m}")
            if v and dv:
                D.eq("method.value_runs", dv["runs"], v["runs"], f"{task}.{m}")
                for q in ic.METRICS:
                    D.num("value.search", dv["search"][q], v["search"][q])
                    for kind in ("matched", "plain"):
                        D.num(f"value.comparison.{kind}", dv["comparison"][kind][q], v["comparison"][kind][q])
                        D.num(f"value.diff.{kind}", dv["diff"][kind][q], v["diff"][kind][q])
    full = len(searches_rerun) == len(order)
    if full:
        mine_sum = summarise(mine_values, order)
        compare_summary(sm, mine_sum, D, "independent")
    dev_sum = summarise(dev_values, order)  # the verifier's statistics on the developer's per-task values
    compare_summary(sm, dev_sum, D, "stats_on_dev_values")
    D.eq("summary.n_tasks_with_value", sm["n_tasks_with_value"],
         {m: sum(1 for t in order if dev_values[t].get(m)) for m in METHODS})
    res = {"tasks_rerun": len(searches_rerun), "all_searches_rerun": full, "n_compared": D.count,
           "max_abs_diff": D.max, "overall_max_abs_diff": max(D.max.values()) if D.max else None,
           "mismatches": D.mism,
           "verifier_summary": (mine_sum if full else None)}
    Path(out_path).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"tasks_rerun": res["tasks_rerun"], "overall_max_abs_diff": res["overall_max_abs_diff"],
                      "n_mismatches": len(D.mism)}, indent=1))
    for k in sorted(D.max):
        print(f"{k:60s} {D.max[k]:.3e}  (n={D.count[k]})")
    for x in D.mism[:40]:
        print("MISMATCH", x)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
