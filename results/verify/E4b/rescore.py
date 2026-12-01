"""Independent re-score of E4b (verifier). Imports nothing from the repo's leaguetst package or scripts.

Reads: docs/e4b_registration.json, results/ledger.jsonl (items E1 and PICK_E4B only, plus PICK for a count),
the registered runs folders, starts.jsonl/errors.jsonl, and for comparison docs/claims/E4b.json and
results/e4b/analysis.json and results/ablations/AB7-headroom.json. Writes only into this scratch folder.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

WT = Path("/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning/.claude/worktrees/agent-a9239ab6172aeee2a")
OUT = Path(__file__).resolve().parent
EPOCHS_PER_RUN = 30
BUDGETS = (25, 50)
FRESH = (4001, 4002)
RESAMPLES, BOOT_SEED = 4000, 0
ALPHA = 0.05
MIN_PAIRS = 5

reg = json.loads((WT / "docs/e4b_registration.json").read_text())

# ---------------------------------------------------------------- ledger
ledger = defaultdict(list)
item_counts = Counter()
with open(WT / "results/ledger.jsonl") as fh:
    for line in fh:
        if not line.strip():
            continue
        r = json.loads(line)
        item_counts[r["item"]] += 1
        if r["item"] in ("E1", "PICK_E4B"):
            ledger[(r["item"], r["dataset"], int(r["horizon"]))].append(r)

checks: dict = {"ledger": {}}


def build_table(rows):
    finite = [float(r["best_val_mse"]) for r in rows if math.isfinite(float(r["best_val_mse"]))]
    penalty = 10.0 * max(finite)
    best, epochs, revin = defaultdict(dict), defaultdict(dict), {}
    for r in rows:
        b = float(r["best_val_mse"])
        best[r["config_id"]][int(r["seed"])] = b if math.isfinite(b) else penalty
        epochs[r["config_id"]][int(r["seed"])] = max(1, int(r["epochs_run"]))
        revin[r["config_id"]] = bool(r["model_config"]["instance_norm"])
        # the id's n-digit must agree with the model config
        m = re.search(r"n([01])[im]$", r["config_id"])
        assert m and bool(int(m.group(1))) == revin[r["config_id"]], r["config_id"]
    true = {c: float(np.mean(list(s.values()))) for c, s in best.items()}
    return {"best": best, "epochs": epochs, "revin": revin, "true": true, "penalty": penalty}


def fresh_values(rows):
    by = defaultdict(dict)
    dup = 0
    for r in rows:
        key = int(r["seed"])
        if key in by[r["config_id"]]:
            dup += 1
        by[r["config_id"]][key] = float(r["best_val_mse"])
    bad_seed = sum(1 for c in by.values() for s in c if s not in FRESH)
    nonfinite = sum(1 for c in by.values() for v in c.values() if not math.isfinite(v))
    out = {c: (v[FRESH[0]] + v[FRESH[1]]) / 2.0 for c, v in by.items() if all(s in v for s in FRESH)}
    incomplete = [c for c, v in by.items() if not all(s in v for s in FRESH)]
    return out, {"configs": len(by), "complete": len(out), "incomplete": incomplete, "duplicate_rows": dup,
                 "non_fresh_seed_rows": bad_seed, "non_finite": nonfinite}


# ---------------------------------------------------------------- runs
def read_runs(folder: Path):
    runs = []
    for f in sorted(folder.rglob("*_runs.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                runs.append(json.loads(line))
    return runs


def drawn(seeds_sorted, run_seed, cid):
    h = hashlib.sha256(f"{run_seed}:{cid}".encode()).hexdigest()
    return seeds_sorted[int(h[:12], 16) % len(seeds_sorted)]


def noise(run_seed, cid, sd):
    if sd <= 0:
        return 0.0
    h = hashlib.sha256(f"noise:{run_seed}:{cid}".encode()).hexdigest()
    return float(np.random.default_rng(int(h[:15], 16)).normal(0.0, sd))


def rebuild_trace(run, table):
    """Incumbent after every full-fidelity lookup, from the run's charges and the E1 table (independent of the
    stored trace). Returns the trace and a list of problems."""
    seed, sd = int(run["seed"]), float(run.get("noise_sd", 0.0) or 0.0)
    spent, vals, trace, problems = 0, {}, [], []
    for cid, oseed, extra, kind, read_epoch in run["charges"]:
        seeds = table["best"][cid]
        if oseed != drawn(sorted(seeds), seed, cid):
            problems.append(f"{cid} drew seed {oseed}")
        spent += extra
        ep = table["epochs"][cid][oseed]
        is_full = kind == "full" or (kind == "partial" and read_epoch >= ep)
        if kind == "full" and extra != ep:
            problems.append(f"{cid} full charged {extra} vs epochs_run {ep}")
        if is_full and cid not in vals:
            v = table["best"][cid][oseed]
            if sd > 0 and len(seeds) == 1:
                v = max(v + noise(seed, cid, sd), 1e-9)
            vals[cid] = v
            best_v = min(vals.values())
            inc = next(c for c in vals if vals[c] == best_v)  # first inserted among ties, as dict min does
            trace.append((spent, inc))
    if spent != run.get("spent", spent):
        problems.append(f"spent {spent} vs logged {run.get('spent')}")
    return trace, problems


def pick(trace, budget_runs):
    limit = budget_runs * EPOCHS_PER_RUN
    inc = None
    prev = -1
    for spent, cid in trace:
        assert spent >= prev, "trace not monotone"
        prev = spent
        if spent <= limit:
            inc = cid
        else:
            break
    return inc or None


# ---------------------------------------------------------------- statistics (own implementations)
def signflip_exact(d):
    d = np.asarray(d, float)
    n = len(d)
    sums = np.zeros(1)
    for x in d:
        sums = np.concatenate([sums + x, sums - x])
    obs = abs(d.sum())
    tol = 1e-12 * max(1.0, obs / n) * n
    p = float(np.mean(np.abs(sums) >= obs - tol))
    p_strict = float(np.mean(np.abs(sums) >= obs * (1 - 1e-9)))
    return p, p_strict


def boot(d, order=None):
    d = np.asarray(d, float)
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(d), (RESAMPLES, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def holm(pvals: dict):
    order = sorted(pvals, key=lambda k: pvals[k])
    m, ok, out = len(order), True, {}
    for i, k in enumerate(order):
        ok = ok and pvals[k] <= ALPHA / (m - i)
        out[k] = ok
    return out


# ---------------------------------------------------------------- per target
TRAIN_RE = re.compile(r"^grpo_(.+)_(ILI|ETTh1)_seed(\d+)$")
SEARCH_RE = re.compile(r"^(.+):(\d+)$")

targets = {}
for t, spec in reg["targets"].items():
    h, src = spec["horizon"], spec["source"]
    setting = f"{t}_T{h}"
    table = build_table(ledger[("E1", t, h)])
    fresh, fresh_info = fresh_values(ledger[("PICK_E4B", t, h)])
    devices = Counter(f"{r.get('device')}|{r.get('gpu')}" for r in ledger[("PICK_E4B", t, h)])
    checks["ledger"][t] = {"E1_rows": len(ledger[("E1", t, h)]), "E1_configs": len(table["best"]),
                           "PICK_E4B_rows": len(ledger[("PICK_E4B", t, h)]), "fresh": fresh_info,
                           "pick_e4b_devices": dict(devices)}
    folders = {}
    runs_by_method = {}
    dup = []
    for m, arm in spec["arms"].items():
        if arm["dir"] not in folders:
            folders[arm["dir"]] = read_runs(WT / arm["dir"])
        sel = {}
        for r in folders[arm["dir"]]:
            if r["method"] != m:
                continue
            s = int(r["seed"])
            if s in sel:
                dup.append(f"{m} seed {s}")
            sel[s] = r
        runs_by_method[m] = {s: r for s, r in sel.items() if s in arm["seeds"]}
    # failed / retried (E4b arms only)
    base = WT / "results/e4b/search" / setting
    errors = [json.loads(l) for f in sorted(base.rglob("errors.jsonl")) for l in f.read_text().splitlines() if l.strip()]
    starts = Counter()
    start_kinds = Counter()
    for f in sorted(base.rglob("starts.jsonl")):
        for l in f.read_text().splitlines():
            if l.strip():
                e = json.loads(l)
                start_kinds[e["kind"]] += 1
                if e["kind"] == "train":
                    starts[e["run_name"]] += 1
    bad = defaultdict(set)
    retried = defaultdict(set)
    for e in errors:
        for name in e.get("run_names", []):
            mt, ms = TRAIN_RE.match(name), SEARCH_RE.match(name)
            if mt:
                bad[f"grpo_{mt.group(1)}_from_{mt.group(2)}"].add(int(mt.group(3)) - 100)
            elif ms:
                bad[ms.group(1)].add(int(ms.group(2)))
    for name, k in starts.items():
        mt = TRAIN_RE.match(name)
        if mt and k > 1:
            m = f"grpo_{mt.group(1)}_from_{mt.group(2)}"
            retried[m].add(int(mt.group(3)) - 100)
            bad[m].add(int(mt.group(3)) - 100)
    # endpoints, with trace rebuild
    endpoints, picks, trace_problems = {}, {}, defaultdict(list)
    for m, runs in runs_by_method.items():
        endpoints[m], picks[m] = {}, {}
        for s, r in runs.items():
            rebuilt, probs = rebuild_trace(r, table)
            stored = [tuple(x) for x in r["trace"]]
            p_stored = [pick(stored, b) for b in BUDGETS]
            p_rebuilt = [pick(rebuilt, b) for b in BUDGETS]
            if probs:
                trace_problems[m].append(f"seed {s}: " + "; ".join(probs[:3]))
            if p_stored != p_rebuilt:
                trace_problems[m].append(f"seed {s}: pick from stored trace {p_stored} vs rebuilt {p_rebuilt}")
            if rebuilt != stored:
                trace_problems[m].append(f"seed {s}: stored trace differs from rebuilt (len {len(stored)} vs {len(rebuilt)})")
            picks[m][s] = p_stored
            if all(p is not None and p in fresh for p in p_stored):
                endpoints[m][s] = (fresh[p_stored[0]] + fresh[p_stored[1]]) / 2.0
    # target prefers instance norm on? top 100 configs by table mean
    ranked = sorted(sorted(table["true"]), key=lambda c: table["true"][c])
    good_revin = float(np.mean([table["revin"][c] for c in ranked[:100]])) > 0.5
    # revin share of full lookups per run
    revin_share = {}
    for m, runs in runs_by_method.items():
        revin_share[m] = {}
        for s, r in runs.items():
            full = [c[0] for c in r["charges"] if c[3] == "full"]
            if full:
                revin_share[m][s] = float(np.mean([table["revin"][c] for c in full]))
    targets[t] = {"setting": setting, "src": src, "table": table, "fresh": fresh, "runs": runs_by_method,
                  "endpoints": endpoints, "picks": picks, "bad": bad, "retried": retried, "errors": len(errors),
                  "starts": dict(start_kinds), "max_train_starts": max(starts.values()) if starts else 0,
                  "duplicates": dup, "trace_problems": {k: v[:5] + ([f"... {len(v)} total"] if len(v) > 5 else [])
                                                        for k, v in trace_problems.items()},
                  "good_revin": good_revin, "revin_share": revin_share}
    checks.setdefault("runs", {})[t] = {
        "counts": {m: len(r) for m, r in runs_by_method.items()},
        "endpoint_counts": {m: len(v) for m, v in endpoints.items()},
        "errors_jsonl_entries": len(errors), "start_kinds": dict(start_kinds),
        "max_train_starts_per_policy": targets[t]["max_train_starts"], "duplicate_runs": dup,
        "retried": {m: sorted(v) for m, v in retried.items()}, "failed_or_retried": {m: sorted(v) for m, v in bad.items()},
        "trace_problems": targets[t]["trace_problems"], "target_prefers_revin_on": good_revin}


def compare(entry, family=None):
    t, a, b, seeds = entry["dataset"], entry["method"], entry["baseline"], entry["seeds"]
    T = targets[t]
    va = {s: v for s, v in T["endpoints"].get(a, {}).items() if s in seeds}
    vb = {s: v for s, v in T["endpoints"].get(b, {}).items() if s in seeds}
    common = sorted(set(va) & set(vb))
    out = {"name": entry["name"], "family": family, "pairs": len(common), "seeds": common}
    if len(common) < MIN_PAIRS:
        out.update({"not_run": True, "p": 1.0})
        return out
    x = np.array([va[s] for s in common])
    y = np.array([vb[s] for s in common])
    d = x - y
    p, p_strict = signflip_exact(d)
    lo, hi = boot(d)
    out.update({"mean_a": float(x.mean()), "mean_b": float(y.mean()), "mean_diff": float(d.mean()), "low": lo, "high": hi,
                "p": p, "p_strict_tolerance": p_strict, "negative_pairs": int((d < 0).sum()),
                "wilcoxon_p": float(wilcoxon(x, y).pvalue) if np.any(d != 0) else 1.0,
                "a_values": x.tolist(), "b_values": y.tolist()})
    if family:
        bad_a, bad_b = T["bad"].get(a, set()), T["bad"].get(b, set())
        ta = {s: (None if s in bad_a else va.get(s)) for s in seeds}
        tb = {s: (None if s in bad_b else vb.get(s)) for s in seeds}
        obs = [v for v in list(ta.values()) + list(tb.values()) if v is not None]
        worst, best = max(obs), min(obs)
        wa = np.array([worst if ta[s] is None else ta[s] for s in seeds])
        wb = np.array([best if tb[s] is None else tb[s] for s in seeds])
        wd = wa - wb
        wp, _ = signflip_exact(wd)
        out["worst_case"] = {"imputed_test": sorted(s for s, v in ta.items() if v is None),
                             "imputed_comparator": sorted(s for s, v in tb.items() if v is None),
                             "diff": float(wd.mean()), "p": wp}
    return out


claims = [compare(e, e["family"]) for e in reg["claims"]]
for fam, size in reg["families"].items():
    members = [c for c in claims if c["family"] == fam]
    assert len(members) == size, (fam, len(members), size)
    rej = holm({c["name"]: c["p"] for c in members})
    wrej = holm({c["name"]: c.get("worst_case", {}).get("p", 1.0) for c in members})
    for c in members:
        c["holm_reject"] = bool(rej[c["name"]]) and not c.get("not_run")
        c["win"] = bool(c["holm_reject"] and c["mean_a"] < c["mean_b"] and c["high"] < 0) if not c.get("not_run") else False
        c["loss_L"] = bool(c["holm_reject"] and c["low"] > 0) if not c.get("not_run") else False
        if "worst_case" in c:
            c["worst_case"]["holm_reject"] = bool(wrej[c["name"]])
            c["worst_case"]["win"] = bool(wrej[c["name"]] and c["worst_case"]["diff"] < 0)

descriptive = [compare(e) for e in reg["descriptive"]]

# ---------------------------------------------------------------- mechanism predictions (B7, N14)
def n14(lo, hi, sign):
    if sign == "+":
        return "supported" if lo > 0 else ("refuted" if hi < 0 else "undecided")
    return "supported" if hi < 0 else ("refuted" if lo > 0 else "undecided")


mech = {}
for t, T in targets.items():
    src = T["src"]
    base = T["revin_share"]["qwen_prompted_v2"]
    out = {"target_prefers_revin_on": T["good_revin"]}
    for m, higher in ((f"grpo_league2_from_{src}", T["good_revin"]), (f"grpo_norelabel2_from_{src}", not T["good_revin"]),
                      (f"grpo_league_e4_from_{src}", None)):
        share = T["revin_share"].get(m, {})
        both = sorted(set(share) & set(base))
        d = np.array([share[s] - base[s] for s in both])
        lo, hi = boot(d)
        # the committed analysis pairs in shard-file order (seeds 0,1,10,...,19,2,...,9): same mean, the bootstrap
        # interval depends on the order, so report it too
        lex = sorted(both, key=lambda s: str(s))
        dl = np.array([share[s] - base[s] for s in lex])
        lo_l, hi_l = boot(dl)
        row = {"pairs": len(both), "mean_diff": float(d.mean()), "low": lo, "high": hi,
               "low_shardorder": lo_l, "high_shardorder": hi_l,
               "mean_share_arm": float(np.mean([share[s] for s in both])),
               "mean_share_qwen_v2": float(np.mean([base[s] for s in both]))}
        if higher is not None:
            sign = "+" if higher else "-"
            row.update({"predicted_sign": sign, "class": n14(lo, hi, sign) if len(both) >= MIN_PAIRS else "undecided",
                        "class_shardorder": n14(lo_l, hi_l, sign)})
        out[f"{m} minus qwen_prompted_v2"] = row
    mech[t] = out

# ---------------------------------------------------------------- comparison with the committed outputs
committed = json.loads((WT / "docs/claims/E4b.json").read_text())["claims"]
analysis = json.loads((WT / "results/e4b/analysis.json").read_text())
cmap = {c["name"]: c for c in committed}
amap = {c["name"]: c for c in analysis["claims"]}
dmap = {c["name"]: c for c in analysis["descriptive"]}
diffs = []
for c in claims:
    k = cmap[c["name"]]
    assert amap[c["name"]] == k
    row = {"name": c["name"]}
    if c.get("not_run") or k.get("not_run"):
        row["note"] = f"not_run mine {c.get('not_run')} committed {k.get('not_run')}"
    else:
        row.update({
            "seeds_equal": c["seeds"] == k["seeds"],
            "values_maxabs": float(max(np.max(np.abs(np.array(c["a_values"]) - k["a_values"])),
                                       np.max(np.abs(np.array(c["b_values"]) - k["b_values"])))),
            "mean_diff": abs(c["mean_diff"] - k["paired_interval"]["mean_diff"]),
            "low": abs(c["low"] - k["paired_interval"]["low"]), "high": abs(c["high"] - k["paired_interval"]["high"]),
            "p": abs(c["p"] - k["p"]), "holm_equal": c["holm_reject"] == k["rejected_after_holm"],
            "win_equal": c["win"] == k["claims_win"],
            "wc_diff": abs(c["worst_case"]["diff"] - k["worst_case"]["diff"]), "wc_p": abs(c["worst_case"]["p"] - k["worst_case"]["p"]),
            "wc_holm_equal": c["worst_case"]["holm_reject"] == k["worst_case"]["rejected_after_holm"],
            "wc_win_equal": c["worst_case"]["win"] == k["worst_case"]["win"],
            "wc_imputed_equal": (c["worst_case"]["imputed_test"] == k["worst_case"]["failed_or_missing"]["test"]
                                 and c["worst_case"]["imputed_comparator"] == k["worst_case"]["failed_or_missing"]["comparator"]),
            "negative_pairs_equal": c["negative_pairs"] == k["negative_pairs"],
            "wilcoxon_p": abs(c["wilcoxon_p"] - k["wilcoxon_p"]),
        })
    diffs.append(row)
ddiffs = []
for c in descriptive:
    k = dmap[c["name"]]
    if c.get("not_run") or k.get("not_run"):
        ddiffs.append({"name": c["name"], "note": f"not_run mine {c.get('not_run')} committed {k.get('not_run')}"})
        continue
    ddiffs.append({"name": c["name"], "seeds_equal": c["seeds"] == k["seeds"],
                   "mean_diff": abs(c["mean_diff"] - k["paired_interval"]["mean_diff"]),
                   "low": abs(c["low"] - k["paired_interval"]["low"]), "high": abs(c["high"] - k["paired_interval"]["high"]),
                   "p": abs(c["p"] - k["p"])})
mdiffs = {}
for t in mech:
    mp = analysis["targets"][t]["mechanism_predictions"]
    mdiffs[t] = {}
    for key, row in mech[t].items():
        if key == "target_prefers_revin_on":
            mdiffs[t][key] = {"mine": row, "committed": mp.get(key)}
            continue
        if key not in mp:
            mdiffs[t][key] = "absent in committed (descriptive only)"
            continue
        k = mp[key]
        mdiffs[t][key] = {"n": (row["pairs"], k["n"]), "mean_diff": abs(row["mean_diff"] - k["mean_diff"]),
                          "low_numeric_order": abs(row["low"] - k["low"]), "high_numeric_order": abs(row["high"] - k["high"]),
                          "low_shard_order": abs(row["low_shardorder"] - k["low"]), "high_shard_order": abs(row["high_shardorder"] - k["high"]),
                          "predicted_sign_equal": row["predicted_sign"] == k["predicted_sign"],
                          "committed_interval": [k["low"], k["high"]]}

result = {"claims": claims, "descriptive": descriptive, "mechanism_predictions": mech, "checks": checks,
          "diff_vs_committed": {"claims": diffs, "descriptive": ddiffs, "mechanism": mdiffs},
          "ledger_item_counts": {k: item_counts[k] for k in ("E1", "PICK", "PICK_E4B")}}
(OUT / "rescore.json").write_text(json.dumps(result, indent=1, default=str) + "\n")

# console summary
for c in claims:
    if c.get("not_run"):
        print(f"{c['name']}: NOT RUN")
        continue
    w = c["worst_case"]
    print(f"{c['name'][:70]:70s} n{c['pairs']:2d} {c['mean_diff']:+.4f} [{c['low']:+.4f},{c['high']:+.4f}] p {c['p']:.4g} "
          f"holm {int(c['holm_reject'])} win {int(c['win'])} L {int(c['loss_L'])} | wc {w['diff']:+.4f} p {w['p']:.4g} "
          f"holm {int(w['holm_reject'])} win {int(w['win'])}")
print()
for t, m in mech.items():
    print(t, json.dumps(m, default=str))
print()
for row in diffs:
    print(json.dumps(row))
print(json.dumps(checks, indent=1, default=str)[:4000])
