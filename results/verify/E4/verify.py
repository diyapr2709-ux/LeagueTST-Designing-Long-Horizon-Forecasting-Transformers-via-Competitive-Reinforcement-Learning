"""Independent re-score of docs/claims/E4.json (verifier, 29 Nov).

Written from docs/prereg_E4.md (A18, A20, A25, A26, A29, A30, 29 Nov note), docs/PLAN.md (A2, A3, A31, A32)
and the definitions read in scripts/replay.py, leaguetst/search/fresh.py and scripts/gates.py g4.
Imports none of scripts/replay.py, leaguetst/search/fresh.py, scripts/picks.py. My own code computes the
tables, pooled SDs, incumbents (checked against each run's own charges), held-out AUC, picks, fresh values,
permutation p-values (exact by meet-in-the-middle counting, and Monte Carlo with my own generator), Holm,
win decisions, bootstrap intervals, effect sizes and the backend sensitivity. leaguetst.search.replay and
leaguetst.eval.stats are imported only as a second, cross-checking computation.

Run:  .venv/bin/python -B -I <this file>
Writes only into this file's folder.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning")
OUT = Path(__file__).resolve().parent
EQ = 30                      # epochs per full-run equivalent (A3)
HEADLINE = (25, 50)
ALPHA = 0.05
FRESH = (4001, 4002)
MY_RNG = 20261129            # my own Monte Carlo generator seed (not the repo's 0)
N_MC = 1_000_000

# ----------------------------------------------------------------------------- inputs

LEDGER_ROWS = [json.loads(l) for l in (ROOT / "results/ledger.jsonl").read_text().splitlines() if l.strip()]


def ledger(item, dataset, horizon):
    return [r for r in LEDGER_ROWS if r["item"] == item and r["dataset"] == dataset and int(r["horizon"]) == horizon]


def read_runs(folder: Path) -> list[dict]:
    runs = []
    for path in sorted(folder.glob("*_runs.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                rec["_file"] = path.name
                runs.append(rec)
    return runs


# ----------------------------------------------------------------------------- my table

class MyTable:
    def __init__(self, rows):
        self.v: dict[str, dict[int, float]] = {}
        self.ep: dict[str, dict[int, int]] = {}
        self.problems = []
        for r in rows:
            cid, s, val = r["config_id"], int(r["seed"]), float(r["best_val_mse"])
            if not math.isfinite(val) or r.get("diverged"):
                self.problems.append(f"non-finite or diverged {cid} s{s}")
            if s in self.v.setdefault(cid, {}):
                self.problems.append(f"duplicate {cid} s{s}")
            self.v[cid][s] = val
            self.ep.setdefault(cid, {})[s] = int(r["epochs_run"])
        self.mean = {c: float(np.mean(list(s.values()))) for c, s in self.v.items()}
        most = max(len(s) for s in self.v.values())
        ref = {c: m for c, m in self.mean.items() if len(self.v[c]) == most}
        self.best_id = min(ref, key=ref.get)
        self.best = ref[self.best_id]
        self.most = most
        self.fallback = float(np.mean(list(self.mean.values())))   # no-incumbent value: the table mean

    def pooled_sd(self):
        multi = {c: s for c, s in self.v.items() if len(s) >= 2}
        leave = None
        if len(multi) < len(self.v) / 2:            # one-seed table (ETTh1): leave out the shared selection seed
            shared = set.intersection(*(set(s) for s in self.v.values()))
            leave = min(shared) if shared else None
        var = [np.var([x for t, x in s.items() if t != leave], ddof=1) for s in multi.values()
               if sum(t != leave for t in s) >= 2]
        return float(np.sqrt(np.mean(var))), len(var), leave


def my_drawn_seed(seeds, run_seed, cid):
    ordered = sorted(seeds)
    h = hashlib.sha256(f"{run_seed}:{cid}".encode()).hexdigest()
    return ordered[int(h[:12], 16) % len(ordered)]


def my_noise(run_seed, cid, sd):
    if sd <= 0:
        return 0.0
    h = hashlib.sha256(f"noise:{run_seed}:{cid}".encode()).hexdigest()
    return float(np.random.default_rng(int(h[:15], 16)).normal(0.0, sd))


def check_run(run, table: MyTable):
    """Rebuild the incumbent path from the run's own charges and the table (plus the fixed noise on one-seed
    configs); compare with the logged trace. Returns (seen seed per config, list of problems)."""
    problems, seen, observed, path = [], {}, {}, []
    spent = 0
    sd = float(run.get("noise_sd", 0.0))
    rs = int(run["seed"])
    for cid, seed, extra, kind, read_epoch in run["charges"]:
        seed, extra = int(seed), int(extra)
        if kind != "full":
            problems.append(f"non-full charge {cid}")
        if cid in seen:
            problems.append(f"{cid} charged twice")
        seen[cid] = seed
        if seed != my_drawn_seed(table.v[cid], rs, cid):
            problems.append(f"{cid}: charged seed {seed} is not the (run seed, config) draw")
        if extra != table.ep[cid][seed]:
            problems.append(f"{cid}: charged {extra}, ran {table.ep[cid][seed]}")
        spent += extra
        val = table.v[cid][seed]
        if sd > 0 and len(table.v[cid]) == 1:
            val = max(val + my_noise(rs, cid, sd), 1e-9)
        observed[cid] = val
        inc = min(observed, key=observed.get)
        path.append((spent, inc))
    trace = [(int(s), c) for s, c in run["trace"]]
    if trace != path:
        n_bad = sum(a != b for a, b in zip(trace, path)) + abs(len(trace) - len(path))
        problems.append(f"trace differs from rebuilt path at {n_bad} rows")
    if spent != int(run["spent"]) or spent > 100 * EQ:
        problems.append(f"spent {spent} vs logged {run['spent']}")
    return seen, problems


def incumbent_at(trace, budget_epochs):
    inc = None
    for s, c in trace:
        if int(s) <= budget_epochs:
            inc = c
        else:
            break
    return inc


def my_auc(run, table: MyTable, sigma, seen):
    regs = []
    for b in range(1, 101):
        inc = incumbent_at(run["trace"], b * EQ)
        if inc is None:
            regs.append(table.fallback - table.best)
            continue
        others = [x for s, x in table.v[inc].items() if s != seen[inc]]
        held = float(np.mean(others)) if others else table.mean[inc]
        regs.append(held - table.best)
    return float(np.mean(regs)) / sigma


# ----------------------------------------------------------------------------- my tests

def subset_sums(v, j):
    if j == 0:
        return np.zeros(1)
    if j > len(v):
        return np.zeros(0)
    idx = np.array(list(itertools.combinations(range(len(v)), j)), dtype=np.int64)
    return v[idx].sum(axis=1)


def exact_perm(a, b):
    """Exact two-sided permutation p of mean(a) - mean(b) over all C(n, k) relabellings, by meet-in-the-middle
    counting of k-subset sums (no enumeration of the full set)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    x = np.concatenate([a, b])
    n, k = len(x), len(a)
    obs = a.mean() - b.mean()
    tot = x.sum()
    c = abs(obs) - 1e-12 * max(1.0, abs(obs))
    slope = 1.0 / k + 1.0 / (n - k)
    s_hi = (c + tot / (n - k)) / slope
    s_lo = (-c + tot / (n - k)) / slope
    eps = 1e-12 * max(1.0, abs(tot))
    half_a, half_b = x[: n // 2], x[n // 2:]
    lo = hi = 0
    for j in range(k + 1):
        sa = subset_sums(half_a, j)
        sb = np.sort(subset_sums(half_b, k - j))
        if sa.size == 0 or sb.size == 0:
            continue
        lo += int(np.searchsorted(sb, s_lo + eps - sa, side="right").sum())
        hi += int((sb.size - np.searchsorted(sb, s_hi - eps - sa, side="left")).sum())
    total = math.comb(n, k)
    if obs == 0:
        return 1.0, total
    return (lo + hi) / total, total


def mc_perm(a, b, n=N_MC, seed=MY_RNG, stat="diff"):
    """Monte Carlo two-sided permutation p with my own generator; stat 'diff' (mean difference) or 'welch'."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    x = np.concatenate([a, b])
    N, k = len(x), len(a)
    rng = np.random.Generator(np.random.PCG64(seed))

    def welch(xa, xb):
        va = xa.var(axis=-1, ddof=1) / xa.shape[-1]
        vb = xb.var(axis=-1, ddof=1) / xb.shape[-1]
        return (xa.mean(axis=-1) - xb.mean(axis=-1)) / np.sqrt(np.maximum(va + vb, 1e-300))

    if stat == "diff":
        obs = a.mean() - b.mean()
    else:
        obs = float(welch(a[None], b[None])[0])
    tol = 1e-12 * max(1.0, abs(obs))
    hits, done, chunk = 0, 0, 50_000
    while done < n:
        m = min(chunk, n - done)
        idx = np.argsort(rng.random((m, N)), axis=1)
        xa, xb = x[idx[:, :k]], x[idx[:, k:]]
        st = xa.mean(axis=1) - xb.mean(axis=1) if stat == "diff" else welch(xa, xb)
        hits += int((np.abs(st) >= abs(obs) - tol).sum())
        done += m
    return (hits + 1) / (n + 1)


def my_holm(pvals: dict[str, float]):
    order = sorted(pvals, key=lambda k: pvals[k])
    m = len(order)
    out, going = {}, True
    for i, name in enumerate(order):
        going = going and pvals[name] <= ALPHA / (m - i)
        out[name] = {"p": pvals[name], "threshold": ALPHA / (m - i), "rank": i + 1, "reject": going}
    return out


def welch_t(a, b):
    from math import erf
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    t = (a.mean() - b.mean()) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    try:
        from scipy import stats as st
        p = float(2 * st.t.sf(abs(t), df))
    except Exception:
        p = float(2 * (1 - 0.5 * (1 + erf(abs(t) / math.sqrt(2)))))
    return {"t": float(t), "df": float(df), "p": p}


def boot_unpaired(a, b, n=20000, seed=7):
    rng = np.random.Generator(np.random.PCG64(seed))
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a[rng.integers(0, len(a), (n, len(a)))].mean(1) - b[rng.integers(0, len(b), (n, len(b)))].mean(1)
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def boot_paired(da, n=20000, seed=8):
    rng = np.random.Generator(np.random.PCG64(seed))
    da = np.asarray(da, float)
    d = da[rng.integers(0, len(da), (n, len(da)))].mean(1)
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


# ----------------------------------------------------------------------------- main

def main():
    report = {"inputs": {}, "checks": {}, "claims": [], "families": {}, "wins": {}, "notes": []}
    claims = json.loads((ROOT / "docs/claims/E4.json").read_text())["claims"]
    report["inputs"]["claims_sha256"] = hashlib.sha256((ROOT / "docs/claims/E4.json").read_bytes()).hexdigest()
    report["inputs"]["ledger_sha256"] = hashlib.sha256((ROOT / "results/ledger.jsonl").read_bytes()).hexdigest()

    # cross-check library (second computation only)
    sys.path.insert(0, str(ROOT))
    from leaguetst.eval.stats import holm as lib_holm, permutation_test as lib_perm
    from leaguetst.search.replay import Table as LibTable, regret_from_trace, no_incumbent_value, FULL_RUN_EPOCHS
    assert FULL_RUN_EPOCHS == EQ

    tables, sigmas, libtables = {}, {}, {}
    for ds, h in (("ILI", 24), ("ETTh1", 336)):
        rows = ledger("E1", ds, h)
        t = MyTable(rows)
        sd, n_sd, leave = t.pooled_sd()
        lt = LibTable(rows)
        tables[ds], sigmas[ds], libtables[ds] = t, sd, lt
        report["checks"][f"table_{ds}"] = {
            "rows": len(rows), "configs": len(t.v), "problems": t.problems,
            "seed_counts": dict(Counter(len(s) for s in t.v.values())),
            "my_pooled_sd": sd, "configs_in_sd": n_sd, "left_out_seed": leave,
            "lib_seed_sd": lt.seed_sd(), "sd_abs_diff": abs(sd - lt.seed_sd()),
            "best_id": t.best_id, "best_mean": t.best, "lib_best_id": lt.best_id, "lib_best_true": lt.best_true,
            "fallback_table_mean": t.fallback, "lib_fallback": no_incumbent_value(lt)}

    # ---------------- ILI AUC (held-out regret, pooled SD units)
    ili_dir = ROOT / "results/search/E4/ILI_T24"
    ili_runs = read_runs(ili_dir)
    ili_vals, ili_problems = defaultdict(dict), []
    lib_auc_maxdiff = 0.0
    grid = range(EQ, 100 * EQ + 1, EQ)
    for run in ili_runs:
        if float(run.get("noise_sd", 0)) != 0.0:
            ili_problems.append(f"{run['method']} s{run['seed']}: noise_sd {run['noise_sd']} on ILI")
        seen, probs = check_run(run, tables["ILI"])
        ili_problems += [f"{run['method']} s{run['seed']}: {p}" for p in probs]
        v = my_auc(run, tables["ILI"], sigmas["ILI"], seen)
        if int(run["seed"]) in ili_vals[run["method"]]:
            ili_problems.append(f"duplicate {run['method']} seed {run['seed']}")
        ili_vals[run["method"]][int(run["seed"])] = v
        lib = float(np.mean([regret_from_trace(run["trace"], libtables["ILI"], g, no_incumbent_value(libtables["ILI"]),
                                               int(run["seed"]))[0] for g in grid]) / libtables["ILI"].seed_sd())
        lib_auc_maxdiff = max(lib_auc_maxdiff, abs(lib - v))
    report["checks"]["ili_runs"] = {"runs": len(ili_runs), "per_method": {m: sorted(v) for m, v in ili_vals.items()},
                                    "problems": ili_problems, "max_abs_diff_vs_library_regret": lib_auc_maxdiff}

    # ---------------- ETTh1 picks and fresh values
    et_dir = ROOT / "results/search/E4/ETTh1_T336"
    et_runs = read_runs(et_dir)
    pick_rows = ledger("PICK", "ETTh1", 336)
    by_cfg = defaultdict(dict)
    dup_pick = []
    for r in pick_rows:
        key = int(r["seed"])
        if key in by_cfg[r["config_id"]]:
            dup_pick.append((r["config_id"], key))
        by_cfg[r["config_id"]][key] = r
    batch = {}
    for i in (1, 2, 3):
        for c in (ROOT / f"results/picks/ETTh1_T336_ids_{i}.txt").read_text().split():
            batch[c] = i
    et_problems, picks = [], defaultdict(dict)   # picks[method][seed] = {b: cid}
    for run in et_runs:
        seen, probs = check_run(run, tables["ETTh1"])
        et_problems += [f"{run['method']} s{run['seed']}: {p}" for p in probs]
        if abs(float(run.get("noise_sd", 0)) - sigmas["ETTh1"]) > 1e-12:
            et_problems.append(f"{run['method']} s{run['seed']}: noise_sd {run.get('noise_sd')} != pooled SD")
        if int(run["seed"]) in picks[run["method"]]:
            et_problems.append(f"duplicate {run['method']} seed {run['seed']}")
        picks[run["method"]][int(run["seed"])] = {b: incumbent_at(run["trace"], b * EQ) for b in (*HEADLINE, 100)}

    def fresh_of(cid):
        cell = by_cfg.get(cid, {})
        if cid is None or not all(s in cell for s in FRESH):
            return None
        return float(np.mean([float(cell[s]["best_val_mse"]) for s in FRESH]))

    def devices_of(cid):
        cell = by_cfg.get(cid, {})
        return tuple(cell[s].get("device") for s in FRESH if s in cell)

    et_methods = ["grpo_league_from_ILI", "grpo_none_from_ILI", "grpo_uniform_from_ILI", "portfolio_from_ILI",
                  "tpe_warm_from_ILI"]
    pick_table, missing = {}, []
    for m in et_methods:
        pick_table[m] = {}
        for s in sorted(picks[m]):
            pick_table[m][s] = {}
            for b in HEADLINE:
                cid = picks[m][s][b]
                fv = fresh_of(cid)
                if cid is None:
                    missing.append(f"{m} s{s} @{b}: no incumbent")
                elif fv is None:
                    missing.append(f"{m} s{s} @{b}: {cid} lacks PICK rows at 4001 and 4002")
                pick_table[m][s][b] = {"cid": cid, "fresh": fv, "devices": devices_of(cid), "batch": batch.get(cid),
                                       "gpu": tuple(by_cfg.get(cid, {}).get(t, {}).get("gpu") for t in FRESH)}
    report["checks"]["etth1_runs"] = {"runs": len(et_runs), "per_method": {m: sorted(picks[m]) for m in picks},
                                      "problems": et_problems, "picks_missing_fresh": missing,
                                      "duplicate_pick_rows": dup_pick, "pick_rows": len(pick_rows),
                                      "pick_devices": dict(Counter(r.get("device") for r in pick_rows))}

    # ---------------- per-claim re-score
    per_claim = {}
    for c in claims:
        src = c["source"]
        entry = {"name": c["name"], "family": c["family"], "file_p": c["p"], "file_claims_win": c.get("claims_win"),
                 "file_k7_fallback": c.get("k7_fallback"), "not_run": bool(c.get("not_run")), "metric": src["metric"]}
        if c.get("not_run"):
            entry.update({"my_p": 1.0, "values_ok": not c["a_values"] and not c["b_values"],
                          "baseline_runs_present": src["baseline"] in ili_vals or src["baseline"] in picks})
            per_claim[c["name"]] = entry
            continue
        if src["metric"] == "auc":
            a = [ili_vals[src["method"]][s] for s in sorted(ili_vals[src["method"]])]
            b = [ili_vals[src["baseline"]][s] for s in sorted(ili_vals[src["baseline"]])]
        else:
            bud = int(src["metric"].split("@")[1])
            a = [pick_table[src["method"]][s][bud]["fresh"] for s in sorted(pick_table[src["method"]])]
            b = [pick_table[src["baseline"]][s][bud]["fresh"] for s in sorted(pick_table[src["baseline"]])]
        same_len = len(a) == len(c["a_values"]) and len(b) == len(c["b_values"])
        maxdiff = max(np.max(np.abs(np.array(a) - np.array(c["a_values"]))),
                      np.max(np.abs(np.array(b) - np.array(c["b_values"])))) if same_len else float("inf")
        n = len(a) + len(b)
        p_exact, n_splits = exact_perm(a, b)
        entry.update({"n": [len(a), len(b)], "mean_a": float(np.mean(a)), "mean_b": float(np.mean(b)),
                      "diff": float(np.mean(a) - np.mean(b)), "max_abs_value_diff": float(maxdiff),
                      "my_p_exact": p_exact, "splits": n_splits,
                      "lib_p_on_my_values": lib_perm(np.array(a), np.array(b))["p"],
                      "a": a, "b": b})
        if math.comb(n, len(a)) > 250_000:
            entry["my_p_mc"] = mc_perm(a, b)
        entry["my_p"] = p_exact
        per_claim[c["name"]] = entry

    # ---------------- Holm per family of six, decisions, K7
    k7 = {ds: json.loads((ROOT / f"results/e3b/{f}.json").read_text())["k7_pass"]
          for ds, f in (("ILI", "ILI_T24"), ("ETTh1", "ETTh1_T336"))}
    report["checks"]["k7_pass"] = k7
    for fam in sorted({c["family"] for c in claims}):
        names = [c["name"] for c in claims if c["family"] == fam]
        h_mine = my_holm({nm: per_claim[nm]["my_p"] for nm in names})
        h_file = lib_holm({nm: per_claim[nm]["file_p"] for nm in names})
        report["families"][fam] = {"size": len(names), "holm": h_mine, "lib_holm_on_file_p": h_file}
        for nm in names:
            e = per_claim[nm]
            e["my_reject"] = h_mine[nm]["reject"]
            e["holm_rank"], e["holm_threshold"] = h_mine[nm]["rank"], h_mine[nm]["threshold"]
            e["lib_reject_on_file_p"] = h_file[nm]
            if e["not_run"]:
                e["my_win"], e["direction"] = False, "not run"
                continue
            lower = e["diff"] < 0
            e["direction"] = "league lower" if lower else "league higher"
            ds = "ILI" if e["metric"] == "auc" else "ETTh1"
            in_table = e["metric"] == "auc"
            e["k7_applies"] = in_table and not k7[ds]
            e["my_win"] = bool(e["my_reject"] and lower and not e["k7_applies"])
            e["k7_flag_ok"] = (bool(e["file_k7_fallback"]) == e["k7_applies"])
        for nm in names:
            e = per_claim[nm]
            e["claims_win_agrees"] = (bool(e["file_claims_win"]) == e["my_win"])

    report["claims"] = [{("my_" + k + "_values" if k in ("a", "b") else k): v for k, v in per_claim[c["name"]].items()} for c in claims]

    # ---------------- the two wins: rule 6, portfolio variation, validity, backend
    sigma_e = sigmas["ETTh1"]
    bridge = json.loads((ROOT / "results/picks/mps_bridge.json").read_text())["ETTh1"]
    for c in claims:
        if not c.get("claims_win"):
            continue
        e = per_claim[c["name"]]
        bud = int(e["metric"].split("@")[1])
        a, b = np.array(e["a"]), np.array(e["b"])
        league_seeds = sorted(pick_table["grpo_league_from_ILI"])
        port_seeds = sorted(pick_table["portfolio_from_ILI"])
        lo, hi = boot_unpaired(a, b)
        common = [s for s in league_seeds if s in port_seeds]
        dpair = [pick_table["grpo_league_from_ILI"][s][bud]["fresh"] - pick_table["portfolio_from_ILI"][s][bud]["fresh"]
                 for s in common]
        plo, phi = boot_paired(dpair)
        port_picks = Counter(pick_table["portfolio_from_ILI"][s][bud]["cid"] for s in port_seeds)
        league_picks = Counter(pick_table["grpo_league_from_ILI"][s][bud]["cid"] for s in league_seeds)
        # fresh-seed noise of the 2-seed means (fixed seeds 4001/4002): parametric two-level bootstrap
        rng = np.random.Generator(np.random.PCG64(11))
        cids_a = [pick_table["grpo_league_from_ILI"][s][bud]["cid"] for s in league_seeds]
        cids_b = [pick_table["portfolio_from_ILI"][s][bud]["cid"] for s in port_seeds]
        uniq = sorted(set(cids_a) | set(cids_b))
        pos = {u: i for i, u in enumerate(uniq)}
        fa = np.array([pos[x] for x in cids_a]); fb = np.array([pos[x] for x in cids_b])
        diffs2 = np.empty(20000)
        for r in range(20000):
            noise = rng.normal(0.0, sigma_e / math.sqrt(2), len(uniq))
            ia = rng.integers(0, len(a), len(a)); ib = rng.integers(0, len(b), len(b))
            diffs2[r] = (a[ia] + noise[fa[ia]]).mean() - (b[ib] + noise[fb[ib]]).mean()
        # A26/A29 worst case: grpo_league_from_ILI seed 9 retried (docs/STATE.md 24 Nov evening)
        worst = max(a.max(), b.max())
        a_wc = a.copy(); a_wc[league_seeds.index(9)] = worst
        # backend
        dev_a = Counter(pick_table["grpo_league_from_ILI"][s][bud]["devices"] for s in league_seeds)
        dev_b = Counter(pick_table["portfolio_from_ILI"][s][bud]["devices"] for s in port_seeds)
        mps_share_a = np.array([sum(d == "mps" for d in pick_table["grpo_league_from_ILI"][s][bud]["devices"]) / 2
                                for s in league_seeds])
        mps_share_b = np.array([sum(d == "mps" for d in pick_table["portfolio_from_ILI"][s][bud]["devices"]) / 2
                                for s in port_seeds])
        shifts = {}
        for label, d in (("bridge_mean", bridge["mean_diff"]), ("bridge_low", bridge["low"]), ("bridge_high", bridge["high"]),
                         ("plus_max_abs", bridge["max_abs_diff"]), ("minus_max_abs", -bridge["max_abs_diff"]),
                         ("plus_10x_max_abs", 10 * bridge["max_abs_diff"]), ("minus_10x_max_abs", -10 * bridge["max_abs_diff"])):
            # a backend offset d (MPS minus CUDA) is removed from every MPS row: value - d * share of MPS seeds
            aa, bb = a - d * mps_share_a, b - d * mps_share_b
            shifts[label] = {"offset": d, "diff": float(aa.mean() - bb.mean()), "p_mc": mc_perm(aa, bb, n=200_000, seed=MY_RNG + 5)}
        # adverse bound, not a consistent offset: league MPS rows up, portfolio MPS rows down by the bridge max |diff|
        aa = a + bridge["max_abs_diff"] * mps_share_a
        bb = b - bridge["max_abs_diff"] * mps_share_b
        adverse = {"diff": float(aa.mean() - bb.mean()), "p_mc": mc_perm(aa, bb, n=200_000, seed=MY_RNG + 6)}
        den = mps_share_a.mean() - mps_share_b.mean()
        breakeven = float(e["diff"] / den) if den != 0 else None
        report["wins"][c["name"]] = {
            "budget": bud, "seeds_league": league_seeds, "seeds_portfolio": port_seeds,
            "n": [len(a), len(b)],
            "mean_league": float(a.mean()), "mean_portfolio": float(b.mean()),
            "median_league": float(np.median(a)), "median_portfolio": float(np.median(b)),
            "sd_league": float(a.std(ddof=1)), "sd_portfolio": float(b.std(ddof=1)),
            "min_max_league": [float(a.min()), float(a.max())], "min_max_portfolio": [float(b.min()), float(b.max())],
            "all_league_below_all_portfolio": bool(a.max() < b.min()),
            "diff": float(a.mean() - b.mean()), "boot95_unpaired": [lo, hi],
            "effect_sd_units": float((a.mean() - b.mean()) / sigma_e),
            "boot95_unpaired_sd_units": [lo / sigma_e, hi / sigma_e], "sigma_etth1": sigma_e,
            "paired_seeds_0_9": {"seeds": common, "mean_diff": float(np.mean(dpair)), "boot95": [plo, phi]},
            "two_level_boot95_with_fresh_noise": [float(np.quantile(diffs2, 0.025)), float(np.quantile(diffs2, 0.975))],
            "portfolio_distinct_picks": dict(port_picks), "league_distinct_picks": dict(league_picks),
            "portfolio_distinct_values": sorted(set(np.round(b, 12))), "welch": welch_t(a, b),
            "studentized_perm_p_mc": mc_perm(a, b, n=200_000, seed=MY_RNG + 1, stat="welch"),
            "worst_case_A26_league_seed9": {"value": float(worst), "diff": float(a_wc.mean() - b.mean()),
                                            "p_exact": exact_perm(a_wc, b)[0]},
            "devices_league": {str(k): v for k, v in dev_a.items()}, "devices_portfolio": {str(k): v for k, v in dev_b.items()},
            "league_runs_on_mps_picks": int((mps_share_a > 0).sum()), "portfolio_runs_on_mps_picks": int((mps_share_b > 0).sum()),
            "bridge_etth1": {k: bridge[k] for k in ("pairs", "mean_diff", "low", "high", "max_abs_diff", "sd_of_diff",
                                                     "mean_diff_sd_units")},
            "backend_shift": shifts, "adverse_bound": adverse, "breakeven_uniform_offset": breakeven,
        }

    # per-method pick detail (for the report)
    report["pick_table"] = {m: {str(s): {str(b): v for b, v in d.items()} for s, d in v.items()} for m, v in pick_table.items()}
    report["ili_auc_values"] = {m: {str(s): v for s, v in d.items()} for m, d in ili_vals.items()}
    (OUT / "rescore.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=str) + "\n")

    # console summary
    print("tables", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "problems"} for k, v in report["checks"].items()
                                if k.startswith("table_")}, default=str))
    print("ILI problems", ili_problems[:5], "lib AUC max diff", lib_auc_maxdiff)
    print("ETTh1 problems", et_problems[:5], "missing", missing[:5], "dup PICK", dup_pick[:5])
    for c in claims:
        e = per_claim[c["name"]]
        print(f"{c['name'][:70]:70s} file_p {e['file_p']:.6g} my_p {e['my_p']:.6g} "
              f"mc {e.get('my_p_mc', float('nan')):.3g} lib {e.get('lib_p_on_my_values', float('nan')):.6g} "
              f"maxd {e.get('max_abs_value_diff', 0):.1e} rej {e['my_reject']} {e['direction']} "
              f"win {e['my_win']} file {e['file_claims_win']} agree {e['claims_win_agrees']} k7ok {e.get('k7_flag_ok')}")
    for fam, f in report["families"].items():
        print(fam, {k: (round(v['p'], 6), v['rank'], round(v['threshold'], 5), v['reject']) for k, v in f["holm"].items()})
        print("   lib holm on file p", f["lib_holm_on_file_p"])
    for nm, w in report["wins"].items():
        print(nm, json.dumps({k: v for k, v in w.items() if k not in ("seeds_portfolio",)}, default=str))


if __name__ == "__main__":
    main()
