"""Independent re-score of results/ablations/AB7-partd.json (AB7 part (d) note, 8 Dec 2026).

Written from the registration text only (docs/prereg_ablations.md, AB7 (d) and the part (d) note), the shared
harness (leaguetst/search/replay.py, scripts/picks.py, scripts/ablations/plateau.noise_free_rows) and the committed
inputs. It does not read the builder's script or tests. Monte Carlo parts use this file's own simulation code and its
own random seeds (default_rng([20261208, ...])), not the note's.

    .venv/bin/python results/verify/AB7/partd/verify.py

Writes results/verify/AB7/partd/verify_out.json only.
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for p in (ROOT, ROOT / "scripts", ROOT / "scripts" / "ablations"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import picks  # noqa: E402  (ledger, incumbents, fresh_values)
from leaguetst.search.replay import (  # noqa: E402
    FULL_RUN_EPOCHS, Space, Table, load_runs, no_incumbent_value, random_search, regret_from_trace, run_method,
)
from plateau import noise_free_rows  # noqa: E402

TOL = 1e-9
SD_ILI = 0.009787
SD = {"ETTh1_T336": 0.0132, "ILI_T24": 0.009787}
HELD = (2021, 2022, 2023)
POOL = 1000
QS = {"1.0": 1.0, "2.5": 2.5, "5.0": 5.0}
ENDS = ("25", "50", "mean_25_50")
MY_SEED = 20261208
N_EXP = 4000          # experiments per Monte Carlo cell (note: 2,000)
N_RELABEL = 100_000   # relabellings / sign flips per simulated test (same count as the note)
CHUNK = 5_000

out: dict = {"script": "results/verify/AB7/partd/verify.py", "settings": {
    "experiments_per_cell": N_EXP, "relabellings_or_flips_per_test": N_RELABEL, "my_seed_root": MY_SEED,
    "relabelling_set": "one set per (cell, held seed), shared by the cell's experiments, generated in chunks",
    "flag_rule": "|mine - theirs| > max(0.035, 3 * sqrt(p1(1-p1)/2000 + p2(1-p2)/N_EXP))"}}
theirs = json.loads((ROOT / "results/ablations/AB7-partd.json").read_text())
headroom = json.loads((ROOT / "results/ablations/AB7-headroom.json").read_text())["tables"]
PD = theirs["part_d"]
X4 = theirs["attempt4_reachability"]
t0 = time.time()


def maxdiff(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return float("inf")
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def check(name: str, diff: float, tol: float = TOL, **extra) -> dict:
    rec = {"max_abs_diff": diff, "tol": tol, "pass": bool(diff <= tol), **extra}
    out.setdefault("deterministic", {})[name] = rec
    print(f"{'PASS' if rec['pass'] else 'FAIL'} {name}: {diff:.3g}", flush=True)
    return rec


# ---------------------------------------------------------------- (d) deterministic
ili_rows = picks.ledger("E1", "ILI", 24)
full = Table(ili_rows)
assert full.reference_seeds == 3 and len(full.ids) == 2368

# E3 harness: full 3-seed table, seeds 0..29, noise 0, traces up to 50 full-run equivalents.
e3_ili = [r for r in load_runs(ROOT / "results/search/E3/ILI_T24") if r["method"] == "random"]
space_full = Space(full.ids)
mism, noise_bad = 0, 0
for run in sorted(e3_ili, key=lambda r: r["seed"]):
    o = run_method(random_search, full, space_full, 50 * FULL_RUN_EPOCHS, int(run["seed"]), 0.0)
    mine = [(int(s), c) for s, c in o.trace]
    committed = [(int(s), c) for s, c in run["trace"] if int(s) <= 50 * FULL_RUN_EPOCHS]
    mism += mine != committed
    noise_bad += float(run["noise_sd"]) != 0.0
out.setdefault("deterministic", {})["e3_harness_full_table_seeds_0_29_to_1500_epochs"] = {
    "seeds": len(e3_ili), "trace_mismatches": mism, "committed_noise_sd_nonzero": noise_bad,
    "pass": bool(mism == 0 and noise_bad == 0 and len(e3_ili) == 30 and PD["e3_harness_reproduced_seeds"] == 30)}
print("E3 harness:", out["deterministic"]["e3_harness_full_table_seeds_0_29_to_1500_epochs"], flush=True)

at = {h: {c: full.obs[c][h].best for c in full.ids} for h in HELD}
best_at = {h: min(at[h].values()) for h in HELD}
best_id_at = {h: at[h][full.best_id] for h in HELD}  # alternative reading, recorded only

top_n = {q: int(round(qv / 100 * 2368)) for q, qv in QS.items()}
check("top_n", maxdiff([top_n[q] for q in QS], [PD["top_n"][q] for q in QS]), 0)

pools: dict[int, dict[str, np.ndarray]] = {}
pools_nf: dict[int, dict[str, np.ndarray]] = {}
tops: dict[int, dict[str, np.ndarray]] = {}
alt_best_diff = {}
for h in HELD:
    rows_h = [r for r in ili_rows if int(r["seed"]) != h]
    tab = Table(rows_h)
    sp = Space(tab.ids)
    fb = no_incumbent_value(tab)
    vals = {"25": [], "50": []}
    fallback = 0
    for s in range(POOL):
        o = run_method(random_search, tab, sp, 50 * FULL_RUN_EPOCHS, s, 0.0)
        for b in (25, 50):
            _, cid = regret_from_trace(o.trace, tab, b * FULL_RUN_EPOCHS, fb, s)
            if cid is None:
                fallback += 1
                vals[str(b)].append(float("nan"))
            else:
                vals[str(b)].append((at[h][cid] - best_at[h]) / SD_ILI)
    v25, v50 = np.array(vals["25"]), np.array(vals["50"])
    pools[h] = {"25": v25, "50": v50, "mean_25_50": (v25 + v50) / 2}
    E = PD["effects"][str(h)]
    for e in ENDS:
        check(f"d.pool_values[{h}][{e}]", maxdiff(pools[h][e], E["pool_values"][e]))
        rp = E["random_pool"][e]
        check(f"d.random_pool[{h}][{e}] mean/sd/n",
              max(abs(pools[h][e].mean() - rp["mean"]), abs(pools[h][e].std(ddof=1) - rp["sd"]), abs(POOL - rp["n"])))
    check(f"d.fallback_picks[{h}]", abs(fallback - E["fallback_picks"]), 0)
    # Reading "the best config" as the table's best_id instead: how far would the values move?
    alt_best_diff[str(h)] = (best_id_at[h] - best_at[h]) / SD_ILI

    # near-oracle sets: top q% by the mean of the two non-held seeds, ties by config id, scored at h
    ranked = sorted(tab.ids, key=lambda c: (tab.true_value(c), c))
    tops[h] = {}
    for q in QS:
        sel = ranked[:top_n[q]]
        nv = np.array([(at[h][c] - best_at[h]) / SD_ILI for c in sel])
        tops[h][q] = nv
        no = E["near_oracle"][q]
        check(f"d.near_oracle[{h}][{q}] n/mean/sd",
              max(abs(len(nv) - no["n"]), abs(len(nv) - no["configs"]), abs(nv.mean() - no["mean"]),
                  abs(nv.std(ddof=1) - no["sd"])))
        # tie at the cut?
        if top_n[q] < len(ranked) and tab.true_value(ranked[top_n[q] - 1]) == tab.true_value(ranked[top_n[q]]):
            out.setdefault("notes", []).append(f"tie at the top-{top_n[q]} cut, held {h}")
        for e in ENDS:
            check(f"d.advantage[{h}][{q}][{e}]", abs((pools[h][e].mean() - nv.mean()) - E["advantage"][q][e]))

    # noise-free lookups (holdout_build's table: plateau.noise_free_rows of the two non-held seeds, noise 0)
    nf = Table(noise_free_rows(rows_h))
    spn = Space(nf.ids)
    fbn = no_incumbent_value(nf)
    nvals = {"25": [], "50": []}
    for s in range(POOL):
        o = run_method(random_search, nf, spn, 50 * FULL_RUN_EPOCHS, s, 0.0)
        for b in (25, 50):
            _, cid = regret_from_trace(o.trace, nf, b * FULL_RUN_EPOCHS, fbn)
            nvals[str(b)].append((at[h][cid] - best_at[h]) / SD_ILI if cid else float("nan"))
    n25, n50 = np.array(nvals["25"]), np.array(nvals["50"])
    pools_nf[h] = {"25": n25, "50": n50, "mean_25_50": (n25 + n50) / 2}
    for e in ENDS:
        rp = E["random_pool_noise_free"][e]
        check(f"d.random_pool_noise_free[{h}][{e}] mean/sd/n",
              max(abs(pools_nf[h][e].mean() - rp["mean"]), abs(pools_nf[h][e].std(ddof=1) - rp["sd"]),
                  abs(POOL - rp["n"])))
    print(f"held {h} done, {time.time() - t0:.0f}s", flush=True)
out["notes_best_config"] = {
    "rule_used": "min over all 2,368 configs of the value at seed h (plateau.holdout_curve's reference)",
    "shift_if_table_best_id_were_used_sd_units": alt_best_diff}

# ---------------------------------------------------------------- (x) deterministic
COMPS = ("random", "tpe", "re", "asha")
xvals: dict[str, dict[str, np.ndarray]] = {}
xno: dict[str, dict[str, np.ndarray]] = {}
for ds, hz, t in (("ETTh1", 336, "ETTh1_T336"), ("ILI", 24, "ILI_T24")):
    table = Table(picks.ledger("E1", ds, hz))
    runs = [r for r in load_runs(ROOT / "results/search/E3" / t) if r["method"] in COMPS]
    inc = picks.incumbents(runs, table)
    fresh = picks.fresh_values(ds, hz)
    by = {}
    missing = 0
    for m, s, b, cid in inc:
        if b in (25, 50):
            if cid not in fresh:
                missing += 1
            by.setdefault(m, {}).setdefault(s, {})[b] = fresh.get(cid, float("nan"))
    T = X4["tables"][t]
    xvals[t] = {}
    raw_random = None
    for m in COMPS:
        seeds = sorted(by[m])
        assert seeds == list(range(30)), (m, seeds)
        raw = np.array([(by[m][s][25] + by[m][s][50]) / 2 for s in seeds])
        if m == "random":
            raw_random = raw
        xvals[t][m] = raw / SD[t]
        check(f"x.comparator_values[{t}][{m}]", maxdiff(xvals[t][m], T["comparator_values"][m]))
        c = T["comparators"][m]
        check(f"x.comparators[{t}][{m}] mean/sd/n", max(abs(xvals[t][m].mean() - c["mean"]),
                                                         abs(xvals[t][m].std(ddof=1) - c["sd"]), abs(30 - c["n"])))
    check(f"x.picks_missing_fresh[{t}]", missing, 0)
    hr = headroom[t]["random_search"]["values"]["mean_25_50"]
    check(f"x.random_equals_headroom_mean_25_50[{t}] (raw MSE)", maxdiff(raw_random, hr))
    check(f"x.pooled_seed_sd[{t}]", abs(T["pooled_seed_sd"] - SD[t]), 0)
    no = headroom[t]["near_oracle"]
    xno[t] = {"primary": np.array([c["value"] for c in no["primary"]["configs"]]) / SD[t],
              "sensitivity": np.array([s["value"] for s in no["sensitivity"]["seeds"]]) / SD[t]}
    for rd in ("primary", "sensitivity"):
        R = T["readings"][rd]
        v = xno[t][rd]
        check(f"x.near_oracle[{t}][{rd}] mean/sd/n", max(abs(v.mean() - R["near_oracle"]["mean"]),
                                                         abs(v.std(ddof=1) - R["near_oracle"]["sd"]),
                                                         abs(len(v) - R["near_oracle"]["n"])))
        worst = 0.0
        for pk, cell in R["grid"].items():
            pi = float(pk)
            pol = pi * v.mean() + (1 - pi) * xvals[t]["random"].mean()
            for m in COMPS:
                worst = max(worst, abs((xvals[t][m].mean() - pol) - cell["expected_advantage_sd"][m]))
        check(f"x.expected_advantage_sd[{t}][{rd}] (all pi)", worst)
        check(f"x.pi_grid[{t}][{rd}]", maxdiff(sorted(float(k) for k in R["grid"]), np.round(np.arange(11) / 10, 1)))
print(f"deterministic done, {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- Monte Carlo
def perm_power(a_src: np.ndarray, b_src: np.ndarray, n: int, levels: dict[str, float], rng) -> dict[str, float]:
    """Share of experiments whose Monte Carlo permutation p (observed labelling counted) is at most each level
    and whose a-mean is lower. One relabelling set of N_RELABEL per call, shared by the experiments."""
    A = a_src[rng.integers(0, len(a_src), (N_EXP, n))]
    B = b_src[rng.integers(0, len(b_src), (N_EXP, n))]
    P = np.concatenate([A, B], axis=1)          # N_EXP x 2n
    tot = P.sum(axis=1)
    sum_a = A.sum(axis=1)
    obs = (2 * sum_a - tot) / n                 # mean(a) - mean(b)
    thr = np.abs(obs) - 1e-9 * np.maximum(1.0, np.abs(obs))
    base = np.zeros(2 * n)
    base[:n] = 1.0
    extreme = np.zeros(N_EXP)
    done = 0
    while done < N_RELABEL:
        k = min(CHUNK, N_RELABEL - done)
        M = rng.permuted(np.tile(base, (k, 1)), axis=1)
        S = M @ P.T                              # k x N_EXP
        extreme += (np.abs((2 * S - tot) / n) >= thr).sum(axis=0)
        done += k
    p = (extreme + 1) / (N_RELABEL + 1)
    return {lv: float(np.mean((p <= a) & (obs < 0))) for lv, a in levels.items()}


def signflip_power(pi: float, no_vals: np.ndarray, rand_vals: np.ndarray, comps: dict[str, np.ndarray],
                   n: int, alpha: float, rng) -> dict[str, float]:
    land = rng.random((N_EXP, n)) < pi
    pol = np.where(land, no_vals[rng.integers(0, len(no_vals), (N_EXP, n))],
                   rand_vals[rng.integers(0, len(rand_vals), (N_EXP, n))])
    wins = {}
    for m, cv in comps.items():
        D = pol - cv[rng.integers(0, len(cv), (N_EXP, n))]   # N_EXP x n, arms independent
        observed = np.abs(D.mean(axis=1))
        extreme = np.zeros(N_EXP)
        done = 0
        while done < N_RELABEL:
            k = min(CHUNK, N_RELABEL - done)
            signs = rng.choice((1.0, -1.0), size=(k, n))
            extreme += ((np.abs(signs @ D.T) / n) >= observed - 1e-12).sum(axis=0)
            done += k
        p = (extreme + 1) / (N_RELABEL + 1)
        wins[m] = (p <= alpha) & (D.mean(axis=1) < 0)
    res = {m: float(w.mean()) for m, w in wins.items()}
    res["all_four"] = float(np.mean(np.all(np.stack(list(wins.values())), axis=0)))
    return res


def flag(theirs_v: float, mine_v: float) -> dict:
    se = math.sqrt(theirs_v * (1 - theirs_v) / 2000 + mine_v * (1 - mine_v) / N_EXP)
    lim = max(0.035, 3 * se)
    return {"theirs": theirs_v, "mine": mine_v, "diff": mine_v - theirs_v, "limit": lim,
            "flagged": bool(abs(mine_v - theirs_v) > lim)}


# Self-test of the vectorised tests against the exact definitions on small synthetic cases.
from leaguetst.eval.stats import permutation_test  # noqa: E402

st = np.random.default_rng([MY_SEED, 99])
selftest = []
for _ in range(5):
    a, b = st.normal(0, 1, 10), st.normal(0.8, 1, 10)
    exact = permutation_test(a, b)["p"]  # exact enumeration at 10 vs 10
    P = np.concatenate([a, b])[None, :]
    base = np.r_[np.ones(10), np.zeros(10)]
    M = st.permuted(np.tile(base, (N_RELABEL, 1)), axis=1)
    obs = a.mean() - b.mean()
    stat = np.abs((2 * (M @ P.T)[:, 0] - P.sum()) / 10)
    mc = (np.sum(stat >= abs(obs) - 1e-9) + 1) / (N_RELABEL + 1)
    selftest.append({"exact_p": exact, "my_mc_p": float(mc)})
out["selftest_permutation_vs_exact"] = selftest
print("selftest", selftest, flush=True)

LEVELS = {"holm_first_step": 0.05 / 22, "holm_last_step": 0.05}
check("d.levels.holm_first_step", abs(PD["levels"]["holm_first_step"] - 0.05 / 22))
check("d.levels.holm_last_step", abs(PD["levels"]["holm_last_step"] - 0.05))
e3claims = json.loads((ROOT / "docs/claims/E3.json").read_text())["claims"]
out["e3_family"] = {"tests": len(e3claims), "families": sorted({c["family"] for c in e3claims}),
                    "p_below_0.05/22": sorted((c["name"], c["p"]) for c in e3claims if c["p"] <= 0.05 / 22)}

d_cells = [("1.0", "mean_25_50", 30), ("1.0", "mean_25_50", 100), ("1.0", "mean_25_50", 150),
           ("1.0", "mean_25_50", 200), ("2.5", "mean_25_50", 200), ("5.0", "mean_25_50", 300),
           ("1.0", "25", 30), ("1.0", "50", 30), ("2.5", "25", 30), ("2.5", "50", 30), ("2.5", "mean_25_50", 30),
           ("5.0", "25", 30), ("5.0", "50", 30), ("5.0", "mean_25_50", 30)]
out["mc_d"] = []
for ci, (q, e, n) in enumerate(d_cells):
    per = {}
    for h in HELD:
        rng = np.random.default_rng([MY_SEED, 1, ci, h])
        per[h] = perm_power(tops[h][q], pools[h][e], n, LEVELS, rng)
    for lv in LEVELS:
        if lv == "holm_last_step" and not (q == "1.0" and e == "mean_25_50" and n == 30):
            continue
        cell = PD["power"][lv][q][e][str(n)]
        rec = {"level": lv, "q": q, "endpoint": e, "n": n,
               "by_held_seed": {str(h): flag(cell["by_held_seed"][str(h)], per[h][lv]) for h in HELD},
               "mean": flag(cell["mean"], float(np.mean([per[h][lv] for h in HELD])))}
        rec["any_flag"] = any(v["flagged"] for v in rec["by_held_seed"].values()) or rec["mean"]["flagged"]
        out["mc_d"].append(rec)
        print(f"d {lv} q={q} {e} n={n}: theirs {cell['mean']:.4f} mine {rec['mean']['mine']:.4f} "
              f"by seed {[round(per[h][lv], 4) for h in HELD]} vs {[cell['by_held_seed'][str(h)] for h in HELD]}"
              f"{' FLAG' if rec['any_flag'] else ''} ({time.time() - t0:.0f}s)", flush=True)

# Sensitivity cells at n = 30 (extra): pool restricted to E3 seeds 0..29; noise-free lookups pool.
out["mc_d_sensitivity"] = []
for name, src in (("e3_seeds_only", lambda h, e: pools[h][e][:30]), ("noise_free_lookups", lambda h, e: pools_nf[h][e])):
    for e in ("mean_25_50", "25"):
        per = {}
        for h in HELD:
            rng = np.random.default_rng([MY_SEED, 2, len(name), ENDS.index(e), h])
            per[h] = perm_power(tops[h]["1.0"], src(h, e), 30, LEVELS, rng)
        for lv in LEVELS:
            cell = PD["sensitivity_at_registered_n"][name][lv]["1.0"][e]
            rec = {"reading": name, "level": lv, "q": "1.0", "endpoint": e, "n": 30,
                   "by_held_seed": {str(h): flag(cell[str(h)], per[h][lv]) for h in HELD},
                   "mean": flag(cell["mean"], float(np.mean([per[h][lv] for h in HELD])))}
            rec["any_flag"] = any(v["flagged"] for v in rec["by_held_seed"].values()) or rec["mean"]["flagged"]
            out["mc_d_sensitivity"].append(rec)
            print(f"d-sens {name} {lv} {e}: theirs {cell['mean']:.4f} mine {rec['mean']['mine']:.4f}"
                  f"{' FLAG' if rec['any_flag'] else ''}", flush=True)

x_cells = [("ETTh1_T336", "primary", 0.3), ("ETTh1_T336", "primary", 0.4), ("ETTh1_T336", "primary", 0.5),
           ("ETTh1_T336", "primary", 0.6), ("ETTh1_T336", "sensitivity", 0.6), ("ETTh1_T336", "sensitivity", 0.7),
           ("ILI_T24", "primary", 0.8), ("ILI_T24", "primary", 0.9), ("ILI_T24", "sensitivity", 1.0),
           ("ILI_T24", "primary", 0.0)]
check("x.test alpha/n/draws/flips", max(abs(X4["test"]["alpha"] - 0.0125), abs(X4["test"]["n"] - 100),
                                         abs(X4["test"]["draws"] - 2000), abs(X4["test"]["sign_flips"] - 100000)))
out["mc_x"] = []
for ci, (t, rd, pi) in enumerate(x_cells):
    rng = np.random.default_rng([MY_SEED, 3, ci])
    mine = signflip_power(pi, xno[t][rd], xvals[t]["random"], {m: xvals[t][m] for m in COMPS}, 100, 0.0125, rng)
    cell = X4["tables"][t]["readings"][rd]["grid"][f"{pi:.1f}"]["power"]
    rec = {"table": t, "reading": rd, "pi": pi, "cells": {m: flag(cell[m], mine[m]) for m in (*COMPS, "all_four")}}
    rec["any_flag"] = any(v["flagged"] for v in rec["cells"].values())
    out["mc_x"].append(rec)
    print(f"x {t} {rd} pi={pi}: " + ", ".join(f"{m} {cell[m]:.4f}/{mine[m]:.4f}" for m in (*COMPS, "all_four"))
          + (" FLAG" if rec["any_flag"] else "") + f" ({time.time() - t0:.0f}s)", flush=True)

# ---------------------------------------------------------------- replications of the two closest calls
# (d) q=1% mean n=30 first step came out ~2 SE above theirs; (x) ILI primary pi=0.8 TPE straddles 0.80.
rep = {"d_q1_mean_n30": [], "x_ILI_primary_pi08": []}
for r in range(3):
    per = {h: perm_power(tops[h]["1.0"], pools[h]["mean_25_50"], 30, LEVELS,
                         np.random.default_rng([MY_SEED, 4, r, h])) for h in HELD}
    rep["d_q1_mean_n30"].append({lv: {"by_held_seed": {str(h): per[h][lv] for h in HELD},
                                      "mean": float(np.mean([per[h][lv] for h in HELD]))} for lv in LEVELS})
    rep["x_ILI_primary_pi08"].append(signflip_power(0.8, xno["ILI_T24"]["primary"], xvals["ILI_T24"]["random"],
                                                    {m: xvals["ILI_T24"][m] for m in COMPS}, 100, 0.0125,
                                                    np.random.default_rng([MY_SEED, 5, r])))
first = [x["holm_first_step"]["mean"] for x in rep["d_q1_mean_n30"]] + [out["mc_d"][0]["mean"]["mine"]]
rep["d_q1_mean_n30_pooled_mine"] = {"mean_of_4_runs": float(np.mean(first)), "runs": first,
                                    "theirs": PD["power"]["holm_first_step"]["1.0"]["mean_25_50"]["30"]["mean"]}
tp = [x["tpe"] for x in rep["x_ILI_primary_pi08"]] + [out["mc_x"][6]["cells"]["tpe"]["mine"]]
af = [x["all_four"] for x in rep["x_ILI_primary_pi08"]] + [out["mc_x"][6]["cells"]["all_four"]["mine"]]
rep["x_ILI_primary_pi08_pooled_mine"] = {
    "tpe_mean_of_4_runs": float(np.mean(tp)), "tpe_runs": tp, "all_four_mean_of_4_runs": float(np.mean(af)),
    "theirs_tpe": X4["tables"]["ILI_T24"]["readings"]["primary"]["grid"]["0.8"]["power"]["tpe"],
    "theirs_all_four": X4["tables"]["ILI_T24"]["readings"]["primary"]["grid"]["0.8"]["power"]["all_four"]}
out["replications"] = rep
print("replications", json.dumps({k: v for k, v in rep.items() if "pooled" in k}), flush=True)

# Threshold calls in the JSON that sit within 2.5 binomial SE of 0.80 (fragile to Monte Carlo error).
fragile = []
for lv in LEVELS:
    for q in QS:
        for e in ENDS:
            for n, c in PD["power"][lv][q][e].items():
                se = math.sqrt(sum(p * (1 - p) / 2000 for p in c["by_held_seed"].values())) / 3
                if abs(c["mean"] - 0.8) < 2.5 * se:
                    fragile.append({"part": "d", "level": lv, "q": q, "endpoint": e, "n": int(n), "power": c["mean"],
                                    "z_vs_0.80": (c["mean"] - 0.8) / se})
for t, T in X4["tables"].items():
    for rd, R in T["readings"].items():
        for pk, cell in R["grid"].items():
            for m, p in cell["power"].items():
                se = math.sqrt(p * (1 - p) / 2000)
                if se > 0 and abs(p - 0.8) < 2.5 * se:
                    fragile.append({"part": "x", "table": t, "reading": rd, "pi": float(pk), "comparator": m,
                                    "power": p, "z_vs_0.80": (p - 0.8) / se})
out["near_threshold_cells"] = fragile

# ---------------------------------------------------------------- rule checks on the JSON's own numbers
rules = {}
grid = PD["n_grid"]
rules["n_grid"] = grid == [10, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300]
bad_needed, bad_agg, bad_cells = [], [], 0
for lv in LEVELS:
    for q in QS:
        for e in ENDS:
            cells = PD["power"][lv][q][e]
            if sorted(map(int, cells)) != grid:
                bad_cells += 1
            need = next((n for n in grid if cells[str(n)]["mean"] >= 0.80), None)
            if need != PD["seeds_needed_80"][lv][q][e]:
                bad_needed.append((lv, q, e, need, PD["seeds_needed_80"][lv][q][e]))
            for n in grid:
                c = cells[str(n)]
                v = [c["by_held_seed"][str(h)] for h in HELD]
                if abs(np.mean(v) - c["mean"]) > 1e-12 or min(v) != c["min"] or max(v) != c["max"]:
                    bad_agg.append((lv, q, e, n))
for name in ("e3_seeds_only", "noise_free_lookups"):
    for lv in LEVELS:
        for q in QS:
            for e in ENDS:
                c = PD["sensitivity_at_registered_n"][name][lv][q][e]
                if abs(np.mean([c[str(h)] for h in HELD]) - c["mean"]) > 1e-12:
                    bad_agg.append((name, lv, q, e))
rules["seeds_needed_80_matches_grid"] = {"mismatches": bad_needed, "pass": not bad_needed}
rules["held_seed_mean_min_max"] = {"mismatches": bad_agg, "pass": not bad_agg}
rules["power_grid_complete"] = bad_cells == 0
bad_pi = []
for t in X4["tables"]:
    for rd, R in X4["tables"][t]["readings"].items():
        for m in (*COMPS, "all_four"):
            need = next((float(k) for k in sorted(R["grid"], key=float) if R["grid"][k]["power"][m] >= 0.80), None)
            if need != R["pi_needed_80"][m]:
                bad_pi.append((t, rd, m, need, R["pi_needed_80"][m]))
rules["pi_needed_80_matches_grid"] = {"mismatches": bad_pi, "pass": not bad_pi}
rules["metadata"] = {"draws": PD["draws"] == 2000, "relabellings": PD["relabellings"] == 100000,
                     "pool_seeds": PD["pool_seeds"] == 1000, "registered_n": PD["registered_n"] == 30,
                     "primary_level": PD["primary_level"] == "holm_first_step",
                     "pooled_seed_sd": PD["pooled_seed_sd"] == 0.009787, "held_seeds": PD["held_seeds"] == list(HELD)}
out["rules"] = rules
print("rules", json.dumps(rules), flush=True)

# ---------------------------------------------------------------- the summary .md against the JSON
md = (ROOT / "results/ablations/AB7-partd.md").read_text()
f2 = lambda v: f"{v:.2f}"  # noqa: E731
expect = []
for q in QS:
    adv = [f2(np.mean([PD["effects"][str(h)]["advantage"][q][e] for h in HELD])) for e in ENDS]
    pw = []
    for e in ENDS:
        c = PD["power"]["holm_first_step"][q][e]["30"]
        pw.append(f"{f2(c['mean'])} ({f2(c['min'])} to {f2(c['max'])})")
    need = PD["seeds_needed_80"]["holm_first_step"][q]["mean_25_50"]
    expect.append(f"| {QS[q]:g}% ({top_n[q]}) | " + " | ".join(adv + pw) + f" | {need if need else '> 300'} |")
for t in X4["tables"]:
    for rd, R in X4["tables"][t]["readings"].items():
        cols = [R["pi_needed_80"][m] for m in (*COMPS, "all_four")]
        expect.append(f"| {t} | {rd} | " + " | ".join(f"{c:.1f}" if c is not None else "not reached" for c in cols) + " |")
for t in X4["tables"]:
    for rd, R in X4["tables"][t]["readings"].items():
        expect.append(f"| {t} | {rd} | " + " | ".join(f2(R["grid"][f"{i / 10:.1f}"]["power"]["all_four"])
                                                     for i in range(11)) + " |")
for t in X4["tables"]:
    T = X4["tables"][t]
    for m in COMPS:
        d = T["comparators"][m]["mean"] - T["comparators"]["random"]["mean"]
        expect.append(f"| {t} | {m} | {d:+.2f} | {f2(T['comparators'][m]['sd'])} | "
                      f"{f2(T['readings']['primary']['grid']['1.0']['expected_advantage_sd'][m])} | "
                      f"{f2(T['readings']['sensitivity']['grid']['1.0']['expected_advantage_sd'][m])} |")
md_lines = set(md.splitlines())
missing = [row for row in expect if row not in md_lines]
md_rows = [ln for ln in md.splitlines() if ln.startswith("| ") and not ln.startswith("| top") and not
           ln.startswith("| table") and not ln.startswith("|---")]
unexpected = [ln for ln in md_rows if ln not in set(expect)]
out["md"] = {"rows_expected": len(expect), "rows_missing_or_different": missing, "rows_not_regenerated": unexpected,
             "pass": not missing and not unexpected}
print("md", json.dumps(out["md"])[:600], flush=True)

flags = [r for r in out["mc_d"] + out["mc_d_sensitivity"] + out["mc_x"] if r["any_flag"]]
det_fail = [k for k, v in out["deterministic"].items() if not v["pass"]]
out["summary"] = {"deterministic_checks": len(out["deterministic"]), "deterministic_failures": det_fail,
                  "mc_cells_flagged": len(flags), "runtime_s": round(time.time() - t0, 1)}
(HERE / "verify_out.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=str) + "\n")
print("summary", out["summary"], flush=True)
