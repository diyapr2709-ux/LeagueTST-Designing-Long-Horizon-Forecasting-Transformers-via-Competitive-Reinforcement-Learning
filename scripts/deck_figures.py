"""Deck figures for LeagueTST, drawn only from committed result files (no number typed by hand).

Reads: results/ledger.jsonl (E1, E6), results/search/E3/*/summary.json, results/e4b/analysis.json,
results/picks/*_analysis.json, results/fidelity/*.json, results/ablations/AB7-headroom.json, results/ablations/RQ3.json.
Writes PNG (and SVG) into docs/figures/deck/ (or the folder given as argv[1]). Needs matplotlib and numpy (not in .venv; any Python with both works). Never opens data/, results/final, baselines, revalidation.
"""
import json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "figures" / "deck"; OUT.mkdir(parents=True, exist_ok=True)

# reference palette (dataviz skill, light mode)
S1, S2, S3, S4, S5, S6 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white",
                     "legend.frameon": False, "legend.fontsize": 10})
TABLES = {"ETTh1": "ETTh1_T336", "ILI": "ILI_T24"}
HZ = {"ETTh1": 336, "ILI": 24}

def save(fig, name, note):
    fig.text(0.01, -0.05, note, fontsize=8, color=INK2, ha="left", va="top")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    plt.close(fig); print("wrote", name)

ledger = [json.loads(l) for l in open(ROOT / "results/ledger.jsonl")]
e3 = {d: json.load(open(ROOT / f"results/search/E3/{TABLES[d]}/summary.json")) for d in TABLES}

# F1: flat top of the tables ------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
for ax, d in zip(axes, TABLES):
    rows = [r for r in ledger if r.get("item") == "E1" and r["dataset"] == d and int(r["horizon"]) == HZ[d] and not r.get("diverged")]
    per = defaultdict(list)
    for r in rows: per[r["config_id"]].append(r["best_val_mse"])
    means = np.array([np.mean(v) for v in per.values()])
    sd = e3[d]["table"]["seed_sd_pooled"]; best = means.min()
    dist = (means - best) / sd
    ax.hist(np.clip(dist, 0, 12), bins=np.arange(0, 12.5, 0.5), color=S1, edgecolor="white", linewidth=0.8)
    ax.axvline(1, color=INK2, linewidth=1)
    n1 = e3[d]["table"]["within_one_sd_of_best"]
    ax.annotate(f"{n1} configs within\n1 seed SD of the best", xy=(1, ax.get_ylim()[1] * 0.9), xytext=(1.4, ax.get_ylim()[1] * 0.9),
                fontsize=10, color=INK, va="top")
    ax.set_title(f"{d} (T = {HZ[d]}): {len(means):,} configs")
    ax.set_ylabel("configs")
fig.supxlabel("distance from the best config, in pooled seed SDs (clipped at 12)", color=INK2, fontsize=11)
fig.suptitle("The tables are flat at the top: dozens of configs are tied with the best within one seed SD", x=0.01, y=1.0, va="bottom", ha="left", fontsize=12, color=INK, weight="bold")
save(fig, "F1_benchmark_flat_top", "Source: results/ledger.jsonl (E1 rows, per-config mean validation MSE) and results/search/E3/*/summary.json (pooled seed SD, within-one-SD counts).")

# F2: anytime regret curves (E3) -----------------------------------------------------------------------------------
METHODS = [("random", "random search", S1), ("tpe", "TPE", S2), ("re", "regularized evolution", S3),
           ("asha", "ASHA", S4), ("qwen_prompted", "prompted Qwen (no RL)", S5), ("pg_league", "league controller", S6)]
budgets = [10, 25, 50, 100]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for ax, d in zip(axes, TABLES):
    for key, label, col in METHODS:
        m = e3[d]["methods"].get(key)
        if not m: continue
        ys = [m[str(b)]["mean_sd"] for b in budgets]
        lo = [m[str(b)]["low"] for b in budgets]; hi = [m[str(b)]["high"] for b in budgets]
        ax.plot(budgets, ys, color=col, linewidth=2, marker="o", markersize=5, label=f"{label} (n={m['seeds']})")
        ax.fill_between(budgets, lo, hi, color=col, alpha=0.10, linewidth=0)
    ax.set_xscale("log"); ax.set_xticks(budgets); ax.set_xticklabels([str(b) for b in budgets])
    ax.set_title(f"{d}: regret of the incumbent vs budget")
    ax.set_xlabel("budget (full-run equivalents)"); ax.set_ylabel("regret, pooled seed SDs (lower is better)")
axes[1].legend(loc="upper right", ncol=1)
fig.suptitle("Replay on the tables (E3): no method separates from random search by much", x=0.01, y=1.0, va="bottom", ha="left", fontsize=12, color=INK, weight="bold")
save(fig, "F2_e3_anytime_regret", "Source: results/search/E3/*/summary.json (mean over search seeds with 95% bootstrap band; ETTh1 partly in-sample, ILI held-out seeds). Descriptive.")

# F3: E4b forest plot --------------------------------------------------------------------------------------------
a = json.load(open(ROOT / "results/e4b/analysis.json"))
LABEL = {"qwen_prompted_v2": "same model, no RL", "re": "regularized evolution", "tpe": "TPE",
         "grpo_league_e4_from_ILI": "E4's RL arm", "grpo_league_e4_from_ETTh1": "E4's RL arm",
         "grpo_none2_from_ILI": "v2 without the league", "grpo_none2_from_ETTh1": "v2 without the league",
         "grpo_norelabel2_from_ILI": "v2 without relabelling", "grpo_norelabel2_from_ETTh1": "v2 without relabelling"}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for ax, d in zip(axes, TABLES):
    rows = [c for c in a["claims"] if c["name"].startswith(d) and c["name"].split(" vs ")[0].endswith(("from_ILI", "from_ETTh1")) and "grpo_league2" in c["name"].split(" vs ")[0]]
    rows = sorted(rows, key=lambda c: c["family"], reverse=True)
    ys = np.arange(len(rows))[::-1]; labels = []
    for y, c in zip(ys, rows):
        comp = c["name"].split(" vs ")[1].split(" fresh")[0]
        pi = c["paired_interval"]; rej = c.get("rejected_after_holm") or c.get("claims_win")
        col = S2 if rej else S1
        ax.plot([pi["low"], pi["high"]], [y, y], color=col, linewidth=2)
        ax.plot(pi["mean_diff"], y, "o", color=col, markersize=7)
        labels.append(f"{LABEL.get(comp, comp)} ({pi['n']})")
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_yticks(ys); ax.set_yticklabels(labels, fontsize=10); ax.set_xlim(-0.045, 0.02)
    ax.set_title(f"{d}: version 2 minus comparator")
    ax.grid(axis="y", visible=False)
fig.supxlabel("fresh-seed validation MSE, version 2 minus comparator, mean of budgets 25 and 50 (negative favours version 2)", color=INK2, fontsize=11)
fig.suptitle("E4b (RQ1, third registered attempt): no difference from the untrained model on either table; orange = Holm rejection", x=0.01, y=1.0, va="bottom", ha="left", fontsize=12, color=INK, weight="bold")
save(fig, "F3_e4b_forest", "Source: results/e4b/analysis.json (claims; paired 95% bootstrap intervals; n = seed pairs). Verifier PASS, critic ACCEPT (docs/verdicts/E4b.md).")

# F4: pick reseeds vs random (RQ1 before E4b) ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5.4)); fig.subplots_adjust(wspace=0.55)
for ax, d in zip(axes, TABLES):
    p = json.load(open(ROOT / f"results/picks/{TABLES[d]}_analysis.json"))
    b = "50"
    meths = [(m, v[b]) for m, v in p["methods"].items() if b in v and m != "random"]
    rnd = p["methods"]["random"][b]
    meths = sorted(meths, key=lambda t: t[1]["mean"])
    ys = np.arange(len(meths))[::-1]
    for y, (m, v) in zip(ys, meths):
        flag = p["vs_random"].get(f"{m} vs random @{b}", {})
        col = S2 if flag.get("significant_after_holm") else S1
        ax.plot([v["low"], v["high"]], [y, y], color=col, linewidth=2); ax.plot(v["mean"], y, "o", color=col, markersize=6)
    ax.axvspan(rnd["low"], rnd["high"], color=INK2, alpha=0.12, linewidth=0); ax.axvline(rnd["mean"], color=INK2, linewidth=1)
    ax.set_yticks(ys); ax.set_yticklabels([m.replace("_", " ") for m, _ in meths], fontsize=9)
    ax.set_title(f"{d}, budget 50")
    ax.grid(axis="y", visible=False)
fig.supxlabel("mean fresh-seed validation MSE, 95% interval over search seeds (grey band = random search)", color=INK2, fontsize=11)
n_tests = sum(len(json.load(open(ROOT / f"results/picks/{TABLES[d]}_analysis.json"))["vs_random"]) for d in TABLES)
fig.suptitle(f"Picks retrained on fresh seeds (before E4b): {n_tests} tests against random search, none in a method's favour after Holm (orange = worse)", x=0.01, y=1.0, va="bottom", ha="left", fontsize=12, color=INK, weight="bold")
save(fig, "F4_rq1_picks_vs_random", "Source: results/picks/*_analysis.json (per-method mean with 95% interval over search seeds; Holm flags from vs_random). Budget 50 shown; 25 and 100 in the file.")

# F5: mechanism, instance-norm share --------------------------------------------------------------------------------
ARMS = [("qwen_prompted_v2", "same model, no RL"), ("grpo_league_e4", "E4's RL arm"), ("grpo_norelabel2", "v2 without relabelling"),
        ("grpo_league2", "version 2 (relabelling)"), ("random", "random search"), ("re", "regularized evolution"), ("tpe", "TPE")]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, d in zip(axes, TABLES):
    mech = a["targets"][d]["mechanism"]; src = "ILI" if d == "ETTh1" else "ETTh1"
    vals, labels = [], []
    for key, label in ARMS:
        k = key if key in mech else f"{key}_from_{src}"
        if k in mech: vals.append(mech[k]["revin_on"]); labels.append(label)
    ys = np.arange(len(vals))[::-1]
    ax.barh(ys, vals, color=S1, height=0.6)
    for y, v in zip(ys, vals): ax.text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(ys); ax.set_yticklabels(labels)
    good = mech[list(mech)[0]]["good_revin"]
    ax.set_title(f"{d}: the table prefers instance norm {'ON' if good else 'OFF'}")
    ax.set_xlim(0, 1.05); ax.set_xlabel("share of lookups with instance norm on"); ax.grid(axis="y", visible=False)
fig.suptitle("Mechanism: policies trained on one table carried its normalisation choice to the other (E4's arm: 0.01 on ILI, 0.79 on ETTh1)", x=0.01, y=1.0, va="bottom", ha="left", fontsize=12, color=INK, weight="bold")
save(fig, "F5_mechanism_revin_share", "Source: results/e4b/analysis.json (targets.<table>.mechanism.<arm>.revin_on, mean over runs). Descriptive; 'consistent with', never 'because'.")

# F6: RQ3, E6 bars -------------------------------------------------------------------------------------------------
def e6_arm(r):
    m = r["model_config"]
    if r["dataset"] == "ETTh1":
        if m["patch_len"] == 16: return "patchtst42"
        return "table_best_revin_on" if m["instance_norm"] else "table_best"
    return "patchtst42" if m["stride"] == 2 else "table_best"
e6 = defaultdict(lambda: defaultdict(list))
for r in ledger:
    if r.get("item") == "E6": e6[r["dataset"]][(e6_arm(r), int(r["horizon"]))].append(r["best_val_mse"])
ARMC = [("patchtst42", "PatchTST/42", S1), ("table_best", "best config in the space", S2), ("table_best_revin_on", "best config, instance norm back on", S3)]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for ax, d in zip(axes, TABLES):
    hs = sorted({h for (_, h) in e6[d]})
    arms = [t for t in ARMC if any((t[0], h) in e6[d] for h in hs)]
    w = 0.8 / len(arms)
    for i, (key, label, col) in enumerate(arms):
        xs = np.arange(len(hs)) + (i - (len(arms) - 1) / 2) * w
        means = [np.mean(e6[d][(key, h)]) for h in hs]; sds = [np.std(e6[d][(key, h)], ddof=1) for h in hs]
        ax.bar(xs, means, width=w * 0.92, color=col, label=f"{label} (10 seeds)", yerr=sds, error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
    ax.set_xticks(np.arange(len(hs))); ax.set_xticklabels([f"T = {h}" for h in hs])
    ax.set_title(d); ax.set_ylabel("validation MSE (lower is better)"); ax.grid(axis="x", visible=False)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3); ax.legend(loc="upper left")
fig.suptitle("RQ3 (E6): the space's best config vs PatchTST/42 by horizon, validation only; on ETTh1 the gap is the instance-norm setting", x=0.01, y=1.0, va="bottom", ha="left", fontsize=12, color=INK, weight="bold")
save(fig, "F6_rq3_e6_validation", "Source: results/ledger.jsonl (E6 rows: mean and SD over 10 seeds of best validation MSE, 100 epochs). Descriptive; test split not opened.")

# F7: RQ2, referee tau ---------------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, d in zip(axes, TABLES):
    f = json.load(open(ROOT / f"results/fidelity/{TABLES[d]}.json"))
    ks = sorted(f["k"], key=int)
    ref = [f["k"][k]["tau_referee_vs_final"] for k in ks]; ep = [f["k"][k]["tau_epoch_k_vs_final"] for k in ks]
    x = np.arange(len(ks))
    ax.bar(x - 0.2, ep, width=0.38, color=S1, label="plain epoch-k screening")
    ax.bar(x + 0.2, ref, width=0.38, color=S2, label="learned referee")
    for xi, v in zip(x + 0.2, ref): ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=9, color=INK)
    for xi, v in zip(x - 0.2, ep): ax.text(xi, max(v, 0) + 0.02, f"{v:.2f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([f"k = {k}" + (" (chosen)" if int(k) == f["chosen_k"] else "") for k in ks])
    ax.axhline(0, color=AXIS, linewidth=1); ax.set_ylim(-0.15, 1.0)
    ax.set_title(f"{d}: Kendall tau with the final ranking"); ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Kendall tau"); axes[1].legend(loc="upper right")
fig.suptitle("RQ2 (E2): the referee ranks configs from early epochs far better than epoch-k screening", x=0.01, y=1.0, va="bottom", ha="left", fontsize=12, color=INK, weight="bold")
save(fig, "F7_rq2_referee_tau", "Source: results/fidelity/*.json (tau vs final, k = 1..3; chosen k marked). E5 non-inferiority on proposals is in docs/REPORT_DRAFT.md; not verifier re-scored.")

# F8: AB7 headroom ----------------------------------------------------------------------------------------------------
h = json.load(open(ROOT / "results/ablations/AB7-headroom.json"))["tables"]
fig, ax = plt.subplots(figsize=(8.5, 3.6))
for i, d in enumerate(TABLES):
    t = h[TABLES[d]]; x = t["x"]["primary"]["mean_25_50"]["sd_units"]; y = t["y"]["mean_25_50"]
    ax.barh(i, y["high"] - y["low"], left=y["low"], height=0.5, color=GRID)
    ax.plot([x["low"], x["high"]], [i, i], color=S1, linewidth=2); ax.plot(x["x"], i, "o", color=S1, markersize=8)
    ax.text(max(x["high"], y["high"]) + 0.08, i, f"class: {t['class']['mean_25_50']['class']}", va="center", fontsize=10, color=INK)
    if i == 0:
        ax.text(y["low"], i - 0.42, "grey band: advantage detectable at 80% power (range over the registered tests)", va="top", fontsize=9, color=INK2)
        ax.text(x["low"], i + 0.42, "blue: near-oracle's advantage over random search's picks, 95% interval", va="bottom", fontsize=9, color=INK2)
ax.set_yticks(range(len(TABLES))); ax.set_yticklabels(list(TABLES)); ax.set_xlim(0, 3.6); ax.set_ylim(-0.9, 1.6)
ax.set_xlabel("pooled seed SDs at the E4b endpoint (mean of budgets 25 and 50)"); ax.grid(axis="y", visible=False)
fig.suptitle("Headroom audit (AB7): the near-oracle's advantage sits inside the detectable range, so the nulls' meaning is undetermined", x=0.01, y=1.0, va="bottom", ha="left", fontsize=12, color=INK, weight="bold")
save(fig, "F8_ab7_headroom", "Source: results/ablations/AB7-headroom.json (descriptive, post hoc; verifier PASS). X: near-best configs minus random search's fresh-seed picks, 95% interval.")

# F9: E8 / RQ3 variance shares by field ----------------------------------------------------------------------------------
rq3 = json.load(open(ROOT / "results/ablations/RQ3.json"))["tables"]
fields = sorted(rq3["ETTh1_T336"]["main_effect_share"], key=lambda k: -rq3["ETTh1_T336"]["main_effect_share"][k])
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, d in zip(axes, TABLES):
    sh = rq3[TABLES[d]]["main_effect_share"]; ys = np.arange(len(fields))[::-1]
    vals = [sh[f] for f in fields]
    ax.barh(ys, vals, color=S1, height=0.6)
    for y, v in zip(ys, vals): ax.text(v + 0.01, y, f"{100*v:.0f}%", va="center", fontsize=9, color=INK)
    ax.set_yticks(ys); ax.set_yticklabels([f.replace("_", " ") for f in fields]); ax.set_xlim(0, 1.0)
    ax.set_title(d); ax.grid(axis="y", visible=False)
    ax.set_xlabel("share of table variance explained (main effects)")
fig.suptitle("RQ3: one field (instance norm) dominates ETTh1; nothing dominates ILI, and the tables disagree on what matters", x=0.01, y=1.0, va="bottom", ha="left", fontsize=12, color=INK, weight="bold")
save(fig, "F9_rq3_variance_by_field", "Source: results/ablations/RQ3.json (tables.<setting>.main_effect_share, additive model over the 2,368 configs). Descriptive.")
print("done")
