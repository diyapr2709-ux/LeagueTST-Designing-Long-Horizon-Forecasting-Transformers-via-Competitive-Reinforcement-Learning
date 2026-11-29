"""Check paired_interval, welch_p, unchanged fields and the regenerated draft's E4 lines (verifier, 29 Nov)."""
import json, math, re
from pathlib import Path
import numpy as np
V = Path(__file__).resolve().parent
ROOT = Path("/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning")
new = json.loads((ROOT / "docs/claims/E4.json").read_text())["claims"]
head = json.loads((V / "E4_claims_HEAD.json").read_text())["claims"]
wcc = json.loads((V / "worst_case_check.json").read_text())

# --- my Welch test: t, Welch-Satterthwaite df, two-sided p = I_{df/(df+t^2)}(df/2, 1/2) by Lentz's continued fraction
def betacf(a, b, x, it=500, eps=1e-16):
    tiny = 1e-300; qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap; d = 1 / (d if abs(d) > tiny else tiny); h = d
    for m in range(1, it):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d; d = 1 / (d if abs(d) > tiny else tiny); c = 1 + aa / c if abs(1 + aa / c) > tiny else tiny; h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d; d = 1 / (d if abs(d) > tiny else tiny); c = 1 + aa / c if abs(1 + aa / c) > tiny else tiny
        de = d * c; h *= de
        if abs(de - 1) < eps: break
    return h
def betainc_reg(a, b, x):
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2): return math.exp(lb) * betacf(a, b, x) / a
    return 1 - math.exp(lb) * betacf(b, a, 1 - x) / b
def my_welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    t = (a.mean() - b.mean()) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return betainc_reg(df / 2, 0.5, df / (df + t * t))

# --- arms' search seeds from the runs files (my own reading)
seeds = {}
for d in ("ILI_T24", "ETTh1_T336"):
    for p in (ROOT / "results/search/E4" / d).glob("*_runs.jsonl"):
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line); seeds.setdefault((d, r["method"]), []).append(int(r["seed"]))
ok = {"paired_exact": True, "welch": True, "unchanged": True, "draft": True}
worst_mc = 0.0; worst_welch = 0.0; rows = {}
for c, h in zip(new, head):
    base = {k: x for k, x in c.items() if k not in ("worst_case", "paired_interval", "welch_p")}
    ok["unchanged"] &= (base == h)
    if c.get("not_run"):
        ok["unchanged"] &= c["worst_case"] == {"p": 1.0, "rejected_after_holm": False, "win": False}
        ok["paired_exact"] &= ("paired_interval" not in c and "welch_p" not in c)
        continue
    w, mine = c["worst_case"], wcc[c["name"]]
    ok["unchanged"] &= (w["failed_or_retried"] == mine["failed"] and abs(w["diff"] - mine["diff"]) < 1e-15 and w["p"] == mine["lib_p_on_my_arrays"]
                        and w["rejected_after_holm"] == mine["my_reject"] and w["win"] == mine["my_win"])
    d = Path(c["source"]["runs_dir"]).name
    sa, sb = sorted(seeds[(d, c["source"]["method"])]), sorted(seeds[(d, c["source"]["baseline"])])
    A, B = dict(zip(sa, c["a_values"])), dict(zip(sb, c["b_values"]))
    common = sorted(set(A) & set(B)); diff = np.array([A[s] - B[s] for s in common])
    rng = np.random.default_rng(0)
    boots = diff[rng.integers(0, len(diff), (4000, len(diff)))].mean(axis=1)
    lo, hi = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
    pi = c["paired_interval"]
    exact = (pi["seeds"] == common and pi["mean_diff"] == float(diff.mean()) and pi["low"] == lo and pi["high"] == hi
             and pi["resamples"] == 4000 and pi["rng_seed"] == 0)
    ok["paired_exact"] &= exact
    g = np.random.Generator(np.random.PCG64(4242))
    big = diff[g.integers(0, len(diff), (200_000, len(diff)))].mean(axis=1)
    sd = big.std()
    mlo, mhi = np.quantile(big, [0.025, 0.975])
    dev = max(abs(mlo - pi["low"]), abs(mhi - pi["high"])) / sd
    worst_mc = max(worst_mc, dev)
    wp = my_welch(c["a_values"], c["b_values"])
    worst_welch = max(worst_welch, abs(wp - c["welch_p"]) / c["welch_p"])
    print(f"{c['name'][:64]:64s} seeds {len(common)} mean {pi['mean_diff']:+.5f} [{pi['low']:+.5f}, {pi['high']:+.5f}] "
          f"exact {exact} own-MC [{mlo:+.5f}, {mhi:+.5f}] dev {dev:.3f} bootSD | welch file {c['welch_p']:.6g} mine {wp:.6g}")
ok["welch"] = worst_welch < 1e-9
print("max dev of file low/high from my 200k-resample interval, in bootstrap SDs:", round(worst_mc, 3), "; max rel Welch diff:", worst_welch)

# --- draft: expected E4 lines built from the JSON with my own formatting
draft = (ROOT / "docs/REPORT_DRAFT.md").read_text().splitlines()
start = draft.index("## Recorded comparisons: E4")
table = [l for l in draft[start:] if l.startswith("| ") and " family " in l and ("ILI T24" in l or "ETTh1 T336" in l)]
assert len(table) == 12, len(table)
for c, line in zip(new, table):
    notes = (["K7 fallback: table only"] if c.get("k7_fallback") else []) + (["not run: p 1 in Holm (A30)"] if c.get("not_run") else []) \
        + (["fresh-seed picks, mixed backend (A25, A32)"] if c["source"]["metric"].startswith("fresh@") else [])
    wc = c["worst_case"]; pi = c.get("paired_interval")
    worst = f"{wc['p']:.4f} ({'yes' if wc['win'] else 'no'})" if "diff" in wc else ""
    paired = f"{pi['mean_diff']:+.4f} [{pi['low']:+.4f}, {pi['high']:+.4f}] ({len(pi['seeds'])} pairs)" if pi else ""
    welch = f"{c['welch_p']:.4f}" if "welch_p" in c else ""
    exp = (f"| {c['name']} | {c['family']} | {len(c['a_values'])} / {len(c['b_values'])} | {c['p']:.4f} | "
           f"{'yes' if c['claims_win'] else 'no'} | {paired} | {welch} | {worst} | {'; '.join(notes)} |")
    if exp != line:
        ok["draft"] = False; print("ROW MISMATCH\n  draft:", line, "\n  json: ", exp)
interp = []
for tgt in ("ETTh1", "ILI"):
    cells = []
    for label, fam in (("transfer win", "E4 family 1 transfer"), ("competitive", "E4 family 2 league")):
        m = [c for c in new if c["family"] == fam and c["source"]["dataset"] == tgt]
        cells.append(f"{label}: {'yes' if all(c['claims_win'] for c in m) else 'no'} (worst case: {'yes' if all(c['worst_case']['win'] for c in m) else 'no'})")
    interp.append(f"- {tgt} as deployment target: " + "; ".join(cells) + ".")
b = json.loads((ROOT / "results/picks/mps_bridge.json").read_text())["ETTh1"]
ids = sorted({p["config_id"] for p in b["pairs_detail"]})
on = sum(json.loads(json.dumps(i)).endswith("n1i") for i in ids)
layers1 = sum(re.search(r"l(\d+)h", i).group(1) == "1" for i in ids)
d = np.array([p["diff"] for p in b["pairs_detail"]])
assert len(d) == b["pairs"] and abs(d.mean() - b["mean_diff"]) < 1e-15 and abs(np.abs(d).max() - b["max_abs_diff"]) < 1e-15
bline = (f"- Mixed backend (A32): ETTh1 bridge, MPS minus Modal over {len(d)} pairs of {len(ids)} configs ({on} RevIN-on, "
         f"{len(ids) - on} RevIN-off; {layers1} single-layer): {d.mean():+.5f} [{b['low']:+.5f}, {b['high']:+.5f}] validation MSE, "
         f"largest gap {np.abs(d).max():.5f} (results/picks/mps_bridge.json).")
after = draft[draft.index(table[-1]) + 1:]
for want in interp + [bline]:
    if want not in after[:6]:
        ok["draft"] = False; print("LINE MISSING:", want)
print("interpretation + bridge lines found:", all(w in after[:6] for w in interp + [bline]))
print("bridge coverage:", len(ids), "configs,", on, "RevIN-on,", layers1, "single-layer")
print(ok)
