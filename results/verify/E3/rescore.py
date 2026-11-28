"""Independent re-score of docs/claims/E3.json (does not import scripts/replay.py or leaguetst.search)."""
import hashlib, json, math, sys
from collections import defaultdict
import numpy as np

REPO = "/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning"
OUT = sys.argv[1]
sys.path.insert(0, REPO)
from leaguetst.eval.stats import permutation_test, holm  # allowed test functions

# table from ledger
rows = []
for line in open(f"{REPO}/results/ledger.jsonl"):
    if line.strip():
        r = json.loads(line)
        if r.get("item") == "E1" and r.get("dataset") == "ILI" and int(r.get("horizon", -1)) == 24:
            rows.append(r)
finite = [float(r["best_val_mse"]) for r in rows if math.isfinite(float(r["best_val_mse"]))]
pen = 10 * max(finite)
obs = defaultdict(dict); dup = 0; ndiv = 0
for r in rows:
    b = float(r["best_val_mse"])
    if not math.isfinite(b):
        b = pen; ndiv += 1
    if int(r["seed"]) in obs[r["config_id"]]:
        dup += 1
    obs[r["config_id"]][int(r["seed"])] = b
seedcounts = defaultdict(int)
for c in obs: seedcounts[len(obs[c])] += 1
mean = {c: float(np.mean(list(v.values()))) for c, v in obs.items()}
most = max(len(v) for v in obs.values())
best_true = min(mean[c] for c in obs if len(obs[c]) == most)
vars_ = [np.var(list(v.values()), ddof=1) for v in obs.values() if len(v) >= 2]
multi = sum(len(v) >= 2 for v in obs.values())
assert multi >= len(obs) / 2  # no shared-seed exclusion branch needed
sigma = float(np.sqrt(np.mean(vars_)))
fallback = float(np.mean(list(mean.values())))

def seen_seed(run_seed, cid):
    seeds = sorted(obs[cid])
    h = hashlib.sha256(f"{run_seed}:{cid}".encode()).hexdigest()
    return seeds[int(h[:12], 16) % len(seeds)]

def heldout(cid, run_seed):
    s = seen_seed(run_seed, cid)
    o = [v for k, v in obs[cid].items() if k != s]
    return (float(np.mean(o)), True) if o else (mean[cid], False)

def regret(trace, budget_epochs, run_seed):
    inc = None
    for spent, cid in trace:
        if spent <= budget_epochs: inc = cid
        else: break
    if inc is None: return (fallback - best_true) / sigma, None, True
    v, ho = heldout(inc, run_seed)
    return (v - best_true) / sigma, inc, ho

runs = defaultdict(dict)
for f in ["cpu_runs.jsonl", "qwen_prompted_runs.jsonl"]:
    for line in open(f"{REPO}/results/search/E3/ILI_T24/{f}"):
        if line.strip():
            r = json.loads(line); runs[r["method"]][int(r["seed"])] = r

# sanity: trace incumbent consistent with full charges at seen seed (incumbent = best seen so far)
trace_issues = 0
for m, by in runs.items():
    for s, r in by.items():
        best = math.inf; inc_hist = []
        spent = 0
        for cid, seed, ep, kind, read_ep in r["charges"]:
            spent += ep
        # check each trace entry's cid was fully charged and the seen seed matches drawn seed
        full_seen = {c[0]: c[1] for c in r["charges"] if c[3] == "full"}
        for sp, cid in r["trace"]:
            if cid not in full_seen or full_seen[cid] != seen_seed(s, cid):
                trace_issues += 1
        if spent != r["spent"]: trace_issues += 1

def vals(m, b):
    out = []; ho_all = True
    for s in sorted(runs[m]):
        v, inc, ho = regret(runs[m][s]["trace"], b * 30, s); out.append(v); ho_all &= ho
    return np.array(out), ho_all

def my_perm(a, b, n=100_000, seed=12345):
    rng = np.random.default_rng(seed); pooled = np.concatenate([a, b]); k = len(a)
    obsd = abs(a.mean() - b.mean()); ext = 0
    for _ in range(n):
        p = rng.permutation(len(pooled)); ext += abs(pooled[p[:k]].mean() - pooled[p[k:]].mean()) >= obsd - 1e-12
    return (ext + 1) / (n + 1)

claims = json.load(open(f"{REPO}/docs/claims/E3.json"))["claims"]
e3b = json.load(open(f"{REPO}/results/e3b/ILI_T24.json"))
res = []
for c in claims:
    src = c["source"]; a, hoa = vals(src["method"], src["metric"]); b, hob = vals(src["baseline"], src["metric"])
    fa, fb = np.array(c["a_values"]), np.array(c["b_values"])
    diff = max(np.max(np.abs(a - fa)) if len(a) == len(fa) else math.inf, np.max(np.abs(b - fb)) if len(b) == len(fb) else math.inf)
    p = permutation_test(a, b)["p"]
    res.append(dict(name=c["name"], n_a=len(a), n_b=len(b), mean_a=float(a.mean()), mean_b=float(b.mean()),
                    file_p=c["p"], my_p=p, max_abs_value_diff=float(diff), heldout_all=bool(hoa and hob),
                    file_claims_win=c["claims_win"], file_k7_fallback=c.get("k7_fallback")))
rej = holm({r["name"]: r["my_p"] for r in res})
m = len(res)
order = sorted(res, key=lambda r: r["my_p"])
for i, r in enumerate(order): r["holm_threshold"] = 0.05 / (m - i)
for r in res:
    r["holm_reject"] = bool(rej[r["name"]])
    r["would_win_without_k7"] = bool(r["holm_reject"] and r["mean_a"] < r["mean_b"])
    r["expected_claims_win"] = False if not e3b["k7_pass"] else r["would_win_without_k7"]

# own permutation check on one claim
chk = next(r for r in res if r["name"] == "ILI T24 tpe vs random @50")
a, _ = vals("tpe", 50); b, _ = vals("random", 50); own_p = my_perm(a, b)

# bootstrap intervals for headline pairs
def boot_paired(a, b, n=20000, seed=7):
    d = a - b; rng = np.random.default_rng(seed); idx = rng.integers(0, len(d), (n, len(d)))
    mm = d[idx].mean(1); return float(d.mean()), float(np.quantile(mm, .025)), float(np.quantile(mm, .975))
def boot_unpaired(a, b, n=20000, seed=7):
    rng = np.random.default_rng(seed)
    mm = a[rng.integers(0, len(a), (n, len(a)))].mean(1) - b[rng.integers(0, len(b), (n, len(b)))].mean(1)
    return float(a.mean() - b.mean()), float(np.quantile(mm, .025)), float(np.quantile(mm, .975))
boots = []
for ma, mb in [("tpe", "random"), ("qwen_prompted", "random"), ("qwen_prompted", "tpe")]:
    for bud in (25, 50):
        a, _ = vals(ma, bud); b, _ = vals(mb, bud)
        if len(a) == len(b):
            d, lo, hi = boot_paired(a, b); kind = "paired (same search seed index)"
            boots.append(dict(pair=f"{ma} vs {mb} @{bud}", kind=kind, n_a=len(a), n_b=len(b), mean_diff=d, ci95=[lo, hi]))
        else:
            d, lo, hi = boot_unpaired(a, b)
            boots.append(dict(pair=f"{ma} vs {mb} @{bud}", kind="unpaired (seed counts differ)", n_a=len(a), n_b=len(b), mean_diff=d, ci95=[lo, hi]))
            common = sorted(set(runs[ma]) & set(runs[mb]))
            ac = np.array([regret(runs[ma][s]["trace"], bud * 30, s)[0] for s in common])
            bc = np.array([regret(runs[mb][s]["trace"], bud * 30, s)[0] for s in common])
            d, lo, hi = boot_paired(ac, bc)
            boots.append(dict(pair=f"{ma} vs {mb} @{bud}", kind=f"supplementary paired on shared seeds {common[0]}..{common[-1]}", n_a=len(ac), n_b=len(bc), mean_diff=d, ci95=[lo, hi]))

out = dict(table=dict(rows=len(rows), configs=len(obs), seed_count_histogram=dict(seedcounts), duplicate_config_seed=dup,
                      diverged=ndiv, best_true=best_true, sigma_pooled=sigma, fallback=fallback),
           trace_consistency_issues=trace_issues, e3b_k7_pass=e3b["k7_pass"], n_claims=len(res), claims=res,
           own_permutation_check=dict(claim=chk["name"], stats_p=chk["my_p"], own_p=own_p, file_p=chk["file_p"]),
           bootstrap=boots,
           all_claims_win_false=all(r["file_claims_win"] is False for r in res),
           all_k7_fallback=all(r["file_k7_fallback"] is True for r in res),
           max_value_diff=max(r["max_abs_value_diff"] for r in res),
           max_p_diff=max(abs(r["my_p"] - r["file_p"]) for r in res))
json.dump(out, open(f"{OUT}/rescore.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "claims"}, indent=1))
for r in res:
    print(f"{r['name']:45s} {r['file_p']:.6f} {r['my_p']:.6f} {r['max_abs_value_diff']:.2e} rej={r['holm_reject']} thr={r['holm_threshold']:.5f} A={r['mean_a']:.3f} B={r['mean_b']:.3f} ho={r['heldout_all']} n={r['n_a']}/{r['n_b']}")
