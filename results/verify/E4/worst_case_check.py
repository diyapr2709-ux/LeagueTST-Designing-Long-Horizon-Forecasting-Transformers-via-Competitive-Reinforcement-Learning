"""Check the working tree's E4 worst_case fields, primary fields and report.e4_interpretation (verifier, 29 Nov)."""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
V = Path(__file__).resolve().parent
ROOT = Path("/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning")
spec = importlib.util.spec_from_file_location("v", str(V / "verify.py")); v = importlib.util.module_from_spec(spec); spec.loader.exec_module(v)
wt = json.loads((ROOT / "docs/claims/E4.json").read_text())["claims"]
head = json.loads((V / "E4_claims_HEAD.json").read_text())["claims"]
mine = {c["name"]: c for c in json.loads((V / "rescore.json").read_text())["claims"]}

# (2) primary fields unchanged
strip = lambda c: {k: x for k, x in c.items() if k != "worst_case"}
print("names/order same as HEAD:", [c["name"] for c in wt] == [c["name"] for c in head])
print("primary fields identical to HEAD:", all(strip(a) == b for a, b in zip(wt, head)))
mx = 0.0
for c in wt:
    m = mine[c["name"]]
    if not c.get("not_run"):
        mx = max(mx, np.max(np.abs(np.array(c["a_values"]) - m["my_a_values"])), np.max(np.abs(np.array(c["b_values"]) - m["my_b_values"])))
    assert bool(c["claims_win"]) == m["my_win"] and c["p"] == m["file_p"]
print("max abs diff vs my verified values:", mx, "; claims_win and p as verified: True")

# (1) worst case with my own code (A26; A29: retried runs are None, left out of the observed pool)
sys.path.insert(0, str(ROOT))
from leaguetst.eval.stats import permutation_test as lib_perm
RETRIED = {"grpo_league_from_ILI": [9], "grpo_none_from_ILI": [8]}   # docs/STATE.md 24 Nov evening; e4_analysis.py
runs = {}
for d in ("ILI_T24", "ETTh1_T336"):
    for p in (ROOT / "results/search/E4" / d).glob("*_runs.jsonl"):
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line); runs.setdefault((d, r["method"]), []).append(int(r["seed"]))
out, pvals = {}, {}
for c in wt:
    if c.get("not_run"):
        out[c["name"]] = {"p": 1.0, "diff": None}; continue
    s = c["source"]; d = Path(s["runs_dir"]).name
    def arm(method, vals):
        seeds = sorted(runs[(d, method)]); assert seeds == list(range(len(seeds))) and len(seeds) == len(vals)
        failed = set(RETRIED.get(method, []))
        return [None if i in failed else x for i, x in enumerate(vals)], sorted(failed)
    a, fa = arm(s["method"], c["a_values"]); b, fb = arm(s["baseline"], c["b_values"])
    pool = [x for x in a + b if x is not None]
    A = np.array([max(pool) if x is None else x for x in a]); B = np.array([min(pool) if x is None else x for x in b])
    # the other convention (retried run's own value kept in the pool) for comparison
    pool2 = c["a_values"] + c["b_values"]
    A2 = np.array([max(pool2) if x is None else x for x in a]); B2 = np.array([min(pool2) if x is None else x for x in b])
    pe, _ = v.exact_perm(A, B)
    out[c["name"]] = {"failed": {"test": fa, "comparator": fb}, "diff": float(A.mean() - B.mean()), "my_exact_p": pe,
                      "lib_p_on_my_arrays": lib_perm(A, B)["p"], "diff_other_convention": float(A2.mean() - B2.mean())}
    pvals[c["name"]] = pe
for fam in sorted({c["family"] for c in wt}):
    names = [c["name"] for c in wt if c["family"] == fam]
    h_mine = v.my_holm({n: (1.0 if out[n]["diff"] is None else out[n]["my_exact_p"]) for n in names})
    h_file = v.my_holm({n: next(c for c in wt if c["name"] == n)["worst_case"]["p"] for n in names})
    for n in names:
        c = next(x for x in wt if x["name"] == n); o = out[n]
        o["my_reject"] = h_mine[n]["reject"]; o["reject_on_file_p"] = h_file[n]["reject"]
        o["my_win"] = bool(not c.get("not_run") and not c.get("k7_fallback") and o["my_reject"] and o["diff"] < 0)
ok = True
for c in wt:
    w, o = c["worst_case"], out[c["name"]]
    if o["diff"] is None:
        same = w == {"p": 1.0, "rejected_after_holm": False, "win": False}
    else:
        same = (w["failed_or_retried"] == o["failed"] and abs(w["diff"] - o["diff"]) < 1e-15 and w["p"] == o["lib_p_on_my_arrays"]
                and w["rejected_after_holm"] == o["my_reject"] == o["reject_on_file_p"] and w["win"] == o["my_win"])
    ok &= same
    print(f"{c['name'][:66]:66s} file p {w['p']:.6g} my exact {o.get('my_exact_p', 1.0):.6g} diff {o['diff'] if o['diff'] is None else round(o['diff'], 6)} "
          f"other-conv {o.get('diff_other_convention')} rej {w['rejected_after_holm']}/{o['my_reject']} win {w['win']}/{o['my_win']} match {same}")
print("all worst_case fields match:", ok)

# (3) e4_interpretation on the file's claims, and my own reading of the prereg
spec = importlib.util.spec_from_file_location("report", str(ROOT / "scripts/report.py")); rep = importlib.util.module_from_spec(spec); spec.loader.exec_module(rep)
for line in rep.e4_interpretation(wt): print("INTERP", line)
for tgt in ("ETTh1", "ILI"):
    for fam, label in (("E4 family 1 transfer", "transfer win"), ("E4 family 2 league", "competitive")):
        m = [c for c in wt if c["family"] == fam and c["source"]["dataset"] == tgt]
        print("MINE", tgt, label, "primary", all(c["claims_win"] for c in m), "worst", all(out[c["name"]].get("my_win", False) for c in m),
              [(c["name"].split(" vs ")[1], c["claims_win"]) for c in m])
(V / "worst_case_check.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
