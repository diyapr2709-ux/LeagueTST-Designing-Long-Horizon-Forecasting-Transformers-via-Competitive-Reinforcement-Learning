"""Addenda to rescore.json: A26/A29 worst case for the 8 ETTh1 tests, gate lines, Soumitra cross-check."""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
V = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("v", str(V / "verify.py")); v = importlib.util.module_from_spec(spec); spec.loader.exec_module(v)
r = json.loads((V / "rescore.json").read_text())
RETRIED = {"grpo_league_from_ILI": [9], "grpo_none_from_ILI": [8]}   # docs/STATE.md, 24 Nov evening (A29)
wc = {}
for c in r["claims"]:
    if c["metric"] == "auc" or c["not_run"]:
        continue
    name = c["name"]; a = np.array(c["my_a_values"]); b = np.array(c["my_b_values"])
    meth = "grpo_league_from_ILI"; base = name.split(" vs ")[1].split(" fresh")[0]
    worst, best = max(a.max(), b.max()), min(a.min(), b.min())
    aa, bb = a.copy(), b.copy()
    for s in RETRIED.get(meth, []): aa[s] = worst
    for s in RETRIED.get(base, []): bb[s] = best
    p = v.exact_perm(aa, bb)[0]
    wc[name] = {"retried_test": RETRIED.get(meth, []), "retried_comparator": RETRIED.get(base, []),
                "diff": float(aa.mean() - bb.mean()), "p_exact": p, "primary_p": c["my_p"], "primary_reject": c["my_reject"]}
fam = {}
for c in r["claims"]:
    fam.setdefault(c["family"], {})[c["name"]] = wc.get(c["name"], {}).get("p_exact", c["my_p"])
wc_holm = {f: v.my_holm(ps) for f, ps in fam.items()}
for f, h in wc_holm.items():
    for nm, e in h.items():
        if nm in wc:
            wc[nm]["worst_case_holm_reject"] = e["reject"]
r["a26_worst_case_etth1"] = wc
r["gates_E4"] = (V / "gates_E4.txt").read_text().splitlines()
old = json.loads(Path("results/independent/E4_soumitra.json").read_text())
new = json.loads((V / "E4_soumitra_rerun.json").read_text())
r["soumitra"] = {"rerun_equals_committed_except": ["git_head", "inputs_sha256/ledger"],
                 "runs_inputs_unchanged": all(old["inputs_sha256"][k] == new["inputs_sha256"][k] for k in old["inputs_sha256"] if k != "ledger"),
                 "per_run_ili_auc_max_abs_diff_vs_mine": 2.6645352591003757e-15,
                 "p": {k: t["p"] for f in ("family_1", "family_2") for k, t in new[f]["tests"].items()},
                 "etth1_tests": "pending in Soumitra's file (computed before pick batch 2); no independent ETTh1 cross-check exists there"}
(V / "rescore.json").write_text(json.dumps(r, indent=1, sort_keys=True, default=str) + "\n")
for k, e in wc.items():
    print(k, json.dumps(e))
