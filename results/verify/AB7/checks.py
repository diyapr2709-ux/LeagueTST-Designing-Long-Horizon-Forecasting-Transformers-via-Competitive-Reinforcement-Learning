import json, math, sys
from collections import Counter, defaultdict
import numpy as np
import safe_ledger
from pathlib import Path
REPO = Path(safe_ledger.LEDGER).parents[1]
sys.path.insert(0, str(REPO))
from leaguetst.search.replay import Table, regret_from_trace, no_incumbent_value, load_runs

mine = json.load(open("verify_out.json"))
by = defaultdict(list)
for r in safe_ledger.rows(["E1", "E3b", "E6", "PICK"]):
    by[(r["item"], r["dataset"], int(r["horizon"]))].append(r)
for t, h in (("ETTh1", 336), ("ILI", 24)):
    m = mine[t]
    # 1. picks via the library rule
    table = Table(by[("E1", t, h)])
    fb = no_incumbent_value(table)
    runs = [r for r in load_runs(REPO / "results/search/E3" / f"{t}_T{h}") if r["method"] == "random"]
    ok = all(regret_from_trace(r["trace"], table, b * 30, fb)[1] == m["picks"][str(r["seed"])][str(b)] for r in runs for b in (25, 50))
    print(t, "library picks agree:", ok, "n runs", len(runs))
    # library true_value vs mine for the top 5
    print(t, "library true values agree:", all(abs(table.true_value(c) - v) < 1e-15 for c, v in zip(m["primary"]["configs"], m["primary"]["e1_true_values"])),
          "table.seed_sd()", table.seed_sd())
    # 2. E1 seed counts of the 64 E3b configs
    e1s = Counter((r["config_id"]) for r in by[("E1", t, h)])
    e3b = [r["config_id"] for r in by[("E3b", t, h)]]
    print(t, "E1 seed counts among the 64 E3b configs:", Counter(e1s[c] for c in e3b))
    # 3. E6 epoch indexing
    for r in by[("E6", t, h)]:
        if r["config_id"] == "table_best":
            be = int(r["best_epoch"]); vc = r["val_curve"]
            assert abs(vc[be - 1] - r["best_val_mse"]) < 1e-12, (r["seed"], be)
    print(t, "E6 best_epoch is 1-based: val_curve[best_epoch-1] == best_val_mse for all table_best rows")
    # 4. device counts per budget on the random side
    pr = {(r["config_id"], int(r["seed"])): r for r in by[("PICK", t, h)]}
    for b in ("25", "50"):
        ids = {m["picks"][s][b] for s in m["picks"]}
        print(t, "@", b, "distinct", len(ids), "devices", Counter(f"{pr[(c, s)]['device']} {pr[(c, s)]['gpu']}" for c in ids for s in (4001, 4002)))
    # 5. robustness of classes to level, draw order and SD constant
    v = {b: np.array(m["pick_fresh_values"][b]) for b in ("25", "50")}
    v["mean_25_50"] = (v["25"] + v["50"]) / 2
    near = {"primary": np.array(m["primary"]["e3b_values"]), "sensitivity": np.array(m["sensitivity"]["min_val_curve_1_30"])}
    for label, sd, level, order in (("exact SD", {"ETTh1": 0.013204393978570643, "ILI": 0.009786926438667494}[t], 0.95, "seeds"),
                                    ("90%", m["pooled_sd"], 0.90, "seeds"), ("99%", m["pooled_sd"], 0.99, "seeds"),
                                    ("near first", m["pooled_sd"], 0.95, "near")):
        cls = {}
        for e in ("25", "50", "mean_25_50"):
            per = {}
            ylo, yhi = m["Y"][e]
            if label == "exact SD" and e != "mean_25_50":
                ys = [d * m["pooled_sd"] / sd for d in m["Y_rows"][e].values()]
                ylo, yhi = min(ys), max(ys)
            for n, arr in near.items():
                rng = np.random.default_rng(0)
                if order == "seeds":
                    i = rng.integers(0, 30, (4000, 30)); j = rng.integers(0, len(arr), (4000, len(arr)))
                else:
                    j = rng.integers(0, len(arr), (4000, len(arr))); i = rng.integers(0, 30, (4000, 30))
                bt = (v[e][i].mean(1) - arr[j].mean(1)) / sd
                lo, hi = np.quantile(bt, (1 - level) / 2), np.quantile(bt, 1 - (1 - level) / 2)
                per[n] = "exists" if lo >= yhi else ("absent" if hi < ylo else "undetermined")
            cls[e] = per["primary"] if per["primary"] == per["sensitivity"] else "undetermined"
        print(t, "variant", label, cls)
