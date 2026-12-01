"""Independent re-score of AB7 part 1 (a) to (c), written from the registration only.

Reads only ledger items E1, E3b, E6, PICK (through safe_ledger), the E3 random-search
run file, results/e4b/power.json and results/ablations/ST-power.json.
"""
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import safe_ledger

REPO = Path(safe_ledger.LEDGER).parents[1]
OUT = Path(__file__).resolve().parent / "verify_out.json"

TABLES = {"ETTh1": 336, "ILI": 24}
SD = {"ETTh1": 0.0132, "ILI": 0.009787}  # pooled seed SD as printed in docs/REPORT_DRAFT.md
FRESH = (4001, 4002)
SEARCH_SEEDS = list(range(30))
BUDGETS = (25, 50)
EPOCHS_PER_RUN = 30
E6_SELECTING = {2021, 2022, 2023}
N_BOOT = 4000


def load():
    by = defaultdict(list)
    for r in safe_ledger.rows(["E1", "E3b", "E6", "PICK"]):
        by[(r["item"], r["dataset"], int(r["horizon"]))].append(r)
    return by


def true_values(e1_rows):
    """E1 multi-seed mean of best_val_mse per config (non-finite -> 10x largest finite, as Table does)."""
    finite = [float(r["best_val_mse"]) for r in e1_rows if math.isfinite(float(r["best_val_mse"]))]
    penalty = 10 * max(finite)
    per = defaultdict(dict)
    for r in e1_rows:
        b = float(r["best_val_mse"])
        per[r["config_id"]][int(r["seed"])] = b if math.isfinite(b) else penalty
    return {c: float(np.mean(list(s.values()))) for c, s in per.items()}, {c: sorted(s) for c, s in per.items()}


def picks_for(dataset, horizon):
    path = REPO / "results" / "search" / "E3" / f"{dataset}_T{horizon}" / "cpu_runs.jsonl"
    runs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    runs = [r for r in runs if r["method"] == "random"]
    assert sorted(int(r["seed"]) for r in runs) == SEARCH_SEEDS, "expected one random run per seed 0..29"
    out = {}
    for r in sorted(runs, key=lambda r: int(r["seed"])):
        row = {}
        for b in BUDGETS:
            inc = None
            for spent, cid in r["trace"]:
                if spent <= b * EPOCHS_PER_RUN:
                    inc = cid
                else:
                    break
            assert inc is not None
            row[b] = inc
        out[int(r["seed"])] = row
    return out


def ci(boots):
    return [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]


def main():
    by = load()
    st = json.loads((REPO / "results" / "ablations" / "ST-power.json").read_text())
    pw = json.loads((REPO / "results" / "e4b" / "power.json").read_text())
    result = {}
    for t, h in TABLES.items():
        sd = SD[t]
        tv, e1_seeds = true_values(by[("E1", t, h)])

        # Random search side: picks and their fresh-seed values.
        picks = picks_for(t, h)
        pick_rows = defaultdict(dict)
        for r in by[("PICK", t, h)]:
            s = int(r["seed"])
            if s in FRESH:
                assert s not in pick_rows[r["config_id"]], "duplicate PICK row"
                pick_rows[r["config_id"]][s] = r
        fresh = {}
        used_pick_rows = {}
        for s, row in picks.items():
            for b, cid in row.items():
                assert all(x in pick_rows[cid] for x in FRESH), f"pick {cid} lacks fresh seeds"
                fresh[cid] = float(np.mean([float(pick_rows[cid][x]["best_val_mse"]) for x in FRESH]))
                for x in FRESH:
                    used_pick_rows[(cid, x)] = pick_rows[cid][x]
        v = {b: np.array([fresh[picks[s][b]] for s in SEARCH_SEEDS]) for b in BUDGETS}
        v["mean_25_50"] = (v[25] + v[50]) / 2
        pick_devices = Counter(f"{r['device']}:{r['gpu']}" for r in used_pick_rows.values())

        # Primary near-oracle: E3b seed 3001, top 5 by E1 true value among the 64 with an E3b row.
        e3b = {r["config_id"]: r for r in by[("E3b", t, h)] if int(r["seed"]) == 3001}
        assert len(e3b) == 64
        ranked = sorted(e3b, key=lambda c: (tv[c], c))
        top5 = ranked[:5]
        tie_check = [tv[c] for c in ranked[:6]]
        primary_vals = np.array([float(e3b[c]["best_val_mse"]) for c in top5])
        primary_devices = Counter(f"{e3b[c]['device']}:{e3b[c]['gpu']}" for c in top5)

        # Sensitivity near-oracle: E6 table_best at this table's horizon, seeds other than 2021-2023,
        # min of val_curve over epochs 1-30.
        e6 = sorted((r for r in by[("E6", t, h)] if r["config_id"] == "table_best"
                     and int(r["seed"]) not in E6_SELECTING), key=lambda r: int(r["seed"]))
        e6_seeds = [int(r["seed"]) for r in e6]
        for r in e6:
            assert len(r["val_curve"]) >= 30 and all(math.isfinite(x) for x in r["val_curve"][:30])
        sens_vals = np.array([min(r["val_curve"][:30]) for r in e6])
        sens_devices = Counter(f"{r['device']}:{r['gpu']}" for r in e6)
        e6_best_val = [float(r["best_val_mse"]) for r in e6]

        # Y.
        y_e4b = [p["detectable_primary_n20_sd_units"] for p in pw[t]["pairs"].values()]
        pat = re.compile(rf"^{t} picks: (\S+) vs random @(\d+)$")
        y_b = {b: {} for b in BUDGETS}
        for row in st["rows"]:
            m = pat.match(row.get("comparison", ""))
            if m and int(m.group(2)) in BUDGETS:
                y_b[int(m.group(2))][m.group(1)] = row["detectable_80"] / sd
        Y = {"25": [min(y_b[25].values()), max(y_b[25].values())],
             "50": [min(y_b[50].values()), max(y_b[50].values())],
             "mean_25_50": [min(y_e4b), max(y_e4b)]}

        # X and bootstrap.
        readings = {}
        for name, near in (("primary", primary_vals), ("sensitivity", sens_vals)):
            rng = np.random.default_rng(0)
            idx_s = rng.integers(0, len(SEARCH_SEEDS), (N_BOOT, len(SEARCH_SEEDS)))
            idx_n = rng.integers(0, len(near), (N_BOOT, len(near)))
            near_boot = near[idx_n].mean(axis=1)
            ends = {}
            for key in ("25", "50", "mean_25_50"):
                arr = v[int(key)] if key in ("25", "50") else v["mean_25_50"]
                x = (arr.mean() - near.mean()) / sd
                boots = (arr[idx_s].mean(axis=1) - near_boot) / sd
                ends[key] = {"X": float(x), "ci95": ci(boots), "random_mean": float(arr.mean()),
                             "near_oracle_mean": float(near.mean())}
            readings[name] = ends

        classes = {}
        for key in ("25", "50", "mean_25_50"):
            lo_y, hi_y = Y[key]
            per = {}
            for name in readings:
                lo, hi = readings[name][key]["ci95"]
                per[name] = "exists" if lo >= hi_y else ("absent" if hi < lo_y else "undetermined")
            final = per["primary"] if per["primary"] == per["sensitivity"] else "undetermined"
            classes[key] = {"per_reading": per, "class": final}

        result[t] = {
            "horizon": h, "pooled_sd": sd,
            "picks": {str(s): {str(b): picks[s][b] for b in BUDGETS} for s in SEARCH_SEEDS},
            "distinct_picks": {str(b): len({picks[s][b] for s in SEARCH_SEEDS}) for b in BUDGETS},
            "pick_fresh_values": {str(b): v[b].tolist() for b in BUDGETS},
            "pick_devices": dict(pick_devices),
            "primary": {"configs": top5, "e1_true_values": [tv[c] for c in top5],
                        "e1_seeds": [e1_seeds[c] for c in top5], "e3b_seed": 3001,
                        "e3b_values": primary_vals.tolist(), "devices": dict(primary_devices),
                        "rank6_true_value": tie_check[5]},
            "sensitivity": {"seeds": e6_seeds, "min_val_curve_1_30": sens_vals.tolist(),
                            "best_val_mse": e6_best_val, "devices": dict(sens_devices)},
            "Y": Y, "Y_rows": {str(b): y_b[b] for b in BUDGETS},
            "Y_e4b_pairs": {k: p["detectable_primary_n20_sd_units"] for k, p in pw[t]["pairs"].items()},
            "readings": readings, "classes": classes,
        }
    OUT.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    for t, r in result.items():
        print(f"== {t} T{r['horizon']} sd {r['pooled_sd']}  distinct picks {r['distinct_picks']}  pick devices {r['pick_devices']}")
        print("   primary configs", r["primary"]["configs"], "E3b vals", [round(x, 6) for x in r["primary"]["e3b_values"]],
              "devices", r["primary"]["devices"], "rank6 tv", r["primary"]["rank6_true_value"],
              "top5 tv", [round(x, 6) for x in r["primary"]["e1_true_values"]], "E1 seeds", r["primary"]["e1_seeds"])
        print("   sensitivity seeds", r["sensitivity"]["seeds"], "vals", [round(x, 6) for x in r["sensitivity"]["min_val_curve_1_30"]],
              "devices", r["sensitivity"]["devices"])
        for key in ("25", "50", "mean_25_50"):
            print(f"   @{key:10s} Y [{r['Y'][key][0]:.4f}, {r['Y'][key][1]:.4f}]  " + "  ".join(
                f"{n}: X {r['readings'][n][key]['X']:.6f} [{r['readings'][n][key]['ci95'][0]:.6f}, {r['readings'][n][key]['ci95'][1]:.6f}] {r['classes'][key]['per_reading'][n]}"
                for n in ("primary", "sensitivity")) + f"  => {r['classes'][key]['class']}")


if __name__ == "__main__":
    main()
