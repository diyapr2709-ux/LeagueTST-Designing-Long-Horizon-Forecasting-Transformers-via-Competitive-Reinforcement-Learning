"""A39 re-score: seed-level selection optimism from the E6 ledger rows alone.

Written from the A39 registration: E6 rows at ETTh1 T=336 (table_best, patchtst42, table_best_revin_on) and ILI
T=24 (table_best, patchtst42); per run the best validation MSE in epochs 1 to 30 (min of val_curve[:30]) and the
final best_val_mse; per arm mean over seeds 2024-2030 minus mean over seeds 2021-2023 with a Welch 95% interval
(Welch-Satterthwaite df, own formula); table_best's E1 values at seeds 2021-2023. Config ids are rebuilt from
model_config with my own format string. Nothing from scripts/ or leaguetst/ is imported.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t
from scipy.stats import ttest_ind

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HEAD, ROOT, Comparer, read_ledger, sha256  # noqa: E402

TOL = 1e-9
ARMS = {("ETTh1", 336): ("table_best", "patchtst42", "table_best_revin_on"), ("ILI", 24): ("table_best", "patchtst42")}
SEL, FRESH = (2021, 2022, 2023), tuple(range(2024, 2031))


def cid_of(mc: dict) -> str:
    return (f"p{mc['patch_len']}s{mc['stride']}l{mc['n_layers']}h{mc['n_heads']}d{mc['d_model']}f{mc['ff_ratio']}"
            f"r{round(mc['dropout'] * 10)}n{int(bool(mc['instance_norm']))}{'i' if mc['channel_mode'] == 'independent' else 'm'}")


def welch(sel, fresh, level=0.95):
    a, b = [float(v) for v in sel], [float(v) for v in fresh]
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    va = sum((v - ma) ** 2 for v in a) / (len(a) - 1) / len(a)
    vb = sum((v - mb) ** 2 for v in b) / (len(b) - 1) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    q = float(student_t.ppf(1 - (1 - level) / 2, df))
    d = mb - ma
    se = math.sqrt(va + vb)
    return {"selection_mean": ma, "fresh_mean": mb, "diff": d, "se": se, "df": df, "level": level,
            "low": d - q * se, "high": d + q * se}


def main() -> int:
    rows = read_ledger()
    path = ROOT / "results" / "optimism" / "selection_seeds.json"
    rec = json.loads(path.read_text())
    cmp = Comparer(TOL)
    cmp.check("git_hash", rec["git_hash"], HEAD)
    cmp.check("selection_seeds", rec["selection_seeds"], list(SEL))
    cmp.check("fresh_seeds", rec["fresh_seeds"], list(FRESH))
    cmp.check("epochs", rec["epochs"], 30)
    cmp.check("level", rec["level"], 0.95)
    cmp.check("settings", sorted(rec["settings"]), sorted(f"{d}_T{h}" for d, h in ARMS))
    for (dataset, horizon), arms in ARMS.items():
        rs = rec["settings"][f"{dataset}_T{horizon}"]
        cmp.check(f"{dataset}.arms", sorted(rs["arms"]), sorted(arms))
        for arm in arms:
            runs = [r for r in rows if r["item"] == "E6" and r["dataset"] == dataset and int(r["horizon"]) == horizon
                    and r["config_id"] == arm]
            seeds = sorted(int(r["seed"]) for r in runs)
            cmp.check(f"{dataset}.{arm}.seeds", seeds, sorted(SEL + FRESH))
            cmp.check(f"{dataset}.{arm}.one config", len({json.dumps(r["model_config"], sort_keys=True) for r in runs}), 1)
            by_seed = {int(r["seed"]): r for r in runs}
            e = rs["arms"][arm]
            cmp.check(f"{dataset}.{arm}.config_id", e["config_id"], cid_of(runs[0]["model_config"]))
            cmp.check(f"{dataset}.{arm}.selected", e["selected"], arm == "table_best")
            best, final = {}, {}
            for s, r in by_seed.items():
                curve = [float(v) for v in r["val_curve"][:30]]
                assert len(curve) == 30 and all(math.isfinite(v) for v in curve)
                best[s], final[s] = min(curve), float(r["best_val_mse"])
                rec_seed = e["seeds"][str(s)]
                cmp.check(f"{dataset}.{arm}.{s}.best_in_epochs_1_30", rec_seed["best_in_epochs_1_30"], best[s])
                cmp.check(f"{dataset}.{arm}.{s}.final", rec_seed["final"], final[s])
                cmp.check(f"{dataset}.{arm}.{s}.gpu", rec_seed["gpu"], r.get("gpu") or r.get("device") or "unknown")
                cmp.check(f"{dataset}.{arm}.{s}.row_id", rec_seed["row_id"], r["row_id"])
            for key, vals in (("best_in_epochs_1_30", best), ("final", final)):
                w = welch([vals[s] for s in SEL], [vals[s] for s in FRESH])
                for k, v in w.items():
                    cmp.check(f"{dataset}.{arm}.{key}.{k}", e[key][k], v)
                # scipy cross-check of the Welch interval
                ci = ttest_ind([vals[s] for s in FRESH], [vals[s] for s in SEL], equal_var=False).confidence_interval(0.95)
                cmp.check(f"{dataset}.{arm}.{key}.scipy.low", e[key]["low"], float(ci.low))
                cmp.check(f"{dataset}.{arm}.{key}.scipy.high", e[key]["high"], float(ci.high))
            if arm == "table_best":
                cid = cid_of(runs[0]["model_config"])
                ref = e["e1_reference"]
                cmp.check(f"{dataset}.e1.config_id", ref["config_id"], cid)
                vals = {}
                for s in SEL:
                    found = [r for r in rows if r["item"] == "E1" and r["dataset"] == dataset and int(r["horizon"]) == horizon
                             and r["config_id"] == cid and int(r["seed"]) == s]
                    cmp.check(f"{dataset}.e1.rows_per_seed.{s}", ref["rows_per_seed"][str(s)], len(found))
                    vals[s] = float(found[0]["best_val_mse"]) if found else None
                    cmp.check(f"{dataset}.e1.values.{s}", ref["values"][str(s)], vals[s])
                cmp.check(f"{dataset}.e1.mean", ref["mean"],
                          float(np.mean(list(vals.values()))) if all(v is not None for v in vals.values()) else None)
    s = cmp.summary()
    s.update({"sha256": sha256(path), "head": HEAD, "pass": not s["mismatches"]})
    (Path(__file__).resolve().parent / "a39_rescore.json").write_text(json.dumps(s, indent=1, sort_keys=True) + "\n")
    print(f"A39 {'PASS' if s['pass'] else 'FAIL'}: {s['values_compared']} values, max |diff| {s['max_abs_diff']:.3e}")
    for x in s["mismatches"]:
        print("   ", x)
    return 0 if s["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
