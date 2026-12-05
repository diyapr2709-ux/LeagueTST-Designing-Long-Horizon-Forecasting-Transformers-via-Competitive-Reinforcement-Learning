"""A7 selection check: is each E6 arm the config A7/A23 says, recomputed from the E1 ledger rows?

Independent code (no scripts/ import). Reads results/ledger.jsonl, results/e3b/ETTh1_T336_top100.txt,
results/table_stats.json, results/e6/*.json, results/picks/ (listing only). Writes selection.json/.txt here.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path("/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning")
out = []


def say(s=""):
    out.append(s)
    print(s)


rows = [json.loads(l) for l in open(REPO / "results" / "ledger.jsonl", encoding="utf-8") if l.strip()]
e1 = [r for r in rows if r["item"] == "E1"]
e6 = [r for r in rows if r["item"] == "E6"]
specs = {f.name: json.loads(f.read_text()) for f in (REPO / "results" / "e6").glob("*.json")}
arm_cfg = {}
for s in specs.values():
    for a in s["arms"]:
        arm_cfg[(s["dataset"], a["name"])] = a["model_config"]
result = {}

for ds, T in (("ETTh1", 336), ("ILI", 24)):
    vals = defaultdict(dict)
    cfgs, fin = {}, []
    for r in e1:
        if r["dataset"] == ds and int(r["horizon"]) == T:
            if r["seed"] in vals[r["config_id"]]:
                raise SystemExit(f"duplicate E1 row {ds} {r['config_id']} {r['seed']}")
            vals[r["config_id"]][r["seed"]] = r["best_val_mse"]
            cfgs[r["config_id"]] = r["model_config"]
            fin.append((r["finished_at"], r["seed"]))
    three = {c: v for c, v in vals.items() if sorted(v) == [2021, 2022, 2023]}
    means = {c: float(np.mean([v[s] for s in (2021, 2022, 2023)])) for c, v in three.items()}
    order = sorted(means, key=means.get)
    best = order[0]
    say(f"{ds} T={T}: {len(vals)} configs, {len(three)} with seeds 2021-2023")
    if ds == "ETTh1":
        top100_file = [ln.strip() for ln in (REPO / "results/e3b/ETTh1_T336_top100.txt").read_text().splitlines()
                       if ln.strip() and not ln.startswith("#")]
        by2021 = sorted(vals, key=lambda c: vals[c][2021])[:100]
        say(f"  configs with 3 seeds == top 100 by seed-2021 value: {set(three) == set(by2021)}; "
            f"== results/e3b/ETTh1_T336_top100.txt: {set(three) == set(top100_file)} ({len(top100_file)} ids)")
    say(f"  best by 3-seed mean: {best} {means[best]:.6f}; runner-up {order[1]} {means[order[1]]:.6f}; "
        f"third {order[2]} {means[order[2]]:.6f}")
    tb = arm_cfg[(ds, "table_best")]
    say(f"  E6 table_best model_config == E1 config of {best}: {tb == cfgs[best]}")
    e6tb = {json.dumps(r["model_config"], sort_keys=True) for r in e6 if r["dataset"] == ds and r["config_id"] == "table_best"}
    say(f"  E6 table_best ledger rows use one model_config equal to it: {e6tb == {json.dumps(cfgs[best], sort_keys=True)}}")
    if ds == "ETTh1":
        twin = dict(cfgs[best]); twin["instance_norm"] = True
        tw = arm_cfg[(ds, "table_best_revin_on")]
        twin_id = best[:-2] + "1" + best[-1]
        say(f"  RevIN-on twin {twin_id}: spec == table_best with instance_norm on: {tw == twin}; "
            f"E1 seed-2021 value {vals[twin_id][2021]:.6f}, rank by seed 2021 "
            f"{sorted(vals, key=lambda c: vals[c][2021]).index(twin_id) + 1} of {len(vals)}")
    st = json.loads((REPO / "results/table_stats.json").read_text())["tables"][ds]
    say(f"  results/table_stats.json best_id {st['best_id']} best {st['best']:.6f}: matches {st['best_id'] == best and abs(st['best'] - means[best]) < 1e-12}")
    say(f"  last E1 row used finished at {max(f for f, _ in fin)}")
    pt = arm_cfg[(ds, "patchtst42")]
    say(f"  patchtst42 spec: {pt}")
    result[ds] = {"best": best, "best_mean": means[best], "runner_up": order[1], "runner_up_mean": means[order[1]],
                  "n_three_seed": len(three), "last_e1_finished": max(f for f, _ in fin)}

# random-search winner (A7) and LeagueTST winner
names = sorted({(r["dataset"], r["config_id"]) for r in e6})
say("")
say(f"E6 arms in the ledger: {names}")
say(f"any E6 arm named like a random-search or LeagueTST winner: "
    f"{[n for n in names if 'random' in n[1] or 'winner' in n[1] or n[1].startswith('rs')]}")
say(f"results/picks/*winner*.json present: {sorted(p.name for p in (REPO / 'results/picks').glob('*winner*'))}")
(HERE / "selection.json").write_text(json.dumps(result, indent=1) + "\n")
(HERE / "selection.txt").write_text("\n".join(out) + "\n")
