"""Recompute every number of the report's E6 section from results/ledger.jsonl (no scripts/report.py import).

Parses the section out of docs/REPORT_DRAFT.md, recomputes each cell with NumPy (float64, SD with ddof 1) and
compares the formatted strings. Also flags any value within 5e-9 of a 4-decimal rounding boundary.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path("/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning")
out = []


def say(s=""):
    out.append(s)
    print(s)


draft = (REPO / "docs" / "REPORT_DRAFT.md").read_text().splitlines()
start = next(i for i, l in enumerate(draft) if l.startswith("## E6:"))
end = next(i for i in range(start + 1, len(draft)) if draft[i].startswith("## "))
section = draft[start:end]
say(f"E6 section: docs/REPORT_DRAFT.md lines {start + 1} to {end} ({len(section)} lines)")
table = [l for l in section if l.startswith("| ") and not l.startswith("| dataset") and not l.startswith("|---")]
say(f"table rows in draft: {len(table)}")

rows = [json.loads(l) for l in open(REPO / "results/ledger.jsonl", encoding="utf-8") if l.strip()]
groups = defaultdict(list)
for r in rows:
    if r["item"] in ("E6", "RQ3C"):
        groups[(r["dataset"], int(r["horizon"]), r["config_id"], r["item"])].append(r)


def near_boundary(x: float) -> bool:
    s = x * 1e4
    return abs((s - np.floor(s)) - 0.5) < 5e-5


mine = {}
for (ds, h, arm, item), g in groups.items():
    v = np.array([r["best_val_mse"] for r in g], dtype=np.float64)
    c = [r["val_curve"] for r in g]
    at30 = np.array([x[29] for x in c])
    b30 = np.array([min(x[:30]) for x in c])
    gpus = sorted({r.get("gpu") or r.get("device") for r in g})
    label = arm if item == "E6" else f"{arm} ({item}, {', '.join(gpus)})"
    vals = {"n": len(v), "mean": v.mean(), "sd": v.std(ddof=1), "at30": at30.mean(), "best30": b30.mean()}
    for k in ("mean", "sd", "at30", "best30"):
        if near_boundary(vals[k]):
            say(f"  near rounding boundary: {ds} {h} {arm} {k} = {vals[k]!r}")
    mine[(ds, str(h), label)] = vals
    if any(len(x) != 100 for x in c):
        say(f"  curve length not 100 in {ds} {h} {arm} {item}")

mismatch = 0
checked = 0
for line in table:
    cells = [x.strip() for x in line.strip("|").split("|")]
    ds, h, label, n, mean, sd, at30, b30 = cells
    m = mine.get((ds, h, label))
    if m is None:
        say(f"  NO LEDGER GROUP for draft row: {line}")
        mismatch += 1
        continue
    exp = [str(m["n"]), f"{m['mean']:.4f}", f"{m['sd']:.4f}", f"{m['at30']:.4f}", f"{m['best30']:.4f}"]
    got = [n, mean, sd, at30, b30]
    checked += 5
    for name, e, f in zip(("seeds", "mean", "SD", "at epoch 30", "best 1-30"), exp, got):
        if e != f:
            mismatch += 1
            say(f"  MISMATCH {ds} T={h} {label} {name}: expected {e}, draft {f}")
say(f"ledger groups (E6 + RQ3C): {len(mine)}; draft rows matched to a group: "
    f"{sum(1 for l in table if (lambda c: (c[0], c[1], c[2]) in mine)([x.strip() for x in l.strip('|').split('|')]))}")
missing = set(mine) - {tuple(x.strip() for x in l.strip("|").split("|")[:3]) for l in table}
say(f"ledger groups absent from the draft: {sorted(missing)}")
say(f"cells checked: {checked}; mismatches: {mismatch}")

# Numbers in the caption (outside the table)
caption = " ".join(l for l in section if l and not l.startswith("|") and not l.startswith("## "))
say("numbers in caption/title text: " + str(re.findall(r"\d+(?:[-.]\d+)?", caption + " " + section[0])))
e6 = [r for r in rows if r["item"] == "E6"]
rq = [r for r in rows if r["item"] == "RQ3C"]
say(f"'100 epochs' check: E6 epochs_run set {sorted({r['epochs_run'] for r in e6})}, training.epochs "
    f"{sorted({r['training']['epochs'] for r in e6})}; RQ3C epochs_run {sorted({r['epochs_run'] for r in rq})}")
(HERE / "table_rescore.json").write_text(json.dumps({f"{k[0]}|{k[1]}|{k[2]}": v for k, v in mine.items()}, indent=1, default=float) + "\n")
(HERE / "table_rescore.txt").write_text("\n".join(out) + "\n")
