"""Snapshot check of the UNCOMMITTED working-tree report.py arms_section (seen modified 5 Dec 00:43): its table,
generated in memory (nothing written to the repo), against my own numbers from the ledger. Text check only."""
import json, sys
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
REPO = Path("/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning")
sys.path.insert(0, str(REPO / "scripts"))
import report  # noqa
rows = [json.loads(l) for l in open(REPO / "results/ledger.jsonl") if l.strip()]
gen = report.arms_section(rows, verify_dir=Path("/nonexistent"))
g = defaultdict(list)
for r in rows:
    if r["item"] == "E6":
        g[(r["dataset"], str(r["horizon"]), r["config_id"])].append(r)
mism, n = 0, 0
tab = [l for l in gen if l.startswith("| ") and not l.startswith("| dataset")]
for l in tab:
    c = [x.strip() for x in l.strip("|").split("|")]
    rs = g[(c[0], c[1], c[2])]
    v = np.array([r["best_val_mse"] for r in rs])
    cards = Counter(r["gpu"] for r in rs)
    exp = [str(len(rs)), f"{v.mean():.4f}", f"{v.std(ddof=1):.4f}", f"{np.mean([r['val_curve'][29] for r in rs]):.4f}",
           f"{np.mean([min(r['val_curve'][:30]) for r in rs]):.4f}",
           ", ".join(f"{k} on {gname}" for gname, k in sorted(cards.items())),
           ", ".join(str(w) for w in sorted({r['val']['n_samples'] for r in rs}))]
    for e, f in zip(exp, c[3:]):
        n += 1
        if e != f: mism += 1; print("MISMATCH", c[:3], e, f)
print(f"working-tree arms_section: {len(tab)} rows (E6 only: {all(not 'RQ3C' in l for l in tab)}), {n} cells, {mism} mismatches")
print("title:", [l for l in gen if l.startswith('## ')])
