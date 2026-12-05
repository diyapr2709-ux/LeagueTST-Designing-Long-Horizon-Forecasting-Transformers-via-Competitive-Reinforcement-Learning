"""Check the regenerated (uncommitted, 5 Dec 00:53) docs/REPORT_DRAFT.md E6 section cell by cell against my
ledger numbers, and the caption's hand-typed facts against the ledger."""
import json
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
REPO = Path("/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning")
d = (REPO / "docs/REPORT_DRAFT.md").read_text().splitlines()
s = next(i for i, l in enumerate(d) if l.startswith("## E6:")); e = next(i for i in range(s + 1, len(d)) if d[i].startswith("## "))
sec = d[s:e]
rows = [json.loads(l) for l in open(REPO / "results/ledger.jsonl") if l.strip()]
g = defaultdict(list)
for r in rows:
    if r["item"] == "E6":
        g[(r["dataset"], str(r["horizon"]), r["config_id"])].append(r)
tab = [l for l in sec if l.startswith("| ") and not l.startswith("| dataset")]
mism = n = 0
for l in tab:
    c = [x.strip() for x in l.strip("|").split("|")]
    rs = g[(c[0], c[1], c[2])]
    v = np.array([r["best_val_mse"] for r in rs]); cards = Counter(r["gpu"] for r in rs)
    exp = [str(len(rs)), f"{v.mean():.4f}", f"{v.std(ddof=1):.4f}", f"{np.mean([r['val_curve'][29] for r in rs]):.4f}",
           f"{np.mean([min(r['val_curve'][:30]) for r in rs]):.4f}", ", ".join(f"{k} on {gn}" for gn, k in sorted(cards.items())),
           ", ".join(str(w) for w in sorted({r['val']['n_samples'] for r in rs}))]
    for a, b in zip(exp, c[3:]):
        n += 1; mism += a != b
        if a != b: print("MISMATCH", c[:3], a, b)
print(f"regenerated draft E6 section lines {s+1}-{e}: {len(tab)} rows, {n} cells, {mism} mismatches; RQ3C rows in E6 table: {sum('RQ3C' in l or 'revin_off' in l or 'bridge' in l for l in tab)}")
e6 = [r for r in rows if r["item"] == "E6"]; e1 = [r for r in rows if r["item"] == "E1"]
print("caption facts: seeds", sorted({r['seed'] for r in e6}), "| epochs/patience", sorted({(r['training']['epochs'], r['training']['patience']) for r in e6}),
      "| E1 selection epochs/patience", sorted({(r['training']['epochs'], r['training']['patience']) for r in e1}),
      "| any L4", any('L4' in r['gpu'] for r in e6),
      "| ETTh1 table_best+twin GPUs", sorted({r['gpu'] for r in e6 if r['dataset']=='ETTh1' and r['config_id']!='patchtst42'}),
      "| ETTh1 patchtst42 GPUs", dict(Counter(r['gpu'] for r in e6 if r['dataset']=='ETTh1' and r['config_id']=='patchtst42')))
