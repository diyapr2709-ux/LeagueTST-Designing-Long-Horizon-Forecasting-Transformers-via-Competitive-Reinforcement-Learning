"""Descriptive numbers for the critic flags (scratchpad only): best-epoch spread and last-epoch vs best value."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
REPO = Path("/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning")
rows = [json.loads(l) for l in open(REPO / "results/ledger.jsonl") if l.strip()]
g = defaultdict(list)
for r in rows:
    if r["item"] == "E6":
        g[(r["dataset"], r["horizon"], r["config_id"])].append(r)
out = ["cell | median best epoch | best epochs >30 | best epoch == 100 | mean(last-epoch val) | mean(best) | mean(last - best)"]
for k in sorted(g):
    rs = g[k]
    be = [r["best_epoch"] for r in rs]
    last = np.mean([r["val_curve"][-1] for r in rs]); best = np.mean([r["best_val_mse"] for r in rs])
    out.append(f"{k} | {np.median(be):.0f} | {sum(b > 30 for b in be)}/10 | {sum(b == 100 for b in be)} | {last:.4f} | {best:.4f} | {last - best:+.4f}")
Path("descriptive.txt").write_text("\n".join(out) + "\n"); print("\n".join(out))
