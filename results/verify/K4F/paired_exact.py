"""Exact bootstrap distribution of the mean paired difference (10 seeds) and the Monte Carlo spread of 4000-resample endpoints."""
import itertools
import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
comps = np.array([np.bincount(c, minlength=10) for c in itertools.combinations_with_replacement(range(10), 10)])  # 92,378 count vectors
logw = np.array([math.lgamma(11) - sum(math.lgamma(k + 1) for k in row) for row in comps]) - 10 * math.log(10)
w = np.exp(logw)
res = {}
for d in ("ETTh1", "ILI"):
    j = json.loads((OUT / f"rescore_{d}.json").read_text())
    for name, v in j["paired"].items():
        diff = np.array(v["per_seed_diff"])
        means = comps @ diff / 10
        order = np.argsort(means, kind="stable")
        cdf = np.cumsum(w[order])
        q = lambda p: float(means[order][np.searchsorted(cdf, p)])  # noqa: E731
        lows, highs = [], []
        for r in range(2000):
            g = np.random.default_rng(5_000_000 + r)
            bt = diff[g.integers(0, 10, (4000, 10))].mean(axis=1)
            lows.append(np.quantile(bt, 0.025))
            highs.append(np.quantile(bt, 0.975))
        lows, highs = np.array(lows), np.array(highs)
        f = v["file"]
        res[f"{d} {name}"] = {
            "total_weight": float(w.sum()), "exact_q025": q(0.025), "exact_q975": q(0.975),
            "file_low": f["low"], "file_high": f["high"],
            "rep_low_2.5_97.5": [float(np.quantile(lows, 0.025)), float(np.quantile(lows, 0.975))],
            "rep_high_2.5_97.5": [float(np.quantile(highs, 0.025)), float(np.quantile(highs, 0.975))],
            "file_low_rank": float((lows < f["low"]).mean() + 0.5 * (lows == f["low"]).mean()),
            "file_high_rank": float((highs < f["high"]).mean() + 0.5 * (highs == f["high"]).mean()),
        }
        x = res[f"{d} {name}"]
        print(f"{d} {name}: exact [{x['exact_q025']:+.5f}, {x['exact_q975']:+.5f}]  file [{f['low']:+.5f}, {f['high']:+.5f}]  "
              f"95% band of 4000-resample low {x['rep_low_2.5_97.5'][0]:+.5f}..{x['rep_low_2.5_97.5'][1]:+.5f} (file rank {x['file_low_rank']:.3f}), "
              f"high {x['rep_high_2.5_97.5'][0]:+.5f}..{x['rep_high_2.5_97.5'][1]:+.5f} (file rank {x['file_high_rank']:.3f})")
(OUT / "paired_exact.json").write_text(json.dumps(res, indent=2) + "\n")
