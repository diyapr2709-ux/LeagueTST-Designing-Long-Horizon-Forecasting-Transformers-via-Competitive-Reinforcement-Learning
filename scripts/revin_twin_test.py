"""A23's secondary RevIN test, from the saved test runs only (written 29 Nov, before the test evaluation).

Amendment A23 (docs/PLAN.md, 23 Nov): E6 adds the ETTh1 table-best's RevIN-on
twin at 10 seeds; "Secondary test, computed from the saved test runs after the
evaluation: the twin beats the table-best on the 4-horizon test mean (one-sided
seed permutation). Whichever arm wins is reported; there is no swap after the
test."

This script never opens the test split and imports nothing that can: it reads
the per-run files scripts/eval_test.py saves under results/final/test_<id>/
(<arm>_h<horizon>_s<seed>.npy, the per-window test errors) and refuses unless
those files and the prereg are committed unchanged, as eval_test.py
--analyze-only does. The endpoint per seed is the one eval_test.py uses for
the primary comparisons: the mean over horizons of the mean per-window test
MSE. The test is one-sided (H1: the twin's mean endpoint is lower), exact over
all relabellings for 10 seeds against 10, at the prereg's alpha, with no
multiplicity adjustment (one secondary test). The primary comparison
(table_best vs PatchTST/42) is not changed by the outcome.

Example (after the owner has committed results/final/test_final_v1/):
    python scripts/revin_twin_test.py --prereg prereg/final_v1.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TWIN, BASE = "table_best_revin_on_ETTh1", "table_best_ETTh1"
EXACT_LIMIT = 2_000_000


def run_key(arm: str, horizon: int, seed: int) -> str:
    return f"{arm}_h{horizon}_s{seed}"  # the layout of scripts/eval_test.py


def committed_unchanged(path: Path, root: Path) -> bool:
    rel = str(path.resolve().relative_to(root.resolve()))
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=root, capture_output=True).returncode == 0
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=root).returncode == 0
    return tracked and clean


def one_sided_permutation(a: np.ndarray, b: np.ndarray, n_permutations: int = 200_000, seed: int = 0) -> dict:
    """p for H1 mean(a) < mean(b): share of relabellings with a difference at most the observed one."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    pooled = np.concatenate([a, b])
    n, k = len(pooled), len(a)
    observed = a.mean() - b.mean()
    tolerance = 1e-12 * max(1.0, abs(observed))
    total = pooled.sum()
    if math.comb(n, k) <= EXACT_LIMIT:
        hits = count = 0
        for subset in itertools.combinations(range(n), k):
            sum_a = pooled[list(subset)].sum()
            hits += sum_a / k - (total - sum_a) / (n - k) <= observed + tolerance
            count += 1
        p = hits / count
        method = "exact"
    else:
        rng = np.random.default_rng(seed)
        hits = 0
        for _ in range(n_permutations):
            perm = rng.permutation(n)
            hits += pooled[perm[:k]].mean() - pooled[perm[k:]].mean() <= observed + tolerance
        p = (hits + 1) / (n_permutations + 1)
        method = "monte carlo"
    return {"diff": float(observed), "p": float(p), "method": method, "n_a": k, "n_b": n - k}


def endpoints(prereg: dict, save_dir: Path, arm: str) -> tuple[list[int], list[int], dict[int, list[float]]]:
    runs = [r for a in prereg["arms"] if a["name"] == arm for r in a["runs"]]
    if not runs:
        raise ValueError(f"{arm} is not in the prereg")
    horizons = sorted({int(r["horizon"]) for r in runs})
    seeds = sorted({int(r["seed"]) for r in runs})
    per = {s: [float(np.load(save_dir / f"{run_key(arm, h, s)}.npy").mean()) for h in horizons] for s in seeds}
    return horizons, seeds, per


def twin_test(prereg: dict, save_dir: Path) -> dict:
    h_twin, seeds_twin, twin = endpoints(prereg, save_dir, TWIN)
    h_base, seeds_base, base = endpoints(prereg, save_dir, BASE)
    if h_twin != h_base:
        raise ValueError("the twin and the table-best cover different horizons")
    a = np.array([np.mean(twin[s]) for s in seeds_twin])
    b = np.array([np.mean(base[s]) for s in seeds_base])
    test = one_sided_permutation(a, b, seed=int(prereg.get("bootstrap", {}).get("seed", 0)))
    alpha = float(prereg.get("alpha", 0.05))
    beats = bool(test["p"] < alpha and test["diff"] < 0)
    return {"prereg": prereg["id"], "amendment": "A23 (secondary, one-sided seed permutation)",
            "twin": TWIN, "table_best": BASE, "horizons": h_twin, "seeds_twin": seeds_twin, "seeds_table_best": seeds_base,
            "endpoint_twin": a.tolist(), "endpoint_table_best": b.tolist(),
            "per_horizon_mean": {str(h): {"twin": float(np.mean([twin[s][i] for s in seeds_twin])),
                                          "table_best": float(np.mean([base[s][i] for s in seeds_base]))}
                                 for i, h in enumerate(h_twin)},
            "endpoint_diff_twin_minus_table_best": test["diff"], "p_one_sided": test["p"], "method": test["method"],
            "alpha": alpha, "twin_beats_table_best": beats,
            "reported_winner": TWIN if beats else BASE,
            "note": "Whichever arm wins is reported; the primary comparison stays table_best vs PatchTST/42 (A23)."}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prereg", required=True)
    args = parser.parse_args()
    path = Path(args.prereg).resolve()
    prereg = json.loads(path.read_text(encoding="utf-8"))
    save_dir = ROOT / "results" / "final" / f"test_{prereg['id']}"
    saved = sorted(save_dir.iterdir()) if save_dir.exists() else []
    stale = [p for p in saved if not committed_unchanged(p, ROOT)]
    if not saved or stale or not committed_unchanged(path, ROOT):
        print("reads only a committed prereg and committed, unchanged run files under "
              f"{save_dir.relative_to(ROOT)}; commit them with results/test_access.log first")
        return 1
    result = twin_test(prereg, save_dir)
    out = ROOT / "results" / "final" / f"test_{prereg['id']}_revin_twin.json"
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"twin minus table-best endpoint {result['endpoint_diff_twin_minus_table_best']:+.4f}, one-sided p "
          f"{result['p_one_sided']:.4g} ({result['method']}); twin beats table-best: {result['twin_beats_table_best']}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
