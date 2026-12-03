"""The registered ratio reading, from the saved test runs only (written 3 Dec 2026, before the test evaluation).

docs/RQ3_test_plan_2026-12-03.md, Phase 0: for a pair of arms on one dataset, R = (mean over seeds and horizons of
arm a's per-window test MSE) / (the same for arm b), with the two-level bootstrap of scripts/eval_test.py (seed rows
per arm, then one circular window-block resample per horizon shared by both arms; 4,000 resamples; seed 0). "More
than 5% lower" holds for a pair only when the interval of R lies entirely below 0.95, at level 1 - alpha / m over
the m registered primary pairs (table_best against PatchTST/42 per dataset; Bonferroni, at least as strict as Holm);
the 95% interval is reported beside it. Extra pairs (--pair a b) are reported without a claim.

This script never opens the test split and imports nothing that can: it reads the per-run files eval_test.py saves
under results/final/test_<id>/ (<arm>_h<horizon>_s<seed>.npy) and refuses unless those files and the prereg are
committed unchanged, as revin_twin_test.py does.

Example (after the owner has committed results/final/test_<id>/):
    python scripts/ratio_test.py --prereg prereg/final_v2.json --pair patchtst42_revin_off_ETTh1 patchtst42_bridge_ETTh1

Extra pairs carry no threshold flag (A35 addendum 1: the RQ3C ratio is descriptive, no threshold claim; critic
docs/verdicts/RQ3C.md item 7).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaguetst.eval.stats import _block_index  # noqa: E402

THRESHOLD = 0.95
INPUT_LEN = {"ETTh1": 336, "ILI": 104}  # scripts/eval_test.py's block lengths are input_len + horizon


def run_key(arm: str, horizon: int, seed: int) -> str:
    return f"{arm}_h{horizon}_s{seed}"


def committed_unchanged(path: Path, root: Path) -> bool:
    rel = str(path.resolve().relative_to(root.resolve()))
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=root, capture_output=True).returncode == 0
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=root).returncode == 0
    return tracked and clean


def ratio_bootstrap(a: dict[int, np.ndarray], b: dict[int, np.ndarray], blocks: dict[int, int],
                    n_resamples: int = 4000, level: float = 0.95, seed: int = 0) -> dict[str, float]:
    """Interval for R = mean over horizons of a's per-window MSE / the same for b.

    ``a[h]`` and ``b[h]`` are (seeds, windows) arrays at horizon h. Each resample draws seed rows per arm (shared
    across horizons) and, per horizon, one circular block resample of windows shared by both arms: the scheme of
    leaguetst.eval.stats.endpoint_bootstrap, with a ratio of means in place of a difference.
    """
    horizons = sorted(a)
    if not horizons or sorted(b) != horizons:
        raise ValueError("arms must cover the same, non-empty set of horizons")
    for arm in (a, b):
        for h in horizons:
            values = np.asarray(arm[h], dtype=np.float64)
            if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 1 or not np.all(np.isfinite(values)):
                raise ValueError(f"horizon {h}: need a finite (seeds >= 2, windows) array")
            if not np.all(values > 0):
                raise ValueError(f"horizon {h}: per-window MSE must be positive for a ratio")
    n_a = {a[h].shape[0] for h in horizons}
    n_b = {b[h].shape[0] for h in horizons}
    if len(n_a) != 1 or len(n_b) != 1:
        raise ValueError("each arm needs the same seeds at every horizon")
    n_a, n_b = n_a.pop(), n_b.pop()
    rng = np.random.default_rng(seed)
    ratios = np.empty(n_resamples)
    for r in range(n_resamples):
        sa = rng.integers(0, n_a, n_a)
        sb = rng.integers(0, n_b, n_b)
        num = den = 0.0
        for h in horizons:
            index = _block_index(rng, a[h].shape[1], blocks[h])
            num += a[h][sa][:, index].mean()
            den += b[h][sb][:, index].mean()
        ratios[r] = num / den
    observed = float(np.mean([a[h].mean() for h in horizons]) / np.mean([b[h].mean() for h in horizons]))
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(ratios, [tail, 1.0 - tail])
    return {"ratio": observed, "low": float(low), "high": float(high)}


def load_arm(prereg: dict, save_dir: Path, arm: str) -> tuple[str, dict[int, np.ndarray]]:
    arms = [x for x in prereg["arms"] if x["name"] == arm]
    if not arms:
        raise ValueError(f"{arm} is not in the prereg")
    runs = arms[0]["runs"]
    horizons = sorted({int(r["horizon"]) for r in runs})
    seeds = sorted({int(r["seed"]) for r in runs})
    per = {h: np.stack([np.load(save_dir / f"{run_key(arm, h, s)}.npy") for s in seeds]) for h in horizons}
    return arms[0]["dataset"], per


def ratio_pair(prereg: dict, save_dir: Path, a: str, b: str, claim: bool = True) -> dict:
    dataset_a, per_a = load_arm(prereg, save_dir, a)
    dataset_b, per_b = load_arm(prereg, save_dir, b)
    if dataset_a != dataset_b:
        raise ValueError(f"{a} and {b} are on different datasets")
    if sorted(per_a) != sorted(per_b):
        raise ValueError(f"{a} and {b} cover different horizons")
    boot = prereg.get("bootstrap", {})
    blocks = {h: INPUT_LEN[dataset_a] + h for h in per_a}
    result = ratio_bootstrap(per_a, per_b, blocks, n_resamples=int(boot.get("resamples", 4000)), seed=int(boot.get("seed", 0)))
    result.update({"a": a, "b": b, "dataset": dataset_a, "horizons": sorted(per_a),
                   "per_horizon_ratio": {str(h): float(per_a[h].mean() / per_b[h].mean()) for h in sorted(per_a)}})
    if claim:
        result.update({"threshold": THRESHOLD, "more_than_5pct_lower": bool(result["high"] < THRESHOLD)})
    return result


def analyze(prereg: dict, save_dir: Path, extra_pairs: list[tuple[str, str]]) -> dict:
    primary = {c["name"]: ratio_pair(prereg, save_dir, c["a"], c["b"]) for c in prereg.get("comparisons", [])}
    # Multiplicity over the m primary pairs: the claim must hold with the interval at level 1 - alpha / m
    # (Bonferroni), which is at least as strict as Holm for every pair; stated in the plan.
    alpha = float(prereg.get("alpha", 0.05))
    m = len(primary)
    claims = {}
    if m:
        boot = prereg.get("bootstrap", {})
        for name, c in zip(primary, prereg.get("comparisons", [])):
            dataset, per_a = load_arm(prereg, save_dir, c["a"])
            _, per_b = load_arm(prereg, save_dir, c["b"])
            blocks = {h: INPUT_LEN[dataset] + h for h in per_a}
            adj = ratio_bootstrap(per_a, per_b, blocks, n_resamples=int(boot.get("resamples", 4000)),
                                  level=1.0 - alpha / m, seed=int(boot.get("seed", 0)))
            claims[name] = {"level": 1.0 - alpha / m, "high": adj["high"], "claimed": bool(adj["high"] < THRESHOLD)}
    extra = {f"{a} / {b}": ratio_pair(prereg, save_dir, a, b, claim=False) for a, b in extra_pairs}
    return {"prereg": prereg["id"], "rule": "docs/RQ3_test_plan_2026-12-03.md Phase 0", "threshold": THRESHOLD,
            "primary": primary, "holm_claims": claims, "extra": extra}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prereg", required=True)
    parser.add_argument("--pair", nargs=2, action="append", default=[], metavar=("A", "B"),
                        help="an extra pair, reported without a claim")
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
    result = analyze(prereg, save_dir, [tuple(p) for p in args.pair])
    out = ROOT / "results" / "final" / f"test_{prereg['id']}_ratio.json"
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for name, r in result["primary"].items():
        print(f"{name}: ratio {r['ratio']:.4f} [{r['low']:.4f}, {r['high']:.4f}]; more than 5% lower: {r['more_than_5pct_lower']}")
    for name, r in result["extra"].items():
        print(f"{name}: ratio {r['ratio']:.4f} [{r['low']:.4f}, {r['high']:.4f}] (descriptive, no threshold claim)")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
