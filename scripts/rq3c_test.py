"""RQ3C's registered secondary test (A35 addenda 1 and 4), from the saved test runs only; written before any test row.

H1: PatchTST/42's ETTh1 shape with instance normalisation off (patchtst42_revin_off_ETTh1) has a lower four-horizon
mean test MSE than PatchTST/42 itself on the same device (patchtst42_bridge_ETTh1). One-sided exact two-sample
permutation over the 184,756 relabellings of the ten per-seed endpoints (the function of scripts/revin_twin_test.py);
"lower" means p at most the prereg's alpha (0.05), uncorrected. Beside it, all with leaguetst.eval.stats.endpoint_bootstrap
(seed rows per arm independently, one circular window-block resample per horizon of length L + T shared by both arms,
the prereg's resamples and seed, 95% two-sided percentile): the RevIN-off minus bridge interval, and the table_best minus
RevIN-off interval that separates outcomes (a) and (b). The branch is printed mechanically (A35 addendum 4):
(b) p at most alpha and the table_best minus RevIN-off interval entirely below zero; (a) p at most alpha otherwise, with
the interval reported as including zero or lying above it; (c) p above alpha. Descriptive beside it: per-horizon means
(no per-horizon p) and the backend offset per horizon (bridge minus patchtst42_ETTh1, with each E6 run's GPU from the
ledger). The horizons and seeds are fixed here, not options.

This script never opens the test split and imports nothing that can: it reads the per-run files scripts/eval_test.py
saves under results/final/test_<id>/ (<arm>_h<horizon>_s<seed>.npy) and refuses unless they and the prereg are committed
unchanged, as scripts/revin_twin_test.py does.

Example (after the owner has committed results/final/test_final_v2/):
    python scripts/rq3c_test.py --prereg prereg/final_v2.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from leaguetst.eval.stats import endpoint_bootstrap  # noqa: E402
from revin_twin_test import committed_unchanged, one_sided_permutation, run_key  # noqa: E402

OFF, BRIDGE, BEST, E6_BASE = ("patchtst42_revin_off_ETTh1", "patchtst42_bridge_ETTh1", "table_best_ETTh1",
                              "patchtst42_ETTh1")
HORIZONS = (96, 192, 336, 720)
SEEDS = tuple(range(2021, 2031))
INPUT_LEN = 336  # ETTh1, as scripts/eval_test.py


def load_arm(save_dir: Path, arm: str) -> dict[int, np.ndarray]:
    """Per horizon, the (seeds, windows) array of per-window test errors; refuses a missing seed or horizon."""
    missing = [run_key(arm, h, s) for h in HORIZONS for s in SEEDS if not (save_dir / f"{run_key(arm, h, s)}.npy").exists()]
    if missing:
        raise ValueError(f"{arm}: {len(missing)} of {len(HORIZONS) * len(SEEDS)} run files missing, e.g. {missing[0]}")
    return {h: np.stack([np.load(save_dir / f"{run_key(arm, h, s)}.npy").astype(np.float64) for s in SEEDS])
            for h in HORIZONS}


def check_prereg(prereg: dict) -> None:
    """Every arm used here is in the prereg at exactly seeds 2021 to 2030 and the four horizons."""
    for arm in (OFF, BRIDGE, BEST, E6_BASE):
        runs = [r for a in prereg["arms"] if a["name"] == arm for r in a["runs"]]
        cells = sorted((int(r["horizon"]), int(r["seed"])) for r in runs)
        if cells != sorted((h, s) for h in HORIZONS for s in SEEDS):
            raise ValueError(f"{arm}: the prereg does not list seeds 2021 to 2030 at T = 96, 192, 336, 720 exactly once")


def branch(p: float, alpha: float, best_minus_off: dict) -> str:
    """A35 addendum 4: the outcome, decided mechanically."""
    if p > alpha:
        return "c"
    return "b" if best_minus_off["high"] < 0 else "a"


def e6_gpus(rows: list[dict]) -> dict[int, dict[str, int]]:
    """Cards of E6's PatchTST/42 ETTh1 runs per horizon, from the ledger rows."""
    out: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if r["item"] == "E6" and r["dataset"] == "ETTh1" and r["config_id"] == "patchtst42":
            out[int(r["horizon"])][r.get("gpu") or r.get("device") or "unknown"] += 1
    return {h: dict(v) for h, v in out.items()}


def rq3c_test(prereg: dict, arms: dict[str, dict[int, np.ndarray]], gpus: dict[int, dict[str, int]]) -> dict:
    alpha = float(prereg.get("alpha", 0.05))
    boot = prereg.get("bootstrap", {})
    resamples, seed = int(boot.get("resamples", 4000)), int(boot.get("seed", 0))
    endpoint = {name: arr_mean_over_horizons(a) for name, a in arms.items()}
    test = one_sided_permutation(endpoint[OFF], endpoint[BRIDGE], seed=seed)
    blocks = {h: INPUT_LEN + h for h in HORIZONS}
    off_minus_bridge = endpoint_bootstrap(arms[OFF], arms[BRIDGE], blocks, n_resamples=resamples, level=0.95, seed=seed)
    best_minus_off = endpoint_bootstrap(arms[BEST], arms[OFF], blocks, n_resamples=resamples, level=0.95, seed=seed)
    outcome = branch(test["p"], alpha, best_minus_off)
    where = ("includes zero" if best_minus_off["low"] <= 0 <= best_minus_off["high"] else
             "lies entirely below zero" if best_minus_off["high"] < 0 else "lies entirely above zero")
    return {"prereg": prereg["id"], "amendment": "A35 addenda 1 and 4 (secondary, uncorrected)",
            "arms": {"revin_off": OFF, "bridge": BRIDGE, "table_best": BEST, "e6_patchtst42": E6_BASE},
            "horizons": list(HORIZONS), "seeds": list(SEEDS), "alpha": alpha,
            "endpoint": {k: v.tolist() for k, v in endpoint.items()},
            "off_minus_bridge": {"diff": test["diff"], "p_one_sided": test["p"], "method": test["method"],
                                 "lower": bool(test["p"] <= alpha and test["diff"] < 0), "interval": off_minus_bridge},
            "table_best_minus_off": {**best_minus_off, "relation_to_zero": where},
            "outcome": outcome,
            "per_horizon_mean": {str(h): {name: float(a[h].mean()) for name, a in arms.items()} for h in HORIZONS},
            "offset_bridge_minus_e6": {str(h): {"diff": float(arms[BRIDGE][h].mean() - arms[E6_BASE][h].mean()),
                                                "e6_gpus": gpus.get(h, {})} for h in HORIZONS},
            "note": "Per-horizon values are descriptive (no per-horizon p). Outcomes: (a) consistent with the normalisation "
                    "setting alone; (b) normalisation and the searched shape both contribute; (c) a RevIN-off effect on "
                    "PatchTST/42's shape is not shown. None licenses 'the architecture contributes' (A35 addendum 1)."}


def arr_mean_over_horizons(arm: dict[int, np.ndarray]) -> np.ndarray:
    """Per seed, the mean over the four horizons of the mean per-window error (eval_test.py's endpoint)."""
    return np.mean(np.stack([arm[h].mean(axis=1) for h in HORIZONS]), axis=0)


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
    check_prereg(prereg)
    from leaguetst.ledger import read_rows

    arms = {name: load_arm(save_dir, name) for name in (OFF, BRIDGE, BEST, E6_BASE)}
    result = rq3c_test(prereg, arms, e6_gpus(list(read_rows(ROOT / "results" / "ledger.jsonl"))))
    out = ROOT / "results" / "final" / f"test_{prereg['id']}_rq3c.json"
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    o, b = result["off_minus_bridge"], result["table_best_minus_off"]
    print(f"RevIN-off minus bridge {o['diff']:+.4f}, one-sided p {o['p_one_sided']:.4g} ({o['method']}); lower: {o['lower']}; "
          f"table_best minus RevIN-off {b['diff']:+.4f} [{b['low']:+.4f}, {b['high']:+.4f}] ({b['relation_to_zero']}); "
          f"outcome ({result['outcome']})")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
