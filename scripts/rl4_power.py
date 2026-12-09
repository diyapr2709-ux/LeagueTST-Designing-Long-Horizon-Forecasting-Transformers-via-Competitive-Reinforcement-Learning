"""Simulated power of A42.10's tests (A42.16): the detectable difference at 80% power, written to results/attempt4/power.json.

A test credits when the paired sign-flip test over 100 search seeds rejects at the level with the trained arm lower,
every policy's mean (5 policies of 20 seeds) is below 0 and the hierarchical 95% interval (policies, then seeds)
lies below 0. Paired differences are simulated as delta + policy effect + pair noise: the pair noise SD is a pair SD
of the committed E4b paired differences on ETTh1 (results/e4b/power.json; the median and the largest), and the policy
effect's SD is 0, 0.25 or 0.5 pooled seed SD. Every delta and both levels (0.00625 and 0.0125) reuse the same random
draws (common random numbers), so a level never has less power than a stricter one; the detectable difference is
found by bisection to 0.1% of the pair SD. It is reported in raw MSE, pooled seed SD and robust seed SD (A42.8; the
robust SD is computed from the E1 ETTh1 validation rows with tables.Table.robust_seed_sd when --robust-from-ledger
is given).

    python scripts/rl4_power.py --robust-from-ledger --out results/attempt4/power.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LEVELS = (0.00625, 0.0125)
POLICY_SDS = (0.0, 0.25, 0.5)
POLICIES, BLOCK = 5, 20


class Draws:
    """The common random numbers of one scenario: pair noise, policy effects, sign flips and bootstrap indices."""

    def __init__(self, sims: int, flips: int, resamples: int, seed: int):
        rng = np.random.default_rng(seed)
        n = POLICIES * BLOCK
        self.noise = rng.normal(size=(sims, n))
        self.policy = np.repeat(rng.normal(size=(sims, POLICIES)), BLOCK, axis=1)
        self.signs = rng.choice([-1.0, 1.0], size=(flips, n))
        self.chosen = rng.integers(POLICIES, size=(resamples, POLICIES))
        self.inner = rng.integers(BLOCK, size=(resamples, POLICIES, BLOCK))


def credited(delta: float, pair_sd: float, policy_sd: float, draws: Draws) -> dict[float, float]:
    """Share of the simulated studies credited at each level."""
    d = -delta + policy_sd * draws.policy + pair_sd * draws.noise
    flips = len(draws.signs)
    p = (1 + (np.abs(d @ draws.signs.T) >= np.abs(d.sum(axis=1))[:, None] - 1e-12).sum(axis=1)) / (1 + flips)
    blocks = d.reshape(len(d), POLICIES, BLOCK)
    ok = (d.mean(axis=1) < 0) & (blocks.mean(axis=2) < 0).all(axis=1) & (p <= max(LEVELS))
    hier = np.zeros(len(d), dtype=bool)
    for i in np.flatnonzero(ok):
        stats = blocks[i][draws.chosen[..., None], draws.inner].mean(axis=(1, 2))
        hier[i] = np.quantile(stats, 0.975) < 0
    return {level: float(np.mean(ok & hier & (p <= level))) for level in LEVELS}


def detectable(pair_sd: float, policy_sd: float, level: float, draws: Draws, power: float = 0.8) -> float | None:
    """Smallest delta (raw MSE) credited in at least ``power`` of the studies, by bisection on [0, 3 pair SDs]."""
    low, high = 0.0, 3 * pair_sd
    if credited(high, pair_sd, policy_sd, draws)[level] < power:
        return None
    while high - low > 1e-3 * pair_sd:
        mid = (low + high) / 2
        if credited(mid, pair_sd, policy_sd, draws)[level] >= power:
            high = mid
        else:
            low = mid
    return float(high)


def robust_sd_from_ledger() -> dict[str, float]:
    """Pooled and robust seed SD of the E1 ETTh1 T=336 validation rows (leaguetst.architect.runner.table_rows)."""
    from leaguetst.architect import runner
    from leaguetst.rl4.tables import from_patchtst_records

    table = from_patchtst_records(runner.table_rows("ETTh1"), table_id="ETTh1_T336", dataset="ETTh1",
                                  source="results/ledger.jsonl (E1)", source_sha256="", tier="target")
    return {"pooled": table.seed_sd(), "robust": table.robust_seed_sd()}


def git_hash() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()


def power(e4b: dict[str, Any], robust_sd: float | None, sims: int, flips: int, resamples: int, seed: int) -> dict:
    target = e4b["ETTh1"]
    pooled = float(target["pooled_seed_sd"])
    sds = sorted(float(p["sd_diff"]) for p in target["pairs"].values())
    pair_sds = {"median": float(np.median(sds)), "largest": sds[-1]}
    rows = []
    for j, (name, pair_sd) in enumerate(pair_sds.items()):
        for policy_sd in POLICY_SDS:
            draws = Draws(sims, flips, resamples, seed + 10 * j + int(policy_sd * 4))
            for level in LEVELS:
                raw = detectable(pair_sd, policy_sd * pooled, level, draws)
                rows.append({"pair_sd": name, "pair_sd_raw": pair_sd, "between_policy_sd_pooled": policy_sd,
                             "level": level, "detectable_raw_mse": raw,
                             "detectable_pooled_sd": raw / pooled if raw is not None else None,
                             "detectable_robust_sd": raw / robust_sd if raw is not None and robust_sd else None})
    return {"source": "results/e4b/power.json (ETTh1 pairs)", "pooled_seed_sd": pooled, "robust_seed_sd": robust_sd,
            "pairs": 100, "policies": POLICIES, "power": 0.8, "sims": sims, "sign_flips": flips,
            "hierarchical_resamples": resamples, "seed": seed, "common_random_numbers": True, "rows": rows}


def main(argv=None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--e4b", default=str(ROOT / "results" / "e4b" / "power.json"))
    p.add_argument("--robust-sd", type=float, default=None)
    p.add_argument("--robust-from-ledger", action="store_true")
    p.add_argument("--sims", type=int, default=2000)
    p.add_argument("--flips", type=int, default=4000)
    p.add_argument("--resamples", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "results" / "attempt4" / "power.json"))
    args = p.parse_args(argv)
    robust, ledger = args.robust_sd, None
    if args.robust_from_ledger:
        ledger = robust_sd_from_ledger()
        robust = ledger["robust"]
    body = power(json.loads(Path(args.e4b).read_text()), robust, args.sims, args.flips, args.resamples, args.seed)
    body["ledger_seed_sds"] = ledger
    body["git_hash"] = git_hash()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(body, indent=1) + "\n")
    return body


if __name__ == "__main__":
    main()
