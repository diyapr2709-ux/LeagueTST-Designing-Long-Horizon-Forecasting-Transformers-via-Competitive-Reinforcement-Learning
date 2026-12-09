"""Simulated power of A42.10's tests (A42.16): the detectable difference at 80% power, written to results/attempt4/power.json.

A test credits when the paired sign-flip test over 100 search seeds rejects at the level with the trained arm lower
and the hierarchical 95% interval (5 policies of 20 seeds, policies then seeds) lies below 0, with every policy's
mean below 0. Paired differences are simulated as delta + policy effect + pair noise: the pair noise SD is a pair SD
of the committed E4b paired differences on ETTh1 (results/e4b/power.json; the median and the largest are both run),
and the policy effect's SD is 0, 0.25 or 0.5 pooled seed SD (the sensitivity). Levels 0.00625 (each sequence's
start) and 0.0125 (after a pass). The detectable difference is reported in raw MSE, in pooled seed SD and, when a
robust seed SD is given, in robust SD.

    python scripts/rl4_power.py --e4b results/e4b/power.json --out results/attempt4/power.json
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
LEVELS = (0.00625, 0.0125)
POLICY_SDS = (0.0, 0.25, 0.5)
POLICIES, BLOCK = 5, 20


def credited_rate(delta: float, pair_sd: float, policy_sd: float, level: float, sims: int, flips: int,
                  resamples: int, rng: np.random.Generator) -> float:
    """Share of simulated studies whose test credits (sign-flip rejection, mean below 0, every policy mean below 0,
    hierarchical interval below 0)."""
    n = POLICIES * BLOCK
    signs = rng.choice([-1.0, 1.0], size=(flips, n))
    hits = 0
    for _ in range(sims):
        d = -delta + np.repeat(rng.normal(0, policy_sd, POLICIES), BLOCK) + rng.normal(0, pair_sd, n)
        if d.mean() >= 0:
            continue
        p = (1 + np.sum(np.abs(signs @ d) >= abs(d.sum()) - 1e-12)) / (1 + flips)
        blocks = d.reshape(POLICIES, BLOCK)
        if p > level or np.any(blocks.mean(axis=1) >= 0):
            continue
        chosen = rng.integers(POLICIES, size=(resamples, POLICIES))
        inner = rng.integers(BLOCK, size=(resamples, POLICIES, BLOCK))
        stats = blocks[chosen[..., None], inner].mean(axis=(1, 2))
        hits += np.quantile(stats, 0.975) < 0
    return hits / sims


def detectable(pair_sd: float, policy_sd: float, level: float, unit: float, sims: int, flips: int, resamples: int,
               seed: int, grid: int = 16) -> float | None:
    """Smallest simulated delta (raw MSE) with credited rate at least 0.8 on a grid up to 2 pair SDs, interpolated."""
    rng = np.random.default_rng(seed)
    deltas = np.linspace(0, 2 * pair_sd, grid)
    rates = [credited_rate(d, pair_sd, policy_sd * unit, level, sims, flips, resamples, rng) for d in deltas]
    for i in range(1, grid):
        if rates[i] >= 0.8:
            lo, hi = rates[i - 1], rates[i]
            return float(deltas[i - 1] + (0.8 - lo) / max(hi - lo, 1e-12) * (deltas[i] - deltas[i - 1]))
    return None


def git_hash() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()


def power(e4b: dict[str, Any], robust_sd: float | None, sims: int, flips: int, resamples: int, seed: int) -> dict:
    target = e4b["ETTh1"]
    pooled = float(target["pooled_seed_sd"])
    sds = sorted(float(p["sd_diff"]) for p in target["pairs"].values())
    pair_sds = {"median": float(np.median(sds)), "largest": sds[-1]}
    rows = []
    for name, pair_sd in pair_sds.items():
        for policy_sd in POLICY_SDS:
            for level in LEVELS:
                raw = detectable(pair_sd, policy_sd, level, pooled, sims, flips, resamples, seed)
                rows.append({"pair_sd": name, "pair_sd_raw": pair_sd, "between_policy_sd_pooled": policy_sd,
                             "level": level, "detectable_raw_mse": raw,
                             "detectable_pooled_sd": raw / pooled if raw is not None else None,
                             "detectable_robust_sd": raw / robust_sd if raw is not None and robust_sd else None})
    return {"source": "results/e4b/power.json (ETTh1 pairs)", "pooled_seed_sd": pooled, "robust_seed_sd": robust_sd,
            "pairs": 100, "policies": POLICIES, "power": 0.8, "sims": sims, "sign_flips": flips,
            "hierarchical_resamples": resamples, "seed": seed, "rows": rows}


def main(argv=None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--e4b", default=str(ROOT / "results" / "e4b" / "power.json"))
    p.add_argument("--robust-sd", type=float, default=None, help="the robust seed SD on ETTh1 (A42.8), if computed")
    p.add_argument("--sims", type=int, default=1000)
    p.add_argument("--flips", type=int, default=4000)
    p.add_argument("--resamples", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "results" / "attempt4" / "power.json"))
    args = p.parse_args(argv)
    body = power(json.loads(Path(args.e4b).read_text()), args.robust_sd, args.sims, args.flips, args.resamples,
                 args.seed)
    body["git_hash"] = git_hash()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(body, indent=1) + "\n")
    return body


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
