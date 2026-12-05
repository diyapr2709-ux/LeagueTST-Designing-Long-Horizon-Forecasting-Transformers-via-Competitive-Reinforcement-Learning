"""A36: window-block bootstrap interval for E8's ANOVA shares on one table (ETTh1 T=336, seed 2021).

Reads the per-window validation errors (A1) of every E1 config of the setting, checks each file against the ledger's
digest and recorded mean, then resamples windows in circular blocks of the registered length L + T (the same block
index for every config), 4,000 times from generator seed 0, and recomputes anova.py's shares on each resampled table.
The unresampled shares must equal results/anova/<setting>.json within 1e-9, else the script refuses.

    python scripts/anova_blockboot.py --dataset ETTh1 --horizon 336
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from anova import ARCH, SETTING  # noqa: E402
from leaguetst.eval.stats import _block_index  # noqa: E402
from leaguetst.ledger import read_rows  # noqa: E402
from leaguetst.search.replay import Space  # noqa: E402

SHARES = ("architecture", "training_setting", "interaction_plus_noise", "instance_norm")


def shares(values: np.ndarray, a_idx: np.ndarray, s_idx: np.ndarray, norm_on: np.ndarray) -> dict[str, float]:
    """anova.py's one-seed shares for a table given as one value per config with its architecture and setting index."""
    n_a, n_s = int(a_idx.max()) + 1, int(s_idx.max()) + 1
    cell = np.full((n_a, n_s), np.nan)
    cell[a_idx, s_idx] = values
    if np.isnan(cell).any():
        raise SystemExit("the table is not a full architecture x setting product")
    grand = cell.mean()
    a_mean, s_mean = cell.mean(axis=1), cell.mean(axis=0)
    ss_a = n_s * ((a_mean - grand) ** 2).sum()
    ss_s = n_a * ((s_mean - grand) ** 2).sum()
    ss_total = ((cell - grand) ** 2).sum()
    ss_int = ((cell - grand) ** 2).sum() - ss_a - ss_s
    on, off = values[norm_on].mean(), values[~norm_on].mean()
    between = norm_on.sum() * (on - grand) ** 2 + (~norm_on).sum() * (off - grand) ** 2
    return {"architecture": float(ss_a / ss_total), "training_setting": float(ss_s / ss_total),
            "interaction_plus_noise": float(ss_int / ss_total), "instance_norm": float(between / ss_total)}


def bootstrap(matrix: np.ndarray, a_idx: np.ndarray, s_idx: np.ndarray, norm_on: np.ndarray, block: int,
              resamples: int, seed: int) -> dict[str, np.ndarray]:
    """Shares on ``resamples`` circular block resamples of the window axis (columns), one index shared by every config."""
    rng = np.random.default_rng(seed)
    out = {k: np.empty(resamples) for k in SHARES}
    for i in range(resamples):
        idx = _block_index(rng, matrix.shape[1], block)
        for k, v in shares(matrix[:, idx].mean(axis=1), a_idx, s_idx, norm_on).items():
            out[k][i] = v
    return out


def e1_rows(dataset: str, horizon: int, seed: int) -> list[dict]:
    """The E1 ledger rows of one setting at one seed, in ledger order."""
    return [r for r in read_rows(ROOT / "results" / "ledger.jsonl") if r["item"] == "E1" and r["dataset"] == dataset
            and int(r["horizon"]) == horizon and int(r["seed"]) == seed]


def load_perwindow(rows: list[dict], folder: Path) -> tuple[np.ndarray, float]:
    """Per-window errors of each row (one matrix row per ledger row), checked against the ledger.

    Each file must exist and match the row's perwindow_sha256, and every file's mean must equal the row's recorded
    best_val_mse within 1e-4; otherwise the script refuses. Returns the matrix and the largest mean gap.
    """
    columns, worst_mean_gap = [], 0.0
    for r in rows:
        path = folder / f"{r['config_id']}.npy"
        if not path.exists():
            raise SystemExit(f"missing per-window file {path}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != r["perwindow_sha256"]:
            raise SystemExit(f"per-window digest differs from the ledger for {r['config_id']}")
        values = np.load(path).astype(np.float64)
        worst_mean_gap = max(worst_mean_gap, abs(float(values.mean()) - float(r["best_val_mse"])))
        columns.append(values)
    if worst_mean_gap > 1e-4:
        raise SystemExit(f"a per-window mean differs from the recorded best_val_mse by {worst_mean_gap:.2e}")
    return np.stack(columns), worst_mean_gap


def perwindow_folder(dataset: str, horizon: int, seed: int) -> Path:
    """Where A1 saved one E1 table's per-window validation errors."""
    return ROOT / "results" / "runs" / "E1" / f"{dataset}_T{horizon}_s{seed}" / "perwindow"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="ETTh1")
    parser.add_argument("--horizon", type=int, default=336)
    parser.add_argument("--seed", type=int, default=2021, help="the table seed E8 used")
    parser.add_argument("--resamples", type=int, default=4000)
    parser.add_argument("--rng-seed", type=int, default=0)
    args = parser.parse_args()
    setting = f"{args.dataset}_T{args.horizon}"
    rows = e1_rows(args.dataset, args.horizon, args.seed)
    if not rows:
        raise SystemExit(f"no E1 rows for {setting} seed {args.seed}")
    space = Space({r["config_id"]: [r["best_val_mse"]] for r in rows})
    archs = sorted({space.architecture(r["config_id"]) for r in rows})
    settings = sorted({tuple(space.choices[r["config_id"]][f] for f in SETTING) for r in rows}, key=str)
    a_index, s_index = {a: i for i, a in enumerate(archs)}, {s: i for i, s in enumerate(settings)}
    a_idx = np.array([a_index[space.architecture(r["config_id"])] for r in rows])
    s_idx = np.array([s_index[tuple(space.choices[r["config_id"]][f] for f in SETTING)] for r in rows])
    norm_on = np.array([bool(space.choices[r["config_id"]]["instance_norm"]) for r in rows])
    matrix, worst_mean_gap = load_perwindow(rows, perwindow_folder(args.dataset, args.horizon, args.seed))
    point = shares(matrix.mean(axis=1), a_idx, s_idx, norm_on)
    recorded = json.loads((ROOT / "results" / "anova" / f"{setting}.json").read_text())
    expected = {"architecture": recorded["share"]["architecture"], "training_setting": recorded["share"]["training_setting"],
                "interaction_plus_noise": recorded["share"]["interaction_plus_noise"],
                "instance_norm": recorded["main_effects"]["instance_norm"]["share"]}
    gaps = {k: abs(point[k] - expected[k]) for k in SHARES}
    if max(gaps.values()) > 1e-9:
        raise SystemExit(f"unresampled shares differ from results/anova/{setting}.json: {gaps}")
    block = int(rows[0]["input_len"]) + args.horizon
    draws = bootstrap(matrix, a_idx, s_idx, norm_on, block, args.resamples, args.rng_seed)
    from leaguetst.utils.githash import checked_git_hash

    result = {"dataset": args.dataset, "horizon": args.horizon, "seed": args.seed, "configs": len(rows),
              "windows": int(matrix.shape[1]), "block": block, "resamples": args.resamples, "rng_seed": args.rng_seed,
              "worst_mean_gap": worst_mean_gap, "point": point, "recorded_gap": gaps,
              "interval": {k: {"low": float(np.percentile(v, 2.5)), "high": float(np.percentile(v, 97.5)),
                               "sd": float(v.std(ddof=1))} for k, v in draws.items()},
              "git_hash": checked_git_hash(ROOT, ("leaguetst", "scripts"))}
    out = ROOT / "results" / "anova" / f"{setting}_blockboot.json"
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    for k in SHARES:
        print(f"{k:24s} {point[k]:.4f}  95% [{result['interval'][k]['low']:.4f}, {result['interval'][k]['high']:.4f}]")
    print(f"wrote {out}: {len(rows)} configs, {matrix.shape[1]} windows, block {block}, {args.resamples} resamples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
