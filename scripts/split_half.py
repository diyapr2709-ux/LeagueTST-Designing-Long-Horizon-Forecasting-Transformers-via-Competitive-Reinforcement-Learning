"""A38: split-half stability of the ETTh1 T=336 table's ordering over the validation period (descriptive).

Reads the 2,368 seed-2021 per-window validation errors of E1 ETTh1 T=336 under A36's checks (each file's sha256
against the ledger's perwindow_sha256, each file's mean within 1e-4 of the row's best_val_mse; otherwise the script
refuses; scripts/anova_blockboot.py's loader). The N windows of each file are in time order. With L + T = 672,
h = floor((N - 672) / 2); the first half is windows 0 to h - 1 and the second half the last h windows, so the two
halves share no input or target hour. Per config, the mean over each half; then the Spearman correlation between the
two half-means and the rank in each half of the other half's best config, over all configs and within each
instance_norm half. No interval; no subset selected on validation values. The setting, seed and gap are fixed here,
not options (ILI has no E1 per-window files in this checkout).

    python scripts/split_half.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from anova_blockboot import e1_rows, load_perwindow, perwindow_folder  # noqa: E402

DATASET, HORIZON, SEED = "ETTh1", 336, 2021
GAP = 672  # L + T: input length plus horizon, the hours one window spans
CONFIGS = 2368
OUTPUT = ROOT / "results" / "temporal" / f"{DATASET}_T{HORIZON}_splithalf.json"


def half_length(n_windows: int, gap: int = GAP) -> int:
    """h = floor((N - gap) / 2), refused when the halves would be empty."""
    h = (n_windows - gap) // 2
    if h < 1:
        raise SystemExit(f"{n_windows} windows leave no split halves with a gap of {gap}")
    return h


def halves(n_windows: int, gap: int = GAP) -> tuple[np.ndarray, np.ndarray]:
    """Window indices of the first half (0 to h - 1) and the second half (the last h windows)."""
    h = half_length(n_windows, gap)
    return np.arange(h), np.arange(n_windows - h, n_windows)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman's rho: Pearson correlation of the average ranks (ties share their mean rank)."""
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def rank_of(values: np.ndarray, index: int) -> int:
    """1 plus the number of values strictly below values[index] (1 is the lowest)."""
    return int((values < values[index]).sum()) + 1


def best_index(values: np.ndarray) -> int:
    """Index of the lowest value; refused on a tie at the lowest value (the best config would not be defined)."""
    low = values.min()
    if int((values == low).sum()) > 1:
        raise SystemExit("a tie at the lowest half-mean: the best config is not defined")
    return int(np.argmin(values))


def compare(first: np.ndarray, second: np.ndarray, ids: list[str]) -> dict:
    """Spearman between the two half-means and the rank in each half of the other half's best config."""
    b1, b2 = best_index(first), best_index(second)
    return {"configs": len(ids), "spearman": spearman(first, second),
            "best_in_first": {"config_id": ids[b1], "rank_in_second": rank_of(second, b1)},
            "best_in_second": {"config_id": ids[b2], "rank_in_first": rank_of(first, b2)}}


def split_half(matrix: np.ndarray, ids: list[str], norm_on: np.ndarray, gap: int = GAP) -> dict:
    """The A38 statistics from a configs x windows matrix in time order, overall and within each instance_norm half."""
    n = matrix.shape[1]
    first_idx, second_idx = halves(n, gap)
    first, second = matrix[:, first_idx].mean(axis=1), matrix[:, second_idx].mean(axis=1)
    within = {}
    for label, mask in (("off", ~norm_on), ("on", norm_on)):
        keep = np.flatnonzero(mask)
        if keep.size < 2:
            raise SystemExit(f"the instance_norm {label} half has fewer than two configs")
        within[label] = compare(first[keep], second[keep], [ids[i] for i in keep])
    h = len(first_idx)
    return {"windows": n, "gap": gap, "h": h, "first_half": [0, h - 1], "second_half": [n - h, n - 1],
            "windows_between": n - 2 * h, "overall": compare(first, second, ids), "within_instance_norm": within}


def run(rows: list[dict], folder: Path, horizon: int = HORIZON, configs: int = CONFIGS) -> dict:
    """Check the rows, load their per-window files under A36's checks and compute the statistics."""
    ids = [r["config_id"] for r in rows]
    if len(ids) != configs or len(set(ids)) != configs:
        raise SystemExit(f"expected {configs} distinct configs, found {len(set(ids))} in {len(ids)} rows")
    input_lens = {int(r["input_len"]) for r in rows}
    if len(input_lens) != 1 or input_lens.pop() + horizon != GAP:
        raise SystemExit(f"L + T must be {GAP} for every row")
    matrix, worst_mean_gap = load_perwindow(rows, folder)
    norm_on = np.array([bool(r["model_config"]["instance_norm"]) for r in rows])
    result = split_half(matrix, ids, norm_on)
    result["worst_mean_gap"] = worst_mean_gap
    return result


def main() -> int:
    rows = e1_rows(DATASET, HORIZON, SEED)
    result = {"dataset": DATASET, "horizon": HORIZON, "seed": SEED,
              **run(rows, perwindow_folder(DATASET, HORIZON, SEED))}
    from leaguetst.utils.githash import checked_git_hash

    result["git_hash"] = checked_git_hash(ROOT, ("leaguetst", "scripts"))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"wrote {OUTPUT}: {result['overall']['configs']} configs, {result['windows']} windows, h = {result['h']}")
    for label, part in (("all", result["overall"]), *result["within_instance_norm"].items()):
        print(f"{label:4s} Spearman {part['spearman']:.4f}; first half's best ranks {part['best_in_first']['rank_in_second']} "
              f"in the second, second half's best ranks {part['best_in_second']['rank_in_first']} in the first")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
