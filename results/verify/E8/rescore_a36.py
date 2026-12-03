"""Independent verifier re-score of A36 (results/anova/ETTh1_T336_blockboot.json).

Own code: decodes architecture and setting from each ledger row's model_config, own ANOVA share formulas,
own reimplementation of the circular block index (from leaguetst/eval/stats.py, not imported).
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning")
OUT = Path("/private/tmp/claude-501/s/867703060776/scratchpad/verifier_a36")
STATUS = OUT / "status.txt"

ARCH = ("patch_len", "stride", "n_layers", "d_model", "ff_ratio")
SETTING = ("n_heads", "dropout", "instance_norm")
KEYS = ("architecture", "training_setting", "interaction_plus_noise", "instance_norm")


def status(msg):
    STATUS.write_text(f"{time.strftime('%H:%M:%S')} {msg}\n")
    print(msg, flush=True)


def block_index(rng, n_windows, block):
    # reimplemented from leaguetst/eval/stats.py::_block_index
    block = max(1, min(int(block), n_windows))
    n_blocks = math.ceil(n_windows / block)
    starts = rng.integers(0, n_windows, n_blocks)
    return ((starts[:, None] + np.arange(block)[None, :]) % n_windows).ravel()[:n_windows]


def my_shares(cell, norm_mask_cell):
    """cell: (n_a, n_s) one value per config. Returns the four shares with my own arithmetic."""
    n_a, n_s = cell.shape
    grand = cell.sum() / cell.size
    dev = cell - grand
    ss_total = np.dot(dev.ravel(), dev.ravel())
    row_dev = cell.mean(axis=1) - grand
    col_dev = cell.mean(axis=0) - grand
    ss_a = n_s * np.dot(row_dev, row_dev)
    ss_s = n_a * np.dot(col_dev, col_dev)
    ss_int = ss_total - ss_a - ss_s
    on = cell[norm_mask_cell]
    off = cell[~norm_mask_cell]
    between = on.size * (on.mean() - grand) ** 2 + off.size * (off.mean() - grand) ** 2
    return np.array([ss_a / ss_total, ss_s / ss_total, ss_int / ss_total, between / ss_total])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    status("reading ledger")
    rows = []
    with open(ROOT / "results" / "ledger.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("item") == "E1" and r.get("dataset") == "ETTh1" and int(r.get("horizon", -1)) == 336 \
                    and int(r.get("seed", -1)) == 2021:
                rows.append(r)
    report["n_rows"] = len(rows)
    report["n_distinct_config_id"] = len({r["config_id"] for r in rows})

    # check 5: block = input_len + horizon
    blocks = {int(r["input_len"]) + int(r["horizon"]) for r in rows}
    report["check5_blocks"] = sorted(blocks)

    # decode factors from model_config
    def arch(r):
        return tuple(r["model_config"][f] for f in ARCH)

    def sett(r):
        return tuple(r["model_config"][f] for f in SETTING)

    archs = sorted({arch(r) for r in rows}, key=str)
    setts = sorted({sett(r) for r in rows}, key=str)
    report["n_arch"] = len(archs)
    report["n_setting"] = len(setts)
    a_of = {a: i for i, a in enumerate(archs)}
    s_of = {s: i for i, s in enumerate(setts)}
    a_idx = np.array([a_of[arch(r)] for r in rows])
    s_idx = np.array([s_of[sett(r)] for r in rows])
    # full product check
    seen = np.zeros((len(archs), len(setts)), dtype=int)
    np.add.at(seen, (a_idx, s_idx), 1)
    report["full_product_each_cell_once"] = bool((seen == 1).all())
    norm_cell = np.zeros((len(archs), len(setts)), dtype=bool)
    norm_cell[a_idx, s_idx] = np.array([bool(r["model_config"]["instance_norm"]) for r in rows])

    # check 1: digests and means
    status("checking per-window files")
    folder = ROOT / "results" / "runs" / "E1" / "ETTh1_T336_s2021" / "perwindow"
    cols = np.empty((len(rows), 2545), dtype=np.float64)
    worst_gap, n_sha_bad, n_shape_bad, dtypes = 0.0, 0, 0, set()
    for i, r in enumerate(rows):
        p = folder / f"{r['config_id']}.npy"
        b = p.read_bytes()
        if hashlib.sha256(b).hexdigest() != r["perwindow_sha256"]:
            n_sha_bad += 1
        v = np.load(p)
        dtypes.add(str(v.dtype))
        if v.shape != (2545,):
            n_shape_bad += 1
        v = v.astype(np.float64)
        worst_gap = max(worst_gap, abs(float(v.mean()) - float(r["best_val_mse"])))
        cols[i] = v
    report["check1"] = {"sha_mismatches": n_sha_bad, "shape_mismatches": n_shape_bad, "dtypes": sorted(dtypes),
                        "worst_mean_gap": worst_gap}

    # check 2: unresampled shares
    status("point shares")
    cell0 = np.empty((len(archs), len(setts)))
    cell0[a_idx, s_idx] = cols.mean(axis=1)
    point = my_shares(cell0, norm_cell)
    ref = json.loads((ROOT / "results" / "anova" / "ETTh1_T336.json").read_text())
    bb = json.loads((ROOT / "results" / "anova" / "ETTh1_T336_blockboot.json").read_text())
    ref_vals = np.array([ref["share"]["architecture"], ref["share"]["training_setting"],
                         ref["share"]["interaction_plus_noise"], ref["main_effects"]["instance_norm"]["share"]])
    bb_point = np.array([bb["point"][k] for k in KEYS])
    report["check2"] = {"my_point": dict(zip(KEYS, point.tolist())),
                        "max_diff_vs_ETTh1_T336_json": float(np.abs(point - ref_vals).max()),
                        "max_diff_vs_blockboot_point": float(np.abs(point - bb_point).max()),
                        "per_key_vs_anova": dict(zip(KEYS, np.abs(point - ref_vals).tolist())),
                        "per_key_vs_bbpoint": dict(zip(KEYS, np.abs(point - bb_point).tolist()))}
    report["file_meta"] = {k: bb[k] for k in ("block", "configs", "windows", "resamples", "rng_seed", "seed", "git_hash")}

    # check 3 and 4: bootstrap
    def run(seed, n=4000):
        rng = np.random.default_rng(seed)
        draws = np.empty((n, 4))
        cell = np.empty((len(archs), len(setts)))
        for i in range(n):
            idx = block_index(rng, cols.shape[1], 672)
            cell[a_idx, s_idx] = cols[:, idx].mean(axis=1)
            draws[i] = my_shares(cell, norm_cell)
            if i % 500 == 0:
                status(f"seed {seed} resample {i}/{n}")
        return draws

    def interval(draws):
        return {k: {"low": float(np.percentile(draws[:, j], 2.5)), "high": float(np.percentile(draws[:, j], 97.5)),
                    "sd": float(draws[:, j].std(ddof=1))} for j, k in enumerate(KEYS)}

    status("bootstrap seed 0")
    d0 = run(0)
    iv0 = interval(d0)
    diffs = {k: {f: abs(iv0[k][f] - bb["interval"][k][f]) for f in ("low", "high", "sd")} for k in KEYS}
    report["check3"] = {"my_interval_seed0": iv0, "abs_diff_vs_file": diffs,
                        "max_abs_diff": max(v for k in diffs for v in diffs[k].values()),
                        "bit_identical": all(iv0[k][f] == bb["interval"][k][f] for k in KEYS for f in ("low", "high", "sd"))}

    status("bootstrap seed 20261203")
    d1 = run(20261203)
    iv1 = interval(d1)
    report["check4"] = {"seed": 20261203, "interval": iv1,
                        "move_vs_seed0": {k: {f: iv1[k][f] - iv0[k][f] for f in ("low", "high", "sd")} for k in KEYS}}

    # check 6: report sentence
    txt = (ROOT / "docs" / "REPORT_DRAFT.md").read_text()
    sent = [ln for ln in txt.splitlines() if "Window-block bootstrap (A36)" in ln]
    expected = {
        "instance_norm": f"instance_norm main effect {bb['point']['instance_norm']:.3f} [{bb['interval']['instance_norm']['low']:.3f}, {bb['interval']['instance_norm']['high']:.3f}]",
        "architecture": f"architecture {bb['point']['architecture']:.3f} [{bb['interval']['architecture']['low']:.3f}, {bb['interval']['architecture']['high']:.3f}]",
        "training_setting": f"training setting {bb['point']['training_setting']:.3f} [{bb['interval']['training_setting']['low']:.3f}, {bb['interval']['training_setting']['high']:.3f}]",
        "interaction_plus_noise": f"interaction plus noise {bb['point']['interaction_plus_noise']:.3f} [{bb['interval']['interaction_plus_noise']['low']:.3f}, {bb['interval']['interaction_plus_noise']['high']:.3f}]",
        "meta": f"{bb['resamples']} circular block resamples of the {bb['windows']} validation windows (block {bb['block']} = L + T, one index for all {bb['configs']} configs)",
    }
    report["check6"] = {"n_sentences": len(sent), "sentence": sent[0] if sent else None,
                        "fragments_found": {k: (bool(sent) and v in sent[0]) for k, v in expected.items()},
                        "expected_fragments": expected}

    (OUT / "rescore_output.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    status("done")


if __name__ == "__main__":
    main()
