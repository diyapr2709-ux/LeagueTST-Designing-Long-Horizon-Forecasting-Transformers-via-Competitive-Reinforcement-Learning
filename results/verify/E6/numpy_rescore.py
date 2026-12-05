"""Independent NumPy (float64) re-score of E6 checkpoints on validation windows only.

The data are read from data/trainval/ only (manifest borders, digest checked); no other data path is opened.
The forward pass is written here from the state dict (no leaguetst model code). leaguetst.data.trainval's
loader is imported only to cross-check that my validation windows equal the project's.

Usage: numpy_rescore.py [all|sample]   (default all: every E6 checkpoint; 'sample' = 2 seeds per cell)
Writes numpy_rescore.json and numpy_rescore.txt here.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import erf

HERE = Path(__file__).resolve().parent
REPO = Path("/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning")
TRAINVAL = REPO / "data" / "trainval"
INPUT_LEN = {"ETTh1": 336, "ILI": 104}
COLS = {
    "ETTh1": ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"],
    "ILI": ["% WEIGHTED ILI", "%UNWEIGHTED ILI", "AGE 0-4", "AGE 5-24", "ILITOTAL", "NUM. OF PROVIDERS", "OT"],
}
FILES = {"ETTh1": "ETT-small/ETTh1.csv", "ILI": "illness/national_illness.csv"}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------- data (validation block only, from trainval)
MANIFEST = json.loads((TRAINVAL / "MANIFEST.json").read_text())


def val_block(ds: str) -> np.ndarray:
    """Scaled rows [train_end - L, val_end) of the trainval copy; scaler fitted on rows [0, train_end)."""
    entry = MANIFEST["datasets"][ds]
    path = TRAINVAL / FILES[ds]
    assert entry["file"] == FILES[ds]
    assert sha256_file(path) == entry["sha256"], f"{path} digest differs from manifest"
    frame = pd.read_csv(path)
    assert list(frame.columns) == ["date", *COLS[ds]]
    assert len(frame) == entry["rows"] == entry["val_end"]
    vals = frame[COLS[ds]].to_numpy(np.float64)  # OT is already last in both column lists
    tr = int(entry["train_end"])
    mean, std = vals[:tr].mean(0), vals[:tr].std(0)
    std = np.where(std == 0, 1.0, std)
    scaled = (vals - mean) / std
    return scaled[tr - INPUT_LEN[ds]: int(entry["val_end"])]


VAL = {ds: val_block(ds) for ds in ("ETTh1", "ILI")}


def windows(ds: str, T: int) -> tuple[np.ndarray, np.ndarray]:
    v = VAL[ds]
    L = INPUT_LEN[ds]
    n = len(v) - L - T + 1
    idx = np.arange(n)[:, None]
    x = v[idx + np.arange(L)[None, :]]
    y = v[idx + L + np.arange(T)[None, :]]
    return x, y


def crosscheck_loader() -> dict:
    sys.path.insert(0, str(REPO))
    from leaguetst.data.trainval import build_trainval_splits  # loader only

    res = {}
    for ds, T in (("ETTh1", 96), ("ETTh1", 720), ("ILI", 24), ("ILI", 60)):
        sets, _ = build_trainval_splits(TRAINVAL, ds, INPUT_LEN[ds], T, splits=("val",))
        theirs = sets["val"].values.numpy().astype(np.float64)
        x, _ = windows(ds, T)
        res[f"{ds}_T{T}"] = {"n_windows_mine": int(len(x)), "n_windows_loader": int(len(sets["val"])),
                             "max_abs_value_diff": float(np.abs(theirs - VAL[ds]).max())}
    return res


# ---------------------------------------------------------------- model (float64, eval mode)
def lin(x, sd, name):
    return x @ sd[name + ".weight"].T + sd[name + ".bias"]


def bn(x, sd, name, eps=1e-5):
    return (x - sd[name + ".running_mean"]) / np.sqrt(sd[name + ".running_var"] + eps) * sd[name + ".weight"] + sd[name + ".bias"]


def forward(sd: dict, mc: dict, x: np.ndarray, T: int) -> np.ndarray:
    """x: (B, L, C) -> (B, T, C)."""
    B, L, C = x.shape
    p, s, H, d = mc["patch_len"], mc["stride"], mc["n_heads"], mc["d_model"]
    if mc["instance_norm"]:
        mu = x.mean(axis=1, keepdims=True)
        sig = np.sqrt(x.var(axis=1, keepdims=True) + 1e-5)
        x = (x - mu) / sig
    ser = np.transpose(x, (0, 2, 1))  # (B, C, L)
    ser = np.concatenate([ser, np.repeat(ser[:, :, -1:], s, axis=2)], axis=2)
    n = (ser.shape[2] - p) // s + 1
    starts = np.arange(n) * s
    patches = ser[:, :, starts[:, None] + np.arange(p)[None, :]]  # (B, C, n, p)
    tok = lin(patches, sd, "embedding.project").reshape(B * C, n, d) + sd["positional"]
    dh = d // H
    prev = None
    for i in range(mc["n_layers"]):
        pre = f"layers.{i}."
        q = lin(tok, sd, pre + "attention.to_q").reshape(B * C, n, H, dh).transpose(0, 2, 1, 3)
        k = lin(tok, sd, pre + "attention.to_k").reshape(B * C, n, H, dh).transpose(0, 2, 1, 3)
        v = lin(tok, sd, pre + "attention.to_v").reshape(B * C, n, H, dh).transpose(0, 2, 1, 3)
        sc = q @ k.transpose(0, 1, 3, 2) * dh ** -0.5
        if prev is not None:
            sc = sc + prev
        prev = sc
        w = np.exp(sc - sc.max(-1, keepdims=True))
        w = w / w.sum(-1, keepdims=True)
        att = (w @ v).transpose(0, 2, 1, 3).reshape(B * C, n, d)
        att = lin(att, sd, pre + "attention.to_out")
        tok = bn(tok + att, sd, pre + "norm_attn.norm")
        hdn = lin(tok, sd, pre + "feed_forward.0")
        hdn = 0.5 * hdn * (1.0 + erf(hdn / np.sqrt(2.0)))
        ff = lin(hdn, sd, pre + "feed_forward.3")
        tok = bn(tok + ff, sd, pre + "norm_ffn.norm")
    out = lin(tok.reshape(B, C, n * d), sd, "head")  # (B, C, T)
    out = np.transpose(out, (0, 2, 1))
    if mc["instance_norm"]:
        out = out * sig + mu
    return out


def rescore(row: dict) -> dict:
    ds, T, seed, arm = row["dataset"], int(row["horizon"]), int(row["seed"]), row["config_id"]
    d = REPO / "results" / "runs" / "E6" / f"{ds}_T{T}_s{seed}"
    ck = d / "ckpt" / f"{arm}.pt"
    assert sha256_file(ck) == row["checkpoint_sha256"], f"checkpoint digest {ck}"
    raw = torch.load(ck, map_location="cpu", weights_only=True)
    n_params = sum(v.numel() for k, v in raw.items() if not k.endswith(("running_mean", "running_var", "num_batches_tracked")))
    sd = {k: v.numpy().astype(np.float64) for k, v in raw.items()}
    x, y = windows(ds, T)
    errs = []
    for b in range(0, len(x), 256):
        pred = forward(sd, row["model_config"], x[b:b + 256], T)
        errs.append(((pred - y[b:b + 256]) ** 2).reshape(len(pred), -1).mean(1))
    pw_mine = np.concatenate(errs)
    pw_file = np.load(d / "perwindow" / f"{arm}.npy").astype(np.float64)
    mse = float(pw_mine.mean())
    return {"dataset": ds, "T": T, "seed": seed, "arm": arm, "gpu": row["gpu"], "n_windows": int(len(pw_mine)),
            "recorded_val_mse": row["val"]["mse"], "recorded_best_val_mse": row["best_val_mse"], "mine": mse,
            "abs_gap": abs(mse - row["best_val_mse"]), "rel_gap": abs(mse - row["best_val_mse"]) / row["best_val_mse"],
            "max_abs_perwindow_gap": float(np.abs(pw_mine - pw_file).max()),
            "n_params_state_dict": int(n_params), "n_params_ledger": int(row["n_params"]),
            "n_samples_ledger": int(row["val"]["n_samples"])}


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    rows = [json.loads(l) for l in open(REPO / "results/ledger.jsonl", encoding="utf-8") if l.strip()]
    e6 = [r for r in rows if r["item"] == "E6"]
    if mode == "sample":
        rng = np.random.default_rng(20261205)
        chosen = []
        cells = sorted({(r["dataset"], int(r["horizon"]), r["config_id"]) for r in e6})
        for c in cells:
            pool = [r for r in e6 if (r["dataset"], int(r["horizon"]), r["config_id"]) == c]
            chosen += [pool[i] for i in rng.choice(len(pool), 2, replace=False)]
        e6 = chosen
    t0 = time.time()
    cc = crosscheck_loader()
    print("loader cross-check:", cc)
    results = []
    for i, r in enumerate(sorted(e6, key=lambda r: (r["dataset"], int(r["horizon"]), r["config_id"], r["seed"]))):
        res = rescore(r)
        results.append(res)
        if i % 20 == 0:
            print(f"{i + 1}/{len(e6)} {res['dataset']} T={res['T']} {res['arm']} s{res['seed']}: gap {res['abs_gap']:.2e} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    worst = max(results, key=lambda r: r["abs_gap"])
    worst_rel = max(results, key=lambda r: r["rel_gap"])
    worst_pw = max(results, key=lambda r: r["max_abs_perwindow_gap"])
    summary = {
        "mode": mode, "n": len(results), "seconds": round(time.time() - t0, 1), "loader_crosscheck": cc,
        "cells": sorted({f"{r['dataset']} T={r['T']} {r['arm']}" for r in results}),
        "max_abs_gap": worst["abs_gap"], "worst": worst, "max_rel_gap": worst_rel["rel_gap"],
        "max_abs_perwindow_gap": worst_pw["max_abs_perwindow_gap"],
        "n_within_1e-6": sum(r["abs_gap"] <= 1e-6 for r in results),
        "n_params_mismatch": [f"{r['dataset']} T={r['T']} {r['arm']} s{r['seed']}" for r in results if r["n_params_state_dict"] != r["n_params_ledger"]],
        "n_windows_mismatch": [f"{r['dataset']} T={r['T']} {r['arm']} s{r['seed']}" for r in results if r["n_windows"] != r["n_samples_ledger"]],
        "per_cell_max_gap": {},
    }
    for r in results:
        k = f"{r['dataset']} T={r['T']} {r['arm']}"
        summary["per_cell_max_gap"][k] = max(summary["per_cell_max_gap"].get(k, 0.0), r["abs_gap"])
    (HERE / f"numpy_rescore_{mode}.json").write_text(json.dumps({"summary": summary, "runs": results}, indent=1) + "\n")
    lines = [f"{k}: {v}" for k, v in summary.items() if k not in ("worst", "per_cell_max_gap", "cells")]
    lines += [f"worst: {worst}", f"cells covered ({len(summary['cells'])}): {summary['cells']}"]
    lines += [f"  {k}: max gap {v:.3e}" for k, v in summary["per_cell_max_gap"].items()]
    (HERE / f"numpy_rescore_{mode}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
