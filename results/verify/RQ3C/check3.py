"""Verifier check 3: independent torch-on-CPU re-score of 8 RQ3C checkpoints (seed 2025, both arms, 4 horizons).

Builds leaguetst's PatchTST from the row's model_config, loads the checkpoint state dict, eval mode, float32,
on the validation windows from leaguetst.eval.rescore.validation_windows (input length 336). Validation only.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning")
sys.path.insert(0, str(ROOT))
from leaguetst.eval.rescore import validation_windows  # noqa: E402
from leaguetst.models import ForecasterConfig, PatchTST  # noqa: E402

torch.set_num_threads(2)
torch.set_float32_matmul_precision("highest")
SEED = 2025

rows = [json.loads(l) for l in open(ROOT / "results/ledger.jsonl")]
rows = [r for r in rows if r.get("item") == "RQ3C" and r["seed"] == SEED]
rows.sort(key=lambda r: (r["horizon"], r["config_id"]))
assert len(rows) == 8, len(rows)

windows = {}
out = []
largest = 0.0
for r in rows:
    h = r["horizon"]
    if h not in windows:
        windows[h] = validation_windows(ROOT / "data/trainval", "ETTh1", 336, h)
    x, y = windows[h]
    assert x.shape[1] == 336 and len(x) == r["val"]["n_samples"], (x.shape, r["val"]["n_samples"])
    ck = ROOT / "results/runs/RQ3C" / f"ETTh1_T{h}_s{SEED}" / "ckpt" / f"{r['config_id']}.pt"
    assert hashlib.sha256(ck.read_bytes()).hexdigest() == r["checkpoint_sha256"]
    model = PatchTST(ForecasterConfig.from_dict(r["model_config"]), x.shape[2], 336, h)
    state = torch.load(ck, map_location="cpu", weights_only=True)
    missing = model.load_state_dict(state, strict=True)
    model = model.float().eval()
    xs = torch.from_numpy(x.astype(np.float32))
    preds = []
    with torch.no_grad():
        for i in range(0, len(xs), 128):
            preds.append(model(xs[i : i + 128]).double().numpy())
    pred = np.concatenate(preds)
    err = pred - y.astype(np.float32).astype(np.float64)
    pw = (err**2).reshape(len(err), -1).mean(axis=1)
    mse = float(pw.mean())
    # compare per-window with the saved per-window file too
    pwf = np.load(ROOT / "results/runs/RQ3C" / f"ETTh1_T{h}_s{SEED}" / "perwindow" / f"{r['config_id']}.npy").astype(np.float64)
    gap = abs(mse - r["val"]["mse"])
    largest = max(largest, gap)
    rec = {"horizon": h, "arm": r["config_id"], "seed": SEED, "n_windows": len(x), "torch_cpu_mse": mse,
           "ledger_val_mse": r["val"]["mse"], "abs_gap": gap, "max_abs_perwindow_gap": float(np.abs(pw - pwf).max())}
    out.append(rec)
    print(json.dumps(rec))
print("largest |torch_cpu - val.mse|:", largest, "within 1e-5:", largest <= 1e-5)
json.dump({"runs": out, "largest_abs_gap": largest}, open(Path(__file__).with_name("check3_output.json"), "w"), indent=1)
