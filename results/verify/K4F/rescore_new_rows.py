"""Re-score the batch-3 PICK rows of both tables from their checkpoints on CPU with NumPy; ledger pinned at 87cbe647."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning")
OUT = Path(__file__).resolve().parent
COMMIT = "87cbe6472df20fbba37a8cd6187cc3f2e4b493f1"
sys.path.insert(0, str(ROOT))
from leaguetst.eval.numpy_model import numpy_patchtst_forward  # noqa: E402
from leaguetst.eval.rescore import load_numpy_state, validation_windows  # noqa: E402

text = subprocess.run(["git", "show", f"{COMMIT}:results/ledger.jsonl"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
rows = [json.loads(l) for l in text.splitlines() if l.strip()][-6:]  # 4 ETTh1 batch-3 rows, then 2 ILI batch-3 rows
assert [r["dataset"] for r in rows] == ["ETTh1"] * 4 + ["ILI"] * 2 and all(r["item"] == "PICK" for r in rows)
windows = {}
out = []
for r in rows:
    key = (r["dataset"], int(r["input_len"]), int(r["horizon"]))
    if key not in windows:
        windows[key] = validation_windows(ROOT / "data" / "trainval", *key)
    inputs, targets = windows[key]
    setting = f"{r['dataset']}_T{r['horizon']}_s{r['seed']}"
    path = ROOT / "results" / "runs" / "PICK" / setting / "ckpt" / f"{r['config_id']}.pt"
    state = load_numpy_state(path, r["checkpoint_sha256"])  # raises if the digest differs
    fc = np.concatenate([numpy_patchtst_forward(state, r["model_config"], inputs[i:i + 256], int(r["horizon"]))
                         for i in range(0, len(inputs), 256)])
    per_window = ((fc - targets) ** 2).reshape(len(fc), -1).mean(axis=1)
    stored = np.load(ROOT / "results" / "runs" / "PICK" / setting / "perwindow" / f"{r['config_id']}.npy").astype(np.float64)
    mse = float(per_window.mean())
    bs = int(r["training"]["batch_size"])
    keep = (len(per_window) // bs) * bs
    out.append({"dataset": r["dataset"], "config_id": r["config_id"], "seed": r["seed"], "n_windows": int(len(per_window)),
                "val_n_samples": r["val"]["n_samples"], "mse_numpy": mse, "best_val_mse": r["best_val_mse"], "val_mse": r["val"]["mse"],
                "gap_best": abs(mse - r["best_val_mse"]), "gap_val": abs(mse - r["val"]["mse"]),
                "mse_drop_last_numpy": float(per_window[:keep].mean()), "mse_drop_last_row": r["val"]["mse_drop_last"],
                "perwindow_max_abs_diff": float(np.max(np.abs(per_window - stored)))})
    print(json.dumps(out[-1]))
(OUT / "rescore_new_rows.json").write_text(json.dumps(out, indent=2) + "\n")
