"""A32 backend bridge: the same configs trained on the Mac (MPS) and on Modal (A10/A10G), config by config.

Reads results/runs/PICK_bridge_mps/<dataset>_T<h>_s<seed>/records/*.json (MPS) and the ledger's PICK rows for
the same (config, seed) (Modal). Writes results/picks/mps_bridge.json: per table, the signed differences
MPS minus Modal in validation MSE and in pooled seed-SD units (sigma from the E1 table, as picks.py), their
mean with a 95% bootstrap interval, and the share of pairs within one SD. Descriptive; no test.

    .venv/bin/python scripts/mps_bridge.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from leaguetst.ledger import read_rows  # noqa: E402
from leaguetst.search.replay import Table  # noqa: E402

TABLES = {"ILI": 24, "ETTh1": 336}
SEEDS = (4001, 4002)


def ledger(item, dataset, horizon):
    return [r for r in read_rows(ROOT / "results" / "ledger.jsonl") if r["item"] == item and r["dataset"] == dataset
            and int(r["horizon"]) == horizon]


def main() -> int:
    rng = np.random.default_rng(0)
    out = {}
    for dataset, horizon in TABLES.items():
        modal = {(r["config_id"], int(r["seed"])): r for r in ledger("PICK", dataset, horizon) if r.get("gpu")}
        table = Table(ledger("E1", dataset, horizon))
        sigma = float(table.seed_sd())
        pairs = []
        for seed in SEEDS:
            for p in sorted((ROOT / "results" / "runs" / "PICK_bridge_mps" / f"{dataset}_T{horizon}_s{seed}" / "records").glob("*.json")):
                m = json.loads(p.read_text())
                a = modal.get((m["config_id"], seed))
                if a is None:
                    continue
                pairs.append({"config_id": m["config_id"], "seed": seed, "mps": m["best_val_mse"], "modal": a["best_val_mse"],
                              "modal_gpu": a["gpu"], "diff": m["best_val_mse"] - a["best_val_mse"],
                              "epochs_mps": m.get("epochs_run"), "epochs_modal": a.get("epochs_run")})
        if not pairs:
            out[dataset] = {"pairs": 0, "note": "no bridge records yet"}
            continue
        d = np.array([p["diff"] for p in pairs])
        boots = np.array([rng.choice(d, d.size).mean() for _ in range(4000)])
        out[dataset] = {"pairs": int(d.size), "sigma_pooled_seed_sd": sigma,
                        "mean_diff": float(d.mean()), "low": float(np.percentile(boots, 2.5)), "high": float(np.percentile(boots, 97.5)),
                        "mean_diff_sd_units": float(d.mean() / sigma), "sd_of_diff": float(d.std(ddof=1)) if d.size > 1 else None,
                        "share_within_one_sd": float(np.mean(np.abs(d) <= sigma)), "max_abs_diff": float(np.abs(d).max()),
                        "same_epochs_share": float(np.mean([p["epochs_mps"] == p["epochs_modal"] for p in pairs])), "pairs_detail": pairs}
        print(f"{dataset}: {d.size} pairs, mean MPS-Modal {d.mean():+.5f} [{out[dataset]['low']:+.5f}, {out[dataset]['high']:+.5f}] "
              f"({d.mean()/sigma:+.2f} SD), {100*out[dataset]['share_within_one_sd']:.0f}% within one SD, max |diff| {np.abs(d).max():.5f}")
    (ROOT / "results" / "picks" / "mps_bridge.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
