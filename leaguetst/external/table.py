"""One external-table entry: a grid config trained on an external task with the audited table recipe.

This follows leaguetst.table.run_entry and run_entries line for line (those files are pinned, so they are
reused, not edited): strict float32, the seed set before the loaders and the model, the same PatchTST,
Trainer, exact unshuffled validation MSE, checkpoint, per-window file and record fields, so
leaguetst.ledger.row_from_record and zrun's record checks read these records unchanged. Only the data
path differs: windows come from a task folder (leaguetst.external.tasks), whose input length and horizon
fix the setting. The record adds ``external_task`` (name, shape, manifest digest).

With ``timing_path``, every trained config also appends one JSON line of wall time, epochs and seconds
per epoch, for the real cost of a table.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from leaguetst.external.tasks import MANIFEST_NAME, build_task_loaders
from leaguetst.models import ForecasterConfig, PatchTST, count_parameters
from leaguetst.search.feasible import BUDGETS
from leaguetst.table import per_window_mse, strict_float32
from leaguetst.training import Trainer, TrainingConfig
from leaguetst.utils import save_json, save_state_dict, set_seed, sha256_file

log = logging.getLogger(__name__)


def run_task_entry(
    *,
    item: str,
    task_dir: str | Path,
    seed: int,
    config_key: str,
    model_config: dict[str, Any],
    training: dict[str, Any],
    device: torch.device,
    checkpoint_path: str | Path | None = None,
    perwindow_path: str | Path | None = None,
    git_hash: str = "",
    allow_ett2: bool = False,
) -> dict[str, Any]:
    """Train one config on one task at one seed; return its record (the fields of leaguetst.table.run_entry)."""
    strict_float32()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    config = TrainingConfig(**training)
    set_seed(seed)
    loaders, _, manifest = build_task_loaders(task_dir, config.batch_size, seed, device, allow_ett2)
    input_len, horizon = int(manifest["input_len"]), int(manifest["horizon"])
    model = PatchTST(ForecasterConfig.from_dict(model_config), loaders["train"].dataset.n_vars, input_len, horizon)
    n_params = count_parameters(model)
    trainer = Trainer(model, loaders, config, device)
    fit = trainer.fit()
    val = trainer.evaluate("val")

    checkpoint_sha256 = ""
    if checkpoint_path:
        checkpoint_sha256 = save_state_dict(model.state_dict(), checkpoint_path)
    perwindow_sha256 = ""
    if perwindow_path:
        errors = per_window_mse(model, loaders["val"], device).astype(np.float32)
        perwindow_path = Path(perwindow_path)
        perwindow_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(perwindow_path, errors)
        perwindow_sha256 = sha256_file(perwindow_path)

    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else ""
    return {
        "item": item,
        "dataset": manifest["task"],
        "horizon": horizon,
        "input_len": input_len,
        "seed": seed,
        "config_id": config_key,
        "model_config": model_config,
        "n_params": n_params,
        "budget": BUDGETS.get((manifest["recipe_dataset"], horizon)),
        "training": asdict(config),
        "best_val_mse": fit.best_val_mse,
        "best_epoch": fit.best_epoch,
        "epochs_run": fit.epochs_run,
        "diverged": fit.diverged,
        "train_seconds": fit.train_seconds,
        "history": fit.history,
        "val": val,
        "checkpoint": Path(checkpoint_path).name if checkpoint_path else "",
        "checkpoint_sha256": checkpoint_sha256,
        "perwindow": Path(perwindow_path).name if perwindow_path else "",
        "perwindow_sha256": perwindow_sha256,
        "git_hash": git_hash,
        "external_task": {
            "name": manifest["task"],
            "shape": manifest["shape"],
            "recipe_dataset": manifest["recipe_dataset"],
            "manifest_sha256": sha256_file(Path(task_dir) / MANIFEST_NAME),
            "values_sha256": manifest["files"]["trainval.npy"]["sha256"],
        },
        "environment": {
            "device": str(device),
            "gpu": gpu,
            "torch": torch.__version__,
            "python": platform.python_version(),
            "host": platform.node(),
            "pid": os.getpid(),
            "started_at": started,
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    }


def timing_line(record: dict[str, Any], wall_seconds: float) -> dict[str, Any]:
    """One line of the timing log: what a config cost on the device it ran on."""
    epoch_seconds = [h["seconds"] for h in record["history"]]
    return {
        "task": record["dataset"],
        "config_id": record["config_id"],
        "seed": record["seed"],
        "wall_seconds": round(wall_seconds, 3),
        "train_seconds": record["train_seconds"],
        "epochs_run": record["epochs_run"],
        "best_epoch": record["best_epoch"],
        "seconds_per_epoch": round(float(np.mean(epoch_seconds)), 4) if epoch_seconds else None,
        "gpu": record["environment"]["gpu"],
        "host": record["environment"]["host"],
        "device_label": os.environ.get("ZRUN_DEVICE_LABEL", ""),
        "source": os.environ.get("ZRUN_SOURCE", ""),
        "finished_at": record["environment"]["finished_at"],
        "git_hash": record["git_hash"],
    }


def run_task_entries(
    job: dict[str, Any],
    entries: list[tuple[str, dict[str, Any]]],
    out_dir: str | Path,
    device_name: str,
    timing_path: str | Path | None = None,
) -> dict[str, int]:
    """Train each (config_key, model_config) pair whose record is missing, as leaguetst.table.run_entries.

    Records go to ``out_dir/records/<key>.json``, weights to ``out_dir/ckpt/<key>.pt`` and per-window
    errors to ``out_dir/perwindow/<key>.npy``. A record that exists is skipped, so a restarted job
    resumes where it stopped.
    """
    out_dir = Path(out_dir)
    device = torch.device(device_name)
    torch.set_num_threads(max(1, int(job.get("threads_per_worker", 2))))
    done = skipped = failed = 0
    for key, model_config in entries:
        record_path = out_dir / "records" / f"{key}.json"
        if record_path.exists():
            skipped += 1
            continue
        start = time.perf_counter()
        try:
            record = run_task_entry(
                item=job["item"],
                task_dir=job["task_dir"],
                seed=int(job["seed"]),
                config_key=key,
                model_config=model_config,
                training=job["training"],
                device=device,
                checkpoint_path=out_dir / "ckpt" / f"{key}.pt",
                perwindow_path=out_dir / "perwindow" / f"{key}.npy",
                git_hash=job.get("git_hash", ""),
                allow_ett2=bool(job.get("allow_ett2_ablation", False)),
            )
        except Exception as error:  # a failed config is logged and the shard moves on
            failed += 1
            save_json({"config_id": key, "error": repr(error)}, out_dir / "failed" / f"{key}.json")
            log.exception("config %s failed", key)
            continue
        record["wall_seconds"] = time.perf_counter() - start
        save_json(record, record_path)
        if timing_path:
            timing_path = Path(timing_path)
            timing_path.parent.mkdir(parents=True, exist_ok=True)
            with open(timing_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(timing_line(record, record["wall_seconds"]), sort_keys=True) + "\n")
        done += 1
        log.info("%s %s %s best %.5f at epoch %d/%d in %.0fs", job["item"], record["dataset"], key,
                 record["best_val_mse"], record["best_epoch"], record["epochs_run"], record["wall_seconds"])
    return {"done": done, "skipped": skipped, "failed": failed}
