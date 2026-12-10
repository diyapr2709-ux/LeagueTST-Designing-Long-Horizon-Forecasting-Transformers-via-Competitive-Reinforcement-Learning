"""Run layout and checkpoints: adapters saved with their sha256 and the full config that made them.

Layout under one root, which mirrors results/attempt4/ in the repo (a job
writes to a scratch copy of it outside the training checkout; it never
writes under results/search/). Five policies per trained arm, one SFT student
per policy seed, so policy i of every arm starts from SFT student i:

    <root>/sft/s<i>/                       SFT student i (the sft_v3 arm): checkpoint.json, adapter/
    <root>/<arm>/p<i>/                     trained policy i of an arm (TRAINED_ARMS)
    <root>/<arm>/p<i>_<tag>/               a same-seed rerun of policy i (GPU nondeterminism check)
        checkpoints/update_<NNNN>/         adapter/ and checkpoint.json
        live/                              the adapter the sampler serves (vLLM runs)
        league/snapshot_<NNNN>/            frozen past adapters (league arm)
        updates.jsonl, eval.jsonl, speed.jsonl, run.json, job.json

checkpoint.json and run.json hold the sha256 of every adapter file and one
digest over them, the git hash, the venue, package versions and the whole
config (CLAUDE.md rule 7).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Mapping

TRAINED_ARMS = ("grpo_v3", "league_v3", "uniform_v3", "shuffled_v3")
"""The GRPO-trained arms: plain, the league (strength-weighted rivals), its uniform-rival control (A5) and the
shuffled-reward attribution arm."""
SFT_ARM = "sft_v3"
"""The SFT students, each the start of policy i of every trained arm ("the same LLM without RL" after SFT)."""
ARMS = TRAINED_ARMS + (SFT_ARM,)
ARM_PRESETS = {"grpo_v3": "MAIN_V4", "league_v3": "MAIN_V4_LEAGUE", "uniform_v3": "MAIN_V4_UNIFORM",
               "shuffled_v3": "MAIN_V4_SHUFFLED"}
"""Each trained arm's preset in leaguetst.rl4.objective."""
LEAGUE_ARMS = ("league_v3", "uniform_v3")
N_POLICIES = 5
PACKAGES = ("torch", "transformers", "peft", "accelerate", "vllm", "numpy", "anthropic")


def check_root(root: str | Path) -> Path:
    """An output root must be an attempt4 tree and never results/search."""
    root = Path(root)
    text = root.as_posix()
    if "results/search" in text:
        raise ValueError(f"{root}: attempt-4 runs never write under results/search")
    if "attempt4" not in root.parts:
        raise ValueError(f"{root}: the output root must be an attempt4 folder (it mirrors results/attempt4/)")
    return root


def sft_dir(root: str | Path, index: int) -> Path:
    _check_index(index)
    return check_root(root) / "sft" / f"s{index}"


def policy_dir(root: str | Path, arm: str, index: int, tag: str | None = None) -> Path:
    """Policy i of an arm; for sft_v3, SFT student i."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm}; arms are {ARMS}")
    if arm == SFT_ARM:
        if tag is not None:
            raise ValueError("SFT students have no reruns")
        return sft_dir(root, index)
    _check_index(index)
    if tag is not None and not tag.replace("_", "").isalnum():
        raise ValueError(f"a rerun tag is letters, digits and underscores, not {tag!r}")
    return check_root(root) / arm / (f"p{index}" if tag is None else f"p{index}_{tag}")


def venue() -> dict[str, Any]:
    """Where a job ran: the launch template's LEAGUETST_VENUE plus Slurm and device facts; never a host name or an
    absolute path (Z5)."""
    record: dict[str, Any] = {"venue": os.environ.get("LEAGUETST_VENUE"),
                              "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                              "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
                              "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
                              "zrun_source": os.environ.get("ZRUN_SOURCE")}
    try:
        import torch

        if torch.cuda.is_available():
            record["gpu"] = torch.cuda.get_device_name(0)
            record["cuda"] = torch.version.cuda
    except ImportError:
        pass
    return record


def _check_index(index: int) -> None:
    if not 0 <= int(index) < N_POLICIES:
        raise ValueError(f"policy index {index} outside 0..{N_POLICIES - 1}")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_digests(folder: str | Path) -> tuple[dict[str, str], str]:
    """sha256 of every file under a folder (relative names) and one digest over the sorted list."""
    folder = Path(folder)
    files = {str(p.relative_to(folder)): sha256_file(p) for p in sorted(folder.rglob("*")) if p.is_file()}
    combined = hashlib.sha256("".join(f"{k}\t{v}\n" for k, v in sorted(files.items())).encode()).hexdigest()
    return files, combined


def git_hash() -> str | None:
    """The shipped commit: LEAGUETST_GIT_HASH (zrun, launch templates) or git rev-parse."""
    value = os.environ.get("LEAGUETST_GIT_HASH")
    if value:
        return value
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                             cwd=Path(__file__).resolve().parent)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def versions() -> dict[str, str | None]:
    from importlib.metadata import PackageNotFoundError, version

    out: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def plain_config(value: Any) -> Any:
    """Dataclasses, mappings and sequences as JSON-ready values."""
    if is_dataclass(value) and not isinstance(value, type):
        return plain_config(asdict(value))
    if isinstance(value, Mapping):
        return {str(k): plain_config(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain_config(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    item = getattr(value, "item", None)
    return item() if callable(item) else repr(value)


def save_adapter(model, name: str, folder: str | Path) -> Path:
    """Save one PEFT adapter so the returned folder holds adapter_config.json directly (vLLM's LoRA layout)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(folder), selected_adapters=[name])
    nested = folder / name
    if (nested / "adapter_config.json").exists():
        for item in nested.iterdir():
            item.replace(folder / item.name)
        nested.rmdir()
    if not (folder / "adapter_config.json").exists():
        raise RuntimeError(f"no adapter_config.json in {folder}")
    return folder


def save_checkpoint(model, adapter: str, folder: str | Path, config: Mapping[str, Any],
                    extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Adapter files, their sha256, and checkpoint.json with the full config; returns the record."""
    folder = Path(folder)
    adapter_dir = save_adapter(model, adapter, folder / "adapter")
    files, combined = tree_digests(adapter_dir)
    record = {"time": time.time(), "adapter": adapter, "adapter_dir": adapter_dir.name, "files": files,
              "adapter_sha256": combined, "git_hash": git_hash(), "venue": venue(), "versions": versions(),
              "config": plain_config(config), **plain_config(dict(extra or {}))}
    (folder / "checkpoint.json").write_text(json.dumps(record, indent=1, sort_keys=True))
    return record


def snapshot_record_path(folder: str | Path) -> Path:
    """The sha256 record of a league snapshot, beside its folder (the folder keeps vLLM's plain LoRA layout)."""
    folder = Path(folder)
    return folder.with_name(f"{folder.name}.sha256.json")


def record_snapshot(folder: str | Path) -> str:
    """Write a league snapshot's sha256 record (every file and one digest over them) when it is saved; returns the
    digest, so a snapshot dropped from the pool can be copied, checked and deleted like any checkpoint (A42.4)."""
    files, combined = tree_digests(folder)
    snapshot_record_path(folder).write_text(json.dumps({"files": files, "adapter_sha256": combined}, indent=1,
                                                       sort_keys=True) + "\n")
    return combined


def verify_snapshot(folder: str | Path) -> bool:
    """True when every file of a league snapshot still has the sha256 in its record."""
    record = json.loads(snapshot_record_path(folder).read_text())
    files, combined = tree_digests(folder)
    return files == record["files"] and combined == record["adapter_sha256"]


def verify_checkpoint(folder: str | Path) -> bool:
    """True when every adapter file still has the sha256 recorded in checkpoint.json."""
    folder = Path(folder)
    record = json.loads((folder / "checkpoint.json").read_text())
    files, combined = tree_digests(folder / "adapter")
    return files == record["files"] and combined == record["adapter_sha256"]


def append_jsonl(path: str | Path, row: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(plain_config(dict(row)), sort_keys=True) + "\n")
