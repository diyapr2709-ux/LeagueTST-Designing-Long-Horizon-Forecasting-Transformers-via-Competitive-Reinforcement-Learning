"""Pre-flight check of one IS1 job on the cluster (docs/IS1_launch.md), run at the start of every job; its JSON is
saved in the job's log folder and copied beside the records (scripts/is1_run.py --preflight).

Checks: $IS1_ADAPTERS is set and outside the git tree (GPU jobs); the code is a clean checkout at a 40-character commit (or LEAGUETST_GIT_HASH on a copy without .git); every
file listed in docs/is1.sha256 matches (E4b's pinned files and IS1's own); the environment tarball's sha256 (the
path in $IS1_ENV_TARBALL), recorded; the installed package versions; the GPU (nvidia-smi -L); for pick jobs
(--picks) that the GPU is an A100-SXM4-40GB MIG 1g.5gb slice and that data/trainval matches MANIFEST.json and is
not writable. Exit status 1 when any check fails, so `set -e` stops the job before it runs.

    python scripts/is1_preflight.py --out logs/preflight.json
    python scripts/is1_preflight.py --picks --out logs/preflight_picks.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PACKAGES = ("torch", "transformers", "peft", "accelerate", "huggingface_hub", "numpy", "scipy")
MIG = "A100-SXM4-40GB MIG 1g.5gb"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def digests(listing: Path) -> list[str]:
    problems = []
    for line in listing.read_text().splitlines():
        if not line.strip():
            continue
        expected, name = line.split(maxsplit=1)
        path = ROOT / name.strip()
        if not path.exists() or sha256(path) != expected:
            problems.append(f"{name.strip()} does not match {listing.name}")
    return problems


def trainval() -> tuple[dict, list[str]]:
    folder = ROOT / "data" / "trainval"
    manifest = json.loads((folder / "MANIFEST.json").read_text())
    out, problems = {}, []
    for name, entry in manifest["datasets"].items():
        path = folder / entry["file"]
        found = sha256(path) if path.exists() else None
        out[name] = {"file": entry["file"], "sha256": found, "matches": found == entry["sha256"],
                     "writable": os.access(path, os.W_OK) if path.exists() else None}
        if found != entry["sha256"]:
            problems.append(f"data/trainval/{entry['file']} does not match MANIFEST.json")
        elif out[name]["writable"]:
            problems.append(f"data/trainval/{entry['file']} is writable; make the copy read-only")
    return out, problems


def adapters_problems(value: str | None, root: Path = ROOT) -> list[str]:
    """$IS1_ADAPTERS must be set and lie outside the git tree (adapters are never committed; .gitignore is pinned)."""
    if not value:
        return ["IS1_ADAPTERS is not set"]
    path, top = Path(value).resolve(), Path(root).resolve()
    if path == top or top in path.parents:
        return [f"IS1_ADAPTERS is inside the git tree ({top}); put it on scratch"]
    return []


def check(picks: bool) -> dict:
    from leaguetst.utils.githash import checked_git_hash

    problems: list[str] = []
    record: dict = {"time": datetime.now(timezone.utc).isoformat(), "host": platform.node(),
                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
                    "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID")}  # no user name, account or path
    try:
        record["git_hash"] = checked_git_hash(ROOT, ("leaguetst", "scripts", "configs"))
        if record["git_hash"].endswith("-dirty"):
            problems.append("the checkout has uncommitted changes under leaguetst/, scripts/ or configs/")
    except SystemExit as error:
        problems.append(str(error))
    problems += digests(ROOT / "docs" / "is1.sha256")
    tarball = os.environ.get("IS1_ENV_TARBALL")
    record["env_tarball"] = {"name": Path(tarball).name if tarball else None,
                             "sha256": sha256(Path(tarball)) if tarball and Path(tarball).exists() else None}
    if not record["env_tarball"]["sha256"]:
        problems.append("IS1_ENV_TARBALL is not set to the environment tarball")
    from importlib.metadata import PackageNotFoundError, version

    record["versions"] = {}
    for name in PACKAGES:
        try:
            record["versions"][name] = version(name)
        except PackageNotFoundError:
            record["versions"][name] = None
    smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True) if _has("nvidia-smi") else None
    record["nvidia_smi_L"] = smi.stdout.strip() if smi else None
    if not picks:
        problems += adapters_problems(os.environ.get("IS1_ADAPTERS"))
    if picks:
        if not record["nvidia_smi_L"] or MIG not in record["nvidia_smi_L"]:
            problems.append(f"pick jobs run only on {MIG}; found {record['nvidia_smi_L']!r}")
        record["trainval"], found = trainval()
        problems += found
    record["problems"] = problems
    record["ok"] = not problems
    return record


def _has(command: str) -> bool:
    return any((Path(p) / command).exists() for p in os.environ.get("PATH", "").split(os.pathsep))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--picks", action="store_true", help="a PICK_IS1 job: MIG slice and trainval required")
    args = parser.parse_args(argv)
    record = check(args.picks)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: record[k] for k in ("ok", "problems", "git_hash") if k in record}))
    return 0 if record["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
