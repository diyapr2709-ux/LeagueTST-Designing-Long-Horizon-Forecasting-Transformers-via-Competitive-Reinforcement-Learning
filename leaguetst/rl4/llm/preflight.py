"""Launch pre-flight for every GPU job of the LLM layer: checkout firewall, calendar kill date, venue cap.

* The training checkout must hold no results/, no data/ and no per-window
  file (critic item 7b): the launch templates make a sparse checkout without
  them, and this check refuses to start otherwise.
* A calendar kill date is a parameter of every launch: after it, nothing
  starts.
* Each venue has a cap (Zaratan in SU; the GPU-hour unit remains for other venues) kept in a usage
  ledger on the venue's scratch: a job reserves its worst case (time limit x
  GPUs, or SU) before it starts and settles its measured use at the end; open
  reservations count at their worst case, so concurrent jobs cannot overrun.

* Inside a Zaratan job (scripts/rl4_launch/zaratan_job.sh): the kill date,
  and every file of the pinned weights in the read-only Hugging Face cache
  against its sha256 manifest (written by zaratan_stage.sh), read-only.

Run as: python -m leaguetst.rl4.llm.preflight check --root . --kill-date 2026-12-31 --cap 400 --unit gpu_hours
    --usage-ledger $SCRATCH/leaguetst/rl4/usage.jsonl --job $SLURM_JOB_ID --worst 8
and at the end: python -m leaguetst.rl4.llm.preflight settle --usage-ledger ... --job ... --used 5.3
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable

FORBIDDEN_DIRS = ("results", "data")
PER_WINDOW_MARKERS = ("perwindow", "per_window", "per-window")
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "node_modules"}


class PreflightError(RuntimeError):
    """A launch condition failed; the job must not start."""


def checkout_problems(root: str | Path) -> list[str]:
    """Everything in the checkout that a training venue must not hold."""
    root = Path(root)
    problems = [f"{name}/ is present" for name in FORBIDDEN_DIRS if (root / name).exists()]
    for folder, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not (Path(folder) == root and d in FORBIDDEN_DIRS)]
        for name in files + dirs:
            path = Path(folder, name)
            lowered = str(path.relative_to(root)).lower()
            if any(marker in lowered for marker in PER_WINDOW_MARKERS):
                problems.append(f"per-window path {path.relative_to(root)}")
            elif name == "ledger.jsonl":
                problems.append(f"ledger file {path.relative_to(root)}")
    return problems


def check_kill_date(kill_date: str, today: dt.date | None = None) -> None:
    day = dt.date.fromisoformat(kill_date)
    today = today or dt.date.today()
    if today > day:
        raise PreflightError(f"the calendar kill date {day} has passed (today {today})")


@contextmanager
def _locked(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(path.suffix + ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def committed(path: str | Path, unit: str) -> float:
    """Settled use plus the worst case of every open reservation, in one unit."""
    rows = [r for r in _rows(Path(path)) if r["unit"] == unit]
    settled = {r["job"]: float(r["used"]) for r in rows if r["kind"] == "settle"}
    reserved = {r["job"]: float(r["worst"]) for r in rows if r["kind"] == "reserve"}
    return sum(settled.values()) + sum(w for job, w in reserved.items() if job not in settled)


def reserve(path: str | Path, job: str, worst: float, cap: float, unit: str) -> float:
    """Reserve a job's worst case, refusing if it would pass the venue cap; returns the new committed total."""
    path = Path(path)
    with _locked(path):
        total = committed(path, unit)
        if total + worst > cap:
            raise PreflightError(f"{unit}: committed {total:.2f} + worst case {worst:.2f} would pass the cap {cap:.2f}")
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"kind": "reserve", "job": str(job), "worst": float(worst), "unit": unit,
                                     "cap": float(cap), "time": time.time()}) + "\n")
        return total + worst


def settle(path: str | Path, job: str, used: float, unit: str) -> None:
    path = Path(path)
    with _locked(path):
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"kind": "settle", "job": str(job), "used": float(used), "unit": unit,
                                     "time": time.time()}) + "\n")


def check(root: str | Path, kill_date: str, cap: float, unit: str, usage_ledger: str | Path, job: str,
          worst: float) -> float:
    """All launch checks; returns the committed total after this job's reservation."""
    problems = checkout_problems(root)
    if problems:
        raise PreflightError("the checkout is not a training checkout: " + "; ".join(problems[:10]))
    check_kill_date(kill_date)
    return reserve(usage_ledger, job, worst, cap, unit)


def weights_manifest_path(cache: str | Path, spec) -> Path:
    """The sha256 manifest of a model's staged files: <cache>/<name>-<revision>.sha256 (zrun's naming)."""
    return Path(cache) / f"{spec.hf_id.split('/')[-1]}-{spec.revision}.sha256"


def snapshot_dir(cache: str | Path, spec) -> Path:
    return Path(cache) / ("models--" + spec.hf_id.replace("/", "--")) / "snapshots" / spec.revision


def weights_problems(cache: str | Path, model_key: str) -> list[str]:
    """Every way the staged weights of ``model_key`` differ from their manifest: a missing manifest or file, a sha256
    that differs, a file not listed, or a writable file."""
    import hashlib

    from leaguetst.rl4.llm.models import get

    spec = get(model_key)
    manifest, folder = weights_manifest_path(cache, spec), snapshot_dir(cache, spec)
    if not manifest.exists():
        return [f"no manifest {manifest}"]
    listed = {}
    for line in manifest.read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            listed[name.strip()] = digest
    problems = []
    present = {str(p.relative_to(folder)): p for p in folder.rglob("*") if p.is_file()} if folder.exists() else {}
    for name, digest in listed.items():
        path = present.get(name)
        if path is None:
            problems.append(f"missing {name}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            problems.append(f"sha256 differs for {name}")
        elif os.access(path.resolve(), os.W_OK):
            problems.append(f"{name} is writable")
    problems += [f"unlisted {name}" for name in present if name not in listed]
    return problems


FORBIDDEN_IN_JOB = (r"/leaguetst/data(/|$)", r"(^|/)data/trainval", r"(^|/)results/", r"/leaguetst/runs(/|$)",
                    r"/leaguetst/code/")
"""Paths an 8B job may not name in its arguments or environment (A42.7): the data folder and trainval copy, any
results/ folder, zrun's job folders and code copies (attempt 4's own checkouts live under rl4/code/)."""
QUOTA_MARGIN_GB = 5.0
PUBLISHED_WEIGHTS = Path(__file__).with_name("weights_sha256.json")
"""Each pinned revision's published sha256 per file (the Hub's list, fetched by zaratan_stage.sh and committed)."""


def forbidden_mentions(argv: Iterable[str], env: dict[str, str], later_roots: Iterable[str] = ()) -> list[str]:
    """Arguments and environment values that name a forbidden path (the firewall's own variables excepted)."""
    import re

    patterns = [re.compile(p) for p in FORBIDDEN_IN_JOB] + [re.compile(re.escape(r)) for r in later_roots if r]
    hits = [f"argument {a!r}" for a in argv if any(p.search(str(a)) for p in patterns)]
    hits += [f"environment {k}" for k, v in env.items()
             if not k.startswith("LEAGUETST_FIREWALL") and k != "LEAGUETST_LATER_ROOTS"
             and any(p.search(str(v)) for p in patterns)]
    return hits


def clean_tree_problems(root: str | Path, commit: str | None) -> list[str]:
    """The checkout is at the job's commit with no tracked change."""
    import subprocess

    def run(*a):
        return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True).stdout.strip()

    problems = []
    if not commit or run("rev-parse", "HEAD") != commit:
        problems.append(f"the checkout is not at LEAGUETST_GIT_HASH {commit}")
    if run("status", "--porcelain", "--untracked-files=no"):
        problems.append("the checkout has local changes")
    return problems


def published_problems(cache: str | Path, model_key: str, published: str | Path = PUBLISHED_WEIGHTS) -> list[str]:
    """The staged manifest against the revision's published sha256 list recorded in the repo."""
    from leaguetst.rl4.llm.models import get

    spec = get(model_key)
    path = Path(published)
    record = json.loads(path.read_text()).get(f"{spec.hf_id}@{spec.revision}") if path.exists() else None
    if not record:
        return [f"no published sha256 list for {spec.hf_id}@{spec.revision} in {path.name}"]
    manifest = weights_manifest_path(cache, spec)
    staged = dict(reversed(line.split(maxsplit=1)) for line in manifest.read_text().splitlines() if line.strip()) \
        if manifest.exists() else {}
    staged = {k.strip(): v for k, v in staged.items()}
    return [f"{name}: staged sha256 differs from the published one" for name, digest in record.items()
            if staged.get(name) != digest]


QUOTA_GROUP = "zt-msai635"
QUOTA_COMMAND = f"beegfs-ctl --getquota --gid {QUOTA_GROUP}"
"""The file group's quota report on Zaratan's scratch (BeeGFS); LEAGUETST_QUOTA_CMD replaces it in tests."""
QUOTA_MARGIN_FILES = 10_000
_UNITS = {"B": 1 / 2**30, "KiB": 1 / 2**20, "MiB": 1 / 2**10, "GiB": 1.0, "TiB": 2**10, "PiB": 2**20}


def group_quota(command: str | None = None, group: str = QUOTA_GROUP) -> tuple[float, float]:
    """(free GiB, free chunk files) of the file group, read now from the quota report: hard minus used on the
    group's line, files unlimited when the report says so. Raises PreflightError when the report cannot be read,
    so a job never starts on a figure typed earlier."""
    import re
    import shlex
    import subprocess

    command = command or os.environ.get("LEAGUETST_QUOTA_CMD", QUOTA_COMMAND)
    try:
        text = subprocess.run(shlex.split(command), capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise PreflightError(f"group quota: {command!r} failed ({error})") from error
    for line in text.splitlines():
        fields = [f.strip() for f in re.split(r"\|+", line)]
        if not fields or fields[0] != group:
            continue
        sizes = re.findall(r"(\d+(?:\.\d+)?)\s*(B|KiB|MiB|GiB|TiB|PiB)\b", line)
        if len(sizes) < 2:
            break
        used, hard = (float(v) * _UNITS[u] for v, u in sizes[:2])
        files = fields[-2:]
        free_files = float("inf") if files[1] == "unlimited" else float(files[1]) - float(files[0])
        return hard - used, free_files
    raise PreflightError(f"group quota: no {group} line with used and hard sizes from {command!r}")


def job_problems(argv: list[str], env: dict[str, str], cache: str, model_key: str, group_free_gb: float,
                 worst_writes_gb: float, root: str | Path = ".") -> list[str]:
    """Every pre-flight check of an 8B job (A42.4, A42.7): checkout, clean tree, arguments and environment, symlinks,
    the group quota with a 5 GiB margin, the weights file by file and against the published list."""
    from leaguetst.rl4.llm.firewall import ENV_ROOTS, symlink_problems

    later = [r for r in env.get("LEAGUETST_LATER_ROOTS", "").split(os.pathsep) if r]
    roots = [r for r in env.get(ENV_ROOTS, "").split(os.pathsep) if r]
    problems = checkout_problems(root) + clean_tree_problems(root, env.get("LEAGUETST_GIT_HASH"))
    problems += forbidden_mentions(argv, env, later)
    problems += [f"symlink {s} into a forbidden root" for s in (symlink_problems(root, roots) if roots else [])]
    if worst_writes_gb + QUOTA_MARGIN_GB > group_free_gb:
        problems.append(f"group quota: {group_free_gb:g} GB free, worst-case writes {worst_writes_gb:g} GB + "
                        f"{QUOTA_MARGIN_GB:g} GB margin")
    problems += weights_problems(cache, model_key) + published_problems(cache, model_key)
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check")
    c.add_argument("--root", default=".")
    c.add_argument("--kill-date", required=True)
    c.add_argument("--cap", type=float, required=True)
    c.add_argument("--unit", choices=("gpu_hours", "su"), required=True)
    c.add_argument("--usage-ledger", required=True)
    c.add_argument("--job", required=True)
    c.add_argument("--worst", type=float, required=True)
    r = sub.add_parser("reserve", help="kill date and venue cap only (zrun MIG pick jobs ship their own copy)")
    for name in ("--kill-date", "--usage-ledger", "--job"):
        r.add_argument(name, required=True)
    r.add_argument("--cap", type=float, required=True)
    r.add_argument("--unit", choices=("gpu_hours", "su"), required=True)
    r.add_argument("--worst", type=float, required=True)
    j = sub.add_parser("job", help="inside a Zaratan 8B job: kill date, checkout, quota, weights, forbidden paths")
    j.add_argument("--kill-date", required=True)
    j.add_argument("--hf-cache", required=True)
    j.add_argument("--model", required=True)
    j.add_argument("--worst-writes-gb", type=float, required=True)
    j.add_argument("job_argv", nargs="*")
    s = sub.add_parser("settle")
    s.add_argument("--usage-ledger", required=True)
    s.add_argument("--job", required=True)
    s.add_argument("--used", type=float, required=True)
    s.add_argument("--unit", choices=("gpu_hours", "su"), required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            total = check(args.root, args.kill_date, args.cap, args.unit, args.usage_ledger, args.job, args.worst)
            print(f"preflight passed; committed {total:.2f} of {args.cap:.2f} {args.unit}")
        elif args.command == "job":
            check_kill_date(args.kill_date)
            free_gb, free_files = group_quota()
            problems = job_problems(args.job_argv, dict(os.environ), args.hf_cache, args.model, free_gb,
                                    args.worst_writes_gb)
            if free_files < QUOTA_MARGIN_FILES:
                problems.append(f"group quota: {free_files:g} chunk files free, under {QUOTA_MARGIN_FILES}")
            if problems:
                raise PreflightError("; ".join(problems[:12]))
            print(f"preflight passed: checkout, quota and {args.model} weights")
        elif args.command == "reserve":
            check_kill_date(args.kill_date)
            total = reserve(args.usage_ledger, args.job, args.worst, args.cap, args.unit)
            print(f"reserved; committed {total:.2f} of {args.cap:.2f} {args.unit}")
        else:
            settle(args.usage_ledger, args.job, args.used, args.unit)
            print(f"settled {args.used:.2f} {args.unit} for job {args.job}")
    except PreflightError as error:
        print(f"preflight refused: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
