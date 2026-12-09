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
    j = sub.add_parser("job", help="inside a Zaratan job: the kill date and the staged weights")
    j.add_argument("--kill-date", required=True)
    j.add_argument("--hf-cache", required=True)
    j.add_argument("--model", required=True)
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
            from leaguetst.rl4.llm.firewall import ENV_ROOTS, symlink_problems

            roots = [r for r in os.environ.get(ENV_ROOTS, "").split(os.pathsep) if r]
            links = symlink_problems(".", roots) if roots else []
            if links:
                raise PreflightError("the checkout holds symlinks into forbidden roots: " + "; ".join(links[:10]))
            problems = weights_problems(args.hf_cache, args.model)
            if problems:
                raise PreflightError(f"weights of {args.model}: " + "; ".join(problems[:10]))
            print(f"preflight passed: {args.model} weights match their manifest")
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
