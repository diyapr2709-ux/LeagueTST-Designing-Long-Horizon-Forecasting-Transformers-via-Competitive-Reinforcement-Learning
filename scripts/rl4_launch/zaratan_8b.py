"""The 8B stages of attempt 4 on Zaratan through zrun (owner's decision, 8 Dec 2026), via scripts/rl4_launch/zaratan.sh.

Every job runs scripts/rl4_launch/zaratan_job.sh (kill date, sha256 check of the staged weights, the vLLM
environment) around one repo script; runs write under the persistent attempt4 root on scratch, so a policy is a chain
of jobs, each started with --resume after the previous one ended (zrun has no job dependencies: submit the next link
when ``zrun status`` shows the last one finished; ``train`` refuses while a job of the same name is queued or
running). The card per stage is the one the smoke measured cheapest per unit of work; SMOKE_SPEC times one short run
per card. Prints zrun's dry run unless --submit.

    python scripts/rl4_launch/zaratan_8b.py smoke --card a100 --arm league_v3 --time 04:00:00
    python scripts/rl4_launch/zaratan_8b.py train --arm grpo_v3 --policy-index 0 --card a100 --time 24:00:00
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from leaguetst.rl4.llm import artifacts, models  # noqa: E402

LEAGUETST = "/scratch/zt1/project/msai635/user/diyapr/leaguetst"
RUN_ROOT = f"{LEAGUETST}/rl4/attempt4"
JOB = "scripts/rl4_launch/zaratan_job.sh"
SMOKE_SPEC: dict[str, dict[str, Any]] = {
    "a100": {"bf16": True, "label": "a100", "memory_gb": 40, "rate": 48},
    "h100": {"bf16": True, "label": "h100", "memory_gb": 80, "rate": 144},
    "v100": {"bf16": False, "label": "v100", "memory_gb": 32, "rate": 12},
}
"""Card types: a card without native bfloat16 (V100, compute capability 7.0) is not eligible for any stage and is never
smoked (A42.4, W3); zrun offers mig, a100 and h100. One G-S job per card type, 90 minutes (A42.13 row 2): A100
first, H100 only when rl4_cost.h100_smoke_needed says so."""
SMOKE_TIME = "01:30:00"


def job_command(script: str, *args: Any) -> str:
    return " ".join(shlex.quote(str(x)) for x in ("bash", JOB, script, *args))


def stage(args) -> tuple[str, str, str]:
    """(card, job name, command) of one stage."""
    model = args.model
    if not SMOKE_SPEC[args.card]["bf16"]:
        raise SystemExit(f"refused: {args.card} has no native bfloat16 and is not eligible for any stage (W3)")
    if args.command == "smoke":
        out = f"{RUN_ROOT}/smoke/{model}_{args.card}"
        return args.card, f"attempt4-smoke-{args.card}", job_command(
            "scripts/rl4_launch/smoke.py", "--model", model, "--backend", "vllm", "--device", "cuda", "--card",
            SMOKE_SPEC[args.card]["label"], "--out", out)
    if args.command == "sft":
        return args.card, f"attempt4-sft-s{args.student}", job_command(
            "scripts/rl4_launch/train.py", "sft", "--student", args.student, "--model", model, "--rows", args.rows,
            "--root", RUN_ROOT, "--seed", args.student)
    if args.command == "train":
        extra = ["--updates", args.updates] if args.updates is not None else []
        return args.card, f"attempt4-{args.arm}-p{args.policy_index}", job_command(
            "scripts/rl4_launch/train.py", "grpo", "--arm", args.arm, "--policy-index", args.policy_index, "--model",
            model, "--backend", "vllm", "--root", RUN_ROOT, "--seed", args.policy_index, "--resume", *extra)
    return args.card, f"attempt4-{args.gate}-{args.arm}", job_command(
        "scripts/rl4_gates.py", args.gate, "--root", RUN_ROOT, "--model", model, "--tables", args.tables, "--arm",
        args.arm, "--out", f"{RUN_ROOT}/gates")


def busy(name: str) -> bool:
    """Whether zrun status lists a queued or running job of this name."""
    zrun = os.environ.get("ZRUN", str(Path.home() / "leaguetst_zaratan" / "zrun"))
    out = subprocess.run([zrun, "status", "--agent", "rl"], capture_output=True, text=True).stdout
    return any(name in line and any(s in line for s in ("RUNNING", "PENDING", "queued", "running"))
               for line in out.splitlines())


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    parsers = {name: sub.add_parser(name) for name in ("smoke", "sft", "train", "gates")}
    for name, s in parsers.items():
        s.add_argument("--card", required=True, choices=sorted(SMOKE_SPEC))
        s.add_argument("--time", required=name != "smoke", default=SMOKE_TIME if name == "smoke" else None,
                       help="the job's time limit HH:MM:SS (the smoke's is fixed at 90 minutes)")
        s.add_argument("--model", default=models.MAIN, choices=models.REGISTERED)
        s.add_argument("--worktree", default=str(ROOT))
        s.add_argument("--submit", action="store_true")
    parsers["sft"].add_argument("--student", type=int, required=True)
    parsers["sft"].add_argument("--rows", required=True)
    parsers["train"].add_argument("--arm", required=True, choices=artifacts.TRAINED_ARMS)
    parsers["train"].add_argument("--policy-index", type=int, required=True)
    parsers["train"].add_argument("--updates", type=int, default=None, help="fewer only by the cut ladder")
    parsers["gates"].add_argument("--gate", required=True, choices=("g-rl", "g-id", "g-fp"))
    parsers["gates"].add_argument("--arm", default="grpo_v3", choices=artifacts.TRAINED_ARMS + ("sft_v3", "base_v3"))
    parsers["gates"].add_argument("--tables", type=int, required=True, help="|V|")
    return p.parse_args(argv)


def main(argv=None) -> subprocess.CompletedProcess:
    args = parse(argv)
    if args.command == "smoke" and args.time != SMOKE_TIME:
        raise SystemExit(f"refused: the smoke's time limit is {SMOKE_TIME} (A42.13 row 2)")
    card, name, command = stage(args)
    if args.command == "train" and args.submit and busy(name):
        raise SystemExit(f"refused: {name} is queued or running; submit the next link after it ends")
    env = {**os.environ, "GPU": card, "TIME": args.time, "TASKS": "1", "NAME": name, "COMMAND": command,
           "WORKTREE": args.worktree, "ENV_NAME": "base", "SUBMIT": "1" if args.submit else "0"}
    for need in ("KILL_DATE", "VENUE_CAP_SU"):
        if not env.get(need):
            raise SystemExit(f"set {need}")
    return subprocess.run(["bash", str(ROOT / "scripts" / "rl4_launch" / "zaratan.sh")], env=env, check=True)


if __name__ == "__main__":
    main()
