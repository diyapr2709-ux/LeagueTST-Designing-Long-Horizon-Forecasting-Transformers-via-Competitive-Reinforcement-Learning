"""Attempt 4's 8B jobs on Zaratan (owner's decision of 8 Dec; A42.7, A42.13, A42.14 with W1, W2, W5, W8).

Each job runs from the read-only sparse checkout of the commit (prepare_checkout.sh), submitted with sbatch on
msai635-class through scripts/rl4_launch/attempt4.sbatch, never through zrun's job layout. Its worst case (time limit
x the card's rate) is booked in zrun's registry with ``zrun book`` (checked before sbatch, recorded with the Slurm id
after), so every zrun cap check counts it. Before that the launcher refuses a job that would take attempt 4's
bookings past C_train (computed from zrun's registry by rl4_cost.c_train before a smoke; fixed in A42-M after it), a
fifth attempt-4 job at once, a training policy out of W5's start order, and any card other than A42-M's for its stage
(or a card without native bfloat16). A policy runs as a chain of jobs, each started with --resume after the last one
ended. Prints the plan unless --submit.

    python scripts/rl4_launch/zaratan_8b.py smoke --card a100 --commit <sha>
    python scripts/rl4_launch/zaratan_8b.py train --arm grpo_v3 --policy-index 1 --time 24:00:00 --a42m a42m.json ...
"""

from __future__ import annotations

import argparse
import importlib.machinery
import importlib.util
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from leaguetst.rl4.llm import artifacts, models  # noqa: E402

LEAGUETST = "/scratch/zt1/project/msai635/user/diyapr/leaguetst"
RUN_ROOT = f"{LEAGUETST}/rl4/attempt4"
TRAINING_BUNDLE = f"{LEAGUETST}/rl4/bundle/training"
"""The training bundle on scratch (A42.5), checked against the committed training_bundle_manifest.json."""
LAYOUT = "attempt4-sparse-checkout"
MAX_JOBS = 4
SMOKE_TIME = "01:30:00"
SMOKE_SPEC: dict[str, dict[str, Any]] = {
    "a100": {"bf16": True, "label": "a100", "rate": 48.0, "gres": "gpu:a100:1", "cpus": 16, "mem": 64},
    "h100": {"bf16": True, "label": "h100", "rate": 144.0, "gres": "gpu:h100:1", "cpus": 24, "mem": 128},
    "v100": {"bf16": False, "label": "v100", "rate": 12.0},
}
"""Card types: a card without native bfloat16 (V100) is not eligible for any stage and is never smoked (A42.4, W3).
One G-S job per card type, 90 minutes (A42.13 row 2): A100 first, H100 only when rl4_cost.h100_smoke_needed says so."""
STAGE_OF = {"sft": "sft", "train": "train", "gates": "gate"}
WORST_WRITES_GB = {"smoke": 2.0, "sft": 1.0, "train": 3.0, "gates": 0.5}
"""Worst-case writes per job for the quota pre-flight: adapters, checkpoints and full states at LoRA r32. After the
smoke, A42-M's "worst_writes_gb" (from measure.json's storage) replaces these per stage."""


def start_order(uniform: int = 5, shuffled: int = 3, policies: int = 5) -> list[tuple[str, int]]:
    """W5: after G-RL (grpo_v3 p0 first), p1 of grpo_v3, p0 of league_v3, uniform_v3 and shuffled_v3, then p2 of
    grpo_v3 and p1 of the others, and so on."""
    order = [("grpo_v3", 0)]
    for i in range(policies):
        if i + 1 < policies:
            order.append(("grpo_v3", i + 1))
        order.append(("league_v3", i))
        if i < uniform:
            order.append(("uniform_v3", i))
        if i < shuffled:
            order.append(("shuffled_v3", i))
    return order


def hours(text: str) -> float:
    h, m, s = (int(x) for x in text.split(":"))
    return h + m / 60 + s / 3600


def bookings(events: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [e for e in events if e.get("event") == "external" and e.get("layout") == LAYOUT]


def stage_command(args) -> tuple[str, list[str]]:
    """(job name stem, the repo script and its arguments) of one stage."""
    model = args.model
    if args.command == "smoke":
        return f"attempt4-smoke-{args.card}", ["scripts/rl4_launch/smoke.py", "--model", model, "--backend", "vllm",
                                              "--device", "cuda", "--card", args.card,
                                              "--out", f"{RUN_ROOT}/smoke/{model}_{args.card}"]
    if args.command == "sft":
        return f"attempt4-sft-s{args.student}", ["scripts/rl4_launch/train.py", "sft", "--student", str(args.student),
                                                 "--model", model, "--rows", args.rows, "--root", RUN_ROOT,
                                                 "--seed", str(args.student)]
    if args.command == "train":
        extra = ["--updates", str(args.updates)] if args.updates is not None else []
        return f"attempt4-{args.arm}-p{args.policy_index}", [
            "scripts/rl4_launch/train.py", "grpo", "--arm", args.arm, "--policy-index", str(args.policy_index),
            "--model", model, "--backend", "vllm", "--root", RUN_ROOT, "--seed", str(args.policy_index), "--resume",
            "--bundle", TRAINING_BUNDLE, *extra]
    return f"attempt4-{args.gate}-{args.arm}", ["scripts/rl4_gates.py", args.gate, "--root", RUN_ROOT, "--model", model,
                                               "--tables", str(args.tables), "--arm", args.arm,
                                               "--out", f"{RUN_ROOT}/gates", "--bundle", TRAINING_BUNDLE]


def plan(args, events: list[Mapping[str, Any]], active: int, c_train: float | None,
         a42m: Mapping[str, Any] | None, committed: Mapping[str, float] | None = None,
         grl: Mapping[str, Any] | None = None, a100: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The job's card, name, booking and sbatch line, or SystemExit with the reason it may not start.

    Before A42-M (the smoke) the job's worst case is checked against C_train computed now, which already holds every
    booking's spend and outstanding worst case. After A42-M, against A42-M's C_train, the bookings made after A42-M
    count at spent plus outstanding worst case (``committed``, zrun's per-job figure), the smokes not again. The H100
    smoke needs the A100 smoke's result and rl4_cost.h100_smoke_needed; any policy but grpo_v3 p0 needs G-RL passed."""
    import rl4_cost

    committed = dict(committed or {})
    if args.command == "smoke":
        card, time = args.card, SMOKE_TIME
        if args.time not in (None, SMOKE_TIME):
            raise SystemExit(f"refused: the smoke's time limit is {SMOKE_TIME} (A42.13 row 2)")
        cap = c_train
        if card == "h100":
            if a100 is None or not any(e["name"].startswith("attempt4-smoke-a100") for e in bookings(events)):
                raise SystemExit("refused: the A100 smoke runs first; the H100 smoke needs its result (--a100-result)")
            if not rl4_cost.h100_smoke_needed(a100, c_train or 0.0):
                raise SystemExit("refused: the A100 result could not be changed by an H100 smoke (A42.13 row 2)")
    else:
        if a42m is None:
            raise SystemExit("refused: stages after the smoke read their card and C_train from A42-M (--a42m)")
        card, time, cap = a42m["cards"][STAGE_OF[args.command]], args.time, a42m["C_train"]
        if args.card not in (None, card):
            raise SystemExit(f"refused: A42-M fixed {card} for {args.command}, not {args.card}")
    spec = SMOKE_SPEC[card]
    if not spec["bf16"]:
        raise SystemExit(f"refused: {card} has no native bfloat16 and is not eligible for any stage (W3)")
    if cap is None or cap <= 0:
        raise SystemExit("refused: C_train is not positive; attempt 4 is not run for compute")
    stem, command = stage_command(args)
    mine = bookings(events)
    if args.command == "train":
        started = {(e["name"].rsplit("-l", 1)[0]) for e in mine}
        uniform = a42m.get("uniform_policies", 5) if a42m else 5
        shuffled = 0 if a42m and a42m.get("no_shuffled") else 3
        due = next((f"attempt4-{a}-p{i}" for a, i in start_order(uniform, shuffled) if f"attempt4-{a}-p{i}" not in started),
                   None)
        if stem not in started and stem != due:
            raise SystemExit(f"refused: W5's start order wants {due} before {stem}")
        if stem != "attempt4-grpo_v3-p0" and not (grl and grl.get("passed") is True):
            raise SystemExit("refused: no policy but grpo_v3 p0 starts before G-RL passes (A42.13 row 5; --grl)")
    if active >= MAX_JOBS:
        raise SystemExit(f"refused: {active} attempt-4 jobs are queued or running; at most {MAX_JOBS} at once")
    worst = spec["rate"] * hours(time)
    after = [e for e in mine if not e["name"].startswith("attempt4-smoke")] if args.command != "smoke" else []
    booked = sum(float(committed.get(e["name"], e["worst_su"])) for e in after)
    if booked + worst > cap:
        raise SystemExit(f"refused: bookings {booked:.1f} + {worst:.1f} SU would pass C_train {cap:.1f}")
    name = f"{stem}-l{sum(1 for e in mine if e['name'].rsplit('-l', 1)[0] == stem)}"
    env = {"COMMIT": args.commit, "STAGE": " ".join(command), "KILL_DATE": args.kill_date, "MODEL_KEY": args.model,
           "LEAGUETST_FIREWALL_TAG": stem,
           "WORST_WRITES_GB": str((a42m or {}).get("worst_writes_gb", {}).get(args.command,
                                                                              WORST_WRITES_GB[args.command]))}
    exports = ",".join(["ALL"] + [f"{k}={v}" for k, v in env.items()])
    sbatch = ["sbatch", "--parsable", f"--job-name={name}", f"--gres={spec['gres']}", f"--time={time}",
              f"--cpus-per-task={spec['cpus']}", f"--mem={spec['mem']}G", f"--export={exports}",
              f"{LEAGUETST}/rl4/code/{args.commit}/scripts/rl4_launch/attempt4.sbatch"]
    book = ["book", "--agent", "rl", "--name", name, "--gpu", card, "--time", time, "--layout", LAYOUT]
    return {"card": card, "name": name, "worst_su": worst, "booked_su": booked, "cap": cap, "sbatch": sbatch,
            "book": book, "command": command}


def load_zrun():
    path = Path(os.environ.get("ZRUN", str(Path.home() / "leaguetst_zaratan" / "zrun")))
    loader = importlib.machinery.SourceFileLoader("zrun", str(path))
    spec = importlib.util.spec_from_loader("zrun", loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module, path


def live_state(zrun) -> tuple[list, int, float | None, dict[str, float]]:
    """zrun's registry, the attempt-4 jobs not finished, C_train now, and each job's spent plus outstanding SU."""
    import rl4_cost

    events = zrun.registry_events()
    _, per_job, _ = zrun.usage_by_agent()
    active = sum(1 for e in bookings(events) if not per_job.get(e["name"], {}).get("done", False))
    balance = zrun.sbalance_unused()
    committed = {name: float(u["committed"]) for name, u in per_job.items()}
    return (events, active, rl4_cost.c_train(events, balance if balance is not None else float("inf"))["C_train"],
            committed)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    parsers = {name: sub.add_parser(name) for name in ("smoke", "sft", "train", "gates")}
    for name, s in parsers.items():
        s.add_argument("--card", default=None, choices=sorted(SMOKE_SPEC), required=name == "smoke")
        s.add_argument("--time", default=None, required=name != "smoke")
        s.add_argument("--model", default=models.MAIN, choices=models.REGISTERED)
        s.add_argument("--commit", required=True, help="the 40-character sha of the sparse checkout")
        s.add_argument("--kill-date", default="2027-02-26")
        s.add_argument("--a42m", default=None, help="A42-M's record: C_train, the card per stage, the ladder")
        s.add_argument("--grl", default=None, help="the G-RL gate's record (rl4_gates.py g-rl output)")
        s.add_argument("--a100-result", default=None, help="the A100 smoke's result for the H100 rule")
        s.add_argument("--submit", action="store_true")
    parsers["sft"].add_argument("--student", type=int, required=True)
    parsers["sft"].add_argument("--rows", required=True)
    parsers["train"].add_argument("--arm", required=True, choices=artifacts.TRAINED_ARMS)
    parsers["train"].add_argument("--policy-index", type=int, required=True)
    parsers["train"].add_argument("--updates", type=int, default=None, help="fewer only by the cut ladder")
    parsers["gates"].add_argument("--gate", required=True, choices=("g-rl", "g-id"))
    parsers["gates"].add_argument("--arm", default="grpo_v3", choices=artifacts.TRAINED_ARMS + ("sft_v3", "base_v3"))
    parsers["gates"].add_argument("--tables", type=int, required=True, help="|V|")
    return p.parse_args(argv)


def committed_unchanged(path: str | Path) -> bool:
    """Whether git tracks ``path`` in this repository and it matches HEAD."""
    path = Path(path).resolve()
    tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--error-unmatch", str(path)], capture_output=True)
    same = subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", "HEAD", "--", str(path)], capture_output=True)
    return tracked.returncode == 0 and same.returncode == 0


def grl_record(path: str | Path) -> dict[str, Any]:
    """G-RL's record as scripts/rl4_gates.py g-rl writes it (A42.13 row 5), committed in this repository unchanged;
    any other file is refused, whatever its "passed" says."""
    import re

    body = json.loads(Path(path).read_text())
    parts = (body.get("p0_minus_s0"), body.get("real_minus_permuted"))
    if body.get("gate") != "G-RL" or not all(isinstance(p, Mapping) for p in parts) \
            or not re.fullmatch(r"[0-9a-f]{40}", str(body.get("git_hash", ""))):
        raise SystemExit("refused: --grl is not a scripts/rl4_gates.py g-rl record")
    if body.get("passed") is not (parts[0].get("passed") is True and parts[1].get("passed") is True):
        raise SystemExit("refused: the G-RL record's passed disagrees with its two intervals")
    if not committed_unchanged(path):
        raise SystemExit("refused: the G-RL record must be committed, unchanged, before another policy starts")
    return body


def main(argv=None) -> dict[str, Any]:
    args = parse(argv)
    zrun, zrun_path = load_zrun()
    events, active, c_train, committed = live_state(zrun)

    def load(path):
        return json.loads(Path(path).read_text()) if path else None

    grl = grl_record(args.grl) if args.grl else None
    job = plan(args, events, active, c_train, load(args.a42m), committed, grl, load(args.a100_result))
    print(json.dumps({k: job[k] for k in ("card", "name", "worst_su", "booked_su", "cap")}))
    print(" ".join(shlex.quote(x) for x in job["sbatch"]))
    if not args.submit:
        return job
    subprocess.run([str(zrun_path), *job["book"]], check=True)
    out = zrun.ssh(" ".join(shlex.quote(x) for x in job["sbatch"]))
    slurm_id = out.strip().split(";")[0]
    booked = subprocess.run([str(zrun_path), *job["book"], "--slurm-id", slurm_id, "--note", " ".join(job["command"])])
    if booked.returncode != 0:
        zrun.ssh(f"scancel {shlex.quote(slurm_id)}", check=False)
        raise SystemExit(f"cancelled {slurm_id}: its booking was refused after sbatch (a concurrent booking)")
    job["slurm_id"] = slurm_id
    return job


if __name__ == "__main__":
    main()
