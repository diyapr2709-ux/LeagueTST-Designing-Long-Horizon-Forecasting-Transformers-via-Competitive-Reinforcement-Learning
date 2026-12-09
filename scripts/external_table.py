"""PatchTST lookup tables on external public datasets (docs/external_tables.md).

    make-task  build task folders from configs/external_tasks.json (on the machine that holds the raw files);
               once results/rq3x/families.json exists, a task whose used rows intersect a registered later
               segment is refused (A40 R8)
    make-later A40 R1: a family task's later rows to the Mac later store, after every check (Mac only)
    plan       write a job spec pinned to the committed split: one subset, one seed, packed into Slurm array tasks;
               RQ3X items (A40): RQ3X_Y16 --subset y16, RQ3X_PT42 --subset pt42 --seeds ..., RQ3X_S296 --subset s296
               with --owner-decision, on family tasks only, MIG only, within the 500 SU cap
    run        train one shard of a spec (one array task), with the audited table recipe (pt42: PatchTST/42's)
    cost       measured cost per task from the pilot's timing logs and zrun's sacct record
    check      the pilot's pass criteria on fetched records (docs/external_tables.md)

    python scripts/external_table.py make-task --all --dry-run
    python scripts/external_table.py make-task --task pems08_long jena_roof_weekly_short electricity_daily_short
    python scripts/external_table.py plan --item XT_PILOT --subset pilot --seed 2021 \\
        --tasks-root /Users/diyap/leaguetst_external/tasks --out results/external/specs/XT_PILOT_s2021.json
    python scripts/external_table.py run --spec results/external/specs/XT_PILOT_s2021.json --index 0 \\
        --tasks-root /path/to/tasks --device cuda
    python scripts/external_table.py check --spec results/external/specs/XT_PILOT_s2021.json \\
        --runs results/zaratan/<job> --tasks-root /Users/diyap/leaguetst_external/tasks
    python scripts/external_table.py cost --runs results/zaratan/<job>

Paths to raw files and task folders come from the config or the command line and must lie outside the
repository. ETTh2 and ETTm2 tasks need --allow-ett2-ablation at every step.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROCESS_START = time.time()
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

TASKS_ENV = "LEAGUETST_EXTERNAL_TASKS"


def load_config(path: Path) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("external_root", "tasks_root", "tasks"):
        if key not in config:
            raise SystemExit(f"{path}: no {key!r}")
    return config


def tasks_root_arg(value: str | None) -> Path:
    root = value or os.environ.get(TASKS_ENV, "")
    if not root:
        raise SystemExit(f"give --tasks-root or set {TASKS_ENV}")
    from leaguetst.external.guard import check_outside_repo

    return check_outside_repo(root, "tasks root")


def make_task(args: argparse.Namespace) -> int:
    from run_local import git_hash

    from leaguetst.external.tasks import TaskSpec, build_task

    config = load_config(args.config)
    specs = {t["name"]: TaskSpec.from_dict(t) for t in config["tasks"]}
    names = list(specs) if args.all else args.task
    if not names:
        raise SystemExit("name tasks with --task, or pass --all")
    unknown = [n for n in names if n not in specs]
    if unknown:
        raise SystemExit(f"unknown tasks {unknown}; the config lists {sorted(specs)}")
    external_root = args.external_root or config["external_root"]
    tasks_root = args.tasks_root or config["tasks_root"]
    stamp = git_hash()
    excluded = (config.get("split") or {}).get("excluded") or {}
    families = json.loads(Path(args.families).read_text(encoding="utf-8")) if Path(args.families).exists() else None
    failed = []
    for name in names:
        spec = specs[name]
        if spec.ablation_only and args.all and not args.allow_ett2_ablation:
            print(f"{name}: ablation-only, skipped (pass --allow-ett2-ablation and --task {name})")
            continue
        if args.all and name in excluded:
            print(f"{name}: excluded from the split, skipped ({excluded[name]})")
            continue
        try:
            if families is not None:
                check_registered_later(spec, external_root, families, args.allow_ett2_ablation)
            manifest = build_task(spec, external_root, tasks_root, allow_ett2=args.allow_ett2_ablation,
                                  git_hash=stamp, reference_dir=args.trainval_dir, dry_run=args.dry_run)
        except Exception as error:  # every task is tried; the exit code reports any refusal
            failed.append(name)
            print(f"{name}: refused, {type(error).__name__}: {error}", file=sys.stderr, flush=True)
            continue
        missing = manifest["missing"]
        print(f"{name}: {'dry run, nothing written; ' if args.dry_run else ''}{manifest['shape']}, "
              f"{manifest['step_minutes']}-minute steps, channels {manifest['channels']['selected']} of "
              f"{manifest['channels']['pool_size']}, rows {manifest['rows']} (train {manifest['train_end']}), "
              f"windows {manifest['windows']}, block offset {manifest['block']['offset']} of "
              f"{manifest['block']['rows_after_leading_drop']} rows, missing cells {missing['cells_per_channel']} "
              f"(fill {missing['fill']}), content check max |r| {manifest['content_check']['max_abs_r']}, "
              f"{manifest['test_rows_not_written']} test rows not written", flush=True)
    if failed:
        print(f"refused: {failed}", file=sys.stderr)
    return 1 if failed else 0


def check_registered_later(spec, external_root, families: dict, allow_ett2: bool) -> None:
    """A40 R8: once families.json exists, refuse a task whose used rows intersect a registered later segment.

    The used rows come from R3's metadata function on the task's TaskSpec (make-task's code path), as defined under
    Isolated; the Jena pair's per-file times are the ones families.json recorded. A task that reads no file of a
    registered later segment and no Jena-pair file cannot meet one and is not read. Otherwise the check fails
    closed: a task whose fields cannot be derived is refused here (code verifier R-b).
    """
    from leaguetst.external import isolation

    segments = isolation.later_segments(families)
    later_files = {i["file"] for s in segments for i in s["later"]}
    jena = any(s.get("jena_later_span") for s in segments) and any(isolation.jena_side(f) for f in spec.files)
    if not (set(spec.files) & later_files) and not jena:
        return
    try:
        fields = isolation.block_fields(spec, external_root, allow_ett2=allow_ett2)
        hits = isolation.registered_later_hits(fields, families)
    except Exception as error:
        raise ValueError(f"{spec.name}: the registered-later-segment check could not run ({type(error).__name__}: "
                         f"{error}); refused (A40 R8 fails closed once results/rq3x/families.json exists)") from error
    if hits:
        raise ValueError(f"{spec.name}: its used rows intersect the registered later segment of "
                         f"{sorted({h['family_task'] for h in hits})} (results/rq3x/families.json; A40 R8)")


def make_later(args: argparse.Namespace) -> int:
    """A40 R1: a family task's later rows to the Mac later store (counts printed; no statistic of the rows)."""
    from run_local import git_hash

    from leaguetst.external.later import LaterRefused, build_later, require_mac_cpu

    require_mac_cpu()
    config = load_config(args.config)
    try:
        manifest = build_later(args.task, args.spec, external_root=args.external_root or config["external_root"],
                               tasks_root=args.tasks_root or config["tasks_root"], reference_dir=args.trainval_dir,
                               root=ROOT, store_root=args.store_root, git_hash=git_hash())
    except LaterRefused as error:
        print(f"{args.task}: refused, {error}", file=sys.stderr)
        return 1
    print(f"{args.task}: {manifest['rows']} later rows, {manifest['windows']} windows (halves {manifest['halves']}), "
          f"later.npy SHA-256 {manifest['files']['later.npy']['sha256'][:12]}; logged in results/external/later_access.log")
    return 0


def committed(path: Path) -> str:
    """An empty string when ``path`` is tracked by git and unchanged; otherwise the reason it is not."""
    import subprocess

    path = Path(path).resolve()
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", path.name], cwd=path.parent, capture_output=True)
    if tracked.returncode != 0:
        return f"{path} is not tracked by git"
    status = subprocess.run(["git", "status", "--porcelain", "--", path.name], cwd=path.parent, capture_output=True,
                            text=True)
    if status.returncode != 0 or status.stdout.strip():
        return f"{path} has uncommitted changes"
    return ""


def load_split(path: Path) -> dict:
    """The config's split, checked against its seeded draw."""
    from leaguetst.external.split import check_split

    config = load_config(path)
    if "split" not in config:
        raise SystemExit(f"{path}: no split; draw it before any table is planned")
    check_split(config["split"], config["tasks"])
    return config["split"]


def plan(args: argparse.Namespace) -> int:
    from leaguetst.external.jobs import plan_spec
    from leaguetst.external.split import split_digest

    reason = committed(args.config)
    if reason:
        raise SystemExit(f"{reason}; the split must be committed before a spec is planned")
    split = load_split(args.config)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; a committed spec is never rewritten")
    digest = split_digest(split)
    others = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.parent.glob("*.json"))] \
        if out.parent.exists() else []
    for other in others:
        pinned = other.get("split", {}).get("sha256")
        if pinned and pinned != digest:
            raise SystemExit(f"a spec beside {out} pins another split ({pinned[:12]}); the split never changes once a "
                             "spec exists")
    names = args.tasks or (split.get("pilot", {}).get("tasks", []) if args.subset == "pilot" else [])
    if not names:
        raise SystemExit("name the tasks with --tasks (the pilot defaults to the split's pilot tasks)")
    tasks_root = tasks_root_arg(args.tasks_root)
    if args.subset in ("y16", "pt42") and not args.item.startswith("RQ3X_"):
        raise SystemExit("subsets y16 and pt42 are for RQ3X items only")
    if args.item.startswith("RQ3X_"):
        spec = plan_rq3x(args, split, [tasks_root / t for t in names], others, tasks_root)
    else:
        if args.seed is None:
            raise SystemExit("give --seed")
        spec = plan_spec(args.item, [tasks_root / t for t in names], args.subset, args.seed, split,
                         per_task=args.per_task, log_timing=args.log_timing, allow_ett2=args.allow_ett2_ablation,
                         gpu=args.gpu)
    spec["split"]["config"] = str(Path(args.config).resolve().relative_to(ROOT)) if ROOT in Path(
        args.config).resolve().parents else str(args.config)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    estimate = spec["estimate"]
    print(f"{out}: {spec['array_size']} Slurm tasks, {spec['shape']} shape, subset {spec['subset']} "
          f"({spec['n_configs_per_task']} configs per task), sides {sorted({t['side'] for t in spec['tasks'].values()})}, "
          f"largest shard {estimate['largest_shard']}, suggested --time {estimate['suggested_time']}, "
          f"worst case {estimate['worst_case_su']} SU on {spec['gpu']}", flush=True)
    print(f"zrun submit --agent rl --worktree <worktree> --gpu {spec['gpu']} --array {spec['array_size']} "
          f"--time {estimate['suggested_time']} --name {spec['item'].lower().replace('_', '-')} -- "
          f"'python scripts/external_table.py run --spec {out} --index $ZRUN_TASK "
          f"--tasks-root /scratch/zt1/project/msai635/user/diyapr/leaguetst/external/tasks --device cuda'")
    return 0


def plan_rq3x(args: argparse.Namespace, split: dict, task_dirs: list, others: list[dict], tasks_root: Path) -> dict:
    """A40: an RQ3X_Y16, RQ3X_PT42 or RQ3X_S296 spec on family tasks (R5, R6, R7, R9)."""
    from leaguetst.external import rq3x_config as rc
    from leaguetst.external.jobs import RQ3X_ITEMS, pilot_seconds, plan_rq3x_spec, rq3x_spec_names
    from leaguetst.utils import sha256_file

    if args.item not in RQ3X_ITEMS or RQ3X_ITEMS[args.item] != args.subset:
        raise SystemExit(f"RQ3X items and subsets go together: {RQ3X_ITEMS}")
    folder = (ROOT / rc.SPECS).resolve()
    out = Path(args.out).resolve()
    if out.parent != folder:
        raise SystemExit(f"an RQ3X spec is written only to {rc.SPECS}/ (code verifier F5), not {out.parent}")
    # The cap and the one-spec-per-task rule read every spec in results/external/specs/, wherever --out points.
    others = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]
    try:
        families = rc.load_families(ROOT)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"{error}") from error
    decision = ""
    if args.item == "RQ3X_S296":
        reason = rc.owner_decision_problem(args.owner_decision or "", ["RQ3X_S296", *(Path(d).name for d in task_dirs)],
                                           ROOT)
        if reason:
            raise SystemExit(f"RQ3X_S296 needs the owner's dated decision, one full line naming RQ3X_S296 and the task, "
                             f"quoted from a dated '## Owner decision' block of committed docs/PLAN.md: {reason}")
        decision = args.owner_decision
    xt_covered = sorted({t for s in others if s.get("item") == "XT" and int(s.get("seed") or -1) == 2021
                         and s.get("subset") in ("s296", "s592", "all") for t in s.get("tasks", {})})
    pilot = pilot_seconds(args.pilot_timing, tasks_root) if args.pilot_timing else None
    try:
        spec = plan_rq3x_spec(args.item, task_dirs, split, families, seed=args.seed, seeds=args.seeds or (),
                              existing=others, pilot=pilot, gpu=args.gpu, owner_decision=decision,
                              xt_covered=xt_covered)
    except ValueError as error:
        raise SystemExit(f"refused: {error}") from error
    names = rq3x_spec_names(spec)
    if out.name not in names:
        raise SystemExit(f"refused: {args.item} specs are named {sorted(names)} (A40, Scripts and outputs), not {out.name}")
    spec["families_sha256"] = sha256_file(ROOT / rc.FAMILIES)
    return spec


def run(args: argparse.Namespace) -> int:
    import logging

    from run_local import git_hash

    from leaguetst.external.jobs import load_spec, shard_job
    from leaguetst.external.table import run_task_entries
    from leaguetst.utils import save_json

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    index = args.index if args.index is not None else int(os.environ.get("ZRUN_TASK", "-1"))
    spec = load_spec(args.spec)
    job, entries = shard_job(spec, index, tasks_root_arg(args.tasks_root), load_split(args.config),
                             os.environ.get("ZRUN_DEVICE_LABEL", ""))
    job["git_hash"] = git_hash()
    # A table shard trains its configs at the spec's seed; a PatchTST/42 shard (A40 R5) trains (config, seed) runs,
    # each seed into its own <task>_T<horizon>_s<seed> folder as a table record.
    groups = ([(job["seed"], entries)] if not job.get("runs") else
              [(seed, [(k, c) for k, c in entries if [k, seed] in job["runs"]])
               for seed in sorted({s for _, s in job["runs"]})])
    failed = 0
    for seed, part in groups:
        seed_job = {**job, "seed": seed}
        out_dir = Path(args.runs_root) / job["item"] / f"{job['dataset']}_T{job['horizon']}_s{seed}"
        (out_dir / "records").mkdir(parents=True, exist_ok=True)
        timing = out_dir / "timing" / f"shard{index:03d}.jsonl" if spec.get("log_timing") else None
        first = time.time()
        print(f"{job['item']} {job['dataset']} T={job['horizon']} seed {seed}: shard {index}, {len(part)} "
              f"configs on {args.device}, git {job['git_hash']}", flush=True)
        totals = run_task_entries(seed_job, part, out_dir, args.device, timing_path=timing)
        if timing:
            save_json({"task": job["dataset"], "shard": index, "configs": len(part), **totals,
                       "startup_seconds": round(first - PROCESS_START, 1),
                       "total_seconds": round(time.time() - PROCESS_START, 1),
                       "host": platform.node(), "device_label": os.environ.get("ZRUN_DEVICE_LABEL", ""),
                       "source": os.environ.get("ZRUN_SOURCE", ""), "git_hash": job["git_hash"],
                       "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")},
                      out_dir / "timing" / f"shard{index:03d}_summary.json")
        print(totals, flush=True)
        failed += int(totals.get("failed", 0))
    return 0 if not failed else 1


def cost(args: argparse.Namespace) -> int:
    from leaguetst.external.jobs import summarize_timing

    root = Path(args.runs)
    logs = sorted(root.rglob("timing/shard*.jsonl"))
    if not logs:
        raise SystemExit(f"no timing logs under {root}")
    summaries = sorted(root.rglob("timing/shard*_summary.json"))
    sacct = sorted(root.rglob("zaratan_sacct.json"))
    print(json.dumps(summarize_timing(logs, summaries, sacct), indent=2, sort_keys=True))
    return 0


def check(args: argparse.Namespace) -> int:
    from leaguetst.external.jobs import check_runs, load_spec

    result = check_runs(load_spec(args.spec), args.runs, tasks_root_arg(args.tasks_root))
    print(json.dumps(result, indent=2, sort_keys=True))
    print("PASS" if result["pass"] else "FAIL: " + ", ".join(k for k, v in result["checks"].items() if not v["pass"]))
    return 0 if result["pass"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("make-task", help="build task folders from the raw files")
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "external_tasks.json")
    p.add_argument("--task", nargs="*", default=[])
    p.add_argument("--all", action="store_true",
                   help="every task of the config except ablation-only ones and those the split excludes")
    p.add_argument("--external-root", help="overrides the config's external_root")
    p.add_argument("--tasks-root", help="overrides the config's tasks_root")
    p.add_argument("--allow-ett2-ablation", action="store_true")
    p.add_argument("--trainval-dir", type=Path, default=ROOT / "data" / "trainval",
                   help="the train and validation copies of ETTh1 and ILI for the content check (read for it only)")
    p.add_argument("--dry-run", action="store_true",
                   help="run every check and step, write nothing, print the shapes (no row statistics)")
    p.add_argument("--families", type=Path, default=ROOT / "results" / "rq3x" / "families.json",
                   help="A40 R8: once it exists, a task whose used rows intersect a registered later segment is refused")
    p.set_defaults(func=make_task)

    p = sub.add_parser("make-later", help="A40 R1: a family task's later rows to the Mac later store (Mac only)")
    p.add_argument("--task", required=True)
    p.add_argument("--spec", nargs="+", required=True,
                   help="the committed XT (or XT_PILOT) spec(s) whose pinned manifest gives the trainval values digest")
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "external_tasks.json")
    p.add_argument("--external-root", help="overrides the config's external_root")
    p.add_argument("--tasks-root", help="overrides the config's tasks_root")
    p.add_argument("--store-root", help="default: configs/rq3x.json later.store_root")
    p.add_argument("--trainval-dir", type=Path, default=ROOT / "data" / "trainval",
                   help="the train and validation copies of ETTh1 and ILI for the content check (read for it only)")
    p.set_defaults(func=make_later)

    p = sub.add_parser("plan", help="write a job spec")
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "external_tasks.json",
                   help="the committed config whose split the spec pins")
    p.add_argument("--item", required=True)
    p.add_argument("--subset", required=True, choices=("pilot", "s296", "s592", "all", "y16", "pt42"))
    p.add_argument("--seed", type=int, help="the spec's seed (not for pt42)")
    p.add_argument("--seeds", type=int, nargs="+", help="pt42 only: PatchTST/42 seeds (A40: 2021 to 2030)")
    p.add_argument("--pilot-timing", nargs="+", default=[],
                   help="RQ3X y16 and s296: XT_PILOT's timing/shard*.jsonl files (seconds per epoch only)")
    p.add_argument("--owner-decision", help="RQ3X_S296 only: the owner's dated decision, quoted from docs/PLAN.md")
    p.add_argument("--tasks", nargs="+", default=[], help="tasks of the split (default for the pilot: its three tasks)")
    p.add_argument("--tasks-root")
    p.add_argument("--per-task", type=int, default=100, help="configs per Slurm task, at least 100 (pilot: 74)")
    p.add_argument("--log-timing", action="store_true", help="timing logs for a table spec (the pilot always logs)")
    p.add_argument("--allow-ett2-ablation", action="store_true")
    p.add_argument("--gpu", default="mig", choices=("mig", "a100", "h100"),
                   help="GPU type pinned in the spec (default mig: one 1g.5gb slice per array task)")
    p.add_argument("--out", required=True)
    p.set_defaults(func=plan)

    p = sub.add_parser("run", help="train one shard")
    p.add_argument("--spec", required=True)
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "external_tasks.json",
                   help="the config whose split must equal the one the spec pinned")
    p.add_argument("--index", type=int, help="shard index (default: ZRUN_TASK)")
    p.add_argument("--tasks-root", help=f"default: {TASKS_ENV}")
    p.add_argument("--device", default="cuda")
    p.add_argument("--runs-root", default=str(ROOT / "results" / "runs"),
                   help="records go to <runs-root>/<item>/<task>_T<horizon>_s<seed>/ (default results/runs)")
    p.set_defaults(func=run)

    p = sub.add_parser("cost", help="cost per task from timing logs")
    p.add_argument("--runs", required=True, help="a folder holding timing/shard*.jsonl files, e.g. a fetched zrun job")
    p.set_defaults(func=cost)

    p = sub.add_parser("check", help="the pilot's pass criteria on fetched records")
    p.add_argument("--spec", required=True)
    p.add_argument("--runs", required=True, help="a folder holding the records, timing logs and zaratan_sacct.json")
    p.add_argument("--tasks-root", help=f"the task folders (default: {TASKS_ENV})")
    p.set_defaults(func=check)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
