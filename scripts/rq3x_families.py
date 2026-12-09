"""A40 (RQ3X): one task per external source family, by the families-file rule; writes results/rq3x/families.json once.

The rule (A40, Families, with the critic's E1 and E2):

1. Refuse unless configs/rq3x.json and configs/external_tasks.json are committed and unchanged at HEAD, the
   worktree is clean under leaguetst/ and scripts/, the split digest equals configs/rq3x.json's split.sha256,
   and results/rq3x/families.json does not exist yet.
2. For every task of the tasks section (any side; ablation and excluded tasks included) that can share a source
   row with a candidate (a candidate itself, a task reading a file a candidate reads, or a task holding a Jena-pair
   file), R3's metadata function (leaguetst.external.isolation.block_fields, make-task's code path) gives the block
   fields; nothing else of a task is read (no task folder, no train_stats, missing or content_check). Every other
   task shares no source row with any candidate by its file list alone and is not read: the ETTh2 and ETTm2
   ablation tasks are never read and no block field of theirs is written (code verifier F2). A task whose fields are
   needed but cannot be derived stops the script.
3. Rows map to source-row coordinates per file as E2 states (isolation.source_intervals).
4. For the Jena pair (the note on A40 of 8 Dec 2026): a raw/jena_roof_raw file's first and last timestamps and row
   count come from per_file of logs/jena_roof_raw.inspect.json, read only at the SHA-256 configs/rq3x.json pins;
   weather.csv's from its one-file MANIFEST entry. Rows map to times (10 minutes a row; the whole file when the count
   is off by more than 144 rows); spans are widened by a day. A missing name or field, another digest, or a file
   whose recorded row count differs from the reader's by more than 144 rows stops the script.
5. A candidate is isolated when no other task's used rows share a source row with its later rows.
6. Per group, classes (isolated, long), (isolated, short), (not isolated, long), (not isolated, short); one fresh
   numpy.random.default_rng(20261208) per group; for each non-empty class in that order one call permutation(m) over
   its m candidates sorted by name, made also when m is 1; the class order is [sorted[i] for i in permutation].
7. Walk the list: the family's task is the first candidate whose train-and-validation build passes every guard, the
   content check and the missing-data cap (pass or fail only, never a statistic). A chosen task that is not isolated
   has its later reading recorded as a registered refusal; a group with no candidate that builds is refused.
   exchange_fx's task is the control. etth2_long_ablation and ettm2_long_ablation are never candidates.
8. Write results/rq3x/families.json: git hash, split digest, per group the task and its counted or control flag,
   every candidate with its class, isolation result and the row intervals used, the permutation per class, each
   task's TaskSpec entry as committed and its SHA-256, the chosen task's later segment in source-row coordinates,
   every refusal with its reason; plus the SHA-256 of every input.

Run once, at a clean commit, after the code verifier (A40, Committed before the first value, item 4):

    .venv/bin/python scripts/rq3x_families.py
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaguetst.external import isolation as iso  # noqa: E402
from leaguetst.external import rq3x_config as rc  # noqa: E402
from leaguetst.external.split import check_split, split_digest  # noqa: E402
from leaguetst.external.tasks import TaskSpec  # noqa: E402
from leaguetst.utils import sha256_file  # noqa: E402

CLASS_ORDER = (("isolated", "long"), ("isolated", "short"), ("not_isolated", "long"), ("not_isolated", "short"))


def class_of(isolated: bool, shape: str) -> tuple[str, str]:
    return ("isolated" if isolated else "not_isolated", shape)


def draw_order(candidates: dict[str, tuple[str, str]], seed: int) -> tuple[list[str], list[dict[str, Any]]]:
    """Rule item 6 for one group: the candidate order and the permutation drawn for each non-empty class.

    ``candidates`` maps task name to its class. One fresh generator for the group; one permutation call per
    non-empty class in CLASS_ORDER, also for a class of one.
    """
    unknown = sorted({c for c in candidates.values()} - set(CLASS_ORDER))
    if unknown:
        raise ValueError(f"classes {unknown} are not in {CLASS_ORDER}")
    rng = np.random.default_rng(seed)
    order: list[str] = []
    draws = []
    for cls in CLASS_ORDER:
        members = sorted(name for name, c in candidates.items() if c == cls)
        if not members:
            continue
        permutation = [int(i) for i in rng.permutation(len(members))]
        order += [members[i] for i in permutation]
        draws.append({"class": list(cls), "sorted": members, "permutation": permutation,
                      "order": [members[i] for i in permutation]})
    return order, draws


def select(
    rq3x: dict[str, Any],
    config: dict[str, Any],
    fields: dict[str, iso.BlockFields],
    times: dict[str, dict[str, Any]],
    build_check: Callable[[str], tuple[bool, str]],
) -> dict[str, Any]:
    """Rule items 5 to 8 on derived block fields: the families file without its stamp.

    ``build_check(task)`` returns (passed, category); it is called on candidates in walk order only.
    """
    split = config["split"]
    entries = {t["name"]: t for t in config["tasks"]}
    registered = sorted(rq3x["groups"]["training_side"] + rq3x["groups"]["held_out"])
    if sorted(split["groups"]) != registered:
        raise ValueError(f"the split's groups {sorted(split['groups'])} are not the registration's {registered}")
    never = set(rq3x.get("never_used") or {})
    seed = int(rq3x["family_rule"]["tie_break_seed"])
    groups = {}
    for group in sorted(split["groups"]):
        tasks = list(split["groups"][group])
        forbidden = sorted(set(tasks) & never)
        if forbidden:
            raise ValueError(f"group {group} holds tasks the registration never uses: {forbidden}")
        results = {t: iso.isolation(t, fields, times) for t in tasks}
        classes = {t: class_of(results[t]["isolated"], fields[t].shape) for t in tasks}
        order, draws = draw_order(classes, seed)
        tried, chosen, refusals = [], None, []
        for task in order:
            passed, category = build_check(task)
            tried.append({"task": task, "build_passes": bool(passed), "refusal": category if not passed else ""})
            if passed:
                chosen = task
                break
            refusals.append({"task": task, "reason": f"train-and-validation build refused ({category})"})
        entry: dict[str, Any] = {
            "side": rc.side_of_group(rq3x, group),
            "role": "control" if group in rq3x["groups"]["control"] else "counted",
            "candidates": [{"task": t, "class": list(classes[t]), "shape": fields[t].shape,
                            "isolated": results[t]["isolated"], "later_rows": results[t]["later"],
                            "compared": results[t]["compared"], "shared": results[t]["shared"]} for t in tasks],
            "draws": draws, "walk": tried, "task": chosen,
            "task_specs": {t: {"entry": entries[t], "sha256": iso.spec_sha256(entries[t])} for t in tasks},
            "refusals": refusals,
        }
        if chosen is None:
            entry["family_refused"] = "every candidate failed to build (Refusals, item 1); the family is not counted"
            entry["later_refused"] = "no family task"
        else:
            f = fields[chosen]
            entry["block"] = f.to_dict()
            entry["later_segment"] = {"block_rows": [f.val_end, f.rows], "rows": f.rows - f.val_end,
                                      "windows": f.rows - f.val_end - f.horizon + 1,
                                      "source_rows": iso.source_intervals(f, "later"),
                                      "jena_span": iso.later_spans(f, times) if iso.jena_files([f]) else None}
            if not results[chosen]["isolated"]:
                entry["later_refused"] = ("not isolated: no candidate with an isolated later segment builds; the later "
                                          "reading is a registered refusal; validation items still count")
        groups[group] = entry
    return {"groups": groups}


def preconditions(root: Path, rq3x: dict[str, Any], config: dict[str, Any], out: Path) -> list[str]:
    """Rule item 1."""
    problems = [p for p in (rc.git_problem(rc.CONFIG, root), rc.git_problem(rc.TASKS_CONFIG, root),
                            rc.clean_problem(root)) if p]
    if split_digest(config.get("split") or {}) != rq3x["split"]["sha256"]:
        problems.append("the split's digest differs from configs/rq3x.json's split.sha256")
    if int((config.get("split") or {}).get("seed", -1)) != int(rq3x["split"]["seed"]):
        problems.append("the split's seed differs from configs/rq3x.json's")
    if out.exists():
        problems.append(f"{out} exists; families.json is written once and never rewritten")
    return problems


def derive_all(config: dict[str, Any], external_root: Path, root: Path
               ) -> tuple[dict[str, iso.BlockFields], dict[str, Any], list[str]]:
    """Rule item 2: block fields of every task that can share a source row with a candidate; the others by file list.

    Never with the ETTh2/ETTm2 ablation flag: a needed ablation-only task is refused by the guard and stops the script.
    """
    files = {t["name"]: TaskSpec.from_dict(t).files for t in config["tasks"]}
    candidates = {t for tasks in config["split"]["groups"].values() for t in tasks}
    fields, skipped, problems = {}, {}, []
    for entry in config["tasks"]:
        spec = TaskSpec.from_dict(entry)
        if not iso.needs_fields(spec.name, files, candidates):
            skipped[spec.name] = {"files": list(spec.files), "reason": "reads no file a candidate reads and no Jena-pair "
                                  "file: shares no source row with any candidate; not read"}
            continue
        try:
            fields[spec.name] = iso.block_fields(spec, external_root, repo_root=root)
        except Exception as error:  # the isolation of a candidate needs this task's used rows
            problems.append(f"{spec.name}: block fields not derived ({type(error).__name__})")
    return fields, skipped, problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--external-root", help="overrides configs/external_tasks.json's external_root")
    parser.add_argument("--trainval-dir", type=Path, default=None,
                        help="the train and validation copies of ETTh1 and ILI for the content check")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    rq3x = rc.load_rq3x(root)
    config = json.loads((root / rc.TASKS_CONFIG).read_text(encoding="utf-8"))
    out = root / rc.FAMILIES
    problems = preconditions(root, rq3x, config, out)
    if problems:
        print("refused, nothing written: " + "; ".join(problems), file=sys.stderr)
        return 1
    check_split(config["split"], config["tasks"])
    external_root = Path(args.external_root or config["external_root"])
    trainval = args.trainval_dir or root / "data" / "trainval"
    from leaguetst.utils.githash import checked_git_hash

    stamp = checked_git_hash(root, ("leaguetst", "scripts"))
    if stamp.endswith("-dirty"):
        print("refused, nothing written: the worktree is not clean", file=sys.stderr)
        return 1
    fields, skipped, problems = derive_all(config, external_root, root)
    manifest = iso.read_manifest(external_root)
    pin = rq3x["isolation"]["jena_roof_raw_times"]
    times: dict[str, Any] = {}
    roof_sha = ""
    jena = iso.jena_files(fields.values())
    try:
        roof, roof_sha = iso.load_roof_times(external_root, pin) if any(iso.jena_side(f) == "b" for f in jena) else ({}, "")
        times = iso.jena_times(manifest, jena, roof, roof_sha)
        stops, notes = iso.row_count_problems(times, iso.reader_rows(fields.values()))
        problems += stops
        for note in notes:
            print(f"row count (within 144 rows, no effect): {note}")
    except iso.MissingTimestamps as error:
        problems.append(str(error))
    if problems:
        print("refused, nothing written: " + "; ".join(problems), file=sys.stderr)
        return 1
    specs = {t["name"]: TaskSpec.from_dict(t) for t in config["tasks"]}
    scratch = Path(config["tasks_root"])

    def build_check(task: str) -> tuple[bool, str]:
        return iso.build_passes(specs[task], external_root, trainval, scratch_root=scratch, repo_root=root)

    result = select(rq3x, config, fields, times, build_check)
    inputs = {str(rc.CONFIG): sha256_file(root / rc.CONFIG), str(rc.TASKS_CONFIG): sha256_file(root / rc.TASKS_CONFIG),
              "external MANIFEST.json": sha256_file(external_root / "MANIFEST.json"),
              "data/trainval/MANIFEST.json": sha256_file(trainval / "MANIFEST.json")}
    if roof_sha:
        inputs[pin["path"]] = roof_sha
    families = {
        "kind": "leaguetst_rq3x_families", "registration": rc.REGISTRATION, "git_hash": stamp,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": {"sha256": split_digest(config["split"]), "seed": int(config["split"]["seed"])},
        "rule": {"class_order": [list(c) for c in CLASS_ORDER], "tie_break_seed": rq3x["family_rule"]["tie_break_seed"],
                 "tie_break": rq3x["family_rule"]["tie_break"], "build_check": rq3x["family_rule"]["build_check"],
                 "isolation": rq3x["isolation"]},
        "jena_times": times, "tasks": {name: f.to_dict() for name, f in sorted(fields.items())},
        "tasks_not_read": skipped,
        "never_used": rq3x.get("never_used"), "inputs_sha256": inputs, **result,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(families, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for group, entry in families["groups"].items():
        print(f"{group}: {entry['task'] or 'refused'} ({entry['role']}"
              + (f"; later refused: {entry['later_refused']}" if entry.get("later_refused") else "") + ")")
    print(f"wrote {out}; commit it before any RQ3X job and before XT is submitted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
