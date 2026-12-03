"""Adopt E4b's trained policies for IS1 (docs/prereg_IS1.md, "adoption"): IS's policies at search seeds 0 to 19 and
MEM's at seeds 0 to 9 are E4b's grpo_<arm>_<table>_seed<100 + s> adapters, trained on the table IS1 deploys them on.

    record   before any IS1 deployment: for every registered adoption candidate, find E4b's training record in
             results/e4b/search/ and the adapter under --from, check that they match, and write
             results/is1/adopted.json (per seed: status adopted or retrain with the reason, the adapter files' sha256,
             the record's file, line and sha256). Refused once any IS1 record exists.
    expose   on the running login (run_by): copy each adopted adapter from --from (the E4b login's scratch, or a group-readable
             copy she placed) into $IS1_ADAPTERS under IS1's run name, verify its sha256 against adopted.json, and write
             the provenance.json that runner.reusable checks, so scripts/is1_run.py deploys it without training. One
             that cannot be copied with the recorded sha256 becomes retrain in adopted.json (the registered rule).

A candidate whose adapter is missing, ambiguous or does not match its record is retrained by IS1's own path at the same
policy seed; that rule is fixed before any data. E4b's records and deployments are never touched.

    python scripts/is1_adopt.py record --from /scratch/.../runs/rl
    python scripts/is1_adopt.py expose --from /scratch/.../is1_e4b_adapters --login login-a --adapters "$IS1_ADAPTERS"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaguetst.architect import e4b_plans, is1_plans  # noqa: E402
from leaguetst.architect.runner import REVISION  # noqa: E402
from leaguetst.search import is1_registry  # noqa: E402

OUT = ROOT / "results" / "is1"


def candidates(reg: dict | None = None) -> list[dict[str, Any]]:
    """Every registered adoption candidate: block, table, arm, search seed, E4b's and IS1's run names."""
    out = []
    for block in is1_registry.BLOCKS:
        for s in is1_registry.adopted_seeds(block):
            out.append({"block": block["block"], "table": block["table"], "arm": block["arm"], "seed": s,
                        "e4b_run_name": e4b_plans.run_name(block["arm"], block["table"], s),
                        "is1_run_name": is1_plans.run_name(block["arm"], block["table"], s)})
    return out


def adapter_digest(folder: Path) -> str:
    """sha256 over the adapter folder's files (relative name and content digest, in name order)."""
    lines = []
    for path in sorted(p for p in Path(folder).rglob("*") if p.is_file()):
        lines.append(f"{path.relative_to(folder).as_posix()}:{hashlib.sha256(path.read_bytes()).hexdigest()}")
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def find_record(c: dict[str, Any]) -> tuple[list[tuple[str, int, str]], str]:
    """E4b's training record lines for the candidate's run name (relative file, 1-based line, text)."""
    other = is1_registry.OTHER[c["table"]]
    base = ROOT / "results" / "e4b" / "search" / f"{other}_T{is1_registry.TABLES[other]}"
    found = []
    for path in sorted(base.rglob("training.jsonl")) if base.exists() else []:
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if line.strip() and json.loads(line)["job"]["run_name"] == c["e4b_run_name"]:
                found.append((path.relative_to(ROOT).as_posix(), number, line))
    return found, base.relative_to(ROOT).as_posix()


def record_problems(record: dict[str, Any], c: dict[str, Any]) -> list[str]:
    """What must match between E4b's record and the registered candidate."""
    job, env = record["job"], record.get("env") or {}
    expected = {"run_name": c["e4b_run_name"], "seed": 100 + c["seed"], "dataset": c["table"],
                "code": "v2", "relabel": e4b_plans.RELABEL[c["arm"]], "rivals": e4b_plans.RIVALS[c["arm"]],
                "steps": e4b_plans.STEPS, "episode_budget": e4b_plans.V2_EPISODE_BUDGET, "item": e4b_plans.ITEM,
                "git_hash": is1_registry.E4B_COMMIT, "revision": REVISION}
    problems = [f"{k} {job.get(k)!r}, expected {v!r}" for k, v in expected.items() if job.get(k) != v]
    if env.get("git_hash") != is1_registry.E4B_COMMIT:
        problems.append(f"record env git_hash {env.get('git_hash')!r}")
    if not str(record.get("adapter", "")).endswith(f"{c['e4b_run_name']}/adapter"):
        problems.append("the record's adapter path does not end in the run name")
    return problems


def find_adapters(source: Path, name: str) -> list[Path]:
    return sorted(p for p in Path(source).rglob(name) if p.is_dir() and (p / "adapter" / "adapter_config.json").exists())


def record(source: Path) -> int:
    exists, _ = is1_registry.first_record(OUT / "search")
    if exists:
        raise SystemExit("refused: IS1 records exist under results/is1/search/; adopted.json must precede every IS1 deployment")
    entries = []
    for c in candidates():
        entry = {**c, "status": "retrain"}
        lines, where = find_record(c)
        if len(lines) != 1:
            entry["reason"] = f"{len(lines)} training records for {c['e4b_run_name']} under {where}"
            entries.append(entry)
            continue
        file, number, text = lines[0]
        rec = json.loads(text)
        entry["e4b_record"] = {"file": file, "line": number, "sha256": hashlib.sha256(text.encode()).hexdigest()}
        problems = record_problems(rec, c)
        folders = find_adapters(source, c["e4b_run_name"])
        digests = {adapter_digest(f / "adapter") for f in folders}
        if not folders:
            problems.append("no adapter under the given folder")
        elif len(digests) > 1:
            problems.append(f"{len(folders)} different adapters with this run name")
        else:
            provenance = folders[0] / "provenance.json"
            if provenance.exists() and json.loads(provenance.read_text()) != {"backend": rec["job"]["backend"],
                                                                              "revision": rec["job"]["revision"]}:
                problems.append("the adapter's provenance.json does not match the record")
            entry["adapter_sha256"] = digests.pop()
            entry["found_at"] = folders[0].relative_to(source).as_posix()  # relative: no user or scratch path
        if problems:
            entry["reason"] = "; ".join(problems)
        else:
            entry["status"] = "adopted"
        entries.append(entry)
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"time": datetime.now(timezone.utc).isoformat(), "e4b_commit": is1_registry.E4B_COMMIT,
           "rule": is1_registry.ADOPTION_RULE, "entries": entries}
    (OUT / "adopted.json").write_text(json.dumps(out, indent=1) + "\n")
    adopted = sum(e["status"] == "adopted" for e in entries)
    print(f"{adopted} of {len(entries)} candidates adopted; {len(entries) - adopted} to retrain "
          f"(results/is1/adopted.json; commit it before any IS1 job)")
    for e in entries:
        if e["status"] != "adopted":
            print(f"  retrain {e['is1_run_name']}: {e['reason']}")
    return 0


def inside_repository(path: Path) -> bool:
    path, root = Path(path).resolve(), ROOT.resolve()
    return path == root or root in path.parents


def expose(source: Path, login: str, adapters: Path) -> int:
    """Copy every adopted adapter into the running login's $IS1_ADAPTERS and verify its sha256 against adopted.json.
    An adapter that cannot be found or copied with the recorded sha256 is retrained (the registered rule): its entry
    becomes retrain, with the reason, before any IS1 deployment."""
    if inside_repository(adapters):
        raise SystemExit(f"{adapters} is inside the git tree; put $IS1_ADAPTERS on scratch")
    exists, _ = is1_registry.first_record(OUT / "search")
    path = OUT / "adopted.json"
    adopted = json.loads(path.read_text())
    copied, changed = 0, False
    for e in adopted["entries"]:
        if e["status"] != "adopted":
            continue
        target = Path(adapters) / e["is1_run_name"]
        try:
            if not (target / "adapter").exists():
                folders = [f for f in find_adapters(source, e["e4b_run_name"])
                           if adapter_digest(f / "adapter") == e["adapter_sha256"]]
                if not folders:
                    raise FileNotFoundError(f"no adapter with the recorded sha256 under the given folder")
                target.mkdir(parents=True, exist_ok=True)
                shutil.copytree(folders[0] / "adapter", target / "adapter")
            if adapter_digest(target / "adapter") != e["adapter_sha256"]:
                raise ValueError("the copy's sha256 differs from adopted.json")
        except (OSError, ValueError) as error:
            if exists:
                raise SystemExit(f"{e['is1_run_name']}: {error}; IS1 records exist, so adopted.json can no longer change")
            shutil.rmtree(target, ignore_errors=True)
            e["status"], e["reason"], changed = "retrain", f"not copied to the running login: {error}", True
            continue
        (target / "provenance.json").write_text(json.dumps({"backend": is1_registry.ACCOUNTS[login], "revision": REVISION}))
        copied += 1
    if changed:
        adopted["exposed"] = datetime.now(timezone.utc).isoformat()
        path.write_text(json.dumps(adopted, indent=1) + "\n")
    retrain = sum(e["status"] != "adopted" for e in adopted["entries"])
    print(f"{copied} adopted adapters copied for {login} under {adapters}; {retrain} candidates will be retrained. "
          "Commit results/is1/adopted.json before the first IS1 job.")
    return 0


def check_plan(plan: dict[str, Any], root: Path) -> list[str]:
    """For scripts/is1_run.py: every adoption candidate in the plan needs adopted.json; an adopted one must be exposed
    (runner.reusable) with the recorded sha256, so the runner deploys it without training. Returns the adopted names."""
    from leaguetst.architect.runner import reusable

    names = {c["is1_run_name"] for c in candidates()}
    jobs = [j for j in plan["train_jobs"] if j["run_name"] in names]
    if not jobs:
        return []
    path = Path(root) / "adopted.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run scripts/is1_adopt.py record and commit it before any IS1 deployment")
    entries = {e["is1_run_name"]: e for e in json.loads(path.read_text())["entries"]}
    adopted = []
    for job in jobs:
        entry = entries.get(job["run_name"])
        if entry is None:
            raise SystemExit(f"{job['run_name']} is a registered candidate missing from adopted.json")
        if entry["status"] != "adopted":
            continue  # retrained by IS1's own path
        saved = Path(job["out_dir"])
        if not reusable(job) or adapter_digest(saved / "adapter") != entry["adapter_sha256"]:
            raise SystemExit(f"{job['run_name']} is adopted but not exposed with its recorded sha256 under {saved}: "
                             "run scripts/is1_adopt.py expose on this login")
        adopted.append(job["run_name"])
    return adopted


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("record", "expose"))
    parser.add_argument("--from", dest="source", required=True, help="folder holding E4b's adapters (searched by run name)")
    parser.add_argument("--login", choices=sorted(is1_registry.ACCOUNTS))
    parser.add_argument("--adapters", help="expose: this login's $IS1_ADAPTERS")
    args = parser.parse_args(argv)
    if args.command == "record":
        return record(Path(args.source))
    if not args.login or not args.adapters:
        parser.error("expose needs --login and --adapters")
    return expose(Path(args.source), args.login, Path(args.adapters))


if __name__ == "__main__":
    raise SystemExit(main())
