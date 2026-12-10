"""Copy attempt-4 checkpoints from Zaratan to the owner's machine with their sha256, then delete them from scratch
(A42.4), keeping on scratch the latest resume state, the league pool's snapshot adapters, grpo_v3 p0's update-40
adapter and every final adapter. Runs on the Mac; a dry run unless --delete.

Two kinds are copied: checkpoints/update_* other than the kept ones, and league/snapshot_* folders older than the
oldest snapshot in the pool league.jsonl last logged (a newer one may be a pool member whose row is not written yet),
each with the sha256 record the trainer wrote when it saved it. Every copy is checked here first
(artifacts.verify_checkpoint, artifacts.verify_snapshot); only when all pass are they deleted on Zaratan. Nothing is
fetched while the policy's job is queued or running (zrun's registry and sacct state, read on the Mac).
Remote access goes through zrun's ssh and rsync (one ControlMaster session); tests pass fakes.

    python scripts/rl4_launch/fetch_checkpoints.py --arm grpo_v3 --policy-index 0 --dest ~/leaguetst_attempt4 [--delete]
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from leaguetst.rl4.llm import artifacts  # noqa: E402

REMOTE_ROOT = "/scratch/zt1/project/msai635/user/diyapr/leaguetst/rl4/attempt4"


def kept(arm: str, index: int, updates: list[int], final: int | None) -> set[int]:
    """Checkpoints A42.4 keeps on scratch: the final adapter (or, before DONE, the latest) and grpo_v3 p0's 40."""
    keep = {final if final is not None else max(updates, default=0)}
    if arm == "grpo_v3" and index == 0:
        keep.add(40)
    return keep


def prunable(arm: str, index: int, names: list[str], final: int | None) -> list[str]:
    updates = sorted(int(m.group(1)) for n in names if (m := re.fullmatch(r"update_(\d{4})", n)))
    keep = kept(arm, index, updates, final)
    return [f"update_{u:04d}" for u in updates if u not in keep]


def dropped_snapshots(names: list[str], pool: list[str] | None) -> list[str]:
    """League snapshot folders older than the oldest snapshot in the logged pool; none when the pool is unknown (no
    league.jsonl yet) or holds no snapshot. A folder newer than the logged pool is never dropped: the trainer saves a
    snapshot before it appends the row that lists it."""
    logged = sorted(int(n[4:]) for n in (pool or []) if re.fullmatch(r"snap\d{4}", n))
    if not logged:
        return []
    return sorted(n for n in names if re.fullmatch(r"snapshot_\d{4}", n) and int(n[9:]) < logged[0])


def policy_active(arm: str, index: int, events: list[dict[str, Any]], per_job: dict[str, dict[str, Any]]) -> bool:
    """Whether any job of the policy's chain is booked and not done by zrun's sacct reading (a booking without a
    Slurm id yet counts as queued)."""
    stem = f"attempt4-{arm}-p{index}"
    return any(e.get("event") == "external" and str(e.get("name", "")).rsplit("-l", 1)[0] == stem
               and not per_job.get(e["name"], {}).get("done", False) for e in events)


def fetch(arm: str, index: int, dest: Path, ssh: Callable[[str], str], copy: Callable[[str, Path], None],
          delete: bool = False, remote_root: str = REMOTE_ROOT, job_active: bool | None = None) -> dict[str, list[str]]:
    """Copy every prunable checkpoint and every snapshot older than the logged pool of one policy, verify all of them
    here, and (with ``delete``) only then remove them on scratch. Refused while the policy's job is queued or running
    (``job_active``), and a deleting run that cannot tell is refused too."""
    if job_active or (delete and job_active is None):
        raise SystemExit(f"attempt4-{arm}-p{index} is queued or running (or its state is unknown); nothing fetched")
    remote = f"{remote_root}/{arm}/p{index}"
    names = [n for n in ssh(f"ls {shlex.quote(remote + '/checkpoints')} 2>/dev/null || true").split() if n]
    summary = ssh(f"cat {shlex.quote(remote + '/summary.json')} 2>/dev/null || true").strip()
    final = json.loads(summary)["updates"] if summary else None
    league = [n for n in ssh(f"ls {shlex.quote(remote + '/league')} 2>/dev/null || true").split() if n]
    last = ssh(f"tail -n 1 {shlex.quote(remote + '/league.jsonl')} 2>/dev/null || true").strip()
    pool = json.loads(last)["pool"] if last else None
    out: dict[str, list[str]] = {"copied": [], "deleted": [], "kept_on_scratch": []}
    todo = prunable(arm, index, names, final)
    snaps = dropped_snapshots(league, pool)
    out["kept_on_scratch"] = sorted(set(names) - set(todo)) + sorted(
        n for n in league if re.fullmatch(r"snapshot_\d{4}", n) and n not in snaps)
    remove = []
    for name in todo:
        local = dest / arm / f"p{index}" / "checkpoints" / name
        local.parent.mkdir(parents=True, exist_ok=True)
        copy(f"{remote}/checkpoints/{name}", local)
        if not artifacts.verify_checkpoint(local):
            raise SystemExit(f"{local}: the copy differs from its checkpoint record; nothing deleted")
        out["copied"].append(name)
        remove.append(f"{remote}/checkpoints/{name}")
    for name in snaps:
        record = ssh(f"cat {shlex.quote(f'{remote}/league/{name}.sha256.json')} 2>/dev/null || true").strip()
        if not record:
            raise SystemExit(f"{name}: no sha256 record on scratch; nothing deleted")
        local = dest / arm / f"p{index}" / "league" / name
        local.parent.mkdir(parents=True, exist_ok=True)
        copy(f"{remote}/league/{name}", local)
        artifacts.snapshot_record_path(local).write_text(record + "\n")
        if not artifacts.verify_snapshot(local):
            raise SystemExit(f"{local}: the copy differs from its sha256 record; nothing deleted")
        out["copied"].append(f"league/{name}")
        remove += [f"{remote}/league/{name}", f"{remote}/league/{name}.sha256.json"]
    if delete and remove:
        ssh("rm -rf " + " ".join(shlex.quote(r) for r in remove))
        out["deleted"] = list(out["copied"])
    return out


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--arm", required=True, choices=artifacts.TRAINED_ARMS)
    p.add_argument("--policy-index", type=int, required=True)
    p.add_argument("--dest", required=True)
    p.add_argument("--delete", action="store_true")
    args = p.parse_args(argv)
    sys.path.insert(0, str(ROOT / "scripts" / "rl4_launch"))
    import zaratan_8b

    zrun, _ = zaratan_8b.load_zrun()

    def copy(remote: str, local: Path) -> None:
        subprocess.run(["rsync", "-a", "-e", zrun.RSYNC_SSH, f"{zrun.HOST}:{remote}/", f"{local}/"], check=True)

    _, per_job, _ = zrun.usage_by_agent()
    active = policy_active(args.arm, args.policy_index, zrun.registry_events(), per_job)
    result = fetch(args.arm, args.policy_index, Path(args.dest).expanduser(), lambda c: zrun.ssh(c), copy, args.delete,
                   job_active=active)
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    main()
