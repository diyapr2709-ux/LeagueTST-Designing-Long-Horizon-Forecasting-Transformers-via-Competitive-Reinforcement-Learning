"""Copy attempt-4 checkpoints from Zaratan to the owner's machine with their sha256, then delete them from scratch
(A42.4), keeping on scratch the latest resume state, the league pool's snapshot adapters, grpo_v3 p0's update-40
adapter and every final adapter. Runs on the Mac; a dry run unless --delete.

A checkpoint is deleted on Zaratan only after its copy here passes artifacts.verify_checkpoint (every adapter file's
sha256 equal to its checkpoint.json record). Remote access goes through zrun's ssh and rsync (one ControlMaster
session); tests pass fakes.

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
from typing import Callable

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


def fetch(arm: str, index: int, dest: Path, ssh: Callable[[str], str], copy: Callable[[str, Path], None],
          delete: bool = False, remote_root: str = REMOTE_ROOT) -> dict[str, list[str]]:
    """Copy every prunable checkpoint of one policy, verify it here, and (with ``delete``) remove it on scratch."""
    remote = f"{remote_root}/{arm}/p{index}"
    names = [n for n in ssh(f"ls {shlex.quote(remote + '/checkpoints')}").split() if n]
    summary = ssh(f"cat {shlex.quote(remote + '/summary.json')} 2>/dev/null || true").strip()
    final = json.loads(summary)["updates"] if summary else None
    out: dict[str, list[str]] = {"copied": [], "deleted": [], "kept_on_scratch": []}
    todo = prunable(arm, index, names, final)
    out["kept_on_scratch"] = sorted(set(names) - set(todo))
    for name in todo:
        local = dest / arm / f"p{index}" / "checkpoints" / name
        local.parent.mkdir(parents=True, exist_ok=True)
        copy(f"{remote}/checkpoints/{name}", local)
        if not artifacts.verify_checkpoint(local):
            raise SystemExit(f"{local}: the copy differs from its checkpoint record; nothing deleted")
        out["copied"].append(name)
        if delete:
            ssh(f"rm -rf {shlex.quote(remote + '/checkpoints/' + name)}")
            out["deleted"].append(name)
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

    result = fetch(args.arm, args.policy_index, Path(args.dest).expanduser(), lambda c: zrun.ssh(c), copy, args.delete)
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    main()
