"""The commit behind a record (CLAUDE.md rule 7), checked so it cannot be empty, made up or stale.

Inside a checkout the hash is HEAD, with "-dirty" when the given paths have uncommitted changes. A copy
without .git (the cluster copy of a commit) passes the commit in LEAGUETST_GIT_HASH; it must be a
40-character hex commit, and inside a checkout it must equal HEAD.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

COMMIT = re.compile(r"^[0-9a-f]{40}$")
LABEL = re.compile(r"^[0-9a-f]{40}(-dirty)?$")


def checked_git_hash(root: Path, dirty_paths: tuple[str, ...]) -> str:
    """HEAD (plus -dirty) or LEAGUETST_GIT_HASH; refuses an empty, malformed or disagreeing hash."""
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
    head = head if COMMIT.match(head) else ""
    label = ""
    if head:
        dirty = subprocess.run(["git", "status", "--porcelain", "--", *dirty_paths], cwd=root, capture_output=True,
                               text=True).stdout.strip()
        label = head + ("-dirty" if dirty else "")
    given = os.environ.get("LEAGUETST_GIT_HASH", "").strip()
    if given:
        if not COMMIT.match(given):
            raise SystemExit(f"LEAGUETST_GIT_HASH={given!r} is not a 40-character commit hash")
        if head and given != head:
            raise SystemExit(f"LEAGUETST_GIT_HASH {given} disagrees with this checkout's HEAD {head}")
        return label or given
    if not LABEL.match(label):
        raise SystemExit("no commit to record: run inside a git checkout or set LEAGUETST_GIT_HASH to the 40-character commit")
    return label
