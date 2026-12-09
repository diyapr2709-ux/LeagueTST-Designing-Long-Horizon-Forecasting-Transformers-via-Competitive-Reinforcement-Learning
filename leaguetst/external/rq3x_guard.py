"""A40 R8: the firewall between RQ3X and every RL input. Standard library only.

* ``refuse_rq3x_rows``: the RL table builder and every attempt-4 provenance allowlist call it on the
  ledger rows (or records) they read; a row of item RQ3X_S296, RQ3X_Y16 or RQ3X_PT42 is refused, so the
  yardstick's extra seeds and the PatchTST/42 contrast never become RL training data.
* ``refuse_rq3x_path``: refuses any source path under results/rq3x/ or under the later roots (the
  later-row store and the later-score arrays), and any later file by name.
* ``later_files``: the files a remote scan must fail a job for (later.npy, LATER_MANIFEST.json, any file
  under a later_scores folder or under results/rq3x/later/). zrun's ``remote.py scan`` lives outside this
  repository; it can call this function or copy it (no import of the repository is needed).

This module never imports leaguetst.external.later: the RL code imports this module, and nothing in
leaguetst/rl4 may import the later loader (tests/test_external_later.py checks both).
"""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping

RQ3X_ITEMS = ("RQ3X_S296", "RQ3X_Y16", "RQ3X_PT42")
RQ3X_RESULTS = "results/rq3x"
LATER_ROOTS = ("/Users/diyap/leaguetst_external/later", "/Users/diyap/leaguetst_external/later_scores")
LATER_FILE_NAMES = ("later.npy", "LATER_MANIFEST.json")
LATER_FOLDER_NAMES = ("later_scores",)


class RQ3XFirewall(ValueError):
    """An RQ3X record, result or later file was offered as an RL input."""


def refuse_rq3x_rows(rows: Iterable[Mapping[str, Any]], what: str = "RL table builder") -> list[Mapping[str, Any]]:
    """The rows unchanged, or a refusal when any row belongs to an RQ3X item."""
    rows = list(rows)
    bad = sorted({str(r.get("item", "")) for r in rows if str(r.get("item", "")) in RQ3X_ITEMS})
    if bad:
        raise RQ3XFirewall(f"{what}: ledger rows of {bad} are RQ3X runs (A40 R8) and never an RL input")
    return rows


def _parts(path: str | os.PathLike) -> tuple[str, ...]:
    return PurePosixPath(Path(path).as_posix()).parts


def is_rq3x_path(path: str | os.PathLike, repo_root: str | os.PathLike | None = None) -> str:
    """Why ``path`` is an RQ3X or later path, or '' when it is not."""
    text = Path(path).expanduser()
    parts = _parts(text)
    name = parts[-1] if parts else ""
    if name in LATER_FILE_NAMES:
        return f"{name} is a later-segment file"
    if any(p in LATER_FOLDER_NAMES for p in parts):
        return "a later-score file"
    resolved = text.resolve() if text.is_absolute() or repo_root is None else (Path(repo_root) / text).resolve()
    for root in LATER_ROOTS:
        root_path = Path(root)
        if resolved == root_path or root_path in resolved.parents:
            return f"under the later root {root}"
    candidates = [text.as_posix()]
    if repo_root is not None:
        try:
            candidates.append(resolved.relative_to(Path(repo_root).resolve()).as_posix())
        except ValueError:
            pass
    for candidate in candidates:
        clean = candidate.lstrip("./")
        if clean == RQ3X_RESULTS or clean.startswith(RQ3X_RESULTS + "/") or f"/{RQ3X_RESULTS}/" in f"/{clean}":
            return f"under {RQ3X_RESULTS}/"
    return ""


def refuse_rq3x_path(path: str | os.PathLike, what: str = "RL input", repo_root: str | os.PathLike | None = None) -> None:
    """Refuse a source path under results/rq3x/ or the later roots, or a later file."""
    reason = is_rq3x_path(path, repo_root)
    if reason:
        raise RQ3XFirewall(f"{what}: {path} is {reason} (A40 R8); RQ3X outputs and later rows are never an RL input")


def later_files(root: str | os.PathLike) -> list[str]:
    """Every later.npy, LATER_MANIFEST.json, later-score or results/rq3x/later file under ``root`` (a remote scan)."""
    root = Path(root)
    found = []
    for folder, _, names in os.walk(root):
        for name in names:
            path = Path(folder) / name
            rel = path.relative_to(root).as_posix()
            parts = _parts(rel)
            if name in LATER_FILE_NAMES or any(p in LATER_FOLDER_NAMES for p in parts) or \
                    f"/{RQ3X_RESULTS}/later/" in f"/{rel}":
                found.append(rel)
    return sorted(found)
