"""The 8B processes' firewall (A42.7 with W6, CG28): an audit hook and a symlink refusal.

``install`` adds a Python audit hook (sys.addaudithook, which cannot be removed) that refuses and logs any open,
directory listing, file-system walk or subprocess start whose path resolves, symlinks followed, under a forbidden
root: the LeagueTST data folder, zrun's job folders, a results/ folder, or a later-segment root. The roots and the
log come from LEAGUETST_FIREWALL_ROOTS (os.pathsep-separated) and LEAGUETST_FIREWALL_LOG; the folder firewall_site/
holds a sitecustomize.py that installs the hook at the start of every Python process whose PYTHONPATH lists it, so the
launcher's process, its subprocesses and vLLM's workers all run under it. A refusal raises FirewallBreach (a
PermissionError); the trainer marks the policy failed, and the event goes to docs/ISSUES.md.

``symlink_problems`` lists every symlink in a checkout, bundle or working tree that resolves under a forbidden root;
the pre-flight refuses such a tree.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Iterable, Sequence

ENV_ROOTS, ENV_LOG, ENV_TAG = "LEAGUETST_FIREWALL_ROOTS", "LEAGUETST_FIREWALL_LOG", "LEAGUETST_FIREWALL_TAG"
EVENTS = ("open", "os.listdir", "os.scandir", "os.walk", "os.chdir", "subprocess.Popen", "os.system", "os.exec",
          "os.posix_spawn", "os.spawn")
_guard = threading.local()


class FirewallBreach(PermissionError):
    """A process touched a forbidden root."""


def _resolve(value) -> str | None:
    if isinstance(value, int) or value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode(errors="replace")
    try:
        return os.path.realpath(os.fspath(value))
    except TypeError:
        return None


def forbidden(path: str | None, roots: Sequence[str]) -> bool:
    if not path:
        return False
    return any(path == r or path.startswith(r.rstrip(os.sep) + os.sep) for r in roots)


def _words(value) -> list[str]:
    """Every word of a command element: a shell string or an ``sh -c`` script is split into its words."""
    import shlex

    if isinstance(value, bytes):
        value = value.decode(errors="replace")
    if isinstance(value, os.PathLike):
        return [os.fspath(value)]
    if not isinstance(value, str):
        return []
    try:
        parts = shlex.split(value)
    except ValueError:
        parts = value.split()
    out = []
    for part in parts:
        out.append(part)
        if "=" in part:
            out.append(part.split("=", 1)[1])
    return out


def _paths(event: str, args: tuple) -> tuple[list, str | None]:
    """(path-like words, the working directory) an event names: the executable and every argument word of a process
    start (shell strings split), the subprocess's cwd, an os.spawn* path, or the path argument of a file event."""
    if event == "subprocess.Popen":
        exe, argv, cwd = (list(args) + [None, None, None])[:3]
        words = _words(exe) + [w for a in ([argv] if isinstance(argv, (str, bytes)) else (argv or [])) for w in _words(a)]
        return words, _resolve(cwd) if cwd is not None else None
    if event == "os.system":
        return _words(args[0]), None
    if event == "os.spawn":
        return _words(args[1]) + [w for a in (args[2] or []) for w in _words(a)], None
    if event.startswith("os.exec") or event == "os.posix_spawn":
        return _words(args[0]) + [w for a in (args[1] or []) for w in _words(a)], None
    return ([args[0]] if args else []), None


def install(roots: Iterable[str], log: str | None = None) -> None:
    """Install the hook for these roots (resolved once)."""
    resolved = tuple(os.path.realpath(r) for r in roots if r)
    tag = os.environ.get(ENV_TAG, "-")

    def hook(event: str, args: tuple) -> None:
        if event not in EVENTS and not event.startswith("os.exec") or getattr(_guard, "busy", False):
            return
        words, cwd = _paths(event, args)
        candidates = [_resolve(w if cwd is None or os.path.isabs(str(w)) else os.path.join(cwd, str(w))) for w in words]
        for path in ([cwd] if cwd else []) + candidates:
            if forbidden(path, resolved):
                _guard.busy = True
                try:
                    if log:
                        with open(log, "a", encoding="utf-8") as handle:
                            handle.write(f"{tag}\t{event}\t{path}\tpid {os.getpid()}\tjob "
                                         f"{os.environ.get('SLURM_JOB_ID', '-')}\n")
                finally:
                    _guard.busy = False
                raise FirewallBreach(f"{event} of {path} refused: under a forbidden root")

    sys.addaudithook(hook)


def install_from_env() -> bool:
    roots = [r for r in os.environ.get(ENV_ROOTS, "").split(os.pathsep) if r]
    if roots:
        install(roots, os.environ.get(ENV_LOG))
    return bool(roots)


def symlink_problems(tree: str | Path, roots: Iterable[str]) -> list[str]:
    """Every symlink under ``tree`` that resolves under a forbidden root."""
    resolved = tuple(os.path.realpath(r) for r in roots if r)
    out = []
    for dirpath, dirnames, filenames in os.walk(tree, followlinks=False):
        for name in dirnames + filenames:
            path = os.path.join(dirpath, name)
            if os.path.islink(path) and forbidden(os.path.realpath(path), resolved):
                out.append(os.path.relpath(path, tree))
    return out


def breaches_of(log: str | Path | None, tag: str) -> list[str]:
    """The firewall log's lines for one job chain's tag (a policy, e.g. attempt4-grpo_v3-p0)."""
    if not log or not Path(log).exists():
        return []
    return [line for line in Path(log).read_text().splitlines() if line.split("\t", 1)[0] == tag]
