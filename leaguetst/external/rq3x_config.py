"""A40 (RQ3X): the registration's constants and the commit checks every RQ3X step makes first.

configs/rq3x.json holds every constant; this module reads it and never changes it. ``git_problem`` says
why a file is not committed and unchanged at HEAD; ``registration_problems`` lists what must be committed
before the later-row builder runs (A40 R1: the amendment, configs/rq3x.json and the owner's dated rule-1
line). Paths are relative to a repository root so tests can run on a scratch repository.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path("configs") / "rq3x.json"
TASKS_CONFIG = Path("configs") / "external_tasks.json"
PLAN = Path("docs") / "PLAN.md"
FAMILIES = Path("results") / "rq3x" / "families.json"
RELEASE = Path("results") / "rq3x" / "heldout_release.json"
LATER_JSON = Path("results") / "rq3x" / "later"
ACCESS_LOG = Path("results") / "external" / "later_access.log"
EXTERNAL_LEDGER = Path("results") / "external" / "ledger.jsonl"
SPECS = Path("results") / "external" / "specs"
VERIFY = Path("results") / "verify" / "RQ3X"
REGISTRATION = "A40"
AMENDMENT_HEADING = "## Amendment A40 (RQ3X"
RULE1_LINE = "Rule 1 covers only ETTh1's and ILI's test split"
RULE1_LATER = "RQ3X may read the later time segment of each external dataset"
STAGES = ("train", "heldout")
MARKERS = {"train": ("rq3x_train_verified", "critic_accept_train"),
           "heldout": ("rq3x_heldout_verified", "critic_accept_heldout")}


def load_rq3x(root: str | Path = REPO_ROOT) -> dict[str, Any]:
    config = json.loads((Path(root) / CONFIG).read_text(encoding="utf-8"))
    if config.get("kind") != "leaguetst_rq3x_registration":
        raise ValueError(f"{Path(root) / CONFIG} is not the RQ3X registration")
    return config


def git_problem(path: str | Path, root: str | Path = REPO_ROOT) -> str:
    """'' when ``path`` is tracked by git and unchanged at HEAD; otherwise the reason it is not."""
    root = Path(root).resolve()
    rel = Path(path)
    if rel.is_absolute():
        resolved = rel.resolve()
        if root not in resolved.parents:
            return f"{path} is outside the repository {root}"
        rel = resolved.relative_to(root)
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(rel)], cwd=root, capture_output=True)
    if tracked.returncode != 0:
        return f"{rel} is not tracked by git"
    status = subprocess.run(["git", "status", "--porcelain", "--", str(rel)], cwd=root, capture_output=True, text=True)
    if status.returncode != 0 or status.stdout.strip():
        return f"{rel} has uncommitted changes"
    return ""


def clean_problem(root: str | Path = REPO_ROOT, paths: tuple[str, ...] = ("leaguetst", "scripts")) -> str:
    """'' when the worktree is clean under ``paths``; otherwise the reason."""
    status = subprocess.run(["git", "status", "--porcelain", "--", *paths], cwd=root, capture_output=True, text=True)
    if status.returncode != 0:
        return "git status failed"
    return f"uncommitted changes under {', '.join(paths)}" if status.stdout.strip() else ""


def registration_problems(root: str | Path = REPO_ROOT) -> list[str]:
    """What R1 needs committed: A40 in docs/PLAN.md with the owner's dated rule-1 line, and configs/rq3x.json."""
    root = Path(root)
    problems = [p for p in (git_problem(PLAN, root), git_problem(CONFIG, root)) if p]
    plan = (root / PLAN).read_text(encoding="utf-8") if (root / PLAN).exists() else ""
    if AMENDMENT_HEADING not in plan:
        problems.append(f"{PLAN} holds no '{AMENDMENT_HEADING} ...' heading")
    if RULE1_LINE not in plan or RULE1_LATER not in plan or "8 Dec 2026" not in plan:
        problems.append(f"{PLAN} holds no dated owner line on rule 1 ('{RULE1_LINE}', 8 Dec 2026)")
    return problems


DECISION_HEADING = "## Owner decision"
DATE = r"\b(20\d\d-\d\d-\d\d|\d{1,2} [A-Z][a-z]{2,8} 20\d\d)\b"
MIN_DECISION_CHARS = 60


def owner_decision_problem(text: str, required: list[str], root: str | Path = REPO_ROOT, path: Path = PLAN) -> str:
    """'' when ``text`` is one full line of the committed, unchanged ``path`` (60 characters or more, a leading
    "* " or "> " ignored) inside a block whose heading starts "## Owner decision" and carries a date, and the line
    names every word in ``required``; otherwise the reason (code verifier F3)."""
    import re

    reason = git_problem(path, root)
    if reason:
        return reason
    quoted = (text or "").strip()
    if len(quoted) < MIN_DECISION_CHARS:
        return f"quote one full line ({MIN_DECISION_CHARS} characters or more) of an owner's decision, not {quoted!r}"
    heading = ""
    found = None
    for line in (Path(root) / path).read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            heading = line
        body = line.strip()
        for marker in ("* ", "> "):
            body = body[len(marker):] if body.startswith(marker) else body
        if quoted in (line.strip(), body):
            found = heading
            break
    if found is None:
        return f"the quoted line is not a full line of {path}"
    if not found.startswith(DECISION_HEADING) or not re.search(DATE, found):
        return f"the quoted line is not under a dated '{DECISION_HEADING} ...' heading (it is under {found!r})"
    absent = [word for word in required if word not in quoted]
    if absent:
        return f"the quoted decision line does not name {absent}"
    return ""


def load_families(root: str | Path = REPO_ROOT, require_committed: bool = True) -> dict[str, Any]:
    """results/rq3x/families.json, refused when absent (or not committed and unchanged)."""
    path = Path(root) / FAMILIES
    if not path.exists():
        raise FileNotFoundError(f"{FAMILIES} does not exist; scripts/rq3x_families.py writes it once")
    if require_committed:
        reason = git_problem(FAMILIES, root)
        if reason:
            raise ValueError(f"{reason}; families.json is committed before any RQ3X job or later read")
    return json.loads(path.read_text(encoding="utf-8"))


def family_of(families: dict[str, Any], task: str) -> tuple[str, dict[str, Any]]:
    """(group, group entry) of a family's chosen task; refuses a task that is no family's task."""
    for group, entry in (families.get("groups") or {}).items():
        if entry.get("task") == task:
            return group, entry
    raise ValueError(f"task {task} is not a family task in {FAMILIES}")


def side_of_group(rq3x: dict[str, Any], group: str) -> str:
    groups = rq3x["groups"]
    if group in groups["training_side"]:
        return "train"
    if group in groups["held_out"]:
        return "heldout"
    raise ValueError(f"group {group} is on neither side of the RQ3X registration")


def stage_tasks(families: dict[str, Any], rq3x: dict[str, Any], stage: str) -> list[tuple[str, str, dict[str, Any]]]:
    """(group, task, entry) of the stage's families that have a task, in group order (train includes the control)."""
    return [(g, e["task"], e) for g, e in sorted((families.get("groups") or {}).items())
            if e.get("task") and side_of_group(rq3x, g) == stage]


def stage_gate(root: str | Path, stage: str, decision: str = "") -> str:
    """'' when a stage may be scored and analysed (A40, Order); otherwise why not.

    Stage T: prereg/final_v2.json committed, or the owner's dated decision that it will not be committed first: one
    full line naming final_v2, quoted from a dated "## Owner decision" block of committed docs/PLAN.md. Stage H:
    results/rq3x/heldout_release.json committed.
    """
    root = Path(root)
    if stage == "train":
        if not git_problem(Path("prereg") / "final_v2.json", root):
            return ""
        reason = owner_decision_problem(decision, ["final_v2"], root) if decision else "no decision given"
        return "" if not reason else ("stage T waits for prereg/final_v2.json to be committed, or for the owner's dated "
                                      "decision that it will not be committed first (quoted from committed "
                                      f"docs/PLAN.md): {reason}")
    if stage == "heldout":
        reason = git_problem(RELEASE, root)
        return f"stage H waits for {RELEASE}: {reason}" if reason else ""
    return f"stage {stage!r} is not one of {STAGES}"


def parse_pairs(values: list[str], what: str) -> dict[str, str]:
    """NAME=VALUE arguments as a dict."""
    out = {}
    for text in values:
        if "=" not in text:
            raise SystemExit(f"{what} takes NAME=VALUE, not {text!r}")
        name, value = text.split("=", 1)
        out[name] = value
    return out


def jsonable(value: Any) -> Any:
    """json.dumps default for numpy scalars."""
    import numpy as np

    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(f"{type(value).__name__} is not JSON serialisable")
