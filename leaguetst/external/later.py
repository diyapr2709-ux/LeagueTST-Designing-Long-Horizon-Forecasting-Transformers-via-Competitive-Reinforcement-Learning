"""A40 (RQ3X): the later segment of an external task, its one logged loader, and CPU scoring of checkpoints.

R1, ``build_later`` (scripts/external_table.py make-later, on the Mac only): re-derives task X from its TaskSpec
and source files through every guard (leaguetst.external.isolation.derive, make-task's steps), checks that the
re-derived train and validation rows equal, byte for byte, the trainval.npy whose values digest the XT or
XT_PILOT spec pins (spec -> pinned task manifest digest -> its trainval.npy digest), then writes block rows
val_end to B with X's channels, aggregation and fill rule (forward fill from earlier values only) to
<store>/<task>/{LATER_MANIFEST.json, later.npy}, outside the repository and outside the tasks root, files 0444.
The manifest records row and window counts, the missing-cell record (max_missing_fraction 0.1 applied to the
later rows), the content check against ETTh1 and ILI (refused at 0.98; largest correlation recorded) and the
SHA-256, and no statistic of the rows. It refuses unless A40, configs/rq3x.json and the owner's dated rule-1
line are committed and X is a family task in results/rq3x/families.json with an isolated later segment.

R2, ``load_later``: the one door to later rows. Before it returns a row it appends a line to
results/external/later_access.log (time, git hash, caller, task, registration id, whether the held-out release
exists); refused attempts are logged too. It refuses a held-out task without results/rq3x/heldout_release.json,
a task that is not a family task with an isolated later segment, and any read other than the scorer's one read,
one relaunch at the same commit naming the failed scorer read's log line (only when that run wrote no output),
and the verifier's one read. tasks.build_task_splits keeps raising TestSplitLocked; this module is never on the
table or search path (no module of the table runner or of leaguetst/rl4 imports it).

Scoring (``score``): torch on the CPU in float32, leaguetst.models.PatchTST loaded from a checkpoint, windows in
order, complete batches, no drop_last; per-window MSE and the exact MSE as leaguetst.training's ErrorAccumulator
sums it. Later windows take inputs from block row val_end - L and targets after val_end.

R4 helpers: ``retention_problems`` checks that the checkpoints and per-window files of the retained items on
every family task are present on the Mac with their records' SHA-256; ``zaratan_deletable`` lists remote
checkpoints whose SHA-256 matches the Mac copy; ``mac_deletion_allowed`` needs both RQ3X stage markers.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from leaguetst.data.datasets import WindowDataset
from leaguetst.external import guard
from leaguetst.external import isolation as iso
from leaguetst.external import rq3x_config as rc
from leaguetst.external.fingerprint import content_check
from leaguetst.external.readers import forward_fill, longest_runs
from leaguetst.external.tasks import MANIFEST_NAME, VALUES_FILE, TaskSpec, fill_kept
from leaguetst.models import ForecasterConfig, PatchTST
from leaguetst.utils import sha256_file

LATER_VALUES = "later.npy"
LATER_MANIFEST = "LATER_MANIFEST.json"
LATER_KIND = "leaguetst_external_later_segment"
ROLES = ("scorer", "verifier")
RETAINED_ITEMS = ("XT_PILOT", "XT", "RQ3X_S296", "RQ3X_Y16", "RQ3X_PT42")
PINNING_ITEMS = ("XT", "XT_PILOT")


class LaterRefused(RuntimeError):
    """A later-segment build or read that A40 does not allow."""


class LaterRowsRefused(LaterRefused):
    """A registered refusal of the later rows themselves (A40, Refusals, item 2): the missing-data cap, finiteness or
    the content check, or no later window. Logged with kind "registered"; every other build refusal is operational."""


# ----------------------------------------------------------------------------------------------- R1, the builder

def later_rows(values: np.ndarray, fields: iso.BlockFields, spec: TaskSpec, max_missing: float
               ) -> tuple[np.ndarray, dict[str, Any]]:
    """Block rows val_end to B of the aggregated rows after the leading drop, filled by the task's rule.

    ffill: each missing cell takes the channel's last earlier value (rows before the block's end only); zero:
    missing cells become 0; none: any missing cell refuses. A channel more than ``max_missing`` missing in the
    later rows refuses; so does any value left missing or infinite.
    """
    start, end = fields.offset + fields.val_end, fields.offset + fields.rows
    raw = values[start:end]
    missing = np.isnan(raw)
    counts = missing.sum(axis=0)
    if spec.fill == "ffill":
        later = forward_fill(values[:end])[start:end]
    elif spec.fill == "zero":
        later = np.where(missing, 0.0, raw)
    else:
        later = raw
    fractions = counts / max(1, len(raw))
    if spec.fill != "none" and (fractions > max_missing).any():
        raise LaterRowsRefused(f"{spec.name}: a channel is above max_missing_fraction {max_missing} in the later rows "
                               "(missing-data cap)")
    if not np.isfinite(later).all():
        raise LaterRowsRefused(f"{spec.name}: missing or infinite values in the later rows (fill {spec.fill!r}; "
                               "finiteness)")
    record = {"fill": spec.fill, "rule": "forward fill from earlier values only" if spec.fill == "ffill" else spec.fill,
              "cells_per_channel": counts.astype(int).tolist(), "longest_run_per_channel": longest_runs(missing),
              "max_missing_fraction": max_missing, "rows": int(len(raw))}
    return np.ascontiguousarray(later, dtype=np.float64), record


def npy_sha256(values: np.ndarray) -> str:
    """SHA-256 of the bytes numpy.save writes for ``values`` (the bytes of a task's trainval.npy)."""
    handle = io.BytesIO()
    np.save(handle, values, allow_pickle=False)
    return hashlib.sha256(handle.getvalue()).hexdigest()


def pinned_values_digest(spec_paths: Iterable[str | Path], task: str, tasks_root: str | Path, split_sha256: str,
                         root: str | Path) -> dict[str, str]:
    """The values digest an XT or XT_PILOT spec pins for ``task``: spec -> task manifest digest -> trainval digest."""
    found = []
    for path in spec_paths:
        path = Path(path)
        spec = json.loads(path.read_text(encoding="utf-8"))
        if spec.get("kind") != "leaguetst_external_table_spec" or spec.get("item") not in PINNING_ITEMS:
            raise LaterRefused(f"{path} is not an XT or XT_PILOT table spec")
        if task in spec.get("tasks", {}):
            reason = rc.git_problem(path.resolve(), root)
            if reason:
                raise LaterRefused(f"{reason}; the pinning spec must be committed")
            if spec.get("split", {}).get("sha256") != split_sha256:
                raise LaterRefused(f"{path} pins another split")
            found.append((path, spec))
    if not found:
        raise LaterRefused(f"no XT or XT_PILOT spec given pins task {task}")
    digests = {s["tasks"][task]["manifest_sha256"] for _, s in found}
    if len(digests) != 1:
        raise LaterRefused(f"the given specs pin {len(digests)} different manifests for {task}")
    manifest_path = Path(tasks_root) / task / MANIFEST_NAME
    if sha256_file(manifest_path) != digests.pop():
        raise LaterRefused(f"{manifest_path}: SHA-256 differs from the manifest the spec pins")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {"spec": str(found[0][0]), "spec_sha256": sha256_file(found[0][0]),
            "manifest_sha256": sha256_file(manifest_path), "values_sha256": manifest["files"][VALUES_FILE]["sha256"]}


def build_later(
    task: str,
    spec_paths: Iterable[str | Path],
    *,
    external_root: str | Path,
    tasks_root: str | Path,
    reference_dir: str | Path,
    root: str | Path = rc.REPO_ROOT,
    store_root: str | Path | None = None,
    held_out_manifest: str | Path = guard.REPO_TRAINVAL_MANIFEST,
    git_hash: str = "",
) -> dict[str, Any]:
    """R1: write task X's later rows to the Mac later store; returns the later manifest. Every refusal is logged."""
    root = Path(root)
    rq3x = rc.load_rq3x(root)
    store_root = Path(store_root or rq3x["later"]["store_root"])
    log = AccessLog(root / rc.ACCESS_LOG)
    release = (root / rc.RELEASE).exists()
    try:
        problems = rc.registration_problems(root)
        if problems:
            raise LaterRefused("; ".join(problems))
        families = rc.load_families(root)
        group, entry = rc.family_of(families, task)
        if entry.get("later_refused"):
            raise LaterRefused(f"{task}: later reading refused in families.json ({entry['later_refused']})")
        config = json.loads((root / rc.TASKS_CONFIG).read_text(encoding="utf-8"))
        spec_entry = next(t for t in config["tasks"] if t["name"] == task)
        if iso.spec_sha256(spec_entry) != entry["task_specs"][task]["sha256"]:
            raise LaterRefused(f"{task}: its TaskSpec entry differs from the one families.json recorded")
        spec = TaskSpec.from_dict(spec_entry)
        store = guard.check_outside_repo(store_root, "later store", root)
        tasks_resolved = Path(tasks_root).expanduser().resolve()
        if store == tasks_resolved or tasks_resolved in store.parents or store in tasks_resolved.parents:
            raise LaterRefused(f"the later store {store} must lie outside the tasks root {tasks_resolved}")
        pinned = pinned_values_digest(spec_paths, task, tasks_root, rq3x["split"]["sha256"], root)
        fields, names, values = iso.derive(spec, external_root, repo_root=root, held_out_manifest=held_out_manifest)
        if fields.to_dict() != families["tasks"][task]:
            raise LaterRefused(f"{task}: re-derived block fields differ from families.json")
        kept, _ = fill_kept(values, fields.offset, fields.offset + fields.val_end, spec)
        if not np.isfinite(kept).all():
            raise LaterRefused(f"{task}: missing or infinite values in the train and validation rows")
        content_check(names, kept, reference_dir)  # every guard of make-task, the content check last
        if npy_sha256(kept) != pinned["values_sha256"]:
            raise LaterRefused(f"{task}: the re-derived train and validation rows differ from the pinned trainval.npy")
        later, missing = later_rows(values, fields, spec, float(rq3x["later"]["max_missing_fraction"]))
        try:
            content = content_check(names, later, reference_dir)
        except guard.DeniedSource as error:
            raise LaterRowsRefused(f"{task}: the later rows fail the content check against ETTh1 and ILI") from error
        windows = later.shape[0] - fields.horizon + 1
        if windows < 1:
            raise LaterRowsRefused(f"{task}: the later rows hold no window")
        out = store / task
        if out.exists():
            raise LaterRefused(f"{out} exists; a later segment is written once")
        out.mkdir(parents=True)
        values_path, manifest_path = out / LATER_VALUES, out / LATER_MANIFEST
        with open(values_path, "wb") as handle:
            np.save(handle, later, allow_pickle=False)
        halves = half_windows(later.shape[0], fields.horizon, windows)
        manifest = {
            "kind": LATER_KIND, "registration": rc.REGISTRATION, "task": task, "group": group,
            "block": fields.to_dict(), "channels": names, "rows": int(later.shape[0]), "windows": int(windows),
            "halves": {k: int(len(v)) for k, v in halves.items()}, "missing": missing, "content_check": content,
            "files": {LATER_VALUES: {"sha256": sha256_file(values_path), "shape": list(later.shape), "dtype": "float64"}},
            "source_rows": iso.source_intervals(fields, "later"), "pinned": pinned,
            "families_sha256": sha256_file(root / rc.FAMILIES), "git_hash": git_hash,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        for item in (values_path, manifest_path):
            os.chmod(item, 0o444)
    except LaterRefused as error:
        kind = "registered" if isinstance(error, LaterRowsRefused) else "operational"
        log.append(event="build", role="builder", task=task, outcome="refused", reason=str(error), git_hash=git_hash,
                   release=release, kind=kind)
        raise
    except (guard.DeniedSource, ValueError, StopIteration, KeyError, FileNotFoundError) as error:
        log.append(event="build", role="builder", task=task, outcome="refused", reason=type(error).__name__,
                   git_hash=git_hash, release=release, kind="operational")
        raise LaterRefused(f"{task}: build refused ({type(error).__name__})") from error
    log.append(event="build", role="builder", task=task, outcome="written", git_hash=git_hash, release=release)
    return manifest


# ------------------------------------------------------------------------------------------ R2, the one loader

class AccessLog:
    """results/external/later_access.log: one JSON line per later build, read or refusal; append only."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def lines(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(t) for t in self.path.read_text(encoding="utf-8").splitlines() if t.strip()]

    def append(self, *, event: str, role: str, task: str, outcome: str, git_hash: str, release: bool,
               reason: str = "", relaunch_of: str = "", kind: str = "") -> dict[str, Any]:
        line = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_hash": git_hash,
                "caller": {"role": role, "argv0": Path(sys.argv[0]).name if sys.argv else "", "pid": os.getpid()},
                "task": task, "registration": rc.REGISTRATION, "heldout_release_exists": bool(release),
                "event": event, "outcome": outcome, "reason": reason, "relaunch_of": relaunch_of, "kind": kind}
        line["line_id"] = hashlib.sha256(json.dumps(line, sort_keys=True).encode()).hexdigest()[:16]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(line, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return line

    def reads(self, task: str) -> list[dict[str, Any]]:
        return [x for x in self.lines() if x.get("task") == task and x.get("event") == "read" and x.get("outcome") == "returned"]

    def last_build(self, task: str) -> dict[str, Any] | None:
        builds = [x for x in self.lines() if x.get("task") == task and x.get("event") == "build"]
        return builds[-1] if builds else None


def allowed_read(log: AccessLog, task: str, role: str, relaunch: str, git_hash: str, root: Path) -> str:
    """'' when this read is one A40 allows (Use; R2); otherwise the reason it is refused."""
    if role not in ROLES:
        return f"role {role!r} is not one of {ROLES}"
    reads = log.reads(task)
    by_role = [x for x in reads if x["caller"]["role"] == role]
    if role == "verifier":
        if relaunch:
            return "the verifier has no relaunch"
        return "the verifier has read this task's later rows once already" if by_role else ""
    first = [x for x in by_role if not x.get("relaunch_of")]
    again = [x for x in by_role if x.get("relaunch_of")]
    if not relaunch:
        return "the scorer has read this task's later rows once already; a relaunch names the failed read's log line" \
            if by_role else ""
    if again:
        return "the scorer's one relaunch is spent"
    named = [x for x in first if x["line_id"] == relaunch]
    if not named:
        return f"log line {relaunch} is not this task's scorer read"
    if named[0]["git_hash"] != git_hash:
        return f"a relaunch runs at the failed run's commit {named[0]['git_hash']}, not {git_hash}"
    if (root / rc.LATER_JSON / f"{task}.json").exists():
        return "the failed run wrote its output; nothing is relaunched"
    return ""


def load_later(
    task: str,
    role: str,
    *,
    relaunch: str = "",
    root: str | Path = rc.REPO_ROOT,
    store_root: str | Path | None = None,
    git_hash: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """R2: the later rows (unscaled, float64) and their manifest, after the checks; the read is logged first."""
    root = Path(root)
    rq3x = rc.load_rq3x(root)
    store = Path(store_root or rq3x["later"]["store_root"]) / task
    log = AccessLog(root / rc.ACCESS_LOG)
    release = (root / rc.RELEASE).exists()
    if git_hash is None:
        from leaguetst.utils.githash import checked_git_hash

        git_hash = checked_git_hash(root, ("leaguetst", "scripts"))

    def refuse(reason: str) -> LaterRefused:
        log.append(event="read", role=role, task=task, outcome="refused", reason=reason, git_hash=git_hash,
                   release=release, relaunch_of=relaunch)
        return LaterRefused(f"{task}: later read refused: {reason}")

    try:
        families = rc.load_families(root)
        group, entry = rc.family_of(families, task)
    except (FileNotFoundError, ValueError) as error:
        raise refuse(str(error)) from error
    if entry.get("later_refused"):
        raise refuse(f"later reading refused in families.json ({entry['later_refused']})")
    if not any(c["task"] == task and c["isolated"] for c in entry.get("candidates", [])):
        raise refuse("the task's later segment is not isolated")
    if rc.side_of_group(rq3x, group) == "heldout" and not release:
        raise refuse(f"held-out task without {rc.RELEASE}")
    reason = allowed_read(log, task, role, relaunch, git_hash, root)
    if reason:
        raise refuse(reason)
    try:
        manifest, values = check_store(store, task, families)
    except (OSError, ValueError, KeyError) as error:
        raise refuse(f"later store check failed ({error})") from error
    log.append(event="read", role=role, task=task, outcome="returned", git_hash=git_hash, release=release,
               relaunch_of=relaunch)
    return values, manifest


def check_store(store: Path, task: str, families: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray]:
    """The later store of one task: exactly the two files, read-only, digests and shapes as recorded."""
    present = sorted(p.name for p in store.iterdir())
    if present != sorted([LATER_MANIFEST, LATER_VALUES]):
        raise ValueError(f"{store} holds {present}")
    for name in present:
        if (store / name).stat().st_mode & 0o222:
            raise ValueError(f"{store / name} is writable")
    manifest = json.loads((store / LATER_MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("kind") != LATER_KIND or manifest.get("task") != task:
        raise ValueError(f"{store / LATER_MANIFEST} is not task {task}'s later manifest")
    if sha256_file(store / LATER_VALUES) != manifest["files"][LATER_VALUES]["sha256"]:
        raise ValueError(f"{store / LATER_VALUES}: SHA-256 differs from its manifest")
    if manifest["block"] != families["tasks"][task]:
        raise ValueError("the later manifest's block fields differ from families.json")
    values = np.load(store / LATER_VALUES, allow_pickle=False)
    block = manifest["block"]
    if values.dtype != np.float64 or values.shape != (block["rows"] - block["val_end"], len(manifest["channels"])):
        raise ValueError(f"later values {values.shape} {values.dtype} do not match the block")
    return manifest, values


# ------------------------------------------------------------------------------------------------- windows, scoring

def later_dataset(scaled_trainval: np.ndarray, scaled_later: np.ndarray, input_len: int, horizon: int) -> WindowDataset:
    """Later windows: inputs from block row val_end - L onward, targets after val_end (B - val_end - T + 1 windows)."""
    if len(scaled_trainval) < input_len:
        raise ValueError("fewer validation rows than one input window")
    rows = np.concatenate([scaled_trainval[-input_len:], scaled_later], axis=0)
    return WindowDataset(rows, input_len, horizon)


def half_windows(later_rows_count: int, horizon: int, n_windows: int) -> dict[str, np.ndarray]:
    """Window indices of later-1 (whole target in the first floor(rows / 2) later rows) and later-2 (the rest).

    Window i targets later rows i to i + T - 1. A window whose target straddles the midpoint is in neither half.
    """
    mid = later_rows_count // 2
    index = np.arange(n_windows)
    return {"later_1": index[index + horizon <= mid], "later_2": index[index >= mid]}


def require_mac_cpu() -> None:
    """R7: later scoring runs on the Mac CPU only."""
    if platform.system() != "Darwin":
        raise LaterRefused(f"later scoring runs on the Mac only (this is {platform.system()})")


@torch.no_grad()
def score(checkpoint: str | Path, model_config: dict[str, Any], n_vars: int, input_len: int, horizon: int,
          datasets: dict[str, WindowDataset], batch_size: int) -> dict[str, dict[str, Any]]:
    """Per-window MSE and exact MSE of a checkpoint on each dataset: CPU, float32, in order, no drop_last."""
    device = torch.device("cpu")
    model = PatchTST(ForecasterConfig.from_dict(model_config), n_vars, input_len, horizon)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device=device, dtype=torch.float32).eval()
    out = {}
    for name, dataset in datasets.items():
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
        sums, elements = [], 0
        for inputs, targets in loader:
            error = (model(inputs.to(device)) - targets.to(device)).flatten(start_dim=1)
            sums.append(error.pow(2).sum(dim=1).double())
            elements = error.shape[1]
        total = torch.cat(sums)
        if len(total) != len(dataset):
            raise RuntimeError(f"{name}: scored {len(total)} of {len(dataset)} windows")
        out[name] = {"per_window": (total / elements).numpy(), "mse": float(total.sum() / (len(total) * elements)),
                     "windows": int(len(total))}
    return out


def within_tolerance(value: float, reference: float, absolute: float = 1e-6) -> bool:
    """A35 addendum 1's tolerance, scaled for tasks whose MSE exceeds 1: |a - b| <= 1e-6 x max(1, b)."""
    return abs(float(value) - float(reference)) <= absolute * max(1.0, abs(float(reference)))


# ---------------------------------------------------------------------------------------------- R4, retention

def retention_problems(item_roots: dict[str, str | Path], family_tasks: Iterable[str]) -> dict[str, Any]:
    """Every record of a retained item on a family task has its checkpoint and per-window file with its SHA-256."""
    tasks = set(family_tasks)
    problems, checked, records = [], 0, 0
    for item, folder in item_roots.items():
        if item not in RETAINED_ITEMS:
            problems.append(f"{item} is not a retained item {RETAINED_ITEMS}")
            continue
        for path in sorted(Path(folder).rglob("records/*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("item") != item or record.get("dataset") not in tasks:
                continue
            records += 1
            for key, sub in (("checkpoint", "ckpt"), ("perwindow", "perwindow")):
                name = record.get(key)
                if not name:
                    problems.append(f"{path}: no {key} named")
                    continue
                file = path.parent.parent / sub / name
                checked += 1
                if not file.is_file():
                    problems.append(f"{file} missing")
                elif sha256_file(file) != record.get(f"{key}_sha256"):
                    problems.append(f"{file}: SHA-256 differs from its record")
    return {"records": records, "files_checked": checked, "problems": problems, "ok": not problems}


def zaratan_deletable(remote: dict[str, str], mac_root: str | Path) -> list[str]:
    """Remote checkpoint paths (relative, with their SHA-256) whose Mac copy at the same path has that SHA-256."""
    mac_root = Path(mac_root)
    return sorted(rel for rel, digest in remote.items()
                  if (mac_root / rel).is_file() and sha256_file(mac_root / rel) == digest)


def mac_deletion_allowed(root: str | Path = rc.REPO_ROOT) -> bool:
    """No Mac copy is deleted before results/verify/RQ3X/ holds both stage markers."""
    folder = Path(root) / rc.VERIFY
    return all((folder / rc.MARKERS[stage][0]).exists() for stage in rc.STAGES)
