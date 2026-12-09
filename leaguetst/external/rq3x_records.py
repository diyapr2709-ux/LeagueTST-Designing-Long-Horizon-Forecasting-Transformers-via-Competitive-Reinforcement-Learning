"""A40 (RQ3X): which record stands for each config, and whether it is usable (Runs per family; Refusals, item 3).

Records are found through the external ledger (results/external/ledger.jsonl): a row names the item, task, seed
and config, and its record file (records/<key>.json under <item root>/.../<task>_T<horizon>_s<seed>/) gives the
fields the ledger row does not carry (the task manifest digest, the history). Precedence for the twin table at
seed 2021 is by existence only, never by value: XT's row when XT holds one, otherwise XT_PILOT's (only when
leaguetst/table.py, leaguetst/training/, leaguetst/models/, leaguetst/utils/ and
leaguetst/external/{table,tasks,readers}.py are identical between XT_PILOT's commit and XT's), otherwise
RQ3X_S296's. The yardstick's seeds 2022 and 2023 come from XT when it holds them, otherwise from RQ3X_Y16; the
PatchTST/42 contrast from RQ3X_PT42.

A record is unusable when it is missing, failed, non-finite or diverged, off the pinned recipe, config, manifest
digest or device type, or without a clean git hash, or when its file disagrees with its ledger row. Unusable
records are listed with their reason; nothing here looks at a value to choose between records.
"""

from __future__ import annotations

import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from leaguetst.external.jobs import pt42_configs, pt42_recipe, subset_ids
from leaguetst.ledger import read_rows
from leaguetst.search import configs_by_id
from leaguetst.table import TABLE_EPOCHS, TABLE_PATIENCE, recipe
from leaguetst.utils import sha256_file
from leaguetst.utils.githash import COMMIT

TABLE_ITEMS = ("XT", "XT_PILOT", "RQ3X_S296")
YARDSTICK_ITEMS = ("XT", "RQ3X_Y16")
PT42_ITEM = "RQ3X_PT42"
ALL_ITEMS = ("XT", "XT_PILOT", "RQ3X_S296", "RQ3X_Y16", "RQ3X_PT42")
PILOT_IDENTITY_PATHS = ("leaguetst/table.py", "leaguetst/training/", "leaguetst/models/", "leaguetst/utils/",
                        "leaguetst/external/table.py", "leaguetst/external/tasks.py", "leaguetst/external/readers.py")
ARCH_DROPOUT = ("patch_len", "stride", "n_layers", "d_model", "ff_ratio", "dropout")


class InputMismatch(ValueError):
    """An input's digest differs from families.json, the specs or the ledger rows (A40, Refusals, item 5)."""


def device_type(gpu: str) -> str:
    """'mig' for a MIG slice ('NVIDIA A100-SXM4-40GB MIG 1g.5gb'), 'a100', 'h100', or '' when unknown."""
    text = str(gpu or "").lower()
    if "mig" in text:
        return "mig"
    for name in ("h100", "a100"):
        if name in text:
            return name
    return ""


class Records:
    """The external ledger's rows of the RQ3X items, indexed, and their record files under each item's root."""

    def __init__(self, ledger: str | Path, item_roots: dict[str, str | Path]):
        self.ledger = Path(ledger)
        self.rows: dict[tuple, dict[str, Any]] = {}
        self.duplicates: list[tuple] = []
        for row in read_rows(self.ledger):
            if row.get("item") not in ALL_ITEMS:
                continue
            key = (row["item"], row["dataset"], int(row["horizon"]), int(row["seed"]), row["config_id"])
            if key in self.rows and self.rows[key]["row_id"] != row["row_id"]:
                self.duplicates.append(key)
            self.rows[key] = row
        self.files: dict[tuple, list[Path]] = defaultdict(list)
        for item, root in item_roots.items():
            for path in sorted(Path(root).rglob("records/*.json")) if Path(root).exists() else []:
                self.files[(item, path.parent.parent.name, path.stem)].append(path)

    def row(self, item: str, task: str, horizon: int, seed: int, key: str) -> dict[str, Any] | None:
        return self.rows.get((item, task, int(horizon), int(seed), key))

    def record(self, row: dict[str, Any]) -> tuple[dict[str, Any] | None, Path | None, str]:
        """The record file that matches a ledger row; '' reason when found, 'missing' when there is no file.

        A record file that exists but disagrees with its ledger row (checkpoint, per-window or best_val_mse digest)
        raises InputMismatch: A40, Refusals, item 5 (the script writes nothing).
        """
        folder = f"{row['dataset']}_T{int(row['horizon'])}_s{int(row['seed'])}"
        paths = self.files.get((row["item"], folder, row["config_id"]), [])
        if not paths:
            return None, None, "missing (no record file for the ledger row)"
        matches = []
        for path in paths:
            record = json.loads(path.read_text(encoding="utf-8"))
            if (record.get("checkpoint_sha256") == row.get("checkpoint_sha256")
                    and record.get("best_val_mse") == row.get("best_val_mse")
                    and record.get("perwindow_sha256") == row.get("perwindow_sha256")):
                matches.append((record, path))
        if not matches or len({json.dumps(m[0], sort_keys=True) for m in matches}) > 1:
            raise InputMismatch(f"{paths[0]}: the record file{'s' if len(paths) > 1 else ''} for {row['item']} "
                                f"{row['dataset']} {row['config_id']} seed {row['seed']} disagree with the ledger row")
        return matches[0][0], matches[0][1], ""

    def git_hashes(self, item: str, task: str) -> set[str]:
        return {str(r.get("git_hash", "")) for k, r in self.rows.items() if k[0] == item and k[1] == task}


def history_problem(record: dict[str, Any]) -> str:
    """The pilot check's curve rule: finite, one entry per epoch, best epoch in range, its value the minimum."""
    curve = [h.get("val_mse") for h in record.get("history", [])]
    best = record.get("best_val_mse")
    if not curve or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in curve):
        return "non-finite or empty validation curve"
    if not isinstance(best, (int, float)) or not math.isfinite(best):
        return "non-finite best_val_mse"
    if record.get("diverged"):
        return "diverged"
    if len(curve) != record.get("epochs_run") or [h.get("epoch") for h in record["history"]] != list(range(1, len(curve) + 1)):
        return "the curve does not hold one entry per epoch run"
    epoch = int(record.get("best_epoch", 0))
    if not 1 <= epoch <= len(curve) or not curve[epoch - 1] == best == min(curve):
        return "the best epoch's value is not the curve's minimum"
    return ""


def record_problem(record: dict[str, Any] | None, row: dict[str, Any], *, model_config: dict[str, Any],
                   training: dict[str, Any], manifest_sha256: str, gpu: str, input_len: int, horizon: int) -> str:
    """'' when a record is usable (Refusals, item 3); otherwise the first reason it is not."""
    if record is None:
        return "missing"
    for key in ("item", "dataset", "seed", "config_id"):
        if record.get(key) != row.get(key):
            return f"record and ledger row differ in {key}"
    problem = history_problem(record)
    if problem:
        return problem
    if record.get("training") != training or row.get("training") != training:
        return "off the pinned recipe"
    if record.get("model_config") != model_config:
        return "off the pinned config"
    if (int(record.get("input_len", -1)), int(record.get("horizon", -1))) != (input_len, horizon):
        return "off the task's input length or horizon"
    if (record.get("external_task") or {}).get("manifest_sha256") != manifest_sha256:
        return "off the pinned task manifest"
    if device_type((record.get("environment") or {}).get("gpu", "")) != gpu:
        return f"off the pinned device type {gpu}"
    if not COMMIT.match(str(record.get("git_hash", ""))):
        return "no clean 40-character git hash"
    return ""


def pilot_identical(pilot_hashes: Iterable[str], xt_hashes: Iterable[str], root: str | Path) -> bool:
    """Whether the pilot-identity paths are identical (git diff empty) between XT_PILOT's commit and every XT commit."""
    pilot, xt = set(pilot_hashes), set(xt_hashes)
    if len(pilot) != 1 or not xt or not all(COMMIT.match(h) for h in pilot | xt):
        return False
    (p,) = pilot
    for x in xt:
        done = subprocess.run(["git", "diff", "--quiet", p, x, "--", *PILOT_IDENTITY_PATHS], cwd=root,
                              capture_output=True)
        if done.returncode != 0:
            return False
    return True


def table_choice(records: Records, task: str, horizon: int, seed: int, pilot_ok: bool) -> dict[str, tuple[str, dict]]:
    """Config id -> (item, ledger row) of the s296 twin table at ``seed``, by precedence of existence only."""
    out = {}
    for cid in subset_ids("s296"):
        for item in TABLE_ITEMS:
            if item == "XT_PILOT" and not pilot_ok:
                continue
            row = records.row(item, task, horizon, seed, cid)
            if row is not None:
                out[cid] = (item, row)
                break
    return out


def determinism(records: Records, task: str, horizon: int, seed: int) -> dict[str, Any]:
    """Where XT and XT_PILOT both hold a config: absolute differences of best_val_mse (printed, descriptive)."""
    diffs = []
    for cid in subset_ids("pilot"):
        a, b = records.row("XT", task, horizon, seed, cid), records.row("XT_PILOT", task, horizon, seed, cid)
        if a is not None and b is not None:
            diffs.append(abs(float(a["best_val_mse"]) - float(b["best_val_mse"])))
    if not diffs:
        return {"configs": 0}
    diffs.sort()
    return {"configs": len(diffs), "max_abs_diff": diffs[-1], "median_abs_diff": diffs[len(diffs) // 2],
            "exactly_equal": sum(d == 0.0 for d in diffs), "note": "descriptive; XT's records are the ones used"}


def expected(kind: str, task: dict[str, Any], key: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """(model_config, training) a record of ``kind`` ('table' or 'pt42') must carry."""
    if kind == "pt42":
        return pt42_configs(task["shape"])[key], pt42_recipe(task["recipe_dataset"])
    return configs_by_id()[key].to_dict(), recipe(task["recipe_dataset"], epochs=TABLE_EPOCHS, patience=TABLE_PATIENCE)


def checked(records: Records, row: dict[str, Any] | None, kind: str, task: dict[str, Any], key: str,
            manifest_sha256: str, gpu: str = "mig") -> dict[str, Any]:
    """The usable-or-not verdict of one ledger row with its record file, checkpoint and per-window paths."""
    if row is None:
        return {"usable": False, "reason": "missing"}
    record, path, reason = records.record(row)
    if reason:
        return {"usable": False, "reason": reason, "item": row["item"]}
    model_config, training = expected(kind, task, key)
    problem = record_problem(record, row, model_config=model_config, training=training, manifest_sha256=manifest_sha256,
                             gpu=gpu, input_len=int(task["input_len"]), horizon=int(task["horizon"]))
    folder = path.parent.parent
    return {"usable": not problem, "reason": problem, "item": row["item"], "row": row, "record_path": str(path),
            "checkpoint": str(folder / "ckpt" / str(record.get("checkpoint", ""))),
            "perwindow": str(folder / "perwindow" / str(record.get("perwindow", ""))),
            "model_config": record.get("model_config"), "training": record.get("training")}


def pair_key(model_config: dict[str, Any]) -> tuple:
    """A twin pair's key: architecture and dropout (configs/rq3x.json's yardstick pair_key)."""
    return tuple(model_config[f] for f in ARCH_DROPOUT)


def twin_pairs(config_ids: Iterable[str]) -> list[tuple[str, str]]:
    """(on, off) config ids of the twin pairs in ``config_ids``, in order of first appearance in grid order."""
    table = configs_by_id()
    pairs: dict[tuple, dict[bool, str]] = {}
    for cid in config_ids:
        config = table[cid].to_dict()
        pairs.setdefault(pair_key(config), {})[bool(config["instance_norm"])] = cid
    return [(p[True], p[False]) for p in pairs.values() if True in p and False in p]


def manifest_digest(specs: Iterable[dict[str, Any]], task: str) -> tuple[str, str]:
    """The one task manifest digest every spec pins for ``task`` and the GPU type; refuses a disagreement."""
    digests = {s["tasks"][task]["manifest_sha256"] for s in specs if task in s.get("tasks", {})}
    gpus = {s.get("gpu", "mig") for s in specs if task in s.get("tasks", {})}
    if len(digests) != 1:
        raise InputMismatch(f"the specs pin {len(digests)} task manifests for {task}; inputs disagree")
    if gpus != {"mig"}:
        raise InputMismatch(f"the specs for {task} pin GPU types {sorted(gpus)}; RQ3X records run on MIG")
    return digests.pop(), "mig"


def family_checkpoints(records: Records, task: str, spec_task: dict[str, Any], manifest_sha256: str,
                       rq3x: dict[str, Any], root: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The records of (a), the s296 twin table at seed 2021, and of (c), PatchTST/42 on and off at its seeds."""
    horizon = int(spec_task["horizon"])
    seed = int(rq3x["runs"]["twin_table"]["seed"])
    pilot_ok = pilot_identical(records.git_hashes("XT_PILOT", task), records.git_hashes("XT", task), root)
    chosen = table_choice(records, task, horizon, seed, pilot_ok)
    out = []
    for cid in subset_ids("s296"):
        _, row = chosen.get(cid, ("", None))
        out.append({"kind": "table", "config_id": cid, "seed": seed,
                    **checked(records, row, "table", spec_task, cid, manifest_sha256)})
    for s in rq3x["runs"]["pt42"]["seeds"]:
        for key in rq3x["runs"]["pt42"]["keys"][spec_task["shape"]]:
            row = records.row(PT42_ITEM, task, horizon, int(s), key)
            out.append({"kind": "pt42", "config_id": key, "seed": int(s),
                        **checked(records, row, "pt42", spec_task, key, manifest_sha256)})
    return out, {"xt_pilot_used": pilot_ok, "determinism": determinism(records, task, horizon, seed)}


def yardstick_checkpoints(records: Records, task: str, spec_task: dict[str, Any], manifest_sha256: str,
                          rq3x: dict[str, Any]) -> list[dict[str, Any]]:
    """The yardstick's seeds 2022 and 2023 of the 32 configs: XT's row when XT holds one, otherwise RQ3X_Y16's."""
    horizon = int(spec_task["horizon"])
    out = []
    for s in rq3x["runs"]["yardstick"]["seeds"]:
        for cid in rq3x["runs"]["yardstick"]["config_ids"]:
            row = next((r for r in (records.row(i, task, horizon, int(s), cid) for i in YARDSTICK_ITEMS) if r), None)
            out.append({"kind": "table", "config_id": cid, "seed": int(s),
                        **checked(records, row, "table", spec_task, cid, manifest_sha256)})
    return out


def load_specs(folder: str | Path) -> dict[str, dict[str, Any]]:
    """Every spec of the items RQ3X reads, by file name."""
    out = {}
    for path in sorted(Path(folder).glob("*.json")):
        spec = json.loads(path.read_text(encoding="utf-8"))
        if spec.get("kind") == "leaguetst_external_table_spec" and spec.get("item") in ALL_ITEMS:
            out[path.name] = {**spec, "_sha256": sha256_file(path)}
    return out
