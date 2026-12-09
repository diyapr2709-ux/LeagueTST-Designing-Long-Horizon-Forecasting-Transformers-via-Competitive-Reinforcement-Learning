"""RQ2-LCB's constants (configs/rq2lcb.json), input digests and the field keys pinned by unique suffix.

The layout strings in configs/rq2lcb.json are expectations, not facts read from the files (critic, R.6). The
fields this study reads are therefore found, in every config object of every task, as the single key that ends in a
fixed suffix inside a fixed object, and the exact key is recorded in results/rq2lcb/alignment.json:

* lw, inside each config's "log": validation cross-entropy ("val_cross_entropy"), training cross-entropy
  ("train_cross_entropy") and the epoch index ("epoch");
* lw, inside each config's "results": "model_parameters";
* 3seed, inside each seed's record under results at budget "50": validation cross-entropy ("val_cross_entropy").

A suffix that matches no key or more than one key, or a different key in another config, stops the script.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from leaguetst.lcbench.stream import is_test_key as is_test_name  # noqa: F401  (A41's test-field rule)

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "rq2lcb.json"

# (name, object the key lives in, suffix). The object path is relative to one config object of the named file.
PINS: tuple[tuple[str, str, str], ...] = (
    ("lw_val_cross_entropy", "lw:log", "val_cross_entropy"),
    ("lw_train_cross_entropy", "lw:log", "train_cross_entropy"),
    ("lw_epoch", "lw:log", "epoch"),
    ("lw_model_parameters", "lw:results", "model_parameters"),
    ("three_seed_val_cross_entropy", "3seed:<budget>/results/<seed>", "val_cross_entropy"),
)
LAST_EPOCH = 50


class StopRun(SystemExit):
    """A registered stop: the script prints the reason and writes nothing."""

    def __init__(self, reason: str):
        super().__init__(f"STOP (nothing written): {reason}")
        self.reason = reason

    def __reduce__(self):  # keeps the reason intact when a worker process sends the stop back
        return (StopRun, (self.reason,))


def require_clean(git_hash: str, paths: tuple[str, ...]) -> None:
    """A41's Gates: one run at a clean commit. A "-dirty" hash stops the script before any input is opened."""
    if git_hash.endswith("-dirty"):
        raise StopRun("uncommitted changes in " + ", ".join(paths) + "; commit them first (one run at a clean commit)")


def load_config(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or CONFIG_PATH).read_text())


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                return digest.hexdigest()
            digest.update(block)


def manifest_digests(cfg: dict[str, Any]) -> dict[str, str]:
    """The SHA-256 of both inputs as the external MANIFEST.json records them; the config must agree."""
    root = Path(cfg["inputs"]["external_root"])
    manifest = json.loads((root / cfg["inputs"]["manifest"]).read_text())
    out = {}
    for which in ("lw", "three_seed"):
        spec = cfg["inputs"][which]
        entries = [e for e in manifest["lookup_benchmarks"] if e.get("name") == spec["manifest_entry"]]
        if len(entries) != 1:
            raise StopRun(f"the external MANIFEST has {len(entries)} entries named {spec['manifest_entry']!r}")
        name = Path(spec["path"]).name
        recorded = entries[0]["files"].get(name, {}).get("sha256")
        if recorded != spec["sha256"]:
            raise StopRun(f"{name}: configs/rq2lcb.json's SHA-256 differs from the external MANIFEST's")
        out[which] = recorded
    return out


def check_inputs(cfg: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Hash both raw inputs and compare with the MANIFEST (and the config); any difference stops the run."""
    root = Path(cfg["inputs"]["external_root"])
    expected = manifest_digests(cfg)
    out = {}
    for which in ("lw", "three_seed"):
        path = root / cfg["inputs"][which]["path"]
        got = sha256_file(path)
        if got != expected[which]:
            raise StopRun(f"{path} fails its SHA-256 check")
        out[which] = {"path": str(path), "sha256": got}
    return out


def manifest_tasks(cfg: dict[str, Any]) -> list[str]:
    """The lcbench_lw entry's task list in the external MANIFEST; it must equal configs/rq2lcb.json's list."""
    root = Path(cfg["inputs"]["external_root"])
    manifest = json.loads((root / cfg["inputs"]["manifest"]).read_text())
    entry = next(e for e in manifest["lookup_benchmarks"] if e.get("name") == cfg["inputs"]["lw"]["manifest_entry"])
    if list(entry["tasks"]) != list(cfg["tasks"]["names"]):
        raise StopRun("configs/rq2lcb.json's task list differs from the external MANIFEST's lcbench_lw list")
    return list(entry["tasks"])


def pin(keys, suffix: str, where: str) -> str:
    """The single key in ``keys`` that ends in ``suffix``; none or several stop the run."""
    found = [k for k in keys if k.endswith(suffix)]
    if len(found) != 1:
        raise StopRun(f"{where}: {len(found)} keys end in {suffix!r} ({sorted(found)}); a unique match is required")
    return found[0]


def config_id(cid: str, where: str) -> int:
    """Config ids are decimal strings; they are taken in ascending integer order everywhere."""
    if not cid.isdigit():
        raise StopRun(f"{where}: config id {cid!r} is not a decimal integer")
    return int(cid)


def hp_value(value: Any, name: str, where: str) -> float:
    """A hyperparameter as a float. JSON true is read as 1 (num_layers' range is 1 to 4); false or a non-number stops."""
    if isinstance(value, bool):
        if value is True:
            return 1.0
        raise StopRun(f"{where}: hyperparameter {name} is false, which has no reading in its range")
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    raise StopRun(f"{where}: hyperparameter {name} is {type(value).__name__}, not a finite number")


def hp_vector(config: Any, names: list[str], where: str) -> list[float]:
    if not isinstance(config, dict):
        raise StopRun(f"{where}: the config block is not an object")
    missing = [n for n in names if n not in config]
    if missing:
        raise StopRun(f"{where}: the config block has no {missing}")
    return [hp_value(config[n], n, where) for n in names]


def hp_equal(a: list[float], b: list[float], rel_tol: float) -> bool:
    """All seven hyperparameters equal within ``rel_tol`` relative (|x - y| <= rel_tol * max(|x|, |y|))."""
    return all(abs(x - y) <= rel_tol * max(abs(x), abs(y)) for x, y in zip(a, b))


def number(value: Any) -> float:
    """A metric entry as a float; JSON null reads as nan. Anything else that is not a number stops the run."""
    if value is None:
        return float("nan")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise StopRun(f"a metric entry is {type(value).__name__}, not a number")
    return float(value)
