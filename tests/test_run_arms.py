"""scripts/run_arms.py: named-arm entries of one (dataset, seed), the layout of modal_app.final; run_local.py untouched."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_arms  # noqa: E402

SPEC = {"dataset": "ETTh1", "epochs": 100, "patience": 100,
        "arms": [{"name": "a_off", "model_config": {"instance_norm": False, "d_model": 16}, "seeds": [2021, 2022]},
                 {"name": "a_on", "model_config": {"instance_norm": True, "d_model": 16}, "seeds": [2021]}]}


def write(tmp_path: Path, spec: dict) -> Path:
    path = tmp_path / "arms.json"
    path.write_text(json.dumps(spec))
    return path


def test_entries_follow_the_seed(tmp_path: Path) -> None:
    path = write(tmp_path, SPEC)
    assert run_arms.arm_entries(path, "ETTh1", 2021) == [("a_off", SPEC["arms"][0]["model_config"]),
                                                           ("a_on", SPEC["arms"][1]["model_config"])]
    assert run_arms.arm_entries(path, "ETTh1", 2022) == [("a_off", SPEC["arms"][0]["model_config"])]
    assert run_arms.arm_entries(path, "ETTh1", 2030) == []


def test_dataset_must_match(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="dataset"):
        run_arms.arm_entries(write(tmp_path, SPEC), "ILI", 2021)


def test_duplicate_arm_names_refused(tmp_path: Path) -> None:
    spec = json.loads(json.dumps(SPEC))
    spec["arms"][1]["name"] = "a_off"
    with pytest.raises(SystemExit, match="duplicate"):
        run_arms.arm_entries(write(tmp_path, spec), "ETTh1", 2021)


def test_spec_recipe_overrides_fallbacks(tmp_path: Path) -> None:
    assert run_arms.arm_recipe_args(write(tmp_path, SPEC), epochs=30, patience=10) == (100, 100)
    spec = {k: v for k, v in SPEC.items() if k not in ("epochs", "patience")}
    assert run_arms.arm_recipe_args(write(tmp_path, spec), epochs=30, patience=10) == (30, 10)


def test_run_local_is_the_pinned_file() -> None:
    pinned = dict(line.split()[::-1] for line in (ROOT / "docs" / "is1.sha256").read_text().splitlines() if line.strip())
    digest = hashlib.sha256((ROOT / "scripts" / "run_local.py").read_bytes()).hexdigest()
    assert pinned["scripts/run_local.py"] == digest


def test_committed_control_spec_is_patchtst42_bridge_with_its_revin_off_twin() -> None:
    """The registered arm names (A35, docs/rq3c.sha256): the 61499cc6 rename to patchtst42_paired came after the
    registration and the launch (job 24405724 writes config_id patchtst42_bridge), so the registered name stands."""
    from leaguetst.table import patchtst42_config

    spec = json.loads((ROOT / "configs" / "rq3_control_etth1.json").read_text())
    base = patchtst42_config("ETTh1")
    arms = {a["name"]: a for a in spec["arms"]}
    assert spec["dataset"] == "ETTh1" and spec["epochs"] == 100 and spec["patience"] == 100
    assert set(arms) == {"patchtst42_revin_off", "patchtst42_bridge"}
    assert arms["patchtst42_revin_off"]["model_config"] == dict(base, instance_norm=False)
    assert arms["patchtst42_bridge"]["model_config"] == base
    assert arms["patchtst42_revin_off"]["seeds"] == arms["patchtst42_bridge"]["seeds"] == list(range(2021, 2031))
