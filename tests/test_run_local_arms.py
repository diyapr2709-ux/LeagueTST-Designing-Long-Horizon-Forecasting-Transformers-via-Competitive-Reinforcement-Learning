"""scripts/run_local.py --arms-file: the named-arm entries of one (dataset, seed), the layout of modal_app.final."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_local  # noqa: E402

SPEC = {"dataset": "ETTh1", "epochs": 100, "patience": 100,
        "arms": [{"name": "a_off", "model_config": {"instance_norm": False, "d_model": 16}, "seeds": [2021, 2022]},
                 {"name": "a_bridge", "model_config": {"instance_norm": True, "d_model": 16}, "seeds": [2021]}]}


def write(tmp_path: Path, spec: dict) -> Path:
    path = tmp_path / "arms.json"
    path.write_text(json.dumps(spec))
    return path


def test_entries_follow_the_seed(tmp_path: Path) -> None:
    path = write(tmp_path, SPEC)
    assert run_local.arm_entries(path, "ETTh1", 2021) == [("a_off", SPEC["arms"][0]["model_config"]),
                                                            ("a_bridge", SPEC["arms"][1]["model_config"])]
    assert run_local.arm_entries(path, "ETTh1", 2022) == [("a_off", SPEC["arms"][0]["model_config"])]
    assert run_local.arm_entries(path, "ETTh1", 2030) == []


def test_dataset_must_match(tmp_path: Path) -> None:
    path = write(tmp_path, SPEC)
    with pytest.raises(SystemExit, match="dataset"):
        run_local.arm_entries(path, "ILI", 2021)


def test_duplicate_arm_names_refused(tmp_path: Path) -> None:
    spec = json.loads(json.dumps(SPEC))
    spec["arms"][1]["name"] = "a_off"
    path = write(tmp_path, spec)
    with pytest.raises(SystemExit, match="duplicate"):
        run_local.arm_entries(path, "ETTh1", 2021)


def test_spec_recipe_overrides_defaults(tmp_path: Path) -> None:
    path = write(tmp_path, SPEC)
    assert run_local.arm_recipe_args(path, epochs=30, patience=10) == (100, 100)
    spec = {k: v for k, v in SPEC.items() if k not in ("epochs", "patience")}
    assert run_local.arm_recipe_args(write(tmp_path, spec), epochs=30, patience=10) == (30, 10)


def test_committed_control_spec_is_patchtst42_with_revin_off() -> None:
    from leaguetst.table import patchtst42_config

    spec = json.loads((ROOT / "configs" / "rq3_control_etth1.json").read_text())
    base = patchtst42_config("ETTh1")
    arms = {a["name"]: a for a in spec["arms"]}
    assert spec["dataset"] == "ETTh1" and spec["epochs"] == 100 and spec["patience"] == 100
    assert arms["patchtst42_revin_off"]["model_config"] == dict(base, instance_norm=False)
    assert arms["patchtst42_revin_off"]["seeds"] == list(range(2021, 2031))
    assert arms["patchtst42_bridge"]["model_config"] == base
    assert arms["patchtst42_bridge"]["seeds"] == [2021, 2022, 2023]
