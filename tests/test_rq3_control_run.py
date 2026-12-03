"""scripts/rq3_control_run.py: named-arm entries per (dataset, seed), the plan, and the committed RQ3C spec (A35)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rq3_control_run as rq3  # noqa: E402

SPEC = {"dataset": "ETTh1", "epochs": 100, "patience": 100,
        "arms": [{"name": "a_off", "model_config": {"instance_norm": False, "d_model": 16}, "seeds": [2021, 2022]},
                 {"name": "a_bridge", "model_config": {"instance_norm": True, "d_model": 16}, "seeds": [2021]}]}


def write(tmp_path: Path, spec: dict) -> Path:
    path = tmp_path / "arms.json"
    path.write_text(json.dumps(spec))
    return path


def test_entries_follow_the_seed(tmp_path: Path) -> None:
    path = write(tmp_path, SPEC)
    assert rq3.arm_entries(path, "ETTh1", 2021) == [("a_off", SPEC["arms"][0]["model_config"]),
                                                     ("a_bridge", SPEC["arms"][1]["model_config"])]
    assert rq3.arm_entries(path, "ETTh1", 2022) == [("a_off", SPEC["arms"][0]["model_config"])]
    assert rq3.arm_entries(path, "ETTh1", 2030) == []


def test_dataset_must_match(tmp_path: Path) -> None:
    path = write(tmp_path, SPEC)
    with pytest.raises(SystemExit, match="dataset"):
        rq3.arm_entries(path, "ILI", 2021)


def test_duplicate_arm_names_refused(tmp_path: Path) -> None:
    spec = json.loads(json.dumps(SPEC))
    spec["arms"][1]["name"] = "a_off"
    path = write(tmp_path, spec)
    with pytest.raises(SystemExit, match="duplicate"):
        rq3.arm_entries(path, "ETTh1", 2021)


def test_spec_recipe_overrides_defaults(tmp_path: Path) -> None:
    path = write(tmp_path, SPEC)
    assert rq3.arm_recipe_args(path, epochs=30, patience=10) == (100, 100)
    spec = {k: v for k, v in SPEC.items() if k not in ("epochs", "patience")}
    assert rq3.arm_recipe_args(write(tmp_path, spec), epochs=30, patience=10) == (30, 10)


def test_plan_covers_every_pair_with_an_arm(tmp_path: Path) -> None:
    path = write(tmp_path, SPEC)
    todo = rq3.plan(path, "ETTh1", [96, 720])
    assert [(h, s, [n for n, _ in e]) for h, s, e in todo] == [
        (96, 2021, ["a_off", "a_bridge"]), (96, 2022, ["a_off"]),
        (720, 2021, ["a_off", "a_bridge"]), (720, 2022, ["a_off"])]
    assert rq3.arm_seeds(path) == [2021, 2022]


def test_horizons_parse() -> None:
    assert rq3.parse_horizons("96,192,336,720") == [96, 192, 336, 720]
    assert rq3.parse_horizons("24") == [24]
    for bad in ("", "96,96", "0", "a"):
        with pytest.raises((SystemExit, ValueError)):
            rq3.parse_horizons(bad)


def test_committed_control_spec_is_patchtst42_with_revin_off_and_a_ten_seed_bridge() -> None:
    from leaguetst.table import patchtst42_config

    path = ROOT / "configs" / "rq3_control_etth1.json"
    spec = json.loads(path.read_text())
    base = patchtst42_config("ETTh1")
    arms = {a["name"]: a for a in spec["arms"]}
    assert spec["dataset"] == "ETTh1" and spec["epochs"] == 100 and spec["patience"] == 100
    assert arms["patchtst42_revin_off"]["model_config"] == dict(base, instance_norm=False)
    assert arms["patchtst42_revin_off"]["seeds"] == list(range(2021, 2031))
    assert arms["patchtst42_bridge"]["model_config"] == base
    assert arms["patchtst42_bridge"]["seeds"] == list(range(2021, 2031))
    todo = rq3.plan(path, "ETTh1", [96, 192, 336, 720])
    assert len(todo) == 40 and all(len(e) == 2 for _, _, e in todo)
    assert sum(len(e) for _, _, e in todo) == 80


def test_pinned_run_local_is_unchanged() -> None:
    """scripts/run_local.py is pinned by docs/e4b.sha256 and docs/is1.sha256; the arms logic lives here instead."""
    import hashlib

    pinned = dict(line.split()[::-1] for line in (ROOT / "docs" / "is1.sha256").read_text().splitlines() if line.strip())
    digest = hashlib.sha256((ROOT / "scripts" / "run_local.py").read_bytes()).hexdigest()
    assert pinned["scripts/run_local.py"] == digest


def test_seed_blocks_partition_the_plan(tmp_path: Path) -> None:
    path = ROOT / "configs" / "rq3_control_etth1.json"
    full = rq3.plan(path, "ETTh1", [96])
    a = rq3.plan(path, "ETTh1", [96], rq3.parse_seeds("2021,2022,2023,2024,2025"))
    b = rq3.plan(path, "ETTh1", [96], rq3.parse_seeds("2026,2027,2028,2029,2030"))
    assert a + b == full and len(a) == 5 and len(b) == 5
    assert rq3.parse_seeds("") is None
    with pytest.raises(SystemExit, match="no arm lists"):
        rq3.plan(path, "ETTh1", [96], [1999])
    with pytest.raises(SystemExit, match="distinct"):
        rq3.parse_seeds("2021,2021")
