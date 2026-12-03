"""scripts/rq3c_val_check.py: the A35 addendum 1 fallback rule on synthetic rows (no checkpoint, no data)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rq3c_val_check as rv  # noqa: E402


def rows(values):
    return [{"item": "RQ3C", "dataset": "ETTh1", "horizon": 96, "seed": 2021 + i, "config_id": "a", "val": {"mse": v}}
            for i, v in enumerate(values)]


def test_within_tolerance_passes() -> None:
    result = rv.check_rows(rows([0.5, 0.6]), lambda r: r["val"]["mse"] + 5e-7)
    assert result["pass"] and result["passed"] == 2 and result["worst_gap"] < 1e-6


def test_one_gap_or_error_fails_the_whole_check() -> None:
    result = rv.check_rows(rows([0.5, 0.6]), lambda r: r["val"]["mse"] + (2e-6 if r["seed"] == 2022 else 0.0))
    assert not result["pass"] and result["passed"] == 1 and "seed 2022" in result["problems"][0]

    def broken(r):
        raise FileNotFoundError("missing checkpoint")

    result = rv.check_rows(rows([0.5]), broken)
    assert not result["pass"] and "missing checkpoint" in result["problems"][0]


def test_no_rows_is_not_a_pass() -> None:
    assert not rv.check_rows([], lambda r: 0.0)["pass"]


def test_checkpoint_path_matches_the_spec_builder() -> None:
    row = {"item": "RQ3C", "dataset": "ETTh1", "horizon": 336, "seed": 2024, "config_id": "patchtst42_bridge"}
    assert rv.checkpoint(row) == ROOT / "results/runs/RQ3C/ETTh1_T336_s2024/ckpt/patchtst42_bridge.pt"
