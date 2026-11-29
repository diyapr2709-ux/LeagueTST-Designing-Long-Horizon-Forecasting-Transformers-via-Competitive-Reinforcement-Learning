"""picks.py and the K4 fallback (A33 and its addendum 1), on synthetic picks without a ledger."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import picks  # noqa: E402


def synthetic(with_fallback: bool):
    rng = np.random.default_rng(5)
    rows, fresh = [], {}
    methods = {"random": 30, "re": 30, "tpe": 30, "asha": 30, "qwen_prompted": 10}
    if with_fallback:
        methods["qwen_re"] = 10
    for method, seeds in methods.items():
        for seed in range(seeds):
            for b in picks.BUDGETS:
                cid = f"{method}-{seed}-{b}"
                rows.append((method, seed, b, cid))
                fresh[cid] = float(0.2 + 0.01 * rng.standard_normal())
    return rows, fresh


def run_analyze(monkeypatch, tmp_path, with_fallback: bool) -> dict:
    rows, fresh = synthetic(with_fallback)
    monkeypatch.setattr(picks, "Table", lambda rows: None)
    monkeypatch.setattr(picks, "ledger", lambda *a: [])
    monkeypatch.setattr(picks, "setting_runs", lambda *a: [])
    monkeypatch.setattr(picks, "incumbents", lambda runs, table: rows)
    monkeypatch.setattr(picks, "fresh_values", lambda *a: fresh)
    monkeypatch.setattr(picks, "OUT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["picks.py", "analyze", "--dataset", "ILI", "--horizon", "24"])
    assert picks.main() == 0
    return json.loads((tmp_path / "ILI_T24_analysis.json").read_text())


def test_adding_the_fallback_leaves_every_other_method_unchanged(monkeypatch, tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    before = run_analyze(monkeypatch, tmp_path / "a", False)
    after = run_analyze(monkeypatch, tmp_path / "b", True)
    assert before["vs_random"] == after["vs_random"]
    assert {m: v for m, v in after["methods"].items() if m != "qwen_re"} == before["methods"]
    assert "k4_fallback_vs_re" not in before and "k4_fallback_paired_vs_re" not in before
    assert sorted(after["k4_fallback_vs_re"]) == [f"qwen_re vs re @{b}" for b in (100, 25, 50)]
    assert not any(k.startswith("qwen_re") for k in after["vs_random"])


def test_paired_interval_pairs_by_search_seed(monkeypatch, tmp_path):
    out = run_analyze(monkeypatch, tmp_path, True)
    rows, fresh = synthetic(True)
    for b in picks.BUDGETS:
        entry = out["k4_fallback_paired_vs_re"][f"qwen_re minus re @{b}"]
        assert entry["seeds"] == list(range(10))
        expected = np.mean([fresh[f"qwen_re-{s}-{b}"] - fresh[f"re-{s}-{b}"] for s in range(10)])
        assert entry["mean_diff"] == pytest.approx(expected)
        assert entry["low"] <= entry["mean_diff"] <= entry["high"]


def test_collect_methods_filter(monkeypatch, tmp_path):
    rows, _ = synthetic(True)
    monkeypatch.setattr(picks, "Table", lambda rows: None)
    monkeypatch.setattr(picks, "ledger", lambda *a: [])
    monkeypatch.setattr(picks, "setting_runs", lambda *a: [])
    monkeypatch.setattr(picks, "incumbents", lambda runs, table: rows)
    monkeypatch.setattr(picks, "fresh_values", lambda *a: {})
    monkeypatch.setattr(picks, "OUT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["picks.py", "collect", "--dataset", "ILI", "--horizon", "24", "--methods", "qwen_re"])
    assert picks.main() == 0
    listed = (tmp_path / "ILI_T24_ids_1.txt").read_text().split()
    assert listed and all(c.startswith("qwen_re-") for c in listed) and len(listed) == 30
