"""report.py's test-evaluation section, on a synthetic summary (no test split is involved)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import report  # noqa: E402


def test_not_run_yet(tmp_path):
    lines = report.test_section(tmp_path)
    assert lines[-1].startswith("Not run yet")


def test_renders_comparisons_rank_checks_and_the_twin(tmp_path):
    summary = {"prereg": "final_v1", "runs": [],
               "comparisons": {"ETTh1: table_best vs PatchTST/42": {
                   "a": "table_best_ETTh1", "b": "patchtst42_ETTh1", "seeds_a": list(range(10)), "seeds_b": list(range(10)),
                   "endpoint_a": [0.4] * 10, "endpoint_b": [0.41] * 10, "endpoint_diff": -0.01, "endpoint_p": 0.003,
                   "bootstrap_supporting": {"diff": -0.01, "low": -0.015, "high": -0.005, "p": 0.002},
                   "per_horizon": {"96": {"a": 0.38, "b": 0.39}, "720": {"a": 0.45, "b": 0.46}},
                   "significant_after_holm": True}},
               "rank_checks": {"e3b_ETTh1": {"n": 64, "spearman": 0.8, "p": 1e-9}}}
    (tmp_path / "test_final_v1.json").write_text(json.dumps(summary))
    twin = {"twin": "table_best_revin_on_ETTh1", "table_best": "table_best_ETTh1", "method": "exact",
            "endpoint_diff_twin_minus_table_best": 0.02, "p_one_sided": 0.97, "twin_beats_table_best": False}
    (tmp_path / "test_final_v1_revin_twin.json").write_text(json.dumps(twin))
    text = "\n".join(report.test_section(tmp_path))
    assert "| ETTh1: table_best vs PatchTST/42 | table_best_ETTh1 | patchtst42_ETTh1 | 10 / 10 | -0.0100 | [-0.0150, -0.0050] | 0.003 | yes |" in text
    assert "| 96 | 0.3800 | 0.3900 |" in text and text.index("| 96 |") < text.index("| 720 |")
    assert "e3b_ETTh1: 0.800 over 64 runs" in text
    assert "the twin beats the table-best: no" in text
