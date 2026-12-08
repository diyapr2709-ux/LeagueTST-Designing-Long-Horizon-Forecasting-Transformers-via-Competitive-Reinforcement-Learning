"""The descriptive signal-diagnostics script runs on surrogates and writes its report (quick mode)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "rl4_signal_check.py"


def test_signal_check_quick_run_writes_both_presets(tmp_path):
    spec = importlib.util.spec_from_file_location("rl4_signal_check", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path / "signal.json"
    report = module.main(["--quick", "--out", str(out)])
    written = json.loads(out.read_text())
    assert written["label"].startswith("descriptive") and set(written["presets"]) == {"main_v4", "e4b_like"}
    for row in report["presets"].values():
        for key in ("return_spread_median_sd", "signal_share", "advantage_snr", "advantage_constant_share", "step_credit_share",
                    "advantage_quality_corr_mean", "trained_minus_untrained", "trained_minus_shuffled"):
            assert key in row
        assert row["trained_minus_shuffled"]["low"] <= row["trained_minus_shuffled"]["mean"] <= row["trained_minus_shuffled"]["high"]
    assert report["presets"]["e4b_like"]["step_credit_share"] == 1.0
    assert report["presets"]["main_v4"]["step_credit_share"] < 0.5
