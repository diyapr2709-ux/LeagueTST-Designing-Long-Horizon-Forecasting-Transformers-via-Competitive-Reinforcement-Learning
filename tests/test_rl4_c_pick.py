"""The committed results/attempt4/c_pick.json equals a fresh run of scripts/rl4_c_pick.py (A42.14, critic Addendum 5)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMMITTED = ROOT / "results" / "attempt4" / "c_pick.json"


@pytest.mark.skipif(not COMMITTED.exists(), reason="c_pick.json not committed yet")
def test_committed_c_pick_equals_a_fresh_run(tmp_path):
    out = tmp_path / "c_pick.json"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "rl4_c_pick.py"), str(out)], check=True, cwd=ROOT,
                   capture_output=True)
    fresh, committed = json.loads(out.read_text()), json.loads(COMMITTED.read_text())
    fresh.pop("git_hash"), committed.pop("git_hash")
    assert fresh == committed
    for target in ("ETTh1", "ILI"):
        pooled = committed[target]["pooled"]
        assert pooled["c_pick_all_billed"] == pooled["su_all_billed"] / pooled["picks_trained"]
