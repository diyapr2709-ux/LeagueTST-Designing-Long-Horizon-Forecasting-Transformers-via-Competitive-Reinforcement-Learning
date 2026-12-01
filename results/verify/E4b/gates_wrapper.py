"""Run scripts/gates.py unchanged, except that G2's re-score reads data/trainval from the main checkout.

The worktree's data/trainval holds only MANIFEST.json (the CSVs are untracked); the main checkout's copy has an
identical MANIFEST.json, and rescore.validation_windows checks each CSV's sha256 against it.
"""
import runpy
import sys
from pathlib import Path

WT = Path("/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning/.claude/worktrees/agent-a9239ab6172aeee2a")
DATA = Path("/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning/data/trainval")
sys.path.insert(0, str(WT))
import leaguetst.eval.rescore as rs  # noqa: E402

_orig = rs.rescore_checkpoint


def patched(record, checkpoint, trainval_dir, chunk=256):
    return _orig(record, checkpoint, DATA, chunk)


rs.rescore_checkpoint = patched
sys.argv = [str(WT / "scripts" / "gates.py"), "--item", sys.argv[1]]
runpy.run_path(str(WT / "scripts" / "gates.py"), run_name="__main__")
