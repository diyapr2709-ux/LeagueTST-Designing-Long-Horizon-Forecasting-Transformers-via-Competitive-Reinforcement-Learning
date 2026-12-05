"""Text-identity check only (no number is taken from here): does report.py's arms_section, run now on the
current ledger, reproduce the committed E6 section byte for byte? Writes nothing in the repo."""
import sys
from pathlib import Path
REPO = Path("/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning")
sys.path.insert(0, str(REPO / "scripts"))
import report  # noqa: E402
from leaguetst.ledger import read_rows  # noqa: E402
gen = report.arms_section(list(read_rows(REPO / "results" / "ledger.jsonl")))
draft = (REPO / "docs/REPORT_DRAFT.md").read_text().splitlines()
s = next(i for i, l in enumerate(draft) if l.startswith("## E6:"))
e = next(i for i in range(s + 1, len(draft)) if draft[i].startswith("## "))
committed = draft[s - 1:e - 1]  # arms_section starts with a blank line
print("byte-identical:", gen == committed, len(gen), len(committed))
if gen != committed:
    for a, b in zip(gen, committed):
        if a != b: print("GEN:", a); print("DRAFT:", b)
