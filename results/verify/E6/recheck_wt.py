"""Re-check of the working-tree E6 section after the verifier-line and A39 edits (5 Dec, after 00:59).
Numbers: my own (newdraft_check logic). report.py is imported only for a text-identity check."""
import hashlib, json, sys
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from spec_at_commit import blob_at, obj, git_blob_sha
REPO = Path("/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning")
HEAD = (REPO / ".git/refs/heads/main").read_text().strip()
led = (REPO / "results/ledger.jsonl").read_bytes()
print("HEAD", HEAD, "| ledger identical to HEAD blob:", blob_at(HEAD, "results/ledger.jsonl") == git_blob_sha(led),
      "| ledger sha256", hashlib.sha256(led).hexdigest())
draft = (REPO / "docs/REPORT_DRAFT.md").read_text().splitlines()
s = next(i for i, l in enumerate(draft) if l.startswith("## E6:")); e = next(i for i in range(s + 1, len(draft)) if draft[i].startswith("## "))
sec = draft[s:e]
rows = [json.loads(l) for l in led.decode().splitlines() if l.strip()]
g = defaultdict(list)
for r in rows:
    if r["item"] == "E6":
        g[(r["dataset"], str(r["horizon"]), r["config_id"])].append(r)
tab = [l for l in sec if l.startswith("| ") and not l.startswith("| dataset")]
mism = n = 0
for l in tab:
    c = [x.strip() for x in l.strip("|").split("|")]
    rs = g[(c[0], c[1], c[2])]
    v = np.array([r["best_val_mse"] for r in rs]); cards = Counter(r["gpu"] for r in rs)
    exp = [str(len(rs)), f"{v.mean():.4f}", f"{v.std(ddof=1):.4f}", f"{np.mean([r['val_curve'][29] for r in rs]):.4f}",
           f"{np.mean([min(r['val_curve'][:30]) for r in rs]):.4f}", ", ".join(f"{k} on {gn}" for gn, k in sorted(cards.items())),
           ", ".join(str(w) for w in sorted({r['val']['n_samples'] for r in rs}))]
    for a, b in zip(exp, c[3:]):
        n += 1; mism += a != b
        if a != b: print("MISMATCH", c[:3], a, b)
print(f"draft E6 section lines {s+1}-{e}: {len(tab)} table rows, {n} cells, {mism} mismatches; groups in ledger {len(g)}; "
      f"RQ3C rows {sum('revin_off' in l or 'bridge' in l for l in tab)}")
print("draft verifier line:", [l for l in sec if l.startswith("Verifier re-score")])
print("non-table lines with digits other than the caption (beyond the 3 caption paragraphs):",
      [l for l in sec[1:] if l and not l.startswith("|") and l not in sec[2:7] and any(ch.isdigit() for ch in l)])
# text identity with current report.py (arms_section + A39 section, as main() concatenates them)
sys.path.insert(0, str(REPO / "scripts"))
import report  # noqa: E402
gen = report.arms_section(rows)
a39 = report.selection_optimism_section()
block = gen + a39
print("A39 section renders:", len(a39), "lines; results/optimism exists:", (REPO / "results/optimism").exists())
print("current report.py E6 block == draft E6 section:", block == draft[s - 1:e - 1], len(block), e - s + 1)
if block != draft[s - 1:e - 1]:
    for x, y in zip(block, draft[s - 1:e - 1]):
        if x != y: print("  GEN  :", x[:200]); print("  DRAFT:", y[:200])
# with the marker present, only the verifier line changes
tmp = Path(__file__).resolve().parent / "_marker_probe"; tmp.mkdir(exist_ok=True); (tmp / "table_verified").write_text("probe\n")
gen2 = report.arms_section(rows, verify_dir=tmp)
diff = [(x, y) for x, y in zip(gen, gen2) if x != y]
print("with marker, lines that change:", diff, "| same length:", len(gen) == len(gen2))
(tmp / "table_verified").unlink(); tmp.rmdir()
