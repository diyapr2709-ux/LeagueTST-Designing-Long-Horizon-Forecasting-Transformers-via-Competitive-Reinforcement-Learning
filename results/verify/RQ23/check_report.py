"""Report check for A24 addendum 4, A37, A38 and A39.

Regenerates the report with scripts/report.py into the scratchpad (OUT redirected; docs/ is not written), compares
it with docs/REPORT_DRAFT.md in the working tree, extracts the four new sections, traces every number they print to
a value in the four analyses' result files (formatted as report.py formats it) or to a registered constant, and scans
the sections for the registered never-write phrases.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import ROOT  # noqa: E402

SCRATCH = Path("/private/tmp/claude-501/s/446197880188/scratchpad/verify_rq23_rescore")
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import report  # noqa: E402

report.OUT = SCRATCH / "REPORT_DRAFT.regenerated.md"
report.main()
regen = report.OUT.read_text()
draft = (ROOT / "docs" / "REPORT_DRAFT.md").read_text()
identical = regen == draft

lines = regen.splitlines()


def section(start_pat: str, stop_pat: str) -> list[str]:
    out, on = [], False
    for ln in lines:
        if not on and re.search(start_pat, ln):
            on = True
        if on and re.search(stop_pat, ln) and out:
            break
        if on:
            out.append(ln)
    return out


def block(start_pat, stop_pats):
    out, on = [], False
    for ln in lines:
        if not on and re.match(start_pat, ln):
            on = True
        elif on and any(re.match(sp, ln) for sp in stop_pats):
            break
        if on:
            out.append(ln)
    return out


e5 = block(r"^## E5:", [r"^A24 addendum 4, spread", r"^## "])
# the A24 addendum 4 column: its caption line, the header's last cell and the last cell of every E5 table row
col = [ln for ln in e5 if ln.startswith("Last column (A24 addendum 4")]
for ln in e5:
    if ln.startswith("| ETTh1 T=336 (") or ln.startswith("| ILI T=24 ("):
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        assert len(cells) == 9, (len(cells), ln[:80])
        col.append(f"| {cells[0]} | {cells[1]} | {cells[8]} |")
sections = {
    "A24a4_column": col,
    "A24a4_spread": block(r"^A24 addendum 4, spread", [r"^## ", r"^A24 addendum 3", r"^E5 against epoch-k", r"^\| setting \| method \| runs \| referee"]),
    "A37": block(r"^A37, E8 within each instance_norm half", [r"^A38, split halves", r"^## "]),
    "A38": block(r"^A38, split halves", [r"^## ", r"^A23", r"^RevIN", r"^Instance normalisation", r"^### "]),
    "A39": block(r"^A39, seed-level selection optimism", [r"^## ", r"^A35", r"^RQ3C", r"^### "]),
}
# A38 ends with its 'Descriptive, validation only, one seed' line
a38 = sections["A38"]
for i, ln in enumerate(a38):
    if ln.startswith("Descriptive, validation only, one seed, no interval"):
        sections["A38"] = a38[:i + 1]
        break

# ---- number tracing ----
files = {
    "A24a4": sorted((ROOT / "results" / "e5").glob("*_readability*.json")),
    "A37": sorted((ROOT / "results" / "anova").glob("*_in_o*.json")),
    "A38": [ROOT / "results" / "temporal" / "ETTh1_T336_splithalf.json"],
    "A39": [ROOT / "results" / "optimism" / "selection_seeds.json"],
}
E5_FILES = [p for p in sorted((ROOT / "results" / "e5").glob("*.json")) if "_readability" not in p.name and "_epochk_" not in p.name]
FORMATS = ("{:.2f}", "{:+.2f}", "{:.3f}", "{:+.3f}", "{:.4f}", "{:+.4f}", "{:.1e}", "{:.0%}", "{:.0f}", "{}", "{:.2%}")
CONSTANTS = {"0.05", "1e-12", "672", "30", "100", "300", "200", "2021", "2022", "2023", "2024", "2030", "16", "74", "1",
             "2", "3", "4", "5", "10", "20", "0", "95", "A24", "A37", "A38", "A39", "A36", "A23", "A10", "A35", "A7",
             "A10G", "2008.09777", "2101.08134", "1902.09635", "1905.04970", "2103.03098", "1904.06979", "2008.03064",
             "2210.10760", "27", "24", "336", "62bf1346", "1b06d72c", "42", "PatchTST/42", "2019", "2020", "2021", "2022", "0.0", "0.1", "0.2",
             "0.3", "12", "8", "32", "6", "2025", "2026", "2027", "2028", "2029"}


def numbers_in(obj, acc):
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        acc.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            try:
                acc.append(float(k))
            except ValueError:
                pass
            numbers_in(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            numbers_in(v, acc)


def formatted_set(paths):
    acc = []
    for p in paths:
        numbers_in(json.loads(p.read_text()), acc)
    out = set()
    for x in acc:
        for f in FORMATS:
            try:
                out.add(f.format(x))
            except (ValueError, TypeError):
                pass
        if isinstance(x, float):
            out.add(f"{abs(x):.4f}"); out.add(f"{abs(x):.3f}"); out.add(f"{abs(x):.2f}")
            out.add(f"{100 * x:.0f}")
    return out


TOKEN = re.compile(r"(?<![A-Za-z0-9_./])[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:%)?")
results = {}
for name, lns in sections.items():
    key = "A24a4" if name.startswith("A24a4") else name
    allowed = formatted_set(files[key])
    if key == "A24a4":
        allowed |= formatted_set(E5_FILES)
        for p in files["A24a4"]:
            d = json.loads(p.read_text())
            if d.get("reproduced") and "seen_seed_in_label_share" in d:
                allowed.add(str(sum(v["summary"]["seen_seed_in_label"] for v in d["methods"].values())))
                allowed.add(str(sum(v["summary"]["proposals_scored"] for v in d["methods"].values())))
        allowed.add(str(sum(len(json.loads(p.read_text())["methods"]) for p in E5_FILES if json.loads(p.read_text())["dataset"] == "ETTh1")))
    if key == "A37":
        # cap rates and seeds come from the ledger; the sentence prints "30-epoch cap", "100-epoch cap" etc.
        pass
    untraced = []
    for ln in lns:
        clean = re.sub(r"p\d+s\d+l\d+h\d+d\d+f\d+r\d+n\d+i", "", ln)  # config ids
        clean = re.sub(r"T=\d+|T\d+|_T\d+|s\d{4}|seed[- ]\d{4}|\d{4}-\d{2}-\d{2}|1e-\d+|E\d\w*|K4F|RQ\d\w*", "", clean)
        for tok in TOKEN.findall(clean):
            t = tok.lstrip("+")
            if tok in allowed or t in allowed or t in CONSTANTS or tok in CONSTANTS:
                continue
            untraced.append((tok, ln[:140]))
    results[name] = {"lines": len(lns), "untraced": untraced}

NEVER = {
    "A24a4": ["skill", "picks near-best proposals", "would work as a screener or reward", "significant",
              "range restriction explains the drop", "independent proposal sets"],
    "A37": ["the architecture contributes", "architecture does not matter", "the searched shape adds little", "fANOVA",
            "significant"],
    "A38": ["stable on test", "generalises", "robust", "confirmed", "consistently", "significant", "table_best", "PatchTST"],
    "A39": ["remaining gap is real", "significant"],
}
never_hits = {}
for name, lns in sections.items():
    key = "A24a4" if name.startswith("A24a4") else name
    text = "\n".join(lns)
    hits = []
    for phrase in NEVER[key]:
        for m in re.finditer(re.escape(phrase), text, flags=re.IGNORECASE):
            ctx = text[max(0, m.start() - 60): m.end() + 60].replace("\n", " ")
            hits.append((phrase, ctx))
    never_hits[name] = hits

# A37: "interaction" for ETTh1 without "plus seed noise"
a37_text = "\n".join(sections["A37"])
inter_lines = [ln for ln in sections["A37"] if "interaction" in ln and "seed noise" not in ln]

out = {"regenerated_identical_to_docs_REPORT_DRAFT": identical, "sections": results, "never_write_hits": never_hits,
       "a37_interaction_lines_without_seed_noise": inter_lines,
       "readability_status_lines": [ln[:300] for ln in lines if "Verifier re-score" in ln and ("E5_readability" in ln or "pending" in ln.lower())][:10]}
(HERE / "report_check.json").write_text(json.dumps(out, indent=1) + "\n")
(HERE / "report_sections.md").write_text("\n\n".join(f"### {k}\n" + "\n".join(v) for k, v in sections.items()) + "\n")
print("regenerated identical to docs/REPORT_DRAFT.md:", identical)
for k, v in results.items():
    print(f"{k}: {v['lines']} lines, {len(v['untraced'])} untraced number tokens")
    for tok, ln in v["untraced"][:15]:
        print(f"    {tok!r} in: {ln}")
for k, v in never_hits.items():
    print(f"{k}: never-write hits {len(v)}")
    for p, c in v:
        print(f"    [{p}] ...{c}...")
print("A37 'interaction' lines without 'seed noise':", len(inter_lines))
for ln in inter_lines:
    print("   ", ln[:200])
