# Item 3 of the RQ2-LCB re-score: regenerate the report with scripts/report.py to a scratch path (docs/ untouched),
# check that the RQ2-LCB section prints only values present in results/rq2lcb/summary.json and, without both
# markers, no RQ2-LCB sentence. results/final/ is never opened: test_section is pointed at an empty scratch folder.
# Usage: python check_report.py SCRATCH_DIR OUT_JSON
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import report  # noqa: E402

HEAD = "## RQ2 mechanism check on LCBench (not RQ2's answer)"
SENTENCE_MARKS = ("On LCBench's", "Search-chosen sets (", "Reading for ", report.RQ2LCB_END,
                  "tasks the referee's tau on search-chosen sets")


def section(text: str) -> str:
    if HEAD not in text:
        return ""
    s = text.split(HEAD, 1)[1]
    nxt = re.search(r"\n## ", s)
    return HEAD + (s[: nxt.start()] if nxt else s)


def leaves(o, out):
    if isinstance(o, dict):
        for v in o.values():
            leaves(v, out)
    elif isinstance(o, list):
        for v in o:
            leaves(v, out)
    elif isinstance(o, bool):
        pass
    elif isinstance(o, (int, float)):
        out.append(o)
    return out


def number_check(text: str, summary: dict) -> dict:
    vals = leaves(summary, [])
    ks = {}
    for k in summary["k"].values():
        ks[k] = ks.get(k, 0) + 1
    derived = [float(x) for x in ks.values()] + [float(x) for x in ks]  # "k = 3 on 35"
    strings = set()
    for v in vals + derived:
        for d in range(0, 7):
            strings.add(f"{v:.{d}f}")
            strings.add(f"{v:+.{d}f}")
        strings.add(f"{v:.4g}")
    # constants of the static text (A41's registration: design numbers, not results)
    constants = {"1e-9", "0.05", "97.5", "95", "100", "200", "300", "2,000", "0", "9", "1", "2", "41"}
    tokens = re.findall(r"(?<![\w.])([+-]?\d[\d,]*(?:\.\d+)?(?:e[+-]?\d+)?)", text)
    unmatched = []
    n_value = 0
    for t in tokens:
        tt = t.rstrip(",")
        if tt in strings:
            n_value += 1
            continue
        if tt in constants or tt.lstrip("+") in constants:
            continue
        unmatched.append(tt)
    return {"n_tokens": len(tokens), "n_matched_to_summary": n_value, "unmatched": unmatched}


def main(scratch, out_json):
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    empty_final = scratch / "empty_final"
    empty_final.mkdir(exist_ok=True)
    orig_test = report.test_section
    report.test_section = lambda final_dir=None, prereg_id="final_v1": orig_test(empty_final, prereg_id)
    report.OUT = scratch / "REPORT_DRAFT.md"
    marker_dir = ROOT / "results" / "verify" / "RQ2LCB"
    markers_now = {m: (marker_dir / m).exists() for m in ("rq2lcb_verified", "critic_accept")}
    report.main()
    full = report.OUT.read_text()
    sec = section(full)
    (scratch / "rq2lcb_section_regenerated.md").write_text(sec)
    summary = json.loads((ROOT / "results" / "rq2lcb" / "summary.json").read_text())
    res = {"markers_present_when_regenerated": markers_now, "section_found": bool(sec)}
    res["sentences_in_regenerated_section"] = [m for m in SENTENCE_MARKS if m in sec]
    res["withheld_note_present"] = "Sentences withheld until the verifier's re-score" in sec
    res["numbers_regenerated_section"] = number_check(sec, summary)
    # the same section under each marker state, in temporary verify dirs (nothing written in the repository)
    states = {}
    for name, files in (("none", []), ("verifier_only", ["rq2lcb_verified"]), ("critic_only", ["critic_accept"]),
                        ("both", ["rq2lcb_verified", "critic_accept"])):
        vd = scratch / f"verify_{name}"
        (vd / "RQ2LCB").mkdir(parents=True, exist_ok=True)
        for f in ("rq2lcb_verified", "critic_accept"):
            p = vd / "RQ2LCB" / f
            if f in files:
                p.write_text("x\n")
            elif p.exists():
                p.unlink()
        text = "\n".join(report.rq2lcb_section(verify_dir=vd))
        (scratch / f"rq2lcb_section_{name}.md").write_text(text)
        states[name] = {"sentences": [m for m in SENTENCE_MARKS if m in text],
                        "withheld_note": "Sentences withheld until the verifier's re-score" in text,
                        "numbers": number_check(text, summary)}
        if name == "both":
            lines = [ln for ln in text.splitlines() if ln.startswith(("On LCBench's", "Search-chosen", "On ", "Reading"))]
            states[name]["sentence_lines"] = lines
            states[name]["every_sentence_has_caveat_and_end"] = all(
                "registered after LCBench summary values were seen" in ln and ln.endswith(report.RQ2LCB_END)
                for ln in lines)
            states[name]["reading_lines"] = [ln for ln in lines if ln.startswith("Reading for")]
    res["marker_states"] = states
    # field-level: the section rendered from a copy of summary.json whose result fields are replaced by the
    # verifier's own independent values (compare.py's verifier_summary) must print the same text
    cmp_path = Path(out_json).parent / "compare_report.json"
    if cmp_path.exists():
        mine = json.loads(cmp_path.read_text()).get("verifier_summary")
        if mine:
            import copy
            alt = copy.deepcopy(summary)
            for name, t in mine["tests"].items():
                alt["tests"][name]["hl95"].update(t["hl95"])
                alt["tests"][name]["wilcoxon"].update({k: t["wilcoxon"][k] for k in ("p", "t_plus", "n_zero")})
                alt["tests"][name]["bootstrap_mean"].update(t["bootstrap_mean"])
                alt["tests"][name].update({k: t[k] for k in ("p_holm", "reject", "direction", "n_tasks")})
            for m in mine["non_inferiority"]:
                alt["non_inferiority"][m]["hl"].update(mine["non_inferiority"][m]["hl"])
                alt["non_inferiority"][m]["shown"] = mine["non_inferiority"][m]["shown"]
                alt["spread"][m].update({k: mine["spread"][m][k] for k in
                                         ("median_label_sd_ratio", "ratio_interval", "word", "n_tasks")})
                alt["readings"][m].update({k: mine["readings"][m][k] for k in
                                           ("selected", "holding", "epoch_k_matched_interval_below_zero")})
                for metric, e in mine["descriptive"][m].items():
                    alt["descriptive"][m][metric] = e
            alt["power_planning"].update(mine["power_planning"])
            alt_path = scratch / "summary_with_verifier_values.json"
            alt_path.write_text(json.dumps(alt))
            vd = scratch / "verify_both"
            dev_text = "\n".join(report.rq2lcb_section(verify_dir=vd))
            my_text = "\n".join(report.rq2lcb_section(path=alt_path, verify_dir=vd))
            res["section_text_identical_with_verifier_values"] = dev_text == my_text
    # differences between the regenerated report and docs/REPORT_DRAFT.md, by section heading only
    docs = (ROOT / "docs" / "REPORT_DRAFT.md").read_text()

    def by_heading(t):
        parts = re.split(r"\n(?=## )", t)
        return {p.splitlines()[0]: p for p in parts}

    a, b = by_heading(docs), by_heading(full)
    res["sections_differing_from_docs"] = sorted(h for h in set(a) | set(b) if a.get(h) != b.get(h))
    Path(out_json).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "marker_states"}, indent=1))
    for k, v in states.items():
        print(k, {kk: vv for kk, vv in v.items() if kk not in ("sentence_lines", "reading_lines")})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
