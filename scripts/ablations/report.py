"""Write docs/ablations.md from results/ablations/*.json. Every number comes from a results file.

    .venv/bin/python scripts/ablations/report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BUDGETS, OUT, ROOT, SETTINGS, setting  # noqa: E402

TARGET = ROOT / "docs" / "ablations.md"
MISSING = "Not run."

# Added 26 Nov, after every result was seen (area-chair review B1 to B22, results review R1, R2, R6, R7, R13 to R15):
# wording, scope and descriptive tables only; every number still comes from a results file.
WELCH = "Welch t 95%, unadjusted"
NO_CLAIM = "in-sample, no claim"
SCOPE = ("These numbers describe the replay table (every lookup returns a recorded training run), not live training: "
         "E3b's K7 check of the table against live training failed on ILI, so they hold for the table only.")
SCOPE_SHORT = "Replay table only (E3b's K7 failed on ILI; see the header)."
RULE6 = ("These are secondary tests, not claims under CLAUDE.md rule 6: the intervals are Welch t and the p values unpaired "
         "permutation p, with no paired block-bootstrap interval, and no gate applies (G4 covers E3 and E4 only).")
TRANSFER_SCOPE = ("The GRPO evidence is transfer between two tables (ETTh1 to ILI); within-table GRPO was dropped (docs/PLAN.md A12, A18). "
                  "The CPU baselines search ILI directly, so they have a different information set; only the E4 portfolio and warm-started TPE "
                  "are the registered transfer controls.")


def load(name: str) -> dict | None:
    path = OUT / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


# AB6 (docs/prereg_ablations.md, 27 Nov): results/ablations/LLM-registered.json, written once by scripts/ablations/llm_registered.py
# under Diya's AB4 (2ab2996), is the result of record for the registered AB-P and AB-G families; its three-way comparison against
# the re-scores is results/ablations/LLM-registered_comparison.json. Wording and provenance only (critic, docs/verdicts/AB6.md B1):
# the values quoted in the RTX section still come from LLM-rtx.json, and record_mismatches says whether they equal the record's.
RECORD_PATH = "results/ablations/LLM-registered.json"
COMPARISON_PATH = "results/ablations/LLM-registered_comparison.json"
RECORD_TESTS = {("AB-P", "anon vs ref_local"): "anon vs ref", ("AB-P", "repair vs ref_local"): "repair vs ref", ("AB-P", "scale trend"): "scale trend",
                ("AB-G", "KL trend"): "KL trend", ("AB-G", "steps trend"): "step trend"}
COMPARISON_SOURCES = {"llm_rtx": "LLM-rtx.json (this computation)", "verifier": "verify_rtx/ab4/recompute_ab4.json (the verifier's blind recomputation)",
                      "rtx_tests": "rtx/RTX_tests.json (Soumitra's rtx_tests.py)"}
MC_TOLERANCE = 0.005


def record_of() -> tuple[dict | None, dict | None]:
    """The result of record and its comparison file (AB6); (None, None) until LLM-registered.json is committed."""
    return load("LLM-registered"), load("LLM-registered_comparison")


def _differs(a, b, monte_carlo: bool, tol: float) -> bool:
    if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
        return abs(float(a) - float(b)) > (tol if monte_carlo else 1e-9)
    return a != b


def record_mismatches(g: dict, rec: dict, tol: float = MC_TOLERANCE) -> list[str]:
    """Fields of the registered values quoted here (LLM-rtx.json) that differ from the record's: exact statistics to 1e-9, Monte Carlo p within tol."""
    out = []
    fams = rec.get("families") or {}

    def check(label: str, mine: dict | None, theirs: dict | None, keys: tuple[str, ...], mc: tuple[str, ...] = ("p", "p_holm", "p_sign_flip")):
        if theirs is None:
            out.append(f"{label}: absent from the record")
            return
        for k in keys:
            if k in (mine or {}) and k not in theirs:
                out.append(f"{label} {k}: absent from the record")
            elif k in (mine or {}) and _differs(mine[k], theirs[k], k in mc, tol):
                out.append(f"{label} {k}: {mine[k]} here, {theirs[k]} in the record")

    for fam in ("AB-P", "AB-G"):
        for name, v in (g.get("families") or {}).get(fam, {}).get("tests", {}).items():
            rname = RECORD_TESTS.get((fam, name), name)
            check(f"{fam} {name}", v, fams.get(fam, {}).get("tests", {}).get(rname), ("diff", "low", "high", "rho", "n", "p", "p_holm", "reject"))
    pl = (g.get("families") or {}).get("AB-G", {}).get("exploratory_policy_level")
    if pl:
        sec = (fams.get("secondary_no_holm") or {}).get("step trend") or {}
        check("(i) trained vs untrained", pl.get("trained_vs_untrained"), sec.get("i_trained_vs_untrained"), ("diff", "low", "high", "n", "p"))
        check("(ii) per-policy rho", pl.get("dose"), sec.get("ii_per_policy_rho"), ("mean_rho", "p_sign_flip", "policies", "rhos"))
    return out


def comparison_text(cmp: dict | None) -> str:
    """The three-way comparison of the record against the re-scores, from LLM-registered_comparison.json."""
    if not cmp:
        return f"No {COMPARISON_PATH} is committed, so the record is not compared here with the re-scores."
    rows = cmp.get("rows") or []
    sources = sorted({r["source"] for r in rows if r.get("source")}, key=lambda s: list(COMPARISON_SOURCES).index(s) if s in COMPARISON_SOURCES else 9)
    counts = {s: sum(1 for r in rows if r.get("source") == s and "status" not in r) for s in sources}
    against = ", ".join(f"{COMPARISON_SOURCES.get(s, s)}, {counts[s]} fields" for s in sources)
    absent = [f"{r['test']} ({r['source']}: {r['status']})" for r in rows if "status" in r]
    n_dis = len(cmp.get("disagreements") or [])
    return (f"Three-way comparison ({COMPARISON_PATH}): {cmp.get('fields_compared', sum(counts.values()))} fields of the record against {against}; "
            f"{n_dis} disagreement{'' if n_dis == 1 else 's'} (exact fields to all stored digits, Monte Carlo p within {cmp.get('p_tolerance_monte_carlo', MC_TOLERANCE)})"
            + (f"; not computed by a re-score, so not compared: {', '.join(absent)}" if absent else "") + ".")


def record_text(g: dict, rec: dict, cmp: dict | None) -> str:
    """The result of record (AB6): what it is, when it was written, and whether the values quoted here equal it."""
    prov = rec.get("provenance") or {}
    n_arms, incomplete = len(rec.get("arms") or {}), rec.get("incomplete_arms") or []
    mism = record_mismatches(g, rec, float((cmp or {}).get("p_tolerance_monte_carlo", MC_TOLERANCE)))
    agree = (f"The registered AB-P and AB-G values quoted in this section are the record's: every statistic of the five registered tests and of analyses (i) and (ii) "
             f"equals the record to all stored digits (Monte Carlo p within {MC_TOLERANCE})." if not mism else
             f"The registered values quoted in this section differ from the record in {len(mism)} field{'' if len(mism) == 1 else 's'}: " + "; ".join(mism)
             + ". Where they differ the record stands and the difference is a finding to report, not to edit.")
    return (f"Result of record: {RECORD_PATH}, written once by scripts/ablations/llm_registered.py, the computation of record named by Diya's AB4 (2ab2996), "
            f"after AB6 (docs/prereg_ablations.md, 27 Nov) made the two AB4 registrations one for the four AB4 arms (run-time rules from Soumitra's 15db163, "
            f"analysis from Diya's 2ab2996). Written at commit {str(prov.get('git_hash', '?'))[:7]}, {et(rec.get('computed_at_utc'))}"
            f"{', in final mode' if rec.get('final_mode') else ', not in final mode'}, {n_arms - len(incomplete)} of {n_arms} arms complete"
            + (f" (incomplete: {', '.join(incomplete)})" if incomplete else "") + f". {agree} {comparison_text(cmp)}")


def ci(e: dict, digits: int = 2) -> str:
    return f"{e['mean']:.{digits}f} [{e['low']:.{digits}f}, {e['high']:.{digits}f}]"


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows] + [""]


def family(tests: dict, size: int, missing: str = "registered test(s) not run") -> list[str]:
    rows = [[name, f"{t['n'][0]} / {t['n'][1]}", f"{t['diff']:+.3f} [{t['low']:+.3f}, {t['high']:+.3f}]", f"{t['p']:.4f}",
             f"{t['p_holm']:.4f}", "yes" if t["reject"] else "no", f"{t['detectable_80']:.2f}"] for name, t in tests.items()]
    n_missing = size - len(tests)
    if n_missing:
        rows.append([f"{n_missing} {missing}", "", "", "", "", "no (counted)", ""])
    return table(["test", "seeds", f"difference (SD units; {WELCH})", "p", "p, Holm", "rejected", "detectable at 80%"], rows)


def provenance_line(data: dict) -> str:
    p = data["provenance"]
    return f"Source: {p['script']} at {p['git_hash'][:12]} (script sha256 {p['script_sha256'][:12]})."


def controller() -> list[str]:
    d = load("AB-C")
    lines = ["## AB-C: factorized-controller ablations (tested, CPU)", ""]
    if not d:
        return lines + [MISSING, ""]
    lines += [f"League rivals, {d['seeds']} search seeds per arm; held-out AUC regret on ILI in pooled seed-SD units; lower is better. {SCOPE_SHORT} "
              + provenance_line(d), ""]
    for dataset, _ in SETTINGS:
        t = d["tables"][setting(dataset)]
        lines += [f"{dataset}{'' if t['registered'] else f' ({NO_CLAIM}; descriptive, one seed per config)'}:", ""]
        lines += table(["arm", "AUC (t 95%)", "AUC, raw validation MSE (t 95%)", *(f"@{b}" for b in BUDGETS)],
                       [[a, ci(v["auc"]), ci(v["auc_raw_mse"], 5), *(ci(v[str(b)]) for b in BUDGETS)] for a, v in sorted(t["summary"].items(), key=lambda kv: kv[1]["auc"]["mean"])])
        if "tests" in t:
            lines += family(t["tests"], 3)
    return lines


def external() -> list[str]:
    d = load("AB-X")
    lines = ["## AB-X: external HPO baselines (tested, CPU)", ""]
    if not d:
        return lines + [MISSING, ""]
    v = d["run"]["versions"]
    lines += [f"SMAC3 {v.get('smac')}, DEHB {v.get('dehb')}, ConfigSpace {v.get('ConfigSpace')} through the E3 oracle; 30 seeds; "
              f"tested on ILI against E3's random search. {SCOPE_SHORT} " + provenance_line(d), ""]
    for dataset, _ in SETTINGS:
        t = d["tables"][setting(dataset)]
        lines += [f"{dataset}{'' if t['registered'] else f' ({NO_CLAIM}; descriptive)'}:", ""]
        lines += table(["method", "AUC (t 95%)", "AUC, raw validation MSE (t 95%)", *(f"@{b}" for b in BUDGETS)],
                       [[a, ci(x["auc"]), ci(x["auc_raw_mse"], 5), *(ci(x[str(b)]) for b in BUDGETS)] for a, x in sorted(t["summary"].items(), key=lambda kv: kv[1]["auc"]["mean"])])
        if "tests" in t:
            lines += family(t["tests"], 3)
        rates = t["repair_rate"]
        lines += ["Share of proposals replaced by the repair rule: " + ", ".join(f"{m} {v:.0%}" if v is not None else f"{m} none (always feasible)" for m, v in rates.items()) + ".", ""]
        if t.get("exploratory"):
            lines += ["Exploratory (AB3 addendum 2): DEHB with the evaluated config's vector stored in its population, against random: "
                      + "; ".join(f"{k} {v['diff']:+.3f} [{v['low']:+.3f}, {v['high']:+.3f}], p {v['p']:.3f}" for k, v in t["exploratory"].items()) + ".", ""]
    lines += ["Choices a SMAC or DEHB user would question: SMAC starts from 10 random configs (its default is a Sobol design), refits after every trial (default 8), and maximises EI "
              "over all unevaluated configs; every field is an unordered categorical (the numeric fields are ordinal); SMAC sees a deterministic objective, the one seed value the search run draws, "
              "which is the same noise E3's methods see. Hyperband and DEHB screen at one epoch, whose ranking agrees with the final value only weakly (E2: tau at k = 1 is in AB-R). "
              "SMAC and Hyperband never repair; DEHB does.", ""]
    return lines


# AB7 addendum 1 (28 Nov, after the critic's review of AB7 and after AB7-arms.json was computed): wording, scope and an exploratory paired column only;
# no registered test, comparison or value changes. AB7-arms.json's "summary" block scores the arms E3's way (common.summarise leaves out only the
# drawn seed), which for the reseed arm counts the second seed a run saw; nothing in this section reads that block.
def ab7_comparison(name: str) -> tuple[str, str, str]:
    """(arm, reference, per-seed key in AB7-arms.json) of a test label such as 'reseed vs random pick @100' or 'prior_tpe vs tpe AUC'."""
    arm, rest = name.split(" vs ", 1)
    ref, endpoint = rest.split(" ", 1)
    return arm, ref, "auc_by_seed" if endpoint == "AUC" else f"pick_{endpoint.rsplit('@', 1)[1]}_by_seed"


def paired_t(a: list[float], b: list[float]) -> dict | None:
    """Exploratory: mean of the per-seed differences a - b with a t 95% interval, and the per-seed correlation; None unless both have one value per seed (n >= 3)."""
    import math

    import numpy as np
    from scipy.stats import t as student_t

    if len(a) != len(b) or len(a) < 3:
        return None
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    diff = x - y
    mean, half = float(diff.mean()), float(student_t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / math.sqrt(len(diff)))
    r = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")
    return {"mean": mean, "low": mean - half, "high": mean + half, "r": r, "n": len(diff)}


def ab7_run_seeds(path: Path) -> dict[str, list[int]] | None:
    """Sorted seeds per arm in AB7's run records (results/ablations/AB7-arms/<setting>.jsonl); None when the file is absent."""
    if not path.is_file():
        return None
    seeds: dict[str, list[int]] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            seeds.setdefault(r["method"], []).append(int(r["seed"]))
    return {m: sorted(s) for m, s in seeds.items()}


def seeds_align(d: dict, seeds: dict[str, list[int]] | None) -> bool:
    """True when the run records hold every arm of the file, each with the same distinct seeds, one per entry of its seed-sorted *_by_seed lists."""
    if not seeds or set(seeds) != set(d["arms"]):
        return False
    first = next(iter(seeds.values()))
    return (len(set(first)) == len(first) and all(s == first for s in seeds.values())
            and all(len(v) == len(first) for x in d["arms"].values() for k, v in x.items() if k.endswith("_by_seed")))


def prior_revin(prior: dict) -> dict | None:
    """The S3 prior's source lookups (the charges column of prior['file'], method prior['method'], one count per charged config) and how many have RevIN off;
    None when the file is absent or differs from the one AB7-arms.json records (sha256 or number of lookups)."""
    import hashlib

    from llm_tests import revin_off

    path = ROOT / str(prior.get("file", ""))
    if not prior.get("file") or not path.is_file():
        return None
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != prior.get("sha256"):
        return None
    runs = [json.loads(line) for line in data.decode().splitlines() if line.strip()]
    cids = [c[0] for r in runs if r["method"] == prior.get("method") for c in r["charges"]]
    if not cids or len(cids) != prior.get("configs_counted", 0) + prior.get("configs_outside_space", 0):
        return None
    off = sum(revin_off(c) for c in cids)
    return {"lookups": len(cids), "off": off, "share": off / len(cids)}


def picks_analysis(setting_name: str) -> dict | None:
    path = ROOT / "results" / "picks" / f"{setting_name}_analysis.json"
    return json.loads(path.read_text()) if path.is_file() else None


def portfolio_losses() -> str:
    """The cross-table portfolio pick rows Holm-rejected as worse than random (results/picks/*_analysis.json), as a parenthesis; empty without the files."""
    rows = []
    for name in ("ILI_T24", "ETTh1_T336"):
        a = picks_analysis(name)
        for key, v in ((a or {}).get("vs_random") or {}).items():
            method, _, b = key.partition(" vs random @")
            if method.startswith("portfolio"):
                means = a["methods"]
                rows.append(bool(v.get("significant_after_holm")) and means[method][b]["mean"] > means["random"][b]["mean"])
    return (f" (Holm-rejected as worse than random on {sum(rows)} of their {len(rows)} fresh-seed pick rows, results/picks/*_analysis.json)" if rows else "")


def ab7_definition(arm: str, d: dict) -> str:
    """The file's definition of an arm, except S3a's: 'untrained Qwen's ETTh1 field marginals' misdescribes a prior counted from the lookups of
    prompted searches that had ETTh1's feedback in context (critic's AB7 review, item 3a)."""
    if arm == "prior_random":
        pr = d["prior"]
        return (f"S3a: random with weights prior^(beta/n), beta {d['parameters']['beta']:g}; prior = field marginals of the lookups that "
                f"{pr.get('runs', 'the')} prompted-Qwen searches ({pr['method']}) made on ETTh1 (see below)")
    return d["definitions"].get(arm, "")


def ab7_reading(name: str, t: dict) -> str:
    """The amendment's reading rule for one registered test: a rejection as a secondary, post hoc finding about the replay table, a null with its detectable difference."""
    arm, ref, key = ab7_comparison(name)
    what = "ILI held-out AUC" if key == "auc_by_seed" else f"the pick at budget {key.split('_')[1]}"
    interval = f"{t['diff']:+.2f} SD [{t['low']:+.2f}, {t['high']:+.2f}]"
    if t.get("reject"):
        return (f"{arm} is {'worse' if t['diff'] > 0 else 'better'} than {ref} on {what} by {interval} (Holm p {pfmt(t['p_holm'])}, rejected): "
                "a secondary, post hoc finding about the replay table.")
    gain, loss = max(0.0, -t["low"]), max(0.0, t["high"])
    if gain >= 0.05 and loss >= 0.05:
        left = f"a gain of up to about {gain:.1f} SD and a loss of up to about {loss:.1f} SD open"
    elif loss >= 0.05:
        left = f"a loss of up to about {loss:.1f} SD open (and a gain of at most {gain:.2f} SD)"
    else:
        left = f"a gain of up to about {gain:.1f} SD open (and a loss of at most {loss:.2f} SD)"
    return (f"{arm} does not detectably change {what} against {ref} ({interval}; detectable {t['detectable_80']:.2f}; Holm p {pfmt(t['p_holm'])}, not rejected), "
            f"which leaves {left}.")


def prior_paragraph(d: dict, src: dict | None, rv: dict) -> str:
    """Critic's AB7 review, item 3a: what the S3 prior counts and its RevIN-off share, beside random's and prompted Qwen's ILI shares (LLM.json)."""
    pr = d["prior"]
    committed = rv.get("committed_ILI") or {}
    random_ili, qwen_ili = ((committed.get(k) or {}).get("share_off") for k in ("random (E3)", "qwen_prompted (E3)"))
    text = (f"What the S3 prior is. It counts the lookups (the charges column, one count per charged config) of the {pr.get('runs', 'committed')} prompted-Qwen "
            f"searches ({pr['method']}) on ETTh1 in E3, and those searches had ETTh1's feedback in their context: the prior is what they looked up on ETTh1 "
            "while searching it, not the untrained model's knowledge alone.")
    if not src:
        return text + " Its RevIN-off share is not shown: the prior file is absent or differs from the one AB7-arms.json records."
    text += (f" {src['off']:,} of those {src['lookups']:,} lookups ({src['share']:.0%}) have RevIN off (the instance_norm field; llm_tests.revin_off on the "
             "config ids)")
    if random_ili is not None and qwen_ili is not None:
        text += (f", against {random_ili:.0%} of random search's lookups on ILI (uniform over the feasible set) and {qwen_ili:.0%} of prompted Qwen's own lookups "
                 "on ILI (LLM.json; failure-case section)")
    return text + "."


def prior_reading(d: dict, src: dict | None, rv: dict) -> list[str]:
    """Critic's AB7 review, item 3a: the scoped reading of a prior arm rejected as worse (post hoc); nothing when no prior arm is rejected as worse."""
    out = []
    best = rv.get("best_regret_by_revin") or {}
    for name, t in d["tests"]["registered"].items():
        arm, ref, _ = ab7_comparison(name)
        if not (arm.startswith("prior_") and t.get("reject") and t["diff"] > 0):
            continue
        text = f"Scope of the {name} rejection (post hoc reading): it is held-out AUC on the replay table"
        fresh = picks_analysis("ILI_T24")
        if ref == "tpe" and fresh:
            tpe = {int(k.rsplit("@", 1)[1]): v for k, v in fresh["vs_random"].items() if k.startswith("tpe vs random @")}
            sig = sorted(b for b, v in tpe.items() if v.get("significant_after_holm"))
            text += ", against a TPE whose in-table advantage over random is " + (
                f"not reproduced on the fresh-seed picks (tpe vs random significant after Holm at none of budgets {', '.join(map(str, sorted(tpe)))}; "
                "results/picks/ILI_T24_analysis.json)" if not sig else f"reproduced on the fresh-seed picks only at budget(s) {', '.join(map(str, sig))}")
        etth1, ili = best.get("ETTh1_T336") or {}, best.get("ILI_T24") or {}
        winner = "off" if etth1.get("revin_off") == 0 else "on"
        if src and etth1 and ili and (src["share"] > 0.5) == (winner == "off"):  # the prior's majority setting is ETTh1's winning one
            text += (f". The prior carries ETTh1's winning preference ({src['share']:.0%} of its lookups RevIN off; ETTh1's best config has RevIN {winner}, "
                     f"while ILI's best RevIN-off config has regret {ili['revin_off']:.2f} SD), so the loss reads as negative transfer of that preference, "
                     f"like the cross-table portfolios{portfolio_losses()} and the RevIN collapse of the GRPO "
                     "arms (failure-case section), not as a harm of the language model's knowledge")
        text += (f". It also shows that a piBO-style prior decaying at beta = N/10 ({d['parameters']['beta']:g}) did not wash out against {ref} within "
                 f"N = {BUDGETS[-1]} configs. No arm isolates the cause.")
        out += [text, ""]
    return out


def ab7_paired(d: dict, paired_ok: bool) -> dict[str, dict]:
    """Exploratory paired differences of every registered and control test, by test label; empty unless the seeds align."""
    if not paired_ok:
        return {}
    out = {}
    for group in ("registered", "controls"):
        for name in d["tests"][group]:
            arm, ref, key = ab7_comparison(name)
            pt = paired_t(d["arms"].get(arm, {}).get(key, []), d["arms"].get(ref, {}).get(key, []))
            if pt:
                out[name] = pt
    return out


def ab7_test_rows(tests: dict, paired: dict[str, dict], registered: bool) -> list[list[str]]:
    rows = []
    for name, t in tests.items():
        pt = paired.get(name)
        row = [name, f"{t['n'][0]} / {t['n'][1]}", f"{t['diff']:+.3f} [{t['low']:+.3f}, {t['high']:+.3f}]", f"{t['p']:.4f}"]
        if registered:
            row += [f"{t['p_holm']:.4f}", "yes" if t["reject"] else "no"]
        row += [f"{t['detectable_80']:.2f}", f"{pt['mean']:+.3f} [{pt['low']:+.3f}, {pt['high']:+.3f}]" if pt else "-", f"{pt['r']:+.2f}" if pt else "-"]
        rows.append(row)
    return rows


def ab7_section() -> list[str]:
    """AB7 part 2 (S2, S3, S4): the CPU replay arms of results/ablations/AB7-arms.json, when present. Reads 'arms', 'tests', 'prior' and 'parameters', never 'summary'."""
    d = load("AB7-arms")
    lines = ["## AB7, part 2 (S2, S3, S4): CPU replay arms on ILI (secondary)", ""]
    if not d:
        return lines + ["Not computed.", ""]
    p, pr = d["parameters"], d["prior"]
    src = prior_revin(pr)
    rv = ((load("LLM") or {}).get("mps") or {}).get("revin") or {}
    lines += [f"Secondary arms added on 28 Nov after the main results were seen; none is an RQ1 claim. Same table, oracle, budget ({d['budget_epochs']} epochs) and "
              f"{d['seeds']} seeds as E3; random and TPE re-run here as the references. AUC and the pick at budget {BUDGETS[-1]} are scored on the table seeds a run never "
              f"saw (the third seed after a reseed). Prior for S3 (below): the field marginals of the {pr['configs_counted']} lookups that {pr.get('runs', 'the')} prompted-Qwen "
              f"searches ({pr['method']}) made on ETTh1, from {pr['file']} (sha256 {pr['sha256'][:12]}), beta {p['beta']:g}. First config for S4: {p['first_config']}. "
              f"{SCOPE_SHORT} " + provenance_line(d), ""]
    lines += table(["arm", "definition", "AUC (t 95%)", f"pick @{BUDGETS[-1]} (t 95%)", "second seeds bought"],
                   [[a, ab7_definition(a, d), ci(x["auc"]), ci(x["pick_100"]), f"{x['reseeds']['mean']:.1f}"]
                    for a, x in sorted(d["arms"].items(), key=lambda kv: kv[1]["auc"]["mean"])])
    lines += [prior_paragraph(d, src, rv), ""]
    run_file = f"results/ablations/AB7-arms/{d.get('dataset', 'ILI_T24')}.jsonl"
    seeds = ab7_run_seeds(ROOT / run_file)
    paired_ok = seeds_align(d, seeds)
    paired = ab7_paired(d, paired_ok)
    paired_head = ["paired difference (t 95%; post hoc, exploratory)", "per-seed r"]
    lines += [f"Registered comparisons (Holm over {d['holm_family']}):", ""]
    lines += table(["test", "seeds", f"difference (SD units; {WELCH})", "p", "p, Holm", "rejected", "detectable at 80%", *paired_head],
                   ab7_test_rows(d["tests"]["registered"], paired, True))
    lines += ["Controls (S4), unadjusted:", ""]
    lines += table(["control", "seeds", f"difference (SD units; {WELCH})", "p", "detectable at 80%", *paired_head],
                   ab7_test_rows(d["tests"]["controls"], paired, False))
    lines += ["Reading (the amendment's rule: a rejection is a secondary, post hoc finding about the replay table, and a null is reported with its detectable "
              "difference; Welch t 95%, unadjusted, with the Holm decision of the family):", ""] + \
        [f"* {ab7_reading(name, t)}" for name, t in d["tests"]["registered"].items()] + [""]
    lines += prior_reading(d, src, rv)
    first = next(iter(seeds.values())) if paired_ok else []
    excluding = [f"{name} {pt['mean']:+.3f} [{pt['low']:+.3f}, {pt['high']:+.3f}]" for name, pt in paired.items() if pt["low"] > 0 or pt["high"] < 0]
    lines += ["Unpaired by registration, conservative under shared random numbers: common.compare treats two arms as independent samples (seed-level permutation p, "
              "Welch interval), but every arm runs the same search seeds through the same oracle, so per-seed values are correlated (the r column). "
              + (f"The paired column (post hoc, exploratory, not registered, no Holm) is the mean of the per-seed differences with a t 95% interval over the "
                 f"{len(first)} seeds, from the seed-sorted auc_by_seed and pick_100_by_seed lists of AB7-arms.json; the run records "
                 f"({run_file}) hold the same seeds, {first[0]} to {first[-1]}, for every arm. It changes no decision. "
                 + (f"Paired intervals that exclude zero: {'; '.join(excluding)}." if excluding else "No paired interval excludes zero.")
                 if paired_ok else "The paired column is not shown: the run records do not confirm that every arm holds the same seeds."), ""]
    r = d["arms"].get("reseed")
    if r:
        spent = r["reseeds"]["mean"] * p["reseed_epochs"]
        lines += [f"Reseed caveats. Its AUC is diluted: the arm is random search, with the same permutation and incumbents, until its first {p['k_reseed']} configs "
                  "are evaluated (amendment AB7 part 2), so over the early budgets its AUC equals random's and the AUC difference is pulled toward zero. Its pick is "
                  "scored on one held-out table seed (the third), random's on two, so its pick values are noisier and the pick test less sensitive. Its "
                  f"{r['reseeds']['mean']:.1f} second seeds per run on average cost {spent:.0f} epochs, {spent / d['budget_epochs']:.0%} of the "
                  f"{d['budget_epochs']}-epoch budget, spent on reseeds instead of new configs.", ""]
    lines += ["AB7-arms.json also holds a 'summary' block that scores every arm E3's way (common.summarise leaves out only the drawn seed), which for the reseed "
              "arm counts the second seed a run saw; this report never reads that block, and every value in this section comes from the file's 'arms', 'tests', "
              "'prior' and 'parameters'.", ""]
    if d.get("e3_check"):
        lines += ["Reference check against E3's committed runs (same methods and seeds, largest AUC difference): "
                  + "; ".join(f"{m} {v['max_abs_auc_difference']:.2e} over {v['seeds_shared']} seeds" if v["max_abs_auc_difference"] is not None else f"{m} no shared seeds"
                              for m, v in d["e3_check"].items()) + ".", ""]
    return lines


def noise_free() -> list[str]:
    d = load("AB-Q")
    lines = ["## AB-Q: noise-free lookups (descriptive, CPU)", ""]
    if not d:
        return lines + [MISSING, ""]
    p = d["plateau"]
    lines += [f"Every lookup returns the 3-seed mean, and regret is scored on the same means. {p['within_1sd']} of {p['configs']} configs lie "
              f"within one seed SD of the best mean and {p['within_2sd']} within two. The last two columns are the share of seed pairs in "
              f"which the method beats random search: with seed noise (E3, held out) and without it. {SCOPE_SHORT} " + provenance_line(d), ""]
    rows = []
    for m, v in sorted(d["noise_free"].items(), key=lambda kv: kv[1]["auc"]["mean"]):
        s = d["separation"].get(m)
        rows.append([m, ci(v["auc"]), f"{d['e3_noisy_heldout_auc'][m]['mean']:.2f}", *(f"{v[str(b)]['mean']:.2f}" for b in BUDGETS),
                     f"{s['e3_prob_better_than_random']:.2f}" if s else "0.50 (itself)", f"{s['noise_free_prob_better_than_random']:.2f}" if s else "0.50 (itself)"])
    lines += table(["method", "noise-free AUC", "E3 AUC, noisy", *(f"noise-free @{b}" for b in BUDGETS), "P(beats random), noisy", "P(beats random), noise-free"], rows)
    lines += ["The noise-free table is searched and scored on the same 3-seed means, so a method that fits the remaining noise of those "
              "means is rewarded for it; a gap here is not evidence of a gap on fresh seeds (the pick reseeds are). "
              f"Left out: {d['left_out']}.", ""]
    h = d["holdout"]
    lines += ["Hold-out check (exploratory, AB3 addendum): lookups are the mean of two seeds and the search's incumbent is scored on the third, each seed held out in turn; "
              f"{h['unit']}. Held seeds {', '.join(str(x) for x in h['held_seeds'])}.", ""]
    lines += [f"Held-out AUC is measured from the best config at the held seed, so it is not comparable with the noise-free and E3 columns above.", ""]
    lines += table(["method", "held-out AUC", "difference from random", "t interval over the 3 hold-outs (2 df)", "difference per held seed", "in-sample difference of the same runs", "distinct configs in 30 final picks (per held seed)", "P(beats random), run level"],
                   [[m, ci(v["auc"]), f"{v['diff_vs_random']['mean']:+.2f} [{v['diff_vs_random']['low']:+.2f}, {v['diff_vs_random']['high']:+.2f}]" if m != "random" else "0 (itself)",
                     f"{v['diff_t_over_holdouts']['low']:+.2f} to {v['diff_t_over_holdouts']['high']:+.2f}" if m != "random" else "",
                     " / ".join(f"{x:+.2f}" for x in v["diff_by_held_seed"].values()) if m != "random" else "",
                     f"{v['in_sample_diff_vs_random']['mean']:+.2f}" if m != "random" else "0 (itself)",
                     " / ".join(str(x) for x in v["distinct_final_configs_of_30_runs"].values()),
                     f"{v['prob_better_than_random']:.2f}" if m != "random" else "0.50 (itself)"] for m, v in sorted(h["methods"].items(), key=lambda kv: kv[1]["auc"]["mean"])])
    lines += ["The hold-out scores one seed and cuts lookups to two, so its per-seed differences are noisy; its interval resamples search seeds only, while the runs share the same three seeds of every config.", ""]
    q = load("LLM")
    if q and q["mps"].get("AB-Q_prompted"):
        e = q["mps"]["AB-Q_prompted"]
        lines += [f"Prompted Qwen on the same noise-free table (Mac, exploratory, {e['n']} seeds): AUC {ci(e['auc'])}.", ""]
    return lines


def one_seed() -> list[str]:
    d = load("AB-N")
    lines = ["## AB-N: one seed per config (descriptive, CPU)", ""]
    if not d:
        return lines + [MISSING, ""]
    lines += ["The ILI table is cut to look like ETTh1's (variant etth1_like: ETTh1's observation-noise rule) or to seed 2021 only (variant strict: noise SD is the full ILI table's pooled SD), and every run is scored twice: as the cut "
              f"table would report it, and held out on the full 3-seed table. Optimism is held-out AUC minus reported AUC. {SCOPE_SHORT} " + provenance_line(d), ""]
    for name, v in d["variants"].items():
        r = v["method_ranking"]
        lines += [f"Variant {name}: {v['multi_seed_configs']} configs keep three seeds; noise SD {v['noise_sd']:.4f}; best value reported "
                  f"{v['best_reported']:.4f}, best 3-seed mean {v['best_full']:.4f}. Kendall tau between the method rankings: reported against held-out "
                  f"{r['reported_vs_heldout_kendall']:.2f}, reported against E3's 3-seed replay {r['reported_vs_e3_kendall']:.2f}, held-out against E3 "
                  f"{r['heldout_vs_e3_kendall']:.2f}.", ""]
        lines += [f"Exploratory split (AB3 addendum): the cut table's best value sits {v['reference_shift_sd']:+.2f} SD from the full table's best; optimism = the incumbents' value optimism minus that shift.", ""]
        lines += table(["method", "reported AUC", "held-out AUC", "optimism of regret", "optimism of the incumbent's value", "E3 AUC (3 seeds)"],
                       [[m, ci(x["reported_auc"]), ci(x["heldout_auc"]), ci(x["optimism_auc"]), ci(x["incumbent_value_optimism_auc"]), f"{d['e3_three_seed_auc'][m]['mean']:.2f}"]
                        for m, x in sorted(v["methods"].items(), key=lambda kv: kv[1]["reported_auc"]["mean"])])
    return lines


def referee() -> list[str]:
    d = load("AB-R")
    lines = ["## AB-R: referee variants (descriptive, CPU)", ""]
    if not d:
        return lines + [MISSING, ""]
    lines += [f"Kendall tau against the multi-seed mean on the 150 scored configs of E2, 95% bootstrap interval. {SCOPE_SHORT} " + provenance_line(d), ""]
    for dataset, _ in SETTINGS:
        t = d["tables"][setting(dataset)]
        e = t["e2_referee"]
        ceiling = t["one_seed_ceiling"]
        lines += [f"{dataset}{f' ({NO_CLAIM})' if dataset == 'ETTh1' else ''}: E2's referee (both feature sets, k = {e['k']}, 300 configs, boosted trees) {e['tau']:.2f} [{e['low']:.2f}, {e['high']:.2f}]. "
                  + (f"One full seed against the mean: {ceiling['tau']:.2f} [{ceiling['low']:.2f}, {ceiling['high']:.2f}]. " if ceiling else
                     f"Only {t['eval_configs_with_3_seeds']} scored configs have three seeds, so the target is mostly the seed-2021 value. ")
                  + "Plain epoch-k ranking: " + ", ".join(f"k = {k} {v['tau']:.2f}" for k, v in t["epoch_k_ranking"].items()) + ".", ""]
        best = {}
        for x in t["variants"]:
            best.setdefault((x["features"], x["size"]), []).append(x)
        rows = []
        for features in ("config", "curves", "both"):
            for size in (100, 300, 1000):
                cells = {}
                for x in best[(features, size)]:
                    cells.setdefault(x["model"], []).append(x)
                rows.append([features, str(size), *(" / ".join(f"{x['tau']:.2f}" for x in sorted(cells[m], key=lambda x: x["k"] or 0)) for m in ("gbt", "ridge", "forest"))])
        lines += table(["features", "training configs", "boosted trees, k = 1 / 2 / 3", "ridge, k = 1 / 2 / 3", "random forest, k = 1 / 2 / 3"], rows)
        ind = [x for x in t["variants"] if x["size"] == 300 and x["model"] == "gbt"]
        if ind[0].get("tau_independent_seeds"):
            lines += [f"Against the mean of the seeds the referee never saw (2022 and 2023, {t['independent_target_configs']} configs; exploratory), boosted trees at 300: "
                      + "; ".join(f"{x['features']}{'' if x['k'] is None else ' k=' + str(x['k'])} {x['tau_independent_seeds']['tau']:.2f}" for x in ind) + ".", ""]
    lines += ["Config-only rows have one value because they do not depend on k. Intervals of the 300-config boosted-trees variants:", ""]
    for dataset, _ in SETTINGS:
        t = d["tables"][setting(dataset)]
        rows = [[f"{x['features']}{'' if x['k'] is None else ', k=' + str(x['k'])}", f"{x['tau']:.2f} [{x['low']:.2f}, {x['high']:.2f}]",
                 f"{x['tau_vs_seed2021_final']:.2f}", f"{x['tau_independent_seeds']['tau']:.2f} [{x['tau_independent_seeds']['low']:.2f}, {x['tau_independent_seeds']['high']:.2f}]" if x.get("tau_independent_seeds") else "not computed"]
                for x in t["variants"] if x["size"] == 300 and x["model"] == "gbt"]
        lines += [f"{dataset}{f' ({NO_CLAIM})' if dataset == 'ETTh1' else ''}:", ""] + table(["boosted trees, 300 configs", "tau against the multi-seed mean", "tau against the seed-2021 value", "tau against seeds 2022 and 2023 (exploratory)"], rows)
    return lines


def learned() -> list[str]:
    d, n = load("AB-L"), load("AB-L-null")
    lines = ["## AB-L: did GRPO learn? (tested by Soumitra; calibration here is exploratory and post hoc)", ""]
    if not d:
        return lines + [MISSING, ""]
    for dataset in ("ETTh1", "ILI"):
        t = d["tests"][f"league slopes vs 0, {dataset} source"]
        h = d["holm"][f"league slopes vs 0, {dataset} source"]
        lines.append(f"* {dataset} source{f' ({NO_CLAIM}: the reward is the ETTh1 table the policies train on)' if dataset == 'ETTh1' else ''}: mean Spearman slope {t['mean']:+.3f} over {t['n']} league policies, p {t['p']:.3f}, Holm {h['p_holm']:.3f}, "
                     f"{'rejected' if h['reject'] else 'not rejected'} (results/ablations/AB-L.json).")
    lines += ["", SCOPE_SHORT, ""]
    if n:
        lines += ["The registered test compares the slope with zero, but the search history resets every episode and the untrained model "
                  "already improves within one, so the slope of a model that never learns is not centred on zero. Chaining untrained "
                  "prompted-Qwen searches into 60-step runs gives: " + provenance_line(n), ""]
        rows = []
        for dataset in ("ETTh1", "ILI"):
            for source, v in n["tables"][dataset].items():
                r, a = v["raw"], v["position_adjusted"]
                rows.append([dataset, source, str(v["episodes"]), f"{r['mean']:+.3f}", f"{r['false_positive_rate']['0.025']:.2f} / {r['false_positive_rate']['0.05']:.2f}",
                             f"{r['observed_league_mean']:+.3f}", f"{r['p_one_sided_against_null']:.3f}", f"{a['mean_of_arm_means']:+.3f}",
                             f"{a['observed_league_mean']:+.3f}", f"{a['p_one_sided_against_null']:.4f}"])
        lines += table(["source table", "untrained runs", "episodes", "null slope, raw", "registered test's false-positive rate at 0.025 / 0.05",
                        "observed raw", "p against null, raw", "null slope, position-adjusted", "observed adjusted", "p against null, adjusted"], rows)
        lines += ["The position-adjusted slope (Soumitra's exploratory field) is centred on zero without learning, so it is the safer reading. "
                  "The E3 source has ten searches per table and no recorded step boundaries, so the null is approximate. The Mac source has thirty searches and recorded steps but another machine and code, so the two sources differ for several reasons; both say the registered test is too liberal.", ""]
    return lines


LEVEL_UNITS = {"scale trend": lambda k: {"0.5": "0.5B", "1.5": "1.5B", "3.0": "3B"}.get(k, k),
               "KL trend": lambda k: f"beta {float(k):g}",
               "steps trend": lambda k: f"{k} steps"}


def welch(a: dict, b: dict, q: float = 0.975) -> dict:
    """The unpaired Welch t interval of a minus b from two mean_ci summaries (n, mean, sd), as common.compare computes it; 95% by default (q 0.975),
    90% with q 0.95 as tost.py's presentation."""
    import math

    from scipy.stats import t as student_t

    va, vb = a["sd"] ** 2 / a["n"], b["sd"] ** 2 / b["n"]
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va**2 / (a["n"] - 1) + vb**2 / (b["n"] - 1)) if se > 0 else a["n"] + b["n"] - 2
    diff = a["mean"] - b["mean"]
    half = float(student_t.ppf(q, df) * se)
    return {"diff": diff, "mean": diff, "low": diff - half, "high": diff + half}


def ci_signed(e: dict, digits: int = 2) -> str:
    return f"{e['mean']:+.{digits}f} [{e['low']:+.{digits}f}, {e['high']:+.{digits}f}]"


def p3(p: float) -> str:
    """p to 3 decimals; below 0.001 as an inequality, never as 0.000."""
    return "< 0.001" if p < 1e-3 else f"{p:.3f}"


def trend_words(name: str, test: dict) -> str:
    """A trend's levels in words, with units, lowest level first."""
    unit = LEVEL_UNITS.get(name, str)
    return ", ".join(f"{unit(k)} {v['mean']:.2f}" for k, v in by_level(test))


def by_level(test: dict) -> list[tuple[str, dict]]:
    """A trend's levels in numeric order (JSON keys are strings, so 120 would sort before 30)."""
    return sorted(test["levels"].items(), key=lambda kv: float(kv[0]))


def pfmt(p: float) -> str:
    """p to 4 decimals; the Monte Carlo floor is shown as an inequality."""
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}"


AMENDMENT_NAMES = {"AB2": "AB2 (c2dda8d)", "AB4": "Soumitra's AB4 (15db163)"}
# The verifier's recomputation (docs/verdicts/ablations_rtx_reviews.md) was of the families at this pin; the digest is of
# json.dumps(registered.families, sort_keys=True) in the LLM-rtx.json it checked (committed in 40804c7).
VERIFIED_PIN = "e6926d8664b8493442f4e372a4cf0349a34d06e0"
VERIFIED_FAMILIES_SHA256 = "aee7655f598b6a46ce1b2ff903126a828b2645d7f52773317bfd8f2e5330f279"


def et(stamp: str | None) -> str:
    """An ISO time as 'D Mon HH:MM ET' (ET is UTC-5 in late November)."""
    from datetime import datetime, timedelta, timezone

    if not stamp:
        return "not recorded"
    dt = datetime.fromisoformat(stamp).astimezone(timezone(timedelta(hours=-5)))
    return f"{dt.day} {dt:%b} {dt:%H:%M} ET"


def when(stamp: str):
    from datetime import datetime

    return datetime.fromisoformat(stamp)


def families_digest(families: dict) -> str:
    import hashlib

    return hashlib.sha256(json.dumps(families, sort_keys=True).encode()).hexdigest()


def verified(g: dict) -> bool:
    return g["source"].get("commit") == VERIFIED_PIN and families_digest(g["families"]) == VERIFIED_FAMILIES_SHA256


def verification_text(g: dict) -> str:
    if verified(g):
        return ("Verification: a verifier recomputed the AB2 and AB4 values of these families independently, and they agree with this computation "
                "and with Soumitra's scripts/ablations/rtx_tests.py (reports in docs/verdicts/ablations_rtx_reviews.md). The raw-MSE column, the "
                "per-policy table and the compute totals were added after that check.")
    return (f"Not verified: the verifier's recomputation (docs/verdicts/ablations_rtx_reviews.md) was of the families at {VERIFIED_PIN[:12]}, "
            "and the families here differ from those.")


def commit_time(g: dict, prefix: str) -> str | None:
    return next((c["time"] for c in (g.get("timeline") or {}).get("commits", []) if c["commit"].startswith(prefix)), None)


def arm_done_times(v: dict) -> list[str]:
    return [t for t in (v.get("done_time"), v.get("done_time_ETTh1")) if t]


def deadline_text(g: dict) -> str:
    """Both deadlines, each with its source, and whether every arm's queue DONE time is before them."""
    main_dl = g.get("deadline_main_AB4")
    late, unknown = [], []
    for kind in ("prompted", "transfer"):
        for v in g["status"][kind].values():
            times = arm_done_times(v)
            if not v.get("done_time"):
                unknown.append(v["item"])
            limits = [x for x in (g.get("deadline"), main_dl if v.get("amendment") == "AB4" else None) if x]
            if any(when(t) > when(d) for t in times for d in limits):
                late.append(v["item"])
    text = (f"Deadlines: {et(g.get('deadline'))} for every arm (AB1, kept by Soumitra's AB4, 15db163), which this computation applies"
            + (f"; {et(main_dl)} for the four AB4 items under Diya's AB4 (2ab2996)" if main_dl else "") + ". ")
    if late:
        return text + f"Finished after a deadline by the queue's DONE time: {', '.join(late)}."
    return text + ("Every arm's queue DONE time is before both (timeline below)." if not unknown else
                   f"No queue DONE time for {', '.join(unknown)}; every recorded DONE time is before both.")


def status_text(g: dict) -> str:
    st = [v for kind in ("prompted", "transfer") for v in g["status"][kind].values()]
    done = sum(v["complete"] for v in st)
    missing = [n for fam in ("AB-P", "AB-G") for n in g["families"][fam]["missing"]]
    etth1 = len(g.get("ETTh1_descriptive") or {})
    if not g["final"]:
        return ("Status: provisional. Reasons: " + "; ".join(g.get("provisional_reasons") or ["not final"]) + ". "
                "The pending tests count as not rejected for now (Holm treats them as p = 1). A rejection shown here holds whatever they show; "
                "only the pending tests, and the decisions of tests not rejected, are still open.")
    head = (f"Status: complete, {done} of {len(st)} tested ILI arms" if not missing else
            f"Status: closed by AB1's deadline, {done} of {len(st)} tested ILI arms; not run, counted as not rejected: {', '.join(missing)}")
    rec, cmp = record_of()
    standing = ("Anirudh's independent computation, not the result of record (below)" if not rec else
                f"Anirudh's independent computation, equal to the result of record, {RECORD_PATH} (below)" if not record_mismatches(g, rec) else
                f"Anirudh's independent computation, which differs from the result of record, {RECORD_PATH}, in some fields (below; the record stands)")
    return (head + f" (and {etth1} ETTh1 tables, descriptive); {standing}. "
            f"AB5 calls it final because the pinned commit is the local tip of origin/soumitra-leg2 as this clone last fetched it "
            f"({et(g['source'].get('fetch_time'))}); that does not stop Soumitra from pushing before the deadline, and a new tip would reopen it.")


def llm_tests_edits(g: dict) -> str:
    """Review B8, round 2: which llm_tests.py commits came before and after docs/LEG3_soumitra.md, from git times."""
    hist = g.get("llm_tests_history") or []
    leg3_commit, fetched = commit_time(g, "2ab2996"), g.get("main_AB4_fetched")
    if not hist or not leg3_commit:
        return ("llm_tests.py, which llm_registered.py pins, was changed on this branch after AB5 and restored byte-identical to main's 08c72a4c in 943d893.")
    restore = hist[-1] if hist[-1]["commit"].startswith("943d893") else None
    edits = [h for h in hist if h is not restore]
    before = [h for h in edits if when(h["time"]) < when(leg3_commit)]
    after = [h for h in edits if fetched and when(h["time"]) > when(fetched)]
    between = [h for h in edits if h not in before and h not in after]
    fmt = lambda hs: ", ".join(f"{h['commit'][:7]} ({et(h['time'])})" for h in hs)
    parts = []
    if before:
        parts.append(f"{fmt(before)} before docs/LEG3_soumitra.md existed (committed on main with Diya's AB4, {et(leg3_commit)})")
    if between:
        parts.append(f"{fmt(between)} after it was committed but before this clone fetched it")
    if after:
        parts.append(f"{fmt(after)} after this clone fetched it ({et(fetched)}), against its request")
    return ("llm_tests.py, which llm_registered.py pins, was changed on this branch in " + "; in ".join(parts)
            + (f"; {restore['commit'][:7]} ({et(restore['time'])}) restored it byte-identical to main's 08c72a4c" if restore else "") + ".")


def record_note(g: dict) -> str:
    """The result of record (AB6) when LLM-registered.json is committed; before that, where it was looked for. Then the history of llm_tests.py on this branch (B2, B8)."""
    rf = g.get("record_file") or {}
    sha = g.get("llm_tests_sha256")
    rec, cmp = record_of()
    if rec:
        return (record_text(g, rec, cmp) + " The tables below are this branch's independent computation of the same registered tests from the same run files "
                "(scripts/ablations/llm_rtx.py, AB5); Soumitra's branch carries a third, scripts/ablations/rtx_tests.py (e6926d8). " + llm_tests_edits(g)
                + (f" Its sha256 when this computation ran: {sha[:8]}." if sha else ""))
    at = rf.get("at") or {}
    exists = rf.get("working_tree") or any(v["exists"] for v in at.values())
    checked = [f"{name} at {str(v['commit'])[:7]} ({'present' if v['exists'] else 'absent'})" for name, v in at.items()]
    checked.append(f"this working tree ({'present' if rf.get('working_tree') else 'absent'})")
    found = (("That file exists; where it differs from these tables, it stands and the difference is a finding to report. " if exists else
              "That file is not yet computed, so the registered families are not yet computed of record. ")
             + "Places checked for it: " + "; ".join(checked) + ".")
    return ("Not the result of record. Diya's AB4 (2ab2996, origin/main) names scripts/ablations/llm_registered.py, run once by Soumitra, as the computation of the "
            f"registered AB-P and AB-G families, writing {rf.get('path', 'results/ablations/LLM-registered.json')}. {found} Soumitra's branch also carries its own "
            "scripts/ablations/rtx_tests.py (e6926d8). AB5 (510633d) was committed before Diya's AB4 but reached GitHub after it. The tables below are an independent "
            "computation of the same registered tests from the same run files. docs/LEG3_soumitra.md asks Anirudh not to read results/ablations/rtx/ before "
            "LLM-registered.json is committed, and not to edit common.py or llm_tests.py until then: the AB2 values here were computed before docs/LEG3_soumitra.md "
            "reached this clone, and the AB4 values after it, on Anirudh's decision, as a check. " + llm_tests_edits(g)
            + (f" Its sha256 when this computation ran: {sha[:8]}." if sha else ""))


def governance_text(of_record: bool = False) -> str:
    settled = ("AB6 (docs/prereg_ablations.md, 27 Nov, decided by a two-advocate arena with a judge) settles which one governs each element: for the four AB4 arms "
               "the two texts are one registration, Soumitra's governing the run-time rules and Diya's the analysis; this report takes the arms, tests and deadline "
               "from 15db163 and the reading rule from 2ab2996, as AB6 does." if of_record else
               "Which one governs each element is for Diya to settle in a dated amendment; this report takes the arms, tests and deadline from 15db163 and the "
               "reading rule from 2ab2996.")
    return ("Two amendments are both headed AB4, and the report names each by its commit. Soumitra's AB4 (15db163, origin/soumitra-leg2), in force when the "
            "queue started, registers the anon, repair and step arms, their local references, the tests and the 28 Nov 23:59 ET deadline (llm_rtx.py: REGISTERED_AT, "
            "DEADLINE), and runs the policy-level analyses as exploratory. Diya's AB4 (2ab2996, origin/main) names llm_registered.py as the computation of record, makes "
            "analyses (i) to (iii) registered secondary, fixes the reading rule for the step result and an 18:00 ET deadline for the four AB4 items. " + settled)


def timeline_table(g: dict) -> list[str]:
    """Commit times from git and the queue lines of the status files at the pinned commit, in time order (B1)."""
    tl = g.get("timeline") or {}
    events = [(c["time"], f"{c['label']}; commit {c['commit'][:7]}") for c in tl.get("commits", []) if c.get("time")]
    for q in tl.get("queue", []):
        source = Path(q["file"]).name
        text = {"QUEUE_START": f"queue started at {q['detail'].split()[-1][:7] if q['detail'] else '?'}",
                "DONE": f"DONE {q['name']} ({q['detail']})", "INTERRUPTED": f"INTERRUPTED {q['name']}: {q['detail']}",
                "STALE_LOCK": f"stale lock: {q['detail']}", "QUEUE_END": "queue ended"}.get(q["event"], q["event"])
        events.append((q["time"], f"{text} [{source}]"))
    if g["source"].get("fetch_time"):
        events.append((g["source"]["fetch_time"], "this clone last fetched origin/soumitra-leg2"))
    if g.get("computed_at"):
        events.append((g["computed_at"], "this computation"))
    if not events:
        return []
    rows = [[et(t), text] for t, text in sorted(events, key=lambda e: when(e[0]))]
    return ["Timeline (commit times from git; queue lines from results/logs/l4_queue_status.txt and ab4_queue_status.txt at the pinned commit; "
            "START lines left out):", ""] + table(["time", "event"], rows)


def disclosure_text(g: dict) -> list[str]:
    """Diya's AB4 report disclosure, verbatim, with the two registration times beside it (B7)."""
    d = (g.get("disclosure_main_AB4") or {}).get("text")
    out = []
    if d:
        out.append(f"Disclosure fixed by Diya's AB4 (2ab2996), quoted verbatim: \"{d}\" By the timeline, the arms' registration is Soumitra's AB4, committed "
                   f"{et(commit_time(g, '15db163'))}, and Diya's AB4 was committed {et(commit_time(g, '2ab2996'))}.")
    main_time = commit_time(g, "2ab2996")
    if main_time:
        before = [v["item"] for kind in ("prompted", "transfer") for v in g["status"][kind].values()
                  if v.get("amendment") == "AB4" and v.get("done_time") and when(v["done_time"]) < when(main_time)]
        if before:
            correction = ("corrected by AB6 addendum 1 (27 Nov, docs/prereg_ablations.md): 2ab2996 postdates five of the six AB4 DONE lines, and analyses (i) to (iii) "
                          "and the reading rule were registered after the runs and before their author read any value; they stay registered secondary with that caveat."
                          if record_of()[0] else "hers to correct and is not edited here.")
            out.append(f"By the queue lines, {', '.join(before)} had finished on ILI before Diya's AB4 was committed, under the queue whose status file Soumitra's "
                       f"AB4 names (ab4_queue_status.txt); Diya's 'What existed' paragraph, which says no run of them exists in git, is {correction}")
    return [" ".join(out), ""] if out else []


def rtx_checks_table(g: dict) -> list[str]:
    """Arms with their registration, card and run commits (results review R6), DONE time, completeness and checks."""
    short = lambda xs: ", ".join(x[:7] for x in xs) or "-"
    rows = []
    for kind in ("prompted", "transfer"):
        for v in g["status"][kind].values():
            n = v.get("searches", v.get("deployed", 0))
            cards = ", ".join(v.get("gpu", [])) or "-"
            commits = short(v.get("commits", []))
            if kind == "transfer":
                cards = f"deployment: {cards}; training: {', '.join(v.get('training_gpu', [])) or '-'}"
                commits = f"deployment: {commits}; training: {short(v.get('training_commits', []))}"
            rows.append([v["item"] + (" ILI" if kind == "prompted" else ""), AMENDMENT_NAMES.get(v.get("amendment"), str(v.get("amendment"))), str(n),
                         ", ".join(map(str, v.get("stopped", []))) or "-", cards, commits, et(v.get("done_time")), "yes" if v["complete"] else "no",
                         ("; ".join(v["problems"]) or "all pass") if n else "not checked (no runs)"])
    return table(["item", "registered in", "searches or deployed policies", "on-policy stops", "card", "run commits", "queue DONE", "complete",
                  "checks (method, backend, revision, registration order, launcher, run-path code, frozen files, settings)"], rows)


def family_rows(fam: str, f: dict) -> list[list[str]]:
    rows = []
    for name, test in f["tests"].items():
        if "rho" in test:
            unit = LEVEL_UNITS.get(name, str)
            levels = "; ".join(f"{unit(k)}: {ci(v)}" for k, v in by_level(test))
            det = next((r["detectable_80"] for r in (load("ST-power") or {}).get("rows", []) if r["comparison"].startswith(f"{fam} {name} on the RTX")), None)
            stat = f"rho {test['rho']:+.2f} over {test['n']} values ({levels})" + (f"; detectable rho at 80% about {det:.2f} (Fisher z, approximate)" if det else "")
        else:
            stat = f"{test['diff']:+.3f} [{test['low']:+.3f}, {test['high']:+.3f}] ({test['n'][0]} / {test['n'][1]} seeds; detectable {test['detectable_80']:.2f})"
        rows.append([name, stat, pfmt(test["p"]), pfmt(test["p_holm"]), "yes" if test["reject"] else "no"])
    return rows + [[name, f["missing_reasons"][name], "", "", "no (counted)"] for name in f["missing"]]


FAMILY_HEADER = ["test", f"result (pairs: difference in SD units, {WELCH}; trends: level means, t 95%)", "p", "p, Holm", "rejected"]


def arm_label(key: str) -> str:
    kind, arm = key.split(" ", 1)
    return {"ref": "1.5B ref" if kind == "prompted" else "60 steps, beta 0.04 (ref)", "steps30": "30 steps", "steps120": "120 steps",
            "beta0": "beta 0", "beta01": "beta 0.1", "anon": "1.5B anon", "repair": "1.5B repair"}.get(arm, arm) + f" ({kind})"


REPAIR_DEFINITION = ("The repair arm is the 1.5B model without constrained decoding: a proposal over the parameter cap is replaced by the nearest feasible "
                     "config not yet in the search's history (leaguetst/architect/episode.py), as TPE's proposals are.")


def load_period(g: dict) -> dict | None:
    """Results re-review N2: the RTX reboot from the INTERRUPTED queue line (its boot time if logged); c7e4bc9's message records the load after it."""
    import re

    for q in (g.get("timeline") or {}).get("queue", []):
        if q["event"] == "INTERRUPTED":
            m = re.search(r"boot (\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2})", q["detail"])
            start = f"{m.group(1)}T{m.group(2)}{q['time'][-6:]}" if m else q["time"]
            return {"start": start, "logged": q["time"]}
    return None


def ran_after(times: list[str], period: dict | None) -> bool:
    return bool(period) and any(t and when(t) > when(period["start"]) for t in times)


LOAD_TEXT = ("c7e4bc9's commit message records that from that reboot on the card also carried other Windows GPU and CPU load and that per-step time rose; "
             "no end of that period is recorded. These timings are therefore not comparable with the AB2 arms', which ran before it; no statistic depends on them.")


def load_note(g: dict, keys: list[str]) -> list[str]:
    """A footnote for the arms whose queue job finished after the reboot (per-arm ILI table)."""
    period = load_period(g)
    flagged = [arm_label(k) for k in keys if ran_after([g["status"]["transfer" if k.startswith("transfer ") else "prompted"].get(k.split(" ", 1)[1], {}).get("done_time")], period)]
    if not flagged:
        return []
    return [f"† Seconds marked † come from queue jobs that finished after the RTX laptop's reboot at {et(period['start'])} (queue line at {et(period['logged'])}): "
            f"{', '.join(flagged)}. {LOAD_TEXT}"]


def repeat_note(diag: dict, summary: dict, prefix: str = "prompted ") -> str:
    """The prompted arm with the lowest AUC and its repeat rate (a repeated proposal is not looked up and costs no budget)."""
    arms = [k for k in diag if k.startswith(prefix) and summary.get(k)]
    if not arms:
        return ""
    best = min(arms, key=lambda k: summary[k]["auc"]["mean"])
    most = max(arms, key=lambda k: diag[k]["repeat_rate"])
    return (f"The prompted arm with the lowest ILI AUC, {arm_label(best)}, repeats {diag[best]['repeat_rate']:.0%} of its proposals"
            + (", the most of any prompted arm" if most == best else "") + " (a repeated proposal is not looked up and costs no budget).")


def rtx_arm_table(g: dict) -> list[str]:
    """ILI per arm: AUC in SD units and raw MSE (common.summarise), search diagnostics and RevIN-off share (B6, B16)."""
    desc = g["descriptive"]
    summary, diag, share = desc.get("summary_ILI") or {}, g.get("diagnostics_ILI") or {}, desc.get("revin_off_share_ILI") or {}
    keys = [k for k in diag if k in summary] or list(diag)
    if not keys:
        return []
    rows = []
    for k in keys:
        s, x = summary.get(k), diag[k]
        st = g["status"]["transfer" if k.startswith("transfer ") else "prompted"].get(k.split(" ", 1)[1], {})
        mark = " †" if ran_after([st.get("done_time")], load_period(g)) else ""
        rows.append([arm_label(k), str(x["searches"]), ci(s["auc"]) if s else "-", ci(s["auc_raw_mse"], 5) if s else "not shown",
                     f"{x['lookups']['mean']:.0f}", f"{x['repeat_rate']:.2f}", f"{x['repaired_rate']:.2f}", f"{x['invalid_rate']:.3f}",
                     f"{share[k]:.0%}" if k in share else "-", f"{x['seconds']['mean']:.0f}{mark}"])
    out = ["ILI per arm (descriptive; AB5's diagnostics). AUC with a t 95% interval over searches; raw MSE is common.summarise's AUC times the table's pooled seed SD; "
           "repeat, repaired and invalid rates are shares of proposals; the RevIN-off share is of distinct lookups and is shown beside the AUC with no inference drawn from its order. "
           , ""]
    out += table(["arm", "searches", "AUC (t 95%)", "AUC, raw validation MSE (t 95%)", "lookups per search", "repeat rate", "repaired rate", "invalid rate",
                  "RevIN-off share of lookups", "seconds per search"], rows)
    rep, ref = diag.get("prompted repair"), diag.get("prompted ref")
    sentences = []
    if rep and ref:
        sentences.append(f"{REPAIR_DEFINITION} {rep['repaired_rate']:.0%} of its ILI proposals went through that replacement, against {ref['repaired_rate']:.0%} for ref, "
                         "so its comparison with ref measures decoding without the constraint together with the replacement rule, not unconstrained proposals alone.")
    sentences.append(repeat_note(diag, summary))
    sentences += load_note(g, [k for k in keys if k.startswith("transfer ")])
    return out + ([" ".join(x for x in sentences if x), ""] if any(sentences) else [])


def per_policy_table(g: dict) -> list[str]:
    """Each policy's ILI AUC at every trained level (results review R7)."""
    per = g["descriptive"].get("per_seed_ILI") or {}
    cols = [(a, label) for a, label in (("steps30", "30 steps"), ("ref", "60 steps = beta 0.04 (ABL_G_ref_local)"), ("steps120", "120 steps"),
                                         ("beta0", "beta 0"), ("beta01", "beta 0.1")) if a in per]
    if not cols:
        return []
    rhos = ((g["families"]["AB-G"].get("exploratory_policy_level") or {}).get("dose") or {}).get("rhos")
    seeds = sorted({s for a, _ in cols for s in per[a]}, key=int)
    rows = [[f"{s} (training seed {100 + int(s)})", *(f"{per[a][s]:.2f}" if s in per[a] else "-" for a, _ in cols),
             f"{rhos[i]:+.2f}" if rhos and len(rhos) == len(seeds) else "-"] for i, s in enumerate(seeds)]
    return ["Each policy's ILI held-out AUC (common.by_seed, SD units), by deployment seed. The levels share training seeds 100 to 109 and deployment seeds 0 to 9, "
            "so a row is one seed's policies, not independent replications, and the step question has 10 policies, not 30 values; ABL_G_ref_local is at the same "
            "time the 60-step level, the beta 0.04 KL level and the J2 hardware twin. Seeds are compared only within the RTX. ", ""] + \
        table(["deployment seed", *(label for _, label in cols), "per-policy rho of AUC with 30, 60, 120 steps"], rows)


def step_paragraph(g: dict) -> list[str]:
    pl = g["families"]["AB-G"].get("exploratory_policy_level")
    if not pl:
        return []
    u, dose = pl["trained_vs_untrained"], pl["dose"]
    steps = g["families"]["AB-G"]["tests"].get("steps trend")
    addendum = (" AB6 addendum 1 (27 Nov) records that 2ab2996 was committed after five of the six AB4 runs had finished and before its author read any value; "
                "they stay registered secondary with that caveat." if record_of()[0] else "")
    return [f"Policy-level step analyses, policy as unit, no Holm. They are registered secondary analyses in Diya's AB4 (2ab2996) and exploratory in Soumitra's AB4 "
            f"(15db163), under which the arms ran.{addendum} (ii) Dose: the per-policy Spearman correlation of AUC with 30, 60 and 120 steps averages {dose['mean_rho']:+.2f} over "
            f"{dose['policies']} policies, exact sign flip p {dose['p_sign_flip']:.3f}. (i) Trained at all: the ten policies' AUC averaged over their three steps levels, "
            f"against the 30 untrained searches, {u['diff']:+.2f} SD [{u['low']:+.2f}, {u['high']:+.2f}] ({WELCH}; permutation p {pfmt(u['p'])}; the test could detect "
            f"{u['detectable_80']:.2f} SD; positive is worse). Diya's reading rule: a dose-response only if (ii) has the registered trend's sign and p at most 0.05; "
            "otherwise, if (i) shows a difference, trained policies differ from the untrained model. 'Shows a difference' is read here as p at most 0.05, which is "
            "Anirudh's operationalisation, not the amendment's: the amendment's text fixes 0.05 for (ii) but names no threshold for (i), so that threshold is not "
            "registered (critic, docs/verdicts/AB6.md N1)."
            + (" The reading is the same at any threshold of 0.0001 or more, since (i) has p below 0.0001. " if u["p"] < 0.0001 else " ")
            + step_reading(steps, u, dose), ""]


def step_reading(steps: dict | None, u: dict, dose: dict) -> str:
    """Diya's AB4 reading rule for the step result, fixed before any AB4 value was seen."""
    if steps and dose["p_sign_flip"] <= 0.05 and (dose["mean_rho"] > 0) == (steps["rho"] > 0) and dose["mean_rho"] != 0:
        return "By the reading rule of Diya's AB4 (2ab2996) the step result is read as a dose-response: (ii) has the registered trend's sign and p at most 0.05."
    if u["p"] <= 0.05:
        # Critic's AB6 re-review, item 1b: the unregistered threshold does not matter for any value at or above (i)'s p (shown at pfmt's precision).
        import math

        floor = "0.0001" if u["p"] < 1e-4 else f"{math.ceil(round(u['p'] * 1e4, 9)) / 1e4:.4f}"  # rounded up, so p is at or below it
        return ("By the reading rule of Diya's AB4 (2ab2996) the step result is not read as a dose-response; trained policies differ from the untrained model: "
                f"{'worse' if u['diff'] > 0 else 'better'} by {u['diff']:+.2f} SD [{u['low']:+.2f}, {u['high']:+.2f}], permutation p {pfmt(u['p'])} ((i)). "
                f"The reading is the same for any threshold of {floor} or more, since (i) has permutation p {pfmt(u['p'])}.")
    return "By the reading rule of Diya's AB4 (2ab2996) the step result is read neither as a dose-response nor as a difference between trained and untrained policies."


def etth1_auc(g: dict, arm: str) -> dict | None:
    x = (g.get("ETTh1_descriptive") or {}).get(arm)
    return next(iter(x["summary"].values()))["auc"] if x else None


def scale_scope(g: dict) -> list[str]:
    sc = g["families"]["AB-P"]["tests"].get("scale trend")
    if not sc:
        return []
    lv = [sc["levels"][k]["mean"] for k in ("0.5", "1.5", "3.0")]
    names = {"0.5B": "0.5B", "ref": "1.5B", "3B": "3B"}
    e = {names[k]: etth1_auc(g, k) for k in names if etth1_auc(g, k)}
    ili_order = [n for n, _ in sorted(zip(("0.5B", "1.5B", "3B"), lv), key=lambda kv: kv[1])]
    etth1_order = [k for k, _ in sorted(e.items(), key=lambda kv: kv[1]["mean"])]
    order = ", ".join(f"{k} {e[k]['mean']:.2f}" for k in etth1_order)
    overlap = bool(e) and max(v["low"] for v in e.values()) <= min(v["high"] for v in e.values())
    relation = "the same as on ILI" if etth1_order == ili_order else f"not ILI's order ({', '.join(ili_order)}, best first)"
    return ["Scope of the scale trend: on ILI, for these three Qwen2.5-Instruct checkpoints (0.5B, 1.5B, 3B) and this prompt, under one fixed protocol "
            "(the same prompt, temperature 1.0, constrained decoding, one card); the checkpoints differ in more than size, so the test does not isolate size, "
            f"and three points allow no extrapolation. The change is {lv[1] - lv[0]:+.2f} SD from 0.5B to 1.5B and {lv[2] - lv[1]:+.2f} SD from 1.5B to 3B; no pair was tested. "
            "The levels share search seeds 0 to 29; the unpaired permutation test ignores that pairing. "
            + (f"On ETTh1 ({NO_CLAIM}; descriptive, no test) the order by AUC is {order}, {relation}" + (", and every pair of intervals overlaps" if overlap else "") + ". " if order else "")
            + "The 3B checkpoint is under the Qwen Research License (non-commercial; docs/neurips_checklist.md, item 12); releasing its generated proposals may need that licence's notice.", ""]


ANON_DEFINITION = ("The anon arm replaces the field names by neutral letters (field_a, field_b, ...) and drops the field descriptions from the prompt "
                   "(leaguetst/architect/prompt.py, ANONYMOUS and DESCRIPTIONS), and the constrained-decoding trie is built on the same renamed JSON keys "
                   "(leaguetst/architect/constrained.py, canonical_text), so its token paths change too; the task sentence and the allowed values stay. A difference "
                   "therefore mixes prior knowledge of the names with prompt content and tokenisation.")


def anon_scope(g: dict) -> list[str]:
    a = g["families"]["AB-P"]["tests"].get("anon vs ref_local")
    if not a:
        return []
    ea, er = etth1_auc(g, "anon"), etth1_auc(g, "ref")
    ph = programme_row("AB-P", "anon vs ref_local")
    return [f"Scope of the anon result: on ILI, for this prompt and the 1.5B checkpoint. {ANON_DEFINITION}"
            + (f" On ETTh1 ({NO_CLAIM}; descriptive, no test) anon has AUC {ea['mean']:.2f} and ref {er['mean']:.2f}." if ea and er else "")
            + (f" Under an exploratory, post hoc Holm over all {ph['size']} registered ablation tests, its p is {pfmt(ph['programme_p_holm'])}, "
               f"{'rejected' if ph['programme_reject'] else 'not rejected'} (section below); the registered decision is the one within AB-P." if ph else ""), ""]


def programme_row(fam: str, name: str) -> dict | None:
    d = load("programme-holm")
    if not d:
        return None
    r = next((r for r in d["rows"] if r["family"] == fam and r["test"] == name), None)
    return {**r, "size": d["size"]} if r else None


def hardware_table(g: dict) -> list[str]:
    """AB1's hardware check and AB5's comparisons: arm means on the shared seeds, never paired across cards (results review R6)."""
    desc = g["descriptive"]
    rows = []
    for key, label, cards in (("hardware_G_ref_local_vs_J2", "ABL_G_ref_local against J2 league, AB1 hardware check", ("RTX", "A10/A10G")),
                              ("prompted_ref_local_vs_mac", "ABL_P_ref_local against ABL_P_ref_mps, AB5", ("RTX", "Mac")),
                              ("prompted_ref_local_vs_E3_A10", "ABL_P_ref_local against E3 prompted, AB5", ("RTX", "A10"))):
        v = desc.get(key)
        if v:
            rows.append([label, str(v["seeds"]), f"{ci(v['a'])} ({cards[0]})", f"{ci(v['b'])} ({cards[1]})", ci_signed(welch(v["a"], v["b"]))])
    if not rows:
        return []
    return ["AB1 hardware check and AB5 comparisons (descriptive, no test): each arm's mean AUC (t 95%) over the seeds both arms ran. Seeds are not paired across "
            "cards (an equal seed does not reproduce a search on another card), so the difference is given with the unpaired Welch interval of the two sets of "
            "searches. These intervals do not show that the RTX matches the other machines; the samplers differ, and the E3 searches predate the A25 environment pins.", ""] + \
        table(["comparison", "seeds", "first (card)", "second (card)", f"difference ({WELCH}, unpaired)"], rows)


def registered_llm() -> list[str]:
    """AB2 and AB4: the registered AB-P and AB-G families on Soumitra's RTX items (results/ablations/LLM-rtx.json)."""
    d = load("LLM-rtx")
    of_record = record_of()[0] is not None
    lines = ["## AB-P and AB-G on Soumitra's RTX (AB2 and AB4): " + ("the result of record (LLM-registered.json, AB6) and Anirudh's independent computation"
                                                                     if of_record else "Anirudh's independent computation"), ""]
    if not d or "families" not in d.get("registered", {}):
        return lines + [MISSING, ""]
    g = d["registered"]
    src = g["source"]
    lines += [f"{status_text(g)} {deadline_text(g)} "
              f"Registered in AB2 (c2dda8d) and Soumitra's AB4 (15db163), both on origin/soumitra-leg2, under which every arm ran; the scale trend's statistic (Spearman of model-size rank with AUC, two-sided permutation p) "
              "was fixed in AB5 (510633d, this branch), after the AB2 runs existed and before Anirudh had seen any AB2 value. "
              f"Run files read from {src['ref']} at {str(src['commit'])[:12]} "
              f"({len(src['files'])} files, each with its source, commit and sha256 in results/ablations/LLM-rtx.json; AB2's move manifest matches for "
              f"{sum(src['ab2_manifest_matches'].values())} of {len(src['ab2_manifest_matches'])} files). Every reference is local to the same card (AB1; Soumitra's AB4, 15db163). "
              "ILI held-out AUC, pooled seed-SD units, lower is better. For a trend, positive rho means a higher (worse) AUC at the higher level: more steps, a larger KL weight, a larger model. "
              f"{RULE6} {SCOPE_SHORT} " + provenance_line(d), ""]
    lines += [verification_text(g), ""]
    lines += [record_note(g), ""]
    lines += [governance_text(of_record), ""]
    lines += timeline_table(g) + disclosure_text(g)
    lines += rtx_checks_table(g)
    lines += [f"Teammate branch: local tip {str(src.get('tip'))[:12]} (committed {src.get('tip_time')}); this clone last fetched at {src.get('fetch_time')}.", ""]
    if not src.get("pinned_is_tip", True):
        lines += [f"The pinned commit {str(src['commit'])[:12]} is not the local tip of origin/soumitra-leg2 ({str(src.get('tip'))[:12]}), so these results stay provisional until the pin is moved.", ""]
    lines += ["AB-P, Holm over 3:", ""] + table(FAMILY_HEADER, family_rows("AB-P", g["families"]["AB-P"]))
    lines += scale_scope(g) + anon_scope(g)
    lines += ["AB-G, policy-level analyses first, then the registered family (Holm over 2).", ""]
    lines += step_paragraph(g) + per_policy_table(g)
    lines += ["AB-G, Holm over 2:", ""] + table(FAMILY_HEADER, family_rows("AB-G", g["families"]["AB-G"]))
    if g["families"]["AB-G"]["tests"]:
        lines += ["The AB-G levels share training seeds 100 to 109 and deployment seeds 0 to 9 (and the steps levels share level 0), so they are dependent. "
                  "Diya's AB4 (2ab2996, main): training has no step-dependent schedule, so a 30-step policy is, up to GPU nondeterminism, a prefix of the 60- and 120-step policies of its seed, "
                  "and the step-trend permutation p is anti-conservative. Main's docs/ISSUES.md (26 Nov) quotes a simulation by that amendment's critic of how far the false-positive rate "
                  "exceeds the nominal level; no committed simulation here reproduces it, so no figure is given. "
                  "The step trend and its Holm decision are reported as registered, with this caveat. The KL levels share seeds too; with balanced levels Diya's AB4 states that this makes the KL test conservative. "
                  "The detectable rho values are Fisher-z approximations, optimistic with tied levels. Diya's AB4 diagnostic (iii), the share of training-log rows shared with the "
                  "60-step log, is not computed here, so GPU nondeterminism is not measured.", ""]
    rnd = (load("LLM") or {}).get("mps", {}).get("revin", {}).get("committed_ILI", {}).get("random (E3)")
    if rnd:
        lines += [f"For context (post hoc, no test): E3's random search has ILI AUC {ci(rnd['auc'])} on the same scale.", ""]
    lines += rtx_arm_table(g) + hardware_table(g)
    if g.get("ETTh1_descriptive"):
        lines += [f"ETTh1 ({NO_CLAIM}; descriptive, one seed per config).", ""]
        lines += table(["arm", "AUC (t 95%)", "AUC, raw validation MSE (t 95%)", *(f"@{b}" for b in BUDGETS)],
                       [[{"ref": "1.5B (ref)"}.get(arm, arm), ci(next(iter(x["summary"].values()))["auc"]), ci(next(iter(x["summary"].values()))["auc_raw_mse"], 5),
                         *(ci(next(iter(x["summary"].values()))[str(b)]) for b in BUDGETS)] for arm, x in g["ETTh1_descriptive"].items()])
    tr = [(v["item"], v["training"]) for v in g["status"]["transfer"].values() if v.get("training", {}).get("policies")]
    if tr:
        lines += ["Training (RTX transfer items): " + "; ".join(f"{k} {x['policies']} policies, largest mean on-policy gap {x['onpolicy_mean_max']:.4f} (limit 0.05), errors {len(x['errors'])}" for k, x in tr) + ".", ""]
    return lines


def programme_section() -> list[str]:
    """Exploratory, post hoc: Holm over every registered ablation test (results/ablations/programme-holm.json, review B12)."""
    d = load("programme-holm")
    lines = ["## Exploratory: one Holm over every registered ablation test (post hoc)", ""]
    if not d:
        return lines + [MISSING, ""]
    sizes = ", ".join(f"{k} {v}" for k, v in d["family_sizes"].items())
    lines += [f"Added after every result was seen, as a sensitivity reading only: the registered decisions are the per-family Holm decisions, and they stand. One Holm over "
              f"all {d['size']} registered ablation tests ({sizes}), from the p values already in the result files. {RULE6} " + provenance_line(d), ""]
    lines += table(["family", "test", "p", "p, Holm in its family (registered)", "rejected in its family", f"p, Holm over {d['size']}", f"rejected over {d['size']}"],
                   [[r["family"], r["test"], pfmt(r["p"]), pfmt(r["family_p_holm"]), "yes" if r["family_reject"] else "no", pfmt(r["programme_p_holm"]),
                     "yes" if r["programme_reject"] else "no"] for r in sorted(d["rows"], key=lambda r: r["p"])])
    flipped = [f"{r['family']} {r['test']}" for r in d["rows"] if r["family_reject"] and not r["programme_reject"]]
    lines += [(f"Rejected in their family but not over all {d['size']}: {', '.join(flipped)}. " if flipped else f"Every family rejection also holds over all {d['size']}. ")
              + f"The tests {', '.join(d['tests_sharing_ABL_P_ref_local'])} all use the same 30 ABL_P_ref_local searches (as the reference, as the 1.5B level or as step level 0), "
              "so their errors are correlated across AB-P and AB-G.", ""]
    return lines


def llm() -> list[str]:
    d = load("LLM")
    lines = ["## AB-P and AB-G on the Mac (exploratory, AB3)", ""]
    if not d:
        return lines + [MISSING, ""]
    m = d["mps"]
    lines += ["The Modal items (ABL_P_ref, ABL_P_anon, ABL_P_repair, ABL_G_steps30, ABL_G_steps120) were never launched (AB3); their questions are registered on the RTX "
              "(AB2 and Soumitra's AB4, 15db163; the RTX section above). ",
              "Everything below ran on an Apple M4 Pro (torch MPS), each Mac arm against its own reference on the same machine (the A10 columns of the hardware check are committed runs). It is exploratory (AB1, AB3): "
              f"it replaces no registered family. {RULE6} {SCOPE_SHORT} Raw MSE is not shown for the Mac ILI arms: results/ablations/LLM.json, written by llm_tests.py, "
              "holds the AUC in seed-SD units only, and llm_tests.py stays as main pins it. " + provenance_line(d), ""]
    p = m["AB-P"]
    lines += ["### AB-P on the Mac: prompted Qwen, ILI held-out AUC", "", "Finished searches: " + ", ".join(f"{k} {v}" for k, v in p["complete"].items()) + ".", ""]
    if p["tests"]:
        lines += family(p["tests"], 3, "test not part of this exploratory set: the scale trend (moved to Soumitra by AB1)")
    if p["diagnostics"]:
        rep = p["diagnostics"].get("repair")
        lines += ["ILI diagnostics:", ""] + table(["arm", "searches", "lookups", "repeat rate", "repaired rate", "invalid rate"],
                       [[a, str(x["searches"]), f"{x['lookups']['mean']:.0f}", f"{x['repeat_rate']:.2f}", f"{x['repaired_rate']:.2f}", f"{x['invalid_rate']:.2f}"] for a, x in p["diagnostics"].items()])
        if rep:
            lines += [f"{REPAIR_DEFINITION} On the Mac {rep['repaired_rate']:.0%} of its ILI proposals went through that replacement, against "
                      f"{p['diagnostics']['ref']['repaired_rate']:.0%} for ref, so its comparison with ref measures decoding without the constraint together with the "
                      "replacement rule, not unconstrained proposals alone.", ""]
    if m.get("ETTh1_descriptive"):
        lines += [f"ETTh1 ({NO_CLAIM}; descriptive, one seed per config):", ""]
        if m.get("ETTh1_differences"):
            d_ = m["ETTh1_differences"]
            lines += table(["ETTh1 arm", f"AUC difference from ref (SD units; {WELCH}; no test)"],
                           [[k, f"{v['diff']:+.2f} [{v['low']:+.2f}, {v['high']:+.2f}] (30 seeds per arm)"] for k, v in d_.items()])
            lines += ["Both signs are the reverse of ILI: on ETTh1 the anonymised prompt does slightly better and repair worse. ETTh1 has one seed per config, so these are in-sample and no test or p value is given; no mechanism is claimed.", ""]
        rows = []
        for arm, x in m["ETTh1_descriptive"].items():
            for method, s in x["summary"].items():
                rows.append([arm, ci(s["auc"]), ci(s["auc_raw_mse"], 5), *(ci(s[str(b)]) for b in BUDGETS)])
        lines += table(["arm", "AUC (t 95%)", "AUC, raw validation MSE (t 95%)", *(f"@{b}" for b in BUDGETS)], rows)
    g = m["AB-G"]
    lines += ["### AB-G on the Mac: GRPO training steps, ETTh1 to ILI", "", "Finished runs per level: " + ", ".join(f"{k} steps: {v}" for k, v in g["complete"].items()) + ".", ""]
    if g["tests"]:
        t = g["tests"]["step trend"]
        lines += ["ILI held-out AUC per level. The trained levels are checkpoints 30, 60 and 120 of the same ten policies (one training run each), not "
                  f"independent replications; level 0 is the untrained model.", ""]
        lines += table(["steps", "runs", "ILI held-out AUC (t 95%)"], [[k, str(v["n"]), ci(v)] for k, v in sorted(t["levels"].items(), key=lambda kv: int(kv[0]))])
        u, dose = m["policy_level"]["trained_vs_untrained"], m["policy_level"]["dose"]
        u, dose, pair = m["policy_level"]["trained_vs_untrained"], m["policy_level"]["dose"], m["paired"]
        lines += [f"Trained at all (exploratory, AB3 addendum 3): the ten policies' AUC, averaged over their three checkpoints, is {u['diff']:+.2f} SD [{u['low']:+.2f}, {u['high']:+.2f}] ({WELCH}) against the 30 untrained searches "
                  f"(permutation p {pfmt(u['p'])}; the test could detect {u['detectable_80']:.2f} SD). Positive is worse. Against the untrained search of the same deployment seed the gap is {ci(pair['gap'])} SD, "
                  f"worse for {pair['worse']} of {pair['policies']} policies (addendum 4).", ""]
        lines += ["Scope: policies trained with league rivals on the ETTh1 table (one seed per config) and deployed on ILI. It shows that they do worse on ILI than the untrained model. It does not show that GRPO or the league is harmful: "
                  "there is no ILI-source arm, no same-table deployment and no uniform or none arm on the Mac. Policies' checkpoints are dependent (one training run each).", ""]
        rv = m["revin"]
        lines += ["RevIN preference (descriptive, addendum 4). The table gives the share of the lookups on ILI with RevIN off, and the AUC of the same committed runs beside it. "
                  "The committed runs ran on other cards (E3 and E4 on Modal A10 and A10G); they are shown beside the Mac levels, not paired with them.", ""]
        rows = [[f"level {k}", f"{v:.0%}", "", ""] for k, v in sorted(rv["mac_share_off_ILI"].items(), key=lambda kv: int(kv[0].split()[0]))] + \
               [[k, f"{v['share_off']:.0%}", ci(v["auc"]), str(v["runs"])] for k, v in rv["committed_ILI"].items()]
        lines += table(["runs", "RevIN-off share of ILI lookups", "ILI AUC, committed runs (t 95%)", "runs in group"], rows)
        b = rv["best_regret_by_revin"]
        lines += [f"The best RevIN-off config on ILI has regret {b['ILI_T24']['revin_off']:.2f} SD (RevIN-on best: {b['ILI_T24']['revin_on']:.2f}), and on ETTh1 ({NO_CLAIM}) the best RevIN-on config has {b['ETTh1_T336']['revin_on']:.1f} SD "
                  f"(RevIN-off best: {b['ETTh1_T336']['revin_off']:.2f}). Trained policies, at 30 steps already, look up almost only RevIN-off configs, so a preference that is right on ETTh1 costs on ILI. "
                  "This is consistent with the transfer loss but is not tested: no arm removes the preference while keeping the training.", ""]
        lines += [f"Dose (exploratory, addendum 3): the per-policy Spearman correlation of AUC with 30, 60, 120 steps averages {dose['mean_rho']:+.2f} over {dose['policies']} policies, exact sign flip p {dose['p_sign_flip']:.3f} "
                  "(three ordered points, little power).", ""]
        sd = m["step_diagnostics"]
        lines += table(["checkpoint", "searches", "lookups", "repeat rate", "invalid rate", "logged updates per policy"],
                       [[k, str(v["searches"]), f"{v['lookups']['mean']:.0f}", f"{v['repeat_rate']:.2f}", f"{v['invalid_rate']:.2f}", ci(v["logged_updates"], 1)] for k, v in sorted(sd.items(), key=lambda kv: int(kv[0]))])
        ordered = sorted(sd.items(), key=lambda kv: int(kv[0]))
        updates = ", ".join(f"{v['logged_updates']['mean']:.0f}" for _, v in ordered)
        lines += [f"A step with no budget left logs no update, so the levels are about {updates} updates at {', '.join(k for k, _ in ordered)} steps.", ""]
        lines += [f"AB-G's registered statistic, computed on these Mac runs (Spearman of the level with AUC over 60 values): rho {t['rho']:+.2f}, p {pfmt(t['p'])}, Holm over 2 {pfmt(t['p_holm'])}. "
                  "This p is not valid (AB3 addendum 3): levels 30, 60 and 120 are checkpoints of the same policies, and level 0 (untrained) drives the rank correlation. It is therefore not reported as a rejection. "
                  f"With 10 seeds per level: rho {m['step_trend_10_per_level']['rho']:+.2f}, p {pfmt(m['step_trend_10_per_level']['p'])} (same caveat). "
                  f"Trained levels only (30, 60, 120): rho {m['step_trend_trained_levels_only']['rho']:+.2f}, p {m['step_trend_trained_levels_only']['p']:.3f} (same caveat). ", ""]
    if g["training"]["policies"]:
        tr = g["training"]
        lines += [f"Training: {tr['policies']} policies, largest mean on-policy gap {tr['onpolicy_mean_max']:.4f} (limit 0.05), mean unique rate "
                  f"{tr['unique_rate_mean']:.2f}, errors: {len(tr['errors'])}.", ""]
    if d["hardware_check"]:
        lines += ["### Hardware check (no test)", "", "Each arm's mean AUC (t 95%) over the seeds both ran. Seeds are not paired across cards (an equal seed does not "
                  "reproduce a search on another card), so the difference is given with the unpaired Welch interval of the two sets of searches.", ""]
        rows = [[k, str(v["seeds"]), ci(v["mps"]), ci(v.get("a10_E3") or v.get("a10_J2")), ci_signed(welch(v["mps"], v.get("a10_E3") or v.get("a10_J2")))]
                for k, v in d["hardware_check"].items()]
        lines += table(["run", "shared seeds", "Mac", "A10 or A10G", f"Mac minus A10 or A10G ({WELCH}, unpaired)"], rows)
        h = d["hardware_check"]
        if "prompted_ILI" in h and "grpo_league_60_steps" in h:
            gap_a10 = h["grpo_league_60_steps"]["a10_J2"]["mean"] - h["prompted_ILI"]["a10_E3"]["mean"]
            gap_mac = h["grpo_league_60_steps"]["mps"]["mean"] - h["prompted_ILI"]["mps"]["mean"]
            lines += ["This is not a hardware test: E3 predates the A25 environment record, the samplers and random streams differ (equal seeds share only the Oracle draws), and J2 ran on five A10 and five A10G cards. "
                      f"No conclusion rests on it: the trained-minus-untrained gap on ILI is {gap_a10:+.2f} SD in the committed runs and {gap_mac:+.2f} SD on the Mac for the same seeds.", ""]
    return lines


# AB3 addendum 6 (28 Nov, written while R0 ran and before any output of R0, R1 or R2 was read): the repaired-GRPO pilot of
# addendum 5, rendered from results/ablations/LLM-repair.json (scripts/ablations/repair_analysis.py). Running the report while
# the pilot runs shows nothing from it: everything waits for that file.
# AB3 addendum 7 (29 Nov, exploratory, disclosure only, after the pilot's outputs and the critic's and verifier's reviews were read;
# draft in docs/verdicts/AB3_addendum7_draft.md): the reading block, the arm definitions' note when no tied group occurred, the
# second mean |A| column (addendum 6's definition beside the registered script's), the split of |A| by waste, the per-step policy
# counts and the count of the paired intervals. No analysis, value, reference or threshold changes. Every value comes from
# LLM-repair.json except addendum 6's mean |A| and the split by waste, which come from the pilot's committed training.jsonl, read
# only when LLM-repair.json names it (provenance inputs) with the same sha256; repair_analysis.py is registered and unchanged.
STEP_MIN_POLICIES = 5   # verifier (addendum 7): a per-step median resting on fewer policies is not read
SAME_SPREAD = 0.5       # "about the same": the three reward changes span at most this share of the largest in size
WORDS = {1: "one", 2: "two", 3: "three"}


def _num(value, fmt: str = ".3f", missing: str = "n/a") -> str:
    return missing if value is None else format(value, fmt)


def _diff(e: dict | None) -> str:
    if not e:
        return "not available"
    return f"{ci_signed(e)} (worse for {e['worse']}, better for {e['better']} of {e['n']})"


def _interval(e: dict | None) -> str:
    return ci_signed(e) if e else "not available"


def pilot_training(d: dict) -> list[dict] | None:
    """The pilot's training.jsonl as LLM-repair.json names it (provenance inputs, same sha256); None when absent or changed."""
    import hashlib

    import repair_analysis as ra

    inputs = (d.get("provenance") or {}).get("inputs_sha256") or {}
    key = next((k for k in inputs if k.endswith(f"{ra.ITEM}/{ra.SETTING}/training.jsonl")), None)
    path = ROOT / key if key else None
    if path is None or not path.is_file():
        return None
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != inputs[key]:
        return None
    return [json.loads(line) for line in data.decode().splitlines() if line.strip()]


def advantage_by_definition(records: list[dict], name: str) -> dict | None:
    """Addendum 6's mean |A| for one arm (each policy's median over its updates, then the median and range over policies),
    and |A| split by waste: updates whose group had a repeated or invalid proposal against those with none (verifier, addendum 7).
    Updates are repair_analysis's (first 30 steps, a loss, not skipped)."""
    import numpy as np

    import repair_analysis as ra

    names = set(ra.run_names(ra.ARMS[name]))
    medians, groups = [], {"wasted": [], "clean": []}
    for r in records:
        if r["job"]["run_name"] not in names:
            continue
        beta = float(r["job"].get("beta", ra.BETA))
        rows = [row for row in r["log"] if int(row["step"]) <= ra.STEPS]
        updates = [row for row in ra._updates(rows) if row.get("advantage_abs_mean") is not None]
        if updates:
            medians.append(float(np.median([float(row["advantage_abs_mean"]) for row in updates])))
        for row in updates:
            wasted = (row.get("repeat_rate") or 0) > 0 or (row.get("invalid_rate") or 0) > 0
            groups["wasted" if wasted else "clean"].append((float(row["advantage_abs_mean"]), beta))
    if not medians:
        return None

    def split(values):
        eff = [b / a for a, b in values if a > 0]
        return {"updates": len(values), "median": float(np.median([a for a, _ in values])),
                "effective_beta_median": float(np.median(eff)) if eff else None} if values else None

    return {"policies": len(medians), "median": float(np.median(medians)), "range": [min(medians), max(medians)],
            "wasted": split(groups["wasted"]), "clean": split(groups["clean"])}


def arm_definition(a: dict) -> str:
    """The arm's definition, saying so when the skip of tied groups never acted (no policy of the arm skipped a step)."""
    t = a.get("training")
    if not t or not t.get("per_policy") or any(p["skipped_tied"] for p in t["per_policy"]):
        return a["definition"]
    if "no update on tied groups" in a["definition"]:
        return a["definition"].replace("no update on tied groups", "no update on tied groups (none occurred)")
    return a["definition"] + "; no tied group occurred"


def reward_change(t: dict) -> float | None:
    """Median over policies of each policy's mean ETTh1 reward over its last 5 steps minus its first 5."""
    import numpy as np

    changes = [p["reward_mean_last5"] - p["reward_mean_first5"] for p in t["per_policy"]
               if p.get("reward_mean_last5") is not None and p.get("reward_mean_first5") is not None]
    return float(np.median(changes)) if changes else None


def step_range(steps: dict, key: str) -> list[float] | None:
    """Range of a per-step median over the steps whose median rests on at least STEP_MIN_POLICIES policies."""
    values = [v[key] for v in steps.values() if v.get(key) is not None and (v.get("updates") or 0) >= STEP_MIN_POLICIES]
    return [min(values), max(values)] if values else None


def tied_sentence(arms: dict) -> str:
    trained = {n: arms[n]["training"]["per_policy"] for n in ("R1", "R2") if arms[n].get("training")}
    policies = [p for pp in trained.values() for p in pp]
    if not policies:
        return ""
    if not any(p["skipped_tied"] for p in policies):
        return ("No tied group occurred (0 skips in every policy), so the skip never acted: R1 is in effect the centered advantage alone "
                "(with its effective KL weight), and nothing here tests DAPO's dynamic sampling.")
    skipped = [p for p in policies if p["skipped_tied"]]
    by_arm = ", ".join(f"{n} {sum(p['skipped_tied'] for p in pp)}" for n, pp in trained.items())
    return (f"Tied groups occurred: {len(skipped)} of {len(policies)} trained policies skipped {sum(p['skipped_tied'] for p in skipped)} steps in all "
            f"({by_arm}), so the skip acted on those steps only.")


PILOT_WORDING = "exploratory; motivates a future registered GPU arm (a new dated amendment to docs/prereg_E4.md)"


def repair_section() -> list[str]:
    import repair_analysis as ra

    # AB3 addendum 8 (29 Nov): "A31" in the registered wording names, on main, an unrelated amendment (docs/PLAN.md A31, 27 Nov: the K7 claims rule and the
    # test registration), so the report renders the corrected wording; repair_analysis.py (registered by sha256) keeps its constant.
    wording = PILOT_WORDING
    lines = [f"### Repaired GRPO on the Mac (AB3 addenda 5 to 8; {wording})", ""]
    d = load("LLM-repair")
    if not d:
        return lines + [f"The pilot (item {ra.ITEM}: R0, R1, R2) is running or its analysis has not been computed: scripts/ablations/repair_analysis.py "
                        "writes results/ablations/LLM-repair.json only when every arm is complete. Nothing from it is shown here.", ""]
    mc, arms, refs = d["manipulation_check"], d["arms"], d["references"]
    w, tau = mc["window"], mc["threshold_nats_per_token"]
    b = d["best_regret_by_revin"]
    raw = pilot_training(d)
    spec = {n: advantage_by_definition(raw, n) for n in ("R1", "R2") if arms[n].get("training")} if raw else {}
    lines += [f"{wording[0].upper()}{wording[1:]} (the registered text says \"{ra.WORDING}\"; A31 on main is an unrelated amendment, AB3 addendum 8). Descriptive only: no test and no p value; nothing here is pooled with or compared to the RTX arms or the baselines. "
              "The analysis code (scripts/ablations/repair_analysis.py) and this section's tables were committed before any output of the pilot was read (addendum 6); "
              "the reading below, the definitions' note on tied groups, the second mean |A| column, the split of |A| by waste and the per-step policy counts were added "
              "after the outputs and the critic's and verifier's reviews were read (addendum 7), and change no value. "
              f"Ten policies per trained arm (training seeds 100 to 109, ETTh1, 30 steps), each deployed on ILI {d['design']['searches_per_policy']} times (seeds p, p + 10, p + 20); "
              "the policy is the unit (n = 10) for anything trained, and a policy's searches are dependent, so the 30-search interval is shown beside it, not instead of it. "
              f"R0 is an oracle diagnostic: its decoding trie holds only the RevIN-on configs, the half of the ILI table with its best config (the best RevIN-off config has regret {b['revin_off']:.2f} SD), "
              "so its RevIN-off share is 0 by construction and its differences to the unconstrained references include what that restriction buys; RevIN-on random search on the same seeds is its reference. "
              f"Not a claim under CLAUDE.md rule 6 (no test, no paired block-bootstrap interval, no gate). {SCOPE_SHORT} " + provenance_line(d), ""]
    rows = []
    for name in ("R0", "R1", "R2"):
        a = arms[name]
        dg = a["diagnostics"] or {}
        rows.append([name, arm_definition(a), str(a["searches"]), ci(a["auc_searches"]) if a["auc_searches"] else "n/a",
                     ci(a["auc_policies"]) if a["auc_policies"] else "n/a", f"{a['revin']['share_off']:.0%}",
                     _num((dg.get("lookups") or {}).get("mean"), ".0f"), _num(dg.get("repeat_rate"), ".2f"), _num(dg.get("invalid_rate"), ".2f")])
    for name, label in (("AB3 steps30", "AB3, 30 steps (same training seeds, deployment seed p)"), ("ABL_P_ref_mps", "untrained prompted Qwen (Mac)"),
                        ("RevIN-on random", "random search over the RevIN-on configs (CPU; R0's reference)")):
        r = refs.get(name)
        if not r:
            rows.append([name, label, "0", "not run", "", "", "", "", ""])
            continue
        dg = r.get("diagnostics") or {}
        grouped = r.get("auc_grouped_by_policy_seeds")
        lookups = (dg.get("lookups") or r.get("lookups") or {}).get("mean")
        rows.append([name, label, str(r["searches"]), ci(r["auc_searches"]) if r["auc_searches"] else "n/a",
                     (ci(grouped) + " (grouped by the arms' seeds)") if grouped else ("same (one search per policy)" if name == "AB3 steps30" else "n/a"),
                     _num(r["revin"]["share_off"], ".0%"), _num(lookups, ".0f"), _num(dg.get("repeat_rate"), ".2f"), _num(dg.get("invalid_rate"), ".2f")])
    lines += ["ILI held-out AUC (pooled seed-SD units; lower is better) and lookups:", ""]
    lines += table(["arm", "definition", "searches", "AUC over searches (t 95%)", "AUC over policies (t 95%; the unit)", "RevIN-off share of ILI lookups",
                    "lookups per search", "repeat rate", "invalid rate"], rows)

    def training_row(name: str, t: dict, kl: str) -> list[str]:
        upd = t["updates"] or {}
        if t.get("effective_beta_median") is not None:
            adv, eff = _num(t["advantage_abs_mean_median"], ".4f"), f"{t['effective_beta_median']:.3f} ({t['effective_beta_range'][0]:.3f} to {t['effective_beta_range'][1]:.3f})"
            s = spec.get(name)
            adv6 = f"{s['median']:.4f} ({s['range'][0]:.4f} to {s['range'][1]:.4f})" if s else "raw records not available"
        else:
            adv = f"not logged (at most {t['advantage_abs_mean_ceiling']:.2f})" if t.get("advantage_abs_mean_ceiling") else "not logged"
            adv6 = "not logged"
            eff = f"at least {t['effective_beta_floor']:.3f}" if t.get("effective_beta_floor") else "n/a"
        return [name, str(t["policies"]) + (f" ({len(t['stopped'])} stopped)" if t.get("stopped") else ""),
                f"{upd.get('mean', float('nan')):.1f} ({upd.get('min', 0):.0f} to {upd.get('max', 0):.0f})" if upd else "n/a",
                f"{(t['skipped_tied'] or {}).get('mean', 0):.1f}", f"{(t['no_budget_steps'] or {}).get('mean', 0):.1f}", adv, adv6, eff, kl,
                _num(t["kl_last_median"], ".4f"), _num(t["kl_window_median"], ".4f"), f"{t['moved']} of {mc['of']}", t["manipulation_check"],
                f"{_num(t.get('reward_mean_first5_median'))} to {_num(t.get('reward_mean_last5_median'))}"]

    rows = [training_row("AB3 steps30", refs["AB3 steps30"]["training"], refs["AB3 steps30"]["kl"])]
    rows += [training_row(name, arms[name]["training"], arms[name]["kl"]) for name in ("R1", "R2") if arms[name]["training"]]
    lines += [f"Training on ETTh1, first {d['design']['steps']} steps (per policy, then the median or mean over policies). Updates are steps minus tied skips minus steps whose episode "
              "had no budget left (they log no row). The effective KL weight is beta / mean |A| per update (beta 0.04): AdamW and the clip at 1.0 cancel most of the advantage's overall "
              "scale, so what the advantage's scale changes is the weight of the KL term against the policy-gradient term. AB3 did not log the advantage; its std-normalised advantage "
              "over 8 + r rewards (r rivals) has mean |A| at most sqrt((8 + r) / 8), so only a floor of its effective weight is known. "
              f"Manipulation check (addendum 6): a policy has moved from the base model when its mean per-token KL over its last {w} updates is at least {tau} nats; an arm passes "
              f"when at least {mc['min_moved']} of {mc['of']} policies have moved. R2's KL is the exact forward KL, AB3's and R1's the k3 estimate of the reverse KL; the two agree "
              "to second order near the base model, so the threshold applies to both, but values far above it are not comparable across the two. The ETTh1 reward (-log validation MSE "
              "of the group's valid proposals) is shown but is not the learning check: it also rises within an episode for a model that does not learn (AB-L's calibration).", ""]
    lines += table(["arm", "policies", "updates per policy (mean, min to max)", "tied steps skipped (mean)", "steps with no budget (mean)",
                    r"mean \|A\|, registered script: median of per-policy means", r"mean \|A\|, addendum 6's definition: median of per-policy medians (range over policies)",
                    "effective beta (median, range over policies)", "KL type", "KL at the last update (median)", f"KL, last {w} updates (median)", f"moved (>= {tau})", "check",
                    "ETTh1 reward, first 5 to last 5 steps (median)"], rows)
    if spec and all(spec.values()):
        lines += ["Mean |A| is shown twice. The registered script (repair_analysis.py, registered by sha256 in addendum 6) takes each policy's mean over its updates and then "
                  "the median over policies; addendum 6's text defines each policy's median over its updates, then the median and range over policies (computed here from the "
                  "pilot's committed training.jsonl). The two differ because |A| is bimodal (reading below), a deviation of the registered code from the registered text found by the "
                  "verifier (addendum 7). The effective beta is computed per update as addendum 6 defines it, and no other value here depends on mean |A|.", ""]
    else:
        lines += ["Addendum 6's mean |A| (each policy's median, then the median over policies) needs the pilot's training.jsonl, which is absent or differs from the file "
                  "LLM-repair.json names; only the registered script's value (the median of per-policy means) is shown.", ""]
    steps = [s for s in ("1", "5", "10", "15", "20", "25", "30") if s in refs["AB3 steps30"]["per_step"]]
    series = {"AB3": refs["AB3 steps30"]["per_step"], **{n: arms[n]["per_step"] for n in ("R1", "R2") if arms[n].get("per_step")}}
    rows = [[s, ", ".join(str(series[n][s].get("updates", "n/a")) for n in series), *(_num(series[n][s]["kl_median"], ".4f") for n in series),
             *(_num(series[n][s]["advantage_abs_mean_median"]) for n in series if n != "AB3"),
             *(_num(series[n][s]["effective_beta_median"]) for n in series if n != "AB3"), *(_num(series[n][s]["repeat_rate_mean"], ".2f") for n in series)] for s in steps]
    lines += ["Per step (medians over policies; repeat rate is the mean share of the group's proposals that repeat a looked-up config):", ""]
    lines += table(["step", f"policies behind the medians ({', '.join(series)})", *(f"KL, {n}" for n in series), *(rf"mean \|A\|, {n}" for n in series if n != "AB3"),
                    *(f"effective beta, {n}" for n in series if n != "AB3"), *(f"repeat rate, {n}" for n in series)], rows)
    thin = [(s, [f"{n} {series[n][s]['updates']}" for n in series if (series[n][s].get("updates") or 0) < STEP_MIN_POLICIES]) for s in steps]
    thin = [f"step {s} ({', '.join(x)})" for s, x in thin if x]
    lines += ["The policies column counts the policies whose update each median rests on (a step whose episode had no budget left logs no row). "
              + (f"A median resting on fewer than {STEP_MIN_POLICIES} policies is not to be read: {'; '.join(thin)}." if thin
                 else f"Every median shown rests on at least {STEP_MIN_POLICIES} policies."), ""]
    pairs = []   # (arm, reference and pairing, entry or None, text when there is no entry)
    for name in ("R0", "R1", "R2"):
        a = arms[name]
        pairs += [(name, "AB3 steps30, same training seed and deployment seed p", a["vs_ab3_steps30"]["same_deployment_seed"], "not available"),
                  (name, "AB3 steps30, the policy's mean minus AB3's search at seed p", a["vs_ab3_steps30"]["policy_mean"], "not available"),
                  (name, "untrained reference, same seeds, per policy (the unit)", (a["vs_untrained_ref"] or {}).get("policy"), "not available"),
                  (name, "untrained reference, same seeds, per search", (a["vs_untrained_ref"] or {}).get("search"), "not available")]
        if name == "R0":
            rv = a.get("vs_revin_on_random") or {}
            missing = "not available" if rv else "RevIN-on reference not run"
            pairs += [(name, "RevIN-on random, same seeds, per policy", rv.get("policy"), missing),
                      (name, "RevIN-on random, same seeds, per search", rv.get("search"), missing)]
    rows = [[name, label, _diff(e) if e else missing] for name, label, e, missing in pairs]
    n_intervals = sum(1 for _, _, e, _ in pairs if e)
    lines += [f"Paired differences in ILI held-out AUC ({n_intervals} unadjusted descriptive intervals; arm minus reference, SD units, t 95%, no test; positive is worse):", ""]
    lines += table(["arm", "reference and pairing", "difference (t 95%)"], rows)

    searches = d["design"]["searches_per_policy"]
    ab3_searches = max(1, refs["AB3 steps30"]["searches"] // d["design"]["policies"])
    pairing = (f"on the per-policy seed-p pairing (same training seed, deployment seed p), the matched one, since AB3 has {'one search' if ab3_searches == 1 else f'{ab3_searches} searches'} "
               f"per policy; {{mean}} on the policy-mean pairing, which compares {searches} searches with {ab3_searches}")
    reading = [tied_sentence(arms)]
    r0 = arms["R0"]
    rv = (r0.get("vs_revin_on_random") or {}).get("policy")
    reading.append(f"R0, read three ways (per policy, n = {(r0['vs_ab3_steps30']['same_deployment_seed'] or {}).get('n', 'n/a')}). Against AB3, whose policies these are: "
                   f"{_interval(r0['vs_ab3_steps30']['same_deployment_seed'])} "
                   + pairing.format(mean=_interval(r0["vs_ab3_steps30"]["policy_mean"]))
                   + "; this is the decoding restriction applied to the same policies. "
                   f"Against the untrained model on the same seeds: {_interval((r0['vs_untrained_ref'] or {}).get('policy'))}; this comparison includes what the RevIN-on "
                   f"restriction buys (the best RevIN-off config has regret {b['revin_off']:.2f} SD), and no untrained run restricted to RevIN-on exists, so it does not say "
                   "how R0 compares with the untrained model inside the RevIN-on half. "
                   + (f"Against RevIN-on random search, its matched reference: {_interval(rv)}." if rv else "RevIN-on random search, its matched reference, was not run."))
    floor = refs["AB3 steps30"]["training"].get("effective_beta_floor")
    ab3_kl = refs["AB3 steps30"]["training"].get("kl_window_range")
    for name in ("R1", "R2"):
        t = arms[name]["training"]
        if not t:
            continue
        eff = t.get("effective_beta_median")
        if eff is not None and floor:
            weight = f"a median effective beta of {eff:.3f}, up to {eff / floor:.0f} times AB3's, whose effective weight is known only to be at least {floor:.3f}"
            rng = step_range(arms[name].get("per_step") or {}, "effective_beta_median")
            weight += (f"; per step its median over policies runs from {rng[0]:.3f} to {rng[1]:.3f}, over the steps resting on at least {STEP_MIN_POLICIES} policies" if rng else "")
        else:
            weight = "its effective beta"
        if t["manipulation_check"] == "failed":
            text = (f"{name}: {t['moved']} of {mc['of']} policies moved at least {tau} nats per token from the base model, so the check fails: its ILI result is read as policies held "
                    f"near the base model ({weight}), not as an effect of the repaired estimator.")
        else:
            text = (f"{name}: {t['moved']} of {mc['of']} policies moved at least {tau} nats per token from the base model, so the check passes; its policies still differ from "
                    f"AB3's in the weight of the KL term ({weight}) as well as in the estimator, so a difference is not attributed to the estimator alone.")
            if t.get("kl_window_median") is not None and ab3_kl and t["kl_window_median"] < ab3_kl[0]:
                text += (f" Its median KL over the last five updates ({t['kl_window_median']:.4f}) is below AB3's smallest ({ab3_kl[0]:.4f}), so it is read as policies "
                         "that moved less than every AB3 policy: a lower RevIN-off share or an AUC nearer the untrained model's is then as consistent with less "
                         "movement as with a different direction of movement (critic's re-review of addendum 6, written before any output was read).")
        a = arms[name]
        text += (f" Against AB3: {_interval(a['vs_ab3_steps30']['same_deployment_seed'])} " + pairing.format(mean=_interval(a["vs_ab3_steps30"]["policy_mean"]))
                 + f". Its gap to the untrained model on the same seeds is {_interval((a['vs_untrained_ref'] or {}).get('policy'))} per policy.")
        reading.append(text)
    if spec and all(spec.get(n) and spec[n]["wasted"] and spec[n]["clean"] for n in spec):
        parts = []
        for n, s in spec.items():
            wa, cl = s["wasted"], s["clean"]
            swing = (f", so its effective beta is about {cl['effective_beta_median'] / wa['effective_beta_median']:.0f} times larger on an update without waste "
                     f"({wa['effective_beta_median']:.2f} against {cl['effective_beta_median']:.2f})" if wa["effective_beta_median"] and cl["effective_beta_median"] else "")
            parts.append(f"{n}'s updates whose group had a repeated or invalid proposal have median |A| {wa['median']:.3f} ({wa['updates']} updates), those with none "
                         f"{cl['median']:.3f} ({cl['updates']}){swing}")
        reading.append("|A| is bimodal by waste (the pilot's training.jsonl): " + "; ".join(parts)
                       + ". The effective KL weight therefore swings by about that factor from step to step with the group's waste, and a per-policy mean of |A| sits between the two modes.")
    changes = {"AB3": reward_change(refs["AB3 steps30"]["training"]), **{n: reward_change(arms[n]["training"]) for n in ("R1", "R2") if arms[n]["training"]}}
    shown = {n: v for n, v in changes.items() if v is not None}
    if shown:
        values = ", ".join(f"{n} {v:+.3f}" for n, v in shown.items())
        same = max(shown.values()) - min(shown.values()) <= SAME_SPREAD * max(abs(v) for v in shown.values())
        how = (f"is about the same in all {WORDS.get(len(shown), len(shown))} trained arms ({values}), the drift AB-L's calibration shows for a model that does not learn" if same else
               f"differs across the trained arms ({values}); AB-L's calibration shows the reward also rises within an episode for a model that does not learn, so no value is read as learning")
        moved = []
        if ab3_kl:
            for n in ("R1", "R2"):
                t = arms[n]["training"]
                kls = [p["kl_window"] for p in (t or {}).get("per_policy", []) if p.get("kl_window") is not None]
                if kls:
                    moved.append((n, sum(k < ab3_kl[0] for k in kls), len(kls), min(kls)))
        below = ("; and " + " and ".join(f"{k} of {m} {n} policies" for n, k, m, _ in moved)
                 + f" have a mean KL over their last {w} updates below AB3's smallest ({ab3_kl[0]:.4f}; "
                 + ", ".join(f"{n}'s smallest {lo:.4f}" for n, _, _, lo in moved) + ")") if moved else ""
        reading.append(f"Moved is not learned. The ETTh1 reward's change from the first 5 to the last 5 steps (each policy's mean over its last 5 minus its first 5, "
                       f"median over policies) {how}{below}. Passing the manipulation check says that a policy moved from the base model, not that it learned ETTh1.")
    if arms["R1"]["training"] and arms["R2"]["training"]:
        reading.append("The pilot has no R2-vs-R1 paired row, so it says nothing about the KL type, and the KL type was swapped under the inflated weight "
                       "(both arms carry the centered advantage's effective weight, training table), not at AB3's.")
    reading.append(f"Intervals that exclude zero among the {n_intervals} in the paired table are descriptive, not findings: they are unadjusted, there is no test, "
                   "and this reading was written after the outputs were read.")
    trained = [arms[a]["training"]["policies"] for a in ("R1", "R2") if arms.get(a, {}).get("training")]
    if trained:
        reading.append(f"With {min(trained)} training seeds per trained arm on one source table (ETTh1) and one target (ILI), none of these differences can be separated "
                       "from the luck of the training seeds (addendum 5, \"What this cannot show\").")
    lines += ["Reading (addendum 7, after the critic's review of these outputs; descriptive, no test):", ""]
    lines += [f"* {r}" for r in reading if r] + [""]
    lines += ["Conditions for any sentence of this block to enter the paper (addendum 6): a critic reviews these outputs first; the policy is the unit (n = 10) for every trained arm; "
              f"the wording is limited to \"{wording}\" (addendum 8); and nothing from it is compared with the RTX arms or the baselines. "
              "The critic's review is applied in the reading above, and what the paper may not say is listed in AB3 addendum 7.", ""]
    return lines


def power() -> list[str]:
    d = load("ST-power")
    lines = ["## ST: what each comparison could detect (descriptive)", ""]
    if not d:
        return lines + [MISSING, ""]
    lines += ["Smallest true difference that the test would find with 80% power, with the observed per-arm SDs and the registered Holm size. "
              "An observed difference well below the detectable one is not evidence of no effect. " + t_quantile_note(d) + f" {SCOPE_SHORT} " + provenance_line(d), ""]
    prompted10 = "E3's 10-seed prompted arm against each 30-seed E3 baseline (descriptive, unadjusted; results review R6)"
    groups = {"E3 against random (ILI, SD units)": [], "Picks on fresh seeds (validation MSE)": [], "E4, AB-C, AB-X, AB-P, AB-L": [], prompted10: [],
              "Trends (rank correlation)": [], "E5 (interval half width)": [], "E6 planning (validation MSE)": []}
    for r in d["rows"]:
        name = r["comparison"]
        key = (prompted10 if name.startswith("E3 prompted Qwen (10 seeds") else
               "E5 (interval half width)" if name.startswith("E5") else "E6 planning (validation MSE)" if name.startswith("E6") else
               "Trends (rank correlation)" if "trend" in name else "Picks on fresh seeds (validation MSE)" if " picks: " in name else
               "E4, AB-C, AB-X, AB-P, AB-L" if name.startswith(("E4", "AB-")) else "E3 against random (ILI, SD units)")
        groups[key].append(r)
    for title, rows in groups.items():
        if not rows:
            continue
        lines += [f"{title}:", ""]
        body = []
        for r in rows:
            digits = 4 if "MSE" in r["unit"] else 2
            shown = f"{r['detectable_80']:.{digits}f}" if r.get("detectable_80") is not None else f"half width {r['half_width']:.3f}"
            body.append([r["comparison"], " / ".join(str(x) for x in r["n"]), f"{r['diff']:+.{digits}f}" if r.get("diff") is not None else "", shown,
                         f"{r['detectable_80_t']:.{digits}f}" if r.get("detectable_80_t") is not None else "", str(r["family"]),
                         p3(r["p"]) if r.get("p") is not None else ""])
        lines += table(["comparison", "n", "observed difference", "detectable at 80% (normal, registered)", "with t quantiles (descriptive)", "Holm size", "p"], body)
    return lines


def t_quantile_note(d: dict) -> str:
    """Review B18: how much larger the detectable effects are with t quantiles at the Welch df (descriptive)."""
    ratios = [r["t_ratio"] for r in d["rows"] if r.get("t_ratio")]
    e4 = [r["t_ratio"] for r in d["rows"] if r.get("t_ratio") and r["comparison"].startswith(("E4 family 1", "E4 family 2"))]
    if not ratios:
        return ""
    span = lambda xs: f"{min(xs) - 1:.0%} to {max(xs) - 1:.0%}"
    return ("The detectable column uses the normal approximation that AB3 registered; it is optimistic for small arms. With Student t quantiles at the Welch "
            f"degrees of freedom (next column, descriptive) the detectable differences are {span(ratios)} larger" + (f", and {span(e4)} larger for E4's 10-policy rows" if e4 else "")
            + ". The trends' detectable rho is a Fisher-z approximation, optimistic with tied levels.")


# AB7 addendum 1 (28 Nov, after the critic's review of AB7 and after TOST.json was computed): disclosure and reading only (how the multiple of the
# margin was chosen, how wide it is, which count supports what, bounded rows that exclude zero, repeated picks, the order of events). No test, margin,
# comparison or value of TOST.json changes; the distinct-pick counts are read from the committed run traces that scripts/picks.py scores.
def tost_parts(r: dict) -> tuple[str, str, int | str]:
    """(dataset, method, budget) of a TOST row, from its fields or, when they are absent, its label ('ILI picks: tpe vs random @50')."""
    head, _, tail = r["comparison"].partition(": ")
    budget = r.get("budget")
    if budget is None:
        b = r["comparison"].rsplit("@", 1)[-1]
        budget = int(b) if b.isdigit() else "auc"
    return r.get("dataset") or head.split(" ")[0], r.get("method") or tail.split(" vs ")[0], budget


def margin_needed_text(rows: list[dict]) -> str:
    """The lead of the TOST section: the range of the margin needed per row, picks and AUC, in units of the margin (TOST.json margin_ratio)."""
    parts = []
    picks = [r for r in rows if r["group"] == "a"]
    if picks:
        ratios = [r["margin_ratio"] for r in picks]
        rest = [r["margin_ratio"] for r in picks if not tost_parts(r)[1].startswith("portfolio")]
        text = f"fresh-seed picks {min(ratios):.2f} to {max(ratios):.2f}"
        if rest and len(rest) < len(ratios):
            text += f" ({min(rest):.2f} to {max(rest):.2f} without the {len(ratios) - len(rest)} cross-table portfolio rows)"
        parts.append(text)
    aucs = [r["margin_ratio"] for r in rows if r["group"] == "b"]
    if aucs:
        parts.append(f"ILI held-out AUC {min(aucs):.2f} to {max(aucs):.2f}")
    return ("Margin needed per row, the smallest margin at which the row would be bounded (|difference| plus the 90% Welch half-width), in units of the "
            "registered margin, one pooled seed SD (TOST.json margin_ratio): " + "; ".join(parts) + ". A row is bounded when this is below 1.")


def claims_wins(path: Path | None = None) -> list[dict]:
    """The E3 comparisons whose committed claim is a win after Holm (docs/claims/E3.json, claims_win, written by scripts/replay.py)."""
    path = path or ROOT / "docs" / "claims" / "E3.json"
    return [c for c in json.loads(path.read_text())["claims"] if c.get("claims_win")] if path.is_file() else []


def welch90(a: list[float], b: list[float]) -> dict:
    """The 90% Welch interval of mean(a) - mean(b) and the margin needed for it to be bounded (|difference| plus the half-width), as tost.py computes them."""
    import numpy as np

    sa, sb = (dict(n=len(x), mean=float(np.mean(x)), sd=float(np.std(x, ddof=1))) for x in (a, b))
    w = welch(sa, sb, q=0.95)
    return {**w, "needed": abs(w["diff"]) + (w["high"] - w["diff"])}


def tost_width_text(rows: list[dict], robust: dict | None, wins: list[dict]) -> str | None:
    """Critic's AB7 review, item 2b: how wide the margin is, against E3's ILI method spread, the one E3 win after Holm and random's own pick regret."""
    s = ((robust or {}).get("tables") or {}).get("ILI_T24", {}).get("summary") or {}
    auc_margin = next((r["margin_sd"] for r in rows if r["group"] == "b" and "margin_sd" in r), None)
    if not s or auc_margin is None:
        return None
    auc = {m: v["auc"]["mean"] for m, v in s.items() if "auc" in v}
    lo, hi = min(auc, key=auc.get), max(auc, key=auc.get)
    text = (f"The margin is wide. The {auc_margin:.1f} SD AUC margin is wider than the whole spread of E3's {len(auc)} ILI methods' held-out AUC "
            f"({auc[lo]:.2f}, {lo}, to {auc[hi]:.2f}, {hi}: {auc[hi] - auc[lo]:.2f} SD; ST-robust.json, from E3's runs)")
    for c in wins:
        w, src = welch90(c["a_values"], c["b_values"]), c.get("source", {})
        m, base = src.get("method"), src.get("baseline")
        gap = f"; {m}'s AUC gap over {base} is {auc[m] - auc[base]:+.2f} SD" if m in auc and base in auc else ""
        inside = "would itself count as bounded" if w["needed"] < auc_margin else "would not be bounded"
        which = "the one E3 comparison that claims" if len(wins) == 1 else f"one of the {len(wins)} E3 comparisons that claim"
        text += (f", and it contains {c['name']}, {which} a win after Holm ({w['diff']:+.2f} SD of held-out regret, docs/claims/E3.json"
                 f"{gap}): at this margin that effect {inside} (90% Welch interval [{w['low']:+.2f}, {w['high']:+.2f}], margin needed {w['needed']:.2f} SD)")
    text += "."
    r100 = (s.get("random") or {}).get(str(BUDGETS[-1]), {}).get("mean")
    pick_margin = next((r["margin_sd"] for r in rows if r["group"] == "a" and "margin_sd" in r), None)
    if r100 and pick_margin:
        text += (f" The pick margin, {pick_margin:g} pooled seed SD, is {pick_margin / r100:.0%} of random search's own held-out pick regret at budget {BUDGETS[-1]} on ILI "
                 f"({r100:.2f} SD in E3). A bounded row rules out only a difference larger than one seed SD.")
    return text


def tost_counts_text(rows: list[dict], alpha: float) -> str:
    """Critic's AB7 review, item 2c: which count supports what, Holm counts per table and budget, and the prompted-Qwen pick rows."""
    picks = [r for r in rows if r["group"] == "a"]
    if not picks:
        return ""
    cells: dict[tuple[str, int | str], list[int]] = {}
    for r in picks:
        ds, _, b = tost_parts(r)
        c = cells.setdefault((ds, b), [0, 0, 0])
        c[0], c[1], c[2] = c[0] + 1, c[1] + bool(r["equivalent"]), c[2] + bool(r["equivalent_holm"])
    order = sorted(cells, key=lambda k: ([ds for ds, _ in cells].index(k[0]), str(k[1]).zfill(4)))
    text = (f"Which count supports what. Unadjusted, {sum(c[1] for c in cells.values())} of {len(picks)} pick rows are bounded at alpha {alpha}: each is a "
            f"statement about that row alone, with no correction for the {len(picks)} rows. After Holm over the {len(picks)} rows of the group, "
            f"{sum(c[2] for c in cells.values())} are bounded: that is the reading for any sentence that names a row or a set of rows. By table and budget "
            "(bounded unadjusted / after Holm, of the rows in the cell): " + "; ".join(f"{ds} @{b} {cells[(ds, b)][1]} / {cells[(ds, b)][2]} of {cells[(ds, b)][0]}"
                                                                                 for ds, b in order) + ".")
    qwen = [r for r in picks if tost_parts(r)[1] == "qwen_prompted"]
    if qwen:
        held = sum(bool(r["equivalent_holm"]) for r in qwen)
        text += ((" No prompted-Qwen pick row is bounded after Holm" if held == 0 else f" {held} of {len(qwen)} prompted-Qwen pick rows are bounded after Holm")
                 + f" ({sum(bool(r['equivalent']) for r in qwen)} of {len(qwen)} unadjusted; {qwen[0]['n'][0]} prompted searches against {qwen[0]['n'][1]} random ones).")
    aucs = [r for r in rows if r["group"] == "b"]
    if aucs:
        text += (f" ILI AUC (Holm over its {len(aucs)} rows): {sum(bool(r['equivalent']) for r in aucs)} bounded unadjusted, "
                 f"{sum(bool(r['equivalent_holm']) for r in aucs)} after Holm.")
    return text


def tost_gain_text(rows: list[dict]) -> str:
    """Critic's AB7 review, item 2d: bounded rows whose 90% interval excludes zero (lower is better, so high < 0 is in the method's favour)."""
    def fmt(r: dict) -> str:
        digits = 4 if r["group"] == "a" else 2
        return (f"{r['comparison']} {r['diff']:+.{digits}f} [{r['low']:+.{digits}f}, {r['high']:+.{digits}f}] "
                f"(bounded after Holm: {'yes' if r['equivalent_holm'] else 'no'})")

    favour = [r for r in rows if r["equivalent"] and r["high"] < 0]
    against = [r for r in rows if r["equivalent"] and r["low"] > 0]
    text = "Bounded does not mean no gain. " + (
        f"{len(favour)} bounded rows have a 90% interval that excludes zero in the method's favour (lower than its comparator): " + "; ".join(map(fmt, favour)) + "."
        if favour else "No bounded row's 90% interval excludes zero in the method's favour.")
    if against:
        text += f" {len(against)} bounded rows exclude zero against the method: " + "; ".join(map(fmt, against)) + "."
    return text


def incumbent_at(trace: list, budget: int) -> str | None:
    """The incumbent of a (spent, config id) trace at ``budget`` epochs, as leaguetst.search.replay.regret_from_trace reads it."""
    cid = None
    for spent, c in trace:
        if spent > budget:
            break
        cid = c
    return cid


def search_runs(setting_name: str) -> list[dict]:
    """Every committed search run of a setting, the runs scripts/picks.py setting_runs reads (results/search/<item>/<setting>/*_runs.jsonl)."""
    runs = []
    for path in sorted((ROOT / "results" / "search").glob(f"*/{setting_name}/*_runs.jsonl")):
        runs += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return runs


def distinct_picks(rows: list[dict], runs_of=None) -> dict[str, tuple[int, int] | None]:
    """Critic's AB7 review, item 2e: distinct configs among a pick row's picks (method, random), from the incumbents of the committed run traces at the
    row's budget; None when the number of picks differs from the row's n (so the count would not describe the values tost.py used)."""
    from common import FULL_RUN_EPOCHS, setting

    runs_of = runs_of or (lambda ds: search_runs(setting(ds)))
    cache: dict[str, dict[tuple[str, int], list[str | None]]] = {}
    out: dict[str, tuple[int, int] | None] = {}
    for r in rows:
        if r["group"] != "a" or "dataset" not in r:
            continue
        ds, method, b = tost_parts(r)
        if ds not in cache:
            cells: dict[tuple[str, int], list[str | None]] = {}
            budgets = {tost_parts(x)[2] for x in rows if x["group"] == "a" and tost_parts(x)[0] == ds}
            for run in runs_of(ds):
                for budget in budgets:
                    cells.setdefault((run["method"], budget), []).append(incumbent_at(run["trace"], budget * FULL_RUN_EPOCHS))
            cache[ds] = cells
        a, ref = cache[ds].get((method, b), []), cache[ds].get((r.get("baseline", "random"), b), [])
        ok = [len(a), len(ref)] == list(r["n"]) and None not in a and None not in ref
        out[r["comparison"]] = (len(set(a)), len(set(ref))) if ok else None
    return out


def repeated_picks_text(rows: list[dict], distinct: dict[str, tuple[int, int] | None]) -> str:
    text = ("Repeated picks share one value. A pick's fresh value is the mean of its config's two fresh-seed runs, one value per config (scripts/picks.py "
            "fresh_values, as tost.py reads it), so search seeds that pick the same config contribute the same number: a cell's n values are not n independent "
            "draws, the Welch standard error is too small, and every pick interval and TOST p here is optimistic by an amount not estimated.")
    known = {r["comparison"]: (tost_parts(r), r["n"], distinct[r["comparison"]]) for r in rows if distinct.get(r["comparison"])}
    if not known:
        return text + " The distinct picks per cell are not shown (the run traces were not read or do not match the rows' n)."
    plain = {k: v for k, v in known.items() if not v[0][1].startswith("portfolio")}
    port = {k: v for k, v in known.items() if v[0][1].startswith("portfolio")}
    text += (" The 'distinct picks' column counts the distinct configs among a cell's picks (method / random), from the incumbents of the committed run "
             "traces under results/search/ that picks.py scores (the counts of picks equal the table's n)")
    def share(v: tuple, side: int) -> float:
        return v[2][side] / v[1][side]

    def span(group: dict, side: int) -> str:
        return f"{min(share(v, side) for v in group.values()):.0%} to {max(share(v, side) for v in group.values()):.0%}"

    if plain:
        fewest = min(share(v, 0) for v in plain.values())
        names = [f"{ds} {m} @{b}, {c[0]} of {n[0]}" for (ds, m, b), n, c in plain.values() if share(((ds, m, b), n, c), 0) == fewest]
        text += f": distinct configs are {span(plain, 0)} of the picks on the method side of the non-portfolio rows (fewest: {'; '.join(names)})"
    if port:
        text += f", {span(port, 0)} for the cross-table portfolios"
    return text + f", and {span(known, 1)} for random."


def git_out(*args: str) -> str | None:
    """Output of a read-only git command in the repository, or None when git or the revision is unavailable."""
    import subprocess

    try:
        res = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return res.stdout.strip() or None if res.returncode == 0 else None


def tost_order_text(d: dict, git=None) -> str:
    """Critic's AB7 review, item 2g: the amendment's and the output's commit times, and what the order of events rests on."""
    git = git or git_out
    rev = d.get("provenance", {}).get("git_hash", "")
    amendment = (git("log", "--format=%H", "-S## Amendment AB7, part 1", "--", "docs/prereg_ablations.md") or "").split()
    added = (git("log", "--diff-filter=A", "--format=%H", "--", "results/ablations/TOST.json") or "").split()
    t_rev, t_out = (git("show", "-s", "--format=%cI", c) if c else None for c in (rev, added[-1] if added else ""))
    text = "Order of events. "
    if amendment and t_rev and t_out:
        same = amendment[-1] == rev
        gap = (when(t_out) - when(t_rev)).total_seconds()
        text += (f"TOST.json's git hash ({rev[:7]}) {'is' if same else 'is not'} the commit that added the AB7 part 1 amendment"
                 f"{'' if same else f' ({amendment[-1][:7]})'}, and the commit that added TOST.json ({added[-1][:7]}) follows it by {gap:.0f} s of commit time. ")
    return text + ("tost.py refuses to run when scripts/ or leaguetst/ has uncommitted changes (the dirty-tree guard), so the output was computed from the "
                   "committed script and margins; that no TOST value was computed or seen before the amendment was committed rests on the author's attestation "
                   "and that guard, not on an independent timestamp.")


def scout_quote(row: str = "S1", path: Path | None = None) -> str | None:
    """The strategy scout's stated reason for the one-SD multiple (docs/strategy_scout_2026-11-27.md, its S1 row), quoted from the file."""
    import re

    path = path or ROOT / "docs" / "strategy_scout_2026-11-27.md"
    line = next((x for x in (path.read_text().splitlines() if path.is_file() else []) if x.startswith(f"| {row} |")), "")
    m = re.search(r"reachable given[^;|]*", line)
    return m.group(0).strip() if m else None


def tost_section() -> list[str]:
    """AB7 part 1 (S1): equivalence bounds for the registered nulls (results/ablations/TOST.json), post hoc and secondary."""
    d = load("TOST")
    lines = ["## ST: equivalence bounds for the registered nulls (TOST; post hoc, AB7 part 1)", ""]
    if not d:
        return lines + ["Not computed: results/ablations/TOST.json is absent (scripts/ablations/tost.py, registered in amendment AB7 part 1).", ""]
    m, rows = d["margins"], d["rows"]
    lines += [margin_needed_text(rows), ""]
    width = tost_width_text(rows, load("ST-robust"), claims_wins())
    if width:
        lines += [width, ""]
    quote = scout_quote()
    lines += [f"Status: {d['status']}. Each row asks one question: is the method's mean within a fixed margin of its comparator's? "
              f"Two one-sided Welch t tests at alpha {d['alpha']} (TOST; p is the larger of the two), shown as the 90% Welch interval. "
              "A row is bounded when that interval lies inside (-margin, +margin), which means only: the method is within one pooled seed SD "
              "of its comparator at that budget. It does not mean the two perform the same, and a row that is not bounded is not evidence of a "
              "difference; it says the data cannot place the difference inside the margin. The margins were fixed in the amendment, before computation. Their anchor, "
              f"the A18 pooled seed SD, is external to these data: {m.get('ILI picks (validation MSE)', float('nan')):.4f} MSE for the ILI picks, "
              f"{m.get('ETTh1 picks (validation MSE)', float('nan')):.4f} MSE for the ETTh1 picks, {m.get('ILI AUC (pooled seed-SD units)', 1.0):.1f} SD for AUC. "
              "Their multiple, one SD, is not: the strategy scout chose it after the registered differences and their detectable effects had been seen "
              "(docs/strategy_scout_2026-11-27.md, S1" + (f': "{quote}"' if quote else "") + "). "
              "Holm over all rows of each group is the conservative reading, and the one to use for any named row. Secondary and post hoc; not a claim "
              f"under CLAUDE.md rule 6 and never an RQ1 claim. ETTh1 pick rows are on fresh seeds 4001 and 4002, not the in-sample replay; AUC rows are ILI held-out. {SCOPE_SHORT} " + provenance_line(d), ""]
    lines += [x for t in (tost_counts_text(rows, d["alpha"]), tost_gain_text(rows)) if t for x in (t, "")]
    distinct = distinct_picks(rows)
    lines += [repeated_picks_text(rows, distinct), "", tost_order_text(d), ""]
    header = ["comparison", "n", "difference (90% Welch)", "margin", "TOST p", "bounded", "Holm p", "bounded after Holm", "margin needed (ratio)"]
    for group, title in (("a", "Picks on fresh seeds against random (validation MSE; margin one pooled seed SD)"),
                         ("b", "ILI held-out AUC (pooled seed-SD units; margin 1.0 SD)")):
        group_rows = [r for r in rows if r["group"] == group]
        if not group_rows:
            continue
        digits = 4 if group == "a" else 2
        body = [[r["comparison"], " / ".join(str(x) for x in r["n"]), f"{r['diff']:+.{digits}f} [{r['low']:+.{digits}f}, {r['high']:+.{digits}f}]",
                 f"{r['margin']:.{digits}f}", p3(r["p"]), "yes" if r["equivalent"] else "no", p3(r["p_holm"]), "yes" if r["equivalent_holm"] else "no",
                 f"{r['margin_needed']:.{digits}f} ({r['margin_ratio']:.2f})"]
                + ([" / ".join(map(str, distinct[r["comparison"]])) if distinct.get(r["comparison"]) else "-"] if group == "a" else []) for r in group_rows]
        bounded, after = sum(r["equivalent"] for r in group_rows), sum(r["equivalent_holm"] for r in group_rows)
        lines += [f"{title}: {bounded} of {len(group_rows)} rows bounded at alpha {d['alpha']}, {after} after Holm.", ""] + \
            table(header + (["distinct picks (method / random)"] if group == "a" else []), body)
    return lines


def robustness() -> list[str]:
    d = load("ST-robust")
    lines = ["## ST: robust checks (descriptive)", ""]
    if not d:
        return lines + [MISSING, ""]
    lines += [f"Interquartile mean of regret and probability of improvement over random search, 95% bootstrap intervals over search seeds within arms. {SCOPE_SHORT} " + provenance_line(d), ""]
    for dataset, _ in SETTINGS:
        t = d["tables"][setting(dataset)]
        share = t["summary"]["random"]["heldout_share"] if "heldout_share" in t["summary"]["random"] else {}
        rows = [[m, f"{p['iqm_sd']['50']:.2f} [{p['iqm_low']['50']:.2f}, {p['iqm_high']['50']:.2f}]",
                 f"{p['pi']['25']:.2f} [{p['pi_low']['25']:.2f}, {p['pi_high']['25']:.2f}]", f"{p['pi']['50']:.2f} [{p['pi_low']['50']:.2f}, {p['pi_high']['50']:.2f}]",
                 f"{t['summary'][m]['50_raw_mse']['mean']:.4f}"] for m, p in sorted(t["profiles"].items(), key=lambda kv: kv[1]["iqm_sd"]["50"])]
        note = f" (held-out share of incumbents, random search: {', '.join(f'@{b} {v:.0%}' for b, v in share.items())})" if share and dataset == "ETTh1" else ""
        lines += [f"{dataset}{f' ({NO_CLAIM})' if dataset == 'ETTh1' else ''}{note}:", ""]
        lines += table(["method", "IQM regret @50 (SD)", "P(improvement) @25", "P(improvement) @50", "mean regret @50 (raw MSE)"], rows)
    mad = d["tables"]["ETTh1_T336"]["mad"]
    pooled = d["tables"]["ETTh1_T336"]["pooled_sd"]
    lines += [f"ETTh1 ({NO_CLAIM}) with the robust seed SD: {mad['sd']:.5f} against the pooled {pooled:.5f} (ratio {mad['ratio_to_pooled']:.2f}). Replayed with the robust SD as noise and unit, AUC: "
              + ", ".join(f"{m} {v['mean']:.2f}" for m, v in sorted(mad["auc_sd"].items(), key=lambda kv: kv[1]["mean"])) + ".", ""]
    return lines


def rq3() -> list[str]:
    d = load("RQ3")
    lines = ["## RQ3: which design choices matter (descriptive)", ""]
    if not d:
        return lines + [MISSING, ""]
    lines += [f"{SCOPE_SHORT} " + provenance_line(d), ""]
    fields = sorted(next(iter(d["tables"].values()))["main_effect_share"])
    ili, ett = d["tables"]["ILI_T24"]["main_effect_share"], d["tables"]["ETTh1_T336"]["main_effect_share"]
    lv = d["cross_table"]["level_means"]
    c2 = {d2: d["tables"][d2]["conditional_share"] for d2 in ("ILI_T24", "ETTh1_T336")}
    lines += ["Marginal shares are registered; conditional shares (what a field adds to a model that has the other seven) are exploratory.", ""]
    lines += table(["field", "ILI marginal / conditional", f"ETTh1 marginal / conditional ({NO_CLAIM})", "best level on ILI", f"best level on ETTh1 ({NO_CLAIM})", "same"],
                   [[f, f"{ili[f]:.3f} / {c2['ILI_T24'][f]:.3f}", f"{ett[f]:.3f} / {c2['ETTh1_T336'][f]:.3f}", lv[f]["best_level"]["ILI"], lv[f]["best_level"]["ETTh1"], "yes" if lv[f]["same_best_level"] else "no"]
                    for f in sorted(fields, key=lambda f: -(ili[f] + ett[f]))])
    for dataset, _ in SETTINGS:
        t = d["tables"][setting(dataset)]
        top = sorted(t["interaction_increment"].items(), key=lambda kv: -kv[1])[:5]
        noise = t.get("seed_noise_share_of_config_means")
        by_seed = t.get("interaction_increment_by_seed")
        extra = ""
        if noise is not None:
            extra += f" Seed noise (after removing each seed's common shift) is {noise:.0%} of the variance of the config means, so 1 - that is a ceiling for any model of them; the additive model explains {t['additive_r2']:.0%} and all pairs {t['all_pairs_r2']:.0%} in-sample, "
            h = t["held_seed_r2"]
            extra += f"but on a held-out seed the additive model explains {h['additive']['mean']:.0%} and all pairs {h['all_pairs']['mean']:.0%}, so part of the pair increments fits seed noise."
        if by_seed:
            ranges = [(k, min(v[k] for v in by_seed.values()), max(v[k] for v in by_seed.values())) for k in [k for k, _ in sorted(t["interaction_increment"].items(), key=lambda kv: -kv[1])[:5]]]
            extra += " The five largest increments per single seed (min to max): " + ", ".join(f"{k} {lo:.3f} to {hi:.3f}" for k, lo, hi in ranges) + "."
        lines += [f"{dataset}{f' ({NO_CLAIM})' if dataset == 'ETTh1' else ''}: the additive model explains {t['additive_r2']:.3f} of the variance of the config means and all pairwise interactions "
                  f"{t['all_pairs_r2']:.3f}. Largest pair increments: " + ", ".join(f"{k} {v:.3f}" for k, v in top) + "." + extra, ""]
    c = d["cross_table"]
    lines += [f"Agreement of the field shares across the two tables: Spearman {c['share_spearman']:.2f}, Kendall {c['share_kendall']:.2f} (marginal shares, 8 fields); "
              f"Spearman {c['conditional_share_spearman']:.2f} for the conditional shares (the share a field adds to a model that has the others). Marginal shares and best levels come from an unbalanced set, "
              "so a best level can flip when the other fields are held fixed.", ""]
    r = d["revin"]
    lines += [f"RevIN on ETTh1 ({NO_CLAIM}), validation only, {r['pairs']} twin pairs: the RevIN-off advantage is {ci(r['epochs_30']['off_advantage'], 4)} at 30 epochs and "
              f"{ci(r['epochs_100']['off_advantage'], 4)} at 100 epochs (ratio {r['shrinkage_30_to_100']['ratio_of_means']:.2f}; change {ci(r['shrinkage_30_to_100']['mean_change'], 4)}); "
              f"off is better in {r['epochs_30']['share_pairs_off_better']:.0%} and {r['epochs_100']['share_pairs_off_better']:.0%} of pairs. Share of RevIN-on runs whose best epoch is the last one: "
              f"{r['epochs_30']['on_configs_best_epoch_at_cap']:.0%} at 30 epochs, {r['epochs_100']['on_configs_best_epoch_at_cap']:.0%} at 100. {r['caveat']}. By validation month at 100 epochs: "
              + ", ".join(f"{x:.4f}" for x in r["epochs_100"]["off_advantage_by_month"]) + " (prediction file, 30 epochs, all 1,184 pairs: "
              + ", ".join(f"{x:.4f}" for x in r["prediction"]["off_advantage_by_month"]) + "). The test part stays with Diya's single evaluation.", ""]
    return lines


def baseline_reading(d: dict) -> dict:
    """Results re-review N4: per baseline, the arms whose unadjusted interval lies below it, Holm survivors, and the Holm losses by arm kind."""
    base = d.get("baseline_order") or list(d["baselines"])
    rows = d["rows"]
    grpo = lambda arm: "grpo" in arm.lower()
    below = {b: sorted(r["arm"] for r in rows if r["beats_interval"] and r["baseline"] == b) for b in base}
    held = {b: sorted(r["arm"] for r in rows if r["beats_holm"] and r["baseline"] == b) for b in base}
    worse = [r for r in rows if r["worse_holm"]]
    return {"base": base, "never": [b for b in base if not below[b]], "below": {b: a for b, a in below.items() if a}, "held": {b: a for b, a in held.items() if a},
            "worse": len(worse), "worse_grpo": sum(grpo(r["arm"]) for r in worse), "worse_prompted": sum(not grpo(r["arm"]) for r in worse), "n": len(rows)}


def baseline_sentences(d: dict) -> str:
    x = baseline_reading(d)
    # per arm, not per baseline: an arm below a baseline only on its unadjusted interval is listed even when another arm survives Holm against it
    unadjusted_only = {b: rest for b, a in x["below"].items() if (rest := [arm for arm in a if arm not in x["held"].get(b, [])])}
    text = f"No arm's unadjusted interval lies below {', '.join(x['never'])}. " if x["never"] else ""
    if unadjusted_only:
        text += ("On unadjusted intervals only: " + "; ".join(f"{', '.join(a)} below {b}" for b, a in unadjusted_only.items())
                 + "; none of these survives Holm. ")
    if x["held"]:
        text += "After Holm, arms beat: " + "; ".join(f"{b} (by {', '.join(a)})" for b, a in x["held"].items()) + ". "
    return text + (f"{x['worse']} of {x['n']} comparisons are Holm-rejected in the baseline's favour: {x['worse_grpo']} with a GRPO arm and "
                   f"{x['worse_prompted']} with a prompted arm.")


def vs_baselines() -> list[str]:
    """Exploratory, post hoc: every LLM arm against every required baseline (results/ablations/LLM-vs-baselines.json)."""
    d = load("LLM-vs-baselines")
    lines = ["## Exploratory: every LLM arm against the required baselines (post hoc)", ""]
    if not d:
        return lines + [MISSING, ""]
    rows = d["rows"]
    lines += [f"Asked for on 26 Nov, after every LLM result had been seen; nothing here is registered and no claim rests on it. ILI held-out AUC, pooled seed-SD units, "
              f"lower is better; each cell is the arm minus the baseline ({WELCH}; negative: the arm searched better). Holm is applied over all {d['comparisons']} "
              "comparisons as a conservative reading; * marks a Holm rejection. The arms ran on different cards with 10 or 30 seeds, and no seed is paired across cards. "
              f"{TRANSFER_SCOPE} {SCOPE_SHORT} " + provenance_line(d), ""]
    base = d.get("baseline_order") or list(d["baselines"])
    lines += table(["baseline", "ILI held-out AUC (t 95%)"], [[b, ci(d["baselines"][b])] for b in base])
    cell = {(r["arm"], r["baseline"]): r for r in rows}
    lines += table([f"arm (cells: arm minus baseline, {WELCH})", "AUC (t 95%)", *base],
                   [[a, ci(v), *(f"{cell[(a, b)]['diff']:+.2f} [{cell[(a, b)]['low']:+.2f}, {cell[(a, b)]['high']:+.2f}]" + ("*" if cell[(a, b)]["reject"] else "") for b in base)]
                    for a, v in sorted(d["arms"].items(), key=lambda kv: kv[1]["mean"])])
    det = [r for r in (load("ST-power") or {}).get("rows", []) if r["comparison"].startswith("E3 prompted Qwen (10 seeds")]
    lines += [baseline_sentences(d) + f" The arm with the lowest mean AUC is {d['best_arm']}."
              + (f" With 10 seeds, E3's prompted arm could detect differences of {min(r['detectable_80'] for r in det):.2f} to {max(r['detectable_80'] for r in det):.2f} SD "
                 "against the 30-seed E3 baselines at 80% power (common.detectable with the observed SDs, one comparison each; descriptive, ST section), so a "
                 "difference not detected is not shown to be absent." if det else ""), ""]
    return lines


def rtx_glance(g: dict) -> list[str]:
    """The RTX families for the summary: the policy-level step result first, then each test with its scope (review B2 to B5, B11, B12)."""
    fams = g["families"]
    tests = {name: (fam, v) for fam in ("AB-P", "AB-G") for name, v in fams[fam]["tests"].items()}
    power_rows = (load("ST-power") or {}).get("rows", [])
    detect = lambda fam, name: next((r["detectable_80"] for r in power_rows if r["comparison"].startswith(f"{fam} {name} on the RTX")), None)
    decision = lambda v: f"Holm p {pfmt(v['p_holm'])}, {'rejected' if v['reject'] else 'not rejected'}"
    rec, cmp = record_of()
    if rec:
        mism = record_mismatches(g, rec)
        n_dis = len((cmp or {}).get("disagreements") or [])
        record = ((f"; equal to the result of record, LLM-registered.json (llm_registered.py under Diya's AB4, 2ab2996; the two AB4 registrations made one by AB6)"
                   if not mism else f"; differs from the result of record, LLM-registered.json, in {len(mism)} field{'' if len(mism) == 1 else 's'} (RTX section; the record stands)")
                  + (f". The record's three-way comparison (LLM-registered_comparison.json): {cmp['fields_compared']} fields against LLM-rtx.json, "
                     f"verify_rtx/ab4/recompute_ab4.json and rtx/RTX_tests.json, {n_dis} disagreement{'' if n_dis == 1 else 's'}, Monte Carlo p within "
                     f"{cmp.get('p_tolerance_monte_carlo', MC_TOLERANCE)}" if cmp else ""))
    else:
        record = "; not of record: the computation of record named by Diya's AB4 (2ab2996), LLM-registered.json, is not yet computed"
    head = ("* Registered LLM ablations on Soumitra's RTX (AB2; Soumitra's AB4, 15db163), Anirudh's independent computation, "
            + ("complete" if g["final"] and not any(fams[f]["missing"] for f in fams) else "final by AB1's deadline" if g["final"] else "provisional")
            + record
            + ". " + ("A verifier recomputed these values independently and they agree (docs/verdicts/ablations_rtx_reviews.md). " if verified(g) else "Not verified at this pin. ")
            + "Secondary tests, not claims under CLAUDE.md rule 6.")
    out = [head]
    pl = fams["AB-G"].get("exploratory_policy_level")
    steps = tests.get("steps trend")
    if pl and steps:
        u, dose = pl["trained_vs_untrained"], pl["dose"]
        trained = [f"{k} steps {v['mean']:.2f}" for k, v in by_level(steps[1]) if float(k) > 0]
        lead = ("no dose-response is detected" if dose["p_sign_flip"] > 0.05 else "a per-policy dose correlation is detected") + \
            f" across 30, 60 and 120 steps ({', '.join(trained)} SD; per-policy sign-flip p {dose['p_sign_flip']:.3f}, analysis (ii))."
        gap = (f" Policies trained on ETTh1 are {u['diff']:+.2f} SD [{u['low']:+.2f}, {u['high']:+.2f}] {'worse' if u['diff'] > 0 else 'better'} on ILI than the untrained model "
               f"({WELCH}; permutation p {pfmt(u['p'])}, analysis (i); (i) and (ii) are registered secondary in Diya's AB4, 2ab2996, and exploratory in Soumitra's, 15db163).")
        v = steps[1]
        trend = (f" The registered step trend (rho {v['rho']:+.2f}, {decision(v)}) is reported as registered, with a p that is anti-conservative because the levels are nested "
                 "(the trained levels share seeds and are prefixes of each other up to GPU nondeterminism).")
        out.append(f"  * Steps (AB-G): {lead}{gap}{trend}")
    elif steps:
        v = steps[1]
        out.append(f"  * Steps (AB-G): ILI held-out AUC {trend_words('steps trend', v)} SD (rho {v['rho']:+.2f}, {decision(v)}; p anti-conservative, nested levels).")
    if "scale trend" in tests:
        fam, v = tests["scale trend"]
        det = detect(fam, "scale trend")
        e = {n: etth1_auc(g, k) for k, n in (("0.5B", "0.5B"), ("ref", "1.5B"), ("3B", "3B")) if etth1_auc(g, k)}
        order = ", ".join(f"{k} {x['mean']:.2f}" for k, x in sorted(e.items(), key=lambda kv: kv[1]["mean"]))
        way = "a larger model gave a higher, that is worse," if v["rho"] > 0 else "a larger model gave a lower, that is better,"
        out.append(f"  * Scale (AB-P): on ILI, for these three Qwen2.5 checkpoints and this prompt, {way} AUC ({trend_words('scale trend', v)} SD; rho {v['rho']:+.2f}, {decision(v)}"
                   + (f", could detect |rho| of about {det:.2f}" if det else "") + "); size is not isolated."
                   + (f" On ETTh1 ({NO_CLAIM}) the order by AUC is {order}." if order else ""))
    if "anon vs ref_local" in tests:
        fam, v = tests["anon vs ref_local"]
        ph = programme_row("AB-P", "anon vs ref_local")
        ea, er = etth1_auc(g, "anon"), etth1_auc(g, "ref")
        out.append(f"  * Anonymised prompt (AB-P): on ILI, for this prompt, {v['diff']:+.2f} SD [{v['low']:+.2f}, {v['high']:+.2f}] against ref ({WELCH}; {decision(v)} within AB-P"
                   + (f"; over all {ph['size']} registered ablation tests, exploratory and post hoc, Holm p {pfmt(ph['programme_p_holm'])}, {'rejected' if ph['programme_reject'] else 'not rejected'}" if ph else "")
                   + "). The arm renames the fields and drops their descriptions, which also changes the decoding trie, so it does not isolate prior knowledge of the names."
                   + (f" On ETTh1 ({NO_CLAIM}) anon {ea['mean']:.2f} against ref {er['mean']:.2f}." if ea and er else ""))
    if "repair vs ref_local" in tests:
        fam, v = tests["repair vs ref_local"]
        rep = (g.get("diagnostics_ILI") or {}).get("prompted repair")
        out.append(f"  * Repair (AB-P): {v['diff']:+.2f} SD [{v['low']:+.2f}, {v['high']:+.2f}] against ref ({WELCH}; {decision(v)})"
                   + (f"; it decodes without the constraint, and {rep['repaired_rate']:.0%} of its proposals were over the parameter cap and replaced by the nearest "
                      "feasible unseen config, so it measures that combination." if rep else "."))
    if "KL trend" in tests:
        fam, v = tests["KL trend"]
        det = detect(fam, "KL trend")
        out.append(f"  * KL weight (AB-G): ILI held-out AUC {trend_words('KL trend', v)} SD (rho {v['rho']:+.2f}, {decision(v)}" + (f", could detect |rho| of about {det:.2f}" if det else "") + ").")
    missing = [name for fam in ("AB-P", "AB-G") for name in fams[fam]["missing"]]
    if missing:
        out.append(f"  * Missing, counted as not rejected: {', '.join(missing)}.")
    return out


def compute_glance() -> list[str]:
    d = load("compute")
    if not d:
        return []
    parts = [f"{t['card']} {t['kind']} {t['hours']:.1f} h" for t in d["totals"]]
    return ["* Compute (descriptive): recorded hours per card, summed from the run and training records: " + "; ".join(parts)
            + ". Equal target epochs are not equal compute: GRPO also trained on the source table, and the CPU replays record no time (Compute section)."]


def glance() -> list[str]:
    """The main readings, each built from the result files."""
    lines = ["## At a glance", ""]
    q, x, c, n, r, a, g, w = (load(k) for k in ("AB-Q", "AB-X", "AB-C", "AB-L-null", "AB-R", "RQ3", "LLM", "ST-power"))
    lines.append(f"* Scope of everything below: {SCOPE_SHORT} Every test here is secondary to the primary endpoints and none is a claim under CLAUDE.md rule 6 "
                 "(Welch t intervals and permutation p, no paired block-bootstrap interval, no gate). ETTh1 values are in-sample (one seed per config), so no claim rests on them.")
    if q:
        s, h = q["separation"], q["holdout"]["methods"]
        noise_free_gap = s["tpe"]["noise_free_diff_vs_random"]
        clear = [m for m in h if m != "random" and h[m]["diff_vs_random"]["high"] < 0]
        named = ", ".join(f"{m} {h[m]['diff_vs_random']['mean']:+.2f} [{h[m]['diff_vs_random']['low']:+.2f}, {h[m]['diff_vs_random']['high']:+.2f}]" for m in clear) or "none"
        e3 = s["tpe"]["e3_diff_vs_random"]
        per = h["tpe"]["diff_by_held_seed"]
        lines.append(f"* Noise-free lookups: searching and scoring on the same 3-seed means, TPE beats random by {noise_free_gap:+.2f} SD in AUC ({s['tpe']['noise_free_prob_better_than_random']:.0%} of seed pairs); "
                     f"with E3's noisy lookups its held-out gap is {e3:+.2f} SD ({s['tpe']['e3_prob_better_than_random']:.0%}). So removing noise does not widen TPE's margin. "
                     f"With lookups from two seeds scored on the third, TPE's difference per held seed is {', '.join(f'{v:+.2f}' for v in per.values())} SD (interval over search seeds only; by budget 100 its 30 runs hold few distinct configs; the in-sample gap of the same hold-out runs is {h['tpe']['in_sample_diff_vs_random']['mean']:+.2f} SD). "
                     "AB-Q neither supports nor refutes that seed noise explains the null on fresh seeds. (AB-Q; the hold-out is exploratory)")
    if w:
        nulls = [v for v in w["rows"] if v["comparison"].startswith(("E4 family 1", "E4 family 2")) and "REJECTED" not in v.get("note", "")]
        rejected = [v for v in w["rows"] if v["comparison"].startswith(("E4 family 1", "E4 family 2")) and "REJECTED" in v.get("note", "")]
        picks = [v for v in w["rows"] if " picks: " in v["comparison"] and "@50" in v["comparison"] and v["p"] > 0.05]
        sd = [v["detectable_80_sd"] for v in picks]
        e4 = [v["detectable_80"] for v in nulls]
        e4_t = [v["detectable_80_t"] for v in nulls if v.get("detectable_80_t")]
        ili = [v["detectable_80_sd"] for v in picks if v["comparison"].startswith("ILI")]
        ett = [v["detectable_80_robust_sd"] for v in picks if v["comparison"].startswith("ETTh1")]
        ratio = sorted(abs(v["diff"]) / v["detectable_80"] for v in picks)
        worse = f" The one E4 comparison that rejects, {rejected[0]['comparison'].split(': ')[1]}, is a loss, not a null: the league is {rejected[0]['diff']:+.2f} SD worse." if rejected else ""
        lines.append(f"* The nulls have limited resolution. At budget 50 the pick reseeds could detect differences of {min(ili):.2f} to {max(ili):.2f} SD on ILI and, in robust-SD units, {min(ett):.2f} to {max(ett):.2f} on ETTh1 (80% power, Holm size in the table); the "
                     f"observed non-significant differences are {ratio[0]:.0%} to {ratio[-1]:.0%} of that. E4's ILI nulls (league against the portfolio and against no league, 10 policies) could detect {min(e4):.2f} to {max(e4):.2f} SD "
                     "by the registered normal approximation" + (f", and {min(e4_t):.2f} to {max(e4_t):.2f} SD with t quantiles (descriptive)" if e4_t else "") + f".{worse} (ST)")
    if x:
        t = x["tables"]["ILI_T24"]["tests"]
        wins = [k for k, v in t.items() if v["reject"]]
        best = min(t, key=lambda k: t[k]["diff"])
        lines.append(f"* External HPO baselines: none of the {len(t)} is rejected against random search on ILI after Holm; the closest is {best} ({t[best]['diff']:+.2f} SD, Holm p {t[best]['p_holm']:.2f}), and effects below about "
                     f"{t[best]['detectable_80']:.2f} SD are not excluded. DEHB is handicapped: {x['tables']['ILI_T24']['repair_rate']['dehb']:.0%} of its proposals were infeasible or repeated and were replaced (AB-X).")
    if c:
        t = c["tables"]["ILI_T24"]["tests"]
        lines.append(f"* Controller ablations: none of the {len(t)} league settings is rejected against the reference; the test could detect about "
                     f"{max(v['detectable_80'] for v in t.values()):.2f} SD (AB-C).")
    rtx = load("LLM-rtx") or {}
    if "families" in rtx.get("registered", {}):
        lines += rtx_glance(rtx["registered"])
    vb = load("LLM-vs-baselines")
    if vb:
        x = baseline_reading(vb)
        winners = {a for arms in x["held"].values() for a in arms}
        only_prompted = bool(winners) and all("prompted" in a for a in winners)
        lines.append(f"* Exploratory, post hoc (Holm over {vb['comparisons']} comparisons): no LLM arm (prompted or GRPO, any card) beats {', '.join(x['never'])} on ILI held-out AUC, "
                     "even by an unadjusted interval"
                     + ("; on unadjusted intervals only, " + "; ".join(f"{', '.join(a)} {'lies' if len(a) == 1 else 'lie'} below {b}" for b, a in x["below"].items() if b not in x["held"])
                        + ", and none of these survives Holm" if any(b not in x["held"] for b in x["below"]) else "")
                     + (f"; after Holm the only baselines an arm beats are {', '.join(x['held'])}" if x["held"] else "; after Holm no arm beats any baseline")
                     + (", each time by an untrained prompted arm, which searches ILI directly and is not the arm that transfer control is matched to" if only_prompted else "")
                     + f"; {x['worse']} comparisons are Holm-rejected in the baseline's favour ({x['worse_grpo']} with a GRPO arm, {x['worse_prompted']} with a prompted arm). "
                     f"The GRPO-trained arms are worse than the untrained prompted model (AB-G). {TRANSFER_SCOPE}")
    if g and g["mps"]["AB-P"]["tests"]:
        t = g["mps"]["AB-P"]["tests"]
        etth1_d = g["mps"].get("ETTh1_differences", {})
        opposite = f"; on ETTh1 ({NO_CLAIM}) the signs reverse: " + ", ".join(f"{k} {v['diff']:+.2f}" for k, v in etth1_d.items()) if etth1_d else ""
        lines.append("* Prompted Qwen on the Mac (exploratory; unadjusted 95% intervals, none is rejected after Holm): " + "; ".join(f"{k} {v['diff']:+.2f} SD [{v['low']:+.2f}, {v['high']:+.2f}], Holm p {v['p_holm']:.3f}" for k, v in t.items()) + opposite + " (AB-P).")
    if g and g["mps"]["AB-G"]["tests"]:
        t = g["mps"]["AB-G"]["tests"]["step trend"]
        u, dose, rv = g["mps"]["policy_level"]["trained_vs_untrained"], g["mps"]["policy_level"]["dose"], g["mps"]["revin"]
        mac = rv["mac_share_off_ILI"]
        lines.append(f"* GRPO training on the Mac (exploratory): ten league policies trained on ETTh1 are {u['diff']:+.2f} SD [{u['low']:+.2f}, {u['high']:+.2f}] worse on ILI than the untrained model (post hoc; all 10 worse than the same-seed untrained search). "
                     f"Trained policies look up RevIN-off configs {mac['120 (Mac)']:.0%} of the time on ILI (untrained {mac['0 (untrained, Mac)']:.0%}; the best RevIN-off ILI config has regret {rv['best_regret_by_revin']['ILI_T24']['revin_off']:.2f} SD), "
                     "which is consistent with a source-table preference that does not transfer; it is not evidence that GRPO or the league is harmful, and the cause is not tested. "
                     f"No dose effect is detected among 30, 60 and 120 steps (sign flip p {dose['p_sign_flip']:.2f}). The registered step-trend statistic is rho {t['rho']:+.2f} on these runs, but its p is not valid (dependent checkpoints), so it is not a rejection (AB-G).")
    if n:
        e, i = n["tables"]["ETTh1"]["E3_A10"], n["tables"]["ILI"]["E3_A10"]
        o = n["observed_adjusted_slopes"]
        none = load("AB-L")["by_source"]["ETTh1"]["arms"]["none"]["mean_slope"]
        mac = n["tables"]["ILI"].get("ABL_P_ref_mps (Mac, exploratory)")
        mac_e = n["tables"]["ETTh1"].get("ABL_P_ref_mps (Mac, exploratory)")
        holm = load("AB-L")["holm"]
        reg_e, reg_i = holm["league slopes vs 0, ETTh1 source"], holm["league slopes vs 0, ILI source"]
        lines.append(f"* The registered AB-L rejection (ETTh1 source, Holm p {reg_e['p_holm']:.3f}) rests on a test that is too liberal (false-positive rate {e['raw']['false_positive_rate']['0.025']:.2f} and "
                     f"{i['raw']['false_positive_rate']['0.025']:.2f} at the 0.025 level for a model that never learns, from a null of ten searches per table"
                     + (f"; from thirty Mac searches (exploratory) {mac_e['raw']['false_positive_rate']['0.025']:.2f} on ETTh1 and {mac['raw']['false_positive_rate']['0.025']:.2f} on ILI" if mac else "")
                     + f"); an exploratory, post hoc position-adjusted test agrees: exact sign flip of the {o['ETTh1']['n']} adjusted ETTh1 slopes p {o['ETTh1']['p_sign_flip']:.3f} (uncorrected; "
                     f"Holm over the two tables {min(1.0, 2 * o['ETTh1']['p_sign_flip']):.3f}). On the ILI source no trend was detected (registered Holm p {reg_i['p_holm']:.3f}; adjusted p {o['ILI']['p_sign_flip']:.2f}). "
                     f"The ETTh1 reward is in-sample (one seed per config), so no claim rests on it. The no-league arm's ETTh1 slope is {none:+.3f}, at least as large, so nothing here says the league did it (AB-L).")
    if r:
        t = r["tables"]["ILI_T24"]
        pick = lambda f, k, key="tau": next(v[key] if key == "tau" else v["tau_independent_seeds"]["tau"] for v in t["variants"] if v["features"] == f and v["size"] == 300 and v["model"] == "gbt" and v["k"] == k)
        lines.append(f"* The referee's skill on ILI comes mostly from the config fields: tau {pick('config', None):.2f} from fields alone, {pick('curves', 1):.2f} from curves alone, {pick('both', 1):.2f} from both, against the 3-seed mean. "
                     f"That target contains the seed-2021 value the referee is trained on; against the mean of the other two seeds the same three are {pick('config', None, 'ind'):.2f}, {pick('curves', 1, 'ind'):.2f} and {pick('both', 1, 'ind'):.2f} (AB-R).")
    if a:
        lines.append(f"* The two tables show no detectable agreement on which fields matter (Spearman {a['cross_table']['share_spearman']:.2f} between marginal field shares, {a['cross_table']['conditional_share_spearman']:.2f} between exploratory conditional shares, 8 fields); RevIN explains {a['tables']['ETTh1_T336']['main_effect_share']['instance_norm']:.0%} "
                     f"of ETTh1's variance and {a['tables']['ILI_T24']['main_effect_share']['instance_norm']:.0%} of ILI's, and its ETTh1 validation advantage for RevIN off does not shrink from 30 to 100 epochs (that comparison also changes patience from 10 to 100, RQ3; ETTh1 {NO_CLAIM}).")
    lines += compute_glance()
    return lines + [""]


def rerun_note() -> str:
    """Review B9: the first AB4 computation and this one, both kept; what changed, from the two result files."""
    first, now = load("LLM-first-AB4-run"), load("LLM-rtx")
    if not first or not now:
        return ""
    f0, f1 = first["registered"]["families"], now["registered"]["families"]
    changed, same, appeared = [], [], []
    for fam in ("AB-P", "AB-G"):
        for name, t in f1[fam]["tests"].items():
            o = f0[fam]["tests"].get(name)
            if o is None:
                appeared.append(f"{name} (counted missing then: {f0[fam].get('missing_reasons', {}).get(name, 'missing')}; "
                                f"{'rejected' if t['reject'] else 'not rejected'} now)")
            elif (o["p"], o["p_holm"], o["reject"]) != (t["p"], t["p_holm"], t["reject"]):
                changed.append(f"{name}: p {pfmt(o['p'])} then and {pfmt(t['p'])} now, Holm p {pfmt(o['p_holm'])} then and {pfmt(t['p_holm'])} now, "
                               f"{'rejected' if o['reject'] else 'not rejected'} then and {'rejected' if t['reject'] else 'not rejected'} now")
            else:
                same.append(name)
    flips = [name for fam in ("AB-P", "AB-G") for name, t in f1[fam]["tests"].items()
             if name in f0[fam]["tests"] and f0[fam]["tests"][name]["reject"] != t["reject"]]
    git = first.get("provenance", {}).get("git_hash", "")[:7]
    return ("* Rerun of the RTX computation (Diya's AB4 asks that a post-run fix keep both outputs and that the report disclose it): the first computation after the AB4 pin "
            f"(results/ablations/LLM-first-AB4-run.json, scripts/ablations/llm_tests.py at {git}) read the transfer items' training logs only from results/runs/ and so failed the "
            "two step arms' checks. f9c0d62 made item_rows read results/ablations/rtx/ as well; the bug was found after the AB4 prompted values were seen. Both outputs are kept. "
            + ("Newly computed: " + "; ".join(appeared) + ". " if appeared else "") + ("Changed: " + "; ".join(changed) + ". " if changed else "")
            + (f"Unchanged: {', '.join(same)}. " if same else "")
            + ("No decision of a test computed both times changed." if not flips else f"Decisions changed: {', '.join(flips)}."))


def ab5_correction() -> str:
    """Review B15: a dated correction of AB5's 'What existed' paragraph, from the queue lines and commit times; AB5 itself is not edited."""
    g = (load("LLM-rtx") or {}).get("registered", {})
    ab5 = commit_time(g, "510633d") if g else None
    if not ab5:
        return ""
    finished = [f"{q['name']} ({et(q['time'])})" for q in (g.get("timeline") or {}).get("queue", [])
                if q["event"] == "DONE" and q["file"].endswith("ab4_queue_status.txt") and when(q["time"]) < when(ab5)]
    if not finished:
        return ""
    return ("* Correction, dated 26 Nov and written after the results were seen (AB5 itself is not edited): AB5's 'What existed' paragraph (510633d, committed "
            f"{et(ab5)}) says Soumitra's AB4 was registered and not yet run. By results/logs/ab4_queue_status.txt at the pinned commit, these AB4 jobs had finished by then: "
            f"{', '.join(finished)}. This clone's copy of origin/soumitra-leg2 did not yet hold them when AB5 was written (by its reflog).")


def failure_case() -> list[str]:
    """Results review R2, exploratory: the RevIN-off share of ILI lookups per arm beside its AUC, from LLM.json and LLM-rtx.json; no causal claim."""
    q, rtx = load("LLM"), (load("LLM-rtx") or {}).get("registered", {})
    lines = ["## Exploratory: the failure case, RevIN-off lookups on ILI (post hoc)", ""]
    rv = (q or {}).get("mps", {}).get("revin")
    if not rv:
        return lines + [MISSING, ""]
    b = rv["best_regret_by_revin"]
    lines += ["Asked for by the results review (R2) after every result was seen; descriptive, no test. RevIN is the instance_norm field (reversible instance normalisation). "
              f"On ILI the best RevIN-off config has regret {b['ILI_T24']['revin_off']:.2f} SD and the best RevIN-on config {b['ILI_T24']['revin_on']:.2f} SD "
              f"(llm_tests.revin_regret on each table's config values: means of three seeds on ILI); on ETTh1 ({NO_CLAIM}) the best RevIN-on config has {b['ETTh1_T336']['revin_on']:.2f} SD and the best "
              f"RevIN-off {b['ETTh1_T336']['revin_off']:.2f}, values from configs with one seed each (ETTh1 has one seed per config). A search that looks up only RevIN-off configs on ILI "
              f"can reach nothing closer to ILI's best than {b['ILI_T24']['revin_off']:.2f} SD by the table's means. {SCOPE_SHORT}", ""]
    entries = []  # (arm, card, searches, AUC or None, share, trained by GRPO)
    compute_rows = (load("compute") or {}).get("rows", [])
    def cards_of(method: str) -> str:
        row = next((r for r in compute_rows if r["table"] == "ILI_T24" and r["kind"] == "search" and r["arm"].endswith(f": {method}")), None)
        if not row:
            return "-"
        return ", ".join(c for c in row["cards"]) if any(c != "not recorded" for c in row["cards"]) else "none recorded (CPU replay)"
    for k, v in rv["committed_ILI"].items():
        entries.append((k, cards_of(k.split(" (")[0]), v["runs"], v["auc"], v["share_off"], k.startswith("grpo")))
    summary = (rtx.get("descriptive") or {}).get("summary_ILI") or {}
    for k, share in ((rtx.get("descriptive") or {}).get("revin_off_share_ILI") or {}).items():
        s_ = summary.get(k)
        entries.append((f"{arm_label(k)}, RTX", "RTX 4080 Laptop", s_["auc"]["n"] if s_ else None, s_["auc"] if s_ else None, share, k.startswith("transfer")))
    mac = q["mps"].get("AB-G", {}).get("tests", {}).get("step trend", {}).get("levels", {})
    for k, share in rv.get("mac_share_off_ILI", {}).items():
        level = mac.get(k.split()[0])
        entries.append((f"level {k}", "Apple M4 Pro", level["n"] if level else None, level, share, k.split()[0] != "0"))
    lines += table(["arm", "card", "searches", "ILI AUC (t 95%)", "RevIN-off share of ILI lookups"],
                   [[a, c, str(n) if n else "-", ci(auc) if auc else "-", f"{share:.0%}"] for a, c, n, auc, share, _ in entries])
    grpo = [share for *_, share, trained in entries if trained]
    untrained = [share for *_, share, trained in entries if not trained]
    if grpo and untrained:
        lines += [f"The GRPO arms' RevIN-off shares of ILI lookups range from {min(grpo):.0%} to {max(grpo):.0%}; random search and the untrained prompted arms range from "
                  f"{min(untrained):.0%} to {max(untrained):.0%}, so training changed what the policies look up. "
                  f"The preference they show fits the ETTh1 table, whose best config has RevIN {'off' if b['ETTh1_T336']['revin_off'] == 0 else 'on'}, and costs on ILI. "
                  "This is consistent with a source-table preference that does not transfer. No intervention tested the cause (no arm removes the preference while keeping "
                  "the training), so no causal claim is made. Arms on different cards are shown side by side, not paired.", ""]
    return lines


def figure_section() -> list[str]:
    """Results review R16, exploratory: the anytime-regret figure and its table view (results/ablations/anytime-ILI.json)."""
    d = load("anytime-ILI")
    lines = ["## Exploratory: anytime regret on ILI (descriptive, post hoc)", ""]
    if not d:
        return lines + [MISSING, ""]
    rel = Path(d["figure"]).relative_to("docs")
    ref = d.get("reference")
    lines += [f"![Mean ILI held-out regret by budget, two panels]({rel})", "",
              "Mean held-out regret at each budget from 1 to 100 full-run equivalents, over each arm's searches (common.by_seed at that budget; the mean over the 100 "
              "budgets is the AUC of the tables above), with a 95% t band per budget over searches; arms with 10 searches have wider bands than arms with 30. "
              + (f"The dashed grey line in both panels is {ref['name']}. " if ref else "") + "Each series keeps one colour in both panels. "
              + ("Not drawn: " + ", ".join(d.get("not_drawn", [])) + ". " if d.get("not_drawn") else "")
              + f"Added after every result was seen. {TRANSFER_SCOPE} {SCOPE_SHORT} " + provenance_line(d), ""]
    marks = (1, 10, 25, 50, 100)
    every = ([ref] if ref else []) + [s for p in d["panels"] for s in p["series"]]
    rows = [[s["name"], str(s["n"]), *(f"{s['mean'][b - 1]:.2f}" for b in marks), f"{sum(s['mean']) / len(s['mean']):.2f}"] for s in every]
    return lines + ["Table view of the figure (means; the bands are in results/ablations/anytime-ILI.json):", ""] + \
        table(["arm (searches)", "n", *(f"@{b}" for b in marks), "mean over 1 to 100 (AUC)"], rows)


def compute_section() -> list[str]:
    """Area-chair review D (checklist item 8) and results review R13: compute per arm from results/ablations/compute.json (descriptive)."""
    d = load("compute")
    lines = ["## Compute (descriptive)", ""]
    if not d:
        return lines + [MISSING, ""]
    lines += ["Sums of what the committed records hold, added after every result was seen. Target epochs are the epochs a search was charged on the target table "
              "(the equal budget of A6); source epochs are those charged while training a policy on the source table; seconds are the wall time each record "
              "holds for one search or one training run, so model loading and anything outside a record are left out (the RTX queue wall clock below includes them). "
              "Equal target epochs are not equal compute: the GRPO arms also trained on the source table, and the E4 portfolio and warm-started TPE read the source table. "
              + provenance_line(d), ""]
    lines += ["Recorded hours per card:", ""] + table(["machine", "card", "kind", "hours"], [[t["machine"], t["card"], t["kind"], f"{t['hours']:.2f}"] for t in d["totals"]])
    timed = [r for r in d["rows"] if r.get("seconds") is not None]
    period = load_period((load("LLM-rtx") or {}).get("registered", {}))
    segments = {j["job"]: [] for jobs in d.get("queue_wall_clock", {}).values() for j in jobs}
    for jobs in d.get("queue_wall_clock", {}).values():
        for j in jobs:
            segments[j["job"]].append(j["end"])

    def rtx_job(r: dict) -> str | None:
        if not r["arm"].startswith("RTX "):
            return None
        item = r["arm"].removeprefix("RTX ").split(" ")[0].lower()
        return item if item.startswith("abl_g_") else f"{item}_{'ILI' if r['table'].startswith('ILI') else 'ETTh1'}"

    late = {r["arm"] + r["table"] for r in timed if rtx_job(r) and ran_after(segments.get(rtx_job(r), []), period)}
    lines += ["Per arm, records with seconds († the RTX job finished after the laptop's reboot; see below):", ""] + table(
        ["arm", "table", "card (records)", "records", "target epochs", "source epochs", "hours"],
        [[r["arm"], r["table"], ", ".join(f"{c} ({n})" for c, n in r["cards"].items()), str(r["records"]),
          f"{r['target_epochs']:,.0f}" if r.get("target_epochs") is not None else "-", f"{r['source_epochs']:,.0f}" if r.get("source_epochs") is not None else "-",
          f"{r['seconds'] / 3600:.2f}" + (" †" if r["arm"] + r["table"] in late else "")] for r in timed])
    if late and period:
        lines += [f"† The RTX laptop rebooted at {et(period['start'])} (queue line at {et(period['logged'])}); the marked jobs finished after it. {LOAD_TEXT}", ""]
        s30 = next((r for r in timed if r["arm"] == "RTX ABL_G_steps30_local (training)"), None)
        s60 = next((r for r in timed if r["arm"] == "RTX ABL_G_ref_local (training)"), None)
        if s30 and s60:
            lines += [f"For example, the 30-step training took {s30['seconds'] / 3600:.2f} h for {s30['source_epochs']:,.0f} source epochs, against {s60['seconds'] / 3600:.2f} h "
                      f"for {s60['source_epochs']:,.0f} at 60 steps; the 30-step job {'finished after the reboot' if s30['arm'] + s30['table'] in late else 'ran before the reboot'} "
                      f"and the 60-step job {'after' if s60['arm'] + s60['table'] in late else 'before'} it.", ""]
    superseded = [r for r in d["rows"] if r.get("superseded") and r.get("seconds") is not None]
    if superseded:
        lines += [f"The rows marked superseded are E4's first training attempt on 23 Nov ({sum(r['seconds'] for r in superseded) / 3600:.2f} h recorded): A25 superseded it and "
                  "none of its policies was deployed, so it counts as compute only.", ""]
    cpu = [r for r in d["rows"] if r["kind"] == "search" and r.get("seconds") is None]
    errors = [r for r in d["rows"] if r["kind"] == "errors"]
    if cpu:
        per = [r["target_epochs"] / r["records"] for r in cpu if r.get("target_epochs")]
        lines += [f"The {len(cpu)} CPU-replay arms (E3's CPU methods and E4's transfer controls) record target epochs, {min(per):,.0f} to {max(per):,.0f} per search, "
                  "but no seconds and no card." + (" Error records, which hold no seconds: " + ", ".join(f"{r['arm']} {r['records']}" for r in errors) + "." if errors else ""), ""]
    for rel, jobs in d.get("queue_wall_clock", {}).items():
        if jobs:
            stopped = [j for j in jobs if j["outcome"] == "INTERRUPTED"]
            lines += [f"RTX queue wall clock ({Path(rel).name}): {sum(j['seconds'] for j in jobs) / 3600:.2f} h over {len(jobs)} job segments"
                      + ("; interrupted and relaunched: " + ", ".join(f"{j['job']} after {j['seconds'] / 3600:.2f} h" for j in stopped) if stopped else "") + ".", ""]
    bill, spend = d.get("dollars"), d.get("e4_spend")
    text = "Dollars: no results file records them per arm, and the RTX and the Mac are local cards with no metered cost. "
    if bill:
        text += (f"The committed billing record {bill['path']} (at {str(bill['commit'])[:7]}) is a month-to-date summary of Soumitra's Modal profile "
                 f"({bill['comments'][0] if bill['comments'] else 'no note'}): metered ${float(bill['metered_cost']):.2f}, billed ${float(bill['billed_cost']):.2f}. ")
    if spend:
        text += f"Commit {spend['commit'][:7]} ({et(spend['time'])}) states, in its message: \"{spend['line']}\" (docs/STATE.md, 24 Nov, gives the same figure). "
    if bill and spend:
        later = bill.get("read_at") and when(bill["read_at"]) > when(spend["time"])
        text += ("The two figures differ" + (", and the billing summary, read later, is the lower one" if later and float(bill["metered_cost"]) < spend["metered"] else "")
                 + "; Soumitra is asked to reconcile them. Neither is split per arm.")
    lines += [text, ""]
    return lines


def open_questions(tost: bool, ab7: bool) -> str:
    """The questions this report leaves open (critic's AB7 review, item 2f: AB7 answered two of them in part, on the ILI replay table only)."""
    why = ("an effect-size question; the TOST section bounds each method's fresh-seed picks against random's, Holm reading, but no test compares TPE's in-table "
           "and fresh-seed gaps" if tost else "an effect-size question, no equivalence test exists yet")
    text = (f"* Not answered here: why TPE wins E3's held-out replay but not the pick reseeds ({why}); whether rankings survive resampling of the three table seeds; "
            f"whether results survive a different fidelity ladder{'' if ab7 else ' or a common first configuration'}; "
            f"BOHB{'' if ab7 else ' and one-epoch-then-top-K'} baselines; and, for AB-L, how much of the ETTh1 slope the league contributes.")
    if ab7:
        text += (" A common first configuration and one epoch then the top 10 ran as AB7 part 2's unadjusted controls on the ILI replay table only (the AB7, part 2 "
                 "section), not as RQ1 baselines and not on ETTh1.")
    return text


def history() -> list[str]:
    return ["## Runs, re-runs and open questions", "",
            "* Registration: AB3 is commit 31f9313 (00:58 on 25 Nov); the first CPU outputs were written after it. AB3 addendum 1 and 2 follow a verifier and a critic "
            "review of the first outputs and are exploratory. The branch was not on GitHub when the runs started, so the order is shown by commit times only.",
            "* AB-X ran three times: once with a provenance stamp marked dirty (the report generator had been added to the tree, not the code that ran), once from a clean commit, and once more after run records "
            "gained a git hash. The first two run files were byte-identical; the third differs only by the added field. The CPU analyses were re-run once after the verifier's fixes; the registered numbers "
            "were produced by scripts unchanged since 31f9313 except where addendum 1 and 2 say otherwise, and their first outputs are not kept.",
            *(x for x in (rerun_note(), ab5_correction()) if x),
            "* Added on 26 Nov after every result was seen, for two reviews (an area chair's and a results reviewer's), and labelled where they appear: the run-path check of the RTX arms "
            "(every arm passes), the timeline, the per-arm ILI table with raw MSE, the per-policy table, the t-quantile detectable column, the one-Holm sensitivity, the failure-case "
            "table, the compute totals and the scope sentences. No registered test, permutation, Holm size or completeness rule changed.",
            "* Not done from WP6: regret curves with intervals as figures (docs/ablations.md gives tables at fixed budgets only)." if not (load("anytime-ILI") or {}).get("figure") else
            "* From WP6: an anytime-regret figure of mean curves with 95% t bands (the figure section); the A3 noise-floor band and per-architecture regret are not done.",
            open_questions(load("TOST") is not None, load("AB7-arms") is not None),
            "* Mac LLM runs: the ILI prompted reference (ABL_P_ref_mps) ran at commit 31f9313 and every other Mac item at 0929d26; scripts/ablations/llm_mps.py and leaguetst/ are identical between the two. Every run file's commit and digest is in results/ablations/LLM.json. "
            "AB3 addendum 3 (policy-level and dose analyses) was committed before its outputs; addendum 4 (RevIN shares, paired gap, diagnostics) was written after a critic had reported them and its code was run once before the commit, as it says.",
            "* Verifier and critic reports (AI subagents), quoted in full, are in docs/verdicts/ablations_cpu_reviews.md and docs/verdicts/ablations_llm_reviews.md, and for the RTX "
            "families (AB2 and AB4) in docs/verdicts/ablations_rtx_reviews.md.", ""]


def main() -> int:
    lines = ["# Ablations, robustness and external validity", "",
             "Generated by scripts/ablations/report.py from results/ablations/*.json. Do not edit by hand. Registered in "
             "docs/prereg_ablations.md (AB1, AB3 and AB5 on this branch; AB2 and Soumitra's AB4, 15db163, on origin/soumitra-leg2; Diya's AB4, 2ab2996, and AB6, which makes the two AB4 texts one registration, on main); every result here is secondary to the primary endpoints, "
             "and none is a claim under CLAUDE.md rule 6. Regret is in pooled seed-SD units unless stated; lower is better. Intervals are 95% t intervals (Welch for differences), "
             f"unadjusted, beside Holm-adjusted p where a family is tested, unless a section names a bootstrap interval (AB-R, the robust checks). ILI regret is scored on seeds the search never saw; ETTh1 has one seed per config, so ETTh1 replays are {NO_CLAIM}. {SCOPE}", ""]
    lines += (glance() + noise_free() + external() + ab7_section() + controller() + registered_llm() + programme_section() + vs_baselines() + figure_section() + failure_case() + llm() + repair_section() + learned()
              + one_seed() + referee() + rq3() + robustness() + power() + tost_section() + compute_section() + history())
    TARGET.write_text("\n".join(lines).rstrip() + "\n")
    print(f"wrote {TARGET.relative_to(ROOT)} ({len(lines)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
