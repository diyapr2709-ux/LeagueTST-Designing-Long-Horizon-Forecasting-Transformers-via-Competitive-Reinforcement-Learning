"""S1 of docs/strategy_scout_2026-11-27.md: equivalence bounds (TOST) for the registered nulls. Post hoc, secondary. CPU.

Registered by amendment AB7, part 1 (docs/prereg_ablations.md) before this file was computed. Each registered null
("not rejected") is re-read as a two one-sided tests (TOST) question: is the method's mean within a fixed margin of
its comparator's? The margin is external to the data being tested, fixed below before any value is computed, and
never tuned. A row that is "bounded" says only "within one pooled seed SD of the comparator at this budget"; it never
says "equivalent performance", and a row that is not bounded is not evidence of a difference.

Comparisons (the S1 list):
  (a) picks against random search, every method with a committed vs_random test, budgets 25, 50 and 100, both tables,
      on the same seed-level fresh-seed validation MSE the committed analysis uses (results/picks/*_analysis.json;
      scripts/picks.py analyze; the per-cell n is checked against the committed file);
  (b) ILI held-out AUC (pooled seed-SD units, common.by_seed as every other analysis): E4 league against none,
      portfolio and warm-started TPE (results/search/E4/ILI_T24/*_runs.jsonl); E3 prompted Qwen against random.

Statistic: two one-sided Welch t tests on the difference of means at alpha 0.05 each, p = max of the two one-sided
p values; the 90% Welch interval is the equivalent presentation (bounded iff the interval lies inside the margins).
Holm over all rows of each group as a conservative reading. Deterministic; no permutation.

    .venv/bin/python scripts/ablations/tost.py   # writes results/ablations/TOST.json
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, ROOT, apply_holm, by_seed, load_table, provenance, read_runs, setting, write_json  # noqa: E402

# ----------------------------------------------------------------------------------------------------------- margins
# Fixed before any computation (AB7 part 1; S1 of docs/strategy_scout_2026-11-27.md). Not tunable.
#
# (a) Picks (validation MSE units): one pooled seed SD of best validation MSE per table, the A18 anchor, exactly as
#     leaguetst.search.replay.Table.seed_sd computes it from the E1 ledger rows (the unit every regret in docs/ablations.md
#     uses). The published roundings of that quantity are ILI 0.0098 (docs/ablations.md, AB-N noise SD) and ETTh1 0.0132
#     (docs/STATE.md, pooled SD of the top-100 reseeds; docs/ablations.md ST robust). The script refuses to run when the
#     computed anchor does not round to these, so the margin cannot drift between registration and computation.
PICK_MARGIN_EXPECTED = {"ILI": 0.0098, "ETTh1": 0.0132}
# (b) AUC (pooled seed-SD units, common.by_seed): one pooled seed SD, so the margin is 1.0 in the AUC's own unit.
AUC_MARGIN_SD = 1.0
# Each one-sided test at this level; the 90% Welch interval is the equivalent presentation.
ALPHA = 0.05
STATUS = ("post hoc (S1 of docs/strategy_scout_2026-11-27.md); margins anchored to the A18 pooled seed SD; "
          "registered by amendment AB7 before this file was computed")

PICK_BUDGETS = (25, 50, 100)
E3 = ROOT / "results/search/E3/ILI_T24"
E4 = ROOT / "results/search/E4/ILI_T24"
# (b): (label, method, baseline, run files)
AUC_COMPARISONS = (
    ("E4 ILI AUC: league vs none", "grpo_league_from_ETTh1", "grpo_none_from_ETTh1", "E4"),
    ("E4 ILI AUC: league vs portfolio", "grpo_league_from_ETTh1", "portfolio_from_ETTh1", "E4"),
    ("E4 ILI AUC: league vs warm TPE", "grpo_league_from_ETTh1", "tpe_warm_from_ETTh1", "E4"),
    ("E3 ILI AUC: prompted Qwen vs random", "qwen_prompted", "random", "E3"),
)
AUC_FILES = {"E4": sorted(p.relative_to(ROOT) for p in E4.glob("*_runs.jsonl")),
             "E3": [p.relative_to(ROOT) for p in (E3 / "cpu_runs.jsonl", E3 / "qwen_prompted_runs.jsonl")]}


# ---------------------------------------------------------------------------------------------------------- statistic

def tost(a: Iterable[float], b: Iterable[float], margin: float, alpha: float = ALPHA) -> dict[str, Any]:
    """Two one-sided Welch t tests of mean(a) - mean(b) against (-margin, +margin), and the matching 1 - 2 alpha interval.

    p_lower tests H0: diff <= -margin (a better than b by at least the margin, when lower is better);
    p_upper tests H0: diff >= +margin (a worse than b by at least the margin). p is their maximum, and
    ``equivalent`` is p <= alpha, which is the 1 - 2 alpha Welch interval lying inside (-margin, +margin).
    ``margin_needed`` is the smallest margin at which the row would be bounded: |diff| plus the interval's half-width.
    """
    from scipy.stats import t as student_t

    if margin <= 0 or not math.isfinite(margin):
        raise ValueError(f"margin must be positive and finite, got {margin}")
    a, b = np.asarray(list(a), dtype=float), np.asarray(list(b), dtype=float)
    if len(a) < 2 or len(b) < 2:
        raise ValueError(f"TOST needs at least 2 values per arm, got {len(a)} and {len(b)}")
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    diff = float(a.mean() - b.mean())
    if se > 0:
        df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
        p_lower = float(student_t.sf((diff + margin) / se, df))
        p_upper = float(student_t.cdf((diff - margin) / se, df))
        half = float(student_t.ppf(1 - alpha, df) * se)
    else:  # no sampling variance: the difference is known exactly
        df = float(len(a) + len(b) - 2)
        p_lower, p_upper = (0.0 if diff > -margin else 1.0), (0.0 if diff < margin else 1.0)
        half = 0.0
    p = max(p_lower, p_upper)
    needed = abs(diff) + half
    return {"n": [len(a), len(b)], "mean": [float(a.mean()), float(b.mean())], "sd": [float(a.std(ddof=1)), float(b.std(ddof=1))],
            "diff": diff, "se": se, "df": float(df), "low": diff - half, "high": diff + half, "interval": f"{100 * (1 - 2 * alpha):.0f}% Welch",
            "margin": float(margin), "alpha": alpha, "p_lower": p_lower, "p_upper": p_upper, "p": p, "equivalent": bool(p <= alpha),
            "margin_needed": float(needed), "margin_ratio": float(needed / margin)}


def holm_group(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Holm over the TOST p values of one group (conservative reading); adds p_holm and equivalent_holm to each row."""
    if not rows:
        return rows
    tests = {r["comparison"]: {"p": r["p"]} for r in rows}
    if len(tests) != len(rows):
        raise ValueError("duplicate comparison names in a Holm group")
    held = apply_holm(tests, len(tests))
    for r in rows:
        r["p_holm"] = held[r["comparison"]]["p_holm"]
        r["equivalent_holm"] = bool(held[r["comparison"]]["reject"])
    return rows


# -------------------------------------------------------------------------------------------------------------- rows

def anchor(dataset: str, sigma: float) -> float:
    """The pick margin: the table's pooled seed SD, checked against its registered rounding."""
    expected = PICK_MARGIN_EXPECTED[dataset]
    if round(sigma, 4) != expected:
        raise SystemExit(f"{dataset} pooled seed SD {sigma:.6f} does not round to the registered anchor {expected}; not computing")
    return float(sigma)


def pick_values(dataset: str, analysis: dict[str, Any], table) -> dict[tuple[str, int], list[float]]:
    """Fresh-seed validation MSE of every pick, per (method, budget), as scripts/picks.py analyze gathers it."""
    import picks

    horizon = int(setting(dataset).split("_T")[1])
    fresh = picks.fresh_values(dataset, horizon)
    values: dict[tuple[str, int], list[float]] = defaultdict(list)
    incomplete: set[tuple[str, int]] = set()
    for method, _, b, cid in sorted(picks.incumbents(picks.setting_runs(dataset, horizon), table)):
        if cid is None or method not in analysis["methods"]:
            continue
        if cid not in fresh:
            incomplete.add((method, b))
            continue
        values[(method, b)].append(fresh[cid])
    for cell in incomplete:
        values.pop(cell, None)
    for (method, b), vals in values.items():
        want = analysis["methods"].get(method, {}).get(str(b), {}).get("n")
        if want is not None and want != len(vals):
            raise SystemExit(f"{dataset} {method} @{b}: {len(vals)} picks here, {want} in the committed analysis; not computing")
    return values


def pick_row(dataset: str, method: str, budget: int, a: list[float], random: list[float], margin: float) -> dict[str, Any]:
    t = tost(a, random, margin)
    return {"group": "a", "comparison": f"{dataset} picks: {method} vs random @{budget}", "dataset": dataset, "method": method,
            "baseline": "random", "budget": budget, "unit": "validation MSE", "margin_unit": "pooled seed SD of validation MSE (A18)",
            "margin_sd": 1.0, "diff_sd": t["diff"] / margin, "margin_needed_sd": t["margin_needed"] / margin, **t}


def pick_rows(dataset: str) -> list[dict[str, Any]]:
    table, _ = load_table(dataset)
    margin = anchor(dataset, table.seed_sd())
    analysis = json.loads((ROOT / "results/picks" / f"{setting(dataset)}_analysis.json").read_text())
    values = pick_values(dataset, analysis, table)
    out = []
    for name in sorted(analysis["vs_random"]):
        method, b = name.split(" vs random @")
        b = int(b)
        if b not in PICK_BUDGETS:
            continue
        out.append(pick_row(dataset, method, b, values[(method, b)], values[("random", b)], margin))
    return out


def auc_row(label: str, runs: list[dict[str, Any]], method: str, baseline: str, table, margin: float = AUC_MARGIN_SD) -> dict[str, Any]:
    """One AUC comparison on ``table``, seed-sorted values from common.by_seed, as llm_vs_baselines.py reads them."""
    a = [v for _, v in sorted(by_seed(runs, method, table).items())]
    b = [v for _, v in sorted(by_seed(runs, baseline, table).items())]
    t = tost(a, b, margin)
    return {"group": "b", "comparison": label, "dataset": "ILI", "method": method, "baseline": baseline, "budget": "auc",
            "unit": "held-out AUC, pooled seed-SD units", "margin_unit": "pooled seed SD (AUC is already in SD units)",
            "margin_sd": margin, "diff_sd": t["diff"], "margin_needed_sd": t["margin_needed"], **t}


def auc_rows() -> list[dict[str, Any]]:
    table, _ = load_table("ILI")
    runs = {item: [r for p in files for r in read_runs(ROOT / p)] for item, files in AUC_FILES.items()}
    return [auc_row(label, runs[item], method, baseline, table) for label, method, baseline, item in AUC_COMPARISONS]


# -------------------------------------------------------------------------------------------------------------- main

def main() -> int:
    from common import code_hash

    if code_hash().endswith("-dirty"):
        raise SystemExit("scripts/ or leaguetst/ has uncommitted changes; commit before writing results")
    picks = holm_group(pick_rows("ILI") + pick_rows("ETTh1"))
    aucs = holm_group(auc_rows())
    margins = {f"{d} picks (validation MSE)": next(r["margin"] for r in picks if r["dataset"] == d) for d in ("ILI", "ETTh1")}
    margins["ILI AUC (pooled seed-SD units)"] = AUC_MARGIN_SD
    inputs = ["results/ledger.jsonl", "results/picks/ILI_T24_analysis.json", "results/picks/ETTh1_T336_analysis.json",
              *(str(p) for files in AUC_FILES.values() for p in files)]
    result = {"analysis": "TOST equivalence bounds for the registered nulls (S1)", "status": STATUS, "exploratory": True,
              "secondary": "not a claim under CLAUDE.md rule 6 and never an RQ1 claim; a bounded row means within one pooled seed SD "
                           "of the comparator, nothing more; an unbounded row is not evidence of a difference",
              "statistic": "two one-sided Welch t tests (TOST), alpha 0.05 each, p = max of the two; 90% Welch interval shown; "
                           "margin_needed = |diff| + half-width, the smallest margin at which the row would be bounded",
              "margins": margins, "margin_anchor": "Table.seed_sd of the E1 table (A18), checked against " + json.dumps(PICK_MARGIN_EXPECTED),
              "alpha": ALPHA, "holm": "over all rows of each group, a and b, separately",
              "groups": {"a": "picks vs random on fresh seeds, both tables, budgets 25, 50, 100", "b": "ILI held-out AUC, E4 league controls and E3 prompted Qwen"},
              "rows": picks + aucs, "n_bounded": {"a": sum(r["equivalent"] for r in picks), "b": sum(r["equivalent"] for r in aucs)},
              "n_bounded_holm": {"a": sum(r["equivalent_holm"] for r in picks), "b": sum(r["equivalent_holm"] for r in aucs)},
              "provenance": provenance(__file__, inputs)}
    write_json(OUT / "TOST.json", result)
    print(f"wrote {OUT.relative_to(ROOT) / 'TOST.json'}: {len(picks)} pick rows ({result['n_bounded']['a']} bounded), "
          f"{len(aucs)} AUC rows ({result['n_bounded']['b']} bounded)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
