"""Write docs/E4b_REPORT.md from results/e4b/analysis.json and results/e4b/power.json (CLAUDE.md rule 5).

Every number in the page comes from those files; the sentences that interpret a test are chosen by the rules fixed in
docs/prereg_E4b.md (addenda 1 and 2), so no interpretation is typed by hand.

    python scripts/e4b_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "docs" / "E4b_REPORT.md"
TARGETS = ("ETTh1", "ILI")
COST_LINE = "Equal target epochs, source training not charged (A12); not equal compute (A6)."


def load(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


def claim(analysis: dict, dataset: str, method: str, baseline: str) -> dict | None:
    for c in analysis["claims"]:
        s = c["source"]
        if s["dataset"] == dataset and s["method"].startswith(method) and s["baseline"].startswith(baseline):
            return c
    return None


def loses(c: dict) -> bool:
    """A Holm rejection with league2's mean higher: the comparator's picks were better (critic, E4b re-review)."""
    return bool(c.get("rejected_after_holm")) and c["paired_interval"]["low"] > 0


def interval_side(low: float, high: float, predicted_positive: bool) -> str:
    """N14: supported when the interval lies entirely on the predicted side, refuted when entirely on the other."""
    if (low > 0 and predicted_positive) or (high < 0 and not predicted_positive):
        return "supported"
    if (high < 0 and predicted_positive) or (low > 0 and not predicted_positive):
        return "refuted"
    return "undecided"


def row(c: dict) -> str:
    if c.get("not_run"):
        return f"| {c['name']} | {c['family']} | {len(c['seeds'])} | not run ({c.get('reason', '')}) | 1 | no | no | | | | |"
    iv, rr = c["paired_interval"], c.get("random_row")
    random_cell = f"{rr['mean_diff']:+.4f} [{rr['low']:+.4f}, {rr['high']:+.4f}]" if rr else ""
    detectable = f"{c['detectable_sd_units']:.2f}" if "detectable_sd_units" in c else ""
    return (f"| {c['name']} | {c['family']} | {len(c['seeds'])} | {iv['mean_diff']:+.4f} [{iv['low']:+.4f}, {iv['high']:+.4f}] | "
            f"{c['p']:.4g} | {'reject' if c['rejected_after_holm'] else 'no'} | {'yes' if c['claims_win'] else 'no'} | "
            f"{c['wilcoxon_p']:.3g} | {c['worst_case']['p']:.4g} | {random_cell} | {detectable} |")


def sentences(analysis: dict) -> list[str]:
    """The registered readings, per target, from the Holm decisions and intervals."""
    out = []
    for dataset in TARGETS:
        robustness = dataset == "ILI"
        prefix = "On ILI (the robustness table, A11)" if robustness else "On ETTh1"
        vs_e4 = claim(analysis, dataset, "grpo_league2", "grpo_league_e4")
        vs_prompted = claim(analysis, dataset, "grpo_league2", "qwen_prompted_v2")
        if vs_e4 and vs_prompted and not vs_e4.get("not_run") and not vs_prompted.get("not_run"):
            iv = vs_prompted["paired_interval"]
            prompted_text = (f"against the untrained model under the same decoding, league2's paired difference is "
                             f"{iv['mean_diff']:+.4f} [{iv['low']:+.4f}, {iv['high']:+.4f}]"
                             + (" (a Holm rejection in league2's favour" + (" on the robustness table)" if robustness else ")")
                                if vs_prompted["claims_win"] else
                                (" (a Holm rejection in the untrained model's favour" +
                                 ("; a rejection on the robustness table)" if robustness else ")")
                                 if loses(vs_prompted) else ", no difference shown")))
            if vs_e4["claims_win"]:
                out.append(f"{prefix}: version 2 did not show E4's negative transfer (league2 below the re-run E4 league arm "
                           f"after Holm); {prompted_text}. This contrast was expected to reject even if version 2 only "
                           "returned to the untrained model's behaviour.")
            elif loses(vs_e4):
                out.append(f"{prefix}: the re-run E4 league arm's picks were better than league2's after Holm"
                           + (" (a rejection on the robustness table)" if robustness else "") + f"; {prompted_text}.")
            else:
                out.append(f"{prefix}: league2 against the re-run E4 league arm shows no difference after Holm; {prompted_text}.")
        for comparator in ("re", "tpe"):
            c = claim(analysis, dataset, "grpo_league2", comparator)
            if c and not c.get("not_run"):
                iv = c["paired_interval"]
                if c["claims_win"]:
                    verdict = "a Holm rejection in league2's favour" + (" on the robustness table" if robustness else "")
                elif loses(c):
                    verdict = (f"a Holm rejection in {comparator.upper()}'s favour"
                               + (" (a rejection on the robustness table)" if robustness else ""))
                else:
                    verdict = ("no difference shown, which is expected whatever the method's merit (power.json) and is "
                               "not evidence of equivalence")
                out.append(f"{prefix}, league2 against {comparator.upper()}: {iv['mean_diff']:+.4f} [{iv['low']:+.4f}, "
                           f"{iv['high']:+.4f}], {verdict}.")
    return out


def main() -> int:
    analysis = load(ROOT / "results" / "e4b" / "analysis.json")
    power = load(ROOT / "results" / "e4b" / "power.json")
    if not analysis:
        print("results/e4b/analysis.json is missing: run scripts/e4b_analysis.py analyze first")
        return 1
    lines = ["# E4b report: league GRPO version 2 beside E4", "",
             "Generated by scripts/e4b_report.py from results/e4b/analysis.json and results/e4b/power.json. Do not edit "
             "by hand. Registered in docs/prereg_E4b.md (addenda 1 to 4); diagnosis in docs/E4b_diagnosis.md.", "",
             "E4b was designed after E4's result was known. It is the third attempt at RQ1 (E4, K4F, E4b), with no "
             "correction across attempts. Version 2 has no league: its rivals are the policy's own earlier proposals "
             "in the episode. E4's registered result is unchanged and stands beside this one. " + COST_LINE, "",
             "## Registered readings", ""]
    lines += [f"- {s}" for s in sentences(analysis)] or ["- No registered test was computed."]
    lines += ["", "## Registered tests", "",
              "Endpoint: per search run, the mean over budgets 25 and 50 of its pick's validation MSE at fresh seeds 4001 "
              "and 4002 (PICK_E4B, one device type). Paired by search seed: exact sign-flip p, 95% bootstrap interval over "
              "seeds, Holm within each registered family (8 primary, 6 attribution); a win needs a rejection, a lower "
              "mean and an interval below 0. Lower is better; differences are a minus b in validation MSE.", "",
              "| comparison | family | pairs | mean diff [95%] | p | Holm | win | Wilcoxon p | worst-case p | random vs same "
              "comparator | detectable, own pair SD (seed SD) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    lines += [row(c) for c in analysis["claims"]]
    if power:
        lines += ["", "Detectable before any run (results/e4b/power.json, 80% power at the first Holm level, 20 pairs): " +
                  "; ".join(f"{d} {min(v['detectable_primary_n20_sd_units'] for v in power[d]['pairs'].values()):.2f} to "
                            f"{max(v['detectable_primary_n20_sd_units'] for v in power[d]['pairs'].values()):.2f} pooled seed SD"
                            for d in TARGETS if d in power) + ". A non-rejection against RE or TPE is expected whatever the "
                  "method's merit and is not evidence of equivalence."]
    lines += ["", "## Descriptive comparisons (no test)", "", "| comparison | pairs | mean diff [95%] | sign-flip p | negative pairs |",
              "|---|---|---|---|---|"]
    for c in analysis["descriptive"]:
        if c.get("not_run"):
            lines.append(f"| {c['name']} | {len(c['seeds'])} | not run | | |")
        else:
            iv = c["paired_interval"]
            lines.append(f"| {c['name']} | {len(c['seeds'])} | {iv['mean_diff']:+.4f} [{iv['low']:+.4f}, {iv['high']:+.4f}] | "
                         f"{c['p']:.3g} | {c['negative_pairs']} |")
    lines += ["", "## Mechanism (registered predictions, N14: supported, refuted or undecided by the interval)", ""]
    for dataset in TARGETS:
        target = analysis["targets"].get(dataset, {})
        preds = target.get("mechanism_predictions", {})
        for name, v in preds.items():
            if isinstance(v, dict) and "mean_diff" in v:
                state = interval_side(v["low"], v["high"], v["predicted_sign"] == "+")
                lines.append(f"- {dataset}, instance-norm-on share of lookups, {name}: {v['mean_diff']:+.3f} [{v['low']:+.3f}, "
                             f"{v['high']:+.3f}], predicted {v['predicted_sign']}: {state}.")
        rows = preds.get("first_group_vs_last_episode") or []
        if rows:
            favoured = [r["first_group_revin_on"] for r in rows if r["last_episode_favoured_revin_on"]]
            other = [r["first_group_revin_on"] for r in rows if not r["last_episode_favoured_revin_on"]]
            mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731
            lines.append(f"- {dataset}, league2 policies' first group (empty prompt): instance-norm-on share {mean(favoured):.2f} "
                         f"over {len(favoured)} policies whose last training episode favoured instance norm on, {mean(other):.2f} "
                         f"over {len(other)} whose last episode favoured off (descriptive).")
        mech = target.get("mechanism", {})
        if mech:
            lines += ["", f"{dataset}: where each arm's lookups land", "",
                      "| arm | runs | instance-norm on | median table rank | median architecture rank | near repeats | wasted share |",
                      "|---|---|---|---|---|---|---|"]
            for method, m in sorted(mech.items()):
                waste = "" if m["wasted_share"] is None else f"{m['wasted_share']:.2f}"
                lines.append(f"| {method} | {m['runs']} | {m['revin_on']:.2f} | {m['median_rank']:.0f} | {m['median_arch_rank']:.1f} | "
                             f"{m['near_repeat_share']:.2f} | {waste} |")
    lines += ["", "## Training health and checks", ""]
    for dataset in TARGETS:
        target = analysis["targets"].get(dataset, {})
        k2 = target.get("k_e4b_2_onpolicy_stops", {})
        lines.append(f"- {dataset}: K-E4b-2 on-policy stops per arm: " + ", ".join(
            f"{m} {len(v['stops'])} ({'pass' if v['passes'] else 'fail'})" for m, v in sorted(k2.items())) + ".")
        lacking = target.get("picks_without_fresh_seeds") or []
        lines.append(f"- {dataset}: registered runs whose picks lack fresh seeds: {len(lacking)}.")
        bridge = target.get("pick_backend_bridge", {})
        if bridge:
            text = f"- {dataset}: PICK_E4B devices {bridge.get('pick_e4b_devices')}"
            if "mean_sd" in bridge:
                text += (f"; on {bridge['configs']} configs with fresh seeds on both backends, PICK_E4B minus PICK is "
                         f"{bridge['mean_sd']:+.2f} [{bridge['low']:+.2f}, {bridge['high']:+.2f}] pooled seed SD")
            lines.append(text + ".")
        for method, t in sorted(target.get("training", {}).items()):
            if method == "errors":
                continue
            extra = ""
            if "zero_variance_share" in t:
                extra = (f", zero-variance groups {t['zero_variance_share']:.3f}, rivals changed the spacing in "
                         f"{t['rivals_changed_share']:.2f} of steps, invalid proposals {t['invalid']}, entropy first/last 10 "
                         f"{t['entropy_first10']:.3f}/{t['entropy_last10']:.3f}")
                if t.get("advantage_sd_mean") is not None:
                    extra += f", advantage SD {t['advantage_sd_mean']:.3f}"
            lines.append(f"- {dataset} {method}: {t['policies']} policies, {t['updates_per_policy']:.1f} updates and "
                         f"{t['episodes_per_policy']:.1f} episodes per policy, KL first/last 10 {t['kl_first10']:.4f}/"
                         f"{t['kl_last10']:.4f}{extra}.")
    lines += ["", "## Wording limits (docs/prereg_E4b.md addendum 1)", "",
              "Never: \"repairs\" or \"fixes\" E4; \"transfer win\"; \"the league helps\", \"competitive\", \"self-play\"; "
              "\"designs\" forecasters; \"transfers architecture knowledge\"; \"matches\", \"equals\" or \"as good as\" RE or "
              "TPE; \"E4 failed because\"; \"RL helps\" without \"under version 2's decoding\" and a per-target scope; an "
              "ILI-only \"win\"; \"equal compute\"; \"RQ1 is answered positively\" from E4b alone; attributing a result to "
              "relabelling, rank advantages or rivals separately unless its own registered test rejects; anything implying "
              "E4b replaces E4."]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
