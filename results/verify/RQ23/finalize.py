"""Assemble verdict.txt, README.md and the PASS markers from the re-score outputs under results/verify/RQ23/."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import HEAD, ROOT, sha256  # noqa: E402

TODAY = date.today().isoformat()
VERIFY = ROOT / "results" / "verify"


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def load(name):
    return json.loads((HERE / name).read_text())


head_now = git("rev-parse", "HEAD")
dirty = git("status", "--porcelain", "--", "leaguetst", "scripts")
anova_diff = git("diff", "HEAD", "--", "results/anova/")
inputs = ["results/ledger.jsonl", "results/e5/ETTh1_T336.json", "results/e5/ILI_T24.json", "results/e5/ETTh1_T336_e4b.json",
          "results/e5/ILI_T24_e4b.json", "results/fidelity/ETTh1_T336.json", "results/fidelity/ILI_T24.json",
          "results/anova/ETTh1_T336.json", "results/anova/ILI_T24.json", "results/anova/ETTh1_T336_log.json",
          "results/anova/ILI_T24_log.json", "results/anova/ETTh1_T336_blockboot.json"]
input_status = {}
for p in inputs:
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", p], cwd=ROOT, capture_output=True).returncode == 0
    clean = subprocess.run(["git", "diff", "HEAD", "--quiet", "--", p], cwd=ROOT).returncode == 0
    input_status[p] = (tracked, clean, sha256(ROOT / p))
dir_status = git("status", "--porcelain", "--untracked-files=all", "--", "results/search", "results/e4b/search",
                 "results/runs/E1/ETTh1_T336_s2021/perwindow")

a24 = {n: load(f"a24a4_{n}_rescore.json") for n in ("ETTh1_T336_e4", "ETTh1_T336_e4b", "ILI_T24_e4", "ILI_T24_e4b")}
a37, a38, a39, rep = load("a37_rescore.json"), load("a38_rescore.json"), load("a39_rescore.json"), load("report_check.json")

report_ok = (rep["regenerated_identical_to_docs_REPORT_DRAFT"] and all(not v["untraced"] for v in rep["sections"].values())
             and all(not v for v in rep["never_write_hits"].values()) and not rep["a37_interaction_lines_without_seed_noise"])
prov_ok = (head_now == HEAD and not dirty and not anova_diff and all(t and c for t, c, _ in input_status.values())
           and not dir_status)

a24_pass = all(v["pass"] for v in a24.values()) and prov_ok and report_ok
a37_pass = a37["pass"] and prov_ok and report_ok
a38_pass = a38["pass"] and prov_ok and report_ok
a39_pass = a39["pass"] and prov_ok and report_ok
overall = a24_pass and a37_pass and a38_pass and a39_pass

a24_max_repro = max(v["e5_reproduction"]["max_abs_diff"] for v in a24.values())
a24_max_agree = max(v["readability_agreement"]["max_abs_diff"] for v in a24.values())
a24_values = sum(v["readability_agreement"]["values_compared"] for v in a24.values())
a24_repro_values = sum(v["e5_reproduction"]["values_compared"] for v in a24.values())
a37_values = sum(v["values_compared"] for v in a37["files"].values())

pf = lambda b: "PASS" if b else "FAIL"
lines = [
    pf(overall),
    f"A24 addendum 4: {pf(a24_pass)}. Four files, git_hash {HEAD[:8]}; every file reproduced=true, mismatches=0; my own replay "
    f"reproduces the four E5 files at max |diff| {a24_max_repro:.1e} ({a24_repro_values} values, tolerance 1e-12) and agrees with "
    f"the four readability files on every value, max |diff| {a24_max_agree:.1e} over {a24_values} values.",
    f"A37: {pf(a37_pass)}. Four half files, git_hash {HEAD[:8]}, table E1; recomputed from the ledger rows by two routes, "
    f"max |diff| {a37['max_abs_diff']:.1e} over {a37_values} values; whole-table results/anova files unchanged "
    f"(git diff HEAD empty; committed byte-for-byte test 4 passed).",
    f"A38: {pf(a38_pass)}. results/temporal/ETTh1_T336_splithalf.json, git_hash {HEAD[:8]}; 2368 per-window digests checked, "
    f"recomputed from the files, max |diff| {a38['max_abs_diff']:.1e} over {a38['values_compared']} values.",
    f"A39: {pf(a39_pass)}. results/optimism/selection_seeds.json, git_hash {HEAD[:8]}; recomputed from the E6 and E1 rows, "
    f"max |diff| {a39['max_abs_diff']:.1e} over {a39['values_compared']} values (Welch intervals also checked against scipy).",
    f"Report: {'OK' if report_ok else 'PROBLEM'}. scripts/report.py regenerated into the scratchpad is identical to "
    f"docs/REPORT_DRAFT.md; every number in the A24 addendum 4, A37, A38 and A39 sections traces to these files; no never-write phrase.",
    f"Provenance: {'OK' if prov_ok else 'PROBLEM'}. HEAD {head_now[:8]}; leaguetst/ and scripts/ clean; every named input tracked and "
    f"identical to HEAD.",
]
(HERE / "verdict.txt").write_text("\n".join(lines) + "\n")

covered = {
    "a24": [ROOT / "results" / "e5" / n for n in ("ETTh1_T336_readability.json", "ETTh1_T336_readability_e4b.json",
                                                   "ILI_T24_readability.json", "ILI_T24_readability_e4b.json")],
    "a37": [ROOT / "results" / "anova" / n for n in ("ETTh1_T336_in_off.json", "ETTh1_T336_in_on.json", "ILI_T24_in_off.json",
                                                      "ILI_T24_in_on.json")],
    "a38": [ROOT / "results" / "temporal" / "ETTh1_T336_splithalf.json"],
    "a39": [ROOT / "results" / "optimism" / "selection_seeds.json"],
}
markers = {"a24": (a24_pass, VERIFY / "E5_readability" / "readability_verified", lines[1]),
           "a37": (a37_pass, VERIFY / "E8" / "halves_verified", lines[2]),
           "a38": (a38_pass, VERIFY / "E8" / "splithalf_verified", lines[3]),
           "a39": (a39_pass, VERIFY / "E6" / "optimism_verified", lines[4])}
written = []
for key, (ok, path, line) in markers.items():
    if ok:
        path.parent.mkdir(parents=True, exist_ok=True)
        body = [f"{TODAY} Verifier (results/verify/RQ23/): {line}", "Covers:"]
        body += [f"  sha256 {sha256(p)}  {p.relative_to(ROOT)}" for p in covered[key]]
        path.write_text("\n".join(body) + "\n")
        written.append(str(path.relative_to(ROOT)))

# README
rd = ["# Verifier re-score: A24 addendum 4, A37, A38, A39 (RQ2 and RQ3 descriptive analyses)", "",
      f"Independent verifier, {TODAY}. Registrations: docs/PLAN.md (A24 addendum 4, A37, A38, A39, 3 Dec 2026). Analyses run once "
      f"each by the experimenter at HEAD {HEAD} with a clean leaguetst/ and scripts/ tree (run logs: scratchpad rq23_runs/).",
      "Only results/verify/ was written; nothing else was edited, staged or committed. CLAUDE.md rules bind: validation only, no test "
      "rows, results/final/ and results/revalidation/ never read.", "",
      "## Verdict", "", "```"] + lines + ["```", "",
      "## What was checked and how", "",
      "1. Provenance. `git rev-parse HEAD` equals the git_hash recorded in all ten output files. `git status --porcelain -- "
      "leaguetst scripts` is empty. Every input the registrations name is tracked and byte-identical to HEAD: the ledger, the four "
      "E5 files, the two fidelity files, the five whole-table results/anova files, the 13 results/search and 80 results/e4b/search "
      "run files, and the 2,368 per-window files (`git status --untracked-files=all` over those folders is empty). "
      "`git diff HEAD -- results/anova/` is empty, so the whole-table files are unchanged byte for byte; the registered byte-for-byte "
      "test (`LEAGUETST_REAL_FILES=1 pytest tests/test_anova_halves.py -k committed`) was rerun here: 4 passed, tree unchanged. "
      "The first launch of A24 addendum 4 and A37 failed on argparse (exit 2, logs 02_/03_, 15:42:43 to 15:43:01) and wrote nothing: "
      "06_status_after.txt (15:43:10) lists only results/optimism/ and results/temporal/ as new, and each e5 and anova output's "
      "mtime equals the mtime of its own rerun log (12_/13_, 15:44:00 to 15:47:58), so no file was written twice.",
      "2. Independent recomputation, from the inputs the registrations name, with my own code under this folder (nothing under "
      "scripts/ imported; the ledger is read with my own JSON-lines reader):",
      "   - rescore_a37.py: E8's balanced two-way ANOVA within each instance_norm half, fields parsed from each row's model_config "
      "(stride level half/full from stride and patch_len), by direct cube means and by least-squares model comparison; main-effect "
      "shares, marginal means and counts per level, best architecture and setting; also checks each half is 74 x 16.",
      "   - rescore_a38.py: sha256 of each per-window file against the ledger, mean within 1e-4 of best_val_mse, h = floor((N - 672)/2), "
      "halves, own average-rank Spearman (cross-checked with scipy.stats.spearmanr), ranks of the other half's best, overall and "
      "within instance_norm.",
      "   - rescore_a39.py: E6 rows at the two selection horizons, min of val_curve[:30] and best_val_mse per seed, own Welch "
      "difference and Welch-Satterthwaite interval (cross-checked with scipy ttest_ind(equal_var=False).confidence_interval), "
      "config ids rebuilt from model_config with my own format string, GPUs, row ids, table_best's E1 reference values.",
      "   - rescore_a24a4.py: an independent replay of E5's loop. The referee is rebuilt from the committed leaguetst library "
      "(Table, Space, _features) and sklearn exactly as A24 registers it (DRAW_SEED 150 permutation, slice [150, 450), "
      "GradientBoostingRegressor(100, depth 3, random_state 0) on the log seed-2021 best, features at the table's chosen k); seed SD "
      "(A20 pooled SD with the shared seed left out when fewer than half the configs have two seeds), true and final values, the "
      "matcher (same instance_norm group, positions within 3 x 5, 5 nearest, one rng.integers draw per proposal), the plain draws "
      "(rng.choice without replacement), tau-b by own pair counting (cross-checked with scipy on every proposal set), top-2 regret, "
      "the random-pair regret R by the sorted-weights formula, SD of true values, near-tie share and separated-pair tau, the "
      "2022-2023 held-out label, the seen-seed count, and the t intervals are all my own code. The generator is default_rng(0) "
      "consumed per run as 200 matched then 200 plain draws, runs of unlisted methods skipped first. My replay reproduces every "
      "recorded E5 per-run value (tau_true, tau_final, top2_regret_sd on proposals, matched and plain), k, seed_sd, interval level "
      "and sources at 1e-12, and agrees with every value in the four readability files (per-run values, summaries, intervals, "
      "seen-seed counts and share, skipped methods, values_compared).",
      "3. Registered conditions. Every readability file has reproduced=true, mismatches=0 and an empty refusal list, tolerance 1e-12, "
      "n_matched 200; only the methods the recorded E5 file lists are reported (10 qwen_re runs skipped in each E4-era file, as "
      "recorded). A37 halves: seeds per config equal the whole table's (1 on ETTh1, 3 on ILI), full 74 x 16 product, raw scale. "
      "A38: 2,368 distinct seed-2021 configs, L + T = 672 for every row, worst mean gap 2.6e-08, halves share no hour "
      "(window 935 ends at hour 1606, window 1609 starts at hour 1609). A39: exactly one row per seed 2021 to 2030 per arm, one "
      "model config per arm, 100-epoch curves.",
      "4. Report. check_report.py imports scripts/report.py with OUT redirected to the scratchpad (docs/ not written); the regenerated "
      "draft is byte-identical to docs/REPORT_DRAFT.md in the working tree. Every number printed in the A24 addendum 4 column and "
      "spread table, the A37 and A38 paragraphs and the A39 table traces to a value in these ten files (formatted as report.py "
      "formats it), to the E5 files (the ETTh1 plain sentence) or to a registered constant; report_check.json lists the sections. "
      "None of the registered never-write phrases appears in those sections; arms are listed by name, not ordered by value; the "
      "ETTh1 interaction column and caption say 'plus seed noise'; A39's sentences are withheld until the marker exists, A37 and "
      "A38 say 'pending verifier re-score' until theirs do.",
      "5. CLAUDE.md. All four analyses read validation values only (best_val_mse, val_curve, per-window validation errors, "
      "Table.true_value). None of scripts/e5_readability.py, anova.py, split_half.py, anova_blockboot.py, selection_optimism.py or "
      "my scripts reference results/final, results/revalidation or any test split; data/ was not opened.", "",
      "## Maximum absolute differences", "", "| analysis | file | values compared | max abs diff | mismatches |", "|---|---|---|---|---|"]
for n, v in a24.items():
    rd.append(f"| A24 add. 4 (E5 reproduction, 1e-12) | {v['e5_file']} | {v['e5_reproduction']['values_compared']} | "
              f"{v['e5_reproduction']['max_abs_diff']:.2e} | {len(v['e5_reproduction']['mismatches'])} |")
    rd.append(f"| A24 add. 4 (agreement, 1e-9) | {v['file']} | {v['readability_agreement']['values_compared']} | "
              f"{v['readability_agreement']['max_abs_diff']:.2e} | {len(v['readability_agreement']['mismatches'])} |")
for n, v in a37["files"].items():
    rd.append(f"| A37 | {n} | {v['values_compared']} | {v['max_abs_diff']:.2e} | {len(v['mismatches'])} |")
rd.append(f"| A38 | ETTh1_T336_splithalf.json | {a38['values_compared']} | {a38['max_abs_diff']:.2e} | {len(a38['mismatches'])} |")
rd.append(f"| A39 | selection_seeds.json | {a39['values_compared']} | {a39['max_abs_diff']:.2e} | {len(a39['mismatches'])} |")
rd += ["", "## File hashes (sha256)", "", "Outputs re-scored:", ""]
for key in ("a24", "a37", "a38", "a39"):
    for p in covered[key]:
        rd.append(f"- {sha256(p)}  {p.relative_to(ROOT)}")
rd += ["", "Inputs (all tracked, identical to HEAD):", ""]
for p, (t, c, h) in input_status.items():
    rd.append(f"- {h}  {p}  ({'tracked' if t else 'UNTRACKED'}, {'clean' if c else 'MODIFIED'})")
rd += ["", f"Markers written (PASS only): {', '.join(written) if written else 'none'}.", "",
       "## Files in this folder", "",
       "common.py (helpers), rescore_a24a4.py, rescore_a37.py, rescore_a38.py, rescore_a39.py, check_report.py, finalize.py; outputs "
       "a24a4_<setting>_<tag>_rescore.json, a37_rescore.json, a38_rescore.json, a39_rescore.json, report_check.json, "
       "report_sections.md, verdict.txt.", "",
       "## Notes for the critic (not blocking)", "",
       "- A39 also prints a Welch difference and interval on the best-epoch value; the registration says only 'the final value beside "
       "it'. The code verifier flagged this (A39-n1); the values are correct, the reading is the critic's call.",
       "- A38 ranks are 1 + the number strictly below; a tie at the best would refuse the output. Neither happened on the real file.",
       "- The A24 addendum 4 replay imports the committed leaguetst library for the referee's features and the Table, the same "
       "primitives E5 and A24 addendum 3 were verified on; everything the addendum adds is re-implemented here.",
       "- 'ILI norelabel2 search seeds 5 and 6 proposed one identical set' (Stated now): the two runs have identical per-run values "
       "in the file and are counted twice in the t interval, as registered; the column caption says so, the spread caption does not."]
(HERE / "README.md").write_text("\n".join(rd) + "\n")
print("\n".join(lines))
print("markers:", written)
