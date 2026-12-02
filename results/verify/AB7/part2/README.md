Verdict: PASS

# Independent verification of AB7 part 2 (break-even accounting, T1-4), HEAD a4dd930f

Scope: docs/prereg_ablations.md, Amendment AB7 Part 2 and the "AB7 part 2 note" (2 Dec 2026); output
results/ablations/AB7-breakeven.json and .md; code scripts/ablations/breakeven.py at 38a11070.
Descriptive and post hoc: nothing here is a claim under CLAUDE.md rule 6.

How: results/verify/AB7/part2/verify.py was written from the registration text alone, before the builder's script
or test was opened. It uses only the primitives the note names (leaguetst.search.replay and scripts/replay.py's
observation_noise). The ledger reader, the check against E3, S_g, the advantage conversion, the sentence rule and
the SU accounting are its own. All values and the comparison are in verify_out.json. Run:
`.venv/bin/python results/verify/AB7/part2/verify.py` (about 3 s).

## Reasons for PASS

- 909 numeric values compared, with no mismatch in any exact or structural check. Covered: every Delta* (2 tables,
  13 arms, b in {25, 50}, K in {1, 10, 100}) with its budget, extra full runs, capped count, held-out share,
  information-only bootstrap interval, per-seed values and regret at b and at the extended budget; D(K); random
  search's regret at 25 and 50; the S_g values; the four advantages (raw MSE and SD units: value, low, high); U and
  D in the sentences; SU per job, SU per policy per job, and SU per policy per arm.
- Matched exactly: the arm sets, the four sentences, the reached-K lists, the not-monotone flags (all empty), the
  advantage row names and labels, the job ids, the policy counts per job and per arm, the capped counts (all 0) and
  the replay budgets (10,255 and 12,875 epochs).
- **Largest absolute difference: 7.1e-15** (ILI grpo_norelabel2_from_ETTh1, extra_full_runs, from float order of
  operations). Every Delta*, D(K), interval and advantage agrees to 0.
- E3 check, done independently: on both tables, for all 30 seeds, my replayed trace up to 100 full-run equivalents
  equals E3's random run in results/search/E3/<t>/cpu_runs.jsonl. Its charges also match (an extra check), and so
  does noise_sd. My random-search regret at 25 and 50, in exact-SD units, equals E3's own summary.json to within
  4.4e-16, with the same held-out shares (ETTh1 0.367 and 0.400; ILI 1.0).
- S_g: E4's grpo_league_from_<src> in analysis.json equals the diagnosis value on both targets (8754.7 and 11214.0).
- The four sentences:
  - ETTh1 league2: "reaches the in-table break-even at K = 1, 10, 100 (different endpoints, descriptive)".
  - ETTh1 league_e4, ILI league2 and ILI league_e4: "below the in-table break-even at every K (different
    endpoints, descriptive)".

## Robustness (descriptive only)

- **Exact table SD instead of the printed constants (0.0132, 0.009787): no sentence changes.** It cannot, because U
  and D(K) are divided by the same constant. The margins move by less than 4e-4 SD.
- How close each sentence is to flipping, as U minus D(K) in SD units:

  | target and arm | U | D(1), D(10), D(100) | U - D(100) | edge K and U - D(edge) |
  |---|---|---|---|---|
  | ETTh1 league2 ("reaches 1, 10, 100") | +0.650 | -0.080, +0.060, +0.043 | +0.607 | K=10: +0.590 |
  | ETTh1 league_e4 ("below") | -0.950 | +0.125, +0.025, +0.079 | -1.029 | K=10: -0.975 |
  | ILI league2 ("below") | -0.040 | +0.100, +0.078, -0.017 | **-0.023** | K=100: -0.023 |
  | ILI league_e4 ("below") | -0.587 | +0.101, +0.087, -0.017 | -0.570 | K=100: -0.570 |

- **ILI league2 is close to flipping (0.023 SD).** Its D(100) is negative, and it rests on 3 of the 30 search seeds
  whose incumbent changes in the 3.5 to 3.8 extra full runs. As information only (not registered, enters no rule):
  a joint seed bootstrap of D(K) (4,000 draws, default_rng(0), the same seeds for both b) keeps "below" in 71% of
  draws. The other 29% give a "reaches" form: 17% at K = 100, 6% at K = 10, 100, 4% at K = 1, 100 and 2% at all
  three. The other three sentences keep their text in 100% of draws.
- **Delta* is negative in some cells.**
  - ETTh1: b=25, K=10 for 6 of 7 arms. b=25, K=1 for league2 (-0.164) and none2.
  - ILI: b=25, K=100 for all 6 arms (-0.059).
- **Delta* is not monotone in K.**
  - ETTh1: at b=25 for every arm, and at b=50 for league2. D(K) is not monotone for any ETTh1 arm; for example,
    league2's D(1) = -0.080 is below its D(10) = +0.060.
  - ILI: at b=50 for every arm (K=10 above K=1). D(K) itself is non-increasing on ILI.
  - No arm hits the note's flag case (U < D(100) but U >= D(K) for a smaller K).
- ETTh1 is in-sample, labelled so. The held-out share of incumbents in the extended cells is 0.03 to 0.43, so
  ETTh1's Delta* mostly measures winner's-curse noise on one-seed configs. ETTh1 league2's "reaches" sentence comes
  from a wide advantage interval (point -0.095, upper end +0.650) set against a break-even near zero or negative. It
  does not say that the arm beats random search.

## Process and hard-rule checks

- Order, by commit time:
  - note 5a796ec0, 2026-12-02 14:11:54 -0500 (docs/prereg_ablations.md only, +45 lines);
  - code 38a11070, 14:17:42 (script and test only);
  - output a4dd930f, 14:18:46 (JSON and .md only).
- T1-1 (8721daf3, 1 Dec 18:02) is an ancestor of the note, as AB7 requires before Part 2 reads analysis.json.
- No change to scripts/, leaguetst/ or tests/ after 38a11070. The output's script_sha256 equals the file at HEAD.
- Provenance git_hash is 38a11070d1f591850a513173abdacda018cce913, without "-dirty".
- results/ledger.jsonl is unchanged against origin/main (empty diff).
- The code reads only E1 ledger rows: picks.ledger filters on item, dataset and horizon, and provenance records
  items_read ["E1"]. Row counts are 2,568 (ETTh1 T336) and 7,104 (ILI T24), equal to my own reader's.
- The code makes no reference to data/, test splits, PICK_E4B rows or results/e4b/picks.
- Privacy, for the 5 files changed since origin/main: no file contains the job-record folder name, the host domain or
  the cluster path prefix. No line added by this branch contains any of them, or the cluster name. These strings
  were read from the data at run time and are not written here. My own three files are clean too (checked the same
  way).

## Tests

`timeout 540 .venv/bin/python -m pytest -p no:cacheprovider -q -rfEs` exited 0: **388 passed, 0 failed, 5 skipped**.
The skips are ConfigSpace (1), smac (3) and MPS (1). pyproject's addopts "-q" plus the command's "-q" hides the count
line, so the counts come from the progress lines.

## Findings

All non-blocking:

1. **Summary row order.** The committed .md does not byte-match breakeven.summary_md() run on the committed JSON.
   The JSON is written with sort_keys and the .md from the in-memory dict, so only the order of the Delta* table rows
   differs (E4 arms first in the .md). The lines and values are identical.
2. **ILI league2 is fragile.** Its sentence ("below ... at every K") is 0.023 SD from becoming "reaches ... at
   K = 100". That margin rests on a negative D(100) driven by 3 of 30 seeds. The report should present it as
   fragile, not as a margin.
3. **Small differences from the note's text, with no effect on any value:**
   - capped uses a strict "spent < budget" ("before that budget"). No run exhausted the table.
   - The check that E4 league equals the diagnosis uses math.isclose(rel_tol=1e-9), where the note says "equals".
     The values are exactly equal.
   - The SU reader does not require verdict "PASS" in the verified record. All seven records read PASS.
   - check_e3 compares trace and noise only, as the note says. My check also found the charges identical.
4. **Per-arm SU is not in the note.** The per-arm "SU per policy" (the mean over an arm's policies of its job's SU
   per policy) is an addition the note did not define, so the code settled it silently. It is labelled as a job
   average, not split by arm, and should not be read as an arm-specific cost.
5. **K = 1 range.** AB7's "about 290 to 374 beyond b" at K = 1 covers E4's arms only. The E4b arms run from 208.8
   (ETTh1 league2) to 379.1 (ILI none2) extra full runs. The output stores the actual values.
6. **Decoy path in the test.** tests/test_ab7_breakeven.py builds a synthetic adapter path under a scratch-style
   prefix with a decoy name ("decoy-scratch-name"), and asserts that the scratch prefix never reaches the output. It
   is a decoy with no real host, folder or cluster content.
7. **Pre-existing, not from this branch.** Three things on origin/main identify the cluster:
   - docs/prereg_ablations.md line 895 (AB7 Part 1 (e), commit 7c9049e0) names the cluster.
   - The job-record folder under results/ is named after the cluster and is tracked (2,073 files).
   - The 20 tracked training.jsonl files carry the host domain and cluster paths.

   Flagged for the owner under the project's rule against cluster and institution names. Out of scope for this
   item.
8. **Note-before-Delta* cannot be fully checked.** The bytecode cache of breakeven.py is dated 14:14:24, between
   the note and the code commit, which fits the declared order. That no Delta* was computed before the note rests on
   the note's own disclosure (one timing replay, no regret). Commit times cannot show it.

## Re-check (2 Dec 2026, after the summary-only revision; HEAD ce66be6c)

Confirmed.

1. **results/ablations/AB7-breakeven.json at ce66be6c differs from a4dd930f's only in provenance.git_hash and
   provenance.script_sha256.**
   - Checked two ways: a textual diff (two lines) and a parsed leaf-by-leaf comparison.
   - The new git_hash is ec16504043d11da912b472fee7513eb205027f88, without "-dirty".
   - The new script_sha256 equals the sha256 of scripts/ablations/breakeven.py at ec165040.
   - I re-ran verify.py's comparison against the ce66be6c JSON, writing its output outside the repository so the
     committed verify_out.json stays the record of the first check. Again 909 values with no mismatch, the same
     largest difference (7.1e-15), and the same four sentences.
2. **compute() and everything it calls are unchanged between 38a11070 and ec165040.**
   - `git diff 38a11070 ec165040 -- scripts/ablations/breakeven.py` touches only lines from 332 on: new summary
     helpers (ADVANTAGE_HEADER, SU_HEADER, _ks, sentence_lines, target_line), summary_md() and main().
   - Everything compute() calls is defined above line 332 and is untouched: source_epochs, harness, replay, check_e3,
     regrets, capped, delta_star, advantage, sentence, find_row, job_records, trained_policies, su_section and
     target_result.
   - No other file under scripts/ or leaguetst/ changed between 38a11070 and ce66be6c (common.py, headroom.py,
     picks.py and replay.py included).
   - main() now builds the summary from the JSON as written.

Side effects:
- **Finding 1 above is resolved.** The committed .md now equals summary_md() run on the committed JSON, byte for byte.
- tests/test_ab7_breakeven.py: 20 passed.
- Privacy, for all 11 files changed since origin/main: no line this branch added contains the job-record folder
  name, the host domain, the cluster path prefix or the cluster name. The only hits are the test's decoy
  scratch-style prefix (finding 6).
- docs/STATE.md, docs/ISSUES.md and docs/prereg_ablations.md contain the cluster name only in lines already on
  origin/main (finding 7, pre-existing).
