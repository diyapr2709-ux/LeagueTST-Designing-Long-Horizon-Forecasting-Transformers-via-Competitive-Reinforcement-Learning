# Overall verifier audit, 28 Nov 22:38 to 29 Nov 01:57 ET (verbatim)

Requested by the owner ("run an overall verifier agent"). Read-only; scripts and raw outputs were in the
session scratchpad (verify_overall/). The subagent could not write this file itself, so the main session
copied its report here unchanged.

## How I ran it

I changed nothing in the repo. I ran Python with PYTHONDONTWRITEBYTECODE=1, and `find -newer` shows only the session's own changes. I read, hashed and listed no test rows; the vault CSVs were checked for existence only. I did not run eval_test.py, and called prereg.py only through its `validate()`. No Modal and no GPU: the one MPS unit test was hidden by a plugin. On K4F I opened no summary, no budget.json and no analysis.json written after 23:00 (G5 inside gates.py read the stale ILI budget.json and printed counts only), and I compared no qwen_re value with any other method. Three things changed during the check: the session committed ee3a8aa8 (A33 addendum 1, 23:03:55), ETTh1 batch 3 ran from 23:03:56 to 01:56, and the Mac hibernated from 23:48 to 01:52 at 1% battery (pmset log).

## 1. Gates

- pytest, run once: 301 passed, 5 skipped. 4 skips are because ConfigSpace and smac are not installed; 1 is the MPS test I hid. At ee3a8aa8, test_picks_fallback.py and test_qwen_re.py: 7 passed.
- G3 passes at both 88f23f0b and ee3a8aa8.
- G2 and G4 to G6 were run with gates.py's own functions:
  - E3: G4 22 comparisons, 0 wins; G5 310 runs per table.
  - E4: G4 3 comparisons, 0 wins; G5 85 and 80 runs.
  - PICK: G2 125 rows, worst gap 3.3e-08.
  - AB4 and AB4_registration: all six pass.
  - AB6: G6 fails ("Verdict: REVISE"). docs/ablations.md lines 12 and 140 still say "not yet computed".
  - K4F: passes, but vacuously. G5 recounted the partial 4-run ILI budget.json, and G6 rests on the registration verdict.
- Note: PICK.md (0e1ac227, 27 Nov 17:17) predates batch 2 and says it covers batch 1 only.

## 2. Ledger (11,082 rows)

- 0 duplicate lines, row_ids or keys; every row_id recomputes.
- `git log -p --follow` over 17 commits: 11,082 lines added, 0 deleted.
- Every row has a 40-character hash, a model_config and a training dict. 845e7ca (9,472 rows) and f0b5fcc (64 rows) are not ancestors of HEAD. They are pre-rewrite hashes that STATE maps to 9729789 and df76f4e, and I confirmed the trees are identical.
- Counts:
  - E1: ETTh1 2,368 + 100 + 100; ILI 3 × 2,368.
  - E3b: 64 + 64.
  - E6: ETTh1 30 per horizon; ILI 20 per horizon.
  - PICK: ETTh1 606, ILI 436.
  - REVIN: 40.
  - By device: cuda 10,994 (A10 4,329, A10G 6,665); mps 88.
- The 88 MPS rows:
  - They are exactly the ids_2 configs, labelled "modal:diyapr:..." as the 28 Nov ISSUES row says.
  - Their recipe is identical to the Modal rows, and their files are tracked with matching digests.
  - All 88 re-score with the NumPy model within 3.0e-08.
- PICK_bridge_mps: 80 records, the first 20 configs of ids_1. Recomputing mps_bridge.json gives the same values: ILI +0.08 SD, ETTh1 −0.002 SD.
- Dates: nothing was finished after 27 Nov 19:30 ET until batch 3. Its 4 rows (23:25 to 01:56) all match ids_3, with device mps, source "modal:local-mps", git ee3a8aa8, the same recipe and matching digests. The file still extends HEAD's copy.

## 3. Claims

- All 25 recorded p-values equal `leaguetst.eval.stats` exactly. My own permutation code (200k Monte Carlo draws; exact enumeration for 10 vs 10) agrees within Monte Carlo error.
- Holm rejects the same tests in every family:
  - tpe vs random @50: TPE lower, but not claimed under K7.
  - qwen_prompted vs tpe @25: Qwen worse.
  - league vs tpe_warm: GRPO worse.
- All 22 E3 claims carry k7_fallback true and claims_win false. There is no claimed win anywhere.
- Notes:
  - E4.json (b0709b44) predates A31's code change, so its three ILI claims lack the k7 flag.
  - A25's 8 ETTh1-target E4 tests on fresh-seed picks are now computable but no script computes them. My preview, which is not a record: league beats the portfolio but loses to warm-started TPE after Holm at 25 and 50, so there is no transfer win; family 2 rejects nothing.

## 4. Prereg

- final_v1.json minus its three registration fields equals results/final/prereg_spec.json and equals a fresh build_prereg_spec.py rebuild. spec_sha256 matches, and git 5bb1d544 is an ancestor of HEAD.
- 133 arms and 328 runs: 5 E6 arms × 10 seeds × 4 horizons, plus 128 E3b arms.
- Comparisons: exactly table_best vs PatchTST/42 per dataset, Holm over 2. Rank checks: 2 × 64.
- No test field. All 328 val_mse, sha256 and model_config values equal the ledger.
- All 328 checkpoints exist, are tracked and are unchanged. `validate()` returns no problem.
- Dry run of eval_test's validation preflight: 328/328 within 1e-6, worst gap 9.0e-08.
- Notes: A23's one-sided RevIN-twin test has no code yet. The prereg's git_hash predates the a5db6244 code change; this is provenance only, since the content is verified.

## 5. Rule 5

- Regenerating the report with report.py's own functions (the K4F summary skipped) is byte-identical to the committed REPORT_DRAFT.md.
- Spot checks of STATE 27 and 28 Nov match the result files:
  - 22 comparisons, no win.
  - 88 runs, 8 rc=0 lines.
  - The bridge statement.
  - K4 medians: ILI @25 0.2399 vs 0.2261 and 0.2203.
  - 132 fields, 0 disagreements.
  - TPE AUC 1.137.
- One trivial mismatch: the checkpoint size is "478 MB" in STATE and "471 MB" in ISSUES; the measured size is 483.9 MB.
- E3.md wording: "−0.47 SD [−0.71, −0.23]" is right. "Qwen weakest in-table" holds only on ILI by AUC and at budget 25; it fails at 50 (pg 1.621 > Qwen 1.567) and on ETTh1, where Qwen has the lowest AUC (1.300).
- Missing from report.py:
  - the A32/A33 "mixed backend" label and bridge offset;
  - A23's epoch-30 values;
  - a test-results section.
- Running report.py now would print the partial K4F summary.
- rescore.json's "trace_consistency_issues: 1322" are all ASHA partial-lookup incumbents, which are benign.

## 6. Rule 6

- Met: E3's in-table descriptive results (30 seeds, seed bootstrap, verify/E3, critic ACCEPT) and E4's negative result (independent re-score PASS).
- Not met:
  - the pick-reseed Holm results (no re-score);
  - K4 (medians only, mixed backend);
  - E5 and E8 (no verdict, no re-score);
  - AB-P and AB-G (AB6 REVISE).
- The test comparison will meet it only after a re-score from the saved per-window files.

## 7. K4F

- ILI seeds 0–8 and ETTh1 seeds 0–9 all check out:
  - The oracle replay reproduces charges and traces, with no double charge.
  - Every lookup is full at the drawn seed, and spent lies between 2,970 and 3,000.
  - Lookups = 20 + calls − 1, and the first 20 charges equal E3 RE's.
  - Replaying the tournament, every model child (ILI 1,015, ETTh1 834) is an unseen one-field neighbour of the parent.
  - The one fallback (ETTh1 seed 9, "no unseen one-field child") is exactly RE's own mutation.
- 0 Tracebacks. The code is unchanged since 8dc9b837 except docs and picks.py.
- The committed picks.py with K4F hidden reproduces both analysis files byte for byte.
- At 01:57 the ILI search was on seed 9 and watcher 21405 was alive.
- ETTh1 batch 3 (2 configs) is complete.
- k4f_status.txt still carries the false 21:28 "done" line.

## 8. Repo

- Status is as expected, plus batch-3 files.
- 4 commits ahead of origin/main (f0eb4b7e), 0 behind.
- 0 Co-Authored-By trailers in the 28 commits since 27 Nov. The 23 older trailers are in Soumitra's pushed commits.
- No blob over 50 MB in any commit.
- .gitignore is consistent: E3b 128, E6 200 and PICK 1,042 .pt files are tracked; the bridge .pt files are ignored.

## 9. PLAN

- Ready to tick: K5, E1, E3b, E2, E3.
- No dated outcome: K0 (the full CSVs are still in data/ and there is no vault), K2, K3.

## 10. Other

- The hibernation inflates the wall times of the ETTh1 4002 run and ILI seed 9.
- The vault digests are unverified.
- No LICENSE file; README still says "solo project".

## Final answer

1. Gates: PASS. E3, E4, PICK, AB4 and AB4_registration pass all six. AB6 fails only G6 (REVISE). K4F passes vacuously. pytest 301 passed (MPS test hidden). PICK's ACCEPT covers batch 1 only.
2. Ledger: PASS. 11,082 rows, append-only (+11,082/−0), no duplicates. All rows carry a hash and config; two hashes are pre-rewrite twins mapped in STATE. The 88 MPS rows re-score within 3e-08. The 4 new batch-3 rows are verified.
3. Claims: PASS. The 25 p-values recompute exactly, with the same Holm decisions and 0 claimed wins. E4.json lacks the k7 flags. A25's 8 ETTh1-target E4 tests are uncomputed; my preview shows no win.
4. Prereg: PASS. It equals the spec and a fresh rebuild. 2 comparisons with Holm over 2; no test field; 328 checkpoints are committed with matching digests. The validation preflight dry run gives 328/328 within 1e-6.
5. Rule 5: PASS with notes. The regenerated draft is byte-identical. E3's "Qwen weakest in-table" holds only for ILI by AUC. report.py lacks the mixed-backend labels, A23's epoch-30 values and a test section.
6. Rule 6: NOTE. Only E3's descriptive results and E4's negative result meet it. Picks, K4, E5, E8 and AB-P/AB-G do not.
7. K4F: PASS. 19 finished seeds replay exactly, and every child is a valid one-field neighbour of its parent. The ILI search is on seed 9 with the watcher alive. 0 Tracebacks.
8. Repo: PASS. 4 commits ahead and 0 behind origin/main. 0 trailers since 27 Nov. No blob over 50 MB; .gitignore is consistent.
9. PLAN: NOTE. Tick K5, E1, E3b, E2 and E3. K0, K2 and K3 have no dated outcome.
10. Other: NOTE. The Mac hibernated at 1% battery from 23:48 to 01:52, pausing every job. No LICENSE; README says "solo".

**Blocking for 30 Nov:** none found. Preconditions:
- Run on AC power with no other jobs.
- Point LEAGUETST_VAULT at CSVs whose sha256 matches the manifest's source_sha256.
- No history rewrite, so G3 in the preflight still passes.

**Owner actions:**
- Log K0 with a date.
- Commit the RevIN-twin test code before the run.
- After scoring, commit test_final_v1/ and test_access.log together, and have the verifier re-score from the saved files (`--analyze-only`).
- Have the session:
  - compute and re-score the A25 tests;
  - get a PICK re-review covering batches 2 and 3;
  - get verdicts for E5 and E8;
  - fix report.py's labels, and avoid running it until both K4F summaries are rewritten;
  - ask Anirudh for AB6 B1.
- Add a LICENSE file and fix the README authorship.

VERDICT: PASS. Record integrity, the gates, the claims, the prereg (all 328 checkpoints reproduce validation) and K4F integrity all hold, and nothing found breaks or invalidates the 30 Nov test evaluation.
