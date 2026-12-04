# RQ3C record (A35): critic's verdict, 2026-12-03

Reviewed at 7b84844f (HEAD moved to 1c3220af during the review). Verifier PASS in results/verify/RQ3C/record_verifier.md;
A35 addendum 1 fallback check PASS in results/verify/RQ3C/preflight_val.json. Blocking items 1 to 4 are applied in
docs/PLAN.md (dated correction to addendum 3), docs/STATE.md and scripts/report.py (rq3c_section, arms_section caption);
items 5 to 8 are pre-test steps recorded in docs/STATE.md as they land. The critic's report follows verbatim.

**Verdict: REVISE**

The RQ3C record itself is sound. All departures were dated before any value existed, the bridge rules out a device threat on validation, the fallback check passed, and final_v2 leaves final_v1's primaries unchanged. The validation section in the report does three things before the test that A35 addendum 1 leaves to the test. Several pieces needed before the test are also still missing.

Read: PLAN A35 with addenda 1 to 3, A23 and A7; docs/verdicts/RQ3C_registration.md; RQ3 plan sections 1, 3, 6 and 7; STATE (top three entries); zaratan_verify.json, zaratan_sacct.json and zaratan_job.json; the 80 RQ3C ledger rows and E6's ETTh1 rows; report.py (arms_section and rq3c_section) and REPORT_DRAFT; E8.md; reasoning_RQ3; rq3c_val_check.py and its output; results/verify/RQ3C/record_verifier.md; ratio_test.py; revin_twin_test.py; eval_test.py (preflight and analyze); prereg.py validate; build_prereg_spec.py; owner_test_run.sh; prereg/final_v1.json. HEAD moved to 1c3220af (verifier PASS) while I was reviewing. I built a trial final_v2 spec into the scratchpad only; nothing in the repo was written. No data, results/final or results/revalidation file was opened.

**Findings on the five questions**

1. **Dating.**
   - Addendum 1 was committed at 16:10:39 ET, addendum 2 at 16:57:27 and addendum 3 at 17:04:30.
   - The MIG job was submitted at 17:08:13 ET and started at 17:08:17 on gpu-b11-6.
   - The first record finished at 17:23:09 ET, the fetch was at 18:27:22 and the ledger append at 18:28:14.
   - All 80 records carry git 40a6d054 (the addendum 3 commit). The registered files are unchanged since then and all 6 digests match.
   - The teammate's rename of the bridge arm to patchtst42_paired (17:15 to 17:31) came after the code was shipped, so it did not touch the job.
   - The device does not threaten comparability on validation. The bridge reproduces E6's PatchTST/42 seed by seed: largest per-run gap 0.0011, mean 0.00028, same best epoch in 25 of 40 runs, per-horizon mean offset at most 7e-5.
   - The slower epochs (about 4 s against E6's 1.05 s) and the four threads affect speed only.
   - The bridge does not cover the RevIN-off shape across devices. That only matters for the descriptive table_best-vs-RevIN-off interval that separates outcomes (a) and (b), where the offset is printed beside it.
   - One factual error: addendum 3 says the A100 job "was cancelled at 17:10 ET", but the commit is dated 17:04:30.
2. **The validation section.**
   - The heading is labelled well.
   - The "seeds with RevIN-off lower" column and the per-seed difference sentence are the paired reading that addendum 1 removed ("paired by seed means only the same seed numbers"). At 10 of 10 they imply a sign-test p of about 0.001, on the windows where the RevIN-off hypothesis was formed. That is a test in all but name.
   - Putting table_best beside RevIN-off lets a reader decide between outcomes (a) and (b) before the test. The endpoint values give "about 92% of the gap recovered" in one subtraction, from a selection-optimistic, cross-device arm.
   - The caption's "neither carries the selection optimism" is overstated. The normalisation choice was found on these windows, each checkpoint is the best of 100 validation epochs, and the DLinear precedent (PLAN A7) applies.
3. **Wording now.** See the two lists at the end.
4. **Per-horizon pattern.**
   - It touches no registered reading: there is no per-horizon test, and A23's month prediction is about E1's T=336 pairs.
   - The registered endpoint is a raw mean over horizons. On validation about 72% of the RevIN-off-minus-bridge endpoint difference comes from T=720 and about 98% from T=336 plus T=720 (my arithmetic, not for the docs).
   - At T=336 and T=720 the bridge reaches its best epoch at 4 to 17, so the long-horizon pattern depends on the training recipe.
   - The risks are a story told horizon by horizon, or an endpoint over a subset of horizons. rq3c_test.py must hard-code the four horizons.
5. **What remains before the test, and final_v1's primaries.**
   - Fallback check: 80 of 80 runs within 1e-6 (worst gap 5.4e-8), full grid. By the fixed rule, final_v2 must now be built. results/verify/RQ3C/preflight_val.json is still uncommitted.
   - Trial final_v2 build (the registered command, into the scratchpad): 135 arms and 408 runs. The two comparisons and two rank checks are identical to final_v1, no E6 arm changed, and only patchtst42_bridge_ETTh1 and patchtst42_revin_off_ETTh1 are added.
   - eval_test seeds each comparison's permutation and bootstrap from the spec's seed, and Holm is still over 2 comparisons. So final_v1's primary p values and intervals do not change.
   - Not done: rq3c_test.py does not exist, owner_test_run.sh is not re-pointed, and the gates G1 to G6 for RQ3C are not recorded.

**Blocking, for the record**

1. docs/PLAN.md A35 addendum 3 and docs/STATE.md: "cancelled at 17:10 ET" appears in a commit dated 17:04:30 ET. Append a dated correction and leave the original line as written: "Correction (date): Slurm 24405708 ended at <sacct End> ET; addendum 3 was committed at 17:04:30 ET, before the MIG job was submitted (17:08:13 ET) and before any RQ3C record existed (first finished 17:23:09 ET)."
2. scripts/report.py rq3c_section, the paired count:
   - Delete the column "seeds with RevIN-off lower".
   - Delete the sentence "RevIN-off minus bridge per seed: mean …, N of 10 seeds lower, range … to …".
   - Add a per-arm SD for the bridge and RevIN-off, per horizon and on the endpoint.
   - Add: "No statistic is computed on validation; the registered statistic is unpaired and on the test split (A35 addendum 1)."
3. scripts/report.py rq3c_section and arms_section, table_best:
   - Remove the "table_best (E6)" column and "table_best (E6) {em(et)}" from the endpoint sentence.
   - Add: "table_best is not set beside these arms here: table_best minus RevIN-off decides between outcomes (a) and (b) of A35 addendum 1 and is read on the test split only; on validation it would carry table_best's selection on these windows and a device difference (A10G against MIG)."
   - Append to the arms_section caption: "RQ3C's RevIN-off arm is not compared with table_best before the test (A35 addendum 1, outcomes (a) and (b))."
4. scripts/report.py rq3c_section caption: replace "Neither RQ3C arm was chosen on these windows, so neither carries the selection optimism of table_best (shown for reference, E6)." with: "Neither RQ3C arm was chosen among configs on these windows, but the RevIN-off hypothesis was formed on them (E1, E8, the A23 twin), each run's checkpoint is the best of its 100 validation epochs (as in E6), and on ETTh1 a model without RevIN (DLinear) has had lower validation and higher test MSE than PatchTST/42 (PLAN A7). These validation values do not anticipate the registered test reading."

**Blocking, before final_v2 is committed and before any test row is read**

5. The outcomes leave a gap. Nothing covers "p at most 0.05 and the table_best minus RevIN-off interval entirely above zero", and the interval's level and code are not fixed. Add a dated A35 addendum 4: "(a) applies when p is at most 0.05 and the interval does not lie entirely below zero; the report states whether it includes zero or lies above it. The interval is leaguetst.eval.stats.endpoint_bootstrap with a = table_best_ETTh1, b = patchtst42_revin_off_ETTh1, 4,000 resamples, seed 0, blocks L + T, 95% two-sided percentile, computed by scripts/rq3c_test.py, which prints the branch (a), (b) or (c) mechanically."
6. Write scripts/rq3c_test.py, with synthetic tests, and put its digest in docs/rq3c.sha256. It must:
   - use the arms patchtst42_revin_off_ETTh1 and patchtst42_bridge_ETTh1;
   - hard-code horizons 96, 192, 336 and 720, with no option to change them;
   - refuse unless each arm has seeds 2021 to 2030 at every horizon;
   - run the exact one-sided permutation over 184,756 relabellings, with "lower" meaning p at most 0.05;
   - compute the RevIN-off minus bridge interval with endpoint_bootstrap, plus the interval of item 5;
   - compute the test offset per horizon (bridge minus patchtst42_ETTh1), with each E6 run's GPU;
   - give per-horizon means as descriptive only, with no per-horizon p;
   - read only committed per-window files.
7. scripts/ratio_test.py:
   - Extra pairs still emit `more_than_5pct_lower` and print "more than 5% lower: …". A35 addendum 1 says the RQ3C ratio carries no threshold claim, so remove both for extra pairs.
   - The docstring example `--pair patchtst42_revin_off patchtst42_paired` names an arm that does not exist. Register `--pair patchtst42_revin_off_ETTh1 patchtst42_bridge_ETTh1`.
   - Phase 0's 5% rule is not registered in PLAN or prereg. Either the owner registers it, dated, or its primary "claims" are not quoted.
8. scripts/owner_test_run.sh:
   - Re-point the six final_v1 references and change "328 checkpoints" to 408.
   - Refuse if results/test_access.log has any entry or results/final/test_final_v1 exists. prereg.validate and eval_test refuse only for the same id, so nothing in the code stops a second read under a new id.
   - Run rq3c_test.py, and ratio_test.py with the registered pair, after revin_twin_test.py.
   - Register its digest in the amendment the owner commits withdrawing final_v1, together with the rq3c_test.py and ratio_test.py digests.
   - Commit results/verify/RQ3C/preflight_val.json with a STATE line: "fallback passed; final_v2 is built (A35 addendum 1)". Record the G1 to G6 results.

**Non-blocking**

- rq3c_val_check.py does not check the registered 80-run grid. The output covers it, but add the check.
- RQ3 plan section 7 still says "H100-to-A10G offset" and "paired by seed". Add a note that addenda 1 to 3 supersede them.
- The rq3c_section docstring cites docs/verdicts/RQ3C.md, which does not exist yet. Create it with this verdict verbatim.
- The seed-SD table at the top of the report pools the bridge and RevIN-off SDs under "configs with 3 seeds". Split the arms or relabel.
- Optionally, have report.py print the per-run bridge-to-E6 reproduction (largest gap, best-epoch agreement). It is the strongest evidence that the device does not matter.
- The share of the endpoint difference that comes from long horizons, and the early best epochs of the RevIN-on runs: if shown, compute both in report.py and label them as properties of the endpoint and the recipe, not findings.
- ratio_test.py names a Bonferroni rule "holm_claims". revin_twin_test.py uses p < alpha where A35 says "at most"; rq3c_test.py should use "at most" (with 184,756 relabellings p cannot equal 0.05 exactly).
- zaratan_job.json says `dirty_worktree_not_shipped: true`. Name the uncommitted files in STATE.

**Allowed wording** (numbers only through report.py)

- "RQ3C (A35) retrained PatchTST/42's ETTh1 shape with instance normalisation off, and PatchTST/42 itself as a same-device bridge, 10 seeds by 4 horizons each on Zaratan MIG 1g.5gb slices; every checkpoint reproduces its recorded validation MSE through the test-time NumPy path (results/verify/RQ3C/)."
- "On validation, the same-device bridge matches E6's PatchTST/42 at every horizon (bridge minus E6 in the RQ3C table); the change of device and job type did not move PatchTST/42 with instance normalisation on."
- "On validation only (the selection split; not a test result), PatchTST/42's own shape with instance normalisation off has a lower four-horizon mean MSE than the same-device PatchTST/42 [report.py values]; it is higher at T=96 and lower at T=192, 336 and 720. No statistic is computed on validation."
- "Whether this holds on the test split is RQ3C's registered secondary (one-sided exact permutation, uncorrected p), read once under A35 addendum 1 outcomes (a) to (c)."
- "The RevIN-off hypothesis was formed on these validation windows, and on ETTh1 a model without RevIN (DLinear) has had lower validation and higher test MSE than PatchTST/42 (PLAN A7); the validation reading does not anticipate the test reading."
- The E8 allowed sentences, unchanged.

**Never write**

- "RevIN (or instance normalisation) explains, accounts for or drives the ETTh1 gain"; any share of the table_best-vs-PatchTST/42 gap "recovered", "closed" or "explained" by switching RevIN off ("about 92%", "most of the gap").
- "The architecture does not contribute", "the searched shape adds little or nothing", "the architecture contributes", "the architecture claim rests on ILI".
- "RevIN-off PatchTST/42 matches (or nearly matches) table_best", or any table_best minus RevIN-off value, ratio or ranking before the test.
- Any 2x2 or factorial split of the four ETTh1 cells (PatchTST/42 and table_best, each with RevIN on and off) into a normalisation effect and a shape effect.
- "10 of 10 seeds", "every seed", "consistently", "robust", "significant", "confirmed", or any p value for an RQ3C validation quantity.
- "RQ3C confirms (or replicates) E8 or the A23 twin": same windows, not independent.
- "The effect transfers (or generalises) to PatchTST/42" without "on validation"; any RQ3C validation number next to the word "test".
- "RevIN hurts at long horizons", "RevIN helps at short horizons", "the effect grows with horizon", or any endpoint over a subset of horizons ("from T=192 on").
- "The device has no effect" without "on validation, for PatchTST/42 with instance normalisation on".
- "Outcome (a) is expected" or any other prediction of the RQ3C test outcome.

## Re-review at e1004110 (verbatim)

**Verdict: REVISE**

Two one-sentence fixes remain. Everything else from the first review is applied correctly.

What I checked at HEAD (e1004110):
- **Item 1:** the dated correction is right. Slurm 24405708 ended at 17:04:25 ET, five seconds before the addendum 3 commit. The original line is left as written in PLAN and STATE.
- **Items 2 to 4:** report.py and the regenerated draft have no paired count, no per-seed range and no table_best column. They add per-arm SDs, carry my caption sentences verbatim, add the arms_section sentence and relabel the seed-spread header.
- **Item 5:** addendum 4 closes the outcome gap and fixes the interval: endpoint_bootstrap, 4,000 resamples, seed 0, blocks L + T, 95% two-sided. It discloses that it was written after the validation values were read; nothing in it depends on them.
- **Item 6:** scripts/rq3c_test.py matches the registration.
  - Horizons and seeds are fixed constants, and it refuses unless the prereg holds that grid.
  - It uses the exact permutation through revin_twin_test's function, with "at most alpha".
  - It computes both intervals and prints the branch mechanically ((b) needs high < 0).
  - Per-horizon means carry no p. The offset is printed with each E6 run's GPU.
  - It reads only committed files.
  - tests/test_rq3c_test.py passes, as does tests/test_ratio_test.py.
- **Item 7:** ratio_test.py's extra pairs no longer carry a threshold flag, and the example names the registered pair.
- **Item 8:** owner_test_run.sh points at final_v2 with 408 checkpoints. It refuses if the access log is non-empty or any results/final/test_* exists, and it runs rq3c_test.py and ratio_test.py after the twin test.
- **Digests:** all 11 lines of docs/rq3c.sha256 match.
- **Other:** preflight_val.json is committed, and docs/verdicts/RQ3C.md holds the verdict verbatim. Leaving the grid check out of rq3c_val_check.py is acceptable as STATE explains it.

**Blocking**

1. **docs/PLAN.md, A35 addendum 4, the ratio_test.py bullet.** "until the owner registers it with a date, its primary 'claims' are not quoted" lets the 5% rule be registered after the test, and owner_test_run.sh computes those flags during the evaluation. Append a dated note:
   > "Phase 0's 5% rule can be registered only before the owner's evaluation (in or before the commit of prereg/final_v2.json). If it is not registered by then, the primary 'more_than_5pct_lower' and 'claimed' fields of results/final/test_final_v2_ratio.json are never quoted, and the primary ratios are reported as descriptive intervals only."

2. **scripts/report.py, rq3c_section caption.** This brings in the lit-scout record opened this session (docs/web_research_RQ3_2026-12-03.md, S1). Add after the DLinear sentence:
   > "Here instance normalisation on is RevIN without affine parameters and off is global z-scoring with training-split statistics. Published ablations on the public ETTh1 test split report the opposite direction for PatchTST/42: lower test MSE with instance normalisation at all four horizons, under the authors' recipe (Nie et al., arXiv 2211.14730, Table 11, https://arxiv.org/abs/2211.14730)."

   No published numbers go in the report.

**Non-blocking**

- report.py's "## Test evaluation (prereg/…)" heading should name final_v2 once the owner commits it. Check this after the commit.
- Out of scope for RQ3C, so route it to the E5 and A24 addendum 3 critic: commit 27c91f13 replaced the accepted E5 and A24 addendum 3 captions' "so its runs count one set twice in the t interval" with "from distinct trained adapters …, so both runs count as separate search seeds". Distinct adapters do not change the fact that one proposal set enters the t interval twice. Restore the clause or get that critic's re-review.
- Owner steps still open: commit prereg/final_v2.json with the dated amendment withdrawing final_v1, and decide on Phase 0 by blocking item 1.

**Allowed wording**

Everything in the first review's list stands, plus these two sentences:
- "Instance normalisation here is RevIN without affine parameters; 'off' is global z-scoring with training-split statistics."
- "Published ablations on the public ETTh1 test split favour instance normalisation for PatchTST/42 (Nie et al., arXiv 2211.14730, Table 11); the RevIN-off result here is validation-only, and the registered A23 and RQ3C readings test it once on this project's test split."

**Never write**

Everything in the first review's list stands, plus:
- "With and without normalisation" (say instance normalisation against global z-scoring).
- "RevIN off is better on ETTh1", or "PatchTST/42 should be run without RevIN", unless qualified with "on validation, in this grid and recipe".
- Any published Table 11 number next to a project number.
- Any sentence that uses the published direction to predict RQ3C's test outcome.

Applied after this re-review: the dated Phase 0 note in docs/PLAN.md; the two caption sentences in rq3c_section; the identical-set clause in the E5 and A24 addendum 3 captions now states both facts (distinct adapters, and the t interval counts that set twice, once per search seed), sent to that critic for re-review.

## Final re-review at 94dcf0c2 (verbatim)

Verdict: ACCEPT

I checked commit 94dcf0c2 read-only; both remaining items are in place and nothing else is outstanding.

1. **Phase 0 timing note.** docs/PLAN.md now has "Amendment A35, addendum 4, note", dated before any test row, with my text verbatim. The 5% rule can only be registered in or before the commit of prereg/final_v2.json. If it is not, the "more_than_5pct_lower" and "claimed" fields of results/final/test_final_v2_ratio.json are never quoted.
2. **Caption sentences.** scripts/report.py rq3c_section carries both sentences verbatim after the DLinear sentence: the RevIN-without-affine against global z-scoring definition, and the published opposite direction on the public ETTh1 test split (Nie et al., arXiv 2211.14730, Table 11, with the URL). No published number appears. docs/REPORT_DRAFT.md matches.
3. **Other checks.** All 11 lines of docs/rq3c.sha256 still match. My re-review is appended verbatim to docs/verdicts/RQ3C.md.
4. **E5 and A24 addendum 3 caption (out of scope for RQ3C).** It now states both facts, the distinct adapters and that the t interval counts the identical set twice. Whether that is enough is for that item's critic.

**Before the test (owner):**
- Commit prereg/final_v2.json, built with `build_prereg_spec.py --id final_v2 --items E6,RQ3C --winner-arm table_best`, then `prereg.py`.
- In the same commit, add the dated amendment withdrawing final_v1.
- Register Phase 0's 5% rule in or before that commit, or leave its primary claims unquoted.
- After the commit, check that report.py's test heading names final_v2.

The allowed and never-write wording from both earlier reviews stands.
