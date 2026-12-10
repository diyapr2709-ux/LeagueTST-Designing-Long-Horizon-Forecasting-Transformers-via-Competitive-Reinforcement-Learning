# RQ2-LCB (A41 with note 1): independent verifier re-score, 9 Dec 2026

Verdict: PASS (results/verify/RQ2LCB/verdict.txt).

Checked: results/rq2lcb/per_task.json (sha256 ed1d83966b3abedcf01b68555e6170899984d86d0a90bc5721019262a467aff6) and
results/rq2lcb/summary.json (sha256 4b91667885ce6291e35d897495a0889a1db3bb167539db5d5b8f99fe41554c9e), written once at
c51db232 and committed at 46176a89. I checked them against these sources:
* A41 and "Amendment A41, note 1" in docs/PLAN.md;
* configs/rq2lcb.json and configs/rq2lcb_exposure.json;
* results/rq2lcb/alignment.json;
* docs/verdicts/RQ3X_RQ2LCB.md;
* results/verify/RQ2LCB/code_verify.md.

The working tree was at 2000a1ac when I checked.

What I read:
* the derived arrays in /Users/diyap/leaguetst_external/derived/lcbench/ (35 npz files and MANIFEST.json);
* the two raw LCBench files, hashed as bytes only and never parsed;
* the external MANIFEST.json;
* the repository files named above;
* scripts/report.py.

I did not open data/, results/final/ or results/revalidation/. When I regenerated the report, test_section was pointed
at an empty scratch folder. No GPU, no network, nothing committed.

My scripts are in results/verify/RQ2LCB/rescore/. They import nothing from leaguetst/lcbench or scripts/rq2lcb.py.
* indep_core.py holds my implementation. It builds on the earlier code verifier's independent code
  (/private/tmp/claude-501/s/446197880188/scratchpad/verify_rq2lcb/indep.py), with my own changes:
  * my own Kendall tau-b from pair signs, not scipy's kendalltau;
  * my own per-set metrics, R closed form and task bootstrap;
  * a vectorised snap.

  leaguetst.search.replay is used only for Oracle, Observation and BudgetExhausted, which is the accounting A41
  registers.
* provenance.py covers item 1.
* rescore_tasks.py covers item 2, per task.
* compare.py covers item 2: the comparison and every across-task statistic.
* check_report.py covers item 3.

Outputs, kept outside the repository because the per-task files hold config ids, in
/private/tmp/claude-501/s/446197880188/scratchpad/rq2lcb_rescore/:
* provenance.json;
* all/<task>.json and all/status.txt;
* compare_report.json, which includes my full independent summary;
* report_check.json;
* report/, which holds the regenerated report and the RQ2-LCB section under each marker state.

To re-run (about 45 s with 6 workers on this Mac), with PYTHONDONTWRITEBYTECODE=1 and the repository's .venv/bin/python:

```
python results/verify/RQ2LCB/rescore/provenance.py OUT/provenance.json
python results/verify/RQ2LCB/rescore/rescore_tasks.py OUT/all --workers 6
python results/verify/RQ2LCB/rescore/compare.py OUT/all OUT/compare_report.json
python results/verify/RQ2LCB/rescore/check_report.py OUT/report OUT/report_check.json
```

Run check_report.py before rq2lcb_verified exists if you want it to see the no-marker state in the repository. It
also builds every marker state in temporary verify folders.

## Item 1: provenance (31 checks, all pass)

* git_hash: c51db232d0e43c946ca30698fa97df63c34caf9a in both outputs.
  * It has no "-dirty" suffix, and the scripts refuse a dirty tree before opening any input (code verifier R6).
  * It is an ancestor of HEAD.
  * `git diff c51db232 HEAD` is empty for leaguetst/lcbench, scripts/rq2lcb.py, both configs, alignment.json,
    leaguetst/search/replay.py, scripts/e5_referee.py and scripts/fidelity.py.
  * scripts/report.py gained only the RQ3X section since c51db232. No changed line touches the RQ2-LCB functions or
    the marker helpers.
* Recorded digests equal the files now, and equal the bytes at c51db232 where the file existed there:
  * configs/rq2lcb.json: b1023de5...;
  * results/rq2lcb/alignment.json: 6489ead7...;
  * configs/rq2lcb_exposure.json: 7aa9a353..., value "seen", source docs/ISSUES.md 2026-12-08;
  * the derived MANIFEST.json: 584be5f7.... It records git_hash c51db232, the same alignment and config digests, and
    branch lw_epoch50;
  * all 35 npz files: each equals its MANIFEST entry and the per_task and summary records;
  * data_2k_lw.json (65455e27...) and bench_full.zip (e490969c...): each equals the config, the alignment record, both
    outputs and the external MANIFEST.
* No test field. In every npz:
  * no array name or zip member contains "test";
  * the arrays are exactly the eight the MANIFEST lists, all numeric or boolean;
  * the MANIFEST's arrays and pinned keys contain no "test".
* Branch: alignment.json records aligned false (minimum equal share 0.0015, below 0.99) and branch lw_epoch50.
  Epochs 1 and 50 sit at curve indices 1 and 50 in every task. Both outputs record lw_epoch50. The label is therefore
  lw's epoch-50 validation cross-entropy, so tau_true equals tau_final.
* The package versions recorded in both outputs (numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, optuna 5.1.0) equal
  the environment I re-scored in.
* No refusals and no missing method values; 35 tasks scored.
* per_task.json holds no list of config ids: set_ids is written as a digest only.

## Item 2: independent recomputation (all 35 tasks; every search re-run)

I did not use a subset. All 35 tasks were recomputed from the derived arrays, including all 700 searches (RE and TPE,
seeds 0 to 9 each).

Per task, my own code recomputed:
* the eligible set, the label, s_t and the coincidence share;
* the note 1 R7 preflight (no non-positive value at epochs 1 to 3 or 50; no constant cube coordinate);
* default_rng(150).permutation over the eligible ids. Permuting the id array and indexing by permutation(n) agree on
  every task;
* k on the first 150 ids (Kendall tau-b, rounded to 6 decimals, ties to the smaller k);
* GBR(100, 3, 0) on the next 300 ids in ascending order, with E2's feature order (seven hyperparameters with natural
  log for three, log validation at epochs 1 to k, then log max(train, 1e-12) at epochs 1 to k);
* the config-only model, the parameter-count sign, and the pool;
* the unit cube over all 2,000 configs, and the nearest-eligible snap with ties to the smaller id;
* RE (population 20, sample 5; coordinate drawn first, then its value) and TPE (multivariate, 10 start-up trials,
  seed from the run's generator, FAIL tell, snapped trial added with its own cube point and log value), both through
  replay.Oracle;
* the 200 matched and 200 plain draws from one default_rng(0) per task, in E5's order (RE seeds 0 to 9, then TPE seeds
  0 to 9; matched draws, then plain, per run);
* every per-set metric and the per-run means over draws;
* the per-task means and differences.

Across tasks I recomputed:
* T1 to T4: exact Wilcoxon with zeros dropped and counted, and Holm at 0.05;
* the Hodges-Lehmann estimates and distribution-free intervals at 95% and 97.5%, with exact coverage;
* the non-inferiority decisions;
* the task bootstrap (4,000 resamples, seed 0);
* the narrowness word from the 95% interval of the log label-SD ratio, the median ratio and the ratio interval;
* the holding readings and the one reading selected by note 1's precedence;
* every descriptive row;
* the power arithmetic.

### Discrete checks: 5,918, 0 mismatches

| quantity | checks | result |
|---|---|---|
| k per task (35 of 35 are k = 3), n_ids, n_eligible (2,000 each), n_pool (1,700), train-id digest, preflight, no test array | 35 each | all equal |
| scored and skipped runs, missing value, runs per value | 70 each | all equal (10 scored, 0 skipped) |
| run seed, set size n, looked_up, set_ids_sha256, matched_draws_sha256, plain_draws_sha256 | 700 each | all equal |
| Oracle accounting: 5,000 epochs spent, 100 charges, 100 distinct configs, 50 epochs each | 700 | all hold |
| T1 to T4: n_tasks, Wilcoxon n, n_nonzero, n_zero, ties, reject, direction | 4 each | all equal |
| non-inferiority shown; narrowness word, narrower, n_tasks | 2 each | all equal |
| readings: selected, holding (as a set), plain_drop, matched_drop, NI shown, matched_drop_within_margin, epoch_k_matched_interval_below_zero, range_restriction_form, test names | 2 each | all equal |
| descriptive n and n_below_zero | 24 to 48 per check | all equal |

### Numeric checks: 30,993 values. Largest |verifier minus output| = 2.1e-14 (tolerance 1e-9)

| quantity | values | max abs difference |
|---|---|---|
| per task: k taus, seed SD s_t, parameter-count tau and sign, coincidence share (all 0.0) | 315 | 1.1e-16 |
| per run, search-like set, 12 metrics | 8,400 | 7.1e-15 |
| per run, mean over 200 matched draws, 12 metrics | 8,400 | 2.1e-14 |
| per run, mean over 200 plain draws, 12 metrics | 8,400 | 2.1e-14 |
| per metric over all runs and kinds: tau_true, tau_final, tau_epoch_k, tau_config_only | | 3.3e-16 |
| tau_param_count / referee_minus_epoch_k / near_tie_share | | 1.1e-16 / 2.2e-16 / 4.4e-16 |
| top2_regret_sd, label_sd, tau_separated | | 0 |
| random_pair_regret_sd, excess_sd (values in s_t units, up to 68.6) | | 2.1e-14 |
| per task and method: search mean, matched and plain comparison means, differences | 4,200 | 1.4e-14 |
| Wilcoxon p, T+, Holm-adjusted p | 12 | 0 |
| Hodges-Lehmann 95% (T1 to T4) and 97.5% (non-inferiority): estimate, low, high, coverage | 24 | 2.8e-17 |
| task bootstrap mean, low, high | 12 | 2.1e-17 |
| spread: log-ratio HL interval, median ratio, ratio interval | 12 | 0 |
| descriptive: HL intervals and quantiles of differences and of search-like values | 576 | 3.6e-15 |
| power planning (n = 35; 0.4846 and 0.5776 SD) | 3 | 0 |

Two further checks:
* R's closed form agrees with enumeration over all pairs on all 700 search sets (max 7.8e-14 in s_t units).
* I also fed the developer's own per-task values through my statistics code. Every across-task quantity agrees at 0.

### Decisions (identical in my recomputation and in summary.json)

| test | comparison | n | Wilcoxon p | Holm | rejects | HL [95%] |
|---|---|---|---|---|---|---|
| T1 | RE minus matched | 35 | 7.053e-06 | 2.116e-05 | yes, search higher | +0.023 [+0.013, +0.032] |
| T2 | TPE minus matched | 35 | 9.184e-05 | 0.0001837 | yes, search higher | +0.025 [+0.013, +0.035] |
| T3 | RE minus plain | 35 | 0.001173 | 0.001173 | yes, search lower | -0.031 [-0.051, -0.013] |
| T4 | TPE minus plain | 35 | 2.897e-07 | 1.159e-06 | yes, search lower | -0.058 [-0.080, -0.042] |

(Values as scripts/report.py prints them from summary.json; my recomputation renders the same text.)
* Non-inferiority at E5's margin 0.05 (97.5% lower end):
  * RE: shown, lower end +0.012;
  * TPE: shown, lower end +0.011.
* Narrowness word:
  * RE: "narrower than" (median ratio 0.888, interval [0.812, 0.990]);
  * TPE: "narrower than" (median ratio 0.780, interval [0.730, 0.945]).
* Holding readings, for each method:
  * plain_drop_with_matched_non_inferiority;
  * rejection_search_higher on the matched test.
* Selected by note 1's precedence (rule 1, the matched test rejects with the search-like value higher):
  rejection_search_higher_T1 for RE and rejection_search_higher_T2 for TPE.

## Item 3: scripts/report.py

The report was regenerated at 2000a1ac to /private/tmp/claude-501/s/446197880188/scratchpad/rq2lcb_rescore/report/REPORT_DRAFT.md.
docs/ was not touched. The RQ2-LCB markers were absent at the time.

* docs/REPORT_DRAFT.md (last regenerated at 616bf639, before the run) has no RQ2-LCB section yet. The regenerated
  report differs from it only in that section: every other "## " section is byte-identical.
* With no marker, the verifier's marker only, or the critic's marker only, the section prints the withheld note and no
  RQ2-LCB sentence. I checked for each "May write" opening, "Reading for" and A41's closing line.
* With both markers (temporary verify folders, nothing written in the repository), the eight sentences print:
  * every one carries "registered after LCBench summary values were seen";
  * every one ends with A41's closing line;
  * one reading sentence prints per method.
* Numbers:
  * of 496 numeric tokens in the regenerated section, all trace to summary.json except "50" and "99", which are static
    text ("epoch-50", "budget-50", "99% agreement");
  * as a field-level check, the section rendered from a copy of summary.json carrying my own independently computed
    values is identical in text, tables and released sentences, to the section rendered from summary.json.

## Notes for the critic (none changes the verdict)

1. Note 1's list of combinations is not complete. It says "Four combinations can hold together" and lists four. The
   combination that occurred for both methods is a plain drop with matched non-inferiority plus a matched rejection
   with the search-like value higher, and it is not among the four. The code verifier's R2 list had the same gap.
   * The precedence still selects one reading without ambiguity: rule 1 applies whenever the matched test rejects.
   * summary.json's "holding" lists both bullets.
   * The released reading sentence is therefore the "higher than on quality-matched random sets" text, not the
     range-restriction reading. The plain drop and its interval appear in the first "May write" sentence.
2. Under the lw_epoch50 branch, tau_true and tau_final are the same quantity: their rows are identical in every output
   and in my recomputation. The section's caption says so.
3. Scope: I re-scored from the derived arrays, as the brief asks. I did not re-parse the raw LCBench JSON to re-check
   the conversion itself.
   * Its integrity rests on the sha256 chain above, on alignment.json's epoch indices, and on the code verifier's
     review of rq2lcb_convert.py.
   * The run used 8 workers and I used 6. Every random stream is per task, so the worker count cannot change a value,
     and the identical digests confirm it.
4. Independence:
   * GBR (scikit-learn) and TPE (Optuna) are the registered tools, so both implementations use them.
   * The matched draw follows E5's matched_set, which A41 names as the rule.
   * Everything else is my own code: tau-b, the metrics, R, the snap, RE and TPE loops, Wilcoxon, HL, Holm, the
     bootstrap, the readings and the narrowness word.
