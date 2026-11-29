# E4 verifier re-score, 29 Nov 2026 (verbatim)

Independent verifier, read-only, at commit 0df88222. Its scripts and raw outputs are beside this file
(verify.py, addenda.py, rescore.json, gates_E4.txt, E4_soumitra_rerun.json). The subagent could not
write this report itself, so the main session copied its final answer here unchanged.

I re-scored all 12 entries in docs/claims/E4.json from source and found no errors. Every value, p-value, Holm decision, claims_win and K7 flag agrees, and all six gates pass. I wrote my own code for everything: the tables, the pooled SDs, rebuilding every run's incumbents from its charges, the picks, the fresh-seed values, exact permutation p-values and Holm. I did not import scripts/replay.py, fresh.py or picks.py.

Input checks:
- All 165 run traces (80 ILI, 85 ETTh1) match what I rebuilt from their charges, including the ETTh1 noise.
- All 170 ETTh1 picks have an incumbent and PICK rows at seeds 4001 and 4002, with no duplicate rows.
- Pooled seed SD is 0.0097869 on ILI and 0.0132044 on ETTh1, both equal to `Table.seed_sd`.

| # | test | file p | my exact p | max abs value diff | Holm | direction | claims_win agrees |
|---|---|---|---|---|---|---|---|
| 0 | ILI vs portfolio, AUC | 0.6421 | 0.6406 | 0 | not rejected | league lower | yes (K7) |
| 1 | ILI vs tpe_warm, AUC | 1.0e-5 | 4.8e-7 | 0 | rejected | league higher | yes (K7) |
| 2 | ILI vs none, AUC | 0.8025 | 0.8025 | 0 | not rejected | league lower | yes (K7) |
| 3 | ILI vs uniform (not run) | 1 | 1 | no values | not rejected | n/a | yes |
| 4 | ETTh1 vs portfolio @25 | 1.0e-5 | 1.3e-6 | 0 | rejected | league lower | yes (win) |
| 5 | ETTh1 vs portfolio @50 | 1.0e-5 | 9.7e-7 | 0 | rejected | league lower | yes (win) |
| 6 | ETTh1 vs tpe_warm @25 | 0.01281 | 0.01268 | 0 | rejected | league higher | yes |
| 7 | ETTh1 vs tpe_warm @50 | 0.01003 | 0.00980 | 0 | rejected | league higher | yes |
| 8 | ETTh1 vs none @25 | 0.2573 | 0.2573 | 0 | not rejected | league lower | yes |
| 9 | ETTh1 vs none @50 | 0.6873 | 0.6873 | 0 | not rejected | league lower | yes |
| 10 | ETTh1 vs uniform @25 | 0.9234 | 0.9234 | 0 | not rejected | league higher | yes |
| 11 | ETTh1 vs uniform @50 | 0.2771 | 0.2771 | 0 | not rejected | league higher | yes |

- **p-values:** the file's 10-vs-30 p-values are Monte Carlo, so 1.0e-5 is just that test's floor. My own Monte Carlo agrees with my exact values, and `permutation_test` on my values reproduces every file p exactly.
- **K7:** ILI entries 0 to 2 carry `k7_fallback`; no ETTh1 entry does.
- **Soumitra:** a fresh run of his script matches his committed file except the git hash and ledger digest. His per-run ILI AUC is within 2.7e-15 of mine. His file still lists the ETTh1 tests as pending, so it cannot cross-check them.

**The two wins (10 league seeds against 30 portfolio):**

| budget | mean difference | 95% bootstrap (unpaired) | effect in seed SD |
|---|---|---|---|
| @25 | -0.0556 | [-0.0768, -0.0320] | -4.21 [-5.82, -2.42] |
| @50 | -0.0569 | [-0.0779, -0.0332] | -4.31 [-5.90, -2.51] |

- **How the portfolio varies:** its 30 picks are 17 (at 25) and 23 (at 50) distinct RevIN-on configs, all of similar quality. Their spread is about 0.004, against 0.038 for the league.
- **Effect on the permutation test:** with spreads that unequal, the permutation p of about 1e-6 overstates the evidence. Two checks that allow for unequal variances, a Welch test (p 0.0013 and 0.0011) and a permutation test on the Welch statistic (p below 1e-5), both stay below the strictest Holm threshold of 0.0083. So the decision holds.
- **Fresh-seed noise:** adding the noise of the shared fresh seeds to the bootstrap still gives intervals that exclude 0.
- **Retried run:** league seed 9 was retried. Setting it to the worst value in either arm (the A26 worst case) gives p 3.0e-5 and 2.4e-5, still rejected.

**Backend:**
- 7 of the 10 league picks were trained on MPS (batch 2) and 3 on CUDA. All 30 portfolio picks are CUDA.
- The ETTh1 bridge shows MPS minus Modal of -2.6e-5 [-1.2e-4, 7.6e-5], with a largest single gap of 8.0e-4.
- Shifting every MPS row by that largest gap moves the difference by at most 0.0006, about 1% of the effect.
- Erasing the difference would take an MPS offset of -0.08, roughly 100 times the bridge's largest gap. A backend offset of the bridge's size cannot change either decision.

**Gates:** G1 to G6 all pass (313 tests passed). G4 reports 11 comparisons recomputed, 1 not run, and both claimed wins holding.

**Violations:** none in E4.json. These are still open before any sentence uses the two wins:
- G6 passes on the critic's ACCEPT of 27 Nov, which predates the two wins.
- The repo records no bootstrap interval and no A26 worst case for the ETTh1 tests.
- The prereg defines a transfer win as beating both the portfolio and warm-started TPE. The league loses to warm-started TPE at both budgets, so that condition is not met.

A harness guard blocked writing `report.md` and I did not work around it. Everything is in `rescore.json`, with the scripts and outputs beside it. The repo is untouched.

Reason: all 12 entries re-score exactly, Holm and claims_win agree 12 of 12, K7 is correct, the two wins survive every robustness check above, and every gate passes.
VERDICT: PASS

## Re-check of the worst-case fields and the interpretation, 29 Nov (verbatim)

I checked the working tree's worst-case fields, the primary fields and `e4_interpretation` with my own code, and all three hold; the repo is untouched.

1. **Worst case:** all 12 entries match my recomputation.
   - **Failed or retried seeds:** league seed 9 in all 8 ETTh1 tests, and none seed 8 as the comparator in the 2 none tests. The ILI arms have none, all arms' seeds are contiguous, and the uniform arm's 5 seeds are by design. Whether or not the retried run's own value stays in the pool, the diffs come out the same.
   - **diff:** equal to mine within 1e-15, for example portfolio -0.04734 at 25 and -0.04877 at 50.
   - **p:** `permutation_test` on my own arrays reproduces every file p exactly. My exact p-values are identical for the 10-vs-10 and 10-vs-5 tests. For the 10-vs-30 tests they agree within Monte Carlo error: mine 3.04e-5, 2.41e-5, 0.00261 and 0.00231 against the file's 3.0e-5, 2.0e-5, 0.00269 and 0.00250.
   - **rejected_after_holm and win:** identical whether Holm runs on my exact p-values or the file's, with the not-run test at p 1. Only portfolio at 25 and 50 win.
2. **Primary fields:** every field (values, p, claims_win, k7 flags, names, order) is identical to HEAD and to my earlier re-score, with a maximum difference of 0.
3. **e4_interpretation:** on the file's claims it returns "transfer win: no (worst case: no); competitive: no (worst case: no)" for both ETTh1 and ILI. That follows the prereg. A transfer win needs the league to beat both the portfolio and warm-started TPE after Holm, and TPE beats the league at both budgets. "Competitive" needs it to beat both none and uniform, and family 2 rejects nothing (the ILI uniform test was not run). The function requires a win at every budget, which is the stricter reading; a win at any one budget gives the same answer.

Files: worst_case_check.py, worst_case_check.json (beside this report).

VERDICT: PASS

## Check of the paired intervals, Welch p and the report rows, 29 Nov (verbatim)

All three checks pass, and nothing was written in the repo.

1. **Recomputed with my own code:**
   - **Paired intervals:** in all 11 computed claims the seeds (10 pairs, 5 for uniform) and mean_diff match. low/high match exactly with default_rng(0) and 4000 resamples.
   - **Own resampling:** my 200,000-resample intervals are within 0.13 bootstrap SD of the file's. The largest gap is the 5-pair uniform test.
   - **Welch p:** my own Welch test agrees with welch_p to 5e-15 relative, and scipy agrees exactly.
   - **The two wins:** paired -0.0544 [-0.0760, -0.0307] and -0.0562 [-0.0774, -0.0322], Welch p 0.0013 and 0.0011.
2. **Unchanged fields:** every primary field and claims_win is identical to HEAD. worst_case (seeds, diff, p, Holm, win) equals my last check.
3. **docs/REPORT_DRAFT.md:**
   - All 12 E4 rows equal, character for character, the rows I built from the JSON.
   - Both interpretation lines (ETTh1 and ILI: transfer win no, competitive no, both with and without the worst case) match.
   - The bridge line (40 pairs, 20 configs, 0 RevIN-on, 17 single-layer, -0.00003 [-0.00012, +0.00008], largest gap 0.00080) matches mps_bridge.json.

The bridge covers no RevIN-on config, but 3 of the 7 MPS league picks at each budget are RevIN-on. The draft states this coverage. Erasing the wins would still take an offset of about -0.08.

Check script: paired_welch_check.py (beside this report).

VERDICT: PASS
