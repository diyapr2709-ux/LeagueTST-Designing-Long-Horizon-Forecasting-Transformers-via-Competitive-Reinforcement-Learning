# Verifier re-score: A24 addendum 4, A37, A38, A39 (RQ2 and RQ3 descriptive analyses)

Independent verifier, 2026-12-05. Registrations: docs/PLAN.md (A24 addendum 4, A37, A38, A39, 3 Dec 2026). Analyses run once each by the experimenter at HEAD 4c9602695e274d9c9f86e9fa9fbd85aa482744b8 with a clean leaguetst/ and scripts/ tree (run logs: scratchpad rq23_runs/).
Only results/verify/ was written; nothing else was edited, staged or committed. CLAUDE.md rules bind: validation only, no test rows, results/final/ and results/revalidation/ never read.

## Verdict

```
PASS
A24 addendum 4: PASS. Four files, git_hash 4c960269; every file reproduced=true, mismatches=0; my own replay reproduces the four E5 files at max |diff| 3.3e-16 (2510 values, tolerance 1e-12) and agrees with the four readability files on every value, max |diff| 1.8e-15 over 7715 values.
A37: PASS. Four half files, git_hash 4c960269, table E1; recomputed from the ledger rows by two routes, max |diff| 9.6e-15 over 374 values; whole-table results/anova files unchanged (git diff HEAD empty; committed byte-for-byte test 4 passed).
A38: PASS. results/temporal/ETTh1_T336_splithalf.json, git_hash 4c960269; 2368 per-window digests checked, recomputed from the files, max |diff| 1.1e-16 over 30 values.
A39: PASS. results/optimism/selection_seeds.json, git_hash 4c960269; recomputed from the E6 and E1 rows, max |diff| 8.9e-16 over 344 values (Welch intervals also checked against scipy).
Report: OK. scripts/report.py regenerated into the scratchpad is identical to docs/REPORT_DRAFT.md; every number in the A24 addendum 4, A37, A38 and A39 sections traces to these files; no never-write phrase.
Provenance: OK. HEAD 4c960269; leaguetst/ and scripts/ clean; every named input tracked and identical to HEAD.
```

## What was checked and how

1. Provenance. `git rev-parse HEAD` equals the git_hash recorded in all ten output files. `git status --porcelain -- leaguetst scripts` is empty. Every input the registrations name is tracked and byte-identical to HEAD: the ledger, the four E5 files, the two fidelity files, the five whole-table results/anova files, the 13 results/search and 80 results/e4b/search run files, and the 2,368 per-window files (`git status --untracked-files=all` over those folders is empty). `git diff HEAD -- results/anova/` is empty, so the whole-table files are unchanged byte for byte; the registered byte-for-byte test (`LEAGUETST_REAL_FILES=1 pytest tests/test_anova_halves.py -k committed`) was rerun here: 4 passed, tree unchanged. The first launch of A24 addendum 4 and A37 failed on argparse (exit 2, logs 02_/03_, 15:42:43 to 15:43:01) and wrote nothing: 06_status_after.txt (15:43:10) lists only results/optimism/ and results/temporal/ as new, and each e5 and anova output's mtime equals the mtime of its own rerun log (12_/13_, 15:44:00 to 15:47:58), so no file was written twice.
2. Independent recomputation, from the inputs the registrations name, with my own code under this folder (nothing under scripts/ imported; the ledger is read with my own JSON-lines reader):
   - rescore_a37.py: E8's balanced two-way ANOVA within each instance_norm half, fields parsed from each row's model_config (stride level half/full from stride and patch_len), by direct cube means and by least-squares model comparison; main-effect shares, marginal means and counts per level, best architecture and setting; also checks each half is 74 x 16.
   - rescore_a38.py: sha256 of each per-window file against the ledger, mean within 1e-4 of best_val_mse, h = floor((N - 672)/2), halves, own average-rank Spearman (cross-checked with scipy.stats.spearmanr), ranks of the other half's best, overall and within instance_norm.
   - rescore_a39.py: E6 rows at the two selection horizons, min of val_curve[:30] and best_val_mse per seed, own Welch difference and Welch-Satterthwaite interval (cross-checked with scipy ttest_ind(equal_var=False).confidence_interval), config ids rebuilt from model_config with my own format string, GPUs, row ids, table_best's E1 reference values.
   - rescore_a24a4.py: an independent replay of E5's loop. The referee is rebuilt from the committed leaguetst library (Table, Space, _features) and sklearn exactly as A24 registers it (DRAW_SEED 150 permutation, slice [150, 450), GradientBoostingRegressor(100, depth 3, random_state 0) on the log seed-2021 best, features at the table's chosen k); seed SD (A20 pooled SD with the shared seed left out when fewer than half the configs have two seeds), true and final values, the matcher (same instance_norm group, positions within 3 x 5, 5 nearest, one rng.integers draw per proposal), the plain draws (rng.choice without replacement), tau-b by own pair counting (cross-checked with scipy on every proposal set), top-2 regret, the random-pair regret R by the sorted-weights formula, SD of true values, near-tie share and separated-pair tau, the 2022-2023 held-out label, the seen-seed count, and the t intervals are all my own code. The generator is default_rng(0) consumed per run as 200 matched then 200 plain draws, runs of unlisted methods skipped first. My replay reproduces every recorded E5 per-run value (tau_true, tau_final, top2_regret_sd on proposals, matched and plain), k, seed_sd, interval level and sources at 1e-12, and agrees with every value in the four readability files (per-run values, summaries, intervals, seen-seed counts and share, skipped methods, values_compared).
3. Registered conditions. Every readability file has reproduced=true, mismatches=0 and an empty refusal list, tolerance 1e-12, n_matched 200; only the methods the recorded E5 file lists are reported (10 qwen_re runs skipped in each E4-era file, as recorded). A37 halves: seeds per config equal the whole table's (1 on ETTh1, 3 on ILI), full 74 x 16 product, raw scale. A38: 2,368 distinct seed-2021 configs, L + T = 672 for every row, worst mean gap 2.6e-08, halves share no hour (window 935 ends at hour 1606, window 1609 starts at hour 1609). A39: exactly one row per seed 2021 to 2030 per arm, one model config per arm, 100-epoch curves.
4. Report. check_report.py imports scripts/report.py with OUT redirected to the scratchpad (docs/ not written); the regenerated draft is byte-identical to docs/REPORT_DRAFT.md in the working tree. Every number printed in the A24 addendum 4 column and spread table, the A37 and A38 paragraphs and the A39 table traces to a value in these ten files (formatted as report.py formats it), to the E5 files (the ETTh1 plain sentence) or to a registered constant; report_check.json lists the sections. None of the registered never-write phrases appears in those sections; arms are listed by name, not ordered by value; the ETTh1 interaction column and caption say 'plus seed noise'; A39's sentences are withheld until the marker exists, A37 and A38 say 'pending verifier re-score' until theirs do.
5. CLAUDE.md. All four analyses read validation values only (best_val_mse, val_curve, per-window validation errors, Table.true_value). None of scripts/e5_readability.py, anova.py, split_half.py, anova_blockboot.py, selection_optimism.py or my scripts reference results/final, results/revalidation or any test split; data/ was not opened.

## Maximum absolute differences

| analysis | file | values compared | max abs diff | mismatches |
|---|---|---|---|---|
| A24 add. 4 (E5 reproduction, 1e-12) | ETTh1_T336.json | 393 | 3.33e-16 | 0 |
| A24 add. 4 (agreement, 1e-9) | ETTh1_T336_readability.json | 950 | 1.78e-15 | 0 |
| A24 add. 4 (E5 reproduction, 1e-12) | ETTh1_T336_e4b.json | 890 | 3.33e-16 | 0 |
| A24 add. 4 (agreement, 1e-9) | ETTh1_T336_readability_e4b.json | 2793 | 1.78e-15 | 0 |
| A24 add. 4 (E5 reproduction, 1e-12) | ILI_T24.json | 337 | 2.22e-16 | 0 |
| A24 add. 4 (agreement, 1e-9) | ILI_T24_readability.json | 792 | 8.88e-16 | 0 |
| A24 add. 4 (E5 reproduction, 1e-12) | ILI_T24_e4b.json | 890 | 2.22e-16 | 0 |
| A24 add. 4 (agreement, 1e-9) | ILI_T24_readability_e4b.json | 3180 | 8.88e-16 | 0 |
| A37 | ETTh1_T336_in_off.json | 93 | 3.09e-15 | 0 |
| A37 | ETTh1_T336_in_on.json | 93 | 9.62e-15 | 0 |
| A37 | ILI_T24_in_off.json | 94 | 1.80e-16 | 0 |
| A37 | ILI_T24_in_on.json | 94 | 1.15e-15 | 0 |
| A38 | ETTh1_T336_splithalf.json | 30 | 1.11e-16 | 0 |
| A39 | selection_seeds.json | 344 | 8.88e-16 | 0 |

## File hashes (sha256)

Outputs re-scored:

- cd12de962bfccdd185c0c3d968cc4df5d6a87607e09fa926cef151c5be77ae74  results/e5/ETTh1_T336_readability.json
- 0c583dd1f71b0137a575cd9bdf58c24c6fa33743b4edcca16460e4886bcb3363  results/e5/ETTh1_T336_readability_e4b.json
- 27328e0aaff47fa4198bd33bbd555cad7be56510ae17afcc08cdb94040047c67  results/e5/ILI_T24_readability.json
- 761d37f770d99a0549919ddb31c04f62cf4b2c5e5f6148ada9b134d60b0969d7  results/e5/ILI_T24_readability_e4b.json
- 728c3ef9e92f18686cc1b09d78f418c3b2bb36eb6a051d525de33f67215983bf  results/anova/ETTh1_T336_in_off.json
- 601905c13de5a2c2ba558ec27d3d9aedaaec185e29a311c103ca3757a83b22e3  results/anova/ETTh1_T336_in_on.json
- 4de8f68fa76232fee23e14e962a81488794fadc2e53809c4add12f55920e9fcd  results/anova/ILI_T24_in_off.json
- 80da07e6a8acaf8ae3dd0a21d820c6b6f80aad402b8068f638b4f81b545501f7  results/anova/ILI_T24_in_on.json
- ce4bac0a25f9e9f4fe221020e52c381757363a60f71f2aadd91ef5f2a80b0370  results/temporal/ETTh1_T336_splithalf.json
- d29b34648bc9aeeb55441eaae0bb3028b5375d62afd93e90d67eb0b32c1c44ad  results/optimism/selection_seeds.json

Inputs (all tracked, identical to HEAD):

- 5761da7400959c30f5bbd372326c888a7af559a35db13946f1e2f6eb2c98c05a  results/ledger.jsonl  (tracked, clean)
- acf1f47a05f57da41872c187622a3a425d399ff29ce61e2c7b6c835abab051d9  results/e5/ETTh1_T336.json  (tracked, clean)
- 0a1bda8bd35e7c59c3a9ddab86923fab43da85c9bbdffa61f38bdb319c8e34e3  results/e5/ILI_T24.json  (tracked, clean)
- 57ff20b397f93741e8a80c500dd87f03a082d716c0ad6fcb7983a20cce54c1c4  results/e5/ETTh1_T336_e4b.json  (tracked, clean)
- 5a173e61c66962187cb96f0409a8dc9cde5d7027bbcc57b98115a4a5aaeb0eb8  results/e5/ILI_T24_e4b.json  (tracked, clean)
- 3d0d808cb0bf35b3d5567026412dd68f71965befd06cf088929134127f5acc00  results/fidelity/ETTh1_T336.json  (tracked, clean)
- 48ea1fa3dd6f876ef69d044e924d7eca091b3eac2decb2908222251ea21ac278  results/fidelity/ILI_T24.json  (tracked, clean)
- 5c90a52fa71862bb64a24a54fbbf093b2b0f1309cdc2afd8d5e53c44a3ceee24  results/anova/ETTh1_T336.json  (tracked, clean)
- 1980c524559f0d0a4c6f8fd1ea69b09823b80e91b8c832a7316655bc4b397531  results/anova/ILI_T24.json  (tracked, clean)
- 3410a8bd65d33bc7caa773205b2727f16594614476eedddd3e6093785c9a2142  results/anova/ETTh1_T336_log.json  (tracked, clean)
- 08f4ae41f8255c60444ffa2e2f07661cd2d6f731ba5ac56afad8f626569b729d  results/anova/ILI_T24_log.json  (tracked, clean)
- 0cf7bf825afd3396612efcbfb28258ece997bb3057651bb13ec8769f67dff813  results/anova/ETTh1_T336_blockboot.json  (tracked, clean)

Markers written (PASS only): results/verify/E5_readability/readability_verified, results/verify/E8/halves_verified, results/verify/E8/splithalf_verified, results/verify/E6/optimism_verified.

## Files in this folder

common.py (helpers), rescore_a24a4.py, rescore_a37.py, rescore_a38.py, rescore_a39.py, check_report.py, finalize.py; outputs a24a4_<setting>_<tag>_rescore.json, a37_rescore.json, a38_rescore.json, a39_rescore.json, report_check.json, report_sections.md, verdict.txt.

## Notes for the critic (not blocking)

- A39 also prints a Welch difference and interval on the best-epoch value; the registration says only 'the final value beside it'. The code verifier flagged this (A39-n1); the values are correct, the reading is the critic's call.
- A38 ranks are 1 + the number strictly below; a tie at the best would refuse the output. Neither happened on the real file.
- The A24 addendum 4 replay imports the committed leaguetst library for the referee's features and the Table, the same primitives E5 and A24 addendum 3 were verified on; everything the addendum adds is re-implemented here.
- 'ILI norelabel2 search seeds 5 and 6 proposed one identical set' (Stated now): the two runs have identical per-run values in the file and are counted twice in the t interval, as registered; the column caption says so, the spread caption does not.
