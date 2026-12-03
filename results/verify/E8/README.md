# E8 (RQ3 variance decomposition): independent verifier re-score, 2026-12-03

Scope: results/anova/ETTh1_T336.json, ILI_T24.json, ILI_T24_log.json (scripts/anova.py, 23 Nov, E1 rows). Verdict: PASS.

* rescore_e8.py: independent numpy implementation (design choices decoded from each row's model_config, not from
  leaguetst.Space) reproduces every number of all three files exactly (comparison.json: largest absolute difference 0.0
  over 71, 72 and 72 numbers).
* ETTh1: 2,268 configs have one seed and 100 have three; anova.py keeps one seed per config (the first appended row,
  seed 2021 for all 2,368), so interaction and seed noise cannot be separated and the file reports interaction_plus_noise.
  Sensitivity with the 3-seed means where available: architecture 0.081, training setting 0.857, interaction plus noise
  0.062, instance_norm share 0.839 against 0.834; conclusions unchanged.
* Balance: 74 x 32 configs present in both tables (ILI x 3 seeds); no NaN cell; rows with non-finite values would be
  dropped and an empty cell raises; E1 has none. channel_mode is independent in every row.
* The report's E8 table matches the JSON at the printed precision; STATE's 23 Nov line (83%, 1.106 against 1.166) matches
  instance_norm share 0.8338 and the two means.
* Notes: the ETTh1 row's "interaction" cell is interaction plus noise (label it); the single ETTh1 seed should be named
  (2021, 200 extra rows unused); the five architecture fields are not crossed under the A10 cap, so their main-effect
  shares do not sum to the architecture share (0.058 against 0.082 on ETTh1) and are not an orthogonal split; the three
  setting fields are fully crossed (4 x 4 x 2); no ETTh1 log-scale run exists; unequal seeds are handled by truncation.

## Follow-up re-score of the report's new E8 and A23 item 1 numbers (commit b71d85bf), 2026-12-03: PASS

* rescore_cap_revin.py and cap_revin_comparison.json: all 84 printed quantities in the two report sections reproduce
  exactly (largest absolute difference 0.0): the instance_norm main-effect shares and directions; runs at the cap over
  the rows E8 used (ETTh1 760 of 2,368 all, 752 of 1,184 RevIN on, 8 of 1,184 RevIN off; ILI 29 of 7,104, 28 of 3,552,
  1 of 3,552); the 20 REVIN twin pairs (mapping unambiguous two ways; E1 keys unique), their on-minus-off values at the
  cap and at 100 epochs, the means (+0.0585, +0.0615), the counts with off lower (19 of 20 both; the exception is
  p24s12l4h2d16f2r0n0i at -0.0030 at the cap), and the best-epoch medians and beyond-cap counts.
* Note: the RevIN-on best epochs at 100 are bimodal (11 to 24 for 10 pairs, 82 to 100 for 10), so the median 53 is a
  midpoint between clusters; "10 of 20 beyond the cap" carries the information.
* The ETTh1 log-scale file (9a9985b2) was computed after this re-score; its re-score is recorded below when it arrives.

## Re-score of results/anova/ETTh1_T336_log.json (commit 9a9985b2), 2026-12-03: PASS

* rescore_e8.py (updated copy) reproduces all 71 numbers of the log-scale ETTh1 file with largest absolute difference 0.0
  (ETTh1_T336_log_rescore.json); the report's "ETTh1 T=336 | log" row matches; the other three files still reproduce at
  0.0 on the re-run (comparison.json).

## Re-score of results/anova/ETTh1_T336_blockboot.json (A36, run at f1742fca), 2026-12-03: PASS

* rescore_a36.py (independent: factors decoded from model_config, own ANOVA arithmetic, the circular block index
  reimplemented from leaguetst/eval/stats.py rather than imported) and rescore_a36_output.json.
* 2,368 per-window files, 0 digest mismatches, worst file-mean gap to best_val_mse 2.6e-08; unresampled shares equal
  results/anova/ETTh1_T336.json within 2.2e-10 (anova.py uses the ledger's best_val_mse, the bootstrap float32 per-window
  means) and the file's point within 2.1e-15; replaying default_rng(0) with one 672-window block index per resample
  shared by every config reproduces all 12 interval numbers within 1.2e-14; input_len + horizon = 672 in every row; the
  report's A36 sentence matches the JSON at 3 decimals.
* Monte Carlo noise (independent generator seed): interval ends move by at most 0.006 (instance_norm lower end), the
  others by at most 0.001; at 3 decimals only that lower end changes (0.620 to 0.626). The interval covers
  window-sampling variation only (one seed, no selection-optimism correction), as A36 states.
* blockboot_verified: the marker scripts/report.py reads to drop "pending verifier re-score" from the A36 sentence;
  written by the verifier agent itself after checking that the recorded files equal its own, never by the experimenter
  (critic A36 follow-up note 2). The experimenter copied rescore_a36.py and rescore_a36_output.json from the verifier's
  scratch folder.
