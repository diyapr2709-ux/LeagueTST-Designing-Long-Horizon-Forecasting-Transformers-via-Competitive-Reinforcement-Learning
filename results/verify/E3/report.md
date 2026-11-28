# E3 independent re-score (ILI T24, family "E3 vs random", 22 claims)

Script: rescore.py in this folder. It does not import scripts/replay.py or leaguetst.search; it re-implements the table, pooled seed SD, held-out scoring (A18: the seed a run saw for a config is sha256(f"{run_seed}:{cid}")[:12] mod n_seeds over sorted seeds; the incumbent is scored on the mean of the other seeds), the no-incumbent fallback (table mean), and regret at budget b*30 epochs in pooled-SD units. Only leaguetst.eval.stats.permutation_test and holm are imported.

Table: 7104 E1 ILI T24 rows, 2368 configs, all with 3 seeds, no duplicates, no diverged rows; best multi-seed mean 0.202295; pooled seed SD 0.009787 (matches results/e3b seed_sd).

Trace audit (trace_check.txt): 310 runs; every charge uses the drawn seed, charges sum to `spent` (<= 3000), every incumbent was charged, and the incumbent's seen value never gets worse. No issues.

| claim | n a/b | mean a | mean b | file p | my p | max abs value diff | Holm threshold | Holm reject |
|---|---|---|---|---|---|---|---|---|
| ILI T24 re vs random @25 | 30/30 | 1.466 | 1.392 | 0.760502 | 0.760502 | 0.0e+00 | 0.01000 | False |
| ILI T24 re vs random @50 | 30/30 | 1.374 | 1.417 | 0.802132 | 0.802132 | 0.0e+00 | 0.01667 | False |
| ILI T24 tpe vs random @25 | 30/30 | 1.070 | 1.392 | 0.101879 | 0.101879 | 0.0e+00 | 0.00357 | False |
| ILI T24 tpe vs random @50 | 30/30 | 0.947 | 1.417 | 0.001110 | 0.001110 | 0.0e+00 | 0.00227 | True |
| ILI T24 asha vs random @25 | 30/30 | 1.439 | 1.392 | 0.803832 | 0.803832 | 0.0e+00 | 0.02500 | False |
| ILI T24 asha vs random @50 | 30/30 | 1.270 | 1.417 | 0.380086 | 0.380086 | 0.0e+00 | 0.00556 | False |
| ILI T24 epochk vs random @25 | 30/30 | 1.661 | 1.392 | 0.264557 | 0.264557 | 0.0e+00 | 0.00417 | False |
| ILI T24 epochk vs random @50 | 30/30 | 1.450 | 1.417 | 0.871071 | 0.871071 | 0.0e+00 | 0.05000 | False |
| ILI T24 referee vs random @25 | 30/30 | 1.271 | 1.392 | 0.534705 | 0.534705 | 0.0e+00 | 0.00714 | False |
| ILI T24 referee vs random @50 | 30/30 | 1.084 | 1.417 | 0.035190 | 0.035190 | 0.0e+00 | 0.00294 | False |
| ILI T24 pg vs random @25 | 30/30 | 1.920 | 1.392 | 0.033330 | 0.033330 | 0.0e+00 | 0.00278 | False |
| ILI T24 pg vs random @50 | 30/30 | 1.621 | 1.417 | 0.286377 | 0.286377 | 0.0e+00 | 0.00455 | False |
| ILI T24 pg_league vs random @25 | 30/30 | 1.782 | 1.392 | 0.105369 | 0.105369 | 0.0e+00 | 0.00385 | False |
| ILI T24 pg_league vs random @50 | 30/30 | 1.360 | 1.417 | 0.761762 | 0.761762 | 0.0e+00 | 0.01250 | False |
| ILI T24 pg_uniform_rivals vs random @25 | 30/30 | 1.928 | 1.392 | 0.023140 | 0.023140 | 0.0e+00 | 0.00263 | False |
| ILI T24 pg_uniform_rivals vs random @50 | 30/30 | 1.289 | 1.417 | 0.458285 | 0.458285 | 0.0e+00 | 0.00625 | False |
| ILI T24 pg_league_charged vs random @25 | 30/30 | 1.768 | 1.392 | 0.086029 | 0.086029 | 0.0e+00 | 0.00333 | False |
| ILI T24 pg_league_charged vs random @50 | 30/30 | 1.581 | 1.417 | 0.371836 | 0.371836 | 0.0e+00 | 0.00500 | False |
| ILI T24 qwen_prompted vs random @25 | 10/30 | 2.065 | 1.392 | 0.048680 | 0.048680 | 0.0e+00 | 0.00313 | False |
| ILI T24 qwen_prompted vs random @50 | 10/30 | 1.567 | 1.417 | 0.535645 | 0.535645 | 0.0e+00 | 0.00833 | False |
| ILI T24 qwen_prompted vs tpe @25 | 10/30 | 2.065 | 1.070 | 0.001550 | 0.001550 | 0.0e+00 | 0.00238 | True |
| ILI T24 qwen_prompted vs tpe @50 | 10/30 | 1.567 | 0.947 | 0.008370 | 0.008370 | 0.0e+00 | 0.00250 | False |

Max abs value diff over all 22 claims: 0.0. Max abs p diff: 0.0.

Own permutation code (100,000 Monte Carlo relabellings, rng seed 12345) on 'ILI T24 tpe vs random @50': p = 0.001170 vs file 0.001110 (difference within Monte Carlo error, about 1e-4).

Holm (m = 22, alpha 0.05): two rejections. tpe vs random @50 (p 0.00111 <= 0.00227, TPE lower regret) would be a win absent K7. qwen_prompted vs tpe @25 (p 0.00155 <= 0.00238) is rejected in the direction of prompted Qwen being WORSE than TPE, so it is not a win for Qwen under any reading. The next p (0.00837 vs 0.00250) stops the step-down.

K7: results/e3b/ILI_T24.json k7_pass = False; all 22 claims have claims_win false: True; all carry k7_fallback true: True. Consistent with amendment A31.

## Bootstrap intervals of the mean difference (a minus b, regret in pooled-SD units; negative favours a), 20,000 resamples

| pair | kind | n a/b | mean diff | 95% CI |
|---|---|---|---|---|
| tpe vs random @25 | paired (same search seed index) | 30/30 | -0.322 | [-0.688, 0.049] |
| tpe vs random @50 | paired (same search seed index) | 30/30 | -0.470 | [-0.706, -0.232] |
| qwen_prompted vs random @25 | unpaired (seed counts differ) | 10/30 | 0.673 | [0.027, 1.465] |
| qwen_prompted vs random @25 | supplementary paired on shared seeds 0..9 | 10/10 | 0.789 | [0.120, 1.462] |
| qwen_prompted vs random @50 | unpaired (seed counts differ) | 10/30 | 0.150 | [-0.395, 0.717] |
| qwen_prompted vs random @50 | supplementary paired on shared seeds 0..9 | 10/10 | 0.345 | [-0.320, 1.056] |
| qwen_prompted vs tpe @25 | unpaired (seed counts differ) | 10/30 | 0.995 | [0.371, 1.780] |
| qwen_prompted vs tpe @25 | supplementary paired on shared seeds 0..9 | 10/10 | 1.035 | [0.259, 1.820] |
| qwen_prompted vs tpe @50 | unpaired (seed counts differ) | 10/30 | 0.620 | [0.094, 1.174] |
| qwen_prompted vs tpe @50 | supplementary paired on shared seeds 0..9 | 10/10 | 0.737 | [-0.032, 1.488] |

Pairing by search seed index is meaningful because every method with the same search seed sees the same drawn table seed per config (common random numbers). tpe vs random uses 30 paired seeds. qwen_prompted has 10 seeds (0..9) against 30, so the primary interval is unpaired; a supplementary paired interval on shared seeds 0..9 is also given.

Notes: (1) docs/claims/E3.json and scripts/replay.py are uncommitted in the working tree; the diff adds the two qwen_prompted vs tpe claims (critic E3 N1), which brings the family to 22 and is what was verified here. (2) qwen_prompted has only 10 search seeds; meets the >=5 rule.

VERDICT: PASS
