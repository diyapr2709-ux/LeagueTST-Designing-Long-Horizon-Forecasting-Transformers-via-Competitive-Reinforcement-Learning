### A24a4_column
Last column (A24 addendum 4, scripts/e5_readability.py; results/e5/<setting>_readability.json for the E4-era files and <setting>_readability_e4b.json): R is the expected regret of a pair drawn uniformly from the same set, exactly sum over i = 1 to n-1 of (n - i)(v(i) - v(1)) / (C(n,2) s), with v(1) to v(n) the set's true table values in ascending order (E5's regret target) and s the E5 file's seed SD. The cell gives R on the proposals, the referee's top-2 regret minus R on the proposals, and that difference on the proposals minus its mean over the same 200 matched and 200 plain draws; means over search seeds, t intervals over search seeds at the E5 file's level 1 - 0.05/k, identical sets counted once per search seed as above. On ETTh1 the referee ranks every arm's proposals worse than plain random configs (E5 plain column, -0.20 to -0.06 over 9 arms). Stated with the addendum before any value: on ETTh1, s comes from the RevIN-off top 100 at seeds 2022 and 2023 and the RevIN-on seed SD is not measured in E1, so the near-tie share overstates ties among RevIN-on pairs and the plain comparison mixes band and instance-norm mix; on ETTh1 the label is the seed-2021 value for most configs. Descriptive: no margin, no flag; no E5 row, flag, margin or family changes. Each file replays E5's per-run loop with the same referee, pool, run files and generator stream and is used only when every recorded E5 per-run value (tau_true, tau_final, top2_regret_sd on proposals, matched and plain) is reproduced within 1e-12: results/e5/ETTh1_T336.json reproduced (315 values), results/e5/ETTh1_T336_e4b.json reproduced (720 values), results/e5/ILI_T24.json reproduced (270 values), results/e5/ILI_T24_e4b.json reproduced (720 values). Runs of methods E5's file does not list were skipped before they touch the generator (ETTh1 e4: 10 runs of qwen_re; ILI e4: 10 runs of qwen_re). Verifier re-score pending.
| ETTh1 T=336 (E4 arms, as recorded 27 Nov) | grpo_league_from_ILI | 3.66; -3.50 [-5.19, -1.82]; +0.04 [-0.23, +0.31]; -0.77 [-2.44, +0.90] |
| ETTh1 T=336 (E4 arms, as recorded 27 Nov) | grpo_none_from_ILI | 3.70; -3.66 [-5.48, -1.84]; -0.11 [-0.34, +0.13]; -0.92 [-2.73, +0.89] |
| ETTh1 T=336 (E4 arms, as recorded 27 Nov) | grpo_uniform_from_ILI | 4.82; -4.00 [-5.58, -2.42]; +0.61 [-1.13, +2.34]; -1.26 [-2.87, +0.36] |
| ETTh1 T=336 (E4 arms, as recorded 27 Nov) | qwen_prompted (post hoc margin) | 1.49; -1.16 [-1.67, -0.65]; -0.16 [-0.53, +0.20]; +1.72 [+1.21, +2.23] |
| ETTh1 T=336 (e4b arms, A24 addendum 2) | grpo_league2_from_ILI | 2.36; -2.21 [-2.66, -1.76]; -0.18 [-0.33, -0.02]; +0.57 [+0.11, +1.04] |
| ETTh1 T=336 (e4b arms, A24 addendum 2) | grpo_league_e4_from_ILI | 3.78; -3.52 [-4.55, -2.49]; +0.01 [-0.30, +0.32]; -0.76 [-1.79, +0.26] |
| ETTh1 T=336 (e4b arms, A24 addendum 2) | grpo_none2_from_ILI | 2.48; -2.08 [-2.82, -1.34]; -0.07 [-0.62, +0.48]; +0.71 [-0.00, +1.42] |
| ETTh1 T=336 (e4b arms, A24 addendum 2) | grpo_norelabel2_from_ILI | 3.13; -2.79 [-3.47, -2.11]; +0.13 [-0.22, +0.47]; -0.00 [-0.71, +0.70] |
| ETTh1 T=336 (e4b arms, A24 addendum 2) | qwen_prompted_v2 | 1.93; -1.50 [-1.99, -1.01]; -0.10 [-0.56, +0.36]; +1.35 [+0.85, +1.86] |
| ILI T=24 (E4 arms, as recorded 27 Nov) | grpo_league_from_ETTh1 | 1.49; -0.70 [-1.36, -0.05]; -0.03 [-0.70, +0.64]; +1.09 [+0.44, +1.73] |
| ILI T=24 (E4 arms, as recorded 27 Nov) | grpo_none_from_ETTh1 | 1.49; -0.72 [-1.13, -0.32]; -0.30 [-0.71, +0.12]; +1.06 [+0.67, +1.44] |
| ILI T=24 (E4 arms, as recorded 27 Nov) | qwen_prompted (post hoc margin) | 2.15; -1.91 [-2.25, -1.57]; -0.15 [-0.45, +0.14]; -0.09 [-0.44, +0.27] |
| ILI T=24 (e4b arms, A24 addendum 2) | grpo_league2_from_ETTh1 | 1.87; -1.30 [-1.72, -0.87]; -0.04 [-0.31, +0.24]; +0.52 [+0.08, +0.95] |
| ILI T=24 (e4b arms, A24 addendum 2) | grpo_league_e4_from_ETTh1 | 1.58; -1.02 [-1.44, -0.60]; -0.27 [-0.76, +0.23]; +0.76 [+0.34, +1.17] |
| ILI T=24 (e4b arms, A24 addendum 2) | grpo_none2_from_ETTh1 | 2.17; -1.80 [-2.16, -1.44]; -0.18 [-0.74, +0.39]; +0.03 [-0.37, +0.43] |
| ILI T=24 (e4b arms, A24 addendum 2) | grpo_norelabel2_from_ETTh1 | 1.72; -1.19 [-2.17, -0.20]; -0.06 [-0.46, +0.34]; +0.57 [-0.37, +1.52] |
| ILI T=24 (e4b arms, A24 addendum 2) | qwen_prompted_v2 | 2.28; -1.67 [-2.07, -1.27]; +0.12 [-0.37, +0.60]; +0.17 [-0.24, +0.57] |

### A24a4_spread
A24 addendum 4, spread of the E4b proposal sets and separated pairs (results/e5/<setting>_readability_e4b.json; the same replayed sets as the column above). Per set: the SD of the true values (ddof 1); the near-tie share, the share of pairs whose true values differ by less than s; the separated-pair tau, Kendall tau of the referee's prediction against the true values over the pairs that differ by at least s, as (concordant - discordant) / pairs, a pair the prediction ties counting as neither. Proposals are means over search seeds, matched and plain the means over the same 200 draws; differences are proposals minus each, with t intervals over search seeds at the E5 file's level. Last column, ILI only and exploratory: Kendall tau-b (as E5) of the referee's prediction against the mean of seeds 2022 and 2023, on E5's same draws (matched on the three-seed mean, not re-drawn), with E5's proposals-minus-matched tau against the three-seed mean beside it; the 0.05 margin does not apply to it. In the last column the label removes the referee's seed (2021), not the seed each search saw (recorded in each charge), which is in the label for 68% of the scored ILI E4b proposals (7018 of 10375, counted per search seed). On ETTh1 the referee ranks every arm's proposals worse than plain random configs (E5 plain column, -0.20 to -0.06 over 9 arms). Stated with the addendum before any value: on ETTh1, s comes from the RevIN-off top 100 at seeds 2022 and 2023 and the RevIN-on seed SD is not measured in E1, so the near-tie share overstates ties among RevIN-on pairs and the plain comparison mixes band and instance-norm mix; on ETTh1 the label is the seed-2021 value for most configs. Descriptive: no margin, no flag; no E5 row, flag, margin or family changes. Each file replays E5's per-run loop with the same referee, pool, run files and generator stream and is used only when every recorded E5 per-run value (tau_true, tau_final, top2_regret_sd on proposals, matched and plain) is reproduced within 1e-12: results/e5/ETTh1_T336_e4b.json reproduced (720 values), results/e5/ILI_T24_e4b.json reproduced (720 values). Verifier re-score pending.

| setting (level) | method | search seeds | SD of true values: proposals; matched; plain | near-tie share: proposals; matched; plain | separated-pair tau: proposals; minus matched [interval]; minus plain [interval] | tau against the seed 2022 and 2023 mean (ILI, exploratory): proposals; minus matched [interval]; minus plain [interval]; E5's minus matched [interval] |
|---|---|---|---|---|---|---|
| ETTh1 T=336 (0.9900) | grpo_league2_from_ILI | 20 | 0.0342; 0.0343; 0.0322 | 0.423; 0.423; 0.337 | 0.977; +0.007 [-0.000, +0.014]; +0.006 [-0.006, +0.018] | n/a |
| ETTh1 T=336 (0.9900) | grpo_league_e4_from_ILI | 20 | 0.0228; 0.0228; 0.0325 | 0.634; 0.634; 0.328 | 0.981; -0.008 [-0.018, +0.003]; +0.011 [-0.000, +0.022] | n/a |
| ETTh1 T=336 (0.9900) | grpo_none2_from_ILI | 10 | 0.0331; 0.0331; 0.0323 | 0.381; 0.380; 0.336 | 0.961; -0.006 [-0.035, +0.024]; -0.010 [-0.042, +0.022] | n/a |
| ETTh1 T=336 (0.9900) | grpo_norelabel2_from_ILI | 10 | 0.0258; 0.0258; 0.0326 | 0.471; 0.471; 0.332 | 0.970; -0.000 [-0.013, +0.013]; -0.001 [-0.019, +0.017] | n/a |
| ETTh1 T=336 (0.9900) | qwen_prompted_v2 | 20 | 0.0330; 0.0330; 0.0321 | 0.340; 0.340; 0.340 | 0.951; -0.001 [-0.017, +0.015]; -0.020 [-0.035, -0.005] | n/a |
| ILI T=24 (0.9900) | grpo_league2_from_ETTh1 | 20 | 0.0108; 0.0107; 0.0113 | 0.498; 0.500; 0.476 | 0.814; +0.033 [-0.032, +0.098]; +0.014 [-0.052, +0.079] | 0.460; +0.027 [-0.024, +0.079]; -0.008 [-0.092, +0.075]; +0.025 [-0.023, +0.074] |
| ILI T=24 (0.9900) | grpo_league_e4_from_ETTh1 | 20 | 0.0084; 0.0083; 0.0115 | 0.632; 0.634; 0.464 | 0.841; +0.117 [+0.060, +0.173]; +0.037 [-0.011, +0.086] | 0.426; +0.073 [+0.033, +0.113]; -0.053 [-0.119, +0.013]; +0.089 [+0.047, +0.130] |
| ILI T=24 (0.9900) | grpo_none2_from_ETTh1 | 10 | 0.0110; 0.0110; 0.0113 | 0.484; 0.485; 0.472 | 0.835; +0.049 [-0.006, +0.105]; +0.032 [-0.048, +0.113] | 0.486; +0.051 [-0.003, +0.104]; +0.012 [-0.106, +0.131]; +0.040 [-0.014, +0.094] |
| ILI T=24 (0.9900) | grpo_norelabel2_from_ETTh1 | 10 | 0.0096; 0.0093; 0.0112 | 0.593; 0.598; 0.475 | 0.807; +0.145 [+0.022, +0.268]; +0.008 [-0.040, +0.057] | 0.358; +0.078 [-0.006, +0.162]; -0.111 [-0.175, -0.046]; +0.061 [-0.030, +0.151] |
| ILI T=24 (0.9900) | qwen_prompted_v2 | 20 | 0.0103; 0.0103; 0.0114 | 0.536; 0.536; 0.467 | 0.839; +0.024 [-0.002, +0.050]; +0.034 [+0.010, +0.058] | 0.460; +0.024 [-0.006, +0.054]; -0.016 [-0.046, +0.013]; +0.018 [-0.009, +0.044] |


### A37
A37, E8 within each instance_norm half (scripts/anova.py --instance-norm; results/anova/<setting>_in_off.json and _in_on.json): the rows E8 used, split by instance_norm, raw scale, the same computation; each half is the table's architectures by the 16 settings of heads and dropout, and the halves are design levels, not selected on values. The interaction column is interaction plus seed noise where seeds = 1 (ETTh1); with several seeds (ILI) seed noise is separate. A field's main-effect share is the variance of its marginal means over the half's total, shown with the value at its lowest marginal mean; instance_norm has one level inside a half, so it has no main effect there. The five architecture fields are not crossed under the A10 cap: their marginal means are not balanced over the other fields, so their per-field shares are not an orthogonal split of the architecture share; heads and dropout are fully crossed. Descriptive: validation, one horizon per table, one seed and the table's epoch cap on ETTh1 (named in each sentence below), no interval; pending verifier re-score.

| setting | half | seeds | configs (architectures x settings) | architecture | training setting (heads, dropout) | interaction (+ seed noise where seeds = 1) | seed noise |
|---|---|---|---|---|---|---|---|
| ETTh1 T=336 | RevIN-off | 1 | 1184 (74 x 16) | 0.743 | 0.111 | 0.147 | n/a |
| ETTh1 T=336 | RevIN-on | 1 | 1184 (74 x 16) | 0.769 | 0.117 | 0.115 | n/a |
| ILI T=24 | RevIN-off | 3 | 1184 (74 x 16) | 0.260 | 0.109 | 0.173 | 0.458 |
| ILI T=24 | RevIN-on | 3 | 1184 (74 x 16) | 0.385 | 0.210 | 0.123 | 0.282 |

Main-effect share of each field within the half (value at its lowest marginal mean):

| setting | half | patch_len | stride | n_layers | d_model | ff_ratio | n_heads | dropout | instance_norm |
|---|---|---|---|---|---|---|---|---|---|
| ETTh1 T=336 | RevIN-off | 0.400 (8) | 0.000 (full) | 0.097 (1) | 0.001 (32) | 0.001 (4) | 0.005 (16) | 0.104 (0.3) | one level (False) |
| ETTh1 T=336 | RevIN-on | 0.244 (8) | 0.001 (half) | 0.212 (1) | 0.033 (32) | 0.029 (4) | 0.009 (16) | 0.108 (0.3) | one level (True) |
| ILI T=24 | RevIN-off | 0.119 (24) | 0.078 (half) | 0.013 (3) | 0.000 (16) | 0.010 (4) | 0.006 (2) | 0.102 (0.3) | one level (False) |
| ILI T=24 | RevIN-on | 0.137 (24) | 0.199 (half) | 0.065 (4) | 0.001 (16) | 0.009 (4) | 0.001 (16) | 0.208 (0.3) | one level (True) |

Within the RevIN-off half of the ETTh1 T=336 table (validation, one seed, 30-epoch cap, A10 grid), the architecture factor's share is 0.743 and the field with the largest main-effect share is patch_len (lowest marginal mean at 8); per-field architecture shares are not an orthogonal split.
Within the RevIN-on half of the ETTh1 T=336 table (validation, one seed, 30-epoch cap, A10 grid), the architecture factor's share is 0.769 and the field with the largest main-effect share is patch_len (lowest marginal mean at 8); per-field architecture shares are not an orthogonal split.
Within the RevIN-off half of the ILI T=24 table (validation, 3 seeds, 30-epoch cap, A10 grid), the architecture factor's share is 0.260 and the field with the largest main-effect share is patch_len (lowest marginal mean at 24); per-field architecture shares are not an orthogonal split.
Within the RevIN-on half of the ILI T=24 table (validation, 3 seeds, 30-epoch cap, A10 grid), the architecture factor's share is 0.385 and the field with the largest main-effect share is dropout (lowest marginal mean at 0.3); per-field architecture shares are not an orthogonal split.


### A38
A38, split halves of the validation period (scripts/split_half.py; results/temporal/ETTh1_T336_splithalf.json): the 2368 seed-2021 per-window files of E1 ETTh1 T=336, each checked against the ledger's digest and recorded mean (largest gap 2.6e-08); 2545 windows in time order, h = floor((N - (L + T)) / 2) = floor((2545 - 672) / 2) = 936; first half windows 0 to 935, second half windows 1609 to 2544, so the halves share no input or target hour; per config, the mean over each half.

Between two halves of the ETTh1 validation period that share no hour, the table's per-config means have Spearman 0.912 overall and 0.768 and 0.638 within the RevIN-off and RevIN-on halves (one seed, validation).

| configs | Spearman between half-means | rank in the second half of the first half's best | rank in the first half of the second half's best |
|---|---|---|---|
| all (2368) | 0.912 | 46 of 2368 | 52 of 2368 |
| RevIN-off (1184) | 0.768 | 46 of 1184 | 52 of 1184 |
| RevIN-on (1184) | 0.638 | 445 of 1184 | 43 of 1184 |

Descriptive, validation only, one seed, no interval; every run's best epoch was chosen on all validation windows, so the halves are not independent of that choice; not a prediction of test values and not the A7 rank check; ILI is not covered (no E1 ILI per-window files in this checkout); pending verifier re-score.

### A39
A39, seed-level selection optimism at the selection horizons (scripts/selection_optimism.py; results/optimism/selection_seeds.json). Value: each E6 run's best validation MSE in epochs 1 to 30 (the A23 column; selection used a 30-epoch cap), with the best-epoch value (best over the 100 epochs) beside it. Per arm, the mean over seeds 2024 to 2030 minus the mean over seeds 2021 to 2023, with a Welch 95% interval (Welch-Satterthwaite df); patchtst42 and the twin are controls for any seed-block effect. Stated with A39 before any value: E6's PatchTST/42 ETTh1 runs are split between A10 and A10G (A35 addendum 1; GPUs per arm below), so its control mixes a small device term; the window-level part of selection optimism (table_best was chosen on these same windows) is not measured; other horizons are not read. Descriptive, validation only; pending verifier re-score.

| dataset | T | arm | GPUs | best in epochs 1-30: seeds 2021 to 2023 | seeds 2024 to 2030 | difference [Welch 95%] | best-epoch: seeds 2021 to 2023 | seeds 2024 to 2030 | difference [Welch 95%] |
|---|---|---|---|---|---|---|---|---|---|
| ETTh1 | 336 | patchtst42 | NVIDIA A10 x7, NVIDIA A10G x3 | 1.1657 | 1.1649 | -0.0009 [-0.0102, +0.0085] | 1.1657 | 1.1649 | -0.0009 [-0.0102, +0.0085] |
| ETTh1 | 336 | table_best | NVIDIA A10G x10 | 1.0686 | 1.0782 | +0.0096 [+0.0010, +0.0181] | 1.0677 | 1.0778 | +0.0101 [+0.0017, +0.0186] |
| ETTh1 | 336 | table_best_revin_on | NVIDIA A10G x10 | 1.1616 | 1.1636 | +0.0019 [-0.0029, +0.0067] | 1.1615 | 1.1634 | +0.0020 [-0.0031, +0.0070] |
| ILI | 24 | patchtst42 | NVIDIA A10 x5, NVIDIA A10G x5 | 0.2118 | 0.2220 | +0.0102 [-0.0266, +0.0471] | 0.2118 | 0.2220 | +0.0102 [-0.0266, +0.0471] |
| ILI | 24 | table_best | NVIDIA A10 x3, NVIDIA A10G x7 | 0.2023 | 0.2174 | +0.0151 [-0.0061, +0.0363] | 0.2023 | 0.2154 | +0.0131 [-0.0064, +0.0327] |

table_best's E1 table values (best_val_mse) at seeds 2021, 2022, 2023, for reference: ETTh1 T=336 (p12s12l4h2d16f4r3n0i): 1.0704, 1.0700, 1.0658 (mean 1.0687); ILI T=24 (p24s12l4h4d16f1r3n1i): 0.1957, 0.1974, 0.2138 (mean 0.2023).

Sentences withheld until the verifier's re-score (results/verify/E6/optimism_verified) and A39's critic pass.

