# AB7 part (d) and the attempt-4 reachability check

Generated from results/ablations/AB7-partd.json by scripts/ablations/headroom_d.py. Descriptive, post hoc; no claim under CLAUDE.md rule 6 rests on it. Units: pooled seed SD.

## (d) ILI, in-table, held out (registered by AB7; choices fixed by the 8 Dec note)

Power of E3's permutation test for near-oracle picks against random search, at E3's first Holm step (0.05 / 22), mean over the three held-out seeds (min to max), at n = 30 search seeds per arm:

| top q% (configs) | advantage @25 | @50 | @mean | power @25 | @50 | @mean | seeds for 80% @mean |
|---|---|---|---|---|---|---|---|
| 1% (24) | 0.63 | 0.45 | 0.54 | 0.25 (0.03 to 0.37) | 0.11 (0.01 to 0.19) | 0.22 (0.03 to 0.34) | 200 |
| 2.5% (59) | 0.51 | 0.34 | 0.42 | 0.10 (0.06 to 0.13) | 0.03 (0.03 to 0.04) | 0.08 (0.06 to 0.10) | 200 |
| 5% (118) | 0.39 | 0.21 | 0.30 | 0.04 (0.03 to 0.06) | 0.01 (0.01 to 0.01) | 0.03 (0.02 to 0.05) | > 300 |

Advantage: random search's mean held-seed regret minus the near-oracle's, mean over held seeds. Unit: a config's value at seed h minus the lowest value at seed h over all configs (plateau.py's holdout_curve convention), over the pooled seed SD; a constant shift per h, so no power or advantage depends on it.

Beside it (mean over held seeds, mean endpoint, n = 30): power at Holm's last step (0.05) and the seeds it needs for 80%; and at the first step, the pool restricted to seeds 0 to 29, and noise-free lookups:

| top q% | power at 0.05 | seeds for 80% at 0.05 | pool of seeds 0 to 29 | noise-free lookups |
|---|---|---|---|---|
| 1% | 0.59 | 80 | 0.10 | 0.03 |
| 2.5% | 0.39 | 100 | 0.02 | 0.01 |
| 5% | 0.22 | 200 | 0.01 | 0.00 |

Within Monte Carlo error of 0.80 (|power - 0.80| < 0.02 at 2,000 experiments), so the seeds-needed call there could move one grid step: top 1% @25, n = 150; top 1% @50, n = 300; top 1% @mean_25_50, n = 150; top 2.5% @50, n = 300.

## (x) Exploratory: power at the critic's proposed attempt-4 endpoint

exploratory; not AB7's registered text; for planning RQ1's fourth attempt; not a claim. per search seed, the mean over budgets 25 and 50 of the pick's mean validation MSE at PICK seeds 4001 and 4002 (two fresh seeds, where the critic proposes four). Test: two-sided sign-flip (scripts/e4b_analysis.py signflip_mc), n = 100, alpha 0.0125. Policy: per search seed, with probability pi a near-oracle pick (AB7 (a)'s values), otherwise a random search pick (E3's 30 values); every arm resampled with replacement, independently. Not simulated: test 1 (against the policy's own SFT start); test 3 (against TPE warm-started from the training tables); the co-conditions (anonymised copy, five policies, policy-level interval).

Limits:

- the power of all four classical steps together is an upper bound on the registered sequence's power for such a policy: tests 1 and 3 and the co-conditions are not simulated and can only lower it
- comparator values average two fresh seeds, where the critic proposes four, so their spread is larger than the fourth attempt's would be
- near-oracle values are single-seed: E3b seed 3001 on A10 (primary), or E6 table_best's optimistic reading with no patience-10 stop (sensitivity)
- the policy is a two-point model (a near-oracle pick or a random-search pick), not a model of any trained policy
- arms are resampled independently, so the shared Oracle draws of the real design give no pairing gain here
- 30 committed search seeds per comparator are resampled to 100
- this is not the power analysis that item 13 of docs/verdicts/RQ1_attempt4_plan.md asks the registration for

Smallest pi (share of search seeds landing a near-oracle pick) with 80% power:

| table | reading | vs random | vs TPE | vs RE | vs ASHA | all four (upper bound) |
|---|---|---|---|---|---|---|
| ETTh1_T336 | primary | 0.4 | 0.4 | 0.4 | 0.5 | 0.5 |
| ETTh1_T336 | sensitivity | 0.6 | 0.6 | 0.6 | 0.7 | 0.7 |
| ILI_T24 | primary | 0.5 | 0.8 | 0.5 | 0.7 | 0.9 |
| ILI_T24 | sensitivity | 0.7 | not reached | 0.8 | 1.0 | not reached |

Within Monte Carlo error of 0.80 (the pi call there could move one grid step): ETTh1_T336 primary re, pi = 0.4; ETTh1_T336 primary all_four, pi = 0.5; ILI_T24 primary tpe, pi = 0.8; ILI_T24 primary re, pi = 0.5; ILI_T24 primary all_four, pi = 0.8.

Power of all four classical steps together, by pi (an upper bound on the registered sequence's power for such a policy):

| table | reading | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ETTh1_T336 | primary | 0.00 | 0.00 | 0.02 | 0.12 | 0.45 | 0.81 | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 |
| ETTh1_T336 | sensitivity | 0.00 | 0.00 | 0.00 | 0.02 | 0.08 | 0.27 | 0.56 | 0.84 | 0.98 | 1.00 | 1.00 |
| ILI_T24 | primary | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.04 | 0.14 | 0.44 | 0.79 | 0.97 | 1.00 |
| ILI_T24 | sensitivity | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.06 | 0.16 | 0.39 |

Each comparator's mean minus random search's (pooled seed SD, 30 E3 search seeds; negative is better than random search), its per-seed SD, and the near-oracle's advantage over it at pi = 1:

| table | comparator | minus random | per-seed SD | near-oracle advantage, primary | sensitivity |
|---|---|---|---|---|---|
| ETTh1_T336 | random | +0.00 | 0.98 | 1.26 | 0.86 |
| ETTh1_T336 | tpe | -0.05 | 0.82 | 1.21 | 0.82 |
| ETTh1_T336 | re | -0.01 | 1.01 | 1.25 | 0.85 |
| ETTh1_T336 | asha | -0.19 | 0.76 | 1.07 | 0.67 |
| ILI_T24 | random | +0.00 | 0.77 | 0.78 | 0.51 |
| ILI_T24 | tpe | -0.33 | 0.54 | 0.45 | 0.18 |
| ILI_T24 | re | +0.00 | 0.88 | 0.79 | 0.52 |
| ILI_T24 | asha | -0.15 | 0.87 | 0.63 | 0.36 |
