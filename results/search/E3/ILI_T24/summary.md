# E3 replay on E1 ILI T=24

2368 configs, 74 architectures, pooled seed SD 0.009787; 59 configs lie within one SD of the best multi-seed mean.
Regret of the incumbent, scored on the seeds the search never saw, in pooled seed-SD units: mean over search seeds with a 95% bootstrap interval. Budgets in full-run equivalents of 30 epochs. AUC is the mean regret over budgets 1 to 100.

| method | seeds | @10 | @25 | @50 | @100 | AUC |
|---|---|---|---|---|---|---|
| tpe | 30 | 1.38 [1.12, 1.67] | 1.07 [0.85, 1.31] | 0.95 [0.78, 1.13] | 1.00 [0.84, 1.18] | 1.14 |
| referee | 30 | 1.46 [1.26, 1.69] | 1.27 [1.04, 1.52] | 1.08 [0.88, 1.31] | 1.09 [0.85, 1.35] | 1.22 |
| asha | 30 | 1.49 [1.23, 1.76] | 1.44 [1.23, 1.67] | 1.27 [1.04, 1.53] | 1.16 [0.92, 1.39] | 1.38 |
| re | 30 | 2.07 [1.69, 2.48] | 1.47 [1.14, 1.85] | 1.37 [1.12, 1.64] | 1.31 [1.07, 1.57] | 1.47 |
| epochk | 30 | 1.59 [1.33, 1.90] | 1.66 [1.35, 2.03] | 1.45 [1.17, 1.79] | 1.52 [1.27, 1.80] | 1.50 |
| random | 30 | 2.07 [1.69, 2.48] | 1.39 [1.11, 1.69] | 1.42 [1.22, 1.63] | 1.24 [1.06, 1.45] | 1.52 |
| pg_league | 30 | 2.16 [1.82, 2.54] | 1.78 [1.45, 2.15] | 1.36 [1.09, 1.67] | 1.15 [0.92, 1.38] | 1.59 |
| pg_uniform_rivals | 30 | 2.16 [1.82, 2.54] | 1.93 [1.60, 2.27] | 1.29 [1.04, 1.55] | 1.17 [0.92, 1.42] | 1.61 |
| pg | 30 | 2.16 [1.82, 2.54] | 1.92 [1.57, 2.31] | 1.62 [1.33, 1.94] | 1.19 [0.97, 1.44] | 1.69 |
| pg_league_charged | 30 | 2.32 [1.95, 2.72] | 1.77 [1.48, 2.08] | 1.58 [1.31, 1.88] | 1.64 [1.35, 1.92] | 1.77 |
| qwen_prompted | 10 | 2.89 [1.96, 3.79] | 2.07 [1.49, 2.82] | 1.57 [1.07, 2.08] | 1.45 [0.97, 1.99] | 1.81 |

K7 failed on this table (results/e3b): comparisons are recorded, but no in-table win is claimed; RQ1 is stated for the table only and tested on the pick reseeds.
