# K4F replay on E1 ILI T=24

2368 configs, 74 architectures, pooled seed SD 0.009787; 59 configs lie within one SD of the best multi-seed mean.
Regret of the incumbent, scored on the seeds the search never saw, in pooled seed-SD units: mean over search seeds with a 95% bootstrap interval. Budgets in full-run equivalents of 30 epochs. AUC is the mean regret over budgets 1 to 100.

| method | seeds | @10 | @25 | @50 | @100 | AUC |
|---|---|---|---|---|---|---|
| qwen_re | 10 | 1.87 [1.32, 2.55] | 1.48 [1.09, 1.91] | 0.89 [0.63, 1.21] | 0.66 [0.49, 0.84] | 1.12 |

K7 failed on this table (results/e3b): comparisons are recorded, but no in-table win is claimed; RQ1 is stated for the table only and tested on the pick reseeds.
