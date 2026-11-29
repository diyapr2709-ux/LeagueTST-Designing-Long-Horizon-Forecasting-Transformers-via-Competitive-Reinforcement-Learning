# K4F replay on E1 ETTh1 T=336

2368 configs, 74 architectures, pooled seed SD 0.0132; 50 configs lie within one SD of the best multi-seed mean.
Regret of the incumbent in pooled seed-SD units, scored on the seeds the search never saw where the incumbent has them and in-sample otherwise (held-out share per budget in summary.json): mean over search seeds with a 95% bootstrap interval. Budgets in full-run equivalents of 30 epochs. AUC is the mean regret over budgets 1 to 100.

| method | seeds | @10 | @25 | @50 | @100 | AUC |
|---|---|---|---|---|---|---|
| qwen_re | 10 | 1.64 [1.27, 2.04] | 1.45 [1.02, 1.96] | 1.21 [0.93, 1.49] | 1.29 [1.05, 1.53] | 1.50 |

No claims from this table: incumbents are scored in-sample; see the pick reseeds.
