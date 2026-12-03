# E5 on the E4b proposals: independent verifier re-score, 2026-12-03

Scope: results/e5/ETTh1_T336_e4b.json and results/e5/ILI_T24_e4b.json (written at 1b06d72c). Verdict: PASS.

* rescore_e5_e4b.py: the verifier's own implementation (ledger rows to its own table, pooled seed SD, the fidelity
  permutation, GBR(100, depth 3, random_state 0) on log best, features at the table's k, pool = seed-2021 configs minus the
  300 training configs, matched and plain sets, t interval at 1 - 0.05/k). Replaying one default_rng(0) run by run
  reproduces every field of both files bit for bit (largest absolute difference 0.0; rescore_output.json). With an
  independent generator seed the deterministic parts stay exact and the random parts move at Monte Carlo level (tau
  differences by at most 0.0013 on ETTh1 and 0.0035 on ILI; no non_inferior flag flips).
* k = 5 and interval level 0.99 in both files; table k 3 (ETTh1) and 1 (ILI) match results/fidelity/.
* Sources: each file lists exactly the 40 shard run files on disk (none2 and norelabel2 have 5 shards, the other arms 10);
  80 runs per setting, none skipped by the five-proposal floor.
* report_table_check.txt: every e4b row of the report's E5 table equals the JSON to printed precision at 8d1a2ce6,
  including the plain-random column; the caption's family sizes match the files.
* Notes on the rule as coded (no value or flag changes): matched sets pick by rank position within the instance_norm
  group with a whole-group fallback (Monte Carlo-level effect); proposals among the referee's 300 training configs are
  dropped before scoring, so the scored set is a subset chosen by the training draw; on ETTh1 nearly every pool config
  has one seed, so tau_true there is tau against the seed-2021 value except for the three-seed top 100; the referee's
  predictions tie among some pool configs (tau-b handles it).

## Follow-up (commit 4adfc77f): top-2 regret column, 2026-12-03: PASS

* report_table_check_top2.txt: all 17 rows of the E5 table match summary.top2_regret_sd (proposals, matched diff, low, high) at 2 decimals; the first seven columns unchanged; results/e5 and scripts/e5_referee.py unchanged since 1b06d72c.
