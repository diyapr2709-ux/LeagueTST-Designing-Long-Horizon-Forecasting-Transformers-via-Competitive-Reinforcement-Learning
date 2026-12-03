# IS1 verifier report (independent re-score)

* HEAD: d5b6958932f17542fa6b1cf50c21fb041e118773 (branch main)
* Date: 2026-12-03 (17:53 ET / 22:53 UTC)
* Verifier code: results/verify/IS1/verify_is1.py (own implementation; see "Method" at the end). Run with
  `.venv/bin/python results/verify/IS1/verify_is1.py` (about 20 s on the laptop CPU, exit 0).
* Under test: results/is1/analysis.json, results/is1/claims.json, results/is1/summary.md as committed at d5b69589
  (written by scripts/is1_analysis.py analyze). I did not run that script: it rewrites results/is1/, and the point is an
  independent recomputation. Its committed outputs are what I compared against.
* Read only: results/ledger.jsonl (items E1, PICK_E4B, PICK_IS1), results/is1/search/**, results/is1/jobs/*,
  results/is1/picks/*_ids_1.txt, results/is1/adopted.json, results/search/E3/<setting>/cpu_runs.jsonl,
  docs/is1_registration.json, docs/prereg_IS1.md. Nothing under data/, results/final, results/baselines,
  results/revalidation or any test split was opened.

## Check 1: IS claim (version 2 on held-out copies, LQ50, two-sample against random search's replay) -- PASS

Own code for the table, the pooled seed SD, the drawn-seed rule, the copy value map (label -> mapping[label]; on ILI the
held-out seed is drawn with the label, as the registered Table.heldout_value does on a copy), the LQ lookup rule, random
search's replay at seeds 0..499 (permutation from default_rng(seed + 1_000_003), each config charged its drawn seed's
epochs, stop at the first charge over 3000), the permutation test (100,000 MC permutations) and the two-group
percentile bootstrap (4,000 resamples).

* Pooled seed SD: ETTh1 0.013204 (equals the noise_sd stored in every ETTh1 run record), ILI 0.009787.
* Sanity: my replay reproduces E3's committed random runs' charge sequences (config ids and epochs) at 30/30 seeds on
  both tables. My 500 replay LQ50 values are identical (atol 1e-9) to the b_values in claims.json.
* Replay LQ50 mean: ETTh1 5.3560 (sd 0.3221), ILI 3.7725 (sd 0.2697) -- the planning numbers in prereg section 6.
* ETTh1: n 20/500; IS mean 5.0110; diff **-0.3450 [-0.5616, -0.1486]**, p 3e-05 (bootstrap seed 7: [-0.5640, -0.1403];
  permutation seed 7: p 2e-05). claims.json: -0.3450 [-0.5616, -0.1486], p 4e-05. summary.md: -0.345 [-0.562, -0.149].
  The 20 per-seed IS values are identical to claims.json's a_values. LQ25 beside it: -0.2863 [-0.4578, -0.1233]
  (theirs -0.286 [-0.458, -0.123]).
* ILI: n 20/500; diff **-0.0702 [-0.2708, +0.1256]**, p 0.272 (seed 7: [-0.2841, +0.1267], p 0.274). claims/analysis:
  -0.0702 [-0.2708, +0.1256], p 0.27. summary.md: -0.070 [-0.271, +0.126]. Interval contains 0; descriptive, no claim.
* The p differences (3e-05 vs 4e-05; 0.272 vs 0.27) are Monte-Carlo noise from different permutation streams; the
  mean differences and intervals agree to 4 decimals because the per-seed inputs are identical and the bootstrap uses
  the registered seed 0.

## Check 2: MEM claim (is1_norelabel2 picks vs random's picks, fresh@25+50, paired by search seed) -- PASS

Own code for the fresh union (PICK_E4B first, then PICK_IS1; the PICK_E4B row kept for a (config, seed) in both;
every PICK_IS1 row checked for the registered device), fresh means over seeds 4001 and 4002, the pick rule (last trace
entry with spent <= 25 x 30 and <= 50 x 30; None if no incumbent), pairing by search seed with E3's random runs,
the sign-flip test (exact over 2^20 patterns at 20 pairs; 200,000 random sign patterns at 30) and the paired bootstrap.

* ETTh1: fresh union 514 (config, seed) rows -> 257 configs with both fresh seeds; 6 (config, seed) pairs exist in both
  items and were taken from PICK_E4B. 30 pairs (seeds 0..29). diff **-0.00856 [-0.01421, -0.00301]** MSE, sign-flip
  p 0.005785 (seed 7 bootstrap [-0.01402, -0.00324]); 20/30 negative pairs. claims.json: -0.0086 [-0.0142, -0.0030],
  p 0.00578. summary.md: -0.009 [-0.014, -0.003]. Per-seed a and b values identical to claims.json.
* ILI: fresh union 434 rows -> 217 configs; 4 pairs taken from PICK_E4B. 20 pairs (seeds 0..19). diff **+0.00011
  [-0.00415, +0.00449]**, exact sign-flip p 0.9624; 9/20 negative pairs. analysis.json: +0.0001 [-0.0042, +0.0045],
  p 0.962. summary.md: +0.000 [-0.004, +0.004]. Interval contains 0; descriptive.

## Holm over the family IS1 (2 tests, both ETTh1) -- reproduced

* IS ETTh1 p 3e-05 <= 0.025 -> reject; MEM ETTh1 p 0.00578 <= 0.05 -> reject. Both means negative, both intervals
  entirely below 0: both rejections are in the predicted direction, as analysis.json states. (Same with the committed
  p-values 4e-05 and 0.00578.) ILI rows are outside the family and neither excludes 0: same reading as theirs.
* Manipulation check (ETTh1, descriptive): MEM on the copies minus replay +0.0529 [-0.1003, +0.1940], p 0.391, not
  below 0 -> the check passes (theirs +0.0529 [-0.1003, +0.1940]). ILI: +0.0005 [-0.1325, +0.1326]. MEM on the real
  table (lookups) -2.4398 [-2.5862, -2.2907] ETTh1 and -1.7313 [-1.8613, -1.6116] ILI, matching summary.md.
* Worst case (D5): no registered seed failed, was missing or retried (check 6), so the worst case equals the main test.

## Check 3: PICK_IS1 ledger rows -- PASS

* 200 rows: ETTh1 T336 59 at seed 4001 + 59 at 4002; ILI T24 41 + 41. Every row: item PICK_IS1, device "cuda",
  gpu "NVIDIA A100-SXM4-40GB MIG 1g.5gb", seed in {4001, 4002}, git_hash 7cb57ba23795246f567140e2601af1399ef2d94e
  (one hash on all 200), diverged false. 0 rows fail any check.
* results/is1/picks/ETTh1_T336_ids_1.txt (59 ids, no duplicates) and ILI_T24_ids_1.txt (41 ids): every listed config
  has rows at both fresh seeds; no PICK_IS1 row belongs to an unlisted config.

## Check 4: provenance -- PASS

* 350 search records + 30 training records + 45 preflight.json under results/is1/search/: one GPU name
  ("NVIDIA H100 80GB HBM3", the addendum-1 device move, recorded), one git hash
  4f01b1ba6038f875f8c296c3a0d4406076333a04 on all 395 search records and preflights and all 30 training records, one
  environment tarball sha256 5a12087d0bb4dc5ea884e9ea257978c40380db8f9f6c4ba69e2807543a772286 on all 45 preflights,
  all 45 preflights ok, every record backend "hpc:login-a" with a host and a Slurm job id (2 distinct GPU nodes,
  45 distinct Slurm job ids = the 45 block array tasks). 0 records lack a field.
* sha256(results/is1/adopted.json) = b52aad553624c1a64246caa4f099fe258945286faccb246677b6f9ef419db822; all 45
  adopted.sha256 files equal it.
* copies.jsonl: 270 logged copies (135 per table); my own sha256 of the registered mapping matches every logged hash
  (0 mismatches), and every copy is a bijection of the table's 2368 configs.
* Git hash on PICK_IS1 rows is 7cb57ba2 (the owner's merge commit of addendum 1), not 4f01b1ba: this is expected and
  registered. Addendum 1 says the searches stay at 4f01b1ba and the picks run at the merge commit M = 7cb57ba2
  (committed 2026-12-03 16:57:41 -0500, before the first pick job started at 17:04:14 cluster time); each PICK_IS1 row
  records M, and the analysis's single-commit check covers only the search records and their preflights.

## Check 5: budget -- PASS

SU = AllocTRES billing x Elapsed hours per allocation (job steps .batch/.extern excluded), summed over
results/is1/jobs/*.sacct:

| job (login-a) | what | allocations | SU |
|---|---|---|---|
| 24403238 | A100 smoke, cancelled while pending | 1 CANCELLED | 0.00 |
| 24403270 | smoke (H100) | 1 COMPLETED | 11.24 |
| 24403278 | IS ETTh1 (10 tasks) | 10 COMPLETED | 128.96 |
| 24403310 | MEM ETTh1 (15 tasks) | 15 COMPLETED | 250.40 |
| 24403412 | IS ILI (10 tasks) | 10 COMPLETED | 227.76 |
| 24403464 | MEM ILI (10 tasks) | 10 COMPLETED | 189.84 |
| 24403532 / 24403533 | pick arrays, failed at setup (1 s) | 12 + 4 FAILED | 0.01 + 0.01 |
| 24403550 / 24403551 | pick arrays, stopped at the one-line preflight | 12 + 4 FAILED | 1.34 + 0.48 |
| 24405709 | ETTh1 pick preflight probe (task 0) | 1 COMPLETED | 1.15 |
| 24405710 | ETTh1 picks tasks 1-11 | 11 COMPLETED | 16.47 |
| 24405711 | ILI picks 0-3 | 4 COMPLETED | 1.87 |
| **total** | | | **829.5** of 1,000 |

Blocks + smoke = 808.2; picks (all attempts) = 21.3. Within budget.

## Check 6: registered run counts -- PASS

All 16 IS1 arms complete: ETTh1 league2 real/heldout/heldtwin 20/20 each, prompted heldout/heldtwin 20/20 each,
norelabel2 real/heldout/heldtwin 30/30 each; ILI league2 x3 20/20, prompted x2 20/20, norelabel2 x3 20/20.
350 present, 0 missing, 0 unregistered seeds, 0 errors.jsonl files, 30 training starts for 30 policies (0 retried).
Matches analysis.json (failed_or_retried empty, on-policy stops [] for both arms on both tables).

## Check 7: interim-look guard -- PASS

* Slurm times (cluster wall clock, from *.times): smoke + four blocks ran 07:09:41 .. 09:04:59; the pick arrays that
  produced rows (24405709/10/11) ran 17:04:14 .. 17:29:03. First pick start is after the last block end. The four
  aborted pick arrays (09:11 .. 09:16) also started after the blocks ended and trained nothing (per their .note files,
  no PICK_IS1 row, checkpoint or record).
* Last PICK_IS1 finished_at 2026-12-03T22:29:00Z (= 17:29 cluster time, consistent with the Slurm End); ledger rows
  appended 22:30:59-22:31:00Z; results/is1/analysis.json, claims.json and summary.md mtime 22:31:41Z; committed in
  d5b69589 at 2026-12-03 17:46:03 -0500 (22:46:03Z). The analysis was written after every pick finished and after the
  ledger rows were appended.

## Check 8: discrepancies with claims.json / summary.md -- none

Every mean difference and interval endpoint of the two registered tests, the two ILI descriptive rows and the two
manipulation checks agrees with the committed values to 4 decimals (per-seed values identical); p-values agree up to
Monte-Carlo noise (IS ETTh1 3e-05 vs 4e-05; IS ILI 0.272 vs 0.27; MEM identical). Holm decisions and the decision-rule
branches (manipulation check passed; IS rejects; MEM rejects) reproduce.

Observations, not failures: (a) the two tests are both in-sample, as registered; the wording rules of prereg section 8
apply to any use of these numbers (no RQ1 or transfer sentence). (b) The MEM effect is -0.0086 MSE, about -0.65
pooled-SD; the registered prediction was -0.865 SD. (c) IS ETTh1 -0.345 SD is below the registered -0.709 in
magnitude and inside its interval's upper end; the claim is the rejection, not the size.

## Method (what the verifier code does)

results/verify/IS1/verify_is1.py, own code throughout: table from E1 ledger rows (config -> seed -> best, epochs);
pooled seed SD with the shared-seed exclusion rule; drawn_seed = sorted_seeds[int(sha256(f"{run_seed}:{cid}")[:12],16)
% n]; LQ over a run's charges (cumulative epochs, stop at the first charge over the budget, distinct full lookups,
regret = (value - min over the table) / sigma); copy values via label -> mapping[label]; random replay re-implemented
from the Oracle's rules; two-sample MC permutation test and bootstrap; exact / MC sign-flip test and paired bootstrap;
Holm; fresh union and pick rule; ledger, provenance, sacct, times checks. From the library only
leaguetst.architect.is1_plans.copy_mapping (the registered copy definition, hash-checked against copies.jsonl) and
leaguetst.search.replay.Space (to confirm the feasible id set equals the table's ids). The raw output follows.

## Appendix: raw output of verify_is1.py

```
# verify_is1.py run 2026-12-03T22:54:03+00:00
ETTh1: 2568 E1 rows, 2368 configs, pooled seed SD 0.013204
ILI: 7104 E1 rows, 2368 configs, pooled seed SD 0.009787

## copies.jsonl hashes against the registered mapping (own sha256 of sorted mapping items)
270 logged copies, 0 hash mismatches []

## Check 1: IS (is1_league2_<X> on copies, LQ50, vs random_replay 0..499, two-sample)
ETTh1: own replay reproduces E3 random charges (ids and epochs) at 30/30 seeds
ETTh1: random_replay LQ50 mean 5.3560 sd 0.3221; LQ25 mean 5.3531
ILI: own replay reproduces E3 random charges (ids and epochs) at 30/30 seeds
ILI: random_replay LQ50 mean 3.7725 sd 0.2697; LQ25 mean 3.7663
ETTh1 IS: n 20/500; IS mean 5.0110; diff -0.3450 [-0.5616, -0.1486] (boot seed 0; seed 7: [-0.5640, -0.1403]); p 3e-05 (MC seed 0; seed 7: 2e-05); LQ25 -0.2863 [-0.4578, -0.1233]
ILI IS: n 20/500; IS mean 3.7022; diff -0.0702 [-0.2708, +0.1256] (boot seed 0; seed 7: [-0.2841, +0.1267]); p 0.272 (MC seed 0; seed 7: 0.274); LQ25 -0.0458 [-0.2518, +0.1416]

## Check 2: MEM (is1_norelabel2_<X> vs random, fresh@25+50, paired by search seed)
ETTh1: fresh union 514 (config, seed) rows, 257 configs with both fresh seeds; (config, seed) present in both items and taken from PICK_E4B: 6
ETTh1 MEM: 30 pairs (seeds 0..29); diff -0.00856 [-0.01421, -0.00301] (boot seed 0; seed 7: [-0.01402, -0.00324]); sign-flip p 0.005785 (MC 200000; seed 7: 0.005785); negative pairs 20/30
ILI: fresh union 434 (config, seed) rows, 217 configs with both fresh seeds; (config, seed) present in both items and taken from PICK_E4B: 4
ILI MEM: 20 pairs (seeds 0..19); diff +0.00011 [-0.00415, +0.00449] (boot seed 0; seed 7: [-0.00411, +0.00462]); sign-flip p 0.9624 (exact; seed 7: 0.9624); negative pairs 9/20

## Holm over the registered family IS1 (2 tests, both ETTh1)
IS ETTh1: p 3e-05 -> Holm reject; interval entirely below 0: True; rejection in the predicted direction: True
MEM ETTh1: p 0.00578 -> Holm reject; interval entirely below 0: True; rejection in the predicted direction: True
ILI (descriptive, outside the family): IS p 0.272, MEM p 0.962; IS interval contains 0: True; MEM interval contains 0: True

## Manipulation check (descriptive): is1_norelabel2_<X> on copies LQ50 vs random_replay
ETTh1: n 30/500; diff +0.0529 [-0.1003, +0.1940] p 0.391; interval entirely below 0: False
ETTh1: MEM on the real table LQ50 vs replay: n 30/500; -2.4398 [-2.5862, -2.2907] p 1e-05
ILI: n 20/500; diff +0.0005 [-0.1325, +0.1326] p 0.994; interval entirely below 0: False
ILI: MEM on the real table LQ50 vs replay: n 20/500; -1.7313 [-1.8613, -1.6116] p 1e-05

## Check 3: PICK_IS1 ledger rows
rows 200; per (dataset, horizon, seed): {('ETTh1', 336, 4001): 59, ('ETTh1', 336, 4002): 59, ('ILI', 24, 4001): 41, ('ILI', 24, 4002): 41}; rows failing device/gpu/seed/git checks: 0
git hashes on PICK_IS1 rows: ['7cb57ba23795246f567140e2601af1399ef2d94e']
diverged flags: Counter({False: 200})
ETTh1: 59 ids listed (0 duplicates), 59 with rows at both seeds, 0 missing, 0 unlisted configs with rows
ILI: 41 ids listed (0 duplicates), 41 with rows at both seeds, 0 missing, 0 unlisted configs with rows

## Check 4: provenance of IS1 search records and preflights
350 search records, 30 training records, 45 preflights; preflights not ok: 0
gpu names (search): {'NVIDIA H100 80GB HBM3': 350}; (training): {'NVIDIA H100 80GB HBM3': 30}
git hashes (search + preflights): {'4f01b1ba6038f875f8c296c3a0d4406076333a04': 395}; (training): {'4f01b1ba6038f875f8c296c3a0d4406076333a04': 30}
env tarball sha256 (preflights): {'5a12087d0bb4dc5ea884e9ea257978c40380db8f9f6c4ba69e2807543a772286': 45}
backends: {'hpc:login-a': 350}; distinct hosts 2 (names withheld), distinct Slurm job ids 45
records lacking host / Slurm job id / registered backend: 0 []
adopted.json sha256 b52aad553624c1a64246caa4f099fe258945286faccb246677b6f9ef419db822; 45 adopted.sha256 files, 0 differ

## Check 5: SU from results/is1/jobs/*.sacct (billing x elapsed hours, job steps excluded)
login-a_24403238.sacct: 1 allocations {'CANCELLED': 1}; 0.00 SU
login-a_24403270.sacct: 1 allocations {'COMPLETED': 1}; 11.24 SU
login-a_24403278.sacct: 10 allocations {'COMPLETED': 10}; 128.96 SU
login-a_24403310.sacct: 15 allocations {'COMPLETED': 15}; 250.40 SU
login-a_24403412.sacct: 10 allocations {'COMPLETED': 10}; 227.76 SU
login-a_24403464.sacct: 10 allocations {'COMPLETED': 10}; 189.84 SU
login-a_24403532.sacct: 12 allocations {'FAILED': 12}; 0.01 SU
login-a_24403533.sacct: 4 allocations {'FAILED': 4}; 0.01 SU
login-a_24403550.sacct: 12 allocations {'FAILED': 12}; 1.34 SU
login-a_24403551.sacct: 4 allocations {'FAILED': 4}; 0.48 SU
login-a_24405709.sacct: 1 allocations {'COMPLETED': 1}; 1.15 SU
login-a_24405710.sacct: 11 allocations {'COMPLETED': 11}; 16.47 SU
login-a_24405711.sacct: 4 allocations {'COMPLETED': 4}; 1.87 SU
TOTAL 829.5 SU of 1000

## Check 6: registered run counts
ETTh1 is1_league2_ETTh1: 20/20 present, missing [], unregistered seeds []
ETTh1 is1_league2_ETTh1_heldout: 20/20 present, missing [], unregistered seeds []
ETTh1 is1_league2_ETTh1_heldtwin: 20/20 present, missing [], unregistered seeds []
ETTh1 is1_qwen_prompted_v2_ETTh1_heldout: 20/20 present, missing [], unregistered seeds []
ETTh1 is1_qwen_prompted_v2_ETTh1_heldtwin: 20/20 present, missing [], unregistered seeds []
ETTh1 is1_norelabel2_ETTh1: 30/30 present, missing [], unregistered seeds []
ETTh1 is1_norelabel2_ETTh1_heldout: 30/30 present, missing [], unregistered seeds []
ETTh1 is1_norelabel2_ETTh1_heldtwin: 30/30 present, missing [], unregistered seeds []
ILI is1_league2_ILI: 20/20 present, missing [], unregistered seeds []
ILI is1_league2_ILI_heldout: 20/20 present, missing [], unregistered seeds []
ILI is1_league2_ILI_heldtwin: 20/20 present, missing [], unregistered seeds []
ILI is1_qwen_prompted_v2_ILI_heldout: 20/20 present, missing [], unregistered seeds []
ILI is1_qwen_prompted_v2_ILI_heldtwin: 20/20 present, missing [], unregistered seeds []
ILI is1_norelabel2_ILI: 20/20 present, missing [], unregistered seeds []
ILI is1_norelabel2_ILI_heldout: 20/20 present, missing [], unregistered seeds []
ILI is1_norelabel2_ILI_heldtwin: 20/20 present, missing [], unregistered seeds []
present 350, missing 0, errors.jsonl files 0, training starts 30 policies, retried (started twice) 0

## Check 7: interim-look guard (Slurm times, UTC assumed as recorded; file mtimes)
blocks (smoke + 4 blocks) ran 2026-12-03 07:09:41 .. 2026-12-03 09:04:59; picks ran 2026-12-03 17:04:14 .. 2026-12-03 17:29:03; first pick start after last block end: True
aborted pick array 24403532: 2026-12-03 09:11:09 .. 2026-12-03 09:11:20 (stopped at preflight / setup, trained nothing per .note; after last block end: True)
aborted pick array 24403533: 2026-12-03 09:11:09 .. 2026-12-03 09:11:10 (stopped at preflight / setup, trained nothing per .note; after last block end: True)
aborted pick array 24403550: 2026-12-03 09:13:52 .. 2026-12-03 09:16:03 (stopped at preflight / setup, trained nothing per .note; after last block end: True)
aborted pick array 24403551: 2026-12-03 09:13:52 .. 2026-12-03 09:14:54 (stopped at preflight / setup, trained nothing per .note; after last block end: True)
last PICK_IS1 finished_at (UTC) 2026-12-03T22:29:00+00:00; analysis.json mtime (UTC) 2026-12-03T22:31:41.538911+00:00; analysis after last pick finished: True

## Check 8: comparison with results/is1/claims.json and summary.md
IS ETTh1: mine -0.3450 [-0.5616, -0.1486] p 3e-05 | theirs -0.3450 [-0.5616, -0.1486] p 4e-05 | summary.md -0.345 [-0.562, -0.149] | per-seed values identical: a True, b True
IS ILI: mine -0.0702 [-0.2708, +0.1256] p 0.272 | theirs -0.0702 [-0.2708, +0.1256] p 0.27 | summary.md -0.070 [-0.271, +0.126] | per-seed values identical: a True, b True
MEM ETTh1: mine -0.0086 [-0.0142, -0.0030] p 0.00578 | theirs -0.0086 [-0.0142, -0.0030] p 0.00578 | summary.md -0.009 [-0.014, -0.003] | per-seed values identical: a True, b True
MEM ILI: mine +0.0001 [-0.0042, +0.0045] p 0.962 | theirs +0.0001 [-0.0042, +0.0045] p 0.962 | summary.md +0.000 [-0.004, +0.004] | per-seed values identical: a True, b True
manipulation check ETTh1: mine +0.0529 [-0.1003, +0.1940] | theirs +0.0529 [-0.1003, +0.1940]
manipulation check ILI: mine +0.0005 [-0.1325, +0.1326] | theirs +0.0005 [-0.1325, +0.1326]
decision in analysis.json: {'IS': 'IS rejects on ETTh1: the failure is transfer; NAS-Bench-201 uses version 2 with antithetic pairs', 'MEM': 'MEM rejects on ETTh1: the endpoint sees a policy that knows the table', 'manipulation_check_ETTh1': 'passed: memorised knowledge did not survive relabelling'}
discrepancies: 0 []

## Summary
check 1 IS: PASS
check 2 MEM: PASS
check 3 PICK_IS1 rows: PASS
check 4 provenance: PASS
check 5 budget: PASS
check 6 run counts: PASS
check 7 interim look: PASS
check 8 comparison: PASS
Verifier: PASS
```

Verifier: PASS
