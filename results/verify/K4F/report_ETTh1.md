# Verifier re-score, K4 fallback (A33) on ETTh1 T336

Pinned to commit 87cbe647 (the run started at HEAD ffd2987d; every K4F input file read by picks.py is identical at both: True). A33 and addendum 1 are unchanged since ee3a8aa8. All inputs were read with git show at the pinned commit. Own code: verify_k4f.py, rescore_new_rows.py, paired_exact.py (scripts/picks.py not imported). leaguetst.search.replay Table and regret_from_trace, and leaguetst.eval.stats permutation_test and holm, were used only as cross-checks.

Problems found by the checks: 0

## 1. Records (qwen_re_runs.jsonl, seeds 0 to 9)

Table E1: 2368 configs, 2568 rows, observation noise SD 0.0132044 (my pooled seed SD 0.0132044; one-seed share 0.958). My RE replica (RNG stream seed+1000003, tournament, RE mutation, oracle) reproduces all 30 of 30 E3 re runs charge for charge, which validates the replay of the qwen_re streams below.

| seed | lookups | spent | children | one field from the reproduced tournament parent | fallbacks (index, RE-mutation match) | calls / model / fallback (file = mine) | last call |
|---|---|---|---|---|---|---|---|
| 0 | 103 | 2982 | 83 | 83 | none | 84 / 84 / 0 (True) | model, 18 epochs left, 7/7 allowed children over it |
| 1 | 102 | 2996 | 82 | 82 | none | 83 / 83 / 0 (True) | model, 4 epochs left, 7/7 allowed children over it |
| 2 | 109 | 2999 | 89 | 89 | none | 90 / 90 / 0 (True) | model, 1 epochs left, 12/12 allowed children over it |
| 3 | 102 | 2996 | 82 | 82 | none | 83 / 83 / 0 (True) | model, 4 epochs left, 10/10 allowed children over it |
| 4 | 101 | 2995 | 81 | 81 | none | 82 / 82 / 0 (True) | model, 5 epochs left, 10/10 allowed children over it |
| 5 | 106 | 2987 | 86 | 86 | none | 87 / 87 / 0 (True) | model, 13 epochs left, 9/9 allowed children over it |
| 6 | 105 | 2984 | 85 | 85 | none | 86 / 86 / 0 (True) | model, 16 epochs left, 7/7 allowed children over it |
| 7 | 105 | 2991 | 85 | 85 | none | 86 / 86 / 0 (True) | model, 9 epochs left, 9/9 allowed children over it |
| 8 | 101 | 2971 | 81 | 81 | none | 82 / 82 / 0 (True) | model, 29 epochs left, 11/11 allowed children over it |
| 9 | 101 | 2978 | 81 | 80 | 95, True | 82 / 81 / 1 (True) | model, 22 epochs left, 9/9 allowed children over it |

Every seed: spent <= 3000 and equal to the sum of charges; no config charged twice; lookups = charges = trace length; every charged config in the E1 table, charged under the seed drawn for (search seed, config) with that seed's epochs; the initial population equals the RNG stream and the first 20 charges equal E3 re's for the same seed; the trace recounts from the charges; every later child is one field from a member of the last 20 charges; counts and reasons match. Run metadata: {"device": "mps", "git_hash": "8dc9b837c13aadcf3eda41aa829e2af013311f4d", "k": 1, "machine": "arm64", "model": "Qwen/Qwen2.5-1.5B-Instruct", "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", "torch": "2.15.0"}

Fallback: charge index 95, parent p8s8l2h16d16f1r3n0i had no unseen one-field child (of its 12 one-field configs); child p16s16l2h16d16f1r1n0i equals my replay of RE's mutation (nearest unseen config) p16s16l2h16d16f1r1n0i; it is 2 fields from the parent and 1 field from the nearest population member. Recorded as reason 'no unseen one-field child', consistent.

## 2. Picks and the batch-3 rows

| seed | @25 | @50 | @100 |
|---|---|---|---|
| 0 | p16s8l2h2d16f2r3n0i | p16s8l2h2d16f2r3n0i | p16s8l2h2d16f2r3n0i |
| 1 | p12s12l4h16d16f4r2n0i | p12s12l4h16d16f4r2n0i | p12s12l4h16d16f4r2n0i |
| 2 | p24s24l1h8d32f2r3n0i | p24s24l1h8d32f2r3n0i | p24s24l1h8d32f2r3n0i |
| 3 | p16s8l4h8d16f1r2n0i | p8s8l1h8d16f1r1n0i | p8s8l1h8d16f1r1n0i |
| 4 | p12s12l4h8d16f4r2n0i | p12s12l4h8d16f4r2n0i | p12s12l4h8d16f4r2n0i |
| 5 | p8s8l2h2d16f1r2n0i | p16s8l2h8d16f1r2n0i | p16s8l2h8d16f1r2n0i |
| 6 | p16s16l3h16d16f1r3n0i | p16s8l2h8d16f1r3n0i | p16s8l1h8d16f1r3n0i |
| 7 | p12s12l3h8d16f2r1n0i | p12s12l3h8d16f2r1n0i | p12s12l3h8d16f2r1n0i |
| 8 | p12s12l4h2d16f2r3n0i | p12s12l1h8d16f4r3n0i | p12s12l1h8d16f4r3n0i |
| 9 | p8s8l2h2d16f2r1n0i | p8s8l2h2d16f2r1n0i | p8s8l2h8d16f2r2n0i |

16 distinct picks; 14 had rows at 4001 and 4002 before batch 3; the rest, ['p16s8l4h8d16f1r2n0i', 'p24s24l1h8d32f2r3n0i'], equals ids_3.txt ['p16s8l4h8d16f1r2n0i', 'p24s24l1h8d32f2r3n0i'] and the collect rule. Every pick now has rows at both fresh seeds. Fresh rows by device (distinct picks): {'cuda': 14, 'mps': 2}. Blind overlap with left-out cells: none (7 left-out configs); no other method picks a batch-3 config.

| config | seed | best_val_mse (row) | NumPy re-score from checkpoint | gap | device | source | git hash |
|---|---|---|---|---|---|---|---|
| p16s8l4h8d16f1r2n0i | 4001 | 1.0996122813 | 1.0996122899 | 8.6e-09 | mps | modal:local-mps:leaguetst-runs/PICK/ETTh1_T336_s4001 | ee3a8aa8ee83db635877d54922a089c7e8454ae9 |
| p24s24l1h8d32f2r3n0i | 4001 | 1.0974960965 | 1.0974960873 | 9.2e-09 | mps | modal:local-mps:leaguetst-runs/PICK/ETTh1_T336_s4001 | ee3a8aa8ee83db635877d54922a089c7e8454ae9 |
| p16s8l4h8d16f1r2n0i | 4002 | 1.1176470770 | 1.1176470813 | 4.2e-09 | mps | modal:local-mps:leaguetst-runs/PICK/ETTh1_T336_s4002 | ee3a8aa8ee83db635877d54922a089c7e8454ae9 |
| p24s24l1h8d32f2r3n0i | 4002 | 1.1107242905 | 1.1107242777 | 1.3e-08 | mps | modal:local-mps:leaguetst-runs/PICK/ETTh1_T336_s4002 | ee3a8aa8ee83db635877d54922a089c7e8454ae9 |

Ledger chain: {'etth1_commit_is_pre_plus_4': True, 'ili_commit_is_etth1_plus_2': True}. Each row: record, perwindow and ckpt files exist and are tracked; SHA-256 of checkpoint and per-window file match the row; record history equals the row curves; best_val_mse = min(val_curve) = val.mse over all 2545 windows (no drop_last); recipe {"adam_beta1": 0.95, "batch_size": 128, "epochs": 30, "first_epoch_lr_factor": 0.04, "learning_rate": 0.0001, "lr_schedule": "type3", "patience": 10} equals every E1 and earlier PICK row of this table; n_params within the cap. G2's own selection holds 1 of these 4 rows, so all of them were re-scored here directly (rescore_new_rows.py, tolerance 1e-6).

Note: files under the K4F inputs changed after the pinned commit (not read by picks.py): results/search/E4/ETTh1_T336/summary.md, results/search/E4/ILI_T24/summary.md

## 3. Registered test: qwen_re vs re, fresh-seed MSE, Holm over 3

| budget | n | mean qwen_re | mean re | diff | p file | p library recompute | p exact (mine) | p MC 1e6 (mine) | Holm (file / mine) | result |
|---|---|---|---|---|---|---|---|---|---|---|
| 25 | 10 vs 30 | 1.08806 | 1.08974 | -0.00167 | 0.7499 | 0.7499 | 0.7513 | 0.7513 | not rejected / not rejected | no difference shown |
| 50 | 10 vs 30 | 1.09257 | 1.08922 | +0.00335 | 0.5112 | 0.5112 | 0.5115 | 0.5113 | not rejected / not rejected | no difference shown |
| 100 | 10 vs 30 | 1.09151 | 1.08874 | +0.00277 | 0.5620 | 0.5620 | 0.5629 | 0.5628 | not rejected / not rejected | no difference shown |

The file's p values are Monte Carlo (100,000 relabellings); each is within 1.06 Monte Carlo SE of the exact p (all 847,660,528 relabellings, counted by meet in the middle).

## 4. Descriptive

| budget | n | mean | median | bootstrap 95% (stream 33), file = mine |
|---|---|---|---|---|
| 25 | 10 | 1.08806 | 1.08640 | [1.08034, 1.09619] |
| 50 | 10 | 1.09257 | 1.08832 | [1.08362, 1.10185] |
| 100 | 10 | 1.09151 | 1.08832 | [1.08442, 1.09974] |

Paired by search seed 0 to 9, qwen_re minus re:

| budget | mean diff | file (stream 34) = my replay | own bootstrap, other seed, 200k | exact bootstrap quantiles | file endpoint rank among 2000 replays of a 4000-resample estimate | seeds +/-/0 |
|---|---|---|---|---|---|---|
| 25 | +0.00029 | [-0.00494, +0.00504] | [-0.00501, +0.00525] | [-0.00502, +0.00527] | 0.814, 0.006 | 3/3/4 |
| 50 | +0.00622 | [-0.00183, +0.01724] | [-0.00178, +0.01695] | [-0.00181, +0.01696] | 0.367, 0.878 | 6/3/1 |
| 100 | +0.00061 | [-0.00838, +0.01057] | [-0.00828, +0.01099] | [-0.00828, +0.01100] | 0.234, 0.036 | 4/5/1 |

The file's intervals are exactly A33 addendum 1's procedure. A rank between 0.025 and 0.975 means the endpoint lies within the central 95% Monte Carlo band; every interval contains 0 under all three computations.

## 5. Invariance against 94b7f806 (before any K4F work)

Differences outside methods.qwen_re, k4_fallback_vs_re, k4_fallback_paired_vs_re and qwen_re left_out entries: none. With those keys removed, the file is byte-identical to the 94b7f806 version: True. My own replay of every other method's summary (shared stream 0) matches the file: True (16 methods); left_out {'grpo_league_from_ILI @100': 6, 'grpo_none_from_ILI @100': 1, 'grpo_uniform_from_ILI @100': 1}.

## 6. K4 reading (descriptive medians of fresh-seed MSE; file = mine for every cell)

| budget | grpo_league_from_ILI | grpo_none_from_ILI | grpo_uniform_from_ILI | qwen_prompted | qwen_re | re |
|---|---|---|---|---|---|---|
| 25 | 1.09406 (n 10) | 1.16121 (n 10) | 1.10561 (n 5) | 1.08420 (n 10) | 1.08640 (n 10) | 1.08755 (n 30) |
| 50 | 1.09406 (n 10) | 1.10622 (n 10) | 1.08155 (n 5) | 1.08415 (n 10) | 1.08832 (n 10) | 1.09083 (n 30) |
| 100 | left out (6 picks without fresh seeds) | left out (1 picks without fresh seeds) | left out (1 picks without fresh seeds) | 1.08355 (n 10) | 1.08832 (n 10) | 1.08678 (n 30) |

## 7. Gates (scripts/gates.py --item PICK, run once for both tables)

Run as `PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS="--deselect tests/test_trainer.py::test_evaluate_runs_on_mps" .venv/bin/python scripts/gates.py --item PICK` on a clean tree: the one test that evaluates a model on MPS was deselected to keep the binding no-GPU limit, and no bytecode was written into the repo.

```
start 02:19:29 HEAD ffd2987d status [0 entries]
PICK G1 PASS  312 passed, 4 skipped, 1 deselected in 93.37s (0:01:33)
PICK G2 PASS  127 rows re-scored, worst gap 3.3e-08
PICK G3 PASS  test access only through committed preregs; ledger and log append-only; locked files unchanged (lock 94968c62720211c0 in commit 7504b33e, anchored on origin/main)
PICK G4 PASS  item makes no claims
PICK G5 PASS  item runs no search
PICK G6 PASS  critic accepted
ALL GATES PASS
exit 0 end 02:25:57
```

## Verdict for this table

PASS: every recomputed value matches the files; registered family qwen_re vs re: no Holm rejection at any budget (no difference shown; the A33 fallback was run and reported, a negative RQ1 result); gates all pass.

