# Verifier re-score, K4 fallback (A33) on ILI T24

Pinned to commit 87cbe647 (the run started at HEAD ffd2987d; every K4F input file read by picks.py is identical at both: True). A33 and addendum 1 are unchanged since ee3a8aa8. All inputs were read with git show at the pinned commit. Own code: verify_k4f.py, rescore_new_rows.py, paired_exact.py (scripts/picks.py not imported). leaguetst.search.replay Table and regret_from_trace, and leaguetst.eval.stats permutation_test and holm, were used only as cross-checks.

Problems found by the checks: 0

## 1. Records (qwen_re_runs.jsonl, seeds 0 to 9)

Table E1: 2368 configs, 7104 rows, observation noise SD 0 (my pooled seed SD 0.00978693; one-seed share 0.000). My RE replica (RNG stream seed+1000003, tournament, RE mutation, oracle) reproduces all 30 of 30 E3 re runs charge for charge, which validates the replay of the qwen_re streams below.

| seed | lookups | spent | children | one field from the reproduced tournament parent | fallbacks (index, RE-mutation match) | calls / model / fallback (file = mine) | last call |
|---|---|---|---|---|---|---|---|
| 0 | 131 | 2983 | 111 | 111 | none | 112 / 112 / 0 (True) | model, 17 epochs left, 5/6 allowed children over it |
| 1 | 137 | 2996 | 117 | 117 | none | 118 / 118 / 0 (True) | model, 4 epochs left, 10/10 allowed children over it |
| 2 | 138 | 3000 | 118 | 118 | none | 119 / 119 / 0 (True) | model, 0 epochs left, 12/12 allowed children over it |
| 3 | 134 | 2984 | 114 | 114 | none | 115 / 115 / 0 (True) | model, 16 epochs left, 9/9 allowed children over it |
| 4 | 131 | 2979 | 111 | 111 | none | 112 / 112 / 0 (True) | model, 21 epochs left, 6/11 allowed children over it |
| 5 | 131 | 2983 | 111 | 111 | none | 112 / 112 / 0 (True) | model, 17 epochs left, 7/7 allowed children over it |
| 6 | 132 | 2987 | 112 | 112 | none | 113 / 113 / 0 (True) | model, 13 epochs left, 10/10 allowed children over it |
| 7 | 132 | 2982 | 112 | 112 | none | 113 / 113 / 0 (True) | model, 18 epochs left, 8/10 allowed children over it |
| 8 | 129 | 2985 | 109 | 109 | none | 110 / 110 / 0 (True) | model, 15 epochs left, 3/3 allowed children over it |
| 9 | 133 | 2986 | 113 | 113 | none | 114 / 114 / 0 (True) | model, 14 epochs left, 6/7 allowed children over it |

Every seed: spent <= 3000 and equal to the sum of charges; no config charged twice; lookups = charges = trace length; every charged config in the E1 table, charged under the seed drawn for (search seed, config) with that seed's epochs; the initial population equals the RNG stream and the first 20 charges equal E3 re's for the same seed; the trace recounts from the charges; every later child is one field from a member of the last 20 charges; counts and reasons match. Run metadata: {"device": "mps", "git_hash": "8dc9b837c13aadcf3eda41aa829e2af013311f4d", "k": 1, "machine": "arm64", "model": "Qwen/Qwen2.5-1.5B-Instruct", "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", "torch": "2.15.0"}

## 2. Picks and the batch-3 rows

| seed | @25 | @50 | @100 |
|---|---|---|---|
| 0 | p24s12l3h16d16f4r3n1i | p24s12l3h16d16f4r1n1i | p24s12l3h16d16f4r1n1i |
| 1 | p24s12l3h8d16f4r2n1i | p24s12l2h2d16f1r1n1i | p24s12l4h4d16f1r3n1i |
| 2 | p24s12l3h8d16f2r2n1i | p24s12l4h4d16f1r2n1i | p24s12l4h4d16f1r3n1i |
| 3 | p24s12l4h4d16f2r3n0i | p24s12l4h4d16f1r3n1i | p24s12l4h4d16f1r3n1i |
| 4 | p16s8l3h8d16f4r2n1i | p24s12l3h8d16f4r3n1i | p24s12l3h16d16f4r2n1i |
| 5 | p24s12l2h8d16f2r2n1i | p24s12l2h8d16f2r3n1i | p24s12l2h8d16f2r3n1i |
| 6 | p12s12l3h2d16f4r2n1i | p16s8l4h2d16f4r3n1i | p16s8l4h2d16f4r3n1i |
| 7 | p24s12l4h2d16f4r2n1i | p16s8l4h2d16f4r3n1i | p16s8l4h2d16f4r3n1i |
| 8 | p24s12l3h16d16f1r2n1i | p24s12l3h16d16f1r2n1i | p24s12l4h4d16f1r3n1i |
| 9 | p24s24l3h8d16f2r2n1i | p24s24l3h8d16f2r2n1i | p24s12l2h16d16f4r3n1i |

19 distinct picks; 18 had rows at 4001 and 4002 before batch 3; the rest, ['p12s12l3h2d16f4r2n1i'], equals ids_3.txt ['p12s12l3h2d16f4r2n1i'] and the collect rule. Every pick now has rows at both fresh seeds. Fresh rows by device (distinct picks): {'cuda': 18, 'mps': 1}. Blind overlap with left-out cells: none (5 left-out configs); no other method picks a batch-3 config.

| config | seed | best_val_mse (row) | NumPy re-score from checkpoint | gap | device | source | git hash |
|---|---|---|---|---|---|---|---|
| p12s12l3h2d16f4r2n1i | 4001 | 0.2512486250 | 0.2512486211 | 3.9e-09 | mps | modal:local-mps:leaguetst-runs/PICK/ILI_T24_s4001 | 1a9ee9bb21e50dd5ccc21a18516fe217c822c021-dirty |
| p12s12l3h2d16f4r2n1i | 4002 | 0.2119454889 | 0.2119454893 | 3.4e-10 | mps | modal:local-mps:leaguetst-runs/PICK/ILI_T24_s4002 | 1a9ee9bb21e50dd5ccc21a18516fe217c822c021-dirty |

Ledger chain: {'etth1_commit_is_pre_plus_4': True, 'ili_commit_is_etth1_plus_2': True}. Each row: record, perwindow and ckpt files exist and are tracked; SHA-256 of checkpoint and per-window file match the row; record history equals the row curves; best_val_mse = min(val_curve) = val.mse over all 74 windows (no drop_last); recipe {"adam_beta1": 0.95, "batch_size": 16, "epochs": 30, "first_epoch_lr_factor": 0.04, "learning_rate": 0.0025, "lr_schedule": "constant", "patience": 10} equals every E1 and earlier PICK row of this table; n_params within the cap. G2's own selection holds 1 of these 2 rows, so all of them were re-scored here directly (rescore_new_rows.py, tolerance 1e-6).

Note: files under the K4F inputs changed after the pinned commit (not read by picks.py): results/search/E4/ETTh1_T336/summary.md, results/search/E4/ILI_T24/summary.md

Note: new row p12s12l3h2d16f4r2n1i s4001: git hash 1a9ee9bb21e50dd5ccc21a18516fe217c822c021-dirty (queue started at 1a9ee9bb; run_local marks -dirty when git status under leaguetst/ or configs/ is non-empty, untracked files included)

Note: new row p12s12l3h2d16f4r2n1i s4002: git hash 1a9ee9bb21e50dd5ccc21a18516fe217c822c021-dirty (queue started at 1a9ee9bb; run_local marks -dirty when git status under leaguetst/ or configs/ is non-empty, untracked files included)

Cause of -dirty (provenance caveat, not a value problem): scripts/run_local.py appends -dirty when `git status --porcelain -- leaguetst configs` is non-empty, untracked files included. leaguetst/search/fresh.py was created at 2026-11-29 02:04:11 (local), before this table's batch-3 training started (2026-11-29T02:10:25-05:00), and was committed later in 0df88222; my git status snapshots around that time list no tracked change under leaguetst/ or configs/, only that untracked file. The import closure of run_local's entry points (leaguetst.search, leaguetst.table) does not include leaguetst.search.fresh, and the rows' recipe equals E1's, so the trained code matches the logged commit; the values re-score from the checkpoints. Suggest an ISSUES row.

## 3. Registered test: qwen_re vs re, fresh-seed MSE, Holm over 3

| budget | n | mean qwen_re | mean re | diff | p file | p library recompute | p exact (mine) | p MC 1e6 (mine) | Holm (file / mine) | result |
|---|---|---|---|---|---|---|---|---|---|---|
| 25 | 10 vs 30 | 0.22040 | 0.22265 | -0.00226 | 0.5009 | 0.5009 | 0.5028 | 0.5022 | not rejected / not rejected | no difference shown |
| 50 | 10 vs 30 | 0.21948 | 0.22220 | -0.00272 | 0.4045 | 0.4045 | 0.4044 | 0.4039 | not rejected / not rejected | no difference shown |
| 100 | 10 vs 30 | 0.21848 | 0.22068 | -0.00220 | 0.4057 | 0.4057 | 0.4072 | 0.4075 | not rejected / not rejected | no difference shown |

The file's p values are Monte Carlo (100,000 relabellings); each is within 1.20 Monte Carlo SE of the exact p (all 847,660,528 relabellings, counted by meet in the middle).

## 4. Descriptive

| budget | n | mean | median | bootstrap 95% (stream 33), file = mine |
|---|---|---|---|---|
| 25 | 10 | 0.22040 | 0.22044 | [0.21647, 0.22451] |
| 50 | 10 | 0.21948 | 0.22035 | [0.21603, 0.22251] |
| 100 | 10 | 0.21848 | 0.21922 | [0.21437, 0.22241] |

Paired by search seed 0 to 9, qwen_re minus re:

| budget | mean diff | file (stream 34) = my replay | own bootstrap, other seed, 200k | exact bootstrap quantiles | file endpoint rank among 2000 replays of a 4000-resample estimate | seeds +/-/0 |
|---|---|---|---|---|---|---|
| 25 | +0.00200 | [-0.00260, +0.00671] | [-0.00260, +0.00672] | [-0.00260, +0.00672] | 0.849, 0.149 | 4/1/5 |
| 50 | -0.00195 | [-0.00780, +0.00330] | [-0.00784, +0.00309] | [-0.00785, +0.00310] | 0.614, 0.994 | 5/3/2 |
| 100 | +0.00068 | [-0.00425, +0.00583] | [-0.00450, +0.00600] | [-0.00450, +0.00600] | 0.899, 0.200 | 3/3/4 |

The file's intervals are exactly A33 addendum 1's procedure. A rank between 0.025 and 0.975 means the endpoint lies within the central 95% Monte Carlo band; every interval contains 0 under all three computations.

## 5. Invariance against 94b7f806 (before any K4F work)

Differences outside methods.qwen_re, k4_fallback_vs_re, k4_fallback_paired_vs_re and qwen_re left_out entries: none. With those keys removed, the file is byte-identical to the 94b7f806 version: True. My own replay of every other method's summary (shared stream 0) matches the file: True (15 methods); left_out {'grpo_league_from_ETTh1 @100': 1, 'grpo_none_from_ETTh1 @100': 4}.

## 6. K4 reading (descriptive medians of fresh-seed MSE; file = mine for every cell)

| budget | grpo_league_from_ETTh1 | grpo_none_from_ETTh1 | qwen_prompted | qwen_re | re |
|---|---|---|---|---|---|
| 25 | 0.23993 (n 10) | 0.23767 (n 10) | 0.22614 (n 10) | 0.22044 (n 10) | 0.22026 (n 30) |
| 50 | 0.23685 (n 10) | 0.23736 (n 10) | 0.22036 (n 10) | 0.22035 (n 10) | 0.22087 (n 30) |
| 100 | left out (1 picks without fresh seeds) | left out (4 picks without fresh seeds) | 0.22645 (n 10) | 0.21922 (n 10) | 0.21953 (n 30) |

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

