# Registration text: RQ3 control arm, PatchTST/42 with instance normalisation off (ETTh1)

Written on 3 Dec 2026 by Soumitra's session, approved in design and spend by Anirudh's session the same day, before
any run. Nothing has been trained. The owner's amendment to the test specification (final_v2 under prereg/) is Diya's
commit and a separate step; this text registers the training run and its readings. Plan: docs/RQ3_test_plan_2026-12-03.md.

## 1. Question

On ETTh1 the table's best configuration has about 8% lower validation MSE than PatchTST/42 (docs/REPORT_DRAFT.md,
E6), and its RevIN-on twin sits at PatchTST/42's level (ratio 0.999). Does PatchTST/42 itself gain the same when
instance normalisation is switched off? If yes, RQ3's ETTh1 answer is the normalisation choice; if no, the
architecture contributes. Both answers are reported.

## 2. Arms (configs/rq3_control_etth1.json, generated from leaguetst.table.patchtst42_config)

| arm | model | seeds | horizons |
|---|---|---|---|
| patchtst42_revin_off | PatchTST/42's ETTh1 shape (patch 16, stride 8, 3 layers, 4 heads, width 16, ff ratio 8, dropout 0.3), instance_norm false | 2021-2030 | 96, 192, 336, 720 |
| patchtst42_paired | PatchTST/42's ETTh1 shape unchanged | 2021-2030 | 96, 192, 336, 720 |

80 runs. Both arms train on the same device in the same jobs, so the registered reading compares arms trained alike;
E6's PatchTST/42 arm (Modal A10/A10G) is reported beside them descriptively, and patchtst42_paired minus E6's
patchtst42 is the measured backend offset. The shape is outside the table's grid (ff ratio 8; stride 8 with patch
16), so these are new training runs, not lookups.

## 3. Recipe, code and device

* Recipe: leaguetst.table.recipe("ETTh1", epochs=100, patience=100), E6's recipe (Adam beta1 0.95, first-epoch factor
  0.04, learning rate 1e-4, type3 schedule, batch 128); nothing tuned per arm. Validation exact and unshuffled, no
  drop_last (the worker's).
* Runner: scripts/run_arms.py (new file; it imports scripts/run_local.py, which is pinned and unchanged), the same
  worker (leaguetst.table.worker_main) and record layout as E6 and the pick reseeds. Item E6C. Records carry device,
  gpu name, git hash and the training dict; they reach the ledger with scripts/collect_runs.py --no-download.
* Pinned at launch (sha256 in docs/rq3_control.sha256, written with the launch commit): scripts/run_arms.py,
  configs/rq3_control_etth1.json, leaguetst/table.py, leaguetst/training/*.py, leaguetst/models/*.py,
  configs/patchtst42_etth1.yaml, scripts/ratio_test.py.
* Device: one NVIDIA H100 per job on an academic Slurm cluster, account msai635-class, one process per GPU, float32
  (strict_float32, as the worker sets). If the queue forces another GPU type, every job moves together and the type
  is recorded. Jobs: one Slurm array task per (horizon, seed), 40 tasks, each training both arms.
* Smoke first: one task at 1 epoch (item E6C_smoke, excluded from analysis, kept under results/runs for the record)
  must finish with 0 failed before the array is submitted.

## 4. Budget

Hard cap 600 SU for this item on login-a, counted from sacct (results/rq3/jobs/*.sacct, the IS1 layout). Projection:
E6's ETTh1 runs took a median 127 s on A10G; 80 runs at H100 billing 144 SU/h, two arms per task, plus overhead:
about 250-450 SU. If the smoke's sacct billing projects more than 600 SU for the array, nothing is submitted and the
owner decides.

## 5. Readings (fixed now; test rows are read once by the owner, after final_v2)

Validation (first, descriptive, from the ledger through scripts/report.py): per arm, mean validation MSE over seeds
at each horizon and the 4-horizon mean; patchtst42_revin_off minus patchtst42_paired, paired by seed, 95%
seed-bootstrap interval; patchtst42_paired minus E6's patchtst42 (the backend offset).

Test (secondary, from the saved per-window files of the owner's single evaluation, once final_v2 holds both arms):

1. One-sided seed permutation, H1: patchtst42_revin_off's 4-horizon test mean is lower than patchtst42_paired's (the
   method of A23's twin test, scripts/revin_twin_test.py), alpha 0.05, no multiplicity correction across secondaries
   (stated).
2. Ratio interval, the Phase 0 rule of docs/RQ3_test_plan_2026-12-03.md (scripts/ratio_test.py): patchtst42_revin_off
   over patchtst42_paired, two-level bootstrap, 4,000 resamples, seed 0; reported beside table_best over PatchTST/42.
3. Descriptive: table_best against patchtst42_revin_off, same endpoint, interval only.

Wording fixed for each outcome: "PatchTST/42 with instance normalisation off had lower / not lower test MSE than
PatchTST/42 (registered secondary, same device)". No causal claim; "consistent with the normalisation choice" at most.

## 6. Stop rules

A failed run is recorded (results/runs/E6C/.../failed) and not retried; a seed with a failed run in either arm is
dropped from the paired readings and the drop is reported. Any guard that blocks (budget, smoke, pinned-file test)
stops the item; it is logged in docs/ISSUES.md, not worked around. Nothing here feeds the 4 Dec deck.
