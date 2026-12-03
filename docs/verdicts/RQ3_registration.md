# Critic's verdict on the RQ3 control registration and test plan (3 Dec 2026, before any run and before any test row)

Reviewed: origin/main at 61499cc6. docs/RQ3_control_registration_2026-12-03.md, docs/RQ3_test_plan_2026-12-03.md,
scripts/ratio_test.py, tests/test_ratio_test.py, scripts/run_arms.py, tests/test_run_arms.py,
configs/rq3_control_etth1.json, read in full. Context read: CLAUDE.md, prereg/final_v1.json (arm names, configs and
comparisons only), docs/PLAN.md (A7, A8, A23, A24 addendum, A31, A32), scripts/eval_test.py, scripts/revin_twin_test.py,
scripts/build_prereg_spec.py, scripts/prereg.py, scripts/owner_test_run.sh, scripts/run_local.py, scripts/modal_app.py,
scripts/collect_runs.py, leaguetst/table.py, leaguetst/eval/stats.py, leaguetst/eval/paired.py, the loaders in
leaguetst/data/, docs/STATE.md, docs/REPORT_DRAFT.md (E6 table), docs/prereg_E4b.md (word list), docs/IS1_launch.md,
docs/is1.sha256, docs/verdicts/AB4_registration.md and docs/verdicts/PICK_E4B.md.
Date: 3 Dec 2026. Reviewer: a critic run as an AI agent by the authors.
No file under results/final, results/revalidation, results/baselines, data/ETT-small, data/illness or any vault was
opened or listed. The only numbers computed here come from E6 validation records and validation per-window files
(results/runs/E6/*/records, results/runs/E6/*/perwindow).

## What holds

* Test-row safety. run_arms.py trains through leaguetst.table.worker_main, whose loaders come from
  build_trainval_splits (data/trainval only, manifest digest checked, "test" refused with TestSplitLocked). It imports
  leaguetst.data's package (which can read a full CSV if called) but calls nothing that does. ratio_test.py imports
  leaguetst.eval.stats, whose package also loads rescore.py and numpy_model.py; neither reads anything but
  data/trainval. ratio_test.py reads only results/final/test_<id>/*.npy and refuses unless every saved file and the
  prereg are committed unchanged (ratio_test.py:144-150), as revin_twin_test.py does. results/test_access.log does not
  exist at 61499cc6.
* Recipe fidelity for the unchanged arm. recipe("ETTh1", 100, 100) equals the training dict of the E6 PatchTST/42
  records (Adam beta1 0.95, first-epoch factor 0.04, lr 1e-4, type3, batch 128, 100 epochs, patience 100). The
  committed patchtst42_paired model_config equals the E6 record's model_config, and patchtst42_revin_off differs only
  in instance_norm. Since E6's commit 140c1d20 the training path changed only by replacing build_model("patchtst", ...)
  with the identical PatchTST(ForecasterConfig.from_dict(...)) call; leaguetst/data, models/patchtst.py, models/revin.py
  and configs/patchtst42_etth1.yaml are unchanged. The worker writes the same records, ckpt/<arm>.pt with its sha256,
  perwindow/<arm>.npy and val.mse, which is what build_prereg_spec.run_entry registers and eval_test.preflight
  re-scores. The remaining differences from modal_app.final are operational: one process training both arms in
  sequence with 4 threads, against one process per arm with 1 thread on Modal.
* Design. Training PatchTST/42 itself in the same jobs on the same device answers E4b's backend lesson better than a
  3-seed bridge. The pair is tightly matched: at one seed both arms get the same batch order (torch.Generator(seed)),
  and, because RevIN holds no parameters and draws no random numbers (models/revin.py, patchtst.py:141), the same
  initial weights. An unselected RevIN-off PatchTST/42 is also the right probe of the risk recorded in docs/STATE.md
  (DLinear's validation advantage without RevIN did not hold on test).
* The ratio bootstrap (ratio_test.py:48-85) follows endpoint_bootstrap's scheme and draw order exactly, with a ratio
  of means in place of the difference. The Bonferroni level 1 - alpha/m over the prereg's comparisons is at least as
  strict as Holm, as stated.

## Blocking items

B1. The registered smoke cannot run, and it does not check what can sink the test.
(a) docs/RQ3_control_registration_2026-12-03.md:40-41 registers "one task at 1 epoch". run_arms.py:43-46 and :67 give
the spec's epochs priority over --epochs, and configs/rq3_control_etth1.json fixes 100, so the smoke can only run at
1 epoch through an uncommitted spec or a code change (tests/test_run_arms.py:48-51 asserts this priority).
(b) eval_test.py:81-101 refuses the whole single evaluation, primary comparisons included, if any registered
checkpoint misses its validation MSE by more than 1e-6. The E6 dry run passed 328/328 on A10/A10G (worst 9.0e-08,
docs/verdicts/verifier_overall_2026-11-28.md:62); nothing shows the same for H100 checkpoints.
Fix: commit and pin the smoke's own spec (or a --smoke flag), and preferably run the smoke as one full 100-epoch task
under E6C_smoke, which also gives a measured SU per task for the projection in section 4 (state the formula). Register a
validation-only dry run of eval_test's NumPy re-score (data/trainval, no vault) on the smoke checkpoints before the
array is submitted, and on all 80 checkpoints before final_v2 is built, with the rule for a miss: the control pair is
left out of final_v2 and reported as failed, never retrained or re-registered.

B2. Failed, missing, inclusion, deadline and budget rules are incomplete (registration section 6, lines 70-72; plan
section 3, "optional").
* "Failed" covers only a Python exception written to failed/. A task killed by Slurm (time limit, node failure,
  preemption) leaves neither a record nor a failed file, so "missing" is undefined. A node without a usable GPU makes
  both arms "fail" at once, and "not retried" would then drop a seed for an infrastructure fault. A run with diverged
  true is not addressed. Define each case, for example: scheduler or node fault before both records exist,
  resubmitted once with the same command and logged; exception or divergence in training, failed and not retried.
* "Dropped from the paired readings": test 1 as written is unpaired, and ratio_test.load_arm (ratio_test.py:93-95)
  raises on any (horizon, seed) file that is absent. Register that final_v2 lists only seeds complete in both arms at
  all four horizons.
* Inclusion: state that once the array is submitted both arms enter final_v2 whatever the validation reading shows,
  unless a registered rule above fires. As written, Phase 1 being "optional" leaves room to drop the arm after its
  validation is seen.
* Deadline: none is given. Register a date and time by which E6C is collected and final_v2 committed. If it is
  missed, the test runs on final_v1 unchanged and the control is reported as not run.
* The 600 SU "hard cap" has no mechanism after the smoke. Set a per-task --time limit so that 40 tasks at that limit
  cannot pass 600 SU at 144 SU/h (the H100 billing in results/is1/jobs/*.sacct), or check the budget between blocks
  as IS1 does. State what happens to tasks that land on another GPU type mid-array.

B3. Pinning is not specified enough (registration lines 34-36). The sha256 file is "written with the launch commit",
so it pins whatever exists at launch, not what was registered at 61499cc6. The list leaves out files on the training
path: leaguetst/data/*.py (loaders and split borders), leaguetst/utils/*.py (set_seed, save_state_dict, githash),
leaguetst/search/feasible.py and space.py (INPUT_LEN, BUDGETS), scripts/run_local.py (imported for git_hash),
data/trainval/MANIFEST.json, the Slurm job file, and the code for test 1 and the validation readings. The software
environment is not named, although initial weights are drawn on the CPU and are the same across devices only under
the same torch build. That makes the backend offset in section 2 paired by seed only if the cluster runs torch
2.15.0, as E6 did. Fix: write docs/rq3_control.sha256 from the registration commit with the full list, add a test
like test_no_pinned_file_changed, make each task refuse on a mismatch, commit the job file generated and tested as
docs/is1_sbatch is, and register the environment (IS1's torch 2.15.0 tarball or equivalent), recorded per task.

B4. Registered test 1 has no code, and its pairing contradicts the rest of the registration (registration lines
58-60). revin_twin_test.py:37 hard-codes the table_best twin and its base, so nothing computes test 1 for the new
arms. The validation reading is "paired by seed" (line 53), test 1 uses A23's unpaired relabelling, and ratio_test
draws seeds independently per arm (ratio_test.py:74-75), although the two arms share batch order and initial weights
at each seed. Fix: choose and state one design for test 1. Either a paired sign-flip test
(leaguetst/eval/paired.py paired_permutation_test, exact over 1,024 flips), or A23's unpaired test kept for
consistency with A23, with that reason written down. Implement it in a committed, tested script that refuses
uncommitted inputs like revin_twin_test.py, and pin it with B3.

B5. The owner's path to final_v2 does not exist in code (plan lines 84-87 and 91).
* build_prereg_spec.py:53 keeps only rows with item "E6", so E6C arms cannot enter final_v2 without a change. The
  arms would be named patchtst42_revin_off_ETTh1 and patchtst42_paired_ETTh1 (build_prereg_spec.py:56), not the
  names in ratio_test.py:15 or the registration.
* scripts/owner_test_run.sh:36-40 and :79-89 hard-code final_v1, so "Diya runs scripts/owner_test_run.sh" would
  evaluate the withdrawn spec. report.py:363 defaults to final_v1. eval_test.already_opened (eval_test.py:71-74) is
  per id, so no code stops a read under both ids.
* The 80 checkpoints must come back from the cluster with their digests and be committed, as final_v1's 328 are.
* The registration records approval by Anirudh's session only. IS1 needed the owner's dated approval in docs/STATE.md
  before its first job, and docs/is1_sbalance_2026-12-03.txt records that Anirudh may not charge msai635-class.
Fix: list Diya's commits in order. (1) Her approval line for E6C's spend on msai635-class. (2) The build_prereg_spec
change, owner_test_run.sh and report.py for final_v2, with a refusal if results/test_access.log holds any entry and
the ratio_test and test 1 steps added. (3) The copied records, checkpoints and per-window files. (4) final_v2 and the
dated withdrawal of final_v1. Make "additive only" a test: final_v2 without the two new arms equals final_v1's arms,
comparisons, rank checks, alpha and bootstrap. The control never enters "comparisons", which would change eval_test's
Holm family for the primary.

B6. The readings over-claim (registration lines 10-12; plan lines 66-71). "If yes, RQ3's ETTh1 answer is the
normalisation choice; if no, the architecture contributes" contradicts line 66 ("No causal claim; 'consistent with
the normalisation choice' at most"). Test 1 asks "lower", not "gains the same". table_best differs from PatchTST/42
in five shape fields besides RevIN (patch 12 against 16, stride 12 against 8, 4 against 3 layers, 2 against 4 heads,
ff ratio 4 against 8). A "no" also fits a RevIN-off advantage that does not hold on the test months for any shape
(the DLinear risk), or an interaction. The only direct table_best against control reading is cross-device. The plan
adds "a clean design-choice result" (line 69) and "the gain there looks like the normalisation setting" (line 67), and
calls the ILI gap "architectural and training-setting" (line 70). Both ILI arms use the same recipe, and A23 bars
citing ILI validation wins as evidence. Fix: replace the mapping with a registered table of the four outcomes
(primary lower or not, crossed with control lower or not), each with fixed wording at most "consistent with". If
"gains the same" is to be read, register a rule on the two ratios. Delete or correct the three plan phrases.

B7. Phase 0's planning numbers misstate the registered rule, and its wording overstates the claim (plan lines 32-35,
46-53, 116-118).
* The quoted ETTh1 interval [0.913, 0.922] is a seed-only bootstrap. Run on the E6 validation per-window files,
  ratio_test.ratio_bootstrap as registered (two levels, blocks L + T, 4,000 resamples, seed 0) gives ETTh1 0.917,
  95% [0.894, 0.941], and at the registered level 1 - 0.05/2, [0.890, 0.944]. So even on the validation split, which
  is optimistic because table_best was selected on it, the upper end clears 0.95 by 0.006. ILI gives [0.897, 0.928]
  and [0.895, 0.931]. On ILI validation every horizon has fewer windows than its block length, so the window level is
  the identity there.
* The ratio of 4-horizon means is weighted toward T = 720. Per-horizon validation ratios are 1.010, 0.972, 0.922 and
  0.835 (mean of ratios 0.935). table_best is higher than PatchTST/42 at T = 96 on validation.
* A8 made this bootstrap supporting evidence because ETTh1 leaves few blocks (3 to 7 drawn per horizon here). The 5%
  claim rests on it alone.
Fix: replace the planning sentence with the two-level numbers and say plainly that the rule can fail on ETTh1 even
with no shrinkage. Word the outcome as "more than 5% lower 4-horizon mean test MSE", with the per-horizon ratios and
the post-hoc threshold disclosure in the same sentence. State that the claim rests on an interval A8 treats as
supporting only, or add a seed-level check (for example a one-sided seed permutation of table_best against 0.95 x
PatchTST/42). Calling the rule a "registered secondary" is honest only with that disclosure attached wherever the
claim appears.

## Non-blocking items

N1. ratio_test.py:109-111 and :154-155 compute and print more_than_5pct_lower for extra pairs, which are "reported
without a claim". The output key holm_claims (line 133) names a Bonferroni rule. Registration line 61 says "the Phase
0 rule" for the control pair. Say whether a 5% claim applies there (the code says no) and drop the flag for extras.
N2. Tests do not cover ratio_test.main's refusal on uncommitted files, a case where the 95% interval clears 0.95 but
the 1 - alpha/m interval does not, or the equality of ratio_bootstrap's draws with endpoint_bootstrap's.
N3. E6's PatchTST/42 ETTh1 arm is itself mixed: 25 runs on NVIDIA A10 and 15 on A10G, while table_best and its twin
are all on A10G. Report the backend offset by GPU type and note that the primary comparison is partly cross-device.
Write explicitly that patchtst42_paired never replaces patchtst42 in the primary or Phase 0 comparisons. A common
multiplicative backend shift cancels inside each ratio, not across ratios from different devices.
N4. No correction across secondaries is acceptable for readings labelled secondary, if the report lists the whole
family (A23 twin, Phase 0 on two datasets, control test 1, control ratio) beside each and none becomes a headline. The
5% reading is planned for deck and report wording, so name the family there.
N5. collect_runs.py:49-52 requires --profile, and --source with --no-download. Register the source label (for
example hpc:login-a:<folder>).
N6. Plan line 103 still says "Phase 1 arm trained ... Diya (Modal)", against the registration's H100 on login-a. Name
who launches.
N7. report.py:68 reads only item E6. Write the E6C validation reading (seed-bootstrap resamples, seed, level) before
the records are collected.
N8. "sits at PatchTST/42's level (ratio 0.999)" is equivalence wording without an equivalence test. Write "within
0.1% of PatchTST/42 on validation (descriptive)".
N9. run_arms.py does not check --horizon against BENCHMARKS (modal_app.final loops over them) or assert the GPU type.
Per IS1's 3 Dec preflight failure (docs/ISSUES.md), check torch.cuda.get_device_name in the task, not nvidia-smi
text.
N10. Registration line 63: name the interval for table_best against patchtst42_revin_off (ratio_test --pair, two
levels) and label it cross-device.
N11. run_local.git_hash marks dirty only leaguetst/ and configs/, not scripts/run_arms.py. The B3 pin covers it.

## What could not be checked, and why

* Anything on the test split: test window counts per horizon (how many blocks the ratio rule draws on test), and
  whatever results/final holds. Both are behind the hard rule. The absence of results/test_access.log was checked.
* Reproduction within 1e-6 for H100 checkpoints, the cluster environment and the job file. None exists yet.
* Whether 600 SU suffices. Only arithmetic was possible: billing=144 for an H100 allocation in results/is1/jobs, and
  an E6 PatchTST/42 ETTh1 median wall time of 108 s on A10/A10G.
* ratio_test.main's refusal path end to end, which needs committed results/final files.

## Test result

From the checkout: "/Users/anirudh/Machine Learning/LeagueTST/.venv/bin/python" -m pytest -q -p no:cacheprovider
tests/test_ratio_test.py tests/test_run_arms.py tests/test_is1.py: 33 passed in 14.25 s, exit 0. The working tree was
clean afterwards.

Verdict: ACCEPT after the blocking items are fixed
