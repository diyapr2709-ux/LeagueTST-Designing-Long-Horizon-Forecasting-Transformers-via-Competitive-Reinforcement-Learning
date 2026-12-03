# RQ3 test plan: can the registered test show the space's best config more than 5% below PatchTST/42?

Draft written on 3 Dec 2026 by Soumitra's session, for Diya (owner of prereg/ and the single test evaluation) and
Anirudh (critic pass, deck). Nothing here has run. No test row has been read. The owner commits the addendum; this
file is the proposal.

## 0. The frame

The registered test comparison (prereg/final_v1.json, 27 Nov; docs/PLAN.md A23) asks only whether table_best's mean
test MSE over the four horizons is lower than PatchTST/42's. It has no magnitude claim. A "more than 5% lower" claim
can be made only if its rule is registered before the test split is opened, and the test split is read once. There is
no second attempt: if the test gap is under 5%, the result is the gap that was measured. This plan does not raise the
gap; it makes the 5% question answerable and adds the one control that says what the gap is made of.

## 1. What exists

* Arms (10 seeds x 4 horizons each): patchtst42 and table_best on both datasets; table_best_revin_on on ETTh1.
  Checkpoints trained on Modal A10/A10G (item E6), validation MSE registered per run; eval_test.py refuses unless
  every checkpoint reproduces it within 1e-6.
* Primary endpoint: mean exact test MSE over the four horizons; seed permutation test and a two-level bootstrap
  (seeds, then window blocks), Holm over the two datasets, alpha 0.05.
* Secondary, already registered (A23, scripts/revin_twin_test.py, pinned 29 Nov): on ETTh1, is the RevIN-on twin
  lower than table_best? One-sided seed permutation; whichever arm is lower is reported, no swap.
* Rank checks (A7): 64 E3b configs per dataset, validation against test Spearman.
* Validation picture (docs/REPORT_DRAFT.md, E6; means over 10 seeds):

| dataset | PatchTST/42, 4-horizon mean | table_best | ratio | RevIN-on twin of table_best |
|---|---|---|---|---|
| ETTh1 | 1.0514 | 0.9644 | 0.917 | 1.0505 (ratio 0.999) |
| ILI | 0.2182 | 0.1989 | 0.912 | not run (ILI's table_best already has RevIN on) |

  Planning arithmetic, not a result: the session computed the per-seed endpoint from the E6 ledger rows (validation
  only) and a 4,000-resample seed bootstrap of the ratio of means: ETTh1 0.917 [0.913, 0.922], ILI 0.912
  [0.897, 0.928]; every one of the 20 per-seed ratios is below 0.95. The registered script regenerates whatever is
  reported.
* Known risks, recorded before any test evaluation (docs/STATE.md): table_best was selected on the same validation
  windows it is scored on here, so the validation gap is optimistic; on ETTh1, DLinear (no RevIN) also had lower
  validation but higher test MSE than PatchTST/42, so validation selection on ETTh1 may favour configs that do worse
  on the test months. A23's month-by-month prediction (the RevIN-off advantage holds in all four validation months)
  is committed.

## 2. Phase 0: register the 5% rule (no GPU; owner's commit)

Addendum to prereg/final_v1.json and docs/PLAN.md, dated, before any test row is read. Draft text:

> Secondary magnitude test, per dataset. R = (mean over seeds and horizons of table_best's per-window test MSE) /
> (the same for PatchTST/42), with the two-level bootstrap of eval_test.py (seed rows per arm, then one circular
> window-block resample per horizon shared by both arms; 4,000 resamples; seed 0). "More than 5% lower" is claimed
> for a dataset only if the interval of R lies entirely below 0.95 at level 1 - 0.05 / 2 (the two datasets;
> Bonferroni, at least as strict as Holm); the 95% interval is reported beside it. The primary comparison (difference below zero) is unchanged and remains the primary. Whatever the interval shows is
> reported: above 0.95, straddling it, or below it. The threshold 0.05 was chosen on 3 Dec 2026 after the validation
> means of the E6 arms were seen (docs/REPORT_DRAFT.md) and before any test row existed; the validation ratios were
> 0.917 (ETTh1) and 0.912 (ILI).

Code: scripts/ratio_test.py, built like scripts/revin_twin_test.py (reads only the saved per-window files under
results/final/test_<id>/, refuses unless they and the prereg are committed unchanged, imports nothing that can open
the test split), with a test on synthetic arrays; its sha256 goes in the addendum. Written and committed before the
test; verifier re-scores it afterwards from the same files.

## 3. Phase 1 (recommended, optional): one control arm before the test

Superseded on 3 Dec by section 7 and docs/PLAN.md Amendment A35 with its addendum 1 (backend, bridge seeds,
item, statistic, fallback, outcome wording).

PatchTST/42's own shape with instance normalisation off, on ETTh1: patch 16, stride 8, 3 layers, 4 heads, width 16,
ff ratio 8, dropout 0.3, instance_norm false; 10 seeds x 4 horizons; the audited recipe, nothing tuned. The shape is
outside the table's grid (ff ratio 8, stride 8 with patch 16), so this is a new training run, not a lookup.

Why: on ETTh1 the RevIN-on twin of table_best sits at PatchTST/42's level (ratio 0.999), so the gain there looks like
the normalisation setting. This arm asks the converse: does PatchTST/42 itself gain the same when RevIN is switched
off? If yes, RQ3's ETTh1 answer is "the normalisation choice, about 8% on validation", a clean design-choice result;
if no, the architecture contributes. Either way it is reported. On ILI no such arm is needed: table_best already has
RevIN on, so the ILI gap is architectural and training-setting (ff ratio 1, 4 layers, patch 24 / stride 12 against
PatchTST/42's ff ratio 8, 3 layers, patch 24 / stride 2).

Registered reading: secondary, one-sided seed permutation (H1: the RevIN-off PatchTST/42 is lower than PatchTST/42
on the 4-horizon test mean), and its ratio interval as in Phase 0, listed beside the others, no multiplicity
correction across secondaries (stated). table_best against this arm is descriptive only.

Backend (design approved by Anirudh's session, 3 Dec): H100s on the academic Slurm cluster, login-a, with PatchTST/42
itself retrained at the same 10 seeds x 4 horizons in the same jobs (patchtst42_paired), so the registered reading
compares arms trained on one device; the E4b replication check found backend effects as large as the effects tested,
and a 3-seed bridge would estimate that offset with about as much noise as the effect. 80 runs, hard cap 600 SU.
Registration text: docs/RQ3_control_registration_2026-12-03.md; runner scripts/run_arms.py (scripts/run_local.py is
pinned and stays unchanged).

Spec: new arms need trained checkpoints with registered validation MSE, so the spec is rebuilt as final_v2 with
scripts/build_prereg_spec.py (same primary comparisons, same rank checks, the new arm added), final_v1 is withdrawn
in the same dated amendment, and the test runs on final_v2. Additive only: no arm, comparison, endpoint or seed of
final_v1 changes.

## 4. Phase 2: the test, once

1. Diya runs scripts/owner_test_run.sh (K0 vault, preflight, evaluation, commit); the E6 checkpoints exist, so this is
   minutes of scoring, not training.
2. From the committed per-window files: eval_test.py --analyze-only, revin_twin_test.py, ratio_test.py.
3. Verifier re-score from the same files; critic; verdict file docs/verdicts/E6_test.md ending with the critic's line;
   scripts/report.py regenerates the test section.

## 5. Order and time

| step | owner | time |
|---|---|---|
| ratio_test.py + test, committed | Soumitra's session | 2 h |
| Phase 0 addendum text, critic pass, owner commit | Anirudh (critic), Diya (commit) | half a day |
| Phase 1 arm trained, collected, spec rebuilt as final_v2, committed | Diya (Modal) | 2 h GPU + 2 h |
| test evaluation | Diya | under 1 h |
| analyses, verifier, critic, verdict, report | all three sessions | half a day |

About 1.5 days with Phase 1, under 1 day without. Neither feeds the 4 Dec deck, which says "validation only, test not
run".

## 6. Not in this plan

No recipe change for any arm; no horizon or seed chosen after a result is seen; no second test read; no wider search
space before the test (A16 would add a new selection effect, and a longer-lookback winner would have to be compared
with PatchTST/64, not /42). The deck and the report use the registered wording for each outcome:

* interval below 0.95 on a dataset: "more than 5% lower test MSE than PatchTST/42 (registered secondary)";
* lower but the interval reaches 0.95: "lower test MSE than PatchTST/42; the 5% margin is not shown";
* not lower: reported as such, with the validation-to-test rank check beside it.

## 7. Changes before the run, 3 Dec 2026 (Diya's session; no RQ3C value existed)

* Backend: the owner chose Zaratan H100 (zrun, agent arch), not Modal A10G. The arms run as item RQ3C, separate from E6;
  final_v2 adds them with scripts/build_prereg_spec.py --items E6,RQ3C.
* Bridge at 10 seeds (2021 to 2030), not 3: the registered RevIN-off reading is against the same-device PatchTST/42
  (patchtst42_bridge), paired by seed; the H100-to-A10G offset (bridge minus E6's patchtst42) is reported descriptively
  per horizon. Reason in docs/PLAN.md Amendment A35.
* Driver: scripts/rq3_control_run.py, one process per horizon, because scripts/run_local.py is pinned by docs/e4b.sha256
  and docs/is1.sha256 (the 3 Dec change to it broke tests/test_is1.py::test_no_pinned_file_changed; the pinned file is
  restored and the arm functions moved, tests with them) and because the cluster's Python environment imports once per
  process (143 s cold from scratch storage).
* Registration text: docs/PLAN.md Amendment A35; digests docs/rq3c.sha256. Phase 0 (scripts/ratio_test.py, the 5% rule)
  and Phase 2 are unchanged and stay with their owners.

## 8. Note, 3 Dec 2026 (critic docs/verdicts/RQ3C.md, non-blocking)

Section 7's "H100-to-A10G offset" and "paired by seed" are superseded by docs/PLAN.md A35 addenda 1 to 3: the arms ran on
MIG 1g.5gb slices (addendum 3), the offset is the same-device bridge minus E6's PatchTST/42 (25 A10 and 15 A10G runs),
and the registered statistic is the unpaired one-sided exact permutation ("paired by seed" means only that both arms use
seeds 2021 to 2030).
