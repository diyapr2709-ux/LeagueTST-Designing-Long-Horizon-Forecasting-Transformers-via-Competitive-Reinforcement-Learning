# Critic verdict and judge's rulings: draft registrations RQ3X (A40) and RQ2-LCB (A41)

8 Dec 2026. Hostile, NeurIPS-standard critic and judge for the draft's open points. Read-only: no repository file
edited, no job, no API call, no shell held open. Repository at main 91a09fe0 (external pipeline merged).

Read: CLAUDE.md; docs/STATE.md (two top entries); docs/PLAN.md (Settings, GPU budget, A23, A24 and addenda, A35 and
addenda 1 and 4, A24 addendum 4, A37 to A39, the owner decisions of 5 Dec); docs/verdicts/RQ1_attempt4_plan.md (all);
docs/web_research_RQ23_2026-12-05.md (all); docs/caveat_audit_2026-12-05.md (RQ2, RQ3 and pipeline rows);
docs/external_tables.md; configs/external_tasks.json; results/external/specs/XT_PILOT_s2021.json (configs, split and
task block only); code only in leaguetst/external/{table,jobs,split,tasks}.py, leaguetst/table.py,
leaguetst/eval/stats.py, leaguetst/search/replay.py, scripts/e5_referee.py, scripts/fidelity.py, scripts/report.py
(captions); configs/patchtst42_{etth1,ili}.yaml; docs/REPORT_DRAFT.md (E5 captions); docs/prereg_E4b.md (budget line);
/Users/diyap/leaguetst_external/README.md (lookup table); the draft
/Users/diyap/leaguetst_sessions/work/registrations_RQ3X_RQ2LCB_draft.md; work/verify_rq1_plan.md (lookup paragraph).
Checked by running code on the committed config only: split_digest(configs/external_tasks.json split) at 91a09fe0 is
4f6adb0ae9a15b9be438a8eb0e401244c434ea3869630f01b234f39219932d86, equal to the XT_PILOT spec's pinned digest.

Not opened: anything under data/ (not even data/trainval/MANIFEST.json); results/runs/, results/zaratan/,
results/final/, results/revalidation/, results/e5/ and every results/external/ output except the pilot spec; every
task folder, task manifest and trainval.npy; /Users/diyap/leaguetst_external/raw/ and logs/lookup/*.json (file names,
sizes and times listed only); every LCBench file. No external table value, task value or LCBench value was read.

Numbers below are exact combinatorics, constants from the draft or code, or planning arithmetic from public row counts,
each labelled; none is a result and none may enter docs/ or the report (rule 5).

---

## 0. Verdicts in brief

* **RQ3X: REVISE.** The design is the right one (one task per family by a value-blind rule, PatchTST/42's own contrast
  at ten seeds and 100 epochs as the claim-bearing item, family as the unit, an honest power statement, later rows
  read once by inference). Fourteen blocking defects, none fatal: the interval is described as paired by seed when
  the registered function resamples seeds per arm; the cap-share definition differs from the project's; the half
  refusal can kill the primary over a descriptive item; the verifier's read bypasses the one-door loader; the Jena
  time mapping is not implementable as written; the tie-break inside a family is name order chosen by people who know
  L21's PEMS direction; the hierarchical model is left as a post-value fork; pilot records and their checkpoints have
  no precedence or retention rule; nothing stops a later task build from swallowing a registered later segment; the
  RL firewall misses RQ3X's own ledger items; the isolation arithmetic ignores forward fill across a block start; the
  stage-T analysis can be read before final_v2's free choices are committed; the R9 cap has no number; and the
  "May write"/"May not write" lists miss four misreadings. Replacement texts in section 1.8.
* **RQ2-LCB: REVISE.** Zero-GPU, well-aimed, correctly powered. Seven blocking defects: two readings turn a
  non-rejection into an equivalence ("lose as much", "no drop"); the "May write" sentence lets a point estimate
  choose "lower | higher" without a rejection; TPE and RE in the unit cube are underspecified at the step that
  matters (what the optimiser is told after a snap); budget 50 makes RE 40% random initial population and does not
  match E5's budget-100 searches; id order and the epoch-index failure are unspecified; and the "no LCBench value has
  been read" premise must be disclosed, not asserted (fetch-time stats files exist, and attempt 4's code names LCBench
  tables among its training tables). Replacement texts in section 2.3.
* Both become ACCEPT when the replacement texts are applied verbatim. The two OWNER-ONLY items (section 5) do not
  block the commit: the texts below say what each registration does until the owner rules.

---

## 1. RQ3X (draft A40)

### 1.1 Implementability and ambiguity

1. **Interval description is wrong (blocking).** Per family item 1 calls the interval "paired window-block" and
   defines d as the mean over seed pairs. leaguetst.eval.stats.endpoint_bootstrap draws `sa` and `sb` independently:
   seeds are resampled per arm, windows in blocks shared by both arms. That is A35 addendum 1's design ("resamples
   seed rows per arm independently"), which is conservative for same-seed twins, but the text must say it, and d, r,
   the interval and the sign-flip must all use only the seeds complete in both arms.
2. **Short-task degeneracy (blocking, disclosure).** `_block_index` clips the block to the number of windows. With
   blocks L + T = 128, every short task whose validation segment has at most 128 windows (by public row counts: most
   of jena weekly, electricity daily, traffic daily, Australian weekly, NN5, Beijing daily) gets a rotation, not a
   resample: the interval then carries seed variance only. Long tasks get about four blocks (A36's caveat). Keep L + T
   (the project's convention; changing it now is a fork) and print the flag.
3. **Cap-share definition (blocking).** Item 2 says "the share of runs that ran all 30 epochs (A23 item 1's cap
   check)". The project's definition (scripts/report.py, E8 caption) is "runs whose best epoch is the table's 30-epoch
   cap". Use that one.
4. **Half refusal (blocking).** Refusal 2 refuses the whole later reading when either half has fewer than 30 windows.
   Halves are descriptive; the primary must not die over them. Also state that windows whose target straddles the
   midpoint belong to neither half.
5. **The one door has a side door (blocking).** The verifier "re-scores with its own code (nothing under scripts/
   imported)", so its later read would not pass through leaguetst/external/later.py's log and counter. Make the
   verifier load later rows only through that loader (as it may load models through leaguetst.models), and allow one
   logged scorer relaunch, or a scorer crash will force a refusal.
6. **Jena time mapping (blocking).** "From the first and last timestamps ... with a margin of one day" does not say how
   a row index becomes a time. Section 1.8, X5, gives a conservative mapping with no date parsing.
7. **Forward fill across a block start (blocking).** tasks.fill_kept computes `forward_fill(values[:end])[offset:end]`:
   a task's first kept rows can carry values from rows before its block. R3 must count, for an ffill task, every row
   from its file start (after the leading drop) to its val_end as "used", not only [offset, offset + val_end).
8. **Family selection inputs (blocking).** make-task --dry-run prints shapes, channels, missing counts and content
   maxima; it does not promise the block fields, and a built task's MANIFEST.json also holds train_stats. The families
   script must read the block fields from R3's metadata function only.
9. **Pilot records and their checkpoints (blocking).** XT will very likely re-run the 74 pilot configs on the pilot
   tasks (run_task_entries skips records only inside its own out_dir), so two seed-2021 records can exist for one
   config; there is no precedence rule, which is a value-choosable fork. R4 lists XT, RQ3X_S296, RQ3X_Y16 and
   RQ3X_PT42 for checkpoint retention but not XT_PILOT, and jena_roof_weekly_short (a pilot task) is the likely Jena
   family task. The group quota cleanup of 7 Dec shows checkpoints can be deleted on Zaratan for space.
10. **Later-row builder input (minor, folded into X9).** R1 checks against "X's committed trainval.npy"; task folders
    are not committed. The digest to match is the values digest the XT spec pins.
11. **CPU path and tolerance (blocking).** "Inference on the Mac CPU in strict float32" does not name the code path,
    and an absolute 1e-6 tolerance (A35 addendum 1's, set for ETTh1 MSE below 1) can fail a whole family systematically
    on tasks whose MSE scale is larger, and a systematic failure would refuse the family's later items for a reason
    unrelated to the question. Fix both now, before any value.

### 1.2 Statistics and power

* Every power number checks: sign test n = 8, only 8 of 8 (two-sided 2/256 = 0.0078; 7 of 8 is 18/256 = 0.070);
  n = 7, 0.0156; n = 6, 0.031; n = 5, 0.0625; Clopper-Pearson lower bound for 8 of 8 is 0.025^(1/8) = 0.631;
  Wilcoxon n = 8: minimum 0.0078, W of 3 or less gives 10/256 = 0.039 and W = 4 gives 14/256 = 0.055; n = 5, minimum
  0.0625; ten seed pairs give 1,024 sign-flips and a floor of 0.002. Correct and honestly stated.
* What the primary means. A sign test against 1/2 tests "validation signs carry no information about the next
  period". Agreement is near certain where the contrast is large against seed and window noise and near 1/2 where it
  is small, so A mixes effect size with stability. Add, descriptive and printed beside A, the agreement count split
  by whether the family's validation sign-flip p is at most 0.05 (X8). No new test.
* Two looks. Stage T computes a five-family A and stage H the eight-family A. Say which is registered (stage H's;
  stage T's is interim and labelled) so nobody quotes the better one.
* Hierarchical model (blocking). "Run only if the owner approves its dependency" leaves the decision open after the
  values exist: a fork. With at most eight families, Corani et al.'s posterior over a new family is driven by its
  prior; it adds a Stan dependency and a probability that readers will take as a prediction. Drop it now (X10).
* Shift moderator: two-sided, descriptive, training rows only (L26), correct. The "May not write" list must ban the
  moderator sentence it invites (X15).

### 1.3 Leaks before registration; test-period rows

* No ETTh1 or ILI test row is touched: the content check reads data/trainval only, ETTh2 and ETTm2 are out of every
  output, and no clause opens results/final/. Correct.
* families.json is computed from metadata (block fields, file lists, per-file timestamps). Correct, provided item 8
  above is applied.
* XT_PILOT. Its `check` reads best_val_mse for finiteness without display (allowed). `cost` prints each task's mean
  epochs, a function of early stopping, and therefore of the validation curves of the instance-norm-on half on three
  tasks; it bears on item 2's cap share. The committer must record whether it was displayed (X12).
* The external "later segment" is the pipeline's own test split (TestSplitLocked, test_rows_not_written). Reading it is
  allowed by the 5 Dec owner decision; whether rule 1 covers only ETTh1's and ILI's test split is OWNER-ONLY
  (section 5). Until the owner writes that line, R1 builds nothing (X13).
* Per-window later errors under results/rq3x/later/perwindow/ sit in the working tree where attempt-4 developers work.
  They are not rows, but they are later-period outcomes. Keep them in the later root, outside the repository (X11).

### 1.4 Does the isolation rule keep later rows unseen by RL and by the XT training tables?

Yes for the tasks and specs that exist, with three holes:

1. Forward fill across a block start (1.1 item 7). Closed by X5.
2. Future builds. split_digest covers the `split` section only. A later edit to a task's block_seed, channel_seed or
   aggregation in the `tasks` section leaves the digest unchanged; a rebuilt task and a new spec could then put a
   registered later segment into a training table. attempt 4's "more data" front makes this plausible. Closed by a
   make-task refusal keyed on families.json (X9, R8).
3. RQ3X's own records. R8 refuses paths under results/rq3x/ and the later root, but RQ3X_Y16 and RQ3X_PT42 records go
   to results/external/ledger.jsonl, which the RL table builder reads. Yardstick records on training-side tasks are
   extra-seed grid values; on held-out tasks they are held-out table values. Closed by an item-level refusal (X9).

With these, X's later rows are in no task's train or validation rows, hence in no table of any item, hence never in an
RL input; the later store never leaves the Mac; zrun's scan refuses later files on Zaratan. Planning check from public
row counts (not values): same-file siblings are complementary (exactly one of electricity_long and
electricity_daily_short is isolated, likewise for Traffic and Australian demand, decided by the long task's seeded
offset; traffic_long is isolated in roughly one offset draw in five); pems03_long, pems08_long and oikolab are
isolated as sole readers; jena_roof_weekly_short is the only Jena task whose later rows (mid-2021 onward) lie outside
2010 and 2020. So all eight counted families likely have a later reading: n_L = 8.

### 1.5 Can anything be read as bearing on A23, A7, A38 or RQ3C?

The fences are mostly right ("cannot say", no RQ3X number in the test section). Three gaps:

1. Order. If stage-T values are displayed before prereg/final_v2.json is committed, they can inform the free choices
   still open in that commit (whether Phase 0's 5% rule is registered, whether and when the test runs). RQ3C is an
   instance-norm reading. Stage T must wait for the final_v2 commit or a dated owner decision (X7).
2. Inference chain. The natural misreading is "validation signs usually hold (or reverse) on the next period, so
   ETTh1's will (or will not) on test". Ban any base rate, probability or expectation applied to ETTh1, ILI, A7, A23,
   A38 or RQ3C, and "period-specific" as a finding (X15).
3. Traffic calibration. A separate Traffic run is read against the published Table 11 direction; the published
   ETTh1 test direction is the same sign, so a disagreement on Traffic validation invites "the project's recipe
   reverses published test directions, so ETTh1's test will reverse". With five protocol differences (seven of 862
   sensors, a block, the pipeline's split, ETTh1's PatchTST/42 width rather than the paper's Traffic width,
   validation not test), neither outcome is attributable. Not run separately (ruling 4).

### 1.6 Forking paths given what the designers know

* Known before this draft: ETTh1's validation pattern (off lower in 1,183 of 1,184 twins at 30 epochs, on-runs at the
  cap), the published directions (L13 Table 11: Traffic on-lower and large; L21: instance normalisation degraded on
  PEMS; L22, L23: usually helps).
* Name order inside caltrans_pems picks pems03_long over traffic_long. The drafter knew L21 (PEMS off-favouring) and
  L13 (Traffic on-favouring) when writing a rule whose outcome was foreseeable. The literature alternative (prefer
  Traffic) is equally informed and in about four draws in five would land on a Traffic task with no later reading.
  Replace the name tie-break with a seeded draw at a seed fixed by the project's date convention (20261205 split,
  20261206 pilot, 20261207 yardstick, so 20261208). I did not compute the draw.
* "Long before short" is motivated (E8's setting is T = 336; more later windows) and value-blind. Keep.
* 100 epochs for PatchTST/42 removes the cap confound that favours ETTh1's sign: the conservative choice. Keep.
* Exchange out of the count was fixed before any value and is principled (L13, L14). Keep, and do not revisit to buy
  power (8 of 9 would reach 0.039).
* The hierarchical-model approval and the "owner sets the cap" clauses are the two open forks. Closed by X10 and R9.

### 1.7 "May write" and "May not write"

* May write #1 says "[k1] intervals lay above 0": of what? Say "of on minus off (off lower)".
* Twin and Spearman sentences need "one seed, 30-epoch cap" every time.
* Missing bans: base rates applied to ETTh1 or the registered test readings; moderator sentences; single-family
  findings about a public dataset (each task is at most seven channels of one block); RQ3X stability values beside
  ETTh1's A38 values.

### 1.8 RQ3X replacement texts (apply verbatim)

**X1. Header line.** Replace "(draft of 8 Dec 2026; to be committed before any external table value other than the
XT_PILOT cost and completeness checks is read, before the full external-table set XT is submitted, before the owner's
single test evaluation (final_v2), and before any RQ3X code or job)" with:

> (8 Dec 2026; committed before the full external-table set XT is submitted, before any external table value other
> than XT_PILOT's pass checks and SU is displayed, before prereg/final_v2.json is committed, and before any RQ3X code
> or job. The external pipeline is on main from 91a09fe0; the split digest below is the one XT_PILOT_s2021.json pins.)

**X2. Families, item 1, second sentence onward.** Replace "to the task manifests' block metadata (offset, rows,
train_end, val_end, aggregate_rows, leading rows dropped, file list; make-task --dry-run gives the same metadata with
no statistic of the rows) and to the external MANIFEST.json's per-file first and last timestamps. No table record, no
trainval.npy and no later row is opened." with:

> to the block fields that R3's metadata function returns for each task's TaskSpec (offset, rows, train_end, val_end,
> aggregate_rows, leading rows dropped, fill rule, file list; the same code path as make-task, writing no rows and
> returning no statistic of any row), and to the external MANIFEST.json's per-file first and last timestamps and row
> counts. No table record, no trainval.npy, no later row and no task manifest field other than these is opened
> (train_stats, missing and content_check are never read by this script).

**X3. Families, item 2.** Replace the whole item with:

> 2. Within a group, candidates are its tasks ordered by (a) isolated later segment (defined below) before
>    non-isolated, (b) long shape before short, (c) among the candidates tied on (a) and (b), the order
>    numpy.random.default_rng(20261208).permutation(m) gives to those m candidates sorted by name (a fresh generator
>    for each group). The family's task is the first candidate whose train-and-validation build passes every guard,
>    the content check and the missing-data cap. A later-row failure (Refusals, item 2) refuses that family's later
>    reading and never moves the family to another task. If no candidate is isolated, the first candidate by (b) and
>    (c) is chosen and its later reading is a registered refusal; its validation items still count.

**X4. Families, item 8.** Replace "(the task per family, every candidate's isolation computation, every refusal with its
reason, the split and manifest digests, the git hash)" with:

> (the task per family, every candidate's isolation computation with the row intervals used, the (c) permutation per
> group, every refusal with its reason, the split digest, each task's TaskSpec entry as committed in the tasks section
> and its SHA-256, the later segment of every chosen task in source-row coordinates, the git hash)

**X5. Later segment, Definition and Isolated.** In Definition, replace the "Halves (descriptive)" sentence with:

> Halves (descriptive): later-1 holds the windows whose whole target lies in the first floor((B - val_end) / 2)
> later rows, later-2 those whose whole target lies in the remaining later rows; a window whose target straddles the
> midpoint belongs to neither half. Targets never overlap across halves; inputs may.

Replace the "Isolated:" bullet with:

> * Isolated: X's later segment shares no source row with the rows used by any other task in
>   configs/external_tasks.json (any side; ablation and excluded tasks included). A task's used rows are its train and
>   validation rows in source-row coordinates, extended back to its file start after the leading drop when its fill
>   rule is ffill (tasks.fill_kept carries values from before the block offset). (i) For tasks reading a common file,
>   by row arithmetic from the block fields (file order, leading rows dropped, aggregate_rows, offset, borders).
>   (ii) For the one cross-file same-series pair, weather_jena/weather.csv against the jena_roof_raw files (both the
>   MPI-BGC Jena roof station, README), each source row is mapped to a time as its file's first timestamp in the
>   external MANIFEST.json plus 10 minutes times its row offset in that file; when a file's row count differs from
>   (last - first) / 10 minutes + 1 by more than 144 rows, every row of that file takes the file's whole [first,
>   last] span; two row sets share rows when their time spans, each widened by one day on both sides, intersect.
>   Metadata only: no timestamp column is read and nothing is joined (README decision 1). Tasks from different
>   sensors or stations (Traffic, PEMS03 and PEMS08; Beijing's two stations) share no source row; their overlap in
>   calendar time is disclosed.

**X6. Later segment, Use.** Replace "Each family's later rows are read by the scorer once and by the verifier once; the
loader refuses any other read." with:

> Later rows are loaded only through leaguetst.external.later's loader, by the scorer (rq3x_later.py) once and by the
> verifier once; the verifier may import that loader as it imports leaguetst.models, and everything else in its
> re-score is its own code. A scorer run that fails before writing its output may be relaunched once at the same
> commit with --relaunch naming the failed run's log line; the loader refuses any other read.

**X7. Order, Stage T bullet.** Replace "are scored and analysed once, when every one of them has its records or a
registered refusal." with:

> are scored and analysed once, when every one of them has its records or a registered refusal, and not before
> prereg/final_v2.json is committed or the owner records a dated decision that it will not be committed first. Until
> then no XT s296, RQ3X or later value is displayed to anyone (automated pass checks and SU excepted); if any XT s296
> value is displayed for another purpose before then, the final_v2 commit records it. Stage T's five-family A is
> interim and labelled "training-side families only"; the registered primary is stage H's A, or stage T's if stage H
> never runs.

**X8. Runs and per-family items.** (a) In "Runs per family" item (a), after "otherwise from item RQ3X_S296." add:

> For each config, the seed-2021 record used is XT's when XT holds one, otherwise XT_PILOT's, otherwise RQ3X_S296's;
> never chosen by value. Where XT and XT_PILOT both hold a config, XT_PILOT's best_val_mse is used only for a printed
> determinism check (absolute differences, descriptive). XT_PILOT's records are used only if leaguetst/table.py,
> leaguetst/training/, leaguetst/models/, leaguetst/utils/ and leaguetst/external/{table,tasks,readers}.py are
> identical between its commit and XT's (git diff empty); otherwise those configs come from XT or RQ3X_S296.

(b) Replace Per family item 1 with:

> 1. PatchTST/42 contrast on validation, over the seeds complete in both arms: d = mean over seed pairs of (on minus
>    off); r = d / mean of off; a window-block interval by leaguetst.eval.stats.endpoint_bootstrap (one horizon; the
>    records' per-window validation files, SHA-256 checked; blocks L + T; 4,000 resamples; seed 0; 95% two-sided
>    percentile), as A35 addenda 1 and 4: windows are resampled in blocks shared by both arms and seeds are resampled
>    per arm, so the interval is paired by window, not by seed. Where the segment has no more windows than L + T, the
>    window resample is a rotation and the interval carries seed variance only; it is printed with that flag. Exact
>    two-sided sign-flip permutation over the seed pairs (2^pairs relabellings; 1,024 at ten). Positive d means off
>    lower, ETTh1's validation sign.

(c) In Per family item 2, replace "per instance_norm half, the share of runs that ran all 30 epochs (A23 item 1's cap
check)" with "per instance_norm half, the share of runs whose best epoch is the 30-epoch cap (the 'runs at the cap'
of E8's caption)".

(d) In Per family item 4, replace "inference on the Mac CPU in strict float32, validation re-scored on the same path so
that both segments come from one device and one code path:" with:

> inference on the Mac CPU (torch, float32, leaguetst.models.PatchTST loaded from the checkpoint, windows in order,
> complete batches, no drop_last), validation re-scored on the same path so that both segments in this item come
> from one device and one code path (items 1 to 3 use the records):

and add at the end of item 4: "Printed beside A (descriptive): the agreement count among families whose validation
sign-flip p is at most 0.05, and among the others."

(e) Add Per family item 6:

> 6. Validation split-half, A38's construction on X's validation windows from the CPU validation arrays: Spearman
>    between the two halves' per-config means over the 296 configs and within each instance_norm half. Descriptive,
>    printed beside the later Spearman for every family; the family's only stability item when its later reading is
>    refused or not run. Never set beside ETTh1's A38 values.

**X9. Pipeline requirements R1, R4, R8, R9.**

R1, replace "checks that the re-derived train and validation rows equal X's committed trainval.npy byte for byte
(SHA-256)" with "checks that the re-derived train and validation rows equal, byte for byte, the trainval.npy whose
values digest the XT (or XT_PILOT) spec pins", and replace "The builder refuses unless this amendment and
configs/rq3x.json are committed" with "The builder refuses unless this amendment, configs/rq3x.json and the owner's
dated rule-1 line (Stated now) are committed".

R4, replace "zrun fetch and place keep ckpt/ for XT, RQ3X_S296, RQ3X_Y16 and RQ3X_PT42 on RQ3X tasks and check every
SHA-256; no such checkpoint is deleted before results/verify/RQ3X/ holds both stage markers." with:

> zrun fetch and place keep ckpt/ and perwindow/ for XT_PILOT, XT, RQ3X_S296, RQ3X_Y16 and RQ3X_PT42 on every task in
> families.json and check every SHA-256; a checkpoint is deleted on Zaratan only after its SHA-256 matches its Mac
> copy (group quota), and no Mac copy is deleted before results/verify/RQ3X/ holds both stage markers. XT_PILOT's
> checkpoints on Zaratan are excluded from every cleanup until that check.

R8, replace the whole item with:

> * R8. Firewall: zrun's remote scan fails a job when any later.npy, LATER_MANIFEST.json or later-score file sits under
>   the Zaratan leaguetst folder; tests that leaguetst/rl4 imports nothing from leaguetst.external.later; the RL table
>   builder and every attempt-4 provenance allowlist refuse ledger rows of items RQ3X_S296, RQ3X_Y16 and RQ3X_PT42 and
>   any path under results/rq3x/ or the later roots; once families.json is committed, scripts/external_table.py
>   make-task refuses to write a task folder whose used rows (as defined under Isolated) intersect a later segment
>   listed in families.json (test with a synthetic later segment); the scorer never writes to
>   results/external/ledger.jsonl or results/runs/.

R9, replace with:

> * R9. RQ3X cap: the worst-case bookings of all RQ3X specs (RQ3X_Y16 and RQ3X_PT42, one relaunch included) sum to at
>   most 500 SU on MIG; plan refuses a spec that would pass it. RQ3X_S296 is not covered by this cap: a chosen task
>   that XT does not cover at seed 2021 needs a dated owner decision before its spec is planned, and is otherwise
>   recorded "not run for budget", not replaced.

**X10. Across families, item 3; Seeds; configs/rq3x.json.** Replace item 3 with:

> 3. Not registered: a Bayesian hierarchical model (L37) was considered and is not run; with at most eight families
>    its posterior for a new family would be driven by its prior.

In "Seeds", delete "; hierarchical sampler seed 0". In "Scripts and outputs", delete "ROPE values," from the
configs/rq3x.json list.

**X11. Scripts and outputs, rq3x_later.py bullet.** Replace "per-window arrays results/rq3x/later/perwindow/<task>/
<item>/<key>.npy (kept out of git, SHA-256 in the JSON)" with "per-window arrays
/Users/diyap/leaguetst_external/later_scores/<task>/<item>/<key>.npy (outside the repository, files 0444, SHA-256 in
the JSON)".

**X12. Committed before the first value.** Replace item 2 with "2. The external pipeline on main (91a09fe0 or later),
with the split unchanged at the digest above." Replace the closing bullet with:

> * With item 1, the committer records in STATE whether XT_PILOT has run, that no pilot validation value was
>   displayed, and whether `external_table.py cost` printed the pilot's mean epochs per task (it bears on item 2's cap
>   share of the instance-norm-on half on three tasks). If results/test_access.log holds any line when item 1 is
>   committed, that fact is recorded and every RQ3X sentence carries "registered after the ETTh1 test evaluation".

**X13. Stated now, first and last bullets.** Replace the first bullet ("The external later segments are not this
project's test split ...") with:

> * Rule 1. The later segments are rows the external pipeline locks as its tasks' test split (TestSplitLocked,
>   test_rows_not_written). Reading them rests on the owner's decision of 5 Dec (PLAN.md: "scoring checkpoints on a
>   later segment of each external dataset is allowed, registered before any external value is read; RL training
>   never sees those blocks"). Whether rule 1 covers only ETTh1's and ILI's test split is the owner's reading of a hard
>   rule. Until the owner records it in a dated PLAN line, R1 builds nothing and no later row is read; every item
>   before R1 proceeds. If the owner declines, every later item is recorded "not run (rule 1)", A is not computed, and
>   Per family item 6 is each family's stability reading. ETTh1 and ILI are not RQ3X families.

Replace the last bullet ("Rule 5 names results/ledger.jsonl ...") with:

> * Rule 5 names results/ledger.jsonl. External records go to results/external/ledger.jsonl by the pipeline's design;
>   no row of it is deleted or edited and no RQ3X number is typed by hand. Whether that ledger falls under rule 5's
>   wording is the owner's reading; meanwhile RQ3X numbers reach docs/ and the report only through scripts/report.py
>   from that ledger and results/rq3x/.

Add to "Stated now":

> * PatchTST/42 here uses the ETTh1 width (d_model 16) on long tasks and the ILI shape on short tasks, not the paper's
>   per-dataset widths.

**X14. Traffic calibration.** Replace the section with:

> ### Traffic (no separate run)
>
> * No separate Traffic run. If the family rule chooses traffic_long or traffic_daily_short for caltrans_pems, the
>   "May write" Traffic sentence is allowed for that task; otherwise nothing about Traffic is written. The protocols
>   differ from Nie et al.'s Table 11 (seven of 862 sensors, a block, the pipeline's split, ETTh1's PatchTST/42 width,
>   validation rather than test). Never set beside an ETTh1 value.

and in "Compute", delete "plus traffic_long if the calibration runs separately" and replace "RQ3X's runs are not
covered by the 5 Dec approval (the pilot and the full external-table set); the owner sets the cap." with "RQ3X's runs
are not part of the 5 Dec approval (the pilot and the full external-table set); they run under the owner's standing
authorisation within the LeagueTST Zaratan cap, at most 500 SU booked (R9)."

**X15. May write and May not write.**

In May write #1, replace "[k1] intervals lay above 0, [k2] below and [k3] included 0" with "[k1] intervals of on
minus off lay above 0 (off lower), [k2] below 0 and [k3] included 0". In May write #4, replace "(median [m]);" with
"(median [m]; one seed, 30-epoch cap);". Replace the Traffic bullet's opening "Traffic:" with "Traffic, only if a
Traffic task is caltrans_pems's family task:". Add: "* Every twin-table sentence carries 'one seed, 30-epoch cap'."

Add to May not write:

> * Any base rate, probability, prior or expectation applied to ETTh1, ILI, A7, A23, A38 or RQ3C (for example
>   "ETTh1's validation direction is likely to hold, or to reverse, on test"); "period-specific" for ETTh1 as a finding.
> * Any moderator sentence ("instance normalisation helps when shift is large", "shift explains the sign").
> * Any single family's result as a finding about the public dataset it is cut from (each task is at most seven
>   channels of one block); per-family values appear only in the full per-family table.
> * Any RQ3X Spearman, top-10% overlap or split-half value beside ETTh1's A38 values.

---

## 2. RQ2-LCB (draft A41)

### 2.1 Findings

1. **Non-rejection read as equivalence (blocking).** The first reading says random sets of the same label range "lose
   as much" when T1 or T2 does not reject; the third says "no drop" when T3 or T4 does not reject. Both are
   absence-of-evidence errors. E5's own design (A24) answered this with a non-inferiority margin of 0.05 on tau; use
   it, so the LCBench reading is the same decision rule as the E5 reading it checks.
2. **"May write" lets the point estimate choose the word (blocking).** "[d] [lower | higher]" must be "[lower than |
   higher than | not shown to differ from]", decided by the Holm-adjusted test, with non-inferiority stated; "were
   narrower" must be "[narrower than | not narrower than]".
3. **The snap step is underspecified (blocking).** replay.tpe tells the raw proposal FAIL and adds the evaluated config
   as a completed trial with its own parameters and log value, so TPE learns only from what was charged; the draft
   does not say this, and telling TPE "proposed point -> snapped config's value" would be a different optimiser. In 7
   dimensions with 2,000 points the nearest neighbour is far, so RE's one-coordinate mutation becomes a jump; say that
   RE's population holds snapped configs. Also unspecified: the cube's bounds, that the search space is the eligible
   ids, and noise_sd 0.
4. **Budget (blocking).** E5's proposal sets came from searches at budget 100 full-run equivalents (prereg_E4b, line
   40). At 50 lookups, RE's set is 20 random initial configs plus 30 children (40% random) and TPE's 10 random plus 40:
   "search-like" is diluted. 100 lookups (5,000 epochs) is about 5% of 2,000 configs, close to E5's share of 2,368.
5. **Ordering and failure rules (blocking).** "Permutation over the eligible ids in id order": LCBench ids are strings;
   string and integer order differ. If the epoch field does not identify epoch 1 and epoch 50, the alignment script has
   no rule.
6. **The premise "no LCBench value has been read" (blocking, disclosure).** /Users/diyap/leaguetst_external/logs/lookup/
   holds lcbench_lw.stats.json (2,853 bytes) and lcbench_3seed.stats.json (894 bytes), written at fetch on 5 Dec. I did
   not open them; they may hold only structure counts (the README's "279,964 of 280,000 present" is such a count), or
   metric summaries. attempt 4's RL tests (worktree agent-a515cb5105355ee80, tests/test_rl4_guard.py; worktree
   agent-a6c3acc2303638036, tests/test_rl4_llm_prompt.py) name LCBench tables among the training tables, so attempt-4
   code will convert LCBench values. The registration must disclose both, and be committed before any attempt-4
   converter reads LCBench values or say otherwise.
7. **Rule 6 (blocking only as wording).** "No rule-6 claim follows" is the draft's reading; whether rule 6 applies to
   task-unit tests on a non-forecasting benchmark is the owner's reading (section 5). Meanwhile print, beside each HL
   interval, a paired percentile bootstrap over tasks (the task is the block) that no reading uses; the letter of
   rule 6 is then met whichever way the owner reads it.

Correct and kept: the 35-task unit; E2's referee recipe and k rule; E5's matched and plain draws and stream order; the
alignment branch fixed before any value; the test-field drop with a test; tau-b, top-2 regret with A24 addendum 4's
exact R, spread and separated-pair tau; the three baselines (L30, L33); Holm over four tests; the power arithmetic
(n = 35, 0.955 efficiency: 2.8016 / sqrt(33.4) = 0.48 SD at 0.05 and 3.3393 / sqrt(33.4) = 0.58 SD at 0.0125, normal
approximation); "not RQ2's answer" on every sentence; no pooling with E5.

### 2.2 What else a reviewer will ask (disclose, not blocking)

* Selection on noise. The search picks on lw's single run; matched sets are matched on the label. In the aligned
  branch, the winner's curse on the values the search saw can lower tau on search-chosen sets beyond range
  restriction, as in E5, where searches saw one seed. A matched drop is therefore not proof of a referee defect.
* lw versus 3seed. Whether lw's run is one of 3seed's seeds can be computed at run time without a branch (2.3, L8).

### 2.3 RQ2-LCB replacement texts (apply verbatim)

**L1. Header line.** Replace "(draft of 8 Dec 2026; to be committed before any LCBench value is read and before any
RQ2-LCB code runs on the LCBench files." with:

> (8 Dec 2026; committed before any RQ2-LCB code runs on the LCBench files and before any attempt-4 code converts an
> LCBench value; see "Prior exposure" under Stated now.

**L2. Data, third bullet ("Metric").** Unchanged. Add to Data:

> * Order and scope: config ids are taken in ascending integer order everywhere; the search space, the pool and every
>   set are drawn from the task's eligible ids only.

**L3. Alignment check, first bullet.** After "and which curve index in lw is epoch 1 and which is epoch 50." add: "If
the epoch field does not identify epoch 1 and epoch 50 uniquely in every task, the script stops and writes nothing,
and this registration is amended before any value."

**L4. Referee per task, second bullet.** Replace "ties to the smaller k" with "tau rounded to six decimals and ties to
the smaller k, as scripts/fidelity.py".

**L5. Sets per task, first bullet.** Replace the whole bullet with:

> * Search-like: regularised evolution (population 20, sample 5) and TPE (Optuna TPESampler, multivariate, 10 start-up
>   trials, sampler seed drawn from the run's generator as replay.tpe), each at search seeds 0 to 9, seeded as
>   replay.run_method (Oracle seed = search seed; generator default_rng(seed + 1_000_003)), budget 100 distinct full
>   lookups (5,000 epochs; each config charged 50 epochs once). The search sees lw's epoch-50 validation
>   cross-entropy without added noise. The unit cube: the seven hyperparameters (log for max_units, batch_size and
>   learning_rate), each scaled to [0, 1] by its minimum and maximum over the task's 2,000 configs (config values
>   only). A proposal snaps to the eligible config not yet looked up that is nearest in the cube (Euclidean, ties to
>   the smaller id). RE: the initial population is 20 eligible configs drawn by the run's generator; a child is the
>   parent's cube point with one coordinate, chosen uniformly, redrawn uniformly in [0, 1], then snapped; the
>   population holds snapped configs and their values. TPE: one FloatDistribution(0, 1) per coordinate; each asked
>   point is snapped, the asked trial is told FAIL, and the snapped config is added as a completed trial with its own
>   cube coordinates and the log of its value, as replay.tpe does, so the model learns only from configs that were
>   charged. A run's set is its distinct looked-up configs minus the 300 referee-training configs; runs with fewer
>   than five are skipped before they touch the draw generator (E5's rule). Random search's set is a plain random set
>   by construction, so the plain draws stand for it.

**L6. Statistics, second bullet.** Replace with:

> * Across tasks (n = 35 less refusals; each test uses the tasks where its method has a value), for tau_true, four
>   registered tests with Holm at 0.05: T1 RE search-like minus matched; T2 TPE search-like minus matched; T3 RE
>   search-like minus plain; T4 TPE search-like minus plain. Exact two-sided Wilcoxon signed-rank on the per-task
>   differences (zero differences dropped and counted), with the Hodges-Lehmann estimate and its distribution-free 95%
>   interval, the interval every reading uses. Beside each, printed and never used for a reading: a paired percentile
>   bootstrap over tasks of the mean difference (4,000 resamples, seed 0). Matched non-inferiority, E5's rule on E5's
>   margin: for a method, the lower end of the Hodges-Lehmann 95% interval of search-like minus matched lies above
>   -0.05 (A24's margin, kept for comparability and not re-derived for LCBench). These are tests about the referee on
>   LCBench; no method of this project is compared.

**L7. Reading.** Replace the section's bullets with:

> * Applied per method: RE reads T3 and T1, TPE reads T4 and T2.
> * Plain drop (T3 or T4 rejects, search-like lower) with matched non-inferiority: "consistent with range restriction
>   on these tasks: search-chosen sets were [narrower than | not narrower than] plain random sets (median label-SD
>   ratio [r]), and against random sets of the same label range the referee's tau was non-inferior at E5's margin
>   0.05 (Hodges-Lehmann [d], 95% interval [lo, hi])."
> * Plain drop without matched non-inferiority and without a matched rejection: "a drop on search-chosen sets; whether
>   it goes beyond range restriction is not resolved at E5's margin (matched Hodges-Lehmann [d], 95% interval [lo,
>   hi])."
> * Matched drop (T1 or T2 rejects, search-like lower): "on these tasks the referee ranks search-chosen configs worse
>   than random configs of the same label range"; when epoch-k's matched difference has a Hodges-Lehmann 95% interval
>   below 0, add "epoch-k ranking shows the same on these sets, so the drop is not specific to the learned referee".
> * No plain rejection: "no evidence of a drop on search-chosen sets on LCBench (Hodges-Lehmann [d], 95% interval [lo,
>   hi]; 35 tasks detect about 0.48 SD of the per-task differences with 80% power); E5's ETTh1 pattern was not
>   reproduced here."
> * A rejection with the search-like mean higher is reported as such, with its interval.
> * None of these is RQ2's answer; none changes E5's rows, flags, margin or families. No value existed when this was
>   written.

**L8. Stated now.** Replace "Whether lw's run coincides with one of 3seed's seeds is not checked (it would read
values); if it does, the label shares a run with the features, as E5's ILI label shares the referee's seed." with:

> * rq2lcb.py reports, at run time, the share of eligible ids whose lw epoch-50 value equals one of their three 3seed
>   budget-50 values within 1e-9; it selects no branch. Where it does, the label shares a run with the features, as
>   E5's ILI label shares the referee's seed. 3seed's validation split is assumed to be lw's; this is not checked.
> * Selection on noise: the search picks on lw's single run, while matched sets are matched on the label, so the
>   winner's curse on the search's own values can lower tau on search-chosen sets beyond range restriction, as on
>   ETTh1 in E5, where searches saw one seed.
> * Prior exposure: at fetch on 5 Dec, /Users/diyap/leaguetst_external/logs/lookup/lcbench_lw.stats.json and
>   lcbench_3seed.stats.json were written; the drafter and the critic did not open them, and whether they hold a
>   metric statistic, or whether anyone read one, is not known to them. The fourth attempt's RL code names LCBench
>   tables among its training tables. The committer records in STATE, without opening a value, what is known on both
>   points; if any LCBench validation statistic is known to have been displayed, every RQ2-LCB sentence carries
>   "registered after LCBench summary values were seen".

and replace "Nothing here is an input to attempt 4." with "Nothing here is an input to attempt 4; attempt 4's use of
LCBench tables as RL training data is not an input here."

**L9. Seeds and constants.** Replace "budget 50" with "budget 100 lookups"; add "cube bounds from the task's configs;
non-inferiority margin 0.05; task bootstrap 4,000 resamples, seed 0".

**L10. Refusals.** Add: "* An epoch index that cannot be identified (Alignment check): the script stops and writes
nothing."

**L11. Scripts and outputs, tests bullet.** Add to the fixture list: "TPE and RE tell the optimiser the snapped config
(fixture against replay.tpe's behaviour); integer id order; the non-inferiority rule; the task bootstrap".

**L12. Committed before the first value.** Add a fourth line: "4. Before any attempt-4 converter reads an LCBench value,
or the Prior-exposure disclosure applies."

**L13. May write.** Replace the first two bullets with:

> * "On LCBench's [n] tasks (a different benchmark, a referee refitted per task on 300 of its configs, sets chosen by
>   [RE | TPE] at 100 lookups, not by the architect), the referee's Kendall tau on search-chosen sets was [lower than |
>   higher than | not shown to differ from] that on quality-matched random sets (Hodges-Lehmann [d], 95% interval
>   [lo, hi], Wilcoxon p [p], Holm-adjusted [h]; non-inferiority at E5's margin 0.05 [shown | not shown]) and [lower
>   than | higher than | not shown to differ from] that on plain random sets ([the same fields])."
> * "Search-chosen sets were [narrower than | not narrower than] plain random sets: median ratio of label SD [r]
>   across tasks."

**L14. May not write.** Add:

> * "Lose as much", "no drop", "equivalent", "the same as on ETTh1" from a non-rejection or from non-inferiority (say
>   "non-inferior at E5's margin 0.05" or "no evidence of").
> * Any single LCBench task's value as a finding; per-task values appear only as the whole distribution.
> * Any balanced-accuracy reading (not registered); the paired task bootstrap as the interval of a reading.

---

## 3. Rulings on the drafter's open points

The draft lists 13 numbered points (the brief said 11); point 13 has five parts. Each ruling is applied by the texts
above.

1. **RQ3X SU.** Fits inside the LeagueTST Zaratan cap (about 3.1 kSU left), outside the 5 Dec approval's wording
   (pilot and full table set), and inside the owner's standing authorisation (everything except pushing, within
   existing caps), under a registered cap of 500 SU booked (R9). XT's full set must run s296 or larger at seed 2021 on
   every split task, which covers every chosen task; RQ3X_S296 needs the owner. Reason: with XT supplying the twin
   tables, RQ3X adds only the yardstick and PatchTST/42 runs. Details in section 4.
2. **Sequencing.** RQ3X, configs/rq3x.json and families.json are committed before XT is submitted and before
   prereg/final_v2.json; stage T waits for the final_v2 commit or a dated owner decision (X7). Reason: XT's s296
   records are RQ3X values, and RQ3X values must not inform final_v2's still-open choices.
3. **exchange_fx.** Out of the count, reported as a random-walk control (as drafted). Reason: a random walk gives the
   contrast nothing to act on (L13, L14); counting it to turn 8 of 9 into p 0.039 would buy power with noise.
4. **Family rule.** Isolation first, long before short, then a seeded draw (default_rng(20261208)) instead of name
   order (X3); no separate Traffic run (X14). Reason: name order was written by people who know L21's PEMS direction;
   the Traffic-preference alternative is equally informed and would in most offset draws land on a Traffic task with
   no later reading; a separate Traffic contrast has five protocol differences and invites a reading toward ETTh1's
   test.
5. **Isolation check.** Accepted as a metadata check, with the row-to-time mapping, the one-day widening, the
   whole-file fallback and forward fill counted (X5). Reason: conservative, implementable, no date join.
6. **Rule 1 scope.** OWNER-ONLY. Meanwhile the registration relies on the 5 Dec decision in its own words and R1 is
   gated on the owner's dated line (X13). Reason: it changes the reading of a hard rule.
7. **PatchTST/42 contrast.** 100 epochs (recipe(<reference>, 100, 100)) and ten seed pairs, as drafted. Reason: removes
   the cap confound that favours ETTh1's sign, and ten pairs give a within-family sign-flip floor of 0.002 (five give
   0.0625).
8. **Hierarchical model.** Not registered; never run (X10). Reason: at most eight families make its posterior
   prior-driven, and an approval decided after the values exist would be a fork.
9. **Later segments on the Mac.** Accepted: later rows, the later store and later-score arrays stay outside the
   repository on the Mac; scoring on the Mac CPU from fetched checkpoints; zrun's scan refuses later files (X9, X11).
   Reason: keeps the 5 Dec rule that only train and validation rows leave the Mac, at zero SU.
10. **Rule 5 for external ledgers.** OWNER-ONLY. Meanwhile: no external ledger row deleted or edited, no number typed,
    numbers only through report.py from results/external/ledger.jsonl, results/rq3x/ and results/rq2lcb/ (X13; RQ2-LCB
    has no ledger at all: it reads a public benchmark). Reason: it changes the reading of a hard rule.
11. **Pipeline merge.** Done at 91a09fe0; the split digest at HEAD equals the pilot spec's (checked). Update the texts
    (X1, X12); no other change. Reason: fact.
12. **Numbering.** Section 6.
13. **RQ2-LCB choices.**
    * (a) Validation cross-entropy: accepted, and no accuracy rows. Reason: it is LCBench's training loss (the analogue
      of validation MSE), continuous, and the 3seed file stores it; a second metric would be a fork.
    * (b) Epoch-50 values as "final": accepted. Reason: LCBench runs have no restore, so it is the value the protocol
      produces, and 3seed stores final values only (README), so it is the only value the label can match.
    * (c) Budget: changed to 100 lookups (L5). Reason: matches E5's budget-100 searches and keeps RE's random initial
      population at 20% rather than 40% of the set.
    * (d) Unit cube with a nearest-config snap: accepted with the specification in L5. Reason: it is replay.tpe's and
      replay.mutate's logic carried to a sampled continuous space, and the optimiser learns only from charged configs.
    * (e) Holm-registered Wilcoxon tests: accepted, with E5's non-inferiority margin for the "no matched drop" reading
      and the task bootstrap printed for rule 6 (L6, L7). Reason: 35 tasks give real power; "descriptive" would waste
      the design, and the "not RQ2's answer" fence plus the "May not write" list keep the tests about the referee on
      LCBench.

---

## 4. SU (planning arithmetic with the draft's constants; not results)

* Per long family: yardstick 64 configs x 30 epochs x 3.99 s = 7,661 s, about 14.9 SU expected; PatchTST/42 20 runs x
  100 epochs x 3.99 s = 7,980 s, about 15.5 SU. Booked under jobs.py's rule (1.5 x (seconds + 200 s), rounded up to a
  quarter hour, 7 SU per hour): 3.5 h each, 24.5 SU each, 49 SU per long family. Short families are cheap except
  exchange_daily_short (about 5,180 training windows by public row count, near long cost).
* Nine families all at long cost: about 274 SU expected, 441 SU booked. A 500 SU booked cap holds that with one
  relaunch's margin only if the pilot's measured seconds per epoch for grid configs stay near 3.99 s; if the pilot
  measures more, R9 refuses and the owner decides. No family is replaced.
* Against the cap: about 3,102 SU left (STATE, 5 Dec); XT's full set is approved at about 1.4 kSU; RQ3X at most 0.5 kSU
  booked leaves about 1.2 kSU for everything else on Zaratan, including attempt 4's MIG picks, which no document has
  costed yet. RQ3X does not need the owner under the standing authorisation, but the owner should see that it is a
  claim on the same remainder attempt 4's picks will need. RQ3X_S296 (about 69 SU expected per long table) does need
  the owner.

---

## 5. OWNER-ONLY

1. **Rule 1 scope.** Whether rule 1 covers only ETTh1's and ILI's test split, so that external tasks' locked "test"
   rows may be read as RQ3X's later segments. Meanwhile: X13 (relies on the 5 Dec decision verbatim; R1 builds nothing
   until the owner's dated line; if declined, later items "not run (rule 1)" and the split-half item stands in).
2. **Rule 5 scope.** Whether results/external/ledger.jsonl (and results/rq3x/, results/rq2lcb/) fall under rule 5's
   "results/ledger.jsonl". Meanwhile: X13's rule-5 bullet; RQ2-LCB numbers only through report.py from
   results/rq2lcb/.
3. **Rule 6 scope for RQ2-LCB.** Whether rule 6 applies to task-unit tests on a non-forecasting benchmark. Meanwhile:
   L6 prints a paired bootstrap over tasks beside every HL interval, never used for a reading, and every sentence says
   "not RQ2's answer".

Owner-visible but not OWNER-ONLY: the RQ3X SU claim on the remaining Zaratan SU (section 4); confirming that XT's full
set is s296 or larger at seed 2021 on every split task.

---

## 6. Numbering and commit order

* Two separate amendments, two headings. Numbers are assigned at commit, in commit order, and never changed after;
  every cross-reference uses the names ("RQ3X", "RQ2-LCB"), not the numbers.
* RQ3X is time-critical (before XT's submission and before final_v2); attempt 4's registration needs verified rl4 code
  and a venue and is further off. So: RQ3X is **A40** and RQ2-LCB **A41** if committed before attempt 4's registration,
  which then takes the next free number. RQ2-LCB may share RQ3X's commit; it must precede any attempt-4 converter that
  reads LCBench values (L12).
* Order inside the RQ3X commit sequence: amendment and configs/rq3x.json; code and tests with the code verifier; one
  run of rq3x_families.py and its commit; XT's spec planned and checked to cover every chosen task; XT submitted. The
  owner's rule-1 line may come at any point before R1's first real run.

---

## 7. Non-blocking notes

* R5: the PatchTST/42 subset needs its own packing rule (20 runs per task, one shard per task), since jobs.py's
  MIN_PER_TASK of 100 applies to table specs.
* Stage H's release file names the deployment record by SHA-256; also record its git hash so the verifier can check
  that no RQ3X held-out value predates it.
* report.py should place the RQ3X section under RQ3 generality, after the test section, with no reference to A23 or
  RQ3C outcomes.
* The draft says the pipeline branch is unmerged; that line and the read list should be updated when committed (X1,
  X12 cover the registered text).
* LCBench's licence is inferred: keep derived arrays outside the repository (as drafted).

RQ3X (draft A40): Verdict: REVISE
RQ2-LCB (draft A41): Verdict: REVISE

---

# Re-review of the final texts (8 Dec 2026, later)

Read: /Users/diyap/leaguetst_sessions/work/registrations_RQ3X_RQ2LCB_final.md (all 1,197 lines as of 12:52 and after,
including O5 and the appended configs/rq2lcb.json); the coordinator's two messages; leaguetst/external/tasks.py
(build_task, fill_kept order of operations). One computation on code only, from main's checkout with
PYTHONDONTWRITEBYTECODE=1 (git status clean afterwards): the 32 yardstick ids re-derived from subset_ids("s296"),
configs_by_id() and default_rng(20261207).choice(148, 16, replace=False). Not opened: anything listed as not opened
above; no LCBench file, no stats file, no task folder. The family tie-break draw was not computed.

## R.0 Result

Both registrations are acceptable once six small verbatim edits (E1 to E6 below) are applied. E1 and E2 fix a
disagreement between A40 and its own configs and families-file rule; E3 to E6 fix my own L6 text, which called a 95%
non-inferiority interval "E5's rule" when A24's rule is level 1 - 0.05/k over methods. No further review is needed
once E1 to E6 are applied word for word.

## R.1 Every X and L replacement: present verbatim

* A40: X1, X2, X3, X4, X5 (both parts), X6, X7, X8 (a) to (e), X9 (R1 both phrases, R4, R8, R9), X10 (item 3, Seeds,
  "ROPE values," removed), X11, X12 (item 2 and closing bullet), X13 (width bullet; the two interim bullets replaced
  by the owner's 8 Dec lines, as they should be once the owner ruled), X14 (section, formula deletion, approval
  sentence), X15 (May write #1, #4, Traffic opener, twin-sentence rule; four May-not-write bullets). All present and
  word for word.
* A41: L1 to L14 all present and word for word (L7's heading shortened to "Reading (fixed now)"; harmless).
* Y1: the 32 ids in configs/rq3x.json equal my re-derivation exactly, in the same order (pair indices
  [8, 45, 65, 125, 88, 1, 74, 78, 56, 130, 37, 36, 117, 48, 61, 75]; listed in grid order, instance-norm-on first;
  all 148 pairs hold one on and one off config).

## R.2 The drafter's own edits

* C1 to C8, C11 to C14, N1 to N3: correct and forced by the rulings or my findings; no objection. C12's planning
  numbers in PLAN.md follow A35's precedent and are labelled planning.
* C9 (a half with fewer than 30 windows refuses only that half's descriptive items): accepted; it implements my
  finding 1.1 item 4. Optional, not required: add "or the later segment has fewer than 30 windows" to the whole-reading
  refusal, as a guard against a degenerate primary (by public row counts no family comes near it).
* C10 (1e-6 x max(1, best_val_mse); verifier 1e-6 x max(1, value)): confirmed. It equals A35 addendum 1's 1e-6 for
  MSE at or below 1 and is relative above; MSE is non-negative, so no absolute value is needed. configs/rq3x.json
  states it the same way.
* O1, O2 (owner's rule-1 and rule-5 lines quoted) and O3, O4 (A41's rule-5 and rule-6 lines): correct; they close
  OWNER-ONLY items 1 to 3 of section 5. Recommended, not required: the owner also commits the three 8 Dec lines
  verbatim as a short "Owner decisions, 8 Dec 2026" block in docs/PLAN.md beside the 5 Dec block, since a reading of
  a hard rule binds beyond one amendment; A40 and A41 then cite it.
* **E2, families-file rule item 3 (required).** It mixes two counting conventions. "Aggregated row j covers source
  rows [(lead + j) x aggregate_rows, ...)" and "block row r is aggregated row offset + r" count j after the leading
  drop; "extend down to aggregated row lead" counts before it. tasks.build_task aggregates first, then drops `lead`
  aggregated rows, then chooses the block on what remains, and fill_kept forward-fills from the first row after the
  drop. As written, the ffill extension for jena and beijing tasks is off by `lead` aggregated rows. Replacement
  below.

## R.3 X3's "a fresh generator for each group" (F1): ruling

The drafter's reading is accepted: one default_rng(20261208) per group; for each non-empty class of tied candidates,
in the order (isolated, long), (isolated, short), (not isolated, long), (not isolated, short), one call
permutation(m) over the class sorted by name, made also when m is 1. Both readings give the same order for the first
non-empty class, which decides the family unless every candidate in it fails to build; they differ only further down.
Neither reading can be chosen by value, since configs/rq3x.json and the families-file rule fix it before any draw.
But A40's own words ("the order numpy.random.default_rng(20261208).permutation(m) gives") read as a fresh generator
per class, so the registration and its config disagree. E1 aligns A40's text with the config.

## R.4 "Read once through one logged loader" (O5): ruling

Under the owner's intent as relayed (one door, every read logged), X6 and R2 stand unchanged. The permitted reads per
task are the scorer's one read, one logged relaunch after a failure that wrote no output, and the independent
verifier's one read, which rule 6 requires. All go through leaguetst.external.later's loader, and the loader refuses
any other. configs/rq3x.json's later.reads ({"scorer": 1, "scorer_relaunch_after_failure": 1, "verifier": 1}) states
the same. Two optional additions:

* Attribute the gloss, so a reader does not see the registration redefining the owner's "once". Begin O5 with "In that
  line (the owner's intent as relayed by the coordinator on 8 Dec), ...".
* R2: the loader also logs refused attempts, not only reads.

## R.5 configs/rq3x.json

Valid and consistent with A40: split digest, groups, counted set and control; never-used list; family rule (F1);
isolation constants; later store, scores root, log, caps and reads; twin precedence and pilot-identity paths; the 32
yardstick ids; PatchTST/42 seeds, epochs, keys and packing; device; bootstrap, sign-flip, top_n, zero-sign rule,
agreement split, tolerance; refusal counts; the 500 SU cap; the stage-T gate; release file; outputs. One optional
wording fix: family_rule.no_isolated_candidate should read "first candidate in class order whose build passes is
chosen; its later reading is a registered refusal".

## R.6 configs/rq2lcb.json (Y2)

Valid and consistent with A41 except the non-inferiority rule (E6). It covers:

* inputs, digests and the streamed zip;
* the 35 tasks, in MANIFEST order;
* fields, metric, final value and id order;
* hyperparameters and log scale;
* alignment branch and its stop rule;
* eligibility;
* referee recipe;
* cube and snap;
* RE and TPE, including the snapped-config tell, noise_sd 0 and run_method seeding;
* comparison sets and stream order;
* metrics and baselines, with the s_t finiteness filter (a sensible reading of A41);
* Holm family, test, bootstrap and readings;
* refusals and outputs.

Rulings on Y2:

* **Case-insensitive "test" drop: accepted.** It drops at least what A41 drops. None of the 35 task names, the seven
  hyperparameter names or the expected curve and result keys needed here contains "test" in any case, so nothing
  needed is lost. The stop rule on derived arrays backs it up.
* **Layout and key strings, recommended addition.** The file states "layout" and the 3seed seed keys from metadata,
  not from the files. Add: "layout and seed keys are expectations; rq2lcb_align.py stops and writes nothing when the
  structure differs (a structure-only amendment is allowed before any value); it also records in alignment.json the
  exact keys used for validation cross-entropy, training cross-entropy, model_parameters and the epoch index, each
  found as the single key ending in 'val_cross_entropy', 'train_cross_entropy', 'model_parameters' or 'epoch', and
  stops if a match is not unique in every task; a listed task absent from either file stops the script". This closes
  the last implementer's choice (which cross-entropy key) before any value.

## R.7 Required verbatim edits

**E1 (A40, Families, item 2).** Replace "(a fresh generator for each group)" with:

> (one fresh generator per group; one permutation call per non-empty class of tied candidates, made also for a class
> of one, classes in the order (isolated, long), (isolated, short), (not isolated, long), (not isolated, short), as
> configs/rq3x.json's family_rule states)

**E2 (families-file rule, item 3).** Replace the whole item with:

> 3. Map rows to source-row coordinates per file. Rows are concatenated in file-list order; aggregated row a, counted
>    before the leading drop, covers source rows [a x aggregate_rows, (a + 1) x aggregate_rows) of the concatenation.
>    The leading drop removes aggregated rows 0 to lead - 1, and block row r is aggregated row lead + offset + r
>    (tasks.build_task aggregates, then drops the lead, then chooses the block). A task's used rows are block rows 0
>    to val_end - 1; for ffill tasks they extend down to aggregated row lead (fill_kept forward-fills from the first
>    row after the leading drop). Its later rows are block rows val_end to B - 1. Where this text and make-task's code
>    path disagree, the code verifier reports it and nothing runs until a dated note fixes the text or the code.

**E3 (A41, Statistics, second bullet).** Replace "with the Hodges-Lehmann estimate and its distribution-free 95%
interval, the interval every reading uses." with "with the Hodges-Lehmann estimate and its distribution-free 95%
interval, which the test readings use." Replace "for a method, the lower end of the Hodges-Lehmann 95% interval of
search-like minus matched lies above -0.05" with:

> for a method, the lower end of the distribution-free Hodges-Lehmann interval at level 1 - 0.05/2 (97.5%; A24's
> Bonferroni over the k = 2 methods) of search-like minus matched lies above -0.05

**E4 (A41, Reading).** Make two replacements:

* In the "Plain drop ... with matched non-inferiority" bullet, replace "(Hodges-Lehmann [d], 95% interval [lo, hi])"
  with "(Hodges-Lehmann [d], 97.5% interval [lo, hi])".
* In the "Plain drop without matched non-inferiority" bullet, replace "(matched Hodges-Lehmann [d], 95% interval [lo,
  hi])" with "(matched Hodges-Lehmann [d], 97.5% interval [lo, hi])".

**E5 (A41, May write, first bullet).** Replace "non-inferiority at E5's margin 0.05 [shown | not shown]" with
"non-inferiority at E5's margin 0.05 [shown | not shown], 97.5% lower end [l]".

**E6 (configs/rq2lcb.json, statistics).** Make two changes:

* Replace the "estimate" value with "Hodges-Lehmann estimate with its distribution-free 95% interval (used by the test
  readings)".
* Replace the "non_inferiority_rule" value with "the lower end of the distribution-free Hodges-Lehmann interval at
  level 0.975 (1 - 0.05/2, A24's Bonferroni over the two methods) of search-like minus matched lies above -0.05", and
  add "non_inferiority_level": 0.975.

Both ACCEPT verdicts below hold with E1 to E6 applied word for word. If any of them is not applied, read the
corresponding verdict as REVISE.

RQ3X (A40): Verdict: ACCEPT
RQ2-LCB (A41): Verdict: ACCEPT

---

# Ruling on "Amendment A41, note 1" (draft at work/rq2lcb_dated_note_draft.md), 9 Dec 2026

Read: the draft note (all); the code verifier's report at 5b32a05b (results/verify/RQ2LCB/code_verify.md, sections
"Required before merge and run", "The developer's seven choices", "What the code does that A41 does not say",
"Non-blocking recommendations"); scripts/rq2lcb.py (select_reading, reading, spread_reading) and scripts/report.py
(rq2lcb_sentences) at 5b32a05b, read with git show. No LCBench file, output or stats file was opened; no RQ2-LCB value
exists (the note says so, and nothing under results/rq2lcb/ was opened).

## N.0 Result

The note is the right instrument: all four items are written before any value and change only rules, never a
threshold. R4, R7 and every recorded item are accepted as drafted. R2 and R3 are accepted in substance but each
leaves one sentence that can mislead, and both need a verbatim change (D1 and D2 below):

* Under R2, a matched drop that is also non-inferior would print "ranks ... worse" with no mention that the drop lies
  inside E5's margin.
* Under R3, the "Plain drop ... with matched non-inferiority" reading would open with "consistent with range
  restriction on these tasks: search-chosen sets were not shown to be narrower than plain random sets". That clause
  undermines itself. A set that is wider would also be printed only as "not shown to be narrower".

After D1 and D2, report.py's templates and spread_reading must follow them, with tests. The code verifier then
confirms the changed lines before any LCBench value. The note's date is its commit date (9 Dec if committed today),
not 8 Dec.

## N.1 R2, one reading per method: accepted with D1

The precedence is sound:

1. A matched rejection, in either direction.
2. A plain drop, with or without matched non-inferiority.
3. A plain rejection with the search-like mean higher.
4. No plain rejection.

A rejection outranks a non-rejection, so "no evidence of a drop" is never printed beside a test that rejected. The
matched test answers A41's question (2). The first "May write" sentence still carries both tests, both intervals,
Holm and the non-inferiority state, whichever reading is selected. summary.json keeps "holding" and "selected". The
direction rule (sign of the Hodges-Lehmann estimate, T+ against its null mean at an estimate of 0) agrees with the
Wilcoxon.

Two gaps, closed by D1:

* A matched drop and matched non-inferiority can hold together (a small, precise drop). The selected sentence must
  then say the drop is within E5's margin, or it overstates.
* A41 says only that a "higher" rejection "is reported as such". The code prints a template that is registered
  nowhere. Fix its text now.

## N.2 R3, the narrowness word: accepted with D2

The interval rule ("narrower than" only when the 95% Hodges-Lehmann interval of the per-task log label-SD ratio lies
below 0) correctly replaces my registered "[narrower than | not narrower than]". That wording let a point estimate
choose the word, the pattern I objected to myself in 2.1 item 2. The per-task ratio, the exclusion of non-finite or
non-positive SDs (counted), and "descriptive, no p and no Holm" are right. Add "uncorrected" so nobody reads the 95%
rule as a test at a family level.

Two gaps, closed by D2:

* An interval above 0 means the search-chosen sets are wider, and the reader should be told so.
* "Consistent with range restriction" may be written only when narrowness is shown. When it is not, the plain drop
  with matched non-inferiority says that the quality band, not a narrower label SD, carries the drop.

## N.3 R4, the aligned-branch label: accepted as drafted

An lw id whose 3seed block differs is a different configuration, so it gets no label and is not eligible. This is at
most 1% of a task in the aligned branch, and alignment.json holds the count. The change to the default_rng(150) draw
is written down before any value. s_t keeps every 3seed configuration with three finite seeds, as A41 says.

## N.4 R7, the two stops: accepted as drafted

Both conditions make a registered formula undefined: the log of a non-positive cross-entropy in E2's recipe and in the
TPE tell, and a constant or non-positive log-scale coordinate in the cube. Stopping writes nothing and names only the
task and the count. A cross-entropy of 0 or below is all but impossible, so the stop is a backstop. The 1e-12 floor
on training cross-entropy is E2's own recipe (replay._features). If a stop ever fires, the amendment that follows
changes only this rule, carries its date, and records that it was written after a stop that showed no metric.

## N.5 Recorded items: accepted

* R1: RE draws the coordinate first, then its value. This is A41's order; the test now runs seeds 0 to 9.
* R5: search-like sets are committed as SHA-256 digests, which keeps A41's licence clause.
* R6: each script refuses a dirty hash before opening any input.
* R8: prior exposure comes from the committed configs/rq2lcb_exposure.json, set to "seen" because of the ISSUES entry
  of 8 Dec. Every RQ2-LCB sentence therefore carries "registered after LCBench summary values were seen".
* Note A: the stricter epoch check (epochs 1 to 50, consecutive) can only stop.
* JSON true reads as 1 and false stops.
* A test without data enters Holm with p = 1.
* Non-finite differences are counted.
* The power sentence uses the scored-task count.
* Package versions are recorded.

Recommended, not required: give "fewer than five scored runs" its own key (refusals.min_scored_runs: 5) instead of
reusing search.min_set_size, which means something else. Adding it is a config change and so belongs in this note if
taken.

## N.6 Verbatim changes to the draft note

**D1 (R2 bullet).** After the numbered list's item 4 ("Otherwise, 'No plain rejection'."), insert:

>   Sentence texts, fixed now:
>   * When the matched-drop reading is selected and matched non-inferiority is also shown, the sentence adds, after
>     "of the same label range": "; the drop lies within E5's margin 0.05 (non-inferiority shown, Hodges-Lehmann [d],
>     97.5% interval [lo, hi])". The epoch-k clause, when it holds, follows it.
>   * A rejection with the search-like value higher reads: "the referee's tau on search-chosen sets was higher than on
>     [quality-matched | plain] random sets (Hodges-Lehmann [d], 95% interval [lo, hi], Holm-adjusted [h])".

**D2 (R3 bullet).** Make four changes; the sentence "Otherwise the word is "not shown to be narrower than"" and its
reason stay as drafted:

* Replace "The word is "narrower than" only when the distribution-free 95% Hodges-Lehmann interval of log r_t over
  tasks lies below 0. This is the same interval as the test readings (leaguetst/lcbench/stats.py hodges_lehmann)."
  with:

  > The word is "narrower than" when the distribution-free 95% Hodges-Lehmann interval of log r_t over tasks lies
  > below 0, and "wider than" when it lies above 0. This is the same interval as the test readings
  > (leaguetst/lcbench/stats.py hodges_lehmann), uncorrected.

* After "The rule is descriptive: no p and no Holm.", insert:

  > * The "Plain drop ... with matched non-inferiority" reading uses the word as follows.
  >   * When the word is "narrower than", it reads: "consistent with range restriction on these tasks: search-chosen
  >     sets were narrower than plain random sets (median label-SD ratio [r], 95% interval of the ratio [lo, hi]),
  >     and against random sets of the same label range the referee's tau was non-inferior at E5's margin 0.05
  >     (Hodges-Lehmann [d], 97.5% interval [lo, hi])".
  >   * Otherwise it reads: "a drop on search-chosen sets; against random sets of the same label range the
  >     referee's tau was non-inferior at E5's margin 0.05 (Hodges-Lehmann [d], 97.5% interval [lo, hi]); search-chosen
  >     sets were [wider than | not shown to be narrower than] plain random sets (median label-SD ratio [r], 95%
  >     interval of the ratio [lo, hi]), so a narrower label SD is not shown to explain the drop".

* In the second "May write" sentence, replace "[narrower than | not shown to be narrower than]" with "[narrower than
  | wider than | not shown to be narrower than]".

* Add to A41's "May not write": "* "Consistent with range restriction" unless the narrowness word is "narrower than"."

**Code and gate.** report.py's rq2lcb_sentences and rq2lcb.py's spread_reading follow D1 and D2. The tests cover:

* the matched drop with non-inferiority;
* the "higher" template;
* each of the three narrowness words;
* both forms of the plain-drop-with-non-inferiority reading.

The code verifier confirms these lines (PASS) before rq2lcb_align.py, rq2lcb_convert.py or rq2lcb.py opens an LCBench
file. With D1 and D2 applied word for word the note is accepted. Without them, read the verdict below as REVISE.

A41 note 1: Verdict: ACCEPT

---

# Ruling on the A40 Jena note (draft at work/rq3x_jena_note_draft.md), 9 Dec 2026

Read: the draft note (all); leaguetst/external/isolation.py at 4ade8714 (parse_time, load_roof_times, file_times,
interval_span, row_set_span, spans_intersect, reader_rows, row_count_problems), read with git show. Not opened: the
inspection log, the external MANIFEST.json, any raw file or task folder. No RQ3X value exists.

## J.0 Result

Accepted, with three verbatim changes (J1 to J3).

The defect is real. Per-file timestamps for the roof files are not in the MANIFEST, so A40's families rule cannot
run as written. The fix is the right kind:

* The one metadata source that holds those timestamps is used.
* It is pinned by its SHA-256, read only for first, last and rows, and frozen into families.json.
* make-task's R8 check reads families.json, not the log.
* The pinned MANIFEST is left unedited.

Nothing in the note reads a value, and nothing touches the 10-minute step, the one-day widening or the isolation
definition. The note also stops whenever the log and the reader disagree by more than 144 rows, which is right: the log
then does not describe the file.

## J.1 What must change

1. **Whole-file fallback with two row counts (J1).** The code sets whole_file from the recorded row count (log or
   MANIFEST) alone, but maps rows by the reader's offsets. The stop catches a difference above 144 between the two
   counts. Below it, a file can still escape the fallback while its reader count sits further than 144 rows from what
   its timestamps imply. Example: recorded count 100 rows off, reader count 200 rows off, difference between them 100,
   so no stop and no fallback, and the mapped times drift by more than the one-day margin. In the decisive Jena
   comparison (2020 against mid-2021 onward) the error cannot matter, but isolation must be conservative by rule, not
   by luck. Fall back to the whole span when either count is more than 144 rows off.
2. **Wording that the code already follows (J2).** A timestamp that does not parse stops the script; the code does
   this and the note should say so. The 144-row stop covers weather.csv against its MANIFEST entry as well, which the
   code does but the note's "the inspection log does not describe that file" does not say.
3. **Title and date (J3).** Name it as A41's note is named, and date it at commit.

## J.2 Verbatim changes to the draft note

**J1 (item 4, last two sentences).** Replace "If the two row counts of a file differ by more than 144 rows, the
inspection log does not describe that file, and the script stops and writes nothing. A smaller difference is printed
and changes nothing." with:

> If the two row counts of a file differ by more than 144 rows, its source (the inspection log for a roof file, the
> MANIFEST entry for weather.csv) does not describe that file, and the script stops and writes nothing. A smaller
> difference is printed. In A40's 144-row whole-file fallback, a file takes its whole [first, last] span when either
> its recorded row count or the reader's differs from (last - first) / 10 minutes + 1 by more than 144 rows;
> families.json records both counts and the fallback flag.

**J2 (item 3, first sentence).** Replace "Timestamps are read as YYYY-MM-DD HH:MM:SS." with:

> Timestamps are read as YYYY-MM-DD HH:MM:SS; a timestamp in any other form stops scripts/rq3x_families.py, and
> nothing is written.

**J3 (heading).** Replace "### Note on A40, 8 Dec 2026 (before any RQ3X value; code verifier finding F1): per-file
times of the Jena roof files" with:

> ## Amendment A40, note 1 ([commit date] 2026, before any RQ3X value; code verifier finding F1): per-file times of
> the Jena roof files

**Code and gate.** isolation.file_times or row_count_problems sets whole_file as

`max(|recorded rows - expected|, |reader rows - expected|) > 144`

with a synthetic test in which only the reader's count crosses the threshold. The code verifier confirms this line
before rq3x_families.py runs on the real files. The owner's digest check of the log and the MANIFEST stands as
drafted. With J1 to J3 applied word for word the note is accepted. Without them, read the verdict below as REVISE.

A40 Jena note: Verdict: ACCEPT

---

# RQ2-LCB report section: Verdict: REVISE

10 Dec 2026 review, main at a6672e08. Read:
* docs/PLAN.md: A41, the owner decisions on rules 1, 5 and 6, and "Amendment A41, note 1";
* results/rq2lcb/summary.json and alignment.json (per_task.json's structure only);
* configs/rq2lcb.json and configs/rq2lcb_exposure.json;
* docs/ISSUES.md (the 2026-12-08 exposure row);
* results/verify/RQ2LCB/README.md and verdict.txt;
* scripts/report.py, lines 418-436 and 1040-1222.

The section was rendered three ways:
* as it stands;
* with both markers in a scratch verify folder (/private/tmp/claude-501/s/446197880188/scratchpad/critic_rq2lcb/vd/RQ2LCB/, holding a dummy critic_accept);
* in the repository, where nothing was written and git status stayed clean.

## Numbered reasons

1. **Run and re-score are sound.** The run is a single one at clean commit c51db232. The verifier's independent re-score is a PASS on all 35 tasks: 700 searches re-run, maximum |diff| 2.1e-14, 0 mismatches in 5,918 discrete checks. The branch is lw_epoch50, decided mechanically: lw and 3seed config blocks agree on 0.15% of ids in every task. No task was refused, no method value is missing, and k = 3 on all 35 tasks.

2. **The eight released sentences match the registered text word for word.** Per method there are four:
   * the first "May write" sentence;
   * the narrowness sentence, with note 1's method name and ratio interval;
   * the "On [k] of [n] tasks" sentence, with the method name;
   * the reading. Here it is note 1's fixed "higher" text, under "Reading for RE (T3, T1)" and "Reading for TPE (T4, T2)".

   Every sentence carries "registered after LCBench summary values were seen" and ends "A check of the referee mechanism on another benchmark; not RQ2's answer." The caption repeats the exposure note. Nothing names the architect, PatchTST, ETTh1, ILI or the LLM, compares with E5's rows, or says "screener", "skill", "significant" or "range restriction explains".

3. **Every number checked against summary.json, all matching.**
   * T1 to T4: Hodges-Lehmann estimates, 95% intervals, Wilcoxon p and Holm-adjusted p. Holm order T4, T1, T2, T3, all four rejected.
   * The 97.5% lower ends: +0.012 (RE) and +0.011 (TPE).
   * The ratio medians, 0.888 and 0.780, and their intervals: [0.812, 0.990] and [0.730, 0.945], which are exp of the log-ratio interval.
   * The task counts below matched: 8 and 7 of 35.

   The verifier traced all 496 numeric tokens.

4. **The tests support the claims (owner's rule-6 decision).** The words "higher than" and "lower than" in the first sentence and in the reading come only from Holm-rejected, task-level exact Wilcoxon tests. The task bootstrap is printed beside them and used by no reading. "Narrower than" comes from the registered descriptive rule: both log-ratio intervals lie below 0 (upper ends -0.011 and -0.056).

5. **The precedence settles the observed case; nothing needs amending after the results.** Note 1's preamble ("Four combinations can hold together") is a mis-enumeration in the rationale, not part of the rule. Rule 1 reads "If the matched test (T1 for RE, T2 for TPE) rejects after Holm, the matched reading". It applies to every matched rejection, whatever the plain test shows, and the four rules together assign exactly one reading to every outcome.
   * For both methods, the matched test rejected with the search-like value higher. The selected reading is therefore the matched "higher" sentence, and that is what prints.
   * Printing a second reading, or swapping in the range-restriction reading because it would fit the other results, would change the rule after the values exist. It is not allowed.

   What honesty requires:
   * **(a) A caption disclosure** that the plain-drop-with-matched-non-inferiority reading also held, taken from summary.json's registered "holding" field, and that note 1's list omitted this combination (C1).
   * **(b) A dated correction line** in PLAN.md, the owner's commit, which changes nothing (P1).

   The first "May write" sentence already gives the plain drop and its interval, and the second gives "narrower than". With C1 the full picture is visible: narrower sets; lower tau than on plain random sets; higher tau than on same-range random sets. No reading sentence is added.

6. **Matching is not exact, and the residual favours the observed sign (C2).** The descriptive rows show search-chosen sets slightly wider than their matched sets.

   | method | label SD, search minus matched | near-tie share, search minus matched |
   |---|---|---|
   | RE | +0.0008 [+0.0004, +0.0018] | -0.0013 [-0.0022, -0.0006] |
   | TPE | +0.0024 [+0.0007, +0.0036] | -0.0025 [-0.0057, -0.0010] |

   This is the boundary effect of picking neighbours in label rank for sets that crowd the top of the range. By itself, a slightly narrower matched set lowers its tau, so part of the +0.023 and +0.025 "higher than matched" may be the matching rather than the referee. The difference persists over pairs at least s_t apart: +0.014 [+0.004, +0.027] for RE and +0.012 [+0.000, +0.024] for TPE. Without a caption line, a reader would take the reading as a property of the referee. The line must be generated from summary.json.

7. **The narrowness rule is applied correctly but described wrongly in the caption (C3).** The caption says the word follows "the 95% Hodges-Lehmann interval of the per-task label-SD ratio lies below 1". The registered and applied rule uses the log ratio against 0. Because the Hodges-Lehmann interval works on Walsh averages, the two are not the same interval. The sentence also prints the sample median beside an interval of the Hodges-Lehmann location. That is as registered, but the caption should say so.

8. **The alignment caption understates the miss (C4).** "Not every task reached 99% agreement" is true, but every task agreed on 0.15% of ids: the 3seed file samples other configurations. This matters for two readings:
   * s_t comes from those other configurations, which is A41's "available in either branch".
   * The printed coincidence share (0.000 on every task) compares different configurations under one id, so it says nothing about whether the runs are independent.

9. **Not required.** The duplicate tau_final rows are explained by the caption ("tau_true equals tau_final"). Note 1's R3 bullet still opens with "[narrower than | not narrower than]" before its own three-word sub-bullets. The code follows the sub-bullets, and P1 records the leftover.

## Required changes (exact)

In scripts/report.py, rq2lcb_section, caption paragraph. Every value is read from summary.json or from alignment.json at summary["alignment"]["path"]; no number is typed.

**C1.** After "(a Holm rejection of the matched test first, then one of the plain test, then no rejection)." insert, generated per method from s["readings"][method]["holding"] and ["selected"]:

> Readings whose conditions held (summary.json "holding"): [RE: ...; TPE: ...]. The precedence selected [RE: ...;
> TPE: ...].

Each bullet is named in these words:
* plain_drop_with_matched_non_inferiority: "plain drop with matched non-inferiority"
* plain_drop_unresolved: "plain drop without matched non-inferiority"
* matched_drop: "matched drop"
* rejection_search_higher_T<n>: "rejection of T<n> with the search-like value higher"
* no_plain_rejection: "no plain rejection"

When, for any method, "holding" contains a plain-drop bullet together with a matched "higher" rejection, append:

> A41 note 1's list of readings that can hold together does not name this combination; its rule 1 covers every
> matched rejection and was applied as written.

**C2.** After the sentence "Matched non-inferiority: E5's margin 0.05 on the 97.5% Hodges-Lehmann interval (A24's Bonferroni over the two methods)." insert:

> Matching is not exact (descriptive, no test): search-chosen minus matched sets, label SD [RE: fmt_interval(...,
> 4)] and [TPE: ...], share of pairs closer than s_t [RE: ...] and [TPE: ...][, so the matched sets were slightly
> narrower than the search-chosen sets, which by itself favours a higher tau on the search-chosen sets | , so the
> matched sets were slightly wider than the search-chosen sets, which by itself favours a lower tau on the
> search-chosen sets]; over pairs at least s_t apart, search-chosen minus matched tau was [RE: fmt_interval(..., 3)]
> and [TPE: ...].

The values are descriptive[method]["label_sd"]["matched"]["hl95"], ["near_tie_share"]["matched"]["hl95"] and ["tau_separated"]["matched"]["hl95"]. The "narrower" clause prints when both methods' label-SD intervals lie above 0; the "wider" clause when both lie below 0; otherwise neither.

**C3.** Replace "The narrowness word (A41 note 1) is 'narrower than' when the 95% Hodges-Lehmann interval of the per-task label-SD ratio lies below 1, 'wider than' when it lies above 1, otherwise 'not shown to be narrower than'; that interval is uncorrected and descriptive (no p, no Holm)." with:

> The narrowness word (A41 note 1) is 'narrower than' when the 95% Hodges-Lehmann interval of the per-task log
> label-SD ratio (search-like over plain) lies below 0, 'wider than' when it lies above 0, otherwise 'not shown to
> be narrower than'; the sentence prints that interval exponentiated, as a ratio, beside the median ratio over tasks;
> the interval is uncorrected and descriptive (no p, no Holm).

**C4.** In label_text for the non-aligned branch, replace "lw's epoch-50 validation cross-entropy (alignment.json: not every task reached 99% agreement), so tau_true equals tau_final and the label shares the referee's run" with:

> lw's epoch-50 validation cross-entropy (alignment.json: lw and 3seed config blocks agree on [min]% to [max]% of
> ids per task, below the registered 99%, so the 3seed file holds other configurations), so tau_true equals
> tau_final and the label shares the referee's run

Here [min] and [max] are alignment.json tasks[*]["equal_share"] as percentages with two decimals. Also, when the branch is not aligned, append to the coincidence-share sentence "; in this branch an id names different configurations in the two files, so the share says nothing about run independence".

**Tests and gate.** tests for report.py cover C1 to C4 on synthetic summaries:
* the observed holding pair and a one-bullet case;
* the narrower, wider and mixed clauses;
* the non-aligned label text.

Regenerate the section to a scratch path with both markers. Run the verifier's check_report.py, or an equivalent trace, on the new text: every number must still trace to summary.json or alignment.json. No registered sentence changes.

**P1 (record; the owner's commit to docs/PLAN.md).** Directly after A41 note 1:

> ## Amendment A41, note 1, correction ([commit date], after the RQ2-LCB values; critic)
>
> * Note 1's "Four combinations can hold together" is incomplete. A plain drop with matched non-inferiority can also
>   hold with a matched rejection in which the search-like value is higher. This held for both methods. Rule 1
>   (a matched rejection first) covers it and selected the matched "higher" reading, unchanged. The rationale
>   "'Consistent with range restriction' would contradict a matched rejection on the same sets" holds for a matched
>   drop only.
> * Note 1's R3 bullet opens with "[narrower than | not narrower than]"; its own sub-bullets fix the three words
>   (narrower than | wider than | not shown to be narrower than), which the code applies.
> * Nothing in A41 or note 1 changes; the original lines are left as written.

**Acceptance.** With C1 to C4 applied as written and P1 committed, a short confirmation pass on the regenerated section is enough for ACCEPT. The accepted commit is then the one holding the report.py change, not a6672e08. Do not write results/verify/RQ2LCB/critic_accept before that ACCEPT.

RQ2-LCB report section: Verdict: REVISE

---

# RQ2-LCB report section, confirmation (10 Dec 2026, main at cbc5811c)

## What I checked

I extracted the tree at cbc5811c with git archive into a scratch folder. That was scripts/, leaguetst/, configs/,
results/rq2lcb/, results/verify/RQ2LCB/ and tests/test_rq2lcb.py, placed under
/private/tmp/claude-501/s/446197880188/scratchpad/critic_rq2lcb_confirm/. I rendered rq2lcb_section there with both
markers present; the critic_accept marker was a scratch dummy. Nothing was written in the repository.

1. **C1 to C4 are applied as I wrote them.** I read the diff a6672e08..cbc5811c of scripts/report.py and checked each
   item in the rendered caption.
   * **C1.** The caption lists every reading that held and the one selected, for both methods, from summary.json's
     "holding" and "selected". It adds the note on the unlisted combination only when a plain drop holds together
     with a matched "higher" rejection. The test also checks a plain-test "higher" case that must not trigger the
     note.
   * **C2.** The matching values match summary.json's descriptive rows:
     * label SD: RE +0.0008 [+0.0004, +0.0018], TPE +0.0024 [+0.0007, +0.0036];
     * near-tie share: RE -0.0013 [-0.0022, -0.0006], TPE -0.0025 [-0.0057, -0.0010];
     * separated-pair tau: RE +0.014 [+0.004, +0.027], TPE +0.012 [+0.000, +0.024].

     Both label-SD intervals lie above 0, so the "slightly narrower" clause prints, as the rule says it should.
   * **C3.** The caption sentence is word for word as I wrote it.
   * **C4.** The 0.15% figure is read from alignment.json's equal_share, and only after alignment.json's sha256 is
     checked against the one summary.json records. The run-independence caveat follows the coincidence share.
2. **Nothing else changed.** The eight registered sentences are byte-identical to my render at a6672e08, and so are
   all three tables.
3. **Numbers and tests.** Every new caption number traces to summary.json or alignment.json. The C1 to C4 tests pass
   on the extracted tree (6 passed).
4. **P1 is in docs/PLAN.md word for word.** It carries one preamble line saying it was recorded under the owner's
   authority for local commits and changes no rule. That line is accurate and acceptable.
5. **The two choices you asked about are confirmed as rendered.**
   * "0.15% to 0.15%" is accurate and is my template.
   * "label SD RE +0.0008 [...] and TPE +0.0024 [...]" is a faithful rendering of my placeholders. Using four digits
     for label SD and near-tie share and three for tau is right.

   A cosmetic change to either, such as "0.15% of ids in every task", would not need another review. Leaving them as
   they are is fine.

The released section now states the registered results, the reading the precedence selected, the second reading that
held, the imperfect matching that favours the observed sign, and the prior exposure. It claims nothing beyond the four
Holm-corrected task-level tests and the descriptive narrowness rule.

Accepted commit: cbc5811c. The owner or coordinator may now write results/verify/RQ2LCB/critic_accept naming
cbc5811c, then regenerate docs/REPORT_DRAFT.md and commit both.

RQ2-LCB report section, confirmation: Verdict: ACCEPT
