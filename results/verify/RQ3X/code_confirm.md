Confirmation: PASS

# RQ3X (A40) code verifier: confirmation of the fixes at 4ade8714, the J1 change at b93f29da, and Z1 in ~/leaguetst_zaratan

Independent code verifier, 9 Dec 2026. Every required finding of results/verify/RQ3X/code_verify.md (committed at
4ade8714) is fixed and tested, and so is the critic's J1 line for the Jena note
(/Users/diyap/leaguetst_sessions/work/critic_registrations_RQ3X_RQ2LCB.md, J.2). The A40 code gate is PASS at
b93f29da, together with ~/leaguetst_zaratan as it stands (remote.py SHA-256 3757e53c..., zrun 67bb2cd1...).

What I did and did not touch:

* Read-only on the repository, the worktree and ~/leaguetst_zaratan.
* Not opened: any real data, task folder, table record, trainval.npy or later row. Only the inspection log and the
  external MANIFEST.json were touched, and only by SHA-256 hashing.
* No RQ3X script was run on real files. No GPU, Zaratan or network.
* My harnesses are in /private/tmp/claude-501/s/446197880188/scratchpad/verify_rq3x/. mine.py imports nothing from
  leaguetst or scripts.
* The code under test was exported with `git archive` at 4ade8714 and at b93f29da, so the developer's edits in progress
  during the check could not leak in.

## Tests

* At b93f29da, with a clean worktree: the four RQ3X files plus the external and report tests, 271 collected, 270 passed,
  1 skipped, exit 0. The RQ3X files hold 121 (58, 37, 16 and 10). The external and report tests hold 150. The skip is
  the rl4 firewall test (leaguetst/rl4 is not on this branch; ISSUES entry of 2026-12-09). The worktree was still clean
  afterwards.
* An earlier run at 4ade8714 also exited 0. The developer was editing the worktree for J1 during that run, so I rely
  on the b93f29da run.
* ~/leaguetst_zaratan/tests: 21 passed. jobs.jsonl, verify_log.md, zrun and remote.py had the same SHA-256 before and
  after the run, and no file was added.
* Not re-run by me: the full suite. The developer reports 889 passed at b93f29da.

## Each finding

* F1, Jena times.
  * configs/rq3x.json isolation.jena_roof_raw_times pins logs/jena_roof_raw.inspect.json at c4cad1b9..., which equals
    the file's SHA-256 today.
  * isolation.load_roof_times refuses another digest and returns only first, last and rows of per_file.
  * file_times takes the roof files from the log by base name and weather.csv from its one-file MANIFEST entry.
    Anything else raises MissingTimestamps. Timestamps are read only as %Y-%m-%d %H:%M:%S.
  * rq3x_families.py stops on a reader/recorded row difference above 144 and records the log's digest.
  * make-task's R8 check reads families.json's jena_times and refuses a Jena file it does not record.
  * Tests cover the pinned digest, a missing name, the 144-row stop, a timestamp in another form and weather.csv's stop.
  * Confirmed.
* J1, whole-file fallback (b93f29da).
  * isolation.py:358 reads
    `t["whole_file"] = max(abs(int(t["rows"]) - t["expected_rows"]), abs(reader - t["expected_rows"])) > ROW_TOLERANCE`.
  * row_count_problems sets the flag, the recorded count (rows), reader_rows and whole_file_rule for every Jena file.
    rq3x_families.py calls it (line 219) before select (line 234). families.json's jena_times carries all of them, and
    make-task reads those times.
  * Tests:
    * test_whole_file_fallback_when_only_the_readers_count_crosses_144: recorded 100 rows off, reader 200 off, no stop,
      fallback on; 144 off stays off; weather.csv's 145-row stop.
    * test_main_records_both_counts_and_the_fallback_when_only_the_readers_count_crosses_144: end to end, (expected,
      rows, reader_rows, whole_file) = (250, 350, 450, True).
  * My random isolation worlds where reader and recorded counts differ by up to 144 rows (166 file instances where only
    the reader's count crosses 144):
    * at 4ade8714, 0 mismatches against a recorded-only fallback and 28 of 1,358 against J1 (the gap J1 closes);
    * at b93f29da, 0 of 1,358 against J1.
  * J2 behaviour (another timestamp form stops the script; weather.csv's 144-row stop) is in the code and tested.
  * Confirmed.
* F2, ablation tasks.
  * derive_all derives block fields only for tasks that are candidates, share a file with a candidate, or hold a
    Jena-pair file, and never passes the ETT2 flag. The others are listed under tasks_not_read with their file lists.
  * On the committed config the not-derived tasks are exactly etth2_long_ablation, ettm2_long_ablation and the two Tycho
    tasks. No non-candidate is derived.
  * Tested: test_ablation_tasks_are_never_read_and_have_no_block_fields. Confirmed.
* F3, owner-decision quotes. owner_decision_problem needs one full line of committed docs/PLAN.md (60 characters or
  more) under a dated "## Owner decision..." heading, naming final_v2 for stage T, or RQ3X_S296 and the task.

  | Probe | Result |
  |---|---|
  | Bare date "8 Dec 2026" or "(9 Dec 2026" | refused |
  | A40's stage-T sentence (synthetic PLAN, A40 heading) | refused |
  | A fragment of a real decision line | refused |
  | An owner line without final_v2 | refused |
  | A line under an undated owner heading | refused |
  | S296 with another task | refused |
  | S296 with a bare date | refused |
  | Real decision line, with or without its bullet | allowed |
  | Each of the 16 real PLAN lines naming final_v2 | refused |
  | Each of the 9 real PLAN lines naming RQ3X_S296 | refused |
  | A bare date against the real PLAN | refused |

  Confirmed.
* F4, booking.
  * booking() now books array size x the largest shard's limit, as zrun books, and returns largest_shard_su.
  * Shards of 7,980, 1,000 and 300 s book 73.5 SU (3 x 24.5).
  * A40's planning case (nine long families, two Y16 specs and one PT42 shard each, plus one relaunch) gives 465.5 SU,
    under 500.
  * Tested. Confirmed.
* F5, spec location. plan_rq3x refuses --out outside results/external/specs/ and reads that whole folder for the cap.
  Names are checked with rq3x_spec_names; the _<shape> and _<task> suffixes are needed when one seed or item spans
  shapes or tasks. Tested. Confirmed.
* F6, PatchTST/42 seeds. A pt42 spec must hold exactly the ten registered seeds (20 runs per shard). A task already in
  another spec of the same item is refused (and at the same seed for Y16 and S296). Tested. Confirmed.
* F7, scorer refusals.
  * Only two refusals are written: families.json's later_refused, and a build refusal the access log marks as
    registered (LaterRowsRefused: missing-data cap, finiteness, content check, no window).
  * Any other loader refusal raises TaskStopped: nothing is written for that task and the exit code is 1, so the logged
    relaunch stays available.
  * Tested: no store, a registered build refusal, an operational build refusal. Confirmed.
* F8, analysis.
  * The analysis refuses (writes nothing) when any stage task lacks scorer output.
  * check_scorer_doc refuses when a spec changed or is new since scoring, or when a scorer row's (kind, config, seed),
    usability, item, checkpoint SHA-256 or best_val_mse differs from the record chosen now.
  * Tested. Confirmed.
* F11, halves. Each later half now carries PatchTST/42's d, r, block-bootstrap interval (on that half's window columns,
  count-checked against the scorer's range) and sign agreement, descriptive. Tested. Confirmed.
* R-b. make-task's R8 check skips only tasks that read no file of a registered later segment and no Jena-pair file.
  Otherwise any failure refuses the task. Tested. Confirmed.
* R-e. Documented in docs/external_tables.md. Confirmed.
* F12. Recorded in docs/ISSUES.md (2026-12-09) as a merge condition of the attempt-4 branch. Still open by design.
* Ruling 3 (recommended). Item 1's record sign is stored beside item 4's CPU sign, with record_and_cpu_signs_differ.
  Present.

## Re-run of my independent comparisons on b93f29da

* E2 row mapping against make-task (five synthetic worlds):
  * trainval.npy against E2: maximum difference 0.0.
  * The ffill extension reaches before the offset.
  * Block fields, used and later intervals equal mine.
  * Later rows: maximum difference 0.0, filled from earlier values only.
* Isolation, random worlds:
  * same counts: 1,363 checks, 0 mismatches;
  * differing counts: 1,358 checks, 0 mismatches against J1.
* Exact statistics:
  * sign test, sign-flip and Wilcoxon (p and W+): 0.0;
  * Clopper-Pearson: 1.6e-15;
  * Spearman: 1.1e-16 in rho, 0.0 in p.
* Family draw: 0 of 500 differ.
* Halves and later windows: 0 mismatches.

## Zaratan, Z1

delete-ckpt now resolves paths. The real path must equal the path as written, so no symlinked component is allowed
anywhere. The file must be a regular file directly in a folder named ckpt, with no perwindow component, inside the
job's real output roots.

| Probe (each on a fresh fake job) | Result |
|---|---|
| A per-window file | refused, nothing deleted |
| Another job's file through ".." | refused, nothing deleted |
| An absolute path outside the job | refused, nothing deleted |
| A wrong digest | refused, nothing deleted |
| A ckpt-named directory link to the perwindow folder (my original Z1 probe) | refused, nothing deleted |
| A file link inside a real ckpt folder pointing at a per-window file | refused, nothing deleted |
| A ckpt-named link to another job's ckpt folder | refused, nothing deleted |
| A batch with one bad entry | refused, nothing deleted (all or none) |
| A legitimate checkpoint (positive control) | deleted |
| A legitimate checkpoint, job folder reached through a link (positive control) | deleted |

The per-window files and the other job's files stayed in place in every case. remote.later_files still equals
rq3x_guard.later_files on my adversarial tree. tests/test_zrun_rq3x.py has the Z1 test
(test_remote_delete_refuses_symlinked_ckpt_folders_and_files). Confirmed.

## Before rq3x_families.py runs on the real files (owner and coordinator steps, not code)

1. The owner commits the Jena note to docs/PLAN.md with the critic's J1 to J3 applied word for word.
   * The draft at /Users/diyap/leaguetst_sessions/work/rq3x_jena_note_draft.md still has the pre-J1 wording of item 4,
     the pre-J2 item 3 and the old heading.
   * The code already follows J1 and J2 and uses the J3 name ("Amendment A40, note 1").
   * configs/rq3x.json was edited (jena_roof_raw_times) before any RQ3X value. The note is what authorises that edit.
2. The owner's digest check of the log (c4cad1b9...) and of the MANIFEST (1886056823a0f6db...) stands as drafted. Both
   match today.
3. Optional hardening, not required: rq3x_families.py could refuse unless docs/PLAN.md holds a committed
   "## Amendment A40, note 1" heading, as it already checks configs/rq3x.json.
4. F12 stays open as the attempt-4 merge condition.
