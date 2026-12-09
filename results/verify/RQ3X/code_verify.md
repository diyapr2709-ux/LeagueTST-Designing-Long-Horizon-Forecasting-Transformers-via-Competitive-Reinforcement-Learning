PASS WITH FIXES

# RQ3X (A40) code verification: branch worktree-agent-aa702d301460b2140 at 34e492bb, and ~/leaguetst_zaratan (R4, R8)

Independent code verifier, 8 Dec 2026. Read-only on the repository, the worktrees and ~/leaguetst_zaratan. Nothing
was run on real data: no RQ3X script ran, no task folder, table record, trainval.npy or later row was opened. No GPU,
Zaratan or network was used. Inputs read: CLAUDE.md; docs/PLAN.md (owner decisions of 8 Dec, Amendment A40);
configs/rq3x.json; docs/verdicts/RQ3X_RQ2LCB.md (E1, E2); docs/external_tables.md; the merged external pipeline
(leaguetst/external/, scripts/external_table.py); the diff 78ebde3e..34e492bb; the structure (key names, counts,
formats) of /Users/diyap/leaguetst_external/MANIFEST.json and logs/jena_roof_raw.inspect.json. My own scripts are in
/private/tmp/claude-501/s/446197880188/scratchpad/verify_rq3x/ (mine.py, compare_stats.py, compare_rows.py,
compare_zrun.py); mine.py imports nothing from leaguetst or scripts.

Verdict: the code implements A40 faithfully in its core (E2's row mapping agrees exactly with make-task's code path,
E1's draw, the isolation check, every exact statistic). It needs the fixes listed under "Changes required before
merge". One of them, the Jena per-file times, blocks scripts/rq3x_families.py on the real files until a dated note and
a small code change land. None needs a re-registration. Once they are applied and tested, the gate is PASS.

## 1. Tests

* New files (101 tests): tests/test_external_later.py 48, tests/test_rq3x_analysis.py 35,
  tests/test_rq3x_families.py 11, tests/test_rq3x_later.py 7.
* Existing files (150 tests): tests/test_external_tasks.py 122, test_external_jobs.py 14, test_external_split.py 12,
  test_report_test_section.py 2.
* Run: `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider <the 8 files>` in the worktree.
  Result: exit 0, 250 passed and 1 skipped. The skipped test is test_rl4_tables_call_the_rq3x_firewall: leaguetst/rl4
  is not on this branch. `git status` was clean afterwards.
* ~/leaguetst_zaratan/tests/test_zrun_rq3x.py: 20 passed (section 8).
* The full suite was not re-run here. The developer reports 869 passed and 9 skipped.
* `git diff 4f88ef56 34e492bb -- <the seven pilot identity paths>` is empty (confirmed).

## 2. Clause map (A40 to code, worktree paths)

| A40 clause | Code | Status |
|---|---|---|
| Families rule: inputs (block fields through make-task's path; MANIFEST per-file times; nothing else opened) | scripts/rq3x_families.py:159-168 (derive_all), 196-201 (times); isolation.py:101-152 | OK, except the Jena times (F1) and the ablation tasks (F2) |
| 1 Groups, nine, sides | rq3x_families.py:95-99, 120-121; configs/rq3x.json groups | OK. The split's groups equal item 7's lists exactly (checked) |
| 2 (a)(b)(c) order, E1 draw | rq3x_families.py:54-81 (class_of, draw_order), 108-118 (walk) | OK. Matches my implementation in 500 random groups |
| 2 build check (guards, content check, missing cap; pass or fail only) | isolation.py:155-178 (build_passes, build_task dry_run) | OK |
| 2 later-row failure never moves the family; no isolated candidate | later.py:181-188; rq3x_families.py:139-141 | OK |
| 3 One task per family | rq3x_families.py:112-117 | OK |
| 4 Counted families, exchange_fx control | rq3x_families.py:121; rq3x_analysis.py:484, 492 | OK |
| 5 etth2/ettm2 out of every run, output and claim | rq3x_families.py:100-107 (never in a group); 165 derives them with the ETT2 flag; families.json "tasks" holds their block fields | Deviation (F2) |
| 6 Refused or not proposed | configs/rq3x.json never_used, copied into families.json (rq3x_families.py:223) | OK |
| 7 Candidates per group | taken from the committed split (digest pinned) | OK (verified equal) |
| 8 families.json content | rq3x_families.py:119-141, 212-226 | OK. Add the inspection log's path and SHA-256 (F1) |
| E2 row mapping, ffill extension | isolation.py:183-207 | OK. Exact against build_task (section 4) |
| Later segment: rows, fill, scaling, windows, halves | later.py:70-97, 355-370; scripts/rq3x_later.py:113-115 | OK |
| Isolated (i) row arithmetic | isolation.py:210-217, 318-340 | OK |
| Isolated (ii) Jena time map, 144-row fallback, one-day widening | isolation.py:222-315 | Logic OK. Source of the per-file times missing (F1) |
| Use: inference on the Mac; loader reads limited to scorer, one relaunch, verifier | later.py:256-328, 373-376 | OK. See F7 for how the scorer handles a refusal |
| Runs (a): record precedence XT > XT_PILOT > RQ3X_S296 by existence; pilot identity; determinism print | rq3x_records.py:149-188, 242-259 | OK |
| Runs (b): 32 ids, seeds 2022/2023, XT first | jobs.py:415-421; rq3x_records.py:262-272 | OK. The ids re-derive in test_external_later.py:503 |
| Runs (c): yaml config, instance_norm on and off, recipe(ref, 100, 100), seeds 2021-2030, best in epochs 1 to 30 | jobs.py:424-458; rq3x_analysis.py:419-424 | OK, except that a subset of seeds is accepted (F6) |
| Every record carries git hash, config, training, GPU, manifest digest | rq3x_records.py:123-146 (checked) | OK |
| Per family 1 (d, r, block bootstrap, rotation flag, exact sign-flip) | rq3x_analysis.py:194-212, 401-424 | OK |
| Per family 2 (ANOVA share and lower mean, twin shares, median, threshold, cap share per half) | rq3x_analysis.py:224-244 | OK |
| Per family 3 (pooled seed SD, twin-difference SD) | rq3x_analysis.py:215-221 | OK |
| Per family 4 (later items, CPU path, agreement, Spearman, top-10%, later rank, halves) | rq3x_analysis.py:258-377 | The halves lack the PatchTST/42 interval and agreement (F11). The rank tie rule is noted in R-c |
| Per family 5 shift; 6 split-half (A38's h) | rq3x_analysis.py:277-299, 465-482 | OK |
| Across 1 (A, exact sign test, Clopper-Pearson, split by sign-flip p) | rq3x_analysis.py:75-91, 490-504 | OK |
| Across 2 (d > 0 count, interval classes, sign test, exact Wilcoxon on r) | rq3x_analysis.py:109-126, 505-511 | OK |
| Across 3 (no hierarchical model) and 5 (no pooled MSE) | rq3x_analysis.py:524-525 | OK |
| Across 4 (one point per family, exact Spearman of shift against r) | rq3x_analysis.py:148-163, 512-523 | OK |
| Order: stage T gate (final_v2 or a dated owner decision); stage H release file; T before H | rq3x_config.py:81-92, 130-147; rq3x_analysis.py:588-599 | The decision quote can be bypassed (F3) |
| Refusals 1 to 5 | rq3x_families.py:129-131; later.py:181-188; rq3x_analysis.py:302-377, 406-452; rq3x_later.py:132-150; rq3x_records.py:79-99, 231-239; rq3x_analysis.py:187-191, 574-575 | Item 5 is incomplete (F8). The item 3 relaunch is noted in R-e |
| R1 builder | later.py:136-218; scripts/external_table.py:132-149 | OK |
| R2 loader, log, refusals logged | later.py:223-328 | OK |
| R3 metadata and isolation, synthetic tests | isolation.py; tests/test_external_later.py:46-251 | OK |
| R4 checkpoint re-score test; retention, deletion | tests/test_external_later.py:439; later.py:411-448; zrun (section 8) | OK, except the zrun symlink case (Z1) |
| R5 pt42 plan and shard_job refusals | jobs.py:440-458, 521-621; external_table.py:227-256, 273-298 | OK, except F6 |
| R6 y16 | jobs.py:74-77, 415-421 | OK |
| R7 MIG pin; Mac CPU | jobs.py:224-225, 546-547; later.py:373-376 | OK |
| R8 firewall | rq3x_guard.py; external_table.py:113-129; rq3x_later.py:61-67; tests | The functions are OK. The RL-side wiring is open (F12) and fails open in one case (R-b) |
| R9 cap | jobs.py:497-519 | The reading is accepted. The booking arithmetic is wrong (F4) and the cap can be bypassed through --out (F5) |
| Outputs and names | rq3x_later.py:17-20, 143-157; rq3x_analysis.py:541 | OK (array names ruled below) |
| Report gating, placement, May write | scripts/report.py:1221-1378 | OK |

Beyond A40, all harmless: the access log also records builds; R4 retention helpers exist in the repository
(later.py:411-448); rq3x_guard.later_files is shared with zrun; CPU validation per-window arrays are written (needed
by items 4 and 6).

## 3. Rulings on the developer's open readings

1. R9 "one relaunch included" read as the bookings plus the largest single shard: accepted. It matches A40's own
   planning arithmetic: nine long families give 441 SU booked, plus one 24.5 SU PatchTST/42 shard, which is 465.5 SU
   and under 500. Under a whole-spec reading the arithmetic would pass the cap. Accepted on two conditions:
   * "largest shard" is the time limit actually booked (F4);
   * every RQ3X spec is seen by the cap (F5).
   A relaunch spec is itself planned under the same cap.
2. Pilot timing replaces the seconds per epoch for grid configs only: accepted. A40 says "s for each shape becomes the
   pilot's ...", s42 is not named, and the pilot ran no PatchTST/42. Requiring the pilot logs for y16 and s296
   (jobs.py:571-572) is stricter than A40, which allows the planning values until the logs exist. Acceptable.
3. Item 4's sign from the CPU re-score: accepted. A40 item 4 states that both segments in that item come from one
   device and one code path. Recommended: print item 1's record sign beside it, with a flag when the two differ.
   They can differ only when item 4 drops seed pairs or at a near-zero d.
4. Array names: accepted. later_scores/<task>/<item>/<key>_s<seed>.npy holds the later scores and ..._val.npy the CPU
   validation scores. A40's <key>.npy cannot hold ten PatchTST/42 seeds of one key, and items 4 and 6 need the
   validation arrays. Record the names in docs/external_tables.md.
5. Owner decisions quoted from a committed PLAN: accepted as the place, because it is auditable. The check as written
   is not accepted (F3).
6. Ablation tasks' block fields derived with the ETTh2/ETTm2 flag: not accepted (F2).
7. "30-epoch cap" added to twin sentence 3: accepted. A40 says every twin-table sentence carries "one seed, 30-epoch
   cap", and report.py:1303 inserts the phrase verbatim right after "one seed".
8. plan --seed no longer required for pt42: accepted. --seed is still required for every non-RQ3X item
   (external_table.py:206) and for y16 and s296 (jobs.py:561-567). pt42 must still take exactly the registered seeds
   (F6).

## 4. Independent re-implementation (my own code; maximum differences)

* E2's row mapping against make-task: five synthetic worlds were built with tasks.build_task, which is unchanged
  since the pilot. Column j of concatenated source row g holds g + 1000 j, so every kept value names its rows. The
  worlds cover:
  * two to four appended files, with aggregation groups that straddle file boundaries;
  * aggregate_rows 1, 2 and 24, long and short shapes;
  * ffill, zero and none fills, leading drops of 1 to 3 aggregated rows;
  * capped blocks at seeded offsets of 98 to 564, plus one uncapped block.

  Results:
  * trainval.npy against E2's prediction: maximum absolute difference 0.0 in all five worlds.
  * ffill extension: a gap in channel v0 across the block start is filled from the aggregated row before the offset
    in all three ffill worlds. So the used rows do extend down to aggregated row lead.
  * The developer's block fields equal build_task's manifest in 5 of 5 worlds.
  * isolation.source_intervals equals mine for used and later rows in 5 of 5 worlds.
  * later.later_rows equals E2's later rows: maximum absolute difference 0.0.
  * Later rows filled from earlier values only: confirmed in the three ffill worlds.
  * E2's text and make-task's code path do not disagree.
* Isolation, with the Jena time map, the 144-row fallback and the one-day widening: 400 random worlds, 1,368 task
  checks (737 isolated, 631 not). In 213 checks only the Jena time map made the task non-isolated. My decision
  against isolation.isolation, with times read through the developer's file_times: 0 mismatches.
* Family draw (one generator per group, one permutation per non-empty class in E1's order, a class of one included):
  0 of 500 random groups differ.
* Exact sign test, n 1 to 12, every k: maximum difference 0.0. Registered values reproduced: 8 of 8 p 0.0078, 7 of 8
  0.0703, 7 of 7 0.0156, 6 of 6 0.0312, 5 of 5 0.0625.
* Clopper-Pearson (mine by bisection on exact binomial tails, theirs by beta quantiles), n 1 to 12: maximum
  difference 1.6e-15. 8 of 8 has a lower bound of 0.6306.
* Exact Wilcoxon (zeros dropped, midranks; mine by convolution of the null), 400 random vectors with ties and zeros:
  maximum difference in p 0.0 and in W+ 0.0. Registered values: n 8 minimum p 0.0078; W 3 gives p 0.039 and W 4 gives
  0.055; n 5 minimum 0.0625.
* Exact sign-flip, 300 random vectors: maximum difference 0.0.
* Exact Spearman (two-sided permutation), 61 cases n 3 to 8: maximum difference in rho 1.1e-16 and in p 0.0.
* Later windows (inputs from val_end - L, B - val_end - T + 1 windows) and halves: 275 cases, 0 mismatches.

## 5. Firewall (item 4 of the brief)

* No path writes later rows inside the repository or the tasks root:
  * build_later refuses a store inside the repository or inside, equal to or above the tasks root (later.py:167-170)
    and writes files 0444.
  * The scorer's arrays go to the scores root, checked outside the repository (rq3x_later.py:210), files 0444.
  * results/rq3x/later/<task>.json holds aggregates only.
  * Recommended: check the scores root against the tasks root as well.
* The loader logs before returning, logs refusals, and allows only the scorer's read, one logged relaunch at the same
  commit when no output exists, and the verifier's read (later.py:256-328). Held-out tasks are refused without the
  release file (later.py:317-318; tests). The loader checks only that the release file exists. The stage gates of
  both scripts require it committed (rq3x_config.py:144-146).
* R8 refusals: rq3x_guard refuses rows of RQ3X_S296, RQ3X_Y16 and RQ3X_PT42 and paths under results/rq3x/ or the later
  roots (tested). make-task refuses a task whose used rows meet a registered later segment
  (external_table.py:113-129, tested). The scorer cannot write to results/external/ledger.jsonl or results/runs/
  (rq3x_later.py:61-67). Nothing imports the later loader except the builder, the scorer and later.py
  (test_external_later.py:674-697).
* Reads of data/: only data/trainval/ (its MANIFEST.json and the ETTh1/ILI train and validation copies that
  make-task's content check already reads). Nothing reads results/final/, results/revalidation/ or
  results/test_access.log. results/test_access.log did not exist at 78ebde3e, so A40's "registered after the ETTh1
  test evaluation" clause is not triggered.

## 6. The Jena blocker

Structure check (key names, counts and formats only; no timestamp, row count or series value printed or used):

* MANIFEST.json, dataset raw/jena_roof_raw: 86 files declared (43 .csv and 43 .zip). Each file entry has only sha256
  and bytes. The entry's first_timestamp_kept, last_timestamp_kept and rows describe the whole folder.
* Dataset raw/weather_jena: one file (weather.csv) with sha256 and bytes. The entry has first_timestamp_kept,
  last_timestamp_kept and rows, which are that one file's. isolation.file_times already accepts this
  (isolation.py:252-254).
* logs/jena_roof_raw.inspect.json, SHA-256 c4cad1b9ea148e093d989d6b80abd06fca577bd605eb805a855ea11b6e1b1a12, 6,865
  bytes. Top-level keys: n_files, rows_total, first, last, header_variants, step_seconds_top, n_gaps_gt_10min,
  duplicate_timestamps, backward_steps, missing_-9999_by_col, per_file.
  * per_file holds 43 entries keyed by bare file name. Each has exactly first (str), last (str) and rows (int).
  * The 43 names equal the basenames of the 43 raw/jena_roof_raw/ files in configs/external_tasks.json: none missing,
    none extra. All 43 are declared in the MANIFEST.
  * All 86 timestamps parse as %Y-%m-%d %H:%M:%S, which is in isolation.TIME_FORMATS. Every rows value is a positive
    int, and last >= first for every file.
  * The per_file rows sum to rows_total, which equals the MANIFEST entry's rows; n_files is 43.
  * So the log holds first and last timestamps and row counts for all 43 files.
* The MANIFEST does not reference the log (its "logs" field is a 251-character string without the file name or its
  digest), so the log's SHA-256 must be pinned separately. The external MANIFEST.json's SHA-256 at this check is
  1886056823a0f6db287456a27115fae621c28eb251d47e40342f13d406f857ec.

Proposed dated note for docs/PLAN.md, placed directly after Amendment A40:

> ### Note on A40, 8 Dec 2026 (before any RQ3X value; code verifier finding): per-file times of the Jena roof files
>
> A40's Families rule and its "Isolated (ii)" take each Jena-pair file's first and last timestamp and row count from
> the external MANIFEST.json. Its raw/jena_roof_raw entry declares the 43 csv files with sha256 and bytes only; its
> first_timestamp_kept, last_timestamp_kept and rows describe the whole folder. The per-file values were written at
> fetch time (5 Dec) to /Users/diyap/leaguetst_external/logs/jena_roof_raw.inspect.json. The MANIFEST is not edited:
> its SHA-256 is pinned by committed artifacts. Wherever A40 names the external MANIFEST.json's per-file first and
> last timestamps and row counts:
>
> 1. For every raw/jena_roof_raw/ file listed in configs/external_tasks.json, they are per_file[<file name>].first,
>    per_file[<file name>].last and per_file[<file name>].rows of that inspection log. The log is read only when its
>    SHA-256 is c4cad1b9ea148e093d989d6b80abd06fca577bd605eb805a855ea11b6e1b1a12, the value configs/rq3x.json also
>    records under isolation.jena_roof_raw_times. A different digest, or a missing file name or field, stops
>    scripts/rq3x_families.py and make-task's R8 check, and nothing is written.
> 2. For raw/weather_jena/weather.csv, the only file of its MANIFEST entry, they are that entry's
>    first_timestamp_kept, last_timestamp_kept and rows.
> 3. Timestamps are read as YYYY-MM-DD HH:MM:SS. Nothing else of the inspection log is read: not its gap, duplicate,
>    step or missing-value counts.
> 4. results/rq3x/families.json records, for every Jena-pair file, the times and row count used and their source; the
>    reader's row count for the file (the block fields' rows per file) beside them; and the SHA-256 of the inspection
>    log and of the external MANIFEST.json (1886056823a0f6db287456a27115fae621c28eb251d47e40342f13d406f857ec when this
>    note was written). If the two row counts of a file differ by more than 144 rows, the inspection log does not
>    describe that file, and the script stops and writes nothing. A smaller difference is printed and changes nothing.
>
> Nothing else in A40 changes. The 10-minute step, the 144-row whole-file fallback and the one-day widening apply as
> written.

Code change it needs:

* configs/rq3x.json, isolation: add `"jena_roof_raw_times": {"path": "logs/jena_roof_raw.inspect.json", "sha256":
  "c4cad1b9ea148e093d989d6b80abd06fca577bd605eb805a855ea11b6e1b1a12", "section": "per_file", "fields": ["first",
  "last", "rows"], "timestamp_format": "%Y-%m-%d %H:%M:%S"}`. The file is not yet "after the first RQ3X value", and
  the dated note authorises the edit.
* leaguetst/external/isolation.py:
  * Add a loader that reads <external_root>/<path>, refuses a SHA-256 other than the pinned one, and returns only
    per_file.
  * file_times (isolation.py:241-263) takes that mapping. For rel under raw/jena_roof_raw/ it reads
    per_file[basename(rel)] (first, last, rows) with source "inspection log <sha12>". Otherwise it keeps the one-file
    dataset entry. A missing name or field raises MissingTimestamps.
  * jena_times passes the mapping through.
* scripts/rq3x_families.py:196-201: load the pinned log, pass it to jena_times, compare each file's rows with
  fields[...].rows_per_file (stop above 144), and add the log's path and SHA-256 to inputs_sha256 (rq3x_families.py:212).
* make-task's R8 check (isolation.py:359-384, called from external_table.py:113-129) should use the times that
  families.json recorded (families["jena_times"]), not re-read the MANIFEST. A Jena file missing from that record is
  refused. Without this change, every Jena make-task fails once families.json exists, with MissingTimestamps from
  isolation.py:256.
* Tests:
  * a synthetic inspection log with the real structure;
  * the digest-mismatch refusal;
  * a missing basename;
  * a row-count mismatch above 144 that stops the script;
  * weather.csv through the one-file entry;
  * make-task's R8 check from families.json's recorded times.

## 7. Findings

Required (F1 to F8, F11 and F12; F9 and F10 were downgraded to R-e and R-b; F12 is a carry-over item for attempt 4):

* F1. Jena per-file times: section 6. rq3x_families.py stops on the real MANIFEST (isolation.py:256-257). Blocks
  families.json.
* F2. Ablation tasks:
  * The problem: rq3x_families.py:165 reads etth2_long_ablation and ettm2_long_ablation through the ETT2 flag, and
    families.json:"tasks" (rq3x_families.py:222) records their block fields. A40, Families item 5, puts them out of
    every RQ3X run and output.
  * Why the read is unnecessary: their files are read by no other task and are not Jena files. Isolated (i) needs
    block fields only for tasks that read a common file, so isolation against them is settled by the file lists.
  * Fix: skip block-field derivation for any task whose files no other task reads and that holds no Jena-pair file
    (at least the two ablation tasks). Record "no common file, no Jena file: shares no source row" with the file
    list, and never pass allow_ett2 in RQ3X code. Add a test that families.json names no ablation task's fields.
* F3. Owner-decision check can be bypassed:
  * The problem: rq3x_config.committed_text_problem (rq3x_config.py:81-92) passes any text that contains a date and
    occurs in committed PLAN.md. `--final-v2-decision "8 Dec 2026"` returns '' from stage_gate("train"), which I
    verified. RQ3X_S296's --owner-decision has the same hole (external_table.py:239-242).
  * Fix: require at least one full line (60 characters or more) quoted verbatim from a block whose heading starts
    "## Owner decision" and carries a date. The line must name "final_v2" for stage T, or "RQ3X_S296" and the task for
    S296.
  * Tests: a bare date is refused, a sentence from A40 itself is refused, and a real decision line passes.
* F4. Booking arithmetic:
  * The problem: jobs.booking (jobs.py:497-505) sums per-shard time limits. zrun books array_size x one --time (the
    largest shard's limit). Compare zrun:547 `worst = bill * hours * ntasks`, plan_spec (jobs.py:164-168) and the
    printed command (external_table.py:216-220).
  * Short-task specs (PatchTST/42 short, Y16 short) have shards of different lengths, because seconds scale with W(f).
    For them worst_case_su under-counts, and so does the R9 cap.
  * Fix: worst_case_su = len(shards) x SU(largest limit), and largest_shard_su = SU(largest limit). Add a test with
    two short tasks of different W.
* F5. The R9 cap can be bypassed:
  * The problem: plan reads the existing specs from the folder of --out (external_table.py:186-195). An RQ3X spec
    written anywhere else does not see the others. The scorer and the analysis read specs only from
    results/external/specs/ (rq3x_later.py:218; rq3x_analysis.py:562).
  * Fix: for RQ3X items, refuse --out outside results/external/specs/. Require the registered names RQ3X_Y16_s<seed>,
    RQ3X_PT42_<shape> and RQ3X_S296_s2021 (one per task and seed if needed). Always read every spec in
    results/external/specs/ for the cap.
* F6. PatchTST/42 seeds:
  * The problem: plan_rq3x_spec accepts any non-empty subset of the ten seeds (jobs.py:555-559). R5 packs one shard
    of 20 runs per task, and configs/rq3x.json has runs_per_shard 20.
  * Fix: require seeds == the ten registered seeds, and refuse a task already held by another RQ3X_PT42 spec.
* F7. Scorer turns an operational refusal into a permanent registered one:
  * The problem: when load_later raises, score_task records the error as the family's later refusal and still writes
    results/rq3x/later/<task>.json (rq3x_later.py:107-111, 238-239).
  * Cases where this happens: a store that was never built; a rerun without --relaunch after a crash; a wrong
    --relaunch id.
  * Consequence: the output then blocks the one relaunch (later.py:278-279), and the registered primary loses a
    family through an operator slip.
  * Fix: only two refusals are written.
    * The families.json refusal (rq3x_later.py:104-105).
    * A build refusal that the access log records (AccessLog.last_build, later.py:251-253, with outcome "refused"),
      written with its reason (Refusals item 2).
    * Any other loader refusal stops that task and writes nothing for it.
  * Test: a missing store with no logged build refusal leaves no output.
* F8. Analysis completeness and Refusals item 5:
  * Problem 1: rq3x_analysis.py writes the stage output when a family has no scorer output, recorded as a "no scorer
    output" refusal (rq3x_analysis.py:342-343, 570-578). That reason is not registered, and the stage is then
    analysed once.
    * Fix: refuse (write nothing) when any stage task lacks results/rq3x/later/<task>.json.
  * Problem 2: the only input check on the scorer documents is the families.json digest (574-575).
    * Fix: check every scorer row's (item, config_id, seed, checkpoint_sha256, best_val_mse) against the record
      chosen now, and the scorer's specs digests against the current specs. Any difference writes nothing.
* F11. Halves:
  * The problem: A40 item 4 asks for "the same items on later-1 and later-2". pt42_later gives d, r and sign per half
    (rq3x_analysis.py:326-335) but no interval and no sign agreement.
  * Fix: add endpoint_bootstrap on the half's window columns and the agreement flag, both descriptive. The table items
    per half are already there.
* F12. R8's RL side is not wired:
  * The facts: leaguetst/rl4 is not on this branch. The attempt-4 branch worktree-agent-af9e20f22692d5983 has
    leaguetst/rl4/guard.py (ProvenanceAllowlist) and no reference to rq3x_guard, RQ3X or the external ledger.
  * Before any attempt-4 code reads results/external/ledger.jsonl or an XT table:
    * its table builder and every provenance allowlist call rq3x_guard.refuse_rq3x_rows and refuse_rq3x_path;
    * test_rl4_tables_call_the_rq3x_firewall (test_external_later.py:736-741) is strengthened to assert the calls in
      the builder and in each allowlist, not one import anywhere.
  * Log this in docs/ISSUES.md as a merge condition of attempt 4. It does not block this branch.

Recommended (not required):

* R-a. later.build_later should check the chosen candidate's isolated flag explicitly. Today it relies on
  later_refused (later.py:159-161), as load_later does at 315-316.
* R-b. make-task's R8 check fails open when block fields cannot be derived (external_table.py:121-125). build_task
  then refuses at the same step today, but fail closed once families.json exists.
* R-c. The later rank of the validation-best config counts ties in its favour (rq3x_analysis.py:252-255). Break ties
  by config id, as the top-10% overlap does. Float ties are improbable.
* R-d. Loader tamper resistance:
  * refuse a scorer first read when results/rq3x/later/<task>.json exists;
  * refuse any read when the access log is absent but later outputs exist;
  * require the release file committed in load_later as the stage gates do, and validate its fields (path, SHA-256
    and git hash, or the decision date and PLAN line).
* R-e. A diverged or off-recipe record keeps its ledger row. A relaunch under the same spec is skipped by
  run_task_entries' resume, and a manual rerun would create a duplicate that makes both scripts refuse
  (rq3x_records.py:68-70; rq3x_later.py:215-217; rq3x_analysis.py:559-561). Document that Refusals item 3's relaunch
  covers configs without a record. If a relaunch of a record that exists is ever wanted, accept exactly one later row
  per key when the earlier one is unusable (by order, never by value).
* R-f. Planning Y16: refuse a (task, seed) that XT already covers, or that another Y16 spec covers. Precedence already
  prefers XT, so this only saves SU.
* R-g. Label a family whose s296 table is not covered by XT and has no owner decision "not run for budget" (R9), not
  "missing or unusable" (rq3x_analysis.py:448-452).
* R-h. tsf files shared by two tasks (australian_demand): row arithmetic assumes the two tasks' chosen series share one
  start. Both tasks take all five series today. Assert equal start_timestamp metadata in derive.
* R-i. Record the accepted readings (section 3) in docs/external_tables.md.
* R-j. Critic's optional items, not applied: a whole-reading refusal for a later segment under 30 windows, and the
  no_isolated_candidate wording.

## 8. ~/leaguetst_zaratan (R4 and R8), against the backup ~/leaguetst_zaratan_backup_2026-12-08/

Diff: zrun, remote/remote.py, README.md and verify_log.md changed; tests/ is new. Nothing else differs.

* R8 scan:
  * remote.later_files (remote.py:41-55) has the same constants and logic as rq3x_guard.later_files. Both produced
    the identical list on an adversarial tree: symlinked directory (not followed by either), a file symlink named
    later.npy (found by both), case variants (missed by both, as both are case-sensitive), later.npy.bak,
    later_scores as a file name, nested results/rq3x/later.
  * remote.py scan adds a "later" section over the whole Zaratan leaguetst folder (remote.py:365-367). zrun adds a
    later-segment line to every fetch's verification (zrun:986). sync_tools runs before the scan (zrun:1027), so an
    old remote.py cannot be used.
  * zrun submit of an RQ3X or XT job runs later-scan after the cap check and before shipping, and refuses on any hit
    (zrun:579-582). The match is zrun:89 RQ3X_XT_COMMAND: it over-matches only, and every RQ3X job runs
    external_table.py.
  * zrun later-scan prints the scan.
  * Cost note: every scan walks the whole BASE (env/, code/, runs/). Expect seconds to a minute on Lustre.
* R4 retention:
  * with_retained (zrun:385-389) adds the five retained items to --ckpt-items for RQ3X and XT jobs only. Other jobs
    get their --ckpt-items unchanged, and the default "" or "*" still means all.
  * retention_check (zrun:412-434) checks every retained record's fetched checkpoint and per-window file against its
    SHA-256. It adds a line only for jobs holding such records.
  * The XT_PILOT fetch (PASS, 8 Dec) used the default (all checkpoints).
* R4 cleanup, zrun prune-ckpt (zrun:1174-1240), all or none:
  * it needs a PASS fetch;
  * it lists every ckpt/ and perwindow/ file on Zaratan with its SHA-256 and requires a Mac copy with the same
    SHA-256 for every one;
  * remote.py delete-ckpt re-hashes each checkpoint before deleting;
  * per-window files are never sent for deletion;
  * zrun deletes no Mac copy, and nothing else in zrun or remote.py deletes a checkpoint;
  * XT_PILOT follows the same rule;
  * each deletion and each refusal is logged.
* Other jobs' behaviour: unchanged, except the new later-segment line in every fetch verification, which R8 requires
  ("fails a job when any later file sits under the Zaratan leaguetst folder").
* delete-ckpt probes, run locally on scratch folders:
  * a per-window file: refused;
  * a path outside the job through "..": refused;
  * an absolute path outside the job: refused;
  * a wrong digest: refused;
  * a Mac copy: cannot be touched, since the command runs on Zaratan only.
* Z1, required: delete-ckpt can delete a per-window file through a directory symlink named ckpt inside the job's
  outputs.
  * The probe: an XT/ckpt link pointing to .../perwindow, with "XT/ckpt/k.npy" sent with the right digest. The file
    was deleted (my scratch copy only).
  * The cause: delete_ckpt checks only the unresolved parent's name and the final component's link status
    (remote.py:84-87).
  * Fix: also require resolved.parent.name == "ckpt", that no component between the output root and the file is a
    symlink (os.path.realpath(path) == os.path.normpath(os.path.abspath(path))), and that no "perwindow" component is
    in resolved.parts. Add this probe to tests/test_zrun_rq3x.py.
  * The pipeline never creates such links, but the brief's criterion is "never".
* Tests: `.venv/bin/python -m pytest -q -p no:cacheprovider ~/leaguetst_zaratan/tests` gave 20 passed in 3.5 s.
  * jobs.jsonl, verify_log.md, zrun and remote.py had the same SHA-256 before and after.
  * No file was added under tests/ or remote/.

## 9. Changes required before merge

1. F1: the dated PLAN note in section 6 (owner commit) and its code change: configs/rq3x.json
   isolation.jena_roof_raw_times; isolation.py's pinned inspection-log loader and file_times; rq3x_families.py's
   loading, row-count check and inputs digest; make-task's R8 check using families.json's recorded times; tests.
2. F2: no ETTh2/ETTm2 read or block field in RQ3X code; isolation against them from the file lists; test.
3. F3: decision quotes must be full owner-decision lines with the required keyword; tests with a bare date and with
   an A40 sentence.
4. F4: booking as array_size x the largest limit; test with short tasks of different W.
5. F5: RQ3X specs only in results/external/specs/ under the registered names; the cap reads that folder; test.
6. F6: pt42 plans exactly the ten registered seeds (20 runs per shard), one PT42 spec per task; test.
7. F7: the scorer writes only registered refusals (families.json or a logged build refusal); any other loader refusal
   writes nothing for that task; test.
8. F8: the analysis refuses when any stage task lacks scorer output, and cross-checks scorer rows and spec digests
   against the current records and specs; tests.
9. F11: PatchTST/42 interval and sign agreement on later-1 and later-2 (descriptive); test.
10. Z1: delete-ckpt symlink hardening and its probe test in ~/leaguetst_zaratan/tests.
11. F12: an entry in docs/ISSUES.md making the RL-side wiring of rq3x_guard a merge condition of the attempt-4 branch.

After items 1 to 10, re-run the four new test files, the external and report tests, ~/leaguetst_zaratan/tests and
the full suite, and have this verifier confirm. Then results/rq3x/families.json may be produced (A40, Committed
before the first value, item 4).
