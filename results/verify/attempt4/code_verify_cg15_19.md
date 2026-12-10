# Code verification: A42.23 CG15 to CG19 and the training-bundle entry point

Verifier: independent agent, 10 Dec 2026. Code: worktree agent-af9e20f22692d5983 at e014b4e2. That is a5bff427 plus:
* 2b75a896, the merge of the 8 Dec builder branch;
* e014b4e2, which adds CG15 to CG19, the bundle stage and tablefile v2.

Verified against the registered text on main (docs/PLAN.md at aa6097b2): A42.5, A42.7, A42.14 (R) and A42.23 (CG15 to
CG19, CG29). This branch does not contain aa6097b2.

Limits kept:
* Not opened: data/, results/final/, results/revalidation/, the fingerprints' values, any raw benchmark file. The
  only HPO-B task counts used come from the external MANIFEST's metadata.
* No Zaratan, Modal, push, Claude call or code edit.

Scratch work is in /private/tmp/claude-501/s/446197880188/scratchpad/r6/.

## Verdict in one paragraph

The converters, pool weighting by source, the Tier C checks, the freeze record and the bundle and table-file path
implement CG15, CG16, CG17, CG19 and CG29 as registered. The teacher runner matches A42.5 on its own terms.

Four problems stand between this code and the teacher run or the first SFT student:
1. **Sparse spaces break the mixture.** Real Tier A spaces are sparse, so most admit neither a relabelling nor an
   antithetic twin. The sampler then silently shows a "relabelled" draw as the table as it is. In my synthetic run,
   73% of pool draws came out unchanged, against A42.5's 25%, and no table had a twin.
2. **Tier B spaces are weighted uniformly.** Tier B surrogates pick one space uniformly among the PatchTST space and
   every distinct Tier A space. With hundreds of HPO-B tables, PatchTST-space surrogates nearly vanish. A42.5 is silent
   on this weighting.
3. **ReST-EM is applied twice.** teachers.py writes the best 2 of 4 episodes per table, and train.py's SFT, held at
   keep_fraction 0.5, halves them again to 1. A42.5 and A42.6 register 2.
4. **A training process reads V.** make_core loads V's Tier A tables into the training process, against A42.5's
   "never read by a training process".

Items 1 and 2 need a ruling (a dated addendum, before any attempt-4 value exists). They decide the teacher run's
tables. Items 3 and 4 are small code fixes. The `--a42-commit` gate is also too weak. Verdict: FAIL, narrowly: every
CG item is in place, but the teacher run should not start before these are settled.

## 1. Tests and checks

| Run | Result |
|---|---|
| Full suite, detached, at e014b4e2 (`pytest -p no:cacheprovider -rs`; addopts supplies -q; log .../r6/pytest_full.log) | 1,380 passed, 8 skipped, 0 failed, exit 0, 367.7 s. This matches the integrator's count. |

My checks (all synthetic, no real file):
* mixture.py, random configurations binned at quartiles:
  * 2 and 3 fields: full grids, so relabelling and reversal on every field.
  * 5 fields and 450 records: 371 of 1,024 cells, no relabel field, no reversible field.
  * 7 fields and 2,000 records: 1,877 of 16,384 cells, none.
  * 9 fields and 300 records: none.
  * A 5-field pool table under the registered mixture gives these pool draws: as-is 72.9%, partially shuffled
    13.8%, subsampled 13.3%, relabelled 0%. Registered, as shares of pool draws: as-is 25%, relabelled 50%, shuffled
    12.5%, subsampled 12.5%.
* surrogate_spaces with 20 tasks of one 5-field search space: 21 spaces, so the PatchTST space gets 4.8% of Tier B
  draws. With HPO-B v3's 758 meta-train tables (MANIFEST metadata), the share would be about 0.1%.
* sft.select_episodes on a table's 2 selected episodes at keep_fraction 0.5: 1 episode kept.
* `git cat-file -e a5bff427^{commit}` succeeds. That commit predates A42's registration, so the teacher gate accepts
  it, and aa6097b2 is not an ancestor of this branch.

## 2. Items

| Item | Status | Evidence |
|---|---|---|
| CG15 converter rule | FIXED | tables.from_records:<br>• numeric fields with more than 4 distinct values are binned at quartiles of the configuration column only (`_bin_edges` on the field's values, never the response);<br>• a score to maximise is flipped;<br>• every record of a cell is kept as a draw, in seed then record order, each with its own curve, never averaged;<br>• no cost means 1 per lookup.<br>keep_or_refuse writes a table only with at least 100 cells and only after HeldOutGuard, with the committed fingerprints, passes it. Tests: test_rl4_tables.py `test_from_records_keeps_every_record_of_a_cell_as_a_draw_with_its_curve`; test_rl4_build_tables.py `test_tier_a_stage_keeps_refuses_and_drops_by_a42_5`. No other caller depended on the old `merged` behaviour. |
| CG15 HPO-B v3 | FIXED | Only meta-train goes to the pool and meta-validation to V. A meta-test pair, and a pair the side's file does not list, are refused. The meta-test file is never converted: it is hashed and its keys are read by regex, and X and y are never decoded. Constant fields are dropped, accuracy is flipped, and metric_split is "unstated", admitted only through the HPO-B entry's unstated sources. The external MANIFEST's HPO-B files are those I checked at the round-3 follow-up. Tests `test_hpob_converter_follows_the_split_files` and `test_hpob_split_lists_come_from_the_files_keys_only`. |
| CG15 LCBench | FIXED | lcbench_gate requires A41's items 1 to 3 tracked and unchanged, otherwise the family is "deferred". Reading goes through leaguetst.lcbench (read_lw; test keys never leave the parser). The value is val_cross_entropy at epoch 50 (val[49]), the curve is epochs 1 to 50, and each lookup is charged 50 epochs, so full_run_epochs is 50. Tests `test_lcbench_waits_for_a41_s_items` and `test_the_a41_gate_reads_the_committed_items`; the stage test checks that the test cross-entropy value never appears. |
| CG15 PD1 | FIXED (low note) | The value is the best validation error rate, with the validation error-rate curve when every trial has one. Keys containing "test" are dropped at parse. Note: the provenance names only the last of the four PD1 files as source and sha256, although the records come from all four (params list them). |
| CG15 refused families | FIXED | NAS-Bench-201, icml-deepar, FCNet and XGBoost are recorded "refused", "opened": False. No file of theirs is touched. |
| CG16 pool weighting | FIXED | TableSampler.sources groups by params["pool_source"] (hpob, lcbench, pd1, tier_c; set by the builder and by tablefile.bundle_pool) and draws a source uniformly, then a table. Test `test_pool_draws_pick_a_source_uniformly_then_a_table_within_it`. |
| CG17 Tier C | FIXED (low note) | tier_c_table:<br>• checks the split by its digest (pinned 4f6adb0a..., the XT_PILOT spec's) and refuses a task off the training side;<br>• refuses RQ3X rows and paths;<br>• keeps only item XT, seed 2021, exactly 296 configs;<br>• requires the task manifest's content-check maximum below 0.98, carried as a passed check by the registered checker external_content_check_v1.<br>Tests `test_tier_c_is_checked_by_the_split_digest_side_and_r8` and `test_the_builder_and_its_libraries_never_load_the_later_module`. Note: a Tier C table's source sha256 is a digest of its XT rows, registered through the bundle's tier_c_sources.json, not a file in the external MANIFEST as A42.7 rule (2) words it; one sentence would align the text. |
| CG18 teacher runner | FIXED on its own; see F3 and F5 | teachers.py:<br>• 500 tables from core.training_tables with the generator seeded 20261208 (antithetic twins counted, as training counts them);<br>• 4 OptunaTPE searches at seeds 0 to 3, k 8 (eight asks before the tells, baselines.py:212-220), budget 50, all refused otherwise;<br>• the best 2 per table by terminal return; R = the selected episodes' rows (A42.14);<br>• Claude replacement table by table in the sampler's order, only while 4 whole-search reservations fit the phase cap and the total cap, stopping at the first that does not; a table with a failed Claude search keeps TPE's;<br>• Claude tables are anonymised; outputs are written with write_hidden, and only counts are printed.<br>Tests `test_teacher_runner_runs_four_tpe_searches_at_k8_and_keeps_the_best_two` and `test_claude_replaces_tpe_table_by_table_while_four_whole_searches_fit`. |
| CG19 freeze | FIXED | freeze.write_hidden returns only a sha256. write_freeze_record refuses an unknown or missing XT-derived name or any non-digest value. Test `test_xt_derived_outputs_are_written_unseen_and_the_freeze_record_holds_hashes_only`, which uses capsys to check nothing is printed. |
| Bundle stage and tablefile v2 | FIXED (F4 and a low note) | build_bundle:<br>• refuses a non-empty folder;<br>• copies kept pool and V tables, and writes pool.json, v.json (V's seeds 2e9 to 2e9+99 and 900 to 903), tier_b.json, tier_c_sources.json, the external MANIFEST and, when given, the teacher rows;<br>• then runs guard.build_bundle_record (CG29) and write_bundle_files_manifest.<br>tablefile: a deterministic .npz with no pickle (load with allow_pickle=False); load_table refuses a header digest mismatch; a loaded table is never registered as made in the process. bundle_pool checks every file against the committed manifest. Test `test_the_bundle_chains_the_tables_teachers_record_and_manifest`. Low: bundle_pool returns an empty pool, not a refusal, when the manifest lists no pool.json, so a mis-built bundle trains on surrogates only. A42.5 says "Training starts only when every training-side Tier C table exists or has a registered refusal", and nothing checks that at the venue. |

## 3. Findings

| # | Severity | Due | Finding | Fix |
|---|---|---|---|---|
| F1 | Ruling needed | before the teacher run | **Sparse Tier A spaces.** A Tier A space holds only the cells its records reached. For 5 or more fields (most HPO-B v3 spaces, LCBench's 7 fields) relabel_fields returns no field and reversible_fields none. core.py:204-205 then treats a "relabelled" draw as the table as it is, and TableSampler.__call__ adds no antithetic twin. Under A42.5's mixture, such a source's pool draws become about 75% as-is (my run: 72.9%) instead of 25%, with no relabelling and no pairs. A42.5 registers "relabelled pool table 0.2" and "each drawn table is followed by its antithetic twin". The draw log records the real builders, so the shift would be visible, but it is neither registered nor disclosed. Identity: this leaks nothing held out. Held-out tables are never in the pool, the opaque table code and the anonymised half are unchanged, and an as-is or partly relabelled copy is admitted only by its own or its root's recorded digest. The cost is to the registered mixture and pairing, which the teacher run inherits ("the same mixture ... as training"). | A dated ruling before the teacher run: either accept and disclose the fallback (and the critic's pending "a table drawn without a twin is filtered alone"), or define a relabelling for sparse spaces (for example, redraw the kind), then re-verify the sampler. |
| F2 | Ruling needed | before the teacher run | **Tier B space weighting.** surrogate_spaces (core.py:518) gives the PatchTST space and each distinct Tier A space equal weight. Each HPO-B task's binned cells differ, so every table is its own space. With HPO-B v3's 758 meta-train tables plus PD1 and LCBench, PatchTST-space surrogates fall to about 0.1% of Tier B draws (60% of all draws). Most training and teacher tables would then be surrogates over HPO-B-like spaces, and the targets' space would come almost only from Tier C (a quarter of pool draws). A42.5 lists the spaces but no weights. | A ruling on the weights (for example, half of Tier B on the PatchTST space and the rest by source, then space), before the teacher run, which uses this sampler. |
| F3 | Required fix | before the first SFT student | **Double ReST-EM.** teachers.py writes sft_rows.jsonl with the best 2 of 4 episodes per table, and the bundle ships only that file (rl4_build_tables.py:528). train.py run_sft (line 102) applies sft.select_episodes at keep_fraction 0.5, which SFT_REGISTERED forces, so each table keeps 1 episode. A42.5 says best 2 per table; A42.6 says best half. The SFT would train on about half of R. | Select once: the SFT reads the pre-selected rows without reselecting, or the bundle ships every episode's rows and only train.py selects. R must count what the SFT trains on. Test the chain from teachers to SFT examples. |
| F4 | Required fix | before the first training job | **V read by training.** make_core (core.py:513) calls tablefile.bundle_pool, which loads every V Tier A table (tablefile.py:149-150) before make_core discards them. A42.5: "Validation set V (gates only; ... never read by a training process)". | A pool-only loader for make_core. Add a test that a training core never opens v.json's files. |
| F5 | Fix | before the teacher run | **Weak `--a42-commit` gate.** stage_teachers (rl4_build_tables.py:481) checks only that the named object is a commit. It accepts a5bff427, which predates A42's registration, and this branch does not contain aa6097b2. | Require the named commit to be an ancestor of HEAD and to add "## Amendment A42" to docs/PLAN.md. Run the teacher stage from main after the merge, recording that commit. |

Low notes (no action needed for the teacher run):
* PD1's provenance names one of the four files.
* The Tier C source-registration sentence for A42.7.
* bundle_pool's silent empty pool.
* The meta-test file is read in full to hash it and list its keys; its values are never decoded.

Real data and v1:
* Nothing reads ~/leaguetst_external/tables/v1 or the set-aside 8 Dec episodes. grep finds no path to v1. The
  builder's default output is tables/v2, and the teachers read only the v2 manifest's tables.
* Nothing ran on the real raw files:
  * tables/v2 does not exist, and no v2 manifest exists anywhere I looked.
  * The tests build synthetic files in tmp_path.
  * The raw files' atime is 5 Dec, but that is not evidence: v1 was built from them on 8 Dec without changing it.

Regressions: none found.
* from_records has no other caller.
* The guard change only adds the external content-check name to the registered checkers.
* The suite passes.

## 4. The two gaps the integrator left open

* **V's HPO-B meta-validation tables are not wired into scripts/rl4_gates.py.** This blocks neither the teacher run
  (teachers never read V) nor the bundle (v.json is built and recorded). It blocks the gates, G-RL onward, and must be
  in place, with V's table list for A42-M, before G-RL.
* **A43's held-out Tier C digests are not refused by the guard.** This does not block the teacher run. The builder
  refuses every off-training-side task by the pinned split digest (CG17), and the venue admits only recorded tables, so
  no A43 table can enter the pool. A digest refusal would be defence in depth; add it before the bundle ships.

Verdict: FAIL
