# Confirmation pass: CG15 to CG19 fixes

Verifier: independent agent, 10 Dec 2026. Code: worktree agent-af9e20f22692d5983 at 4c7dd9a7. Commits since my FAIL at
e014b4e2:
* 8648d142, a merge of main, which brings A42 and A43 (aa6097b2) and the critic's Addendum 6 note (0a984122) at the
  end of docs/PLAN.md;
* 1725d330;
* 4c7dd9a7.

I checked against the note's three readings and the registered A42.5, A42.7, A42.14 and A42.23.

Limits kept:
* No table built from real files and no teacher stage run. Every check used synthetic or fixture tables.
* Not opened: data/, results/final/, results/revalidation/, the fingerprints' values, raw benchmark files.

Scratch work is in /private/tmp/claude-501/s/446197880188/scratchpad/r7/.

## Verdict in one paragraph

Every item of my FAIL is fixed, the critic's C1, C2 and note item 2 are implemented as written, and the per-draw
copies cannot launder a table. One new defect blocks the teacher run:
* The opaque table code is a hash of `table.table_id`, and a pool table drawn as it is keeps its table_id. Two such
  draws among the teacher's 500 tables therefore share one code.
* teachers.py marks the best 2 episodes per draw position. sft.select_episodes, both in R's count and in the SFT,
  groups rows by that code.
* On such a duplicate the two disagree, and run_teachers raises "the SFT's selection differs from the teacher's best-2
  marks" after every episode has run.
* With real pools, a duplicate is near certain. Tier C alone, 13 tables taking a quarter of the pool draws, gets about
  12 as-is draws.

The fix is small and local. Verdict: PASS WITH FIXES, the one fix being required before the teacher run. Nothing in
the code blocks a tier-a build.

## 1. Tests

| Run | Result |
|---|---|
| Full suite, detached, at 4c7dd9a7 (`pytest -p no:cacheprovider -rs`; addopts supplies -q; log .../r7/pytest_full.log) | 1,390 passed, 8 skipped, 0 failed, exit 0, 367.3 s. This matches the integrator's count. |

## 2. Items

| Item | Status | Evidence and counter-case |
|---|---|---|
| C1 (note item 1) | FIXED | read_hpob builds every HPO-B table with `hpob_table(..., "pairs")`. Under `--hpob-rule tasks` the stricter refusal applies only after the size rule and leaves "passes" true, so `hpob_overlap`'s counts are equal under both rules. The counts come from ids only: pool and V tables on a meta-test task, meta-test pairs and tasks with such a pool table. [m] is `meta_test_pairs_with_a_pool_table`, read by `a43_m`. build_bundle refuses a tier-a manifest whose hpob_rule is not "pairs". Test `test_c1_the_cross_space_overlap_is_counted_under_both_rules_and_a_tasks_manifest_is_refused`. |
| C2 (note item 3) | FIXED | TableSampler.surrogate_space picks a family uniformly among PatchTST and each admitted Tier A source, then one of that source's tables' spaces. surrogate_spaces is gone from the code (grep finds it only in old docs). make_core and teacher_core pass `[grid]`. My counter-case: 3 Tier A sources holding 38 sparse tables give PatchTST 0.252 of 20,000 draws, against 1/(1+3) = 0.25. In round 1 the same layout gave 1/39. Test `test_c2_a_surrogate_space_is_drawn_by_family_then_by_table`. |
| Note item 2 | FIXED | The draw log carries root_builder and transforms. `core.draw_kind` and `draw_shares` report realised kind shares and the twin share. My sparse-only pool (1,500 draws, registered mixture): surrogate 0.665, pool as-is 0.244, relabelled 0.000, shuffled 0.048, subsampled 0.043; twin share 0.205. A table with no reversible field gets no twin. batch_advantages keys a unit by pair id or by group index (`f"#{i}"`), so a single is a unit of one toward the cap. Tests `test_note_item_2_the_realised_draw_shares_come_from_the_logged_transforms` and test_rl4_core.py. |
| F3 (one ReST-EM selection) | FIXED, but see N1 | teachers.py writes teacher_rows.jsonl with every episode's rows, and the bundle ships it. R = len(select_episodes(every, 2/4)): the same function and fraction (0.5) as train.py's SFT on the same file, cross-checked against the teacher's marks. Test `test_teacher_runner_runs_four_tpe_searches_at_k8_and_keeps_the_best_two`. It draws surrogates only, so it never meets N1. |
| F4 (V never read by training) | FIXED | tablefile.bundle_pool reads pool.json and its files only. bundle_v serves the gates. Test `test_f4_a_training_core_never_opens_v` runs make_core(bundle=...) in a fresh interpreter under an audit hook watching v.json and every V file and records 0 opens. The previous bundle_pool opened them all, so the test can fail. |
| F5 (teacher gate) | FIXED | `a42_commit_problem`:<br>• aa6097b2: accepted;<br>• a5bff427 and 0a984122: refused, "does not add '## Amendment A42'";<br>• an unknown object: refused, "names no commit". |
| Per-draw copies (Table.tagged) | FIXED, no laundering found | A tagged copy is registered as made here only when its source is, with the source's generator root. The source's params are never written. BundleGuard accepted:<br>• a tagged copy of a recorded file table, and a relabel of one;<br>• a tagged copy of a surrogate made in the process.<br>It refused:<br>• a tagged copy of an unrecorded file table, and a relabel of one;<br>• a tagged copy of a pickled surrogate;<br>• a tagged copy of forged derived provenance;<br>• a tagged surrogate whose obs, latent or provenance was rebound after tagging;<br>• a tagged surrogate given params seed "x".<br>Only params, which the guard does not trust for identity, can change, and name rules still apply to table_id, dataset and description. Test test_rl4_core.py (two as-is draws of one pool table give two pairs with different ids, filtered as two units; the shared table is unchanged). |
| V in the gates | FIXED | rl4_gates.v_set returns the bundle's V Tier A tables (bundle_v, each file checked against the committed manifest) plus n Tier B surrogates at V's seeds. `--bundle` is passed by zaratan_8b's gate jobs. Checked in the F4 test (`v_set(2, bundle, manifest)` gives the meta-validation table and 2 surrogates). Low: the gate process does not also run BundleGuard over V's Tier A tables. They are covered by the guard record and the manifest sha256, so this is symmetry only. |
| Held-out tasks at the venue | FIXED | `held_out_tasks()` reads the committed split, digest-checked: A43's held-out groups and the ablation tasks. That gives 6 names: beijing_aotizhongxin_long, beijing_changping_daily_short, nn5_daily_short, solar_long, etth2_long_ablation, ettm2_long_ablation. The names go into tier_c_sources.json and both guards. ProvenanceAllowlist.reason refuses a Tier C table whose dataset or task is one of them. Test `test_a43_s_held_out_and_ablation_tasks_are_refused_at_the_venue_by_name`. |
| PD1 provenance | FIXED | source names all four files; params["pd1_sources"] lists each path and sha256. Test `test_pd1_provenance_names_every_source_file`. |

Regressions: none found apart from N1.
* `TableSampler.__call__` adds a twin only when both fit, as before.
* An as-is draw is now a tagged copy with the same content digest.
* `draw_kind` classifies tagged as-is copies and the relabel fallback as "pool".
* `rl4_c_pick.py` arrived with the main merge and is outside this scope.
* The branch now contains aa6097b2 and 0a984122.

## 3. New finding

| # | Severity | Due | Finding | Fix |
|---|---|---|---|---|
| N1 | Required fix | before the teacher run | Core.table_id is "tab" + sha256(table.table_id)[:12] (core.py:317-321). A pool table drawn as it is, and the relabel fallback, are tagged copies that keep table_id, and their twins' ids derive from it. So two such draws among the teacher's tables share a code. teachers.select marks the best 2 per draw position, while sft.select_episodes, used for R and by the SFT, groups rows by the code: 8 episodes pooled, best 4 kept. Counter-case (.../r7/dup_teacher.py): 12 teacher tables from 2 recorded pool tables give 10 distinct codes, and run_teachers raises RuntimeError after running every episode. Real pools make a duplicate near certain (Tier C: about 12 as-is draws over 13 tables), so the teacher run would fail at its end. Training is not affected, since filter units are keyed by pair id or group index. | Make the code unique per draw (for example, a per-draw table_id on tagged copies, or the draw position in the code), or group the ReST-EM selection by a per-draw key carried in each row. Add a teacher test whose 500-style draw repeats a pool table. |

## 4. Does anything block a tier-a build from real raw files on the Mac?

Nothing in the code does:
* A42 and the note are committed and are ancestors of HEAD.
* The A41 gate passes at this checkout: all six items tracked and unchanged.
* git_label is clean, 4c7dd9a7 with no "-dirty".
* ~/leaguetst_external/tables/v2 does not exist yet; v1 alone is present and never read.
* The stage uses only the external MANIFEST, the raw HPO-B meta-train and meta-validation files, the meta-test file's
  keys and digest, LCBench data_2k_lw through leaguetst.lcbench, and the four PD1 files. It writes nothing per table to
  the screen.

Practical points for the run:
* Run it from main after this branch is merged, so the manifest's git label names a main commit.
* Read [m] from the manifest's hpob_overlap, for A43.7.
* N1 does not affect tier-a; it must be fixed before the teacher stage.

Verdict: PASS WITH FIXES

## 5. Follow-up: N1 at e4039beb (10 Dec 2026)

Branch head e4039beb: main's f77367e5 plus one commit. The diff f77367e5..e4039beb touches leaguetst/rl4/core.py,
scripts/rl4_gates.py and tests/test_rl4_build_tables.py (one new test). No existing test changed.

Full suite, detached, at e4039beb (log /private/tmp/claude-501/s/446197880188/scratchpad/r8/pytest_full.log):
1,391 passed, 8 skipped, 0 failed, exit 0, 371.5 s. This matches the integrator's count.

| Check | Result |
|---|---|
| My 12-from-2 case (.../r7/dup_teacher.py) | Before: 10 distinct codes and a RuntimeError from run_teachers. Now: 12 distinct codes, and run_teachers finishes with 48 episodes. TableSampler._base tags an as-is draw and a relabel fallback with params["draw"] = u<update>-<index>. A twin inherits the tag through Table.derived's params. Core.table_id hashes table_id + "\|draw:..." when the tag is present. Test `test_n1_a_pool_table_drawn_again_gets_its_own_code_and_the_selections_agree`: a repeated pool table, as-is and through the fallback, gives one code per position, and R, the SFT's selection and the teacher's marks agree at 2 per position. |
| No leak | Codes are "tab" plus 12 hex digits of a sha256; none contains the id or source text (my run and the test's regex). As before, someone holding the candidate ids could recompute a code. The code was never a secret, and the model cannot invert it. |
| Deterministic across a resume | The tag is the update index and the position in that update's draw. Both follow the sampler's generator, which the core's saved state restores. Two fresh cores drawing the teacher's tables gave identical code lists (.../r8/codes.py). |
| Training filter units | Unchanged. batch_advantages still keys a unit by Group.pair (antithetic_pair's per-position id) or `#<group index>`. params["draw"] does not enter the content digest or the guard. |
| Low item: shared guard | `core.bundle_guard` is make_core's old guard construction moved unchanged into one function. rl4_gates.v_set now runs it over V's Tier A tables (`.check(tier_a)`); they are recorded in the guard record by build_bundle_record. |
| Regressions | None found. |

Residual note (low; no action required before the teacher run): a successful relabel carries no draw tag. Its id is
table_id + "~r" + a hash of the mapping, so two relabelled draws of one pool table that pick the same mapping would
still share a code. run_teachers' cross-check would then stop the run loudly. Counted with .../r8/codes.py:
* an s296 Tier C space (the relabelling permutes three fields and the 74 architecture blocks) gave 5,000 distinct ids
  from 5,000 seeds;
* a 4x4 two-field grid gave 336 distinct ids from 500 seeds, and 58 codes from 60 draws.
* A grid that small cannot enter the pool, because MIN_CELLS is 100. For a table of 100 or more cells the mapping count
  is large, and so few relabelled draws fall on one table that a collision in a 500-table teacher run is improbable.

Tagging every pool-derived draw with its position would remove the case entirely; this is a one-line change in
TableSampler._base.

Follow-up verdict: PASS

## 6. Follow-up: the residual note at f68dc3fb (10 Dec 2026)

Branch head f68dc3fb: main's f599ec21 plus one commit. The diff touches core.py (TableSampler._base and
Core.table_id's docstring) and adds one test; no existing test changed. TableSampler._base now tags a per-draw copy
of the pool table with params["draw"] = u<update>-<index> before any relabel, shuffle or subsample, so every
pool-derived draw, and its twin, carries its position into the code.

Full suite, detached, at f68dc3fb (log /private/tmp/claude-501/s/446197880188/scratchpad/r9/pytest_full.log):
1,392 passed, 8 skipped, 0 failed, exit 0, 371.5 s. This matches the integrator's count.

Checks (.../r9/check.py):
* My small-grid case: 60 relabelled draws of one 4x4 pool table still give 58 distinct table ids, since two draws
  picked the same mapping, but now 60 distinct codes. Before: 58 codes.
* The tag does not enter the content digest (a tagged copy's digest equals the pool table's), nor the guard.
* BundleGuard admits a draw exactly when its source is admitted, for each kind (as is, relabelled, partially shuffled,
  subsampled; 8 draws each): 8 of 8 from a recorded pool table, 0 of 8 from an unrecorded one.
* Stable across a resume: two fresh cores drawing the same teacher tables gave identical code lists.
* New test: test_two_relabelled_draws_with_the_same_mapping_get_distinct_codes_and_the_selections_agree.

Regressions: none found.

Follow-up verdict: PASS
