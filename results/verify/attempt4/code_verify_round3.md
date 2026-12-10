# Independent verification of the attempt-4 code, round 3

Verifier: independent agent, 10 Dec 2026. Code: worktree agent-af9e20f22692d5983 at c988503a. The new commits since
round 2 (f80dc25b) are dcf5ebad, 70e3148b, 5ccd028a (a merge of main) and c988503a.

Scope:
* my round-2 open items: B1, B2, B8, Z2, Z3 and Z4 (partly fixed), and N1, N6, N7, N11 to N14 and N16 (new);
* regressions in what the integrator touched;
* the two paragraphs the critic will turn into registration wording.

Not opened: data/, results/final/, results/revalidation/, the values of heldout_fingerprints.json. No Zaratan, Modal,
push, Claude call or code edit. Scratch work is in /private/tmp/claude-501/s/446197880188/scratchpad/r3/.

## Verdict in one paragraph

Almost everything is fixed, and the risky new code is sound:
* N1: BundleGuard now accepts the sampler's registered copies of a recorded pool table. My round-2 check passed 48 of
  48 draws, up from 10.
* B8: the update count is checked against the arm's registered preset, through train.py's own path.
* The firewall roots now include zrun's code copies. Shell strings, `sh -c`, cwd-relative paths and os.spawn are refused.
* The beegfs quota is read when the job starts.
* The booking arithmetic counts each smoke once and finished jobs at their spend.
* G-RL gates every other policy.
* The gates share one search set per policy and take finished policies only.
* The filter-restore test exists and fails when restore is disabled.

Two items are not fully fixed. Both have small, well-defined fixes:
* B1, the smoke's criterion (b): a measured gap above 0.05 makes the trainer raise MismatchStop inside the smoke, so
  the smoke crashes without measure.json. A real (b) failure would then look like a software error ("no gate result,
  rerun") and never make the card ineligible as A42.13 row 2 says. Due before G-S.
* N9, part of Z3: fetch_checkpoints.py handles checkpoints/ only. League snapshots pruned from the pool stay on
  scratch with no sha256 record and are never copied or deleted, which A42.4 requires. Due before league training.

The rest are low-severity notes.

## 1. Tests

| Run | Result |
|---|---|
| Full suite, detached, at c988503a (`pytest -p no:cacheprovider -rs`; addopts supplies -q; log .../r3/pytest_full.log) | 1,354 passed, 8 skipped, 0 failed, exit 0, 353.8 s. Skips: ConfigSpace 1, smac 3, test_anova_halves real-ledger 4 |
| ~/leaguetst_zaratan/tests/test_zrun_book.py (fakes only) | 2 passed |

Counter-cases I ran (scripts in .../r3/ unless stated):
* updates_bypass.py: train.py's path (preset rewritten, core built from it) is now refused at 37 updates and accepted
  at 100 and 150, for grpo_v3, league_v3 and shuffled_v3.
* bundle_counter.py and round 2's bundle_derived.py:
  * accepted: a relabel of a recorded table; the antithetic twin of that relabel; all 48 sampler draws;
  * refused: a relabel of an unrecorded table; a derived builder with no transforms; a recorded table under an
    empty-record guard;
  * accepted, but should not be: a table carrying forged derived provenance (builder relabel, a recorded root digest)
    with unrelated values (see section 4).
* Firewall probe with zaratan_job.sh's roots (fw/):
  * refused: an open of `$LEAGUETST/code/<branch>-<sha>/results/ledger.jsonl`; `shell=True`; `sh -c`; cwd under a root
    with a relative path; `cd <root> && cat rel`; `true;cat <path>`; listdir; a child interpreter's open.
  * os.spawnv: the child's exec is refused and the child exits 127.
  * still run: an attached redirection (`cat <path`), `$VAR` expansion and a glob (`dat?`) (section 4).
* smoke_gap.py: the repo's CPU smoke with the gap limit pushed below the measured gap. The smoke raises MismatchStop
  and writes no measure.json.
* Mutation of N16's test (a conftest that makes Core.load_state_dict a no-op, in a scratch copy): the test fails, as it
  should.

## 2. Items, one by one

| Item | Status | Evidence (file:line, test) |
|---|---|---|
| B1 smoke = G-S | PARTLY FIXED | Fixed in this round: smoke.py:158-168 `criteria` sets (a) only when both arms had an update pass (no "no_update", at least 1 group kept, a measured mismatch) and every timing is above 0. (b) needs a measured gap in every arm. `--reasoning` other than 96 is refused for a registered base (smoke.py:73-76). The V-type surrogates use training seeds 900,000,000+j, not V's own. Storage records the packed environment, one adapter and one resume state. Tests: test_rl4_launch.py:357 and :339. Open (new in this path): trainer.py:547-549 raises MismatchStop when the mean gap exceeds cfg.mismatch_limit (0.05, TrainConfig line 218), and smoke.py never catches it. So (b) can never be recorded false: the smoke crashes before measure.json (smoke_gap.py). A42.13 row 2 makes a (b) failure a card failure, not a software error. An out-of-memory crash is the same case for (c). Fix: in the smoke, catch MismatchStop per arm (or run with an unlimited limit and judge (b) from the row), and catch CUDA out-of-memory per part. Record (b) or (c) failed in measure.json, with a CPU test. |
| B2 pick count | FIXED | rl4_pick_count.py: reused rows are (config, target, seed) at seeds 4001 or 4002 only, and other seeds are refused. Each row subtracts one seed training. rl4_cost.su_cut_order charges (configs x seeds - reused rows) x c_pick, which stays right after cut step 5. Test test_rl4_cost.py:87 (cell(2, 2), the 4003 refusal). Low: duplicate reused rows are not de-duplicated. |
| B8 run contract | FIXED | trainer.py:163-186 compares the update count with `getattr(objective, ARM_PRESETS[cfg.arm])` (150, or the ladder's 100), on both cfg.updates and the core's preset. LoRA target modules are compared too. Test test_rl4_launch.py:296 goes through train.run_grpo (37 refused, 100 accepted); test_rl4_llm_trainer.py adds the target refusals. My updates_bypass.py agrees. Low: for a non-smoke run, `--objective`, `--core` and `--core-kwargs` (seed, anonymise_share, prior) are still not refused. zaratan_8b passes none of them, so the registered path is safe. |
| Z2 booking | FIXED | zaratan_8b.py `plan`: a smoke is checked only against C_train computed now. After A42-M, smoke bookings are excluded and the others count at zrun's per-job committed figure (spend plus outstanding worst case; live_state). Also: G-RL gates every policy but grpo_v3 p0; the H100 smoke needs an A100 booking, its result and rl4_cost.h100_smoke_needed; a refused second booking cancels the Slurm job. Tests: test_rl4_launch.py:97 (G-RL) and :372 (H100 at 216 SU fits 250 with the A100 smoke not counted again; a finished job counts at 1,000 rather than 3,456; the firewall tag is exported). Low: `--grl` accepts any JSON with passed true. A committed rl4_gates g-rl record (with git_hash) would be stricter. |
| Z3 storage | PARTLY FIXED | Fixed: preflight.py:215-246 `group_quota` runs `beegfs-ctl --getquota --gid zt-msai635` when the job starts and parses used, hard and chunk files. An unreadable report refuses the job. The job needs worst-case writes + 5 GiB and 10,000 files free (preflight.py main). GROUP_FREE_GB is removed. Test test_rl4_launch.py:436 uses fake reports (GiB, MiB/TiB, files unlimited, no group line, missing command). Open (N9): fetch_checkpoints.py copies, verifies (artifacts.verify_checkpoint) and only then deletes `checkpoints/update_*`, keeping the final adapter and grpo_v3 p0's 40 (test :395). But trainer.snapshot (trainer.py:614-631) only drops a pruned snapshot from the pool; its `league/snapshot_XXXX` folder stays on disk with no sha256 record, and nothing copies or deletes it. That is 8 of 16 snapshots per league_v3 or uniform_v3 policy (about 0.17 to 0.35 GB each). A42.4 keeps "the league pool's snapshot adapters" and copies and deletes every other checkpoint. Fix: write tree digests when a snapshot is saved, and have fetch_checkpoints handle snapshots no longer in league.jsonl's last "pool". |
| Z4 audit hook | FIXED (low residue) | zaratan_job.sh:24 adds $LEAGUETST/code. firewall.py:50-108 splits shell strings and `sh -c` scripts into words, resolves words against the subprocess cwd, checks the cwd, and reads os.spawn and os.exec paths. Tests test_rl4_firewall.py:84 and :117. N12 and N13 below. Low residue: an attached redirection (`<path`, `>path`, `2>path`), `$VAR` expansion and globs are not resolved, so such a shell command still reads (my probe). Either strip leading redirection operators and refuse shell strings with `$` or glob characters, or list this among A42.7's disclosed limits. |
| N1 BundleGuard copies | FIXED | tables.py:131-149 and 286-311: derived tables carry `root_digest` (the root's content digest) and `transforms`. guard.py:776-789 accepts a derived-builder table when its root digest is recorded and every transform is a registered derived builder. core.py:252-254 logs every draw's builder, root digest and transforms. Test test_rl4_guard.py `test_bundle_guard_accepts_every_registered_copy_of_a_recorded_pool_table`. My checks pass 48 of 48 sampler draws and refuse unrecorded parents. Low note in section 4 (provenance is trusted). |
| N6 shared searches | FIXED | rl4_gates.py `search_store`: real and permuted searches run once per policy, are saved under out/searches/, and are read by G-RL, G-ID, G-FP and G-DIV. g-id for a trained arm runs G-FP, G-DIV and G-ID against the same stored sft_v3 and base_v3 searches; `--arm sft_v3` and `--arm base_v3` give G-FP and G-DIV. Test test_rl4_gates.py (second call makes no new searches). Low: the store is keyed by name only (not adapter sha256, table digests or seeds) and is written non-atomically with no lock, so two concurrent gate jobs can each search sft_v3/i and leave different files. Run the sft_v3 and base_v3 job first, or write atomically with an exclusive create. G-RL also runs s0's permuted searches (4 sets, not A42.14's 3); this is small. |
| N7 final checkpoints | FIXED | rl4_gates.py `adapter_paths`: only DONE.json policies, on `update_{summary.updates}`. FAILED.json, unfinished and missing policies are recorded in "policies", not gated. G-RL takes update 40 of a policy that has not failed. Test test_rl4_gates.py (status map, update_0020 chosen). |
| N11 storage sizes | FIXED | smoke.py `storage`: weights (HF_HUB_CACHE), env_pack (LEAGUETST_ENV_PACK, exported by zaratan_job.sh:25), snapshot_0000 adapter, and a saved state.pt. A42-M's `worst_writes_gb` replaces WORST_WRITES_GB per stage (zaratan_8b.py). Low: the smoke's own 2.0 GB guess may be short. Three fp32 r32 adapters, the SFT adapter and a resume state come to about 2.4 GB; the 5 GiB margin absorbs this. |
| N12 breach fails policy | FIXED (low residue) | firewall.py:104-105 tags each log line with LEAGUETST_FIREWALL_TAG (the job stem). trainer.py:782-787 fails the policy at its next link if its tag has a line. Test test_rl4_integration.py (`..._failed_by_its_next_link`) and test_rl4_firewall.py:117. FirewallBreach subclasses PermissionError, so `except OSError` code (common in loaders) can swallow it. The open is still refused and logged, but if this happens in a policy's last link, DONE.json is written and rl4_gates gates it. Fix: have adapter_paths (and the freeze builder) refuse a policy with a tagged breach. |
| N13 later roots | FIXED | preflight.py:178 exempts LEAGUETST_LATER_ROOTS. Test test_rl4_firewall.py:117. |
| N14 small items | FIXED | (a) stack.py docstring is bfloat16-only. (b) The smoke refuses another reasoning span. (c) train.py sft refuses epochs, lr, keep-fraction, reasoning and encoding unlike A42.6. (d) H100 rule and A100-first enforced. (e) Scancel on a refused second booking. (f) V-type smoke tables at training seeds. (g) League rollout scaled by (searches + 3)/19. (h) LoRA targets in the run contract. Tests: test_rl4_launch.py:339, :372; test_rl4_cost.py `test_league_rivals_do_not_shrink_with_the_searches`. Low: train.py sft's `--seed` is not tied to `--student` (zaratan_8b passes seed = student). |
| N16 restored window | FIXED | test_rl4_core.py `test_a_restored_filter_window_makes_the_same_keep_decisions_and_holds_64_means`: at least 9 pairs, the same decisions on the next 20, maxlen 64. It fails when restore is disabled (my mutation). The StreamingFilter docstring cites A42.6's clause. |

Regressions: none found in what was touched beyond the items above.
* artifacts.move_checkpoint was removed together with its test; it had no other caller.
* Outside code and tests, the branch still changes only docs/attempt4_code.md, results/attempt4/power.json and
  results/attempt4/template_digests.json, all three new files.
* The full suite count rose from 1,336 to 1,354, with no failure.

## 3. The two paragraphs for the critic

### (1) BundleGuard: four mismatches with the code; one bullet is exact

* "training builds BundleGuard.from_manifest (core.py:478)" is conditional. core.py:478 reads
  `guard = BundleGuard.from_manifest(bundle, allowlist) if bundle else BundleGuard(allowlist)`. make_core builds it
  from the manifest only when given the training bundle's manifest (the `bundle` core argument). Otherwise the guard
  has an empty record, which accepts generator tables only. No launcher passes a bundle yet; pool tables join with
  CG15 and CG16. Suggested wording: "make_core builds BundleGuard from the training bundle's manifest
  (BundleGuard.from_manifest, core.py:478)".
* "it accepts Tier B surrogates on provenance" is narrower than the code. guard.py:783-784 accepts any table whose
  root builder is the surrogate generator, which includes every relabelled, antithetic, shuffled or subsampled copy of
  a surrogate. Say "a Tier B surrogate or any copy derived from one".
* The paragraph omits the rules applied first. Before any of the acceptances, every table must pass:
  * the name rule;
  * the provenance allowlist, including the deployment-target and RQ3X refusals;
  * the metric rule (guard.py:778-782).
  The text should say so.
* The derived-copy bullet matches guard.py:785-788 literally: registered builders, a recorded root digest, a
  non-empty list of registered transforms. But the root digest and transforms are provenance fields written by
  Table.derived and Table.subset (tables.py:286-311); BundleGuard does not recompute them from the values. My
  counter-case shows that a table carrying forged derived provenance with unrelated values passes. The rule is sound
  only because the training process makes these copies itself from tables that passed. Suggested wording: "a copy
  the training process derives (relabel, antithetic, partial shuffle, subsample) from a recorded table, identified by
  its recorded root digest and registered transforms". Alternatively, add a code check that the bundle loader refuses
  any derived-builder table arriving in the bundle.
* "it accepts other pool tables only by their own content digest" is exact (guard.py:789-790). A derived-builder table
  is never accepted by its own digest.

### (2) Rival draw: accurate, with update numbers counted from 1

* Snapshots: snap0000 is saved before the first update (trainer.py:796-798, a fresh run only), then snap{done} after
  updates 10, 20, ..., 150 (trainer.py:813-815). Pruning keeps the latest 8 (trainer.py:622-627, LEAGUE_V4 max 8).
* Draw: league.weighted_draw (league.py:79-85) uses `replace = len(names) < 3`. The trainer's loop counts updates 0 to
  149 in code (trainer.py:804). So:
  * "updates 1 to 10" (code 0 to 9) see only snap0000, three times per group;
  * updates 11 to 20 (code 10 to 19) draw with replacement from snap0000 and snap0010, so one rival can repeat within
    a group;
  * from update 21 on, the draw is without replacement.
  This matches the paragraph.
* Details worth stating:
  * Rivals are drawn per group (per table).
  * The strength-squared weights (uniform in uniform_v3) apply in both phases.
  * snap0000 leaves the pool when the 9th snapshot, snap0080, is added, so from update 81 the start adapter is no
    longer a rival.
  * snap0150 is saved after the last update and never used.
* snap0000 is the policy's start adapter, the SFT student s_i, not the untrained base:
  * train.py:144 builds the policy with `init_adapter = sft_dir(root, i)/adapter` (attach_adapter loads it as the
    trainable "policy" adapter);
  * snapshot(0) saves that adapter before any update;
  * B3's base entry is gone; tests test_rl4_integration.py:193 and test_rl4_llm_trainer.py:125 bound the rivals to
    snapshots.
  * In the smoke only, the pool is seeded with the start adapter and two fresh LoRA initialisations (W2).

## 4. Remaining fixes and notes

Required, small:
1. B1, before G-S. The smoke records a (b) failure (gap above 0.05, from MismatchStop) and a (c) failure (CUDA out of
   memory) in measure.json instead of crashing. Add a CPU test with the gap limit forced below the measured gap.
2. N9, before league training. Pruned league snapshots get a sha256 record when saved, and fetch_checkpoints copies,
   verifies and deletes those no longer in the pool. Add a test.

Low (may follow, or be stated):
* Firewall: attached redirections, `$VAR` and globs in shell strings are not resolved.
* BundleGuard trusts derived provenance; the wording in section 3 covers it.
* Gate search store: keyed by name, non-atomic, no lock; G-RL runs s0 permuted.
* Tagged breach in a policy's last link: not seen by rl4_gates.
* `--grl` accepts any JSON.
* `--objective`, `--core` and `--core-kwargs` are not refused for non-smoke runs.
* train.py sft `--seed` is not tied to `--student`.
* Reused pick rows are not de-duplicated.
* The smoke's WORST_WRITES_GB of 2.0 may be short.

## 5. Owner-only steps

These are unchanged from round 2 except item 2, which the code now reads itself:
1. Commit leaguetst/rl4/llm/weights_sha256.json from `zaratan_stage.sh weights`. The pre-flight refuses every job
   until then.
2. Confirm on a GPU node, for example in the smoke's first minute, that `beegfs-ctl --getquota --gid zt-msai635` runs
   and prints the group's line. The group name and the tool's presence on compute nodes are the integrator's reading
   and cannot be checked from here. If either is wrong, every job is refused, which is safe but blocks G-S.
3. Free group quota. About 26 GiB were free on 8 Dec. The weights (about 16.4 GB) and the packed environment leave
   less than the smoke's writes plus 5 GiB.
4. Stage the packed environment.
5. Push and run prepare_checkout.sh.
6. Keep the ssh session alive.
7. Align zrun's 1,400 SU "rl" agent cap with C_train if needed.
8. Write the A42-M record, with per-stage worst_writes_gb taken from measure.json.

Verdict: PASS WITH FIXES
