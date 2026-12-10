# Attempt-4 code: confirmation pass after round 3

Verifier: independent agent, 10 Dec 2026. Code: worktree agent-af9e20f22692d5983 at 84bf35c6. New commits: 6dd6989b,
2e25321c, f03a04ff, 5b5abe30, 5d4f7260 and 84bf35c6. I checked that the merge 5d4f7260 touches results/ only:
results/zaratan, results/runs/RQ3X_Y16 and results/external/ledger.jsonl, no other file.

Scope: round 3's open items and its low items, CG29 as A42.23 now words it, the HPO-B allowance against the real
external MANIFEST, and regressions.

Limits kept:
* Not opened: data/, results/final/, results/revalidation/, the values of heldout_fingerprints.json.
* From ~/leaguetst_external/MANIFEST.json, only entry names, folders and sha256 fields were read, no table values.
* No Zaratan, Modal, push, Claude call or code edit.

Scratch work is in /private/tmp/claude-501/s/446197880188/scratchpad/r4/.

## 1. Tests

| Run | Result |
|---|---|
| Full suite, detached, at 84bf35c6 (`pytest -p no:cacheprovider -rs`; addopts supplies -q; log .../r4/pytest_full.log) | 1,362 passed, 8 skipped, 0 failed, exit 0, 359.0 s. Skips: ConfigSpace 1, smac 3, test_anova_halves real-ledger 4. This matches the integrator's count. |

My counter-cases:

* smoke_fail.py, the repo's CPU smoke under four conditions:

| Condition | measure.json | passed_parts | Other fields |
|---|---|---|---|
| Gap above the limit | written | a False, b False, c True | failure criterion "b", part "update grpo_v3" |
| torch.OutOfMemoryError raised in t_D | written | a False, b True, c False | failure criterion "c", part "t_D" |
| KeyError raised in t_D | none; the smoke crashes, as registered for a software error | none | none |
| Clean run | written | all True | passed True |

* fetch_check.py, on a fake scratch with snapshots 0 to 90 and a logged pool of 20 to 90:
  * snapshots 0 and 10 are copied, verified and then deleted, and the pool's 8 stay;
  * a tampered dropped snapshot makes the run refuse with "nothing deleted", and every snapshot stays;
  * when snapshot_0100 exists on disk with its record but league.jsonl still shows the old pool, it is deleted too
    (finding F1).
* made_here.py:

| Case | Result |
|---|---|
| A relabel made in this process from a recorded table | ACCEPTED |
| Its antithetic twin | ACCEPTED |
| A surrogate made in this process | ACCEPTED |
| A relabel of a pickled copy of the recorded table (that copy is a root, admitted by its own digest) | ACCEPTED |
| Sampler draws over 30 updates | 120 accepted, 0 refused |
| Forged derived provenance with unrelated values | refused |
| A pickled relabel | refused |
| A deepcopied relabel | refused |
| A relabel whose obs were changed after it was made | refused |
| A relabel whose provenance was swapped | refused |
| A pickled surrogate | refused |
| A relabel of an unrecorded table | refused |
| A relabel of a mutated copy of the recorded table | refused |

* Firewall, evasion probe (fw2/), under zaratan_job.sh's roots:
  * Refused: `cat <path`, `cat 0<path`, `$VAR` (parent environment), `${VAR}` (subprocess environment), the globs
    `dat?` and `*`, `$(cat path)`, backquotes, `true|cat path`, quoted paths, `X=..; cat $X`, `env -i sh -c`. A child
    interpreter given the path through its environment is refused inside the child.
  * Still run: `cd <parent of a root> && cat data/...`, and paths the shell computes with printf or hex escapes
    (finding F2).
* Firewall, legitimate-launch probe (fw/): every call the registered job paths make passes, and the firewall log
  stays empty:
  * git rev-parse and git status with cwd at the checkout;
  * the quota and sacct argument shapes;
  * train.py's `--root $RUN_ROOT --bundle $LEAGUETST/rl4/bundle/training`;
  * `python -c` and multiprocessing spawn children;
  * `sh -c "... >/dev/null 2>&1"`;
  * a glob in the checkout;
  * the HF cache path;
  * writing an output under rl4/attempt4.
  The pre-flight's FORBIDDEN_IN_JOB patterns also leave the bundle path alone.

## 2. Items

| Item | Status | Evidence |
|---|---|---|
| B1 smoke (b) and (c) | FIXED | smoke.py `main` wraps every part. MismatchStop, which now carries `.gap` (trainer.py), is recorded as failure "b" with the part and the gap; `out_of_memory` (torch or CUDA OutOfMemoryError, "out of memory" text, vLLM's cache-block refusal) as failure "c". Any other exception is re-raised, so no measure.json is written. `criteria` makes (a) false on any failure, (b) false on "b" or a gap above 0.05, and (c) false on "c". Tests: test_rl4_launch.py `test_smoke_records_a_gap_above_the_limit_as_b_failed` and `..._device_out_of_memory_as_c_failed` (which also covers the KeyError case). My four runs agree. |
| Z3 / N9 snapshots | FIXED (one small race, F1) | artifacts.record_snapshot writes `snapshot_XXXX.sha256.json` beside each snapshot when trainer.snapshot saves it, and the digest also goes into league.jsonl. fetch_checkpoints.dropped_snapshots takes the folders not in league.jsonl's last pool. Each is copied with its record, checked by verify_snapshot, and deleted only after every copy has been checked, in one `rm` at the end. The pool's snapshots stay. Test test_rl4_launch.py `test_dropped_league_snapshots_carry_a_sha256_and_are_copied_then_deleted`. F1: "not in the logged pool" also catches a snapshot newer than the last league.jsonl row. |
| Derived-provenance hole | FIXED | tables.py: `surrogate_table`, `Table.derived` and `restricted` register each table they make in `_MADE_HERE`, keyed by id with a weak reference, storing its content digest and provenance. `made_here` returns the entry only for the same object with the same provenance and the same content digest. A copy's root digest and transforms come only from a registered parent (`_chain`); any other parent counts as a root, by its own digest. guard.py BundleGuard: a generator-rooted table passes only if made here from a seed; a derived-builder table only if made here and its root digest is recorded; any other table only by its own digest. My 13 cases above agree. Test test_rl4_guard.py `test_bundle_guard_refuses_copies_and_generator_tables_it_did_not_make`. Low note (F4): the content digest covers choices, seeds, best values and epochs, but not `latent` or curves. A change to those after a table is made is not detected. |
| CG29 | FIXED | Every piece A42.23 names is in place:<br>• `build_bundle_record` refuses generator tables and copies. It runs HeldOutGuard.default, with the committed, digest-checked fingerprints, over the file tables and writes guard_record.json.<br>• `write_bundle_files_manifest` lists the sha256 of every bundle file and refuses a bundle without the record.<br>• `BundleGuard.from_bundle`, through `bundle_file`, refuses a missing committed manifest, a missing or unlisted record, a record whose sha256 differs from its manifest entry, and a record written under other fingerprints.<br>• make_core(bundle=...) reads the record and the bundle's external MANIFEST copy.<br>• train.py requires `--bundle`, and zaratan_8b passes `$LEAGUETST/rl4/bundle/training`.<br>• trainer.bundle_problems refuses a non-smoke run whose guard has no record sha256.<br>Test test_rl4_guard.py `test_cg29_...` checks, in the words of CG29, that each of these is refused: a record with one digest added, one under fixture fingerprints, a missing record and a missing manifest. A pool table is admitted and a V Tier A table refused unless recorded. The training_bundle_manifest.json is not committed yet; that is an owner step (section 4). |
| HPO-B allowance | FIXED; checked on the real MANIFEST | See section 3. |
| Firewall shell strings | FIXED (residue F2) | firewall.py `_words`: shlex with punctuation characters, so redirections and separators split off; `$(` and backquotes opened; `$VAR` and `${VAR}` expanded from the subprocess environment, or the process environment if none; key=value values. `_expand` checks a glob's literal folder before matching, then every match. Test test_rl4_firewall.py `test_redirections_variables_substitutions_and_globs_in_shell_strings_are_refused`. No false positive on the launch paths (section 1). |
| Gates cache | FIXED (no lock, by design) | rl4_gates.py: `store_key` hashes the policy, the adapter sha256 from checkpoint.json (or the base model's key), the V tables' content digests, the seeds and repr(preset). The key is in the file name and checked on read. `publish` writes a temporary file and hard-links it, so the first writer wins and every job then reads that one set. There is no lock, so two concurrent jobs may both compute a set, but only one is kept and read. Test test_rl4_gates.py. |
| Breach in the last link | FIXED | rl4_gates.adapter_paths leaves out any policy or SFT student whose tag (`attempt4-<arm>-p<i>` or `attempt4-sft-s<i>`) has a line in root/firewall.log. That is the jobs' LEAGUETST_FIREWALL_LOG, $RL4/attempt4/firewall.log, the same file. This applies to G-RL's update-40 adapter too. |
| `--grl` record | FIXED | zaratan_8b.grl_record accepts only a file with gate "G-RL", both interval blocks and a 40-hex git_hash, whose passed equals the two blocks' passed. The file must be tracked and unchanged at HEAD. Test test_rl4_launch.py `test_the_grl_record_must_be_rl4_gates_output_committed_unchanged`. |
| `--objective`, `--core`, `--core-kwargs` | FIXED | train.py offers none of them. The core is make_core(preset, seed=policy index, bundle=...) at its registered settings, and the record names the core and the bundle record's sha256. The smoke keeps `--core-kwargs`, for the tiny CPU check only. |
| SFT seed | FIXED | train.py run_sft refuses `--seed` other than `--student`, and zaratan_8b passes seed = student. |
| Reused rows | FIXED | rl4_pick_count de-duplicates (config, target, seed) rows. Test test_rl4_cost.py. |

Regressions: none found. The branch still adds only docs/attempt4_code.md, results/attempt4/power.json and
results/attempt4/template_digests.json outside code and tests, and modifies no existing file of main.

## 3. The HPO-B allowance and the external MANIFEST

The external MANIFEST is ~/leaguetst_external/MANIFEST.json. leaguetst/external/tasks.py names it, and make_core reads
the bundle's copy of it, external_MANIFEST.json. I ran the code's own `ProvenanceAllowlist.from_manifest` on it and
attributed every digest to its entry:

* The pattern `(?<![a-z0-9])hpo[-_ ]?b(?![a-z])` matches one sourced entry: lookup_benchmarks[6]. It matches both its
  name, "HPO-B meta-dataset (v1/v2/v3)", and its folder, "raw/lookup/hpob".
* The allowlist has 163 registered sources and 6 unstated sources. All 6 are that entry's:
  * hpob-data/bo-initializations.json;
  * hpob-data/meta-test-dataset.json;
  * hpob-data/meta-train-dataset-augmented.json;
  * hpob-data/meta-train-dataset.json;
  * hpob-data/meta-validation-dataset.json;
  * hpob-data.zip.
  None of the six is also listed under another entry.
* No other source matches:
  * None of the 19 datasets matches.
  * Of the other 7 lookup benchmarks (icml-deepar, FCNet, XGBoost, NAS-Bench-201, the two LCBench entries, PD1), none
    matches.
  * skipped[9] ("... HPOBench ...") does not match.
* The pattern also matches the name of denied[9] ("... HPO-B XGBoost surrogates, ..."). That entry has no sha256
  field, so it adds nothing. Its digests would join both sets only if someone later added one there.
* So the answer is yes: the HPO-B entry's name and folder match, and no other source's digest gets the allowance.

Note F3: the allowance and the provenance allowlist both cover HPO-B's meta-test file. A42.5 keeps meta-test out of
training, but on the guard side that rests on CG15's converter refusing tasks outside the meta-train split. A cheap
second line before the training bundle: the training venue's allowlist refuses the meta-test file's digest (and A43's
files).

## 4. Findings left, and owner steps

| # | Severity | Due | Finding | Fix |
|---|---|---|---|---|
| F1 | Small fix | before league training (not before the commit or G-S) | dropped_snapshots treats any snapshot folder missing from league.jsonl's last pool as dropped. trainer.snapshot writes the folder and its record before appending the row. A `fetch --delete` run while a league policy is mid-snapshot can therefore delete the newest, live pool member (fetch_check.py case 3). The next rollout or resume then fails, and three failed starts fail the policy. | Drop only snapshots older than the oldest snapshot in the logged pool, or refuse to delete while the policy's job is queued or running. Add a test. |
| F2 | Low, disclose | before the commit (text) | The hook cannot follow shell state (`cd <parent> && cat rel`) or paths a shell computes (printf or hex escapes). This is a limit of any command-line check. | List it among A42.7's disclosed limits, or refuse shell-string subprocesses in 8B processes once vLLM's and torch's own calls are checked. |
| F3 | Low | before the training bundle | HPO-B's meta-test file is a registered and unstated source to the guard; only CG15's converter keeps it out. | The training-venue allowlist refuses the meta-test (and A43) digests. |
| F4 | Low | none | made_here's digest omits `latent` and curves. | Include them in the registry digest, or note it. |

The gates have no lock, so two concurrent gate jobs may duplicate compute, though never results. This is acceptable.

Owner steps (expected, not code failures):
1. Commit leaguetst/rl4/llm/weights_sha256.json.
2. Build the training bundle on the Mac (build_bundle_record, then write_bundle_files_manifest) and commit
   leaguetst/rl4/training_bundle_manifest.json. Every registered training run is refused until then.
3. Check `beegfs-ctl --getquota --gid zt-msai635` on a GPU node.
4. Free group quota for G-V.
5. Commit the G-RL record before any other policy starts.

Verdict: PASS WITH FIXES

## 5. Follow-up: F1, F3 and F4 at a5bff427 (10 Dec 2026)

Branch head a5bff427: main at 1ced5ec3 plus one commit. The diff 1ced5ec3..a5bff427 touches seven files:
* code: guard.py, tables.py, fetch_checkpoints.py;
* tests: test_rl4_guard.py and test_rl4_launch.py (new tests), test_rl4_llm_trainer.py;
* docs/attempt4_code.md.

The only change to an existing test is `job_active=False` in the snapshot fetch test, which the new refusal needs. No
assertion was loosened.

Full suite, detached, at a5bff427 (log /private/tmp/claude-501/s/446197880188/scratchpad/r5/pytest_full.log):
1,365 passed, 8 skipped, 0 failed, exit 0, 360.9 s. This matches the integrator's count.

| Item | Status | Evidence |
|---|---|---|
| F1 | FIXED | fetch_checkpoints.dropped_snapshots now drops only snapshots numbered below the oldest one in league.jsonl's last logged pool, and none when that pool is unknown. fetch() refuses when the job is active, and a deleting run refuses when its state is unknown. main() reads that state from zrun's registry and sacct through policy_active. My fake-scratch rerun (.../r4/fetch_check.py):<br>• case 3, snapshot_0100 newer than the logged pool: kept; only 0000 and 0010 are deleted;<br>• job running, or state unknown on a deleting run: refused, all 10 snapshots kept;<br>• cases 1 and 2 unchanged;<br>• policy_active: true while link l1 is not done, false once both links are done, and p10 is not mistaken for p1.<br>Test test_rl4_launch.py `test_fetch_keeps_a_snapshot_newer_than_the_logged_pool_and_waits_for_the_job`. |
| F3 | FIXED | ProvenanceAllowlist.from_manifest marks a file under the HPO-B entry as refused when its label matches `meta[-_ ]?test` or an archive suffix, and removes it from the sources. reason() refuses a table whose root or source sha256 is refused, before any builder or record check, so the Mac's full guard and the venue's BundleGuard both refuse it. On the real ~/leaguetst_external/MANIFEST.json (names and digests only): 161 sources, 4 unstated, 2 refused.<br>• Refused: hpob-data/meta-test-dataset.json and hpob-data.zip.<br>• Unstated, so still admitted: meta-train-dataset.json, meta-train-dataset-augmented.json, meta-validation-dataset.json, bo-initializations.json.<br>• No source outside the HPO-B entry is refused. Test test_rl4_guard.py `test_the_venue_allowlist_refuses_hpob_meta_test_and_its_archive`. |
| F4 | FIXED | tables._state_digest covers the content digest, every seed's validation and training curve, and the latent values. made_here compares it. Counter-cases (.../r5/f4.py): a surrogate whose latent value was changed after it was made is refused, and so is one with a changed validation curve or a changed training curve. My first training-curve edit added 0.1 to an empty curve, so nothing changed; with real values it is refused. A pickled relabel and forged derived provenance are still refused, and a relabel or surrogate made in the process is still accepted. Test test_rl4_guard.py `test_made_here_sees_a_latent_or_curve_change_after_the_table_was_made`. |

Does refusing the archive block legitimate HPO-B tables? No.
* The MANIFEST lists the extracted files under files/hpob-data/ with their own digests. The zip appears only as
  source_archive, and ~/leaguetst_external/raw/lookup/hpob/hpob-data/ holds the five extracted JSON files, not the
  zip.
* A meta-train training table or a V Tier A table built from meta-validation therefore takes the extracted file's
  digest as its source_sha256. Those digests remain registered and unstated.
* No HPO-B converter exists yet; it is CG15. When it is written, it must read the extracted files and record their
  digests. A converter that read the zip would be refused, which fails safe.
* One note for CG22: the allowlist now refuses the meta-test file, so A43's HPO-B protocol harness must not pass its
  meta-test tables through ProvenanceAllowlist.reason. Those tables are deployment-side by design.

Regressions: none found.
* The shared allowlist also refuses a meta-test table on the Mac's build_bundle_record, which is intended.
* Labels for files listed as a dict, or as entries with names, both classify correctly.
* Archive digests under entries other than HPO-B remain registered sources, as before.

Still open from section 4: F2 (disclose the hook's limits in A42.7).

Follow-up verdict: PASS
