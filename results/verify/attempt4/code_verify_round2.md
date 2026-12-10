# Independent verification of the attempt-4 code, round 2 (A42 and A43 not yet committed)

Verifier: independent agent, 9 Dec 2026. Code: worktree agent-af9e20f22692d5983, branch
worktree-agent-af9e20f22692d5983, head f80dc25b (merge base with main 79cb9c3a). Changes since round 1 (05dd6473):
the twelve commits e6a49977 to d59b80ff plus three merges of main. Registration read:
/Users/diyap/leaguetst_sessions/work/registration_RQ1_attempt4_final.md as of 23:48 on 9 Dec, which includes the
critic's Addendum 3 (the A42.10 "Stated now" sentence and the A42.6 warm-up clause), and the critic's verdict file.

Not opened: data/ (any file), results/final/, results/revalidation/, the values of heldout_fingerprints.json. No
Modal, no ssh or zrun command that contacts Zaratan, no git push, no Claude call, no edit to the integrator's code. My
scripts and outputs are in /private/tmp/claude-501/s/446197880188/scratchpad/r2/ and the round-1 folder
/private/tmp/claude-501/s/446197880188/scratchpad/verify_attempt4/.

## Verdict in one paragraph

Most of round 1 is closed, and closed well:
* B3, B4, B5, B6, B7, B9, B10 and B11 are fixed.
* Z1, Z5 and Z6 are fixed.
* L1 is fixed in code: training never opens the fingerprints, and the sparse checkout does not hold them.
* G4 again matches my own procedure on 20,000 random cases.
* The new power.json gives 80% power on fresh draws in my independent simulation.

Three claimed fixes do not hold, and one fix introduced a regression:
* B8: `--updates` still rewrites the preset before the core is built. The new run contract compares the run with
  that rewritten preset, so `--updates 37` passes. This is the exact case round 1 named. The test calls the contract
  with MAIN_V4 directly, never through the launch path.
* Z4: the 8B audit hook does not cover zrun's shipped code copies, `$LEAGUETST/code/<branch>-<sha>/`, which hold
  results/ledger.jsonl. An open of that file is read, not refused. A shell-string subprocess also passes the hook.
* Z2 and Z3 are partly fixed:
  * The launcher charges the pre-A42-M smoke bookings against C_train a second time.
  * It charges finished jobs at their worst case.
  * Nothing stops a second policy before G-RL passes.
  * The quota check uses a number typed at submission.
  * No path copies checkpoints from Zaratan to the Mac before deleting them.
* Regression from the L1 fix: `BundleGuard` refuses every relabelled, shuffled, subsampled or antithetic copy of a
  pool table, even when the parent passed the full guard. Once Tier A or Tier C tables join the pool, `training_tables`
  raises on the first such draw.

Each fix is small, but they touch the run contract, the guard, the firewall, the launcher arithmetic and the gates.
Some are due before G-S. One claimed fix was not exercised on its real path. So I return FAIL. Round 3 needs to
re-check only the items in section 4 and the rows marked PARTLY FIXED below.

## 1. Tests

Every run used the main checkout's .venv (Python 3.12.13), run from the worktree. pyproject.toml sets addopts "-q",
so my extra -q suppressed pytest's final summary line. The counts below come from the progress marks, which contain
no F or E, and from the exit codes I captured.

| Run | Command | Result |
|---|---|---|
| Full suite | `nohup .venv/bin/python -m pytest -q -p no:cacheprovider -rs` in the worktree (log /private/tmp/claude-501/s/446197880188/scratchpad/verify_a4_r2_pytest.log) | 1,336 passed, 8 skipped, 0 failed. Skips: ConfigSpace 1, smac 3, test_anova_halves real-ledger 4 |
| Attempt-4 tests | `pytest -q -p no:cacheprovider -rs tests/test_rl4_*.py` (log .../r2/pytest_rl4.log) | 344 passed, 0 failed, 0 skipped, exit 0 |
| zrun book | `pytest -q -p no:cacheprovider ~/leaguetst_zaratan/tests/test_zrun_book.py` (registry, lock, sacct and sbalance faked; nothing contacts Zaratan) | 2 passed, exit 0 |

My own checks (scripts in .../r2/ unless stated):
* updates_bypass.py: train.py's `--updates` path is accepted. It replaces the preset, builds make_core from it and
  calls TrainConfig.from_preset. Then run_contract_problems returns [] and check_config accepts, for grpo_v3 and
  league_v3, at 37 updates.
* g4_check.compare_procedures (round-1 script, re-run): my two-chain procedure against analysis.sequence_procedure on
  20,000 random p* vectors gave 0 disagreements.
* power_check.py (round 1, re-run on the new power.json, 1,500 fresh studies, MC SE about 0.010): the credited rate
  at each reported detectable difference (median pair SD) is 0.820, 0.813, 0.797, 0.797, 0.813 and 0.798.
* bundle_derived.py: one non-generator pool table, recorded by write_bundle_manifest from the repo's test fixtures.
  BundleGuard accepts it as is. It refuses its relabelled copy, and 38 of TableSampler's 48 non-generator draws over
  30 updates.
* Firewall probes (fw/, fw2/): under the job's roots, these all run: `subprocess.run("cat <root>/x", shell=True)`,
  `["sh", "-c", "cat <root>/x"]`, `["cat", "x"]` with cwd under a root, and `os.spawnv`. `os.system` is refused. With
  zaratan_job.sh's roots, `open($LEAGUETST/code/<branch>-<sha>/results/ledger.jsonl)` is READ while
  data/trainval is REFUSED.
* Mutation of the L1 test: HeldOutGuard.default under the same audit hook records 1 open of the fingerprints file, so
  test_a_training_process_never_opens_the_fingerprints can fail.
* forbidden_mentions with LEAGUETST_LATER_ROOTS set refuses the job for that variable itself.

## 2. Round-1 findings, item by item

| Item | Status | Evidence (file:line, test) |
|---|---|---|
| B1 smoke = G-S | PARTLY FIXED | Done: smoke.py:154-262 runs one process, so one Slurm job per card. zaratan_8b.py:39, 103-104 fixes the 90-minute limit. Sizes: 2 tables kept and drawn, 16 searches, k 8, budget 50, 96/192 (smoke.py:184-188). One update as grpo_v3 and as league_v3 (smoke.py:197-210). The league pool is seeded with snap0000, fresh1 and fresh2 (smoke.py:128-143). Also done: t_D from 8 run_arena searches, t_V from 8 rl4_gates.search_returns searches at V seeds 900-903, t_H from 2 searches of 14 steps, t_F from one SFT epoch over 1,000 TPE rows. bfloat16 only: refused in the job (smoke.py:170-172) and before submission (zaratan_8b.py:112-114). sacct billing (smoke.py:89-97). Device memory (smoke.py:100-119). Pass on (a), (b), (c) only. measure.json with sha256. Tests: test_rl4_launch.py:207 and :244, both pass. Open: (a) is hard-coded True and (b) defaults a missing gap to 0, so the smoke passes with no update pass (N10). The A42.4 storage sizes are incomplete (N11). `--reasoning` is not refused for a registered base (N14). |
| B2 cost and picks | PARTLY FIXED | rl4_cost.py: SU_GPU over sft, train, gate and deploy against C_train (:84-86), without the smoke. SU_tables against 1,000 separately (:109-113). t_G and t_L from rollout2 x 20 + group x 32 (:59-65). t_E = 32 t_V (:69). Cheapest card per stage (:83). H100 rule (:116-126). C_train from zrun's registry with W1's B_XT and the balance cap (:129-150). Tests: test_rl4_cost.py:24, 39, 45, 60, 75, 87. I checked the XT and RQ3X name patterns against the real registry's job names: 3 XT and 6 RQ3X matches, none missed. rl4_pick_count.py categorises by (arm, target, budget), so budget-10 and ILI picks can be cut. Open: reuse subtracts a whole (config, target) pair, so all 4 fresh seeds are dropped. A42.8 reuses only the seed-4001 and seed-4002 rows (N8). The launcher's booking arithmetic is under Z2. |
| B3 base not a rival | FIXED | trainer.py: _add_base removed. The pool at start is snap0000 only (trainer.py:781-783), and pruning keeps the latest 8. Tests: test_rl4_integration.py:193 and test_rl4_llm_trainer.py:125 assert rivals are within {snap0000, snap0001}. Note N15: with 1 or 2 snapshots (updates 1 to 20), weighted_draw draws with replacement. |
| B4 k = 8 everywhere | FIXED | core.py:306-309 returns k; trainer._k_for; core.teacher_episode (:302); claude/teacher.py:159 `want = k`; arena (:177-182); probes (:61); gates use step_rules k. Test test_rl4_arena.py `test_llm_searches_propose_8_at_every_step_...` covers arena, probe, gates, teacher episode, core hook and trainer at 5.6 of 6 budget used. |
| B5 G4 | FIXED | analysis.py:375-383: primary_sequence_from_files is the two-sequence entry. The old one-sequence functions are gone (grep finds none). uniform_policies 3 or 5 (:306-316). With 3, family L's uniform test is descriptive and "competitive" is false (:369-372). Docstring rewritten. Tests: test_rl4_analysis.py:114, 134, 156, 172. My 20,000-case comparison: 0 disagreements. |
| B6 gates | FIXED | V_SEARCH_SEEDS 900-903 (rl4_gates.py:157). GATE_ARMS includes sft_v3 and base_v3, and g-fp handles both (:159, 237-245). One base model with every adapter by name: vLLM multi-LoRA or one PEFT model (:183-207). Test test_rl4_gates.py:107. New, separate issues: N6 (G-ID and G-FP do not share searches, so H_gate is under-projected) and N7 (non-final or failed checkpoints are gated). |
| B7 power | FIXED | rl4_power.py: common random numbers across deltas and levels, bisection to 0.1% of pair SD at 2,000 studies. Robust SD = 1.4826 x median pair \|a-b\|/sqrt(2) (tables.py:268-273). power.json: robust column filled (robust SD 0.00872), and 0.0125 is never above 0.00625. git_hash 433e6b44, the last change to rl4_power.py. My fresh-draw rates are 0.797 to 0.820. Test test_rl4_power.py. |
| B8 run contract | PARTLY FIXED | trainer.py:142-170, 340-342: patience, reasoning 96, cap 296, encoding, temperature and LoRA r/alpha/dropout are refused when not smoke. Test test_rl4_llm_trainer.py:324. NOT fixed: updates. train.py:120-121 rewrites preset.trainer.updates, train.py:136 builds the core from it, and the contract compares with `self.core.preset` (trainer.py:340). So any `--updates` value passes; my updates_bypass.py shows 37 accepted. The test passes MAIN_V4 itself, so it cannot see this. Fix: compare with the registered preset by arm (objective.<ARM_PRESETS[arm]>), or refuse `--updates` other than None or 100 in train.py, with a test through run_grpo's path. LoRA target modules are still not compared. |
| B9 text and records | FIXED | (a) MAIN_V4.reasons are A42.6's (objective.py:355-372). (b) The warm-up is now in A42.6's text (critic Addendum 3), and the core.py:107-110 docstring should cite it after the commit. (c) prepare_checkout.sh exists. (d) docs/attempt4_code.md matches the code. Stale text remains at stack.py:34-35 (float16 on V100; N14). (e) See L1. |
| B10 M per policy | FIXED | train.py:136 `{"seed": args.policy_index, **core_kwargs}`; zaratan_8b.py:91 passes the seed. M = 1e9 + 1000 x seed + i (core.py:474). |
| B11 arena k | FIXED | arena.py:39-66, 177-179: Arm.k None takes the kind's k. A mismatch is refused; "harness" arms are for toy and signal runs only. Test test_rl4_arena.py:172-175. |
| L1 fingerprints | FIXED (code); text sentence still due | make_core uses BundleGuard (core.py:464-471). It never opens heldout_fingerprints.json. Test test_rl4_guard.py:297 runs a fresh interpreter under an audit hook. My mutation shows the test detects an open. prepare_checkout.sh:17-21 excludes the file. Due before the commit: A42.7 still says the guard with mandatory fingerprints runs "on every table handed out for training", which is no longer how training works (N17). Regression N1. |
| Z1 sparse checkout | FIXED | prepare_checkout.sh: a blobless clone at $LEAGUETST/rl4/code/<commit>, sparse without results/, data/ and the fingerprints, checked, then made read-only. It imports only the stdlib on the login node; I checked with /usr/bin/python3. attempt4.sbatch runs on msai635-class from that checkout. zaratan.sh:36-38 refuses every 8B command. The job pre-flight (preflight.py:214-229) runs checkout_problems, a clean tree at LEAGUETST_GIT_HASH, forbidden args and environment, symlinks, quota and weights. Tests: test_rl4_launch.py:47, 80, 126; test_rl4_firewall.py:72. |
| Z2 booking | PARTLY FIXED | zrun book (zrun:514-546) runs the same cap checks and records an "external" event. zaratan_8b.py books before and after sbatch. It refuses a fifth job (:127-128), a booking past C_train (:129-132), W5 order (:119-126) and a non-A42-M card (:107-111). Tests: test_rl4_launch.py:80, 97; test_zrun_book.py (2), including zrun refusing an arch MIG job that an 8B booking pushes past 4,000. Open: N4 (double counting) and N5 (no G-RL gate). The H100 rule and A100-first are not enforced by the launcher (N14). |
| Z3 storage | PARTLY FIXED | Weights: zaratan_stage.sh checks every file against the Hub's LFS sha256 or blob id and writes weights_sha256.json. The pre-flight checks files against the manifest, read-only state and the committed published list (preflight.py:132-211). The environment is one packed tar. Open: the quota check compares the job's writes + 5 GiB with GROUP_FREE_GB, a number the operator types at submission (zaratan_8b.py:175, zaratan_job.sh:13). It is not the file group's quota read when the job starts, so a chained job can start on a stale figure, and there is no fake-quota-report test as CG27 asks. Copy-then-delete: artifacts.move_checkpoint (artifacts.py:185-199) is a same-filesystem helper with no caller, and no path copies Zaratan checkpoints to the Mac (N9). |
| Z4 audit hook | PARTLY FIXED | firewall.py installs the hook. sitecustomize puts it in every Python process, spawned workers included. Symlink refusal works. test_rl4_firewall.py covers a direct open, a symlink, a child interpreter, a spawn worker and list-form `cat`. Open: N2 (zrun's code copies are not a root) and N3 (shell-string, `sh -c` and cwd-relative subprocesses pass). Low: N12 (a breach outside update() is not marked failed). |
| Z5 no host or path | FIXED | venue() has no host (artifacts.py:76-83). checkpoint.json adapter_dir is relative, as are league.jsonl paths (trainer.py:621) and the SFT student (train.py:147). Test test_rl4_llm_trainer.py checks every *.json* the run writes for neither the host nor tmp_path. |
| Z6 device memory | FIXED | trainer.device_peak_gb is the larger of torch's peak and total minus free (trainer.py:143-148). The smoke samples both after every part (smoke.py:111-114). Note: sampled at the end of each part, not continuously; with vLLM sleeping during the update pass this is a fair bound. |
| Round-1 notes | open (low) | Still no test that MismatchStop or FirewallBreach writes FAILED.json; NonFiniteLoss is tested at test_rl4_integration.py:137. Resume is still tested only for grpo_v3 and league_v3 (T1). |

## 3. Checks against the registered text (beyond the round-1 wording)

* k: 8 at every LLM step in training, teacher, Claude, gates, probes and deployment, and 1 for classical arms and
  rivals (core.py:368). It matches A42.3.
* G4: two sequences at 0.00625, level passing after six credits, a G-ID-stopped sequence passes nothing, p* =
  max(main, worst, anon) under the three co-conditions, D5 worst case, the policy-map refusal, and family L at Holm
  0.025. It matches A42.10 and A42.11, including the 3-policy uniform_v3 wording rule.
* League pool: it holds earlier checkpoints of the policy only. snap{u} is saved after update u and used from update
  u+1; the start adapter is snap0000; the latest 8 are kept. It matches A42.6, except that the pool has fewer than 3
  members until update 21 (N15).
* Smoke pool (W2): start adapter plus two fresh LoRA initialisations. PEFT's default init sets B = 0, so all three
  act as the base. They are still distinct adapters to vLLM, which is what the timing needs.
* Filter warm-up and order: the code matches Addendum 3's clause, as the critic confirmed at f80dc25b. The critic's
  item 10 test (window restored into a fresh Core makes the same next 20 decisions; maxlen 64) does not exist yet.
  It is required before the first 8B job (N16).
* L1: training never opens heldout_fingerprints.json. The import graph and make_core are tested, and the checkout
  excludes the file.
* W6: the hook and symlink refusal exist; the coverage gaps are N2 and N3.
* Z1: the sparse checkout is outside zrun's job layout. The run root is $LEAGUETST/rl4/attempt4 and the checkout is at
  $LEAGUETST/rl4/code/<commit>. Neither is under data/, runs/ or code/.
* A42.13 row 10 and A42.14: C_train is fixed at A42-M "after the smoke's spend", and bookings count "after the A42-M
  commit (spent plus outstanding worst cases)". The launcher does neither (N4).
* A42.14 H_gate: "G-ID, G-FP and G-DIV read the same searches". The gates script does not (N6).

## 4. New findings

| # | Severity | Due | Finding | Fix |
|---|---|---|---|---|
| N1 | High | before the training bundle (better before the commit, so N17's sentence describes the final rule) | Regression from L1. BundleGuard.reason (guard.py:776-785) passes a non-generator table only if its own content digest is in the bundle record. TableSampler derives relabelled, partially shuffled and subsampled copies with a draw-specific seed (core.py:184-197), and antithetic twins, so none of these is ever recorded. Core.training_tables calls guard.check and raises on the first one (core.py:249). In my run 38 of 48 non-generator draws were refused. That is 30% of the A42.5 mixture plus every pool twin, and teacher episodes use the same sampler. Today's tests use only generator tables. | Carry the parent's content digest in Provenance for derived tables and accept a derived table whose root digest is recorded; or record derivations. Add a test with a recorded non-generator pool table through TableSampler. |
| N2 | Medium | before G-S | zaratan_job.sh:24 sets the hook roots to $LEAGUETST/data, $LEAGUETST/runs and $PWD/results only. zrun's shipped code copies, $LEAGUETST/code/<branch>-<sha12>/ (zrun:315), hold results/ledger.jsonl, since zrun ships it. An 8B process can read it; my fw2 probe shows READ. preflight.FORBIDDEN_IN_JOB and prepare_checkout.sh already treat $LEAGUETST/code as forbidden, so this is the one missing place. A42.7 names "zrun's job folders, results/". | Add $LEAGUETST/code to LEAGUETST_FIREWALL_ROOTS, or block any path with a results/ component. Add a test. |
| N3 | Medium | before G-S | The hook checks argv elements as whole paths only. Shell strings (`shell=True`, `sh -c "..."`) and a relative path with a forbidden cwd (the Popen event's args[2]) pass, as does os.spawn* (args[1] is the path). Commit 35bcdd23 says a shell command is tested, but the test uses list-form `cat` only. | Split string arguments into words, check the cwd argument and the os.spawn path. Test each case. |
| N4 | Medium | before the H100 smoke and the first post-A42-M job | zaratan_8b.plan (:130-132) adds every attempt-4 booking at its worst case to the new job's worst case and compares with the cap. Before an H100 smoke, the cap is c_train(), whose S_spent already holds the A100 smoke, so that smoke counts twice. After A42-M, the cap is A42-M's C_train, which already subtracted the smokes' spend, yet the smoke bookings count again. test_rl4_launch.py:122-123 asserts this refusal. Finished jobs stay at their worst case, against row 10's "spent plus outstanding worst cases". The final short link of each chain and every gate or SFT job are over-counted, which can stop policies that registered arithmetic would let run. | Count only bookings made after the A42-M commit (or name the smoke layout apart). Use zrun.usage_by_agent's measured `used` for finished jobs (live_state already calls it). Fix the test. |
| N5 | Medium | before any policy other than grpo_v3 p0 | A42.13 row 5: "No other policy starts before G-RL passes". zaratan_8b.plan allows grpo_v3 p1 as soon as p0 has a booking (test_rl4_launch.py:117-118). No G-RL record is read. | Require a G-RL result file with passed true, ideally committed, before any other policy's first job. Add a test. |
| N6 | Medium | before A42-M (H_gate) and the gates | rl4_gates.main runs G-ID's real searches (arm, sft_v3, base_v3) and then G-FP's real searches separately. sft_v3 and base_v3 are re-searched for each trained arm. A42.14 says the gates "read the same searches". Per V table and seed, the code runs 73 search sets against the formula's 51 (3 + 2 x 24), so H_gate is about 1.43 x under-projected. With GPU sampling, G-ID and G-FP also see different "real" searches. | Write each policy's real and permuted returns and lookups once per (policy, table, seed), and have G-ID, G-FP and G-DIV read them. |
| N7 | Medium | before G-ID | adapter_paths (rl4_gates.py:163-180) takes a policy's last saved checkpoint without checking DONE.json or FAILED.json. A failed or unfinished policy's intermediate adapter is gated as final, and a missing policy is silently skipped. | Require DONE.json and the final update's checkpoint. Record a failed or missing policy and apply the registered rule explicitly. |
| N8 | Medium | before the pick count | rl4_pick_count.py:41-47 drops a reused (config, target) pair entirely, and su_cut_order charges 4 seeds per remaining pair. A42.8 reuses only PICK_E4B rows at seeds 4001 and 4002, so 4003 and 4004 still train. A42.14 says "minus PICK_E4B rows reused". SU_picks is under-counted, which risks the 1,000 SU MIG booking. | Take reused (config, target, seed) rows and subtract per seed, including after cut step 5. |
| N9 | Medium | before the first training job | A42.4: every checkpoint except the kept set is "copied to the owner's machine with its sha256 and then deleted from scratch". move_checkpoint has no caller and copies within one filesystem. Nothing fetches attempt-4 outputs to the Mac or deletes them after a sha256 match (compare zrun prune-ckpt for RQ3X). With checkpoint_every 10 and the 100 GB group quota, scratch fills during training. | Add a Mac-side fetch, verify and remote-delete tool for attempt-4 checkpoints, with the kept set as A42.4 lists it. |
| N10 | Medium | before G-S | smoke.py:245-246: "a_every_part" is always True, and b_gap reads `mismatch.mean` with default 0.0. If an update keeps no group (both tables flat, possible with an untrained base whose answers fail to parse), no update pass runs, t_G_group or t_L_group is 0, and the smoke still passes. A42-M would then project t_G from the rollout alone. | Make (a) require an update pass in both arms (no "no_update", groups_kept at least 1, a measured mismatch) and every timing above 0. Add a test. |
| N11 | Low | before G-S | A42.4 [MEASURE]: weights, environment, one adapter and one resume state. smoke.py:250 records weights (HF_HUB_CACHE) and env (VIRTUAL_ENV). zaratan_job.sh runs the venv's python without activating it, so env is None. Adapter and resume-state sizes are not recorded. WORST_WRITES_GB (zaratan_8b.py:48) are fixed guesses. | Record the packed tar, one saved adapter and one saved state. Set WORST_WRITES_GB from measure.json at A42-M. |
| N12 | Low | before training | FirewallBreach marks the policy failed only inside update() (trainer.py:795). A breach in evaluate() or checkpoint(), or in a vLLM worker, crashes the job, and the chain treats it as an infrastructure interruption. The log lines carry only a pid. | Have zaratan_job.sh (or the next link's pre-flight) fail the policy when firewall.log grew during its job. Add the job and policy to log lines. |
| N13 | Low | when later roots are set | forbidden_mentions exempts only LEAGUETST_FIREWALL*. Setting LEAGUETST_LATER_ROOTS makes every job refuse itself, so the later roots are unprotected by default. | Exempt LEAGUETST_LATER_ROOTS, or pass the later roots through LEAGUETST_FIREWALL_ROOTS. |
| N14 | Low | before the commit or as noted | Small items: (a) stack.py:34-35 docstring still offers float16 on V100. (b) smoke.py does not refuse `--reasoning` other than 96 for a registered base. (c) train.py sft exposes epochs, lr, keep-fraction, reasoning and encoding with no refusal; zaratan_8b passes the defaults. (d) zaratan_8b does not enforce A100-first or rl4_cost.h100_smoke_needed before an H100 smoke. (e) If the second `zrun book` fails after sbatch (a concurrent booking), the Slurm job runs unbooked. (f) The smoke searches V's first two tables (seeds 2e9, 2e9+1) in the process that ran a trainer update; nothing is kept, but A42.5 says V is "never read by a training process". (g) rl4_cost scales the league rollout by searches/16 at ladder step 3, though the 3 LLM rivals do not halve (about 15% low at that step). (h) LoRA target modules are not in the run contract. | One-line fixes or a sentence each. |
| N15 | Low (text) | before the commit | Until update 21 the league pool holds 1 or 2 snapshots. weighted_draw (league.py:79-85) then draws the 3 rivals with replacement, while A42.6 says "without replacement". | One clause in A42.6, or a code rule. |
| N16 | Required (critic Addendum 3 item 10) | before the first 8B job | No test shows that a StreamingFilter window restored by Core.load_state_dict into a fresh Core gives the same next 20 keep decisions after at least 9 pairs, with maxlen 64. | Add it to tests/test_rl4_core.py. |
| N17 | Text | before the commit | A42.7 still describes HeldOutGuard, with mandatory fingerprints, on every table for training, SFT, teacher episodes, V and probes. Training now runs BundleGuard. It applies the name, provenance and metric rules itself. For non-generator tables it relies on the Mac's full-guard record in the training bundle. Generator tables pass on provenance alone. | One sentence in A42.7, written after N1 is fixed. |

## 5. Regressions and repository hygiene

* Only three files outside code and tests change between main and f80dc25b: docs/attempt4_code.md,
  results/attempt4/power.json and results/attempt4/template_digests.json. All three are new files.
* No ledger row or existing doc is touched. The diff from the merge base is additions only.
* template_digests.json is current (test passes).
* N1 is a regression caused by a fix. The other new findings are gaps in new code.
* The full suite count rose from 1,109 to 1,336 passed, mostly from main's merges. Nothing fails.

## 6. Owner-only steps

These are not code failures. They block the A100 smoke until done:
1. Stage the weights on the login node (`zaratan_stage.sh weights qwen3-8b`, network there only) and commit the
   written weights_sha256.json as leaguetst/rl4/llm/weights_sha256.json. Every job pre-flight refuses until then.
   zaratan_stage.sh takes CODE from a zrun code folder of the commit; that is login-node staging only.
2. Build the packed environment (`zaratan_stage.sh env`). The packed venv's bin/python links to the login node's
   python3.12, which must exist at the same path on GPU nodes; the smoke will show it.
3. Group quota (G-V, A42.13 row 1). About 26 GiB were free on 8 Dec. Weights (about 16.4 GB) plus the packed env (6
   to 9 GB) leave less than the smoke's 2 GB plus the 5 GiB margin. Free group space before G-S, or the pre-flight
   refuses the smoke.
4. Supply `--group-free-gb` from the quota command at each submission (until Z3's in-job read exists).
5. Push the commit and run prepare_checkout.sh with REMOTE and COMMIT on the login node. Keep the ssh ControlMaster
   session alive for zaratan_8b.py's sbatch through zrun.ssh.
6. zrun's "rl" agent cap (1,400 SU, shared with every rl job) also binds the 8B bookings made with `--agent rl`. It is
   not in A42.14's C_train. If it is smaller, zrun refuses bookings that C_train allows. The owner may align the caps.
7. After G-S: the A42-M record (C_train, card per stage, uniform_policies, no_shuffled) for every later stage.

## 7. What round 3 needs

Fixes with tests:
* Before the commit: N1, B8's update count, N14 (a) and (b).
* Before G-S: N2, N3, N10, N16, and N4's H100 part.
* Later, but cheap now: N4 (rest), N5, N6, N7, N8, N9, N11 to N13.

Text: N15 and N17.

Re-verification can be limited to these items and the PARTLY FIXED rows above. Everything marked FIXED needs no
further round.

Verdict: FAIL
