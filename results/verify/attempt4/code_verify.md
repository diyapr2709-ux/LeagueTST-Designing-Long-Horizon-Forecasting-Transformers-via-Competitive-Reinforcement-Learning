FAIL

# Independent verification of the attempt-4 code before A42/A43 are committed

Verifier: independent agent, 8 to 9 Dec 2026. Code: branch worktree-agent-af9e20f22692d5983 at 05dd6473 (built on
main 91a09fe0), read-only. Registration: /Users/diyap/leaguetst_sessions/work/registration_RQ1_attempt4_final.md (A42
with A42.23 CG1 to CG28, A43). Critic: critic_registration_RQ1_attempt4.md, Addendum 2 (W1 to W9). Not opened: data/
(any file), results/final/, results/revalidation/. No GPU, no Zaratan, no network, no Claude call. My scripts and
outputs are in /private/tmp/claude-501/s/446197880188/scratchpad/verify_attempt4/ (g4_check.py, filter_check.py,
misc_check.py, power_check.py and their .json outputs). For the parts I re-derived, my scripts do not import the code
under test. They import it only as the thing being compared.

## Verdict in one paragraph

The core of the method is sound, and I re-derived it independently:
* the four presets equal A42.6 field by field;
* the pair-aware variance filter matches my own implementation;
* the trainer runs all four arms;
* resume is bit-exact;
* the G4 level-passing procedure matches my own version on 20,000 random cases;
* familywise error under the global null stays at or below 0.0125 in every conditional-null scenario.

Seven of the fourteen before-commit gaps are not closed as A42 states them:
* CG10: the smoke is not the registered G-S.
* CG8: the cost script compares the wrong total against C_train, and the pick count cannot apply SU cuts 2 and 4.
* CG6: the gates use the wrong V search seeds and skip G-FP and G-DIV for sft_v3 and base_v3.
* CG5: G4 crashes after ladder step 1, and the function A42.10 names runs the old single-sequence rule.
* CG7: the robust-SD column of power.json is empty, and one cited row is off.
* CG1: the run contract does not refuse an early stop or a different decode split.
* CG9: the gates' V search seeds again.

Two training behaviours also contradict A42.3 and A42.6:
* the untrained base model is a league rival;
* k is cut near the end of the budget in training but not in deployment.

The Zaratan 8B path (CG26 to CG28, due before the first 8B job, which is the smoke right after the commit) contradicts
A42.7. It runs inside zrun's job layout, which links data/trainval/ and ships results/ledger.jsonl into every work
copy. It has no sparse checkout; the A42.7-cited prepare_checkout.sh was deleted in e0e03fe8. Its pre-flight checks
nothing about the checkout. There is no audit hook, no quota check and no computed C_train.

Every item is fixable in code, mostly without changing A42's text. The list is long and touches G-S, G4 and the cost
script, so I return FAIL rather than PASS WITH FIXES: the fixes need a re-verification before A42 is committed.

## 0. Tests and integration smoke run

* `tests/test_rl4_*.py` (attempt-4 tests only): 340 passed, 0 failed, 0 skipped, exit 0, about 3 minutes. Command: in
  the worktree, `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_rl4_*.py -rs`.
  The full suite was not rerun (developer: 1,109 passed, 8 skipped).
* CPU integration smoke, `scripts/rl4_launch/smoke.py --model tiny --backend hf --device cpu` with the docstring's
  sizes:
  * grpo_v3, 1 update: exit 0.
  * league_v3, 2 updates: exit 0.
  * Both wrote smoke.json and measure.json with sha256.
  * measure.json lacks t_V, t_H, t_F, t_E, the billed rate from sacct and the bfloat16 support record (see B1).
  * league.jsonl shows the pool `["base", "snap0000", ...]` (see B3).
* The worktree is still clean after the runs (`git status` empty).

## 1. What I verified as correct (evidence)

| Item | Evidence |
|---|---|
| CG1 presets | My fixture typed from A42.6 (41 fields: reward, AlgoSpec, TrainerSpec, idle limits) against MAIN_V4, MAIN_V4_LEAGUE, MAIN_V4_UNIFORM and MAIN_V4_SHUFFLED: 0 differences in each (misc_check.json "presets"). max_steps 58 for all (objective.py:146-153: 2 x ceil(200/8) + 8). League: 3 snapshot plus 1 classical rival, every 10 updates, keep 8, strength or uniform (league.py:71-72; objective.py:385-392). Shuffled flag only on MAIN_V4_SHUFFLED. DecodeSpec.capped(296, 96) gives 96/192/296 (generate.py:63-70; test_rl4_objective.py:173-195). |
| CG1 TrainConfig | TrainConfig.from_preset reads every preset field (trainer.py:127-138, 179-183). Core.check_config refuses group size, k, max_steps, lr, importance cap, grad clip, updates, tables kept and drawn, draw rounds, train_fraction and league sizes, plus any AlgoSpec difference (core.py:256-273; test_rl4_core.py:214-238). The trainer refuses an lr, importance cap or completion cap unlike the AlgoSpec (trainer.py:296-312). Gaps: B8. |
| CG2 filter | My re-derivation (filter_check.py; A42.6 words plus the code's 8-pair warm-up) against Core.batch_advantages on 60 draws x 40 groups with flat twins: 0 disagreements, no live pair split, never more than 32 kept. The flat-twin case (the flat twin dropped, its partner kept on the pair mean) matches the text "a group whose SD is below 1e-6 is dropped; the rest pass ..." (test_rl4_core.py:258-273). |
| CG3 arms | All four arms run updates end to end through GRPOTrainer on the tiny model (test_rl4_integration.py:154-198). shuffled_v3 permutes across the draw through the batch hook (core.py:392-393; rewards.py:354-376); core.advantages refuses it per group (core.py:416-417). |
| CG4 resume | The full state is saved after every update: trainable weights, optimiser, torch and numpy generators, the core's rng, filter window, league wins and log, and the pool paths (trainer.py:659-699; core.py:421-434). A run interrupted at update 2 of 3 and resumed matches the uninterrupted run in logs, per-update adapter sha256 and parameters, for grpo_v3 and league_v3 (test_rl4_integration.py:96-126). NonFiniteLoss writes FAILED.json; three interruptions of one update make the 4th start fail the policy (trainer.py:720-730, 758-763). MismatchStop goes through the same branch, but no test checks that it writes FAILED.json (add one). |
| CG5 procedure | My own two-chain level-passing procedure (g4_check.py) against analysis.sequence_procedure on 20,000 random p* vectors, about 20% of them with one sequence stopped at G-ID: 0 disagreements in credited counts and tested-at levels. p* (analysis.py:300-307) is max(main, worst, anon) under the three co-conditions, and 1 without the anonymised copy. D5 worst case (analysis.py:281-291): worst over both arms for a failed, retried, missing or failed-policy seed of the test arm, best for the comparator. Family L: Holm at 0.025 on p*, undeployed arm at p 1, "competitive" also needing S_L test 1 credited and uniform_v3 at 5 policies (analysis.py:393-394, 408-427). Policy-map refusal (analysis.py:270-278). |
| CG5 global null | My simulation (g4_check.py: 15,000 studies per scenario; 100 shared-seed-correlated pairs; 2% failed seeds; anonymised copy correlated with the named copy; my own sign-flip test (2,000 flips) and hierarchical bootstrap). Familywise rejection: exchangeable null 0.00013 with p* (0.0057 with p_main and the sign only); conditional null with between-policy SD 0.5, centred, 0 (0.0029); S_G truly better and passing its level, S_L null: 0.0006 on S_L (0.0071). Monte Carlo SE at 0.0125: 0.0009. All at or below 0.0125. Unconditional (method-level) null, between-policy SD 0.5 not centred: 0.0245 with p*. See T3. |
| CG8 formulas and ladder | My re-derivation of H_train, H_sft, H_gate (P_LLM 24), H_deploy and H_total from A42.14 equals rl4_cost.hours (9,063.89 GPU-hours on a fixture). The ladder applies one step at a time while the projection fails, stops at the first passing step, never touches league, grpo or sft counts, and records "not run for compute" past step 7 (rl4_cost.py:88-106; test_rl4_cost.py:27-55). Other gaps: B2. |
| CG9 seeds | Training surrogate seeds come from rng.integers(1e9) (core.py:183): 40 drawn, all below 1e9. V_SEEDS 2e9 to 2e9+99 (core.py:64). M is 1e9 + 1000 x core seed + i (core.py:469). training_tables refuses any M or V seed (core.py:242-247; checked with a V-seed table). Gaps: B6 (V search seeds) and B10 (M per policy). |
| CG11 Claude | max_tokens 8,192 enforced (claude/teacher.py:140-141; budget.py:49). Step cap 58 and idle 8 (teacher.py:45-46, 151-157). Round-robin comparator seeds (teacher.py:49-56). A stop at max_tokens is a malformed answer, not a failed search (teacher.py:125-128). Refusal or a served-model mismatch fails the search, never retried. created_at recorder (client.py:48-60). No sampling parameters (test_rl4_claude.py:213). Whole-search worst-case reservation (teacher.py:144-147). |
| CG12 step rules | step_rules: LLM idle 8, cap 58, k 8; classical idle 50, no cap, k 1 (arena.py:42-54), used by run_arena (arena.py:171-175) and probes (probes.py:56-70); test_rl4_arena.py:159-175. Gap: B11. |
| CG13 | models.REGISTERED is (qwen3-8b, qwen2.5-7b) (models.py:73-75); train.py, zaratan_8b.py and smoke.py choose only from it (smoke adds "tiny"); zaratan.sh refuses 1.5B strings (zaratan.sh:34-35); test_rl4_launch.py:176. |
| CG14 | scripts/rl4_template_digests.py writes results/attempt4/template_digests.json (Qwen prompt fixtures named and anonymised, PromptSpec, decoder, bases, Claude request per teacher model); test_rl4_template_digests.py:30 shows the committed file is current. Minor: the Fable 5.2 request body is not digested; the docstring still says "Nexus environment job". |

## 2. Required before A42 is committed (code unless stated)

B1. CG10 and G-S: the smoke is not the one A42.13 row 2 registers (with W2, W3, W9).
* It runs at the preset's full size: 32 kept and 40 drawn tables, because zaratan_8b.py:57-61 passes no --tables or
  --drawn and smoke.py:175-176 defaults to the preset. Row 2 says "on 2 tables instead of the 40 drawn".
* It runs 3 updates (grpo) and 4 (league), not "one update's rollout and its full update pass" (zaratan_8b.py:43).
* It runs one job per arm per card, not "one Slurm job" per card.
* The time limit is free (--time); the registered limit is 90 minutes, and a smoke stopped at its limit makes its card
  ineligible.
* The league is seeded by snapshotting every update (smoke.py:15-16, 178; zaratan_8b.py:41-43). W2 replaced this
  with "rival pool seeded ... with three distinct adapters (the start adapter and two copies with fresh LoRA
  initialisations)".
* Missing parts: 8 searches on V-type surrogates through scripts/rl4_gates.py (t_V), 2 searches of 105 lookups (t_H),
  one SFT epoch over 1,000 TPE rows (t_F).
* t_D comes from 2 x 2 searches on M, not 8 deployment searches (smoke.py:72-73, 87-102).
* The billed rate comes from a constant table (smoke.py:124), not sacct.
* Float16 is a choice (smoke.py:76-77; zaratan_8b.py:37-39; stack.py:34-35), against W3's "no stage runs in float16".
* bfloat16 support is not recorded per card, and there is no refusal before submission (W9).
* k_v3_1 (smoke.py:223-228) mixes the descriptive parse and close rates with criteria (b) and (c).

Change: make one G-S job per card that does exactly row 2's parts at row 2's sizes on 2 tables, seeds the league pool
with the three adapters, refuses float16, records torch.cuda.is_bf16_supported() and the sacct billing, writes every
[MEASURE] symbol of A42.14 into measure.json, and states pass/fail on (a), (b) and (c) only. Add a CPU test with the
tiny model, and a test that a card without bf16 is refused before submission.

B2. CG8, the cost and pick-count scripts against A42.14 and W1.
* rl4_cost.py:78-83 compares sum(SU of smoke, sft, train, gate, deploy) + SU_tables with one cap. A42.14 defines
  SU_GPU without the smoke and compares it with C_train. The smoke's spend is already inside C_train's S_spent.
  SU_tables is checked separately against the 1,000 SU MIG booking ("At A42-M, G-$ checks SU_GPU against C_train ...
  and SU_tables against the attempt-4 MIG booking"). On my fixture the code's total exceeded SU_GPU by 1,209.6 SU:
  144 of smoke SU and 1,065.6 of table SU (misc_check.json "cost"). Fix: SU_GPU = 2 (r x H) over sft, train, gate and
  deploy only, against C_train; a separate SU_tables check against 1,000; both in the output.
* t_E is a free input (rl4_cost.py:28). A42.14 fixes t_E = 32 x t_V. Derive it.
* The code takes t_G and t_L as full-update times. A42.14 defines them as "the smoke's 2-table rollout time x 20 plus
  its per-group update time x 32". Code the conversion from measure.json.
* The card per stage is an input (rl4_cost.py:77). A42.14 picks, per stage, the eligible card with the smallest
  r_c x measured time. Code it from per-card measurements.
* The H100 rule (row 2: smoke H100 only if A100 failed (b) or (c), failed only on wall time, or its SU_GPU at step 7,
  or at the step before its passing step, is at most 1.5 x C_train) is not coded. It decides whether the second smoke
  runs.
* C_train (A42.14 with W1) is not computed anywhere. It is required "before each smoke job", so before G-S. Formula:
  4,000 - S_spent - B_XT - B_RQ3X - B_pick from zrun's registry (jobs.jsonl), with B_XT as W1 defines it, capped by
  the msai635-class balance; "not run for compute" if it is not positive. Add the CG26 test "C_train on a fixture
  ledger".
* rl4_pick_count.py:20-44 assigns a category per arm only. Budget-10 picks and ILI picks of core arms land in "core"
  and survive every cut. My check: ETTh1 and ILI picks at budgets 10, 25 and 50 of two core arms kept 12 picks after
  every SU step at cap 0. So SU-order steps (2) and (4) can never act. Fix: categorise by (arm, target, budget),
  subtract reused PICK_E4B rows ("minus PICK_E4B rows reused"), and test both cuts.

B3. Contradiction with A42.6: the untrained base is a league rival. In league mode the trainer adds "base" (Qwen3-8B
with no adapter) to the rival pool before snap0000 (trainer.py:747-749, 701-704; restored at 688-690). It stays in
the pool forever, because pruning touches only "snap*" names (trainer.py:571-577). core.select_rivals draws from it
(trainer.py:337-340). A42.6 says the 3 rivals are "frozen earlier checkpoints of the policy (the start checkpoint
included ...)". The start checkpoint is the SFT student, snap0000. The base is not a checkpoint of the policy. Seen in
my smoke run's league.jsonl and asserted by test_rl4_integration.py:193. Fix: drop _add_base from the league pool and
fix that test.

B4. Contradiction with A42.3 ("k = 8 for every LLM arm ... in training, teacher episodes, gates and deployment"). In
training, teacher episodes and Claude searches, k is cut to max(1, min(8, ceil(remaining full runs))):
* core.py:304-305, through trainer._k_for (trainer.py:314-318);
* core.teacher_episode (core.py:300);
* claude/teacher.py:158.

Deployment and the gates prompt with k 8 at every step (arena.py:174 uses Arm.k; rl4_gates.py:64 uses
step_rules["k"]). My check: at 47.3 of 50 full runs used, training prompts "Propose 3", deployment "Propose 8"
(misc_check.json). This is also a train/deploy difference in the prompt. Fix: k = 8 at every step everywhere (the
registered text), with a test that one observation gets the same k in the trainer, teacher, arena, gates and probes.

B5. CG5 (G4):
* (a) After ladder step 1 G4 crashes. POLICY_BLOCKS fixes uniform_v3 at 5 (analysis.py:266), and primary_family checks
  every listed arm (analysis.py:371-374). A uniform_v3 with three policies on seeds 0 to 59, as A42.3 registers after
  that step, is refused ("policy map incomplete", misc_check.json). Fix: take the A42-M ladder outcome as an input
  (uniform_v3 blocks 3 x 20 when step 1 applied); family L's league-against-uniform test is then descriptive and
  "competitive" is never written. Add a test.
* (b) A42.10 names `analysis.primary_sequence_from_files` ("extended for the two sequences and the level passing") as
  G4's entry. That function (analysis.py:250-257) still runs the old rule through primary_sequence: one sequence at
  0.0125, no worst case, anonymised copy as a rejection, and a league family at Holm 0.05 (analysis.py:186-230). The
  v4 entry is primary_family_from_files (analysis.py:430-436). Fix: make primary_sequence_from_files the v4 procedure
  (or delete the old functions and change A42.10's citation before the commit), and rewrite the module docstring
  (analysis.py:1-17), which still describes the old rule.

B6. CG6 (gates):
* V's search seeds are registered as 900 to 903 (A42.5). rl4_gates.py:183, 188 uses range(--seeds), that is 0 to 3.
* G-FP and G-DIV are "per LLM arm" (A42.13 rows 7 and 8), and H_gate counts all 24 policies with real and permuted
  feedback. main() computes them only for the --arm given (rl4_gates.py:199-207). sft_v3 (five students) and base_v3
  (two-level interval) get neither. Add an entry for them.
* Every adapter is loaded as a full 8B through hf_policy with no shared base (rl4_gates.py:190-200; policy.py:127).
  A G-ID job would hold 11 copies of the 8B, which does not fit one card. Load the base once and switch adapters.
  The smoke's t_V must be measured on this same path.

B7. CG7 (power):
* results/attempt4/power.json has robust_seed_sd null and an empty robust column. A42.16 requires raw MSE, pooled SD
  and robust SD. Compute the robust seed SD on ETTh1 (A42.8, C79) and rerun.
* My independent simulation (power_check.py, 1,500 studies) gives 88.4% credited power at the reported detectable
  difference for level 0.00625 with between-policy SD 0 (0.01146 MSE). The cause is a 16-point grid at 400 studies
  with linear interpolation (rl4_power.py:53-63).
* Two pairs of rows are non-monotone in the level: at between-policy SD 0.5, 0.01476 at 0.00625 against 0.01507 at
  0.0125.
* Fix: bisection or a fine grid with at least 2,000 studies and common random numbers across levels, then refresh
  power.json. A42 quotes it as a [COMPUTE] value.

B8. CG1, "the trainer refuses any difference":
* patience (an early stop, forbidden by A42.6) is exposed at train.py:73 and refused nowhere. My check: check_config
  accepts patience 5.
* --reasoning and --encoding are free (train.py:51-53). The contract checks only that max_tokens is at most 296
  (trainer.py:305), so a 64/224 split or encoding "index" passes.
* Temperature and LoRA r, alpha, dropout and targets are not checked against the preset.
* --updates rewrites the preset before the core is built (train.py:120-121), so any update count passes.

Fix: for non-smoke runs, refuse patience other than None, reasoning other than 96, answer other than 192, a
temperature other than the preset's, encoding other than "values", LoRA unlike the preset, and updates other than 150
or the A42-M ladder's 100.

B9. Text and record consistency, to settle before the commit:
* (a) MAIN_V4.reasons (objective.py:355-372) contradicts A42.6's reasons. It calls the median "the registered
  alternative" (A42.6: "not adopted"), says "16 searches on 16 tables or 8 on 32 ... (an owner decision)" (the ladder
  is now mechanical), and cites "IsoCompute". These reasons are written into every run record (train.py:147). Replace
  them with A42.6's reasons.
* (b) StreamingFilter's 8-pair warm-up (core.py:110-118), during which pairs face only the 1e-6 minimum, is not in
  A42.6. Add a clause to A42.6 or to the cited docstring.
* (c) A42.7 cites scripts/rl4_launch/prepare_checkout.sh, which was deleted in e0e03fe8 (see Z1).
* (d) docs/attempt4_code.md conflicts with W3 and A42.7. It says V100 "would run in float16", that zaratan.sh
  "refuses only the continuity model, test-side paths and GPU types zrun lacks", and describes the smoke as
  "3 updates as grpo_v3 and 4 as league_v3". Stale docstrings name A6000, A5000 and Nexus (smoke.py:10-11;
  rl4_template_digests.py:8).
* (e) Disclosure L1 below.

B10. A42.5 registers M as "seeds 1,000,000,000 + 1,000 x the policy seed + i". train.py:135-136 and
zaratan_8b.py:71-73 pass no core seed, so every policy gets make_core(seed=0): the same 16 M tables, and the same
Core.rng stream for the shuffled permutation. Fix: pass core_kwargs {"seed": policy_index}.

B11. CG12 robustness: Arm.k defaults to 1 and kind to "classical" (arena.py:57-66). run_arena uses arm.k, not
step_rules(kind)["k"] (arena.py:174). An LLM arm built without k=8 runs at k 1 without error; the repo's own test does
this (test_rl4_arena.py:168). Make run_arena use the rule's k, or refuse a mismatch.

## 3. Zaratan 8B path (CG26 to CG28; due before the first 8B job, which is G-S right after the commit): not closed

Z1. The jobs run inside zrun's job layout, which A42.7 forbids ("never through zrun's job layout, which links
data/trainval/ into every job").
* zaratan.sh:43-53 submits with `zrun submit --agent rl --worktree ...`.
* zaratan_job.sh runs "inside a zrun job (the work copy is the current folder)".
* zrun's task.sh hard-links the shipped tree into a work copy, keeps its data/trainval link (task.sh:122-130) and
  exports ZRUN_DATA=.../data/trainval (task.sh:133).
* zrun ships every committed file except results/final/, results/revalidation/, three bulky results folders and data
  files (zrun:72-84, 292-307). So results/ledger.jsonl, which holds the E1 validation rows that build the targets, is
  in every 8B job's work copy.
* There is no sparse checkout: prepare_checkout.sh was removed in e0e03fe8.
* The in-job pre-flight `preflight job` (preflight.py:192-197) checks only the kill date and the weights. It never
  calls checkout_problems and does not check a clean tree at the commit. It does not refuse arguments or environment
  naming data/trainval/, results/, zrun's runs/ or code/ folders, or the later-segment roots. zaratan.sh:32-39 refuses
  only results/final, results/revalidation and a few script names.

Required: a sparse checkout of the commit without results/ and data/ under the attempt-4 root, made read-only; an
msai635-class sbatch template that runs from it; a pre-flight that runs checkout_problems plus the refusals above;
the CG26 tests.

Z2. Booking (W8, CG26):
* zrun books every submit's worst case in its registry and checks the rl cap (1,400) and the 4,000 total before
  sbatch (zrun:475-486). So 8B bookings are visible to zrun's cap checks only while the 8B path submits through zrun.
  Keep that property after Z1, for example by booking through zrun's registry from the new template.
* The attempt-4 cap is a hand-set VENUE_CAP_SU in a separate Mac ledger (zaratan.sh:19, 51-52), not C_train computed
  from zrun's ledger.
* Not coded: at most 4 attempt-4 GPU jobs at once, the interleaved start order (W5), and the card per stage read from
  A42-M (the card is a CLI argument, zaratan_8b.py:92).
* Tests missing: a fifth concurrent job, a booking past C_train, C_train on a fixture ledger, zrun refusing a MIG job
  that an 8B booking pushes past the cap, the start order.

Z3. CG27:
* There is no group-quota check against worst-case writes plus 5 GiB. zaratan_stage.sh:17-21 uses `df` on the
  filesystem; the pre-flight has nothing.
* The weights manifest is computed from the bytes just downloaded (zaratan_stage.sh:36-42), not checked "file by file
  against the revision's sha256 list" (A42.4). Compare with the Hugging Face LFS sha256 of each file at the pinned
  revision, recorded in the repo.
* No checkpoint copy-with-sha256-then-delete step exists.
* A42.4 says the environment is "one packed copy"; the code builds an unpacked venv (zaratan_stage.sh:47-54). Align
  the code or the text.

Z4. CG28 (W6): no audit hook (no sys.addaudithook anywhere) and no symlink refusal. Not started.

Z5. Records name the host and scratch paths, against A42.17 and C78:
* artifacts.venue() writes the host (artifacts.py:79);
* checkpoint.json writes the absolute adapter_dir (artifacts.py:178);
* league.jsonl writes absolute paths (trainer.py:578);
* the end-to-end test asserts the host is present (test_rl4_integration.py:183).

Write paths relative to the attempt-4 root and drop the host from anything that can be committed.

Z6. G-S criterion (c) reads torch.cuda.max_memory_allocated in the trainer process (trainer.py:653). With vLLM's
engine in its own process, that misses the vLLM pool. Read device-level use (NVML or torch.cuda.mem_get_info) at the
peak.

## 4. Leaks of target or held-out values

L1 (disclosure required before the commit). leaguetst/rl4/heldout_fingerprints.json (sha256 f309e849..., registered
in A42.7) holds the validation rank of every config of both targets (ETTh1 T=336 and ILI T=24), quantised to 1/65535,
under keys anyone can recompute.
* The salt "rl4-heldout-v1" is in the file and in guard.py:62.
* key_position is sha256(salt | index tuple) (guard.py:305-306, 438).
* I matched 2,368 of 2,368 position keys against tables.patchtst_space() (no data/ read; values not printed). So the
  ranking (mean_rank, guard.py:411), per-field-value mean-rank effects and quantile shapes are recoverable.
* The file is in leaguetst/, so it is in every training checkout and loaded by every training process (HeldOutGuard is
  mandatory).
* No reward, prompt, selection or checkpoint path reads it beyond the guard's refusals, so I found no leak into
  training. But A42.7's description of the checkout ("holds no results/ledger.jsonl and no E1 per-window file") reads
  as if no target information is present.

Required: one sentence in A42.7 or A42.18 stating that the guard file carries the targets' quantised validation
ranking. Alternatively, rebuild it with a secret salt that is never shipped; that changes the registered sha256, so it
must happen before the commit.

L2. Through Z1, every 8B job's work copy holds results/ledger.jsonl and a data/trainval link. No attempt-4 code reads
them, but A42.7 forbids their presence.

L3. No other path found:
* The trainer, core and gates use only Tier B surrogates.
* V (2e9 onward) and M (1e9 onward) are disjoint from training seeds, and the sampler refuses them.
* Prompts carry the opaque "tab" code and pass the screens.
* No attempt-4 code reads the HPO-B meta-test, A43's tables or RQ3X later segments yet (CG15 onward).
* guard.WindowCorrelationCheck.from_trainval (guard.py:277-282) reads data/trainval CSVs but has no caller outside
  tests.

## 5. Notes (no change to code required)

T1. Resume is tested for grpo_v3 and league_v3 only. Add uniform_v3 and shuffled_v3: the shuffled permutation draws
from Core.rng, which is saved, so it should pass.

T2. Under the zrun layout, data/trainval/ exists in the work copy. A registered pre-flight would refuse every such job
(A42.7 refuses an environment referencing data/trainval/, and zrun sets ZRUN_DATA). So the current path cannot pass
the registered pre-flight even after one is written. This is the same fact as Z1.

T3 (suggested sentence for A42.10, validity item 3). My simulation reproduces familywise error at or below 0.0125 for
the conditional nulls (these five policies). Under a method-level null with between-policy SD 0.5 pooled seed SD
(non-centred), the rate with p* was 0.0245, and 0.17 with p_main alone. The hierarchical co-condition halves the
excess but does not remove it. A42.19 and A42.21 already limit every claim to these policies; one sentence saying the
0.0125 control is conditional on the trained policies would make that explicit.

## 6. Status of every gap

| Gap | Due | Status |
|---|---|---|
| CG1 | commit | Mostly closed. Open: B8, plus B3 and B4, which contradict A42.6 and A42.3. |
| CG2 | commit | Closed (re-derived). B9(b) is a disclosure. |
| CG3 | commit | Closed for the mechanics. B3 is open. |
| CG4 | commit | Closed. Add a MismatchStop-to-FAILED.json test, and T1. |
| CG5 | commit | Open: B5(a) and B5(b). Procedure and global null verified. |
| CG6 | commit | Open: B6. |
| CG7 | commit | Open: B7. |
| CG8 | commit | Open: B2. Formulas and ladder verified. |
| CG9 | commit | Mostly closed. Open: B6 (V search seeds) and B10. |
| CG10 | commit | Open: B1. |
| CG11 | commit | Closed. |
| CG12 | commit | Closed. Harden per B11. |
| CG13 | commit | Closed. |
| CG14 | commit | Closed. Minor: add a Fable request digest. |
| CG26 | first 8B job | Open: Z1, Z2. |
| CG27 | first 8B job | Open: Z3. |
| CG28 | first 8B job | Not started: Z4. |

Re-verification asked for after B1 to B11 and L1 are fixed. Z1 to Z6 must be closed and verified before the G-S job is
submitted.
