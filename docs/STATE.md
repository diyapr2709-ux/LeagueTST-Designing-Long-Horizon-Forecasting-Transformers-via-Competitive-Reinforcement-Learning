# Build state

Updated by every loop iteration. Newest first.

## 2026-12-11 (records fetched; Tier A built; final-report framing; final_v2 prepared)

* The Mac slept from about 05:40 on 10 Dec to 04:51 on 11 Dec (battery). Zaratan's ssh session expired, and the
  owner reconnected.
* XT and RQ3X are all recorded. Every fetch verdict was PASS; prune-ckpt ran only after PASS.
  * XT long: 2,960 records, 307.6 SU, check PASS (c9b29da1).
  * XT short: 2,072 records over 2 runs, the relaunch included, 60.9 SU, check PASS (8f72c3a9).
  * RQ3X_PT42: short 100 records, 28.9 SU; long 80 records, 62.9 SU.
  * RQ3X_Y16: seed 2022 short 160 and long 128 records; seed 2023 short 160 and long 128.
  * results/external/ledger.jsonl holds 5,788 rows. XT checkpoints (about 1.3 GB) stay on the Mac and are ignored
    in git (7e0f5c41); their sha256 is in the committed records.
  * No RQ3X value has been read.
* Three commits on main at 04:57 to 04:59 were not made by this loop: d41dee33, fd0fc8b8 and 95ec4585, under the
  owner's identity. They committed the RQ3X PT42-short fetch folder while zrun was still writing it, caught one rsync
  temp file and then removed it. The data is intact: every verified file is on disk and no tracked file differs. The
  owner was asked to stop any auto-commit tool.
* Tier A tables built from real files by `rl4_build_tables.py tier-a` (manifest git 5aecdd01, rule "pairs",
  fingerprints checked; ~/leaguetst_external/tables/v2). Kept: HPO-B pool 434, HPO-B V 58, LCBench 35, PD1 19.
  Refused unopened: NAS-Bench-201, icml-deepar, FCNet, XGBoost. hpob_overlap, ids only: 83 of 86 meta-test pairs
  have a pool table on the same task in another space (43 tasks, 244 pool tables, 37 V tables).
* Owner decisions, 11 Dec:
  * The final report presents RQ1 as a negative result from attempts 1 to 3, with attempt 4 as future work. The
    attempt-4 pipeline is paused.
  * RQ3X stage H stays held out.
  * final_v2 is built for the owner to commit; that commit opens stage T and the one-time test run.
* final_v2 was built in a worktree, uncommitted: prereg/final_v2.json, sha256 c1433dc0. The blocking-2 fallback had
  already passed (80eaf182), and owner_test_run.sh was already re-pointed (e00c4167). The amendment draft is in
  ~/leaguetst_sessions/work/final_v2_amendment_draft.md. The verifier is checking it.
* report.py now renders RQ3C's registered test reading, with its sentences gated on new markers
  results/verify/RQ3C/test_verified and critic_accept_test. This is on a branch at e6d0e338, waiting on the critic.

## 2026-12-10, overnight (A42 and A43 registered; RQ3X and XT records arriving)

* A42 (RQ1 fourth attempt) and A43 (RQ1-T) committed at aa6097b2, step (1) of A42's two-step rule. The critic's
  Addenda 3 to 5 were applied word for word: the A42.10 scope, the filter warm-up, the rival draw before update 21,
  BundleGuard at the training venue, CG29, CG30, the [COMPUTE] fills, the F2 disclosure, and the 8 Dec teacher-batch
  disclosure. The verdict is verbatim in docs/verdicts/A42_A43.md; the checklist and change logs are in
  docs/A42_A43_checklist.md.
  * [COMPUTE] values:
    - the template digests (results/attempt4/template_digests.json);
    - the Claude rendering digests per model;
    - Qwen3-8B's licence and config, re-read 10 Dec at the pinned revision, unchanged;
    - c_pick, ETTh1 0.1610 and ILI 0.03392 SU per pick (scripts/rl4_c_pick.py d30784ff; c_pick.json 2d2fb34d);
    - power from results/attempt4/power.json at 886425a1.
  * R, V's table list and the bundle manifest are recorded later, where the text places them.
* Attempt-4 code on main: after verifier round 3 and its confirmation, merged at 4eeeff6f and a576e7ad (1,365 passed,
  8 skipped, 0 failed). The reports are in results/verify/attempt4/.
* Next for attempt 4:
  - CG15 to CG19 (Tier A converters, pool weighting, the Tier C split check, the teacher runner, the freeze hashes),
    from the unmerged 8 Dec builder branch, are being built by the integrator. Then comes the verifier.
  - Then the TPE teacher episodes run on CPU between the two commits (they give R).
  - The G-S smoke needs the owner's Zaratan steps first: weights_sha256.json, the vLLM environment, group quota, the
    beegfs-ctl check, and a push before prepare_checkout.sh.
* Critic Addendum 6 note committed verbatim (0a984122), before any table built from real files. It fixes three
  readings of A42.5:
  - HPO-B held out by (search space, task) pair under v3's own split, with the cross-space task overlap counted and
    disclosed;
  - the sparse pool tables' relabelled and antithetic draws;
  - Tier B surrogate spaces drawn by source.
* CG15 to CG19 (converters, pool weighting, the Tier C split check, the teacher runner, freeze hashes), the bundle
  stage, the critic's C1 and C2 (Addendum 6), and the verifier's F3 to F5 are merged into main (a6fb88f8). Then N1,
  one table code per draw position, merged at 90755f66 (1,391 passed, 8 skipped, 0 failed). The reports are in
  results/verify/attempt4/ (code_verify_cg15_19*.md). The last change, a draw-position tag on every
  pool-derived draw, merged at c6decc52 after a verifier PASS (1,392 passed, 0 failed).
  No table has been built from real files and no teacher episode has run. The tier-a build was deferred while the Mac
  ran on battery. Order: tier-a, then tier-c once XT is fetched, then teachers (--a42-commit aa6097b2), then bundle,
  then the owner commits the bundle manifest.
* RQ3X Y16 2022 short recorded (e850d710). XT short: tasks 12 and 13 timed out and were relaunched once under A40
  Refusals item 3 (Slurm 24485605). A log-tail exposure of a few XT values was disclosed in ISSUES (3c43002a).

## 2026-12-09 (RQ3X and RQ2-LCB code verified; RQ2-LCB run and re-scored; XT and RQ3X submitted; overnight loop)

* Owner decision, 8 Dec evening (503c8ec7): Nexus dropped. The 8B stages run on Zaratan GPUs of any available type
  within the LeagueTST SU cap and the cut ladder; the smoke picks the card for each stage. The owner accepts that the
  8B attempt may be recorded "not run for compute".
* RQ2-LCB (A41): code verifier PASS WITH FIXES, then the fixes and the critic's D1/D2 confirmed PASS (93e52512). A41
  note 1 was committed before any LCBench value (55704965). The alignment check, structure only (c51db232), gives
  branch lw_epoch50 with aligned False. The run was made once at clean commit c51db232 (46176a89). The independent
  verifier re-score PASSES (a6672e08): all 35 tasks and 700 searches re-run, max |diff| 2.1e-14, 0 mismatches. The
  verifier notes that the combination that occurred is not among note 1's four listed combinations.
  * Critic on the report section: REVISE. The precedence settles the case; caption changes C1 to C4 and the
    correction note P1 were required. These were applied with tests (cbc5811c); P1 changes no rule. The confirmation
    pass ACCEPTED. critic_accept names cbc5811c, and docs/REPORT_DRAFT.md was regenerated with the released sentences
    (b7adbc47).
* RQ3X (A40): code verifier PASS WITH FIXES, and the critic's J1 confirmed (9f9ce7b1). A40 note 1, the Jena per-file
  times, was committed before any RQ3X value (d2405696). The families file was drawn once (f726fecc): eight counted
  families plus exchange_fx as a control. All 17 task folders were built (train and validation rows only) and synced
  to Zaratan with hashes checked. Specs committed (2000a1ac).
* Zaratan, from 23:21: the XT arrays (short as Slurm 24484772, plus long) and the six RQ3X arrays (PT42 long and short,
  Y16 at seeds 2022 and 2023 by shape) were submitted on MIG 1g.5gb (code stamps below). Worst cases: XT 857.5 SU,
  RQ3X about 461 SU, within the approvals. An earlier attempt failed with ssh exit 255 after a network drop; no SU was
  spent.
* XT and RQ3X submissions carry different commit stamps because docs commits landed while the submission script
  ran: xt-short 2000a1ac, xt-long a6672e08, RQ3X PT42 and Y16 2022 79cb9c3a, Y16 2023 later. `git diff 2000a1ac
  4b98467a` touches no file under leaguetst/, scripts/, configs/ or results/external/, so the code each job ran is
  identical; every record carries its own hash, as A40 requires.
  All eight arrays were submitted by 23:45 (Y16 2023 short and long: Slurm 24484830 and 24484887).
* Attempt 4: the independent code verifier FAILED the integrator's branch. Findings: B1 to B11 (smoke versus G-S spec,
  cost totals, the untrained base in the league pool, k cut near the budget end, G4's entry point and the 3-policy
  crash, gate seeds, power table, run contract, docs, core seed per policy, arena default k), L1 (the held-out
  fingerprints leak validation ranks), and Z1 to Z6 on the Zaratan 8B path. The integrator is fixing them; A42/A43
  stay uncommitted until the verifier passes.
* Attempt 4, round 2 (10 Dec, just after midnight): the independent code verifier FAILED again, narrowly. The full
  suite passes (1,336 passed, 8 skipped). Fixed: B3 to B7, B9 to B11, Z1, Z5, Z6, and L1 in the code. Partly fixed: B1,
  B2, B8, Z2, Z3, Z4. New: N1 (high: the L1 guard refuses derived copies of pool tables), N6 and N7 (gates), and N16
  (the critic's resume test). The integrator is fixing them; round 3 rechecks only those items.
* Critic Addendum 3 on two pre-commit sentences of A42, the A42.10 familywise scope and the A42.6 filter warm-up:
  REVISE, which becomes ACCEPT once its wording is applied verbatim. The wording is applied in the registration text,
  which is not yet committed.
  A42's commit also waits for every [COMPUTE] mark.
* Attempt 4, round 3: PASS WITH FIXES at c988503a. The integrator then fixed B1 (smoke failures recorded), Z3 (league
  snapshot hashes and retention), the derived-provenance hole in BundleGuard, CG29 (the bundle's guard record) and the
  HPO-B-only metric allowance. The confirmation pass at 84bf35c6 was PASS WITH FIXES (1,362 passed, 8 skipped, 0
  failed); its one required fix, F1 (fetch_checkpoints must not delete a newly saved snapshot), is due before league
  training. Merged into main (4eeeff6f), with the four verifier reports committed (44085704). Still code only: A42 and
  A43 are not registered yet.
* Critic Addendum 4 (N15 rival draw, N17 BundleGuard text, CG29): REVISE, which becomes ACCEPT once its seven edits are
  applied verbatim. They are applied in the registration text. The [COMPUTE] values are being produced; the critic
  checks them before the commit.

## 2026-12-08, afternoon (attempt-4 registration accepted; RQ1 training data built; engineering smoke)

* Owner decisions for attempt 4 committed (cfeac514): Nexus sponsor approval in ISSUES (no cap beyond 4 GPUs at
  once), rule-10 venue lines in CLAUDE.md, the rule-5 reading for attempt-4 result files, the critic's dates (G-RL by
  2027-01-10, kill 2027-02-26; not aimed at ICML 2027), first public push 2026-10-29.
* A42 (RQ1 fourth attempt) and A43 (RQ1-T) drafted, critic REVISE with E1 to E23, then ACCEPT on both once E1 to E23
  and two small changes were applied (code-gap labels CG1 to CG25; the two-step commit rule moved into A42). Not
  committed yet: the commit waits for the code gaps due before commit (CG1 to CG14, each with its test) and the
  [COMPUTE] values. Text in ~/leaguetst_sessions/work/registration_RQ1_attempt4_final.md.
* RQ1 training data v1 (outside the repo, ~/leaguetst_external/tables/v1/): 253 Tier A tables kept (HPO-B 199, LCBench
  35, PD1 19; validation or cross-validation metrics only; FCNet and XGBoost refused for unstated splits, NAS-Bench-201
  and icml-deepar for test metrics; every HPO-B table on a task the HPO-B meta-test holds is refused, 484 tables),
  a train / meta-validation split by family, a 3,150-entry Tier B surrogate recipe, all regenerating exactly. The
  2,000 TPE teacher episodes were generated before A42's commit, so they are set aside unused and will be regenerated
  between A42's two commits as A42 requires (ISSUES).
* LCBench was read briefly before A41's commit; the exact list is disclosed in ISSUES under A41's item 4.
* Engineering, disclosed by A42.18 item 20: a Qwen2.5-1.5B smoke of the attempt-4 trainer on the Mac GPU (MPS, Hugging
  Face generation, synthetic timing tables, no table of any tier): one update at 4 tables x 4 searches took about 2.3
  hours at about 12 decode tokens per second, which is why A42 requires vLLM on Nexus; logs in
  ~/leaguetst_artifacts/engineering_2026-12-08/.
* RQ3X and RQ2-LCB code (A40, A41) and the attempt-4 integration are being written in worktrees; each gets an
  independent code verifier before any registered run. Usage limits paused the agents several times today.

## 2026-12-08 (pilot PASS, scratch cleanup, RQ3X and RQ2-LCB registered; owner's session)

* External-table pilot (Slurm 24461447, 3 MIG tasks, code 4f88ef56): zrun fetch verification PASS (222 records, 444
  checkpoint hashes match, one git hash, data and SU checks) and the pipeline's registered check PASS. 11.95 SU used of
  the 57.75 SU worst case. Only pass/fail and cost were read; no table value, since RQ3X was not registered. Outputs
  kept on the Mac (~/leaguetst_artifacts/zaratan_runs_2026-12-08/) and deleted on Zaratan.
* Zaratan scratch, at the owner's request: both user folders cleared except leaguetst's env, data, external, hf and
  logs; the msml612 folder's ocmdp-a6 (OC-MDP checkouts and patches, created 7 Dec) was copied to
  ~/ocmdp_zaratan_backup_2026-12-08/ before deletion.
* Owner decisions on hard rules 1, 5 and 6 (8 Dec), recorded in PLAN before the amendments that use them.
* A40 (RQ3X) and A41 (RQ2-LCB) registered before any code or value: drafted, critic REVISE with verbatim replacement
  texts, re-review ACCEPT on both with edits E1 to E6 applied word for word (docs/verdicts/RQ3X_RQ2LCB.md);
  configs/rq3x.json and configs/rq2lcb.json committed with them. No RQ3X or RQ2-LCB code exists yet; the full external
  set (XT) is not submitted until A40's pipeline requirements, families file and code verifier are committed.
* LCBench: no LCBench value has been read; the attempt-4 data extractor was told to defer LCBench until A41 is
  committed (it now is).
* Engineering: attempt-4 integration of the RL core and the LLM layer is under test; a Qwen2.5-1.5B smoke of the
  trainer runs on the Mac GPU (MPS) for speed and parse-rate measurements only; the attempt-4 registration (A42, A43)
  is being drafted.

## 2026-12-07 to 08 (Zaratan cleanup, pilot submission, attempt-4 code; owner's session, then overnight loop)

* RQ2/RQ3 thread closed on main: c0beeb19 (critic-accepted sections) and 616bf639 (results/verify/RQ23/critic_accept,
  naming c0beeb19; the A37, A38 and A39 sentences are released in docs/REPORT_DRAFT.md).
* External pipeline branch worktree-agent-a462f420253b6a515: verifier fixes 9475bffb, pilot spec 4f88ef56 (owner's
  commits). Not yet merged into main.
* Zaratan: the msai635 group quota is shared by the class and went over its hard limit on 7 Dec from other users'
  writes, so the first pilot submission failed while shipping code ("Disk quota exceeded"). At the owner's request the
  owner's own scratch was cleaned, every deleted file having a sha256-verified copy on the Mac
  (~/leaguetst_artifacts/zaratan_runs_2026-12-05/, ~/ocmdp_zaratan_backup_2026-12-05/): old run folders, the IS1 adapter
  hard links, old code unpacks and the OCMDP folder. Group usage fell from 94.0 to about 67 GiB (hard 93.13), but BeeGFS
  kept refusing writes after the delete (its over-quota list refreshes on a timer, as on 3 Dec); a watcher resubmits the
  pilot once a test write succeeds. Pilot outputs are checked for pass criteria and measured SU only; no external table
  value is read before RQ3X is registered. The schavan1 ACLs from IS1 were not removed (owner's call).
* zrun: cancelled array ranges no longer count as pending worst case (~/leaguetst_zaratan/verify_log.md).
* Attempt-4 code: developer B's LLM layer is complete in worktree agent-a6c3acc2303638036 (leaguetst/rl4/llm,
  leaguetst/rl4/claude, scripts/rl4_launch; full suite 655 passed, 5 skipped; nothing committed). Developer A's RL core
  (leaguetst/rl4 in worktree agent-a515cb5105355ee80) is finishing against the interface B needs, plus a CPU
  signal-check script comparing the new reward setup with E4b's on the same tables. Both get an independent verifier on
  a merged scratch copy before any commit.
* Registrations for RQ3X (instance-norm twins across external families, with the owner-approved later-segment check)
  and RQ2-LCB (E5's matched-set design on LCBench) are being drafted outside the repo; they go to the critic before the
  owner commits them, and before any external table value is read.

## 2026-12-05, later (code verifier for A24 addendum 4 and A37 to A39, rethink, web lit-scouts, Zaratan state; owner's session)

* The session that wrote the entry below stopped at 01:06 ET when VS Code restarted; its unfinished pieces (table
  pipeline builder, rethink agent, full test run) were restarted from their original briefs in a new session.
* Independent code verifier for the four registrations (results/verify/RQ23_code/verify_rq23_code.md, verbatim; its own
  re-implementation on synthetic fixtures, no real-data value computed): A38 PASS, A39 PASS, A24 addendum 4 PASS WITH
  FIXES, A37 PASS WITH FIXES. Its three blocking fixes are applied: (1) report.py's E5 caption switches to the random-pair
  clause only when a readability file reproduced E5, not when every file was refused; (2) the readability verifier line
  keys on results/verify/E5_readability/readability_verified, not on README.md; (3) A37's half outputs record the table
  item and the checked git hash (whole-table output unchanged byte for byte). A test covers (1) and (2), and the A37 main
  test covers (3). Its non-blocking notes (A37 and A38 sentences shown before their verifier marker, A38 tie rule, A39's
  Welch interval on the best-epoch value, A39's exact-zero variance guard) go to the critic. Before the single A37 run,
  run once on the committed files: LEAGUETST_REAL_FILES=1 .venv/bin/python -m pytest tests/test_anova_halves.py -k committed.
* Full suite before these fixes: 620 passed, 8 skipped. The four affected test files after them: 60 passed, 4 skipped
  (the real-file A37 tests). docs/REPORT_DRAFT.md regenerates unchanged.
* Web lit-scouts, every source opened this session: docs/web_research_RQ1_2026-12-05.md (RQ1 plan against learned and
  LLM optimizers, GRPO variants, contamination, evaluation standards) and docs/web_research_RQ23_2026-12-05.md (external
  tables for RQ2 and RQ3). An independent rethink of the RQ1 to RQ3 plan was written outside the repo, since its figures
  are planning estimates (rule 5). Their recommendations are not adopted yet; they go to the critic and the owner.
* Zaratan, checked live on 5 Dec: msml612-class has no SU left; msai635-class is shared by the class; zrun still
  reserves 640 SU for RQ3C jobs 24405580 and 24405708, which Slurm cancelled on 3 Dec before they started; group storage
  zt-msai635 cannot hold Qwen3-8B weights. Owner decision (5 Dec): run the external-table cost pilot on Zaratan (capped at
  75 SU) once its code is verified and committed, then the full external-table set if the pilot passes its pre-written
  checks; the 8B arm does not run on Zaratan. No job submitted yet.
* Cleanup at the owner's request: old local scratch folders and nine clean agent worktrees (every commit on a branch)
  removed; earlier drafts of the A24 addendum 4 and A37 to A39 code archived outside the repo first.
* Owner committed c03247ee (merged as 4c960269, origin/main carrying Soumitra's deck-figure commit 57413870). The four
  registered analyses then ran once each at 4c960269 with leaguetst/ and scripts/ clean: A24 addendum 4 (four
  results/e5/*_readability*.json, every file reproduced E5), A37 (four results/anova/*_in_*.json; the registered
  byte-for-byte check of the committed whole-table files passed first), A38 (results/temporal/ETTh1_T336_splithalf.json),
  A39 (results/optimism/selection_seeds.json). Every file carries git_hash 4c960269. A first launch of A24 addendum 4
  and A37 under zsh passed its arguments unsplit and wrote nothing (argparse refused); the explicit rerun is the
  single run. docs/REPORT_DRAFT.md regenerated by scripts/report.py; the A37 and A38 paragraphs carry "pending
  verifier re-score", A39's sentences are withheld until results/verify/E6/optimism_verified exists.
* Independent verifier re-score (results/verify/RQ23/, verdict.txt first; its own code, nothing under scripts/
  imported): PASS on all four. Provenance clean at 4c960269 (ledger sha256 5761da74...c98c05a, every named input
  identical to HEAD, no output written twice); maximum absolute differences 1.8e-15 (A24 addendum 4, 7715 values),
  9.6e-15 (A37), 1.1e-16 (A38), 8.9e-16 (A39). Markers written (readability_verified, halves_verified,
  splithalf_verified, optimism_verified); docs/REPORT_DRAFT.md regenerated, so the A39 "May write" sentences and the
  verifier labels now print. Critic pass on the four sections in progress; its verdict goes to docs/verdicts/ verbatim.
  Two verifier notes passed to the critic: A39 prints a Welch interval on the best-epoch value where the registration
  says "beside it"; the identical-set note is in the column caption but not the spread-table caption.
* Caveat audit (docs/caveat_audit_2026-12-05.md): 138 caveats inventoried from every record file; 61 addressed (44 only
  as critic items or design text, not code), 46 disclosed with the allowed sentence, 27 open, 3 dropped. The open items
  that fall to code went to the two developers; the RQ3 later-segment study needs a pipeline extension and an RQ3X
  registration before the owner's test run; the housekeeping items are listed for the owner.
* zrun fix (~/leaguetst_zaratan/zrun, verify_log.md): a cancelled array range no longer counts as pending worst case;
  LeagueTST committed SU is 897.66, left 3102.34.
* Critic on the four new report sections (docs/verdicts/RQ23_sections.md, verbatim): first REVISE (five blocking caption
  and gating items), all applied in scripts/report.py with tests; re-review ACCEPT of the working tree on ed8a219b. The
  registered sentences of A37, A38 and A39 print only when the verifier marker and results/verify/RQ23/critic_accept both
  exist; the owner writes that marker after committing the accepted state, then regenerates the draft and commits both.
  The near-tie definition clause (difference-SD factors from the ledger's E1 seed counts) is in the spread caption, as
  the critic allowed it. Optional wording "(best in epochs 1 to 30)" in the A39 sentence not taken, to keep the accepted
  text exact.
* External pipeline: verifier PASS WITH FIXES (results/verify/external_pipeline/), fixes committed on its branch
  (9475bffb). Pilot task folders built on the Mac for pems08_long, jena_roof_weekly_short and electricity_daily_short
  (content-check maxima well under the 0.98 refusal line, no missing cells; train and validation rows only), copied to
  Zaratan read-only and checked by sha256; spec results/external/specs/XT_PILOT_s2021.json planned on the branch (3 MIG
  tasks, 74 configs each, worst case 57.8 SU against the 75 SU cap); zrun dry run passed. Submission follows the spec
  commit.
* Critic on the fourth-attempt plan (docs/verdicts/RQ1_attempt4_plan.md, verbatim): REVISE, 14 must-fix items before
  registration; plan verifier's report at results/verify/RQ1_plan/. Owner decisions, 5 Dec, in reply: RQ1 keeps "with
  a league" (a league-trained arm with 5 policies is added beside the plain GRPO arm, against the critic's cost advice);
  UMIACS Nexus approved as the Qwen3-8B venue (Zaratan for MIG picks and tables only); the RQ3 external study may score
  checkpoints on later segments of external datasets, registered first, never seen by RL; Claude $200 split per the
  critic (pilot 35, teacher 90, comparator 45, Fable 5.2 at most 45 from unspent teacher money as an anonymised
  descriptive reference only, reserve 25). Code for the RL core (leaguetst/rl4/) and the LLM layer (leaguetst/rl4/llm,
  leaguetst/rl4/claude) is being written against the critic's list in two worktrees; nothing is registered or run.

## 2026-12-05 (E6 critic, A24 addendum 4 and A37 to A39 code, RQ1 fourth-attempt preparation; owner's session)

* E6's first critic review (docs/verdicts/E6.md, verbatim): REVISE, five blocking items, all in the E6 section of
  scripts/report.py and applied: the E6 table lists E6 arms only (RQ3C's arms stay in their own section, never beside
  table_best); heading and column say validation only and best-epoch; GPU runs per card and validation windows per
  row, computed from the ledger; the critic's caption verbatim (selection on these windows, ILI not evidence under
  A23, cross-device, what E6 cannot show); the verifier line appears once results/verify/E6/ exists. Dated note added
  under PLAN's E6 item (critic item 8).
* E6 verifier (results/verify/E6/, verdict.txt first): FAIL at f8dba46f on one disclosure defect (D1: A7's
  random-search-winner arm absent with no record that it was dropped), closed by the uncommitted PLAN note and the
  regenerated caption; PASS on the working tree (provenance clean, every report cell and every checkpoint re-scored
  independently on validation windows within 1e-6). Critic re-review requested.
* Correction (E6 verifier point 5): the 23 Nov K5 line saying every job runs on A10G does not hold for E6, whose runs
  are split between A10 and A10G per the ledger (now printed per row in the E6 table). The original line is left as
  written.
* Code for A24 addendum 4 (scripts/e5_readability.py), A37 (scripts/anova.py --instance-norm), A38
  (scripts/split_half.py) and A39 (scripts/selection_optimism.py), with synthetic-fixture tests, written by a
  developer agent in its own worktree and integrated here; report.py gains their sections, empty until the files
  exist. No analysis run yet: each runs once after the owner's commit, so its records stamp a clean hash.
* RQ1 fourth attempt, preparation only (no registration, no run): owner's direction to train the architect on many
  tables with ETTh1 and ILI fully held out, stronger GRPO and larger Qwen bases, and Claude models. Public datasets
  fetched outside the repo to ~/leaguetst_external/ under a test-leak firewall (ETTh1, ETTm1 and every influenza and
  COVID series denied; ETTh2 and ETTm2 cut before 2017-10-24 and ablation-only); its README records the rules. Scout
  reports and the RL design are in the session scratchpad; a table-building pipeline is being written in a worktree.
  Claude API budget: $200 overall (owner, 5 Dec). Nothing is registered or run until the owner approves the SU.

## 2026-12-03 (web lit-scouts, judge, A24 addendum 4 and A37 to A39; owner's session)

* Recorded before any test row: published ablations on the public ETTh1 test split favour instance normalisation for
  PatchTST/42 (Nie et al., arXiv 2211.14730, Table 11, https://arxiv.org/abs/2211.14730), the opposite of this project's
  validation direction; the report carries it without numbers in the RQ3C caption (94dcf0c2) and the E8 section.
  Literature context only, not a prediction of the A23 or RQ3C test readings.
* Two web-enabled lit-scout agents (docs/web_research_RQ2_2026-12-03.md, 32 sources; docs/web_research_RQ3_2026-12-03.md,
  35 sources) and an independent judge chose the next steps. No new GPU run: a rolling-origin re-validation would put the
  four ETTh1 cells on a new period (forbidden before the test by docs/verdicts/RQ3C.md), a same-device table_best run would
  reopen RQ3C's registration after its validation values were seen, and an ILI factorial rests on an unreliable benchmark.
  Any factorial between PatchTST/42's neighbour and table_best, even on E1 lookups, is the forbidden split in disguise.
* Registered before any code or value (9bb611f2): A24 addendum 4 (E5 readability), A37 (E8 within each instance_norm
  half), A38 (split-half stability of the ETTh1 table), A39 (seed-level selection optimism). Two developer agents are
  writing the code in their own worktrees with synthetic tests; the real runs follow the merges.
* Report wording from the judge, every citation in a lit-scout record: E5 caption (interval scope, range-restriction
  context with the count computed, top-2 regret not read as skill until its baseline exists, the Gao scope sentence,
  "post hoc margin" on the E4-era qwen_prompted rows); E8 (normalisation named, lookback and recipe scope computed from
  the ledger, global and dataset-dependent importance, the published-direction paragraph); A36 (block-length clause).
  Critic passes on the changed captions follow the runs.

## 2026-12-03 (RQ3C recorded; owner's session)

* Correction (critic docs/verdicts/RQ3C.md item 1): the entry below says the A100 job was cancelled at 17:10 ET; Slurm
  24405708 ended at 17:04:25 ET, five seconds before addendum 3 was committed (17:04:30), before the MIG job was
  submitted (17:08:13) and before any RQ3C record existed (17:23:09). The original line is left as written.
* Critic on the RQ3C record and the report's validation section: REVISE. The record is sound (dating, bridge,
  fallback, final_v1's primaries unchanged by a trial final_v2 build). Fixed in report.py: the paired seed count
  and per-seed range are removed (a test in all but name, on the windows where the hypothesis was formed),
  table_best is no longer set beside the RQ3C arms (it would decide outcomes (a) against (b) before the test),
  the caption states the selection the RevIN-off arm does carry, per-arm SDs added, the seed-spread header
  relabelled. Pre-test items (A35 addendum 4 on the outcome gap, scripts/rq3c_test.py, ratio_test.py's extra-pair
  output, owner_test_run.sh) follow. Verdict verbatim in docs/verdicts/RQ3C.md.
* Pre-test items of the RQ3C critic (A35 addendum 4, dated): the outcome gap closed and the interval fixed;
  scripts/rq3c_test.py with synthetic tests (horizons and seeds fixed, branch printed mechanically, reads only
  committed saved runs); ratio_test.py's extra pair carries no threshold flag; owner_test_run.sh points at
  final_v2 with a guard against any second test read; digests appended to docs/rq3c.sha256. Not applied: the 80-run
  grid check inside rq3c_val_check.py (non-blocking; the recorded output lists all 80 runs and the verifier checked
  the grid), left so the script that produced preflight_val.json stays as it ran. Owner's steps: commit
  prereg/final_v2.json with the dated amendment withdrawing final_v1 (scripts/build_prereg_spec.py --id final_v2
  --items E6,RQ3C --winner-arm table_best, then scripts/prereg.py), and register Phase 0's 5% rule or leave its
  primary claims unquoted.
* RQ3C critic: REVISE twice, then ACCEPT on 94dcf0c2 (docs/verdicts/RQ3C.md). Added at its request: the dated Phase 0
  timing note (A35 addendum 4, note) and two caption sentences (the normalisation named precisely; the published
  opposite direction on the public ETTh1 test split, Nie et al. arXiv 2211.14730 Table 11, no numbers). Owner's steps
  before the test: commit prereg/final_v2.json (build_prereg_spec.py --id final_v2 --items E6,RQ3C --winner-arm
  table_best, then prereg.py) with the dated amendment withdrawing final_v1; register Phase 0's 5% rule in or before
  that commit or leave its primary claims unquoted.
* zaratan_job.json records dirty_worktree_not_shipped true for the MIG submit (17:08:13 ET). zrun stores only that a
  tracked file was modified, not which; the only uncommitted tracked change seen in this checkout between 17:04 and
  18:40 ET was the docs/ISSUES.md row of unknown authorship (later carried into 52072ad7). zrun ships committed HEAD
  only, and every record carries the clean hash 40a6d054.

* RQ3C job arch-20261203-170450-rq3c-etth1-mig (Slurm 24405724): 8 of 8 tasks COMPLETED 0:0 on MIG 1g.5gb slices,
  1 h 13 to 1 h 18 each against the 1 h 40 limit, 70.7 SU (worst case 93.3); watched by the monitor agent (14 polls, no
  alert). zrun fetch verdict PASS on all seven checks; zrun place put 80 records, 80 checkpoints and 80 per-window files
  under results/runs/RQ3C (0 failed); 80 ledger rows appended (0 clashes, E6's training dict, git 40a6d054) at e99c797d.
* Report: new section "RQ3C (A35)", validation only, computed by report.py from the ledger (the backend offset against
  E6's PatchTST/42 and the RevIN-off arm against the same-device bridge, per horizon and on the four-horizon endpoint).
  Values are in the report, not here. The registered reading stays the test (A35 addendum 1).
* A35 addendum 1 fallback check (every RQ3C checkpoint re-scores its validation MSE within 1e-6 through the eval_test
  preflight's NumPy path, else final_v2 is not built): scripts/rq3c_val_check.py written and committed (3e602c13) before
  it ran. Result: 80 of 80 within 1e-6, worst gap 5.4e-08, PASS (results/verify/RQ3C/preflight_val.json), so RQ3C
  may enter final_v2 under A35 addendum 1. The file's git_hash reads 1c3220af because the script stamps HEAD when it
  writes, 15 min after it started at 3e602c13; scripts/rq3c_val_check.py and leaguetst/ are unchanged between the two.
* Verifier on the RQ3C record and the report's validation section: PASS, no defect (results/verify/RQ3C/
  record_verifier.md; independent torch re-score within 1.7e-8). Gates and critic pending.

## 2026-12-03 (deep-reasoning analyses, A24 addendum 3, A36; owner's session)

* Owner's scope for the rest of the session: RQ2 and RQ3 only; the RQ3C job (Slurm 24405724) running on the MIG slices,
  watched by a monitor agent (polls every 5 min, fetches at the end, places nothing).
* Two read-only deep-reasoning agents wrote docs/reasoning_RQ2_2026-12-03.md and docs/reasoning_RQ3_2026-12-03.md
  (not registrations; numbers from named files). Findings carried into the pipeline: the referee was never used inside
  the league (GRPO's reward is the full table lookup; only E3's referee replay arm used it), now stated in the report's
  E5 caption; A24's secondary metric top-2 regret was in every E5 file and not rendered, now a report column (verifier
  PASS, results/verify/E5_e4b/); the A10/A10G split of E6's PatchTST/42 arm cannot matter at the effect sizes seen
  (same-config same-seed runs reproduce across cards within 0.006 against a 0.087 gap; reasoning_RQ3 section 3,
  arithmetic on ledger rows, not a registered result); no single ILI arm could decompose that table's three-field
  difference, so no further GPU run is proposed for RQ2 or RQ3.
* A24 addendum 3 registered (79b205c6) before any value: the referee against epoch-k ranking on the same proposal sets;
  scripts/e5_epochk.py is being written by a developer agent in its own worktree with synthetic-fixture tests; the real
  run follows the merge of that code. Merged (c4cae6ed; 9 new tests, 14 with the two neighbouring files) and run once
  (7755b9cf): four files
  results/e5/<setting>_epochk_<e4|e4b>.json; the e4 tag covers every run file under results/search today, so it
  includes K4F's qwen_re (k 5 on ETTh1, 4 on ILI). Report section "A24 addendum 3". Verifier and critic requested.
* A24 addendum 3 reviewed: verifier PASS (results/verify/E5_epochk/, all four files exact from independent code);
  critic REVISE on the caption only (seven items: verifier citation, the qwen_re rows labelled and the e4 family
  sizes computed, what the referee uses that epoch-k lacks with the fidelity numbers, the one 'no' row read as not
  shown, identical proposal sets disclosed, the margin rationale not re-derived, the relation to E5), all applied
  in report.py with every number computed from the files; verdict verbatim in docs/verdicts/E5_epochk.md. The
  critic found that ILI norelabel2 search seeds 5 and 6 proposed the identical set (also in E5's e4b file, undetected
  at its ACCEPT); report.py now detects identical per-run values and discloses them in both captions.
  Re-review: REVISE on two caption sentences (an ILI value pooled into an ETTh1 range; a typed "for most arms" that was
  false on ILI), both now computed from the files; final ACCEPT on 348be975 (docs/verdicts/E5_epochk.md). A24 addendum
  3 closed. Full suite on HEAD after the merges: 551 passed, 4 skipped.
* A36 registered (f1742fca) and run once (8b9d45ac): window-block bootstrap of E8's shares on ETTh1 T=336 (2,368
  seed-2021 per-window files checked against the ledger, block L + T = 672 of 2,545 windows shared by every config,
  4,000 resamples, seed 0; the 1e-9 agreement of the unresampled shares with results/anova/ETTh1_T336.json is an
  implementation check of the reimplemented formulas, not evidence for the interval). Intervals in the report under E8;
  values in results/anova/ETTh1_T336_blockboot.json. Critic REVISE on wording (block count four, caption, pending
  verifier), applied; critic final ACCEPT; verifier PASS (results/verify/E8/rescore_a36.py, all 12 interval numbers within
  1.2e-14; the marker blockboot_verified written by the verifier itself); verdicts verbatim in docs/verdicts/A36.md.
  A36 closed; E8 stays descriptive (one seed).

## 2026-12-03 (E8 verified and revised; RQ3C on the MIG slices; owner's session)

* RQ3C submitted on the MIG slices after A35 addendum 3: zrun job arch-20261203-17-rq3c-etth1-mig (Slurm 24405724, 8 tasks
  of one horizon and one five-seed block, 01:40:00 limit, worst case 93.3 SU, code 40a6d054); exact name in the zrun
  registry. No RQ3C value read at this commit.
* E8: verifier re-score PASS, all three anova files reproduced exactly (results/verify/E8/). Critic REVISE (seven items,
  docs/verdicts/E8.md): the report's E8 section now carries the grid, seed, horizon, cap and validation scope, labels the
  one-seed interaction column as interaction plus seed noise, prints the instance_norm main effect with its direction and
  the runs-at-cap shares by instance_norm over the rows E8 used, uses "two-way ANOVA sum-of-squares shares", and carries
  the critic's item 7 sentence; a new report section renders A23 item 1 (item REVIN, 20 twin pairs at 30 and 100 epochs).
  Correction to the 23 Nov entries below: their "83%", "64% of RevIN-on configs peak at the cap" and "32% of ETTh1 runs"
  were typed from a session's scratch output, not emitted by report.py; the computed values now stand in the report's
  E8 table and the old lines are left as written. Critic re-review and a verifier re-score of the new report numbers
  requested.
* E8 closed: critic ACCEPT on b71d85bf; verifier PASS on the new report numbers (84 quantities) and on the ETTh1
  log-scale file computed afterwards (82.9% against 83.4% raw). E8 ticked in PLAN. Rule-6 status: descriptive,
  verified, no interval; the report uses only the allowed wording in docs/verdicts/E8.md.
* origin/main moved by four commits while this ran (Anirudh's IS1 addendum 1 merge 7cb57ba2; Soumitra's 61499cc6
  restoring run_local.py to the pinned bytes, the same fix as c5638097 here, plus scripts/run_arms.py and
  scripts/ratio_test.py with tests). Merged into local main below without conflict; RQ3C stays registered on
  scripts/rq3_control_run.py. An uncommitted docs/ISSUES.md row about the IS1 pick resubmission (author unknown; the
  other session on this machine says it is not its work) was meant to stay uncommitted; the ISSUES commit 52072ad7
  (zrun accounting row) staged the whole file and carried it in. Its content agrees with the merge (the IS1 preflight fix
  is on origin/main at 7cb57ba2). Left as committed; the owner or its author may amend.
* After the merge: 61499cc6 had renamed the bridge arm to patchtst42_paired in the registered arms file; restored to the
  A35 content (digest check 6 of 6 OK), Soumitra's spec test repointed to patchtst42_bridge, ISSUES row. The
  running job is unaffected (it shipped 40a6d054).

## 2026-12-03 (E5 on the E4b proposals, A24 addendum 2; owner's session)

* RQ2 on the architect's current proposals: A24 addendum 2 committed (62bf1346) before any E4b proposal was scored, then
  scripts/e5_referee.py --extra-root results/e4b/search --only-extra --tag e4b run once per table (1b06d72c):
  results/e5/ETTh1_T336_e4b.json and results/e5/ILI_T24_e4b.json, five E4b methods each (k 5, level 0.99), tables in
  docs/REPORT_DRAFT.md under E5 labelled "e4b arms". The 24 to 27 Nov files are untouched. Values are in the files and
  the report, not here. Verifier re-score and critic requested; the verdict goes to docs/verdicts/E5_e4b.md.
* Critic on 1b06d72c: REVISE, seven blocking items on presentation (the yes/no column read as inferiority, the
  plain-random comparison missing from the table, no family-size, margin or registration disclosure, the handoff's
  1d sentence), all applied in scripts/report.py and docs/HANDOFF_2026-12-01.md; report regenerated; allowed and
  never-write wording in docs/verdicts/E5_e4b.md (verbatim). Re-review requested; verifier re-score pending.
* Verifier re-score of both E5 files: PASS, every field bit for bit from an independent implementation
  (results/verify/E5_e4b/); two disclosures added to the report caption (training-set proposals dropped before
  scoring; ETTh1's tau_true is mostly the seed-2021 value). Critic re-review of 8d1a2ce6: REVISE on one typed
  number, now computed from the files (604a4e87); final re-review requested.
* Critic final re-review of f9869050: ACCEPT (verbatim in docs/verdicts/E5_e4b.md). E5 on the E4b proposals is
  recorded; the report's RQ2 prose must use the verdict's allowed wording and, on ETTh1, say "against the table's
  recorded value (one seed for most configs)" rather than "against the multi-seed mean".

## 2026-12-03 (RQ3 control arm, Amendment A35; owner's session)

* main fast-forwarded to 5e97caa1 (Soumitra: docs/RQ3_test_plan_2026-12-03.md, configs/rq3_control_etth1.json, a
  run_local.py --arms-file option). That commit changed scripts/run_local.py, a file pinned by docs/e4b.sha256 and
  docs/is1.sha256, so tests/test_is1.py::test_no_pinned_file_changed failed on main and gate G1 with it (full suite,
  before any IS1 pick ran). Fixed here: run_local.py restored to the pinned content (74018b60, digest 024bcd2a), the arm
  functions moved to scripts/rq3_control_run.py with Soumitra's tests; the IS1 and E4b pins are unchanged. ISSUES row.
* A35 registered before any RQ3C run: Phase 1 of the RQ3 plan on Zaratan H100 (owner's choice), item RQ3C, bridge at
  10 seeds so the registered reading is same-device, one process per horizon, reading rule and offset reporting fixed,
  digests in docs/rq3c.sha256. The report's E6 arms table now also lists RQ3C arms with their item and GPU
  (scripts/report.py), and build_prereg_spec.py takes --items for final_v2. Nothing trained at this commit.
* Device change (A35 addendum 2, owner's choice 16:57 ET): the H100 job below never started (PENDING on priority for
  46 min, start estimate 21:00 to 17:40); cancelled with zrun, no task ran, no record written. Resubmitted with
  --gpu a100 (worst case 160 SU); job name and Slurm id in the next entry.
* A100 job cancelled at 17:10 ET with no task started (Slurm estimate 6 Dec; A100 and H100 nodes fully allocated, fair
  share exhausted; 25 of 28 MIG slices free). A35 addendum 3: 8 MIG tasks (horizon x seed block), 01:40:00 limit,
  worst case 93.3 SU; driver gains --seeds; digests regenerated. Job id in the next entry.
* RQ3C relaunched on A100: zrun job arch-20261203-170200-rq3c-etth1-a100 (Slurm 24405708), 4 tasks (one horizon
  each), 50 min limit, worst case 160 SU on the arch cap, code 28801445, the registered command with --gpu a100.
  No RQ3C value read at this commit. Owner's scope for the rest of the session: RQ2 and RQ3 only (no IS1 work).
* RQ3C launched after the addendum: zrun job arch-20261203-161054-rq3c-etth1 (Slurm 24405580), 4 H100 tasks (one
  horizon each), 50 min limit, worst case 480 SU on the arch cap, code 682c1905, the registered command verbatim.
  No RQ3C value read at this commit.
* Critic on the A35 registration (c5638097): REVISE, six blocking items, all applied before any run in A35 addendum 1
  (statistic, preflight fallback, outcome wording, offset label, submit and ledger path, final_v2 command); verdict
  verbatim in docs/verdicts/RQ3C_registration.md. Verifier PASS (results/verify/RQ3C/registration_verifier.md).
  Disclosure found by the critic: E6's ETTh1 PatchTST/42 arm ran 25 of 40 runs on NVIDIA A10 and 15 on A10G while
  table_best and its twin ran on A10G only, so the E6 ETTh1 primary comparison is cross-device inside Modal.
* Zaratan: the base env pack deleted this morning for quota is not rebuilt; a cold torch import from env/venv took 143 s
  on the login node, so the one-process driver pays it once per task (about 6 SU on an H100). ISSUES row.

## 2026-12-03 (IS1 approval and merge)

* Owner approves IS1 runs from login-a (approved verbally in the 3 Dec team meeting; written 2026-12-03).

## 2026-12-02, history note (Soumitra's session)

* History note: commit messages from e6ce92f2 on were rewritten to drop co-author trailers (25 of
  Soumitra's commits, 24 to 27 Nov; same practice as the 2026-11-23 note below). Only messages changed:
  all 163 rewritten commits keep the same tree, author, committer, dates and parent structure as the
  originals (checked one by one). The GitHub-signed merge of PR #1 (70461a82) loses its signature.
  Ledger rows, docs and verifier files keep the original hashes. Those still resolve through the tags
  archive/2026-12-02/main, archive/2026-12-02/soumitra-leg2 and archive/2026-12-02/anirudh-ablations,
  and docs/history_rewrite_2026-12-02.tsv maps every old hash to its new one. The ledger is untouched.
* To keep it from recurring: .claude/settings.json (checked in) turns off Claude Code's commit and PR
  attribution for every session in this repo, and .githooks/commit-msg strips any AI co-author line
  from a commit message. Each clone enables the hook once with: git config core.hooksPath .githooks

## 2026-12-02 (T1-4, branch soumitra-ab7-breakeven from main 24e4575a, Soumitra's session)

* AB7 part 2, break-even accounting (T1-4 of docs/HANDOFF_2026-12-01.md; descriptive, post hoc, no claim under rule
  6). Dated note 5a796ec0 (fixes only what Part 2 left open; written after the four E4b rows against random search and
  the source epochs were read, before any Delta*), code 38a11070, output a4dd930f; critic REVISE item 1 applied to the
  summary only (fcde93af, ec165040) and re-run at ec165040: results/ablations/AB7-breakeven.json differs from a4dd930f's
  only in provenance (git_hash, script_sha256); summary results/ablations/AB7-breakeven.md. Verifier: independent
  re-score PASS (results/verify/AB7/part2/README.md: 909 values, largest difference 7.1e-15, every replayed trace equal
  to E3's random runs). Critic: REVISE, then ACCEPT on ce66be6c (both verbatim in docs/verdicts/AB7_part2.md).
* Registered sentences (results/ablations/AB7-breakeven.json, tables.*.arms.*.sentence.text), verbatim: ETTh1
  league_e4, ILI league2 and ILI league_e4: "below the in-table break-even at every K (different endpoints,
  descriptive)"; ETTh1 league2: "reaches the in-table break-even at K = 1, 10, 100 (different endpoints, descriptive)".
  Caveats that go beside them (critic, docs/verdicts/AB7_part2.md, blocking item 2, verbatim):
  (A) "Descriptive and post hoc; no claim under rule 6. Delta* is random search's in-table regret change on the E3
  harness (ILI held out; ETTh1 mostly in-sample); the advantage is an E4b descriptive row on fresh seeds (no test):
  different endpoints, same unit. Across all arms, budgets and K, Delta* lies between -0.164 and +0.172 pooled seed
  SDs, is not monotone in K and is negative in some cells. Random search's in-table regret does not fall from 25 to 50
  full-run equivalents (ETTh1 1.462, 1.530; ILI 1.392, 1.417). The break-even is therefore close to zero, and each
  sentence is decided by the sign of the advantage interval, not by the size of the training cost."
  (B) ETTh1 league2: "'Reaches' means only that the interval's upper end (+0.650) is at or above D(K). The point
  estimate (-0.095) is below D(K) at every K, and the interval includes zero. D(1) is negative (-0.080), so K = 1 is
  reached by any upper end above -0.080, even for an interval lying entirely below zero. This is not evidence that
  league2 beats random search or pays back its training."
  (C) ILI league2: "The 'below' sentence rests on an upper end of -0.040 against D(100) = -0.017, which is negative on
  ILI. The row is descriptive, sign-flip p 0.067."
  (D) SU: "SU are reported by job (handoff R1), not per arm. The per-policy figure is a job average: each job's SU
  divided by all E4b policies trained in it, every arm, including deployment of every policy and the prompted arm's
  searches. Per-arm values differ only by which jobs ran the arm's policies. E4 trained on Modal and has no SU.
  Hardware: hpc."
* Timing (critic item 3): no regret or Delta* value existed before the note commit 5a796ec0 (14:11:54 ET). Before it,
  only a timing replay of random search (no regret computed) and main's own test suite (no break-even test;
  breakeven.py did not exist yet) ran. tests/test_ab7_breakeven.py, whose repository test computes every Delta* in
  memory without printing any, first ran after 5a796ec0, then the full suite (388 passed) before the code commit.
* Builder's choices beyond the note (critic non-blocking 1; verifier notes 3 and 4): the per-arm SU per policy is the
  mean over the arm's policies of their job's SU per policy, not total SU over total policies; "capped" uses a strict
  comparison (no run exhausted the table); E4's league S_g is matched with math.isclose (the values are exactly equal);
  the SU reader does not require a PASS line in the job record (all seven are PASS).
* ETTh1 is scored mostly in-sample (held-out share of incumbents per cell in the JSON, heldout_share). The verifier
  calls ILI league2's "below" fragile (results/verify/AB7/part2/README.md). Never compare arms by Delta*, never read
  Delta*'s seed intervals as tests, and present C3 as an accounting method that comes out near zero on these tables.
* SU come from the cluster job manager's verified records (one per job), read from a folder given on the command line;
  jobs are named by id and the hardware is labelled hpc. Text and files that predate this branch name the cluster and
  its tool; logged in docs/ISSUES.md for the owner.
* Report: the critic's allowed wording and never-write list are in docs/verdicts/AB7_part2.md (for R1). Next: the
  owner pushes soumitra-ab7-breakeven (not main) and merges.

## 2026-12-01 (E4b branch, worktree agent-a9239ab6172aeee2a)

* E4b recorded (docs/verdicts/E4b.md, critic ACCEPT after two REVISE rounds; verifier PASS, results/verify/E4b/). The
  registered analysis ran at a84a4f86 (outputs 8721daf3); gates G1 to G5 PASS. Primary family (8 tests): no win on
  either table; on ILI, TPE's picks were better than version 2's (a rejection on the robustness table). Attribution
  family (6 tests): on ETTh1 the same code without relabelling gave worse picks than version 2 (10 pairs, holds in the
  worst case); nothing else. Framing branch by the pre-committed rule: N-MECH; the filled abstract is in the verdict
  file. Disclosure: the framing rule was final (b402985b, 17:32 ET) after the E4b search records (e62beff9) and after
  zrun had fetched the ILI pick records (on disk from 16:51 ET; no value printed, none read), before the ETTh1 picks
  were fetched and before any PICK_E4B row entered the ledger (0723545c, 17:50 ET). PICK_E4B: critic ACCEPT
  (docs/verdicts/PICK_E4B.md); G2 re-scored 115 rows, and all 58 rows behind the ETTh1 rejection re-scored (worst gap
  3.9e-08). scripts/e4b_report.py now reads a Holm rejection against version 2 as the comparator's (test). AB7 part 1
  verified; part (d) open. Teammate handoff: docs/HANDOFF_2026-12-01.md. Next: the owner's test evaluation and push.
* Gates after the record (scripts/gates.py through results/verify/E4b/gates_wrapper.py, which points G2's re-score at
  the main checkout's data/trainval): E4b ALL GATES PASS (371 tests), PICK_E4B ALL GATES PASS (logs in results/verify/E4b/).

* E4b analysis, first attempt: PICK_E4B fetched (both zrun verdicts PASS) and 748 rows appended (0723545c). analyze
  crashed in the descriptive mechanism() on the asha arm (ASHA charges only partial rungs; zero full lookups) before
  writing any result; no E4b value was read. Fixed by docs/prereg_E4b.md addendum 4 (skip runs without full lookups;
  an arm with none goes under mechanism_not_applicable), with a test on real ASHA runs; scripts/e4b_analysis.py
  sha256 is now 12b8f5fcd3557b00cd73b2866ac9b195c6445b0abda1791d998406e837d3a649 (launch digest kept in docs/e4b.sha256). AB7 part 1 (a) to (c) computed (0fb867ba) and
  re-scored by the verifier: PASS, identical to 2.2e-16; class undetermined on both tables at every endpoint.

* E4b waves 1 and 2 fetched with zrun, all four jobs verified PASS (exit codes, git_hash e7d4e3f4 in every
  record, a100 labels, trainval link, SU), and placed under results/e4b/search/ (35, 35, 25 and 25 files).
  An independent verifier agent re-checked every LeagueTST job on Zaratan read-only: the 12 registered jobs
  are COMPLETED (one registered cancel), registry, sacct, job folders and local copies agree, every non-adapter
  file's SHA-256 matches Zaratan, and nothing is running or queued. All 480 adapter files (kept out of git)
  also match Zaratan's SHA-256.
* E4b completeness, counted from method and seed only (no value read; no interim look): on each target,
  league2, league_e4 and qwen_prompted_v2 have seeds 0 to 19 once each, none2 and norelabel2 seeds 0 to 9 once
  each (80 of 80 runs), with no error, on-policy stop or retry. The last deployment ended 30 Nov 15:28 ET,
  before K-E4b-4's 2 Dec 08:00 ET deadline.
* SU from zrun: rl 745.45 of 1,400, LeagueTST 750.58 of 4,000, nothing committed beyond that.
* Two minor findings logged in docs/ISSUES.md (league_e4 records without env.device; zt-msml612 group on the
  Zaratan files). 356 tests pass, 4 skipped.
* collect: 176 ILI and 198 ETTh1 distinct picks (results/e4b/picks/*_ids_1.txt, committed a91b2fda). PICK_E4B
  reseeds at 4001 and 4002 queued on MIG 1g.5gb slices (N9) from code a91b2fda: rl-20261201-161944-pick-ETTh1
  (Slurm 24375700, 40 tasks, 20 parts x 2 seeds, 1 h 30 min limit, worst case 420 SU) and
  rl-20261201-162618-pick-ILI (24375701, 8 tasks, 45 min, worst case 42 SU); 10 slices run at once (QoS).
* The teammates' handoff and leg plans (docs/HANDOFF_*, docs/LEG*_*, .md and .pdf) were removed on the owner's
  request (d4f2e698); they stay in the git history at e62beff9.
* Next: fetch both pick jobs, append their ledger rows, analyze, verifier and critic, before 2 Dec 14:00 ET.
* Before E4b is unblinded (T0 of docs/novelty_plan_2026-12-01.md): the novelty plan (three web scouts, an independent
  judge that re-opened 57 abstract pages and 6 full texts, then the critic's REVISE applied mechanically, verdict verbatim
  in docs/verdicts/novelty_plan_2026-12-01.md; re-reviewed twice, the critic's last fixes applied verbatim; sha256 6950bdc7fcf85728...) and amendment AB7 in docs/prereg_ablations.md (headroom
  audit and break-even accounting, descriptive and post hoc; file sha256 2de4fc45700565fa...) are committed. At this commit no E4b
  value has been read by anyone: no analyze run, no read of results/e4b/search/ or results/e4b/picks/ values, no PICK_E4B
  ledger row (none appended yet). Plan section 5 fixes the framing branch (WIN, N-MECH, N-PLAIN) from registered outputs
  only; after analyze it changes only by a dated note. docs/HANDOFF_2026-12-01.md (rough) hands the T1 and T2 items to
  Soumitra and Anirudh. The LM-Searcher id mix-up (2611.12791 vs 2509.05657) has a dated correction note.

## 2026-11-30 (E4b branch, worktree agent-a9239ab6172aeee2a)

* E4b launched on Zaratan after the verifier's PASS and the critic's ACCEPT on B8 (code e7d4e3f4). Smoke
  rl-20261130-134316-e4b-smoke (Slurm 24332813) passed K-E4b-1, 6.99 SU; projection about 972 SU, no cut
  (addendum 3). Wave 1 (seeds 0 to 9, every arm): rl-20261130-135124-e4b-w1-ILI (Slurm 24332902) and
  rl-20261130-135218-e4b-w1-ETTh1 (24332903), 5 tasks each, 1 h 45 min limit. Wave 2 (seeds 10 to 19, league2,
  league_e4, qwen_prompted_v2): rl-20261130-135237-e4b-w2-ILI (24332907) and rl-20261130-135239-e4b-w2-ETTh1
  (24332908), 5 tasks each, limit 1 h 05 min (not the 1 h 10 min of addendum 3, so both waves fit zrun's
  commitment under the cap at once). Committed 1,367 of 1,400 SU at submission; picks follow the deployments.
* Second review of 9a98b347: verifier PASS; critic REVISE on B8 only (a cut must reach the registration). Fixed
  before any run (docs/prereg_E4b.md addendum 2): docs/e4b_cuts.json, read by the registry, shrinks a cut arm's
  seeds with the families kept at 8 and 6; collect per target; detectable difference per test; advantage SD logged;
  docs/e4_rerun.sha256 restored to the launch digests with docs/e4_current.sha256 beside it; adapters on node-local
  storage on Zaratan. Next: the Zaratan smoke through zrun.
* Review of 809c84e2: critic REVISE, verifier FAIL. Every item applied before any run (docs/prereg_E4b.md
  addendum 1): registration file docs/e4b_registration.json with fixed families (8 and 6) read by the analysis
  and G4; no interim look before every shard is done or the deadline; norelabel2 arm; no league claim; simulated
  power; worst case per the registered rule, retries from starts.jsonl, K-E4b-2 computed; checked git hashes;
  equal advantage scale for league2 and none2; balanced relabelling; the diagnosis's items are hypotheses with the
  ceiling (no method has beaten random on fresh-seed picks). docs/e4_rerun.sha256 brought up to date with a note in
  docs/prereg_E4.md. Re-review requested; no GPU job launched.
* E4b diagnosis written (docs/E4b_diagnosis.md, generated by scripts/e4b_diagnosis.py into
  results/e4b/diagnosis.json; no GPU, no test row). E4's GRPO learned the source table's fixed instance-norm
  and architecture preferences, which the target ranks low; repeats and the floor reward squeezed the signal;
  rivals in the baseline could not change the expected update; no implementation bug.
* Version 2 written with tests (leaguetst/architect/league2.py, llm2.py, e4b_plans.py; scripts/e4b_run.py,
  e4b_analysis.py; leaguetst/eval/paired.py, leaguetst/search/e4b_endpoint.py; gates G4 and G5 know E4b). A
  tiny random Qwen2 model runs the whole GRPO loop and a deployment on the CPU in tests/test_e4b_llm2.py. E4's
  code is untouched (docs/e4_rerun.sha256 still matches for the architect files).
* E4b registered (docs/prereg_E4b.md, A34 in PLAN) before any run: Zaratan A100 (owner's decision), cap 1.4 kSU,
  estimate in the prereg; E4's league arm re-run on the same hardware; picks of every compared arm retrained under
  PICK_E4B. Pre-run detectable difference in results/e4b/power.json. Waiting for the verifier and critic; no GPU
  job launched.

## 2026-11-29

* Overall verifier (docs/verdicts/verifier_overall_2026-11-28.md): VERDICT PASS,
  nothing blocks the owner's 30 Nov test evaluation (run it on AC power). Its
  session items are being worked: E4's A25 tests, report.py labels, the
  RevIN-twin code, PLAN ticks (K5, E1, E3b, E2, E3 ticked), E3 wording note.
* E4 claims recomputed as registered (note in docs/prereg_E4.md, 29 Nov):
  families of six (A25, A30), the ETTh1-target tests on fresh-seed picks, the
  not-run ILI league-vs-uniform test at p 1, and K7 per claim. Values are in
  docs/claims/E4.json; verifier re-score and critic re-review requested before
  any sentence uses them.
* K4F: ETTh1 batch 3 done (2 new picks, 4 ledger rows, committed 1a9ee9b),
  registered analysis written, verifier re-score running. ILI search on seed 9.
* scripts/revin_twin_test.py: A23's secondary test, from the saved test runs only.
* Test evaluation: the owner runs it herself (asked on 29 Nov; rule 1 stays
  intact) with scripts/owner_test_run.sh, which also does K0 (AES-256 vault,
  her password; the plain full CSVs leave data/). report.py's test section and
  the RevIN-twin test were written before the run. No test row has been read:
  results/test_access.log does not exist yet. LICENSE (MIT) added; the README
  names the team.
* E4 recorded (A25, A30, A26/A29): verifier re-score PASS three times
  (results/verify/E4/report.md), critic REVISE (rule 6 interval; unequal
  spreads) then ACCEPT (docs/verdicts/E4.md). Under the interpretation fixed in
  advance there is no transfer win in either direction and "competitive" is not
  claimed, also in the worst case. ILI to ETTh1: the league's picks beat the
  ILI-ranking portfolio at budgets 25 and 50 (Holm over six, seed-paired
  intervals in docs/REPORT_DRAFT.md) but not warm-started TPE; not a transfer
  win. Wording limits in docs/verdicts/E4.md. Not equal compute (A6, A12).
* K4 fallback done (A33): qwen_re, base Qwen2.5-1.5B as RE's mutation step, 10
  search seeds per table on the Mac (mixed backend: search on MPS). Verifier
  re-score PASS (results/verify/K4F/), critic ACCEPT (docs/verdicts/K4F.md): no
  difference from RE shown at budgets 25, 50 and 100 on either table (no Holm
  rejection; every paired interval over search seeds contains 0). Low power: the
  test detects only large differences, and at budget 25 the shared initial
  population dominates. A negative RQ1 result, not a failed fallback; no
  BLOCKED.md. K4F wall times include the 23:48 to 01:52 hibernation and stay out
  of cost tables.

## 2026-11-28

* E3 claims: family 3 completed (prompted Qwen against TPE added, as
  docs/prereg_E4.md registers), docs/claims/E3.json regenerated with 22
  comparisons and no win (A31). Correction to the 23 Nov entry: TPE's ILI
  AUC "0.91 SD" is in the retired median-SD unit; the pooled-SD value is the
  tpe auc_sd in results/search/E3/ILI_T24/summary.json (critic E3 N3).
  Verifier re-score of all 22 E3 comparisons recorded, PASS
  (results/verify/E3/report.md); critic re-review ACCEPT (docs/verdicts/E3.md).
* scripts/report.py now also renders the recorded comparisons
  (docs/claims/), the pick reseeds and E5; docs/REPORT_DRAFT.md regenerated.
* The owner committed the test preregistration (f0eb4b7, prereg/final_v1.json).
* K4 fallback registered (A33, 8dc9b83; critic REVISE then ACCEPT,
  docs/verdicts/K4F.md) and launched on the Mac GPU: qwen_re, RE with
  Qwen2.5-1.5B-Instruct (pinned revision, run locally, no API) choosing each
  child among the unseen one-field neighbours, search seeds 0 to 9 on both
  tables (results/logs/k4f_*.log). Next: picks.py collect (batch 3), MPS
  reseeds at 4001 and 4002, picks.py analyze (family qwen_re vs re), verifier.
* K4F search: ETTh1 finished 10 seeds (one fallback to RE's mutation, seed 9);
  ILI at 7 of 10. A progress verifier passed the 12 seeds finished by 21:30
  (budget, charges, first 20 charges equal RE's, one-field children, counts).
  A33 addendum 1 (picks.py collect --methods, separate bootstrap streams, the
  paired interval) committed before batch 3; ETTh1 batch 3 started.

## 2026-11-27, evening

* Pick batch 2 complete on the owner's Mac GPU (A32; scripts/run_local.py,
  the Modal worker and recipe, device mps): 21 ILI and 23 ETTh1 incumbents at
  seeds 4001 and 4002, 88 runs, all exit 0 (results/logs/pick_batch2_mps_status.txt),
  appended to the ledger and committed with records, per-window errors and
  checkpoints. Backend bridge (scripts/mps_bridge.py, results/picks/mps_bridge.json):
  20 batch-1 configs per table retrained on MPS; the mean MPS-minus-Modal
  difference is a small fraction of a seed SD on ILI and indistinguishable
  from zero on ETTh1; values in the file.
* K4 fails on both tables (PLAN, dated note under A32): the GRPO incumbents sit
  above prompted Qwen and RE on median fresh-seed MSE. RQ1 is reported as
  negative; the Qwen-in-RE fallback waits on a backend.
* Arena 2 (docs/verdicts/arena2_2026-11-27.md): A31 (K7 fallback in replay.py,
  E3 claims no in-table win; test preregistration on table_best vs PatchTST/42,
  spec built, prereg/final_v1.json left for the owner's review and commit),
  Modal launch held (superseded by the Mac run), Anirudh edits report.py.
  The owner committed the PICK checkpoints herself (b615e356).
* Gates: E4, PICK, AB4, AB4_registration pass all six; E3 REVISE (verifier
  re-score pending); AB6 REVISE on wording in docs/ablations.md (Anirudh).

## 2026-11-27

* Both teammate branches merged into main (60632b8 soumitra-leg2, 60c0d19
  anirudh-ablations). Conflicts only in docs/prereg_ablations.md and
  docs/ISSUES.md (both sides kept, amendments in commit order) and
  scripts/ablations/llm_tests.py (main's copy, the one AB4 on main pins).
  Soumitra's four AB4 arms ran on 26 Nov under his own AB4 (15db163), queue
  run_ab4_queue.sh, all six jobs DONE rc=0 by 18:25 ET; Anirudh's AB5 and
  his independent computation (LLM-rtx.json, verify_rtx/) came with his
  branch. Soumitra's message of 27 Nov names files (docs/REPRODUCE.md, an
  L5 audit) that are on no pushed branch; see ISSUES.
* Amendment AB6 (e140606): the two AB4 texts are one registration for the
  four arms, decided by a two-advocate arena and a judge who read no value
  (docs/verdicts/arena_AB6_2026-11-27.md). llm_registered.py ran once,
  unchanged, on clean main: results/ablations/LLM-registered.json
  (ea0343c). Three independent re-scores agree on every one of 132 fields
  (results/ablations/LLM-registered_comparison.json, compare_registered.py).
  The registered reading: AB-P rejects anon (worse than the reference) and
  the scale trend (larger models worse); repair does not differ. AB-G
  rejects the step trend (more training steps, worse ILI AUC) with the
  registered nesting caveat, and the per-policy dose analysis (ii) does not
  agree in sign, so the report says trained policies differ from the
  untrained model, not dose-response; the KL trend is not rejected. Values
  are in the JSON; none is typed here.
* Soumitra's rtx_tests.py now reads its pinned llm_tests.py from git
  (2aa3f88, judge decision D3), so pytest collects again and gate G1 runs.
  Its re-score ran once (results/ablations/rtx/RTX_tests.json).
* E4 summaries and docs/claims/E4.json regenerated by replay.py
  --summarize-only (b0709b4): three ILI AUC comparisons, no claimed win;
  G4 passes for E4. E5 regenerated for both tables with the GRPO arms
  (c4a7517). Pick analyses regenerated. Pick batch 2 lists collected: 21
  ILI and 23 ETTh1 configs (ca66e0a), not trained; owner's Modal decision
  (diyapr metered $26.64 against the $28 stop line). PICK checkpoints
  downloaded from the diyapr volume for G2 (not yet committed, 478 MB).
* Gates: G1 passes everywhere; E3 and E4 fail only G6 (no verdict file);
  PICK waits on G2 re-score and G6. The G6 `Verdict: ACCEPT` lines for
  AB4.md and AB4_registration.md are the owner's to add (the judge's note
  text is in the arena verdict); the automated session was stopped from
  adding them. Critics for E3, E4, PICK and AB6 requested.
* Area-chair claims audit (docs/verdicts/neurips_claims_2026-11-27.md): no
  sentence yet meets all of rule 6 (no paired block-bootstrap interval);
  three stale numbers in older STATE entries (the E5 values of 24 Nov are
  superseded by results/e5/, ETTh1's best ranks 1,341 on ILI per
  table_stats.json, and the E3 TPE AUC is 1.14 in pooled-SD units).

## 2026-11-26, early morning

* Leg 2 merged into main: soumitra-leg2 by fast-forward, then
  anirudh-ablations (one conflict, docs/prereg_ablations.md, where both
  appended an amendment; AB2 and AB3 kept in date order, text unchanged).
* J3 is not run (A30, commit 7808ea6). Diya's side re-scored the ILI AUC
  league-against-none test with scripts/replay.py in a throwaway worktree and
  got the same exact p-value as Soumitra's independent analysis
  (results/independent/E4_soumitra.json); that re-score is unrecorded, and
  7808ea6 stays the record.
* Soumitra's nine AB2 items (model scale and KL, local RTX 4080) are
  complete by AB2's counts. They had been copied into results/search/, which
  scripts/picks.py and scripts/e5_referee.py read in full, on Diya's leg-2
  instruction. Moved to results/ablations/rtx/ with git mv, contents
  unchanged, before any pick, K4 or E5 run read them.
* Anirudh did not launch WP3 on Modal (AB3). Amendment AB4 registers the
  four arms on Soumitra's RTX against the local references (anon, repair,
  steps 30, steps 120), the new queue scripts/ablations/run_wp3_rtx_queue.sh,
  and scripts/ablations/llm_registered.py, which computes the registered
  AB-P and AB-G families once, after every arm is complete or after the AB4
  GPU deadline (28 Nov 18:00 ET, so the analysis and push fit before 23:59).
  Until AB4 nobody computed the registered families. The critic and the
  verifier each found two blocking defects in the first draft (a completeness
  check that voided any arm with a stop or a relaunched crash; retried runs
  dropped against AB1, AB2 and A29); all seven blocking items were applied
  before the commit (docs/verdicts/AB4_registration.md). Review found that
  the step levels are nested (shared seeds, no step-dependent schedule), so
  AB4 discloses it and registers policy-level secondary analyses.
  Plan: docs/LEG3_soumitra.md (PDF beside it).

## 2026-11-26, morning: acceptance audit and lit-scout

* An area-chair-standard audit of the repo and report plan
  (docs/verdicts/neurips_audit_2026-11-26.md). On the committed evidence RQ1
  is negative for the GRPO architect (worse than warm-started TPE after Holm;
  not better than the portfolio or the no-league control) and null for every
  method against random on fresh seeds; the in-table TPE win is a winner's
  curse (E3b). Only the E4 transfer result and AB-L meet all of rule 6; the
  pick and E3b results have no recorded verifier re-score. Gaps that block
  the gates: no docs/claims/E4.json, no "Verdict: ACCEPT" line in any
  verdict, no test pre-registration file, LICENSE missing, REPORT_DRAFT.md
  older than the ledger, scripts/report.py covers only part of what rule 5
  requires. Twelve prioritised actions with owners are in the audit.
* Lit-scout, 2026-11-26 (docs/related_work_2026-11-26.md; every paper opened
  this session, arXiv ids and URLs inside). No prior work trains an LLM
  architect with RL on a tabular forecasting benchmark and compares it at
  equal epochs with random, RE, TPE, ASHA and the untrained LLM with seeds,
  intervals and pre-registration; the nearest pieces are GRPOformer
  (2509.17105), LM-Searcher (2611.12791), Rodrigues 2026 (2606.21641) and
  TSBench (2403.04477). Our prompted-LLM and GRPO results match the
  budget-matched nulls of Rodrigues 2026 and Ferreira 2026 (2603.24647) and
  contradict Zhang et al. 2023 (2312.04528), LLAMBO and GENIUS; the
  league-equals-none result is predicted by Gao et al. 2026 (2611.02404):
  rivals independent of the group shift the baseline without changing the
  expected gradient. "First" claims are worded "we found no prior work
  that" (A11).

## 2026-11-24, evening

* E4 rerun complete on Soumitra's Modal workspace and merged (PR #1,
  70461a8): J2 (ETTh1 to ILI) 20 of 20 policies trained and deployed, J1
  (ILI to ETTh1) 25 of 25 deployed; no on-policy stop, no error. Modal
  disabled the workspace at its spend limit during J1, so the driver died
  and one run was retrained. Retried under A29: grpo_league_ILI_seed109 and
  grpo_none_ILI_seed108 (the A26 worst case treats them as failed);
  grpo_none_ILI_seed109 trained once and its training record was lost in
  the driver. Dashboard screenshots in results/runs/E4/soumitra_*/. No E4
  endpoint is computed yet.
* Cost: $22.17 metered for the 45 policies, about twice the estimate; all
  remaining GPU plans are re-costed from it.
* Next leg for both teammates: docs/LEG2_soumitra.md (J3 if A17 holds, AB-L,
  run end to end on Soumitra's side: an independent E4 analysis that also
  decides J3 under A30, J3 if it holds, AB-L, the model-scale and KL arms
  on Modal or his RTX by a registered rule, a fresh-clone reproduction
  audit) and docs/LEG2_anirudh.md (WP3 cut to fit $30, CPU ablations,
  write-up); amendments A30 (docs/prereg_E4.md) and AB1
  (docs/prereg_ablations.md), before any E4 endpoint or ablation result.
  Nothing waits for December credit; all teammate work is due by
  28 Nov 23:59 ET (owner's decision, 24 Nov).

## 2026-11-24

* Pick reseeds (fresh seeds 4001 and 4002, every E3 method's incumbents at
  budgets 25, 50 and 100): on both tables no method beats random search
  after Holm, prompted Qwen included; TPE's in-table win on ILI does not
  replicate. The cross-dataset portfolio is worse than random on both.
  results/picks/*_analysis.json. RQ1 for the CPU methods is a null result.
* E4 GRPO training (diyapr, 23 Nov): 34 of 45 runs ran out of GPU memory
  (three jobs per A10G). All 45 are rerun on Soumitra's workspace, two per
  GPU, by the owner's decision (docs/HANDOFF_soumitra.md, docs/ISSUES.md);
  the 11 that finished on diyapr are superseded.
* Modal outputs on our side are committed under results/runs/ (records,
  328 E3b and E6 checkpoints, per-window validation errors).
* The wider design space (A16) is merged as code and a costed page
  (docs/wide_space.md); it runs after the report.
* E4 rerun registered before any result (docs/prereg_E4.md A25, A26): one
  backend for all 45 policies, Soumitra's Modal workspace or a local RTX
  (scripts/llm_local.py on the same runner as Modal); pinned packages and
  Qwen revision; code digests in docs/e4_rerun.sha256; a local backend
  reruns prompted Qwen on the same card; failed-run rule; cut-off 26 Nov
  18:00 ET. Plan: docs/HANDOFF_soumitra.md.
* E5 under A24 (t interval, Bonferroni): the referee's tau on prompted-Qwen
  proposals against quality-matched random sets is ILI +0.009 [-0.029,
  +0.048], ETTh1 +0.020 [-0.009, +0.049], non-inferior at 0.05, which is
  not confirmatory (margin set after these were seen). Against plain random
  sets ETTh1 drops by 0.095 [-0.129, -0.062]: proposals sit in a narrow
  band of quality that is harder to rank.
* Stage-1 pipeline retired (tag stage1-baselines). A test had loaded the
  full CSVs, test rows included, for a shape check on every pytest run;
  removed and disclosed in docs/ISSUES.md.
* Critic (2026-11-24): workshop-ready no. Blocking: the GRPO rerun, a bound
  on the smallest detectable effect, E5's headline metric and margin, stale
  docs. Replay summaries now say when regret is partly in-sample.

## 2026-11-23, after midnight UTC (19:30 to 20:00 EST)

* E3b ETTh1 (64 live runs, seed 3001): K7 passes. Mean signed gap -0.0017,
  95% interval [-0.0042, 0.0009]; median |gap| 0.43 seed SD (threshold
  1.15). Spearman over all 64 is 0.93 but 0.08 within the top 20: the
  table cannot order its leaders, consistent with 50 configs within one SD
  of the best. Pending verifier re-score.
* E6 ETTh1 PatchTST/42 arm in the ledger (40 runs, 4 horizons x 10 seeds,
  checkpoints and per-window errors downloaded).
* E3 ETTh1 prompted Qwen (10 seeds, in-sample, no claims): AUC 1.30 against
  the controller's 1.32, a gap within in-sample noise; on ILI it was last.
  Corrected 2026-11-24 (critic): an earlier line here explained the
  difference by RevIN, which is untested.
* E5 (RQ2) audit built (scripts/e5_referee.py). Against the multi-seed mean,
  the referee's tau on the prompted architect's proposals differs from
  quality-matched random configs by ILI +0.014 [-0.017, +0.043] and ETTh1
  +0.020 [-0.003, +0.044] (10 runs each): no difference detected. No
  non-inferiority margin was fixed yet, so this is not a non-inferiority
  result. Corrected 2026-11-24 (critic): the first version quoted tau
  against the seed-2021 final value, the seed the referee's features use.
  PLAN specified plain random configs; quality matching is a deviation. GRPO proposals are added
  when the E4 deployments land. Pending verifier and critic.
* Credit arena (docs/verdicts/arena_credit_2026-11-23.md): transfer
  deployments, then pick reseeds (ILI launched as a smoke test, ETTh1
  next), a $3.5 reserve on diyapr for E6 reruns, the uniform-rival arm only
  under A17's condition, the extended test prereg committed by 28 Nov.
  Nothing beyond free credit; no new GPU work on diya-027.
* Dead code: regret_at and regret_curve removed. The stage-1 baseline
  pipeline (scripts that score the test split, unreachable from the E0 to
  E8 pipeline) is being retired; tag stage1-baselines keeps it.

## 2026-11-23, night

* ETTh1 top-100 reseeds done: pooled SD 0.0132 (seed 2021, used to select
  the top 100, left out); 50 configs within one SD of the best; the
  best config by 3-seed mean is p12s12l4h2d16f4r3n0i (RevIN off, 1.0687).
* ETTh1 replay (lookups with observation noise, in-sample, no claims): the
  factorized controller has the lowest AUC (1.32 SD), then TPE (1.37),
  random 1.61; screening methods do poorly. One dominant field (RevIN) is
  easy for a factorized policy. The ILI portfolio on ETTh1 scores 5.94.
* RevIN study pre-registered (A23): the critic found 64% of RevIN-on
  configs peak at the 30-epoch cap. A 100-epoch pair check (20 twin
  pairs), a RevIN-on twin arm in E6 and a month-by-month prediction (no
  reversal predicted: the off-advantage holds in all four validation
  months) were committed before any test evaluation.
* E6 reframed (A23): the space's best config against PatchTST/42, 10 seeds
  each, on both datasets.
* Credit: diya-027 is shared with another project's Modal apps
  (ocmdp-experiments, started 18:36); remaining LeagueTST GPU work runs on
  diyapr.

## 2026-11-23, late evening

* E1 ETTh1 T=336 seed 2021 complete (2,368 configs); top-100 reseeds and the
  E6 PatchTST/42 arm are running on diya-027.
* The two tables disagree: Spearman between the ETTh1 and ILI rankings is
  -0.21, their top-237 sets share no config, ILI's best config ranks 2,157
  on ETTh1 and ETTh1's best ranks 1,828 on ILI. A source-table portfolio
  should transfer badly; the transfer test therefore asks whether a learned
  policy carries search behaviour rather than config preferences.
* ETTh1 E2: epoch-k ranking is useless at k=1 and 2 (tau -0.06) and weak at
  k=3 (0.28); the referee reaches 0.85; k = 3.
* ETTh1 E8 (one seed): instance normalisation explains 83% of the table's
  variance; without RevIN validation MSE is 1.106, with it 1.166. Risk
  recorded before any test evaluation: DLinear (no RevIN) also had lower
  validation but higher test MSE than PatchTST/42, so validation selection
  on ETTh1 may favour configs that do worse on the test months. The
  registered validation-to-test rank check over the E3b configs measures
  this. 32% of ETTh1 runs had their best epoch at the 30-epoch cap.
* A20 fixed an off-policy sampler (Qwen's default repetition penalty) found
  by the verifier; the affected LLM runs were discarded before any E4
  endpoint and rerun.

## 2026-11-23, evening

* K5 passed. On Modal, PatchTST/42's validation MSE is within 1 seed SD of
  the laptop runs on A10G and T4 (ETTh1 T=336: 0.13 and 0.02 SD; ILI T=24:
  0.80 and 0.16 SD); A10G and T4 rank the same 32 configs with Spearman
  0.999 and 1.000. L4 had no capacity, so every job runs on A10G.
* E1 ILI T=24 complete: 2,368 configs at seeds 2021 to 2023 (7,104 runs, no
  failures, no divergence). ETTh1 T=336 seed 2021 running on diya-027.
* E2 ILI: plain epoch-k ranking is weak (Kendall tau 0.18 at k=1, 0.13 at
  k=2, 0.09 at k=3, because epoch 1 runs at rate/25); the referee reaches
  0.58 (ceiling for one full seed: 0.68). k = 1. K1 passes; the referee is
  kept (A9).
* E3b ILI: K7 fails as pre-registered (mean signed gap +0.0042, 95% interval
  [0.0013, 0.0070]; median |gap| 1.13 SD > 0.95 in the median-SD unit used
  then, 0.91 SD in the pooled unit of results/e3b/ILI_T24.json, so K7 fails
  on the bias criterion alone). The 44 stratified configs
  are unbiased (+0.05 SD, median 0.89 SD); the top 20 are 1.6 SD optimistic,
  a winner's curse that an in-table leave-one-seed-out check reproduces.
  Fallback applied: RQ1 is stated for the table only; picks are scored on
  fresh seeds before any comparison.
* E3 ILI CPU replay (30 seeds): TPE has the lowest regret (AUC 0.91 SD) and
  is the only method that beats random search after Holm (budget 50), in
  the table only: on fresh seeds it does not (2026-11-24). The
  factorized controller does no better than random; with league rivals it
  is worse (rivals spend budget). Results: results/search/E3/ILI_T24/.
* GRPO smoke test: base Qwen proposals were all invalid at step 1 and step 2
  ran out of memory. Over-cap proposals are now repaired to the nearest
  feasible config, as TPE's are; logits are kept only for completion tokens.
* History note: the owner rewrote local commits after ef2a80a to drop
  co-author trailers. Records written before that carry the old hashes:
  845e7ca is 9729789 and f0b5fcc is df76f4e (identical trees).

## 2026-11-23

* E0 built and tested (see docs/validation_log.md, pass 7). Train and
  validation rows are in data/trainval/ with MANIFEST.json and uploaded to
  the leaguetst-data volume in both Modal workspaces.
* K5 pilot launched on Modal (ETTh1 on diya-027, ILI on diyapr). A first
  launch that asked for 8 CPUs with an L4 never got a container in five
  minutes; it was stopped and relaunched with 4 CPUs.
* Reviews: the verifier passed all five baseline checks; the critic's
  review led to amendments A1 to A11 in docs/PLAN.md.
* K0 is still open: the vault hand step (move and encrypt the full CSVs) is
  the owner's.
