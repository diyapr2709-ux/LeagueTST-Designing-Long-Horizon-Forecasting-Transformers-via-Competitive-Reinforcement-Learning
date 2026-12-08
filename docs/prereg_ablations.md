# Pre-registration: ablations, robustness and external validity (Anirudh's workstream)

Registered 2026-11-24 and revised the same day after the critic's and the
verifier's reviews, before any ablation result exists. Every result here is
secondary to the registered primary endpoints (docs/prereg_E4.md, E6):
nothing in this file changes a primary test, its family or its data. A new
ablation is added only by a dated amendment at the end of this file,
committed before its first run. Plan and handoff: docs/HANDOFF_anirudh.md.

## Shared rules

* Every record carries the git hash, packages, model revision, GPU and
  backend (leaguetst/architect/llm.py environment). Seeds are fixed in the
  command.
* Endpoint on ILI: held-out AUC regret over budgets 1 to 100 (as E3), in
  pooled seed-SD units and in raw MSE. ETTh1 has one seed per config, so
  ETTh1 replays are descriptive only (A18).
* Tests: seed-level permutation tests (exact up to 250k relabellings), Holm
  within each family below. Every test also reports the difference with a t
  interval and the smallest difference it could detect at 80% power.
  Planning estimate (critic, from E3): the per-seed SD of ILI AUC is about
  0.5 SD units, so 30 against 30 seeds with Holm over 3 detects about 0.42,
  and 100 against 100 about 0.23. Families are sized to that: few tests,
  more seeds, trends instead of pairwise sweeps.
* A GPU arm and its reference run on the same backend and code digests.
* Each GPU arm has its own Modal item (ABL_G_<arm>, ABL_P_<arm>), never
  reused for another configuration, so adapters, runs and launch locks
  cannot mix.
* Forking paths closed in advance: no AB-R variant replaces the E2 referee
  or feeds E5; anything run after the E4 code unfreezes (LoRA rank, rival
  pool size, sampling temperature, all constants in registered E4 code) is
  exploratory and gets no test; the A26 worst-case analysis is
  leaguetst/sensitivity.py, sha256
  e9ff5fe587b637cfc4d5bc7755e90be921d0a097347acbd9a88ed5ecc328c59b,
  committed (c3f69d1) before any E4 result.

## Tested families

### AB-L: did GRPO learn? (CPU, from the E4 training logs)

For every E4 policy, the Spearman slope of the group's mean reward over the
60 steps. Test per source table: the league policies' slopes against zero
(sign-flip permutation test over policies). Holm over 2 (ILI source, ETTh1
source). Descriptive beside it: the best-in-history of the last 10 steps
against prompted Qwen's best at the same epoch budget on the source table.
Without this, "RL did not help" cannot be told from "RL did not learn".

### AB-G: GRPO dose-response (GPU)

Source ETTh1, target ILI (held-out target AUC), league rivals, training
seeds 100 to 109, deployed at budget 100, E4 recipe otherwise.

| Trend | Levels (ordinal) | Arms to run |
|---|---|---|
| Training steps | 0 (ABL_P_ref on ILI, the untrained model), 30, 60 (reference), 120 | ABL_G_steps30, ABL_G_steps120 |
| KL weight beta | 0, 0.04 (reference), 0.1 | ABL_G_beta0, ABL_G_beta01 |

Test per trend: the seed-level Spearman correlation between level rank and
AUC, permutation test. Holm over 2. Reference: Soumitra's E4 J2 league arm
if it ran on the same backend and E4 is complete under A26; otherwise
ABL_G_ref, the same recipe, run by Anirudh.

### AB-P: prompted-architect ablations (GPU)

Prompted Qwen, 30 search seeds per table, rerun under the pinned A25 code
as its own reference (ABL_P_ref; the E3 runs predate the pins). Arms:
anon (field names replaced by neutral labels: does the LLM use forecasting
knowledge?), repair (unconstrained decoding with nearest-feasible repair:
what does constrained decoding buy?), and model scale (Qwen2.5-0.5B and
3B-Instruct around the 1.5B reference, revisions pinned by amendment
before launch; needs the WP4 script). ILI tests: anon against ref, repair
against ref, and the scale trend; Holm over 3. ETTh1 descriptive. This
supersedes the repair ablation of docs/prereg_E4.md (5 ILI seeds).

### AB-C: factorized-controller ablations (CPU)

leaguetst.search.replay.factorized_controller with league rivals, 100
search seeds per arm, ILI held-out AUC; reference: its defaults (group 8,
4 rivals, learning rate 0.1, snapshot every 2, entropy 0.01). Arms: 1
rival, 8 rivals, snapshot every step. Holm over 3. ETTh1 descriptive.

### AB-X: external HPO baselines (CPU, now)

DEHB, SMAC (random-forest Bayesian optimisation) and Hyperband on the same
oracle, budgets and charging rule as E3, 30 seeds, against E3's random
search on ILI held-out AUC; Holm over 3; ETTh1 descriptive. They read only
the validation tables, so nothing is gained by waiting for the test. Package
versions are pinned by amendment before the first run.

## Descriptive analyses (no tests)

* AB-R, referee: features (config only, curves only, both), model
  (gradient-boosted trees, ridge, random forest), training size (100, 300,
  1,000), k in 1 to 3; Kendall tau against the multi-seed mean with a
  bootstrap interval, both tables.
* AB-N, one-seed bias: the ILI table cut to seed 2021 with ETTh1's
  observation-noise rule; every E3 method (30 seeds); in-sample regret
  against the full table's held-out regret.
* AB-Q, noise-free lookups: every E3 method replayed on ILI with 3-seed
  means as lookups and regret on the same means. If methods separate here
  but not on fresh seeds, the plateau of near-equal configs explains the
  null.
* ST: the detectable-effect table for every registered comparison; regret
  in raw MSE; the ETTh1 replay with a robust (MAD) seed SD; interquartile
  mean and probability-of-improvement profiles with stratified bootstrap
  intervals. Any equivalence margin is labelled post hoc (the pick results
  were seen before this file).
* RQ3: ANOVA interactions, cross-table agreement of field shares, and the
  REVIN validation check against results/revin_prediction.json (the test
  part stays with Diya's single evaluation on 30 Nov).
* Exploratory after the E4 code unfreezes: LoRA rank, rival pool size,
  sampling temperature (a constant in training today).

## Phase B, after the 30 Nov test (toward the paper), in this order

Each item is registered by amendment before it runs.

1. ETTh1 seeds 2022 and 2023 for all 2,368 configs, so ETTh1 replays can
   carry claims (A18).
2. A third dataset from another domain (not ETTh2, which shares ETTh1's
   source), 3 seeds (about $42), chosen after checking its licence, under
   its own lock and test protocol, prepared by a person, never by Claude.
3. Benchmark release: the result tables, a loader that downloads and splits
   the original data itself (ETDataset is CC BY-ND 4.0, so the split CSVs
   are never redistributed), Croissant metadata, hosting on an ML dataset
   site and executable code, as the NeurIPS Datasets and Benchmarks call
   requires.
4. The wider design space of A16 (docs/wide_space.md), on a costed subset.
5. LLM-based optimisers from the literature (WP0) as further baselines.

## Amendment AB1 (2026-11-24 evening, before any ablation result exists)

Anirudh confirms in his first commit after this amendment that no ablation
result existed before it, or names any that did.

* AB-G reference. E4 completed under A26 on Soumitra's Modal workspace
  (PR #1, 70461a8). The reference of every Modal AB-G arm, the step trend
  included, is the J2 league arm; ABL_G_ref is not run on Modal.
* Retried runs. A29 and its addendum (docs/prereg_E4.md) apply to every
  ABL_* GPU item on Modal: retried runs are named with dashboard
  screenshots, the tests keep them, and the A26 worst case
  (leaguetst/sensitivity.py) treats them as failed. The hand-stop is 2.5
  hours for ABL_G_steps120 (its batches take about an hour) and one hour
  elsewhere.
* Who runs what. AB-L: Soumitra. AB-P ref, anon and repair and the two step
  arms: Anirudh on Modal. Measured cost ($22.17 for 45 policies, about
  twice the $11 estimate in docs/HANDOFF_soumitra.md) leaves no room on
  Anirudh's credit for AB-P scale and the KL arms (beta 0 and 0.1), so they
  move to Soumitra. He runs each of the two families by 28 Nov 23:59 ET
  on Modal if his credit shows its estimate plus $5 free, otherwise on his
  local GPU through scripts/ablate_llm.py (a new launcher on the unchanged
  runner that imports llm_local.py's executor). Amendment AB2 registers the
  launcher's sha256, the model revisions, and each family's backend, card
  and jobs per GPU before the first run. A family on the local GPU reruns
  its reference on the same card (ABL_G_ref_local, the E4 recipe;
  ABL_P_ref_local, Qwen2.5-1.5B), and local references serve only local
  arms. No arm waits for the December credit.
* Backend switching. An item moves to another backend only if it was never
  launched; a launched item is never rerun elsewhere.
* Hardware check, descriptive. ABL_G_ref_local against the J2 league arm
  and ABL_P_ref_local against ABL_P_ref, on the same seeds, are reported as
  a hardware check, with no test.
* Code. The ten files in docs/e4_rerun.sha256 stay unchanged until the last
  AB-G arm has run; an AB-G arm run under other digests is exploratory.
* GPU type. Modal serves both A10 and A10G for the A10G request (both occur
  in the reference arm). The GPU name is recorded per run and reported per
  arm; no test conditions on it.
* Missing arms. An arm with any job unfinished at 28 Nov 23:59 ET counts
  as not run and is reported so (the owner moved this deadline from 2 Dec
  on 24 Nov, before any result); its family keeps its registered Holm size,
  the missing test counted as not rejected, and the report's decisions are
  not revised if the arm lands later.
* AB-L, descriptive comparison. best_in_history resets every training
  episode, whose budget (3000) equals a prompted search's, so the
  comparison uses each policy's final episode against prompted Qwen at the
  same spend; null rewards are skipped. The tested slope is unchanged.

## Amendment AB2 (2026-11-25, before any run of the model-scale or KL arms)

Soumitra's side, under AB1 and docs/LEG2_soumitra.md L4. No result of any
item below exists when this is committed.

* Backend, chosen per family by the L4 rule and never revisited. J3 was not
  run (A30, commit 7808ea6). Soumitra's Modal workspace shows about $8.15 of
  free credit (metered $21.87 this month, billed $0.00). The model-scale
  family needs about $8 plus $5 free and the KL family about $10 plus $5
  free, so neither fits: both families run on the local GPU, an NVIDIA
  GeForce RTX 4080 Laptop GPU (12 GB, 12,282 MiB; driver 595.97; WSL2;
  compute capability 8.9; torch 2.15.0+cu132, CUDA runtime 13.2, cuDNN
  92600), one job at a time (--per-gpu 1). Nothing in AB2 runs on Modal.
* Packages: requirements-llm.txt as pinned by A25 (torch 2.15.0,
  transformers 5.24.0, peft 0.22.0, accelerate 1.16.0, huggingface_hub
  2.4.0); every record carries its env block (A25).
* Model revisions (Hugging Face commits, read on 2026-11-24, each the Hub
  head that day): Qwen/Qwen2.5-0.5B-Instruct
  7ae557604adf67be50417f59c2c2f167def9a775; Qwen/Qwen2.5-1.5B-Instruct
  989aa7980e4cf806f80c7fef2b1adb7bc71aa306 (the A25 pin);
  Qwen/Qwen2.5-3B-Instruct aa8e72537993ba99e69dfaafa59ed015b17504d1.
* Memory check, before this amendment and producing no search result: one
  prompted step of the 3B model under the registered settings (bf16, group
  8, constrained decoding, temperature 1.0, 112 new tokens, full 24-line
  history, about 1,970 prompt tokens) peaked at 7.62 GiB allocated and
  8.02 GiB reserved on the card, so it runs at one job with the registered
  settings unchanged. Output: results/logs/ab2_3b_memory_probe.txt.
* Code. The launcher is scripts/ablate_llm.py, sha256 3919d68337302590eda42f53ca10158ca27766bb488026b5a4fc8373c477b786 (commit 79977de); the
  queue that runs the items one after the other is
  scripts/ablations/run_l4_queue.sh, sha256 f2f71ecb28e664afdceb6914b1047a46f248b2fdf2bcd05b1c87bbfbee6d8d9b. The launcher builds
  plans with leaguetst/architect/runner.py and imports scripts/llm_local.py's
  executor and GPU check; the ten files of docs/e4_rerun.sha256 are
  unchanged, and the queue refuses to start if their check fails or if
  leaguetst/ or scripts/ has uncommitted changes. An item is DONE only if
  its launch exits 0 with no errors.jsonl row; otherwise it is PARTIAL or
  FAILED and the next relaunch reruns it, keeping finished seeds and
  adapters and never retraining an on-policy stop.
* Items, outputs under results/runs/llm_local/<item>/<name>/ and logs under
  results/logs/, in this order:

| Item | Command (scripts/ablate_llm.py ... --per-gpu 1) | Method |
|---|---|---|
| ABL_P_ref_local | prompted --dataset ILI (and later ETTh1) --seeds 30 --model Qwen/Qwen2.5-1.5B-Instruct | qwen_prompted_1.5b_local |
| ABL_P_05b_local | the same with Qwen/Qwen2.5-0.5B-Instruct | qwen_prompted_0.5b_local |
| ABL_P_3b_local | the same with Qwen/Qwen2.5-3B-Instruct | qwen_prompted_3b_local |
| ABL_G_ref_local | transfer --source ETTh1 --target ILI --arms league:10 (E4 recipe) | grpo_league_from_ETTh1 |
| ABL_G_beta0_local | the same with --beta 0 | grpo_league_from_ETTh1 |
| ABL_G_beta01_local | the same with --beta 0.1 | grpo_league_from_ETTh1 |

  The queue runs the three prompted items on ILI (ref, 0.5B, 3B), then the
  same three on ETTh1 (ILI is tested, ETTh1 descriptive), then the three KL
  items (ETTh1 to ILI). Search seeds 0 to 29;
  GRPO training seeds 100 to 109, deployed at seeds 0 to 9, budget 100.
* Tests, unchanged from AB-P and AB-G: on ILI held-out AUC, the scale trend
  (0.5B, 1.5B, 3B) uses ABL_P_ref_local as its 1.5B level and the KL trend
  (beta 0, 0.04, 0.1) uses ABL_G_ref_local as its 0.04 level; local
  references serve only local arms (AB1). ABL_G_ref_local against the J2
  league arm and ABL_P_ref_local against ABL_P_ref are the AB1 hardware
  check, descriptive.
* Hand-stop, on record progress (prompted searches print nothing between
  start and end, so a log line is not the signal). Prompted item: no new row
  in its *_runs.jsonl for one hour. Transfer item: no new GRPO step row in
  its log and no new training.jsonl or *_runs.jsonl row for 2.5 hours. A
  hand-stop kills the queue, is logged as a line in
  results/logs/l4_queue_status.txt, and is followed by a relaunch.
* Stale lock. A killed or suspended launch (hand-stop, sleep, WSL shutdown)
  can leave <item>/<name>/driver.lock behind, and the next launch of that
  item then fails. Procedure: confirm with ps that no ablate_llm.py
  process runs, delete that driver.lock, relaunch the queue, and log the
  deletion in the status file. This is the procedure registered here, not
  a workaround of the lock.
* Retried runs (A29 adapted to one local GPU). An on-policy stop is
  reported and never retrained. At --per-gpu 1 a run "started" in a killed
  launch is the first job of that launch's pending list with no training.jsonl,
  errors.jsonl or *_runs.jsonl row written by that launch; a GRPO policy that a later launch retrains after that, with
  no errors.jsonl line naming it written after that start, counts as
  retried: kept in the tests and
  treated as failed in the A26 worst case. A rerun search (prompted or
  deployment) is not retried: it has no on-policy stop to lose.
* Completion, by counts at bring-back (the queue's DONE, PARTIAL and FAIL
  status lines are operational only). A prompted item is complete on a
  table when its runs file holds 30 distinct seeds. A transfer item is
  complete when all 10 policies have an outcome (a saved adapter with its
  training record, or an on-policy stop in errors.jsonl) and every
  non-stopped policy is deployed. A job that failed without an on-policy
  stop (out of memory, a crash) is relaunched with the registered settings
  unchanged until 28 Nov 23:59 ET; nothing (history lines, group size, new
  tokens, model, card, backend) is ever changed to make a job fit or
  finish, and no item is analysed on fewer seeds as a fallback.
* Each prompted item's ILI table and ETTh1 table is its own arm under AB1:
  an arm with any job unfinished at 28 Nov 23:59 ET counts as not run. An
  unfinished ETTh1 (descriptive) table does not make the tested ILI table
  not run. A transfer item is one arm.
* Holm sizes are unchanged: AB-P stays Holm over 3 (anon and repair against
  Modal ABL_P_ref, run by Anirudh; the scale trend against ABL_P_ref_local)
  and AB-G stays Holm over 2 (the steps trend against the J2 league arm; the
  KL trend against ABL_G_ref_local). A trend with any of its arms not run
  (any one level missing) is not tested and counts as not rejected (AB1);
  it is never tested on fewer levels.
* Launch order: the queue is launched only with HEAD at the commit that
  adds AB2 or a descendant of it, so every record's git hash postdates this
  registration.
* Evidence: results/logs/ab2_modal_billing.txt (billing summary; the free
  credit was read from the dashboard, as the E4 screenshots show) and
  results/logs/ab2_3b_memory_probe.txt (the memory check).

## Amendment AB3 (2026-11-25, Anirudh, before any ablation result exists)

AB2 is reserved for Soumitra's launcher. Nothing below changes a primary
test, its family or its data.

What existed before this amendment. No ablation arm had been run. On
24 Nov, 14:02 to 14:06 ET (before AB1), Anirudh's session made three scratch
calculations on committed data, never committed: that AB-N's noise SD is
undefined as registered; that untrained prompted Qwen's reward rises within a
search (E3, ten searches per table); and what the AB-L slope looks like for a
model that does not learn (the same E3 searches chained). The scripts written
here were tested on synthetic tables only. When writing AB3 the author had read
the E3 and pick summaries, results/independent/E4_soumitra.json and AB-L
(3cb92a1).

* Where ablation outputs live. scripts/picks.py and scripts/e5_referee.py read
  every folder under results/search/, and the ablation items reuse E4's and
  E3's method names. With dummy files, merging the ABL_* folders named in the
  handoffs raised grpo_league_from_ETTh1 from 10 to 50 runs and qwen_prompted
  from 10 to 40 in the ILI picks, and would add methods to E5's Bonferroni
  count. Every output of this workstream therefore goes to results/ablations/,
  never to results/search/. Soumitra's ABL_* items meet the same problem; it is
  logged in docs/ISSUES.md for Diya and Soumitra.
* AB-C. No change. Reference and arms run on both tables; ETTh1 descriptive.
* AB-Q. The noise-free ILI table has one pseudo-seed per config: the best value
  is the mean of the three seeds' best values; the charge is the mean epochs
  run, rounded half up; the curves are seed means, a seed that stopped earlier
  carrying its last value forward. Regret is on the same means, in the real
  table's pooled seed SD. The ten CPU methods of E3, 30 seeds. Prompted Qwen
  needs a GPU: it is added only if the Mac item ABL_Q_prompted_mps runs.
* AB-N. A table cut to one seed has no seed SD, so the registered rule gives
  NaN. Two variants, both descriptive: etth1_like (seed 2021 for every config,
  seeds 2022 and 2023 for the 100 best by seed 2021, as the ETTh1 table was
  built; noise SD by the ETTh1 rule) and strict (seed 2021 only; noise SD = the
  full ILI table's pooled SD). Each run is scored as its cut table would report
  it and held out on the full table (the config's seeds the run did not see).
  The ten CPU methods of E3, 30 seeds.
* AB-X. smac 2.4.1, dehb 0.1.2 and ConfigSpace 1.2.2 in their own environment
  (requirements-ablations.txt; dehb needs numpy below 2). Definitions are in
  scripts/ablations/external_hpo.py: SMAC's random forest and EI with a random
  initial design of 10 and the acquisition maximised over every feasible config
  not yet evaluated; SMAC's Hyperband facade with random sampling; DEHB's
  ask/tell with TPE's nearest-unseen repair; rungs 1, 3, 10 and 30 epochs, eta
  3, through Oracle.partial, so a promoted config continues its run. SMAC's
  default acquisition search was replaced after it was seen, on a synthetic
  table, to fall back to random sampling in a space this small.
* AB-R. The E2 draw; training sets are the first 100, 300 and 1,000 of the
  configs after the 150 scored ones. Target: log of the seed-2021 final value.
  Ridge with a cross-validated penalty; random forest of 300 trees.
* ST. Detectable differences use the observed per-arm SDs, the registered Holm
  size and the normal approximation at 80% power. The robust ETTh1 SD is
  1.4826 x median|d| / sqrt(2), d the difference of a config's seed-2022 and
  seed-2023 values; it replaces the pooled SD as noise and as unit. E6 appears
  only as a planning figure from validation errors.
* RQ3. Interactions are the extra share of variance a field pair adds to the
  additive least-squares model of the config means.
* AB-L calibration, exploratory and post hoc (AB-L was already pushed): the
  raw and position-adjusted slopes of untrained prompted Qwen chained over 60
  steps with AB-L's episode resets. It changes no AB-L number.
* LLM arms on a Mac. Anirudh does not launch WP3 on Modal. The registered items
  (ABL_P_ref, ABL_P_anon, ABL_P_repair, ABL_G_steps30, ABL_G_steps120) are
  therefore not launched by Anirudh and stay free for Soumitra's RTX queue
  (docs/LEG2_anirudh.md); if nobody runs them they are reported as not run and
  their families keep their registered sizes. Separately, Anirudh runs the same
  questions on an Apple M4 Pro (torch MPS): scripts/ablations/llm_mps.py, items
  ABL_P_ref_mps, ABL_P_anon_mps, ABL_P_repair_mps (30 seeds, both tables) and
  ABL_G_steps_mps (10 policies, training seeds 100 to 109, ETTh1 source, ILI
  target). The owner's decision names Modal or a CUDA GPU, not a Mac, and the
  code is not the frozen E4 code, so every Mac result is exploratory, as AB1
  says of arms run under other digests. It replaces no registered item. Whether
  the team uses it, and how, is Diya's decision.
  * Every Mac arm and its reference run on the same Mac with the same code.
    Model, revision, prompt, trie, episode rules, recipe and seeds are E4's.
    Differences: the prompt is run once and its cache shared by the group (the
    same quantity; checked against the frozen formula), sampling uses a CPU
    generator, no gradient checkpointing.
  * Step trend: each policy is trained once to 120 steps and its adapter saved
    at 30 and 60, because a run with the same seed passes through those states;
    levels 0 (ABL_P_ref_mps on ILI), 30, 60 and 120. Levels of one policy are
    therefore dependent. Beside the trend: the same trend with 10 seeds per
    level, and over the trained levels only.
  * Tests as registered (anon and repair against ref, Holm size 3; step trend,
    Holm size 2), labelled exploratory. The on-policy check (0.05) is kept; a
    policy it stops is reported and not retrained.
  * Hardware check, no test: ABL_P_ref_mps against E3's ten A10 searches, and
    the 60-step Mac policies against the J2 league arm, on the same seeds.

### AB3 addendum 1 (2026-11-25, exploratory, after the CPU results were seen)

Added after the verifier's review of the first CPU results, before the new
outputs exist. All of it is exploratory and changes no registered test, family
size or endpoint.

* AB-Q hold-out: the noise-free replay with the lookups replaced by the mean of
  two seeds and the incumbent scored on the third, each ILI seed held out in
  turn, 30 search seeds, ten CPU methods; the unit is the search seed. (The
  verifier ran a scratch version first: TPE against random was -0.39 SD
  in-sample and -0.05 held out.)
* AB-N: the optimism of regret is also split into the optimism of the incumbent's
  value and the shift of the reference (the best value of each table).
* AB-R: every variant is also scored against the mean of seeds 2022 and 2023,
  which the referee never saw; the AB3 target (the multi-seed mean, which
  contains the seed-2021 value) stays the registered one.
* RQ3: conditional shares (what a field adds to a model that has the other
  seven), the seed-noise share of the config means on ILI, and interaction
  increments per single seed.
* AB-L calibration: the exact sign-flip p of the observed position-adjusted
  slopes is reported beside the null-based p, which rests on ten reused
  untrained searches.
* Records: every run record carries the git hash of the code that wrote it.

### AB3 addendum 2 (2026-11-25, exploratory, after the critic's review and before its outputs exist)

* AB-X DEHB, exploratory variant dehb_vector: a proposal that the repair rule
  replaces has its stored vector replaced by the evaluated config's, so DEHB's
  population holds what was trained, as TPE discards its raw proposal. The
  registered dehb arm is unchanged; AB-X's registered tests do not include the
  variant. Every AB-X run now counts its proposals and repairs.
* AB-Q hold-out: per-held-seed differences and the number of distinct final
  configs are reported beside the interval.
* AB-L calibration: the Mac reference (ABL_P_ref_mps) enters the null only when
  all 30 of its searches exist.
* ST: the E4 comparison that rejects (league worse than warm-started TPE) is
  labelled as such, and ETTh1 detectable differences are also given in robust
  seed SD. AB-N's split, AB-R's independent-seed target and RQ3's conditional
  shares are labelled exploratory in the report.

### AB3 addendum 3 (2026-11-25, exploratory, after the Mac LLM results were seen)

Written after the first run of scripts/ablations/llm_tests.py on the finished
Mac runs: its level means, p values and the step trend were seen. The two
analyses below are post hoc and exploratory; they change no registered test,
family size or endpoint, and their outputs do not exist yet.

* Why. The step trend's 60 values include three checkpoints of the same ten
  policies, and the untrained level (30 searches) differs from the trained
  levels by training at all, not only by more of it. The registered permutation
  p treats the values as exchangeable, so it is not valid across the dependent
  checkpoints, and a trend that includes level 0 cannot separate "trained at
  all" from "trained longer".
* Training at all: each policy's ILI held-out AUC averaged over its three
  checkpoints (10 values, one per policy) against the 30 untrained searches;
  permutation p, Welch interval and the detectable difference, as
  common.compare.
* Dose: per policy, the Spearman correlation of AUC with the checkpoint (30, 60,
  120); exact two-sided sign flip over the ten policies, uncorrected. Three
  ordered points carry little power, so a null here is weak.
* The report states both beside the registered trend. Wording: the Mac p values
  are written as "< 0.0001" when they sit at the Monte Carlo floor.

### AB3 addendum 4 (2026-11-25, exploratory, after the critic's review of the Mac LLM runs)

Post hoc: the critic's report gave the RevIN-off shares, the paired gap and the
ETTh1 differences below before this was written, and the code below was run once
before this commit to check that it works, so its outputs were seen. This
records them rather than predicts them. The committed outputs are written by the
committed code after this commit; the runs themselves are unchanged. Nothing
changes a registered test, family size or endpoint.

* RevIN preference (descriptive): the share of each arm's lookups on ILI with
  RevIN off, for the Mac levels (0, 30, 60, 120) and for the committed E3 and E4
  ILI runs; and, per table, the best config's regret among RevIN-on and among
  RevIN-off configs. If the trained policies' lookups are almost all RevIN-off,
  the transfer loss can come from a preference learned on ETTh1 (where RevIN off
  wins) rather than from GRPO or the league, which this data cannot separate.
* Paired gap (descriptive): each policy's AUC averaged over its three
  checkpoints minus the untrained search of the same deployment seed
  (seeds 0 to 9), and how many policies are worse.
* ETTh1 AB-P differences (descriptive, in-sample): anon and repair against ref,
  with Welch intervals and no p values.
* Diagnostics per checkpoint: lookups, repeat and invalid rates, and the number
  of logged updates (a step whose episode had no budget left logs nothing).
* Provenance: the digest of every Mac, E3 and E4 run file that the analyses read
  and the commits that ran each Mac item.

## Amendment AB4 (2026-11-26, before any run of the items below)

Soumitra's side, under AB1, AB3 and docs/LEG2_anirudh.md ("If you cannot run
WP3 on Modal at all ... the same items then join his RTX queue after the KL
arms, with the local references"), by the owner's instruction of 26 Nov.
AB3 (origin/anirudh-ablations, added in 31f9313 and read at dfb2b47)
records that Anirudh did not launch
ABL_P_anon, ABL_P_repair, ABL_G_steps30 or ABL_G_steps120 (nor ABL_P_ref) on
Modal, so they may move to another backend (AB1, "Backend switching"). No
result of any item below exists when this is committed. When writing AB4 the
author had read AB3 and its addenda, not the Mac (AB3) result files or
docs/ablations.md. AB3 addenda 3 and 4 describe the Mac step results
qualitatively (the level-0 confound, the RevIN-off hypothesis, how many
policies are worse), so the author knew the direction of the Mac
comparison. The author had also handled the AB2 run files of
ABL_P_ref_local and ABL_G_ref_local (counts, timings, on-policy gaps) and
computed no AUC or regret from them. Nothing below changes a primary test, its family or its
data.

* Backend: the local GPU of AB2 (the same card, driver, WSL2, torch, CUDA and
  cuDNN), one job at a time (--per-gpu 1), packages and model revision as
  AB2 (Qwen/Qwen2.5-1.5B-Instruct 989aa7980e4cf806f80c7fef2b1adb7bc71aa306).
  By the L4 rule the four items, about $20.5 on Modal (docs/LEG2_anirudh.md WP3: $3.5 + $4 + $3.5 +
  $9.5), do not fit Soumitra's about $8.15 of free credit
  (results/logs/ab2_modal_billing.txt; no Modal job has run since). Nothing
  in AB4 runs on Modal.
* Code. The launcher is unchanged: scripts/ablate_llm.py, sha256
  3919d68337302590eda42f53ca10158ca27766bb488026b5a4fc8373c477b786
  (79977de, AB2). Its flags --anonymous, --no-constrained and --steps pass to
  leaguetst/architect/runner.py unchanged. The queue is a new file,
  scripts/ablations/run_ab4_queue.sh, sha256
  2b9f3d98a0246fd93bf4cbce6561ebec198055fada156564e0413e1a29d34788, with the AB2 queue's guards
  (the same lock, dirty-tree refusal, the docs/e4_rerun.sha256 check) and its
  own status file, results/logs/ab4_queue_status.txt. The ten files of
  docs/e4_rerun.sha256 are unchanged.
* Items. Each is the registered item of the same name without "_local", run
  on the RTX; the Modal-named items stay not run. Outputs go to
  results/runs/llm_local/<item>/<name>/ and logs to results/logs/, in this
  order (short items first, ABL_G_steps120_local last):

| Item | Command (scripts/ablate_llm.py ... --per-gpu 1) | Method |
|---|---|---|
| ABL_P_anon_local | prompted --dataset ILI (and later ETTh1) --seeds 30 --model Qwen/Qwen2.5-1.5B-Instruct --anonymous | qwen_prompted_anon_1.5b_local |
| ABL_P_repair_local | the same with --no-constrained instead of --anonymous | qwen_prompted_repair_1.5b_local |
| ABL_G_steps30_local | transfer --source ETTh1 --target ILI --arms league:10 --steps 30 (E4 recipe otherwise) | grpo_league_from_ETTh1 |
| ABL_G_steps120_local | the same with --steps 120 | grpo_league_from_ETTh1 |

  The queue runs anon then repair on ILI, then the same two on ETTh1 (ILI is
  tested, ETTh1 descriptive), then steps30, then steps120. Search seeds 0 to
  29; GRPO training seeds 100 to 109, deployed at seeds 0 to 9, budget 100,
  KL weight 0.04, learning rate 1e-4.
* References and tests. Every reference is local (AB1: local references
  serve only local arms), which replaces AB2's naming of the Modal ABL_P_ref (never launched, AB3)
  and the J2 league arm (a Modal run, which under AB1 serves only Modal
  arms) as the references of these tests.
  On ILI held-out AUC: anon against ABL_P_ref_local and repair against
  ABL_P_ref_local (seed-level permutation tests, as AB-P); the steps trend
  with levels 0 (ABL_P_ref_local on ILI, the untrained model, 30 searches),
  30 (ABL_G_steps30_local), 60 (ABL_G_ref_local) and 120
  (ABL_G_steps120_local), as AB-G. Each trained level is its own 10 policies, trained from scratch (no
  level is a checkpoint of another, unlike AB3's Mac item),
  but all levels use training seeds 100 to 109 and deployment seeds 0 to 9;
  the learning rate is constant and the random streams seeded, so a 30-step
  policy follows roughly the first 30 steps of the 60-step policy with the
  same seed. Levels are therefore dependent, as in AB3's checkpoints, and the
  registered permutation p is reported with this caveat. Trend statistic:
  the Spearman correlation of level rank (0, 1, 2, 3) with ILI held-out AUC
  over 30 + 10 + 10 + 10 values, two-sided permutation p, computed by
  spearman_trend in scripts/ablations/llm_tests.py as committed at 5abbd20
  on origin/anirudh-ablations (sha256
  01b70835dd128001c78eceb040590b7e79ace2a17f260a3b98022cdbcd0ee0a6), with
  the same function, AUC and settings as the KL trend. Holm sizes are unchanged: AB-P over 3
  (anon, repair, the scale trend), AB-G over 2 (the steps trend, the KL
  trend). AB3's Mac items are exploratory and are not a level or a
  reference of any test here.
  The AB4 tests are the only registered results for these questions; the
  Mac results are reported beside them whether or not they agree. AB3
  addendum 3's "training at all" and "dose" analyses run on the RTX levels
  as exploratory only, specified exactly as in addendum 3. No other
  analysis is added after results are seen.
* Hardware check: AB1's ABL_P_ref_local against ABL_P_ref is not available
  (ABL_P_ref was not run); ABL_G_ref_local against the J2 league arm stays
  as AB2 says.
* Where outputs are committed. results/ablations/rtx/<item>/<table>/, never
  results/search/: scripts/picks.py and scripts/e5_referee.py read every
  folder under results/search/, and these items reuse grpo_league_from_ETTh1
  (AB3; docs/ISSUES.md on origin/anirudh-ablations, 25 Nov). The same rule applies to AB2's six items,
  now under results/search/ABL_*_local: before soumitra-leg2 is pushed, and
  before any picks.py, e5_referee.py, report or L5 run on it, they move
  unchanged to results/ablations/rtx/ in a separate commit with a sha256
  manifest. The move is logged in docs/ISSUES.md for Diya, and Anirudh is
  told that scripts/ablations/llm_tests.py reads results/search/ABL_*.
* Time, from the AB2 runs on this card (25 Nov). Prompted 1.5B searches took
  24.7 min for 30 ILI seeds and 18.2 min for 30 ETTh1 seeds, so the anon
  item takes about 45 min for both tables (the same model and prompt length). The repair item has not run on
  any backend; unconstrained decoding skips the trie and an episode stops
  after 20 steps with no new lookup, so it is estimated at 45 to 120 min
  for both tables. A 60-step policy trained in 17.1 to 20.9 min, and
  deploying 10 policies took 19 to 24 min (each 60-step item took 3.40 to
  3.59 h, results/logs/l4_queue_status.txt), so, with training time roughly
  proportional to steps, steps30 takes 10 x (8.6 to 10.5 min) plus 19 to 24
  min, 1.7 to 2.1 h, and steps120 10 x (34 to 42 min) plus 19 to 24 min, 6.0
  to 7.4 h (each policy below the 2.5 h hand-stop). Total about 9 to 12.5 h,
  against the 28 Nov 23:59 ET deadline.
* Memory: the 1.5B model at --per-gpu 1 ran every AB2 prompted search and
  all 30 GRPO policies on this card with no out-of-memory error; the per-step
  memory of GRPO does not depend on the number of steps, and the repair arm
  builds no trie. No new probe was run.
* As AB2, applied to AB4's items with results/logs/ab4_queue_status.txt in
  place of the AB2 status file: hand-stops on record progress (one hour
  prompted, 2.5 hours transfer), the stale driver.lock procedure, retried
  runs and their A26 treatment, completion by counts, each prompted item's
  ILI and ETTh1 table as its own arm, an arm unfinished at 28 Nov 23:59 ET
  counting as not run, a trend with any level missing not tested and
  counted as not rejected, and no setting changed to make a job fit or
  finish.
* Launch order: the queue is launched only with HEAD at the commit that
  adds AB4 or a descendant of it.

### AB4 addendum 1 (2026-11-26, the AB2 move; before any AB4 result exists)

AB4 asks that AB2's six items move from results/search/ABL_*_local to
results/ablations/rtx/ "before soumitra-leg2 is pushed". That could not be
met: the branch was already pushed on 25 Nov (13:51 ET, d8582c0), before
AB4 was written. From then until the move commit, origin/soumitra-leg2 held
the nine run files at the old path. Neither origin/main (575b4a4) nor
origin/anirudh-ablations contains them. The move commit renames them
unchanged (git reports every one as a 100% rename) and adds
results/ablations/rtx/AB2_move.sha256, whose digests were taken at the old
path before the move. History is not rewritten. The other conditions
stand: the move precedes any picks.py, e5_referee.py, report or L5 run on
this branch. The training records under results/runs/ABL_G_*_local/ stay
where they are, because neither picks.py nor e5_referee.py reads
results/runs/. Nothing in the move changes a test, a reference, a setting
or a run file.

## Amendment AB5 (2026-11-26, Anirudh, before any AB2 or AB4 result is computed or seen by Anirudh)

What existed: AB2's nine run files (complete, on origin/soumitra-leg2 under
results/ablations/rtx/ since 7fd5085) and AB4 registered (15db163), not yet run.
Anirudh's session has read the AB2 and AB4 text, counted rows and read field
names in the RTX files, the training job settings (seeds, steps, KL weight,
learning rate, run names, backend) and the AB2 queue status lines, and computed
no AUC, regret or test from them. Its
direction reviewer (an AI subagent) printed the three headings of
docs/verdicts/AB2.md, which is the critic's verdict on the AB2 registration,
committed at c2dda8d before any AB2 run, so it holds no result. Nothing below
changes a test, family size, reference or endpoint of AB1, AB2 or AB4.

* How the registered families are computed: scripts/ablations/llm_tests.py
  reads the RTX run files from the working tree when a merge has put them
  there, otherwise through git from a pinned commit of origin/soumitra-leg2
  (now 7fd5085; moved forward by a commit of the script when AB4 lands), and
  records each file's source, commit and sha256. It stops if AB2's nine run
  files differ from results/ablations/rtx/AB2_move.sha256. The branch is not
  merged into anirudh-ablations; Diya merges both. spearman_trend, aucs,
  policy_level and N_PERM are unchanged from 5abbd20 (AB4); a test keeps them
  so, and the source digest of spearman_trend is recorded beside the results.
* The scale trend, which AB-P names without a statistic: the Spearman
  correlation of model-size rank (0.5B < 1.5B < 3B) with ILI held-out AUC over
  30 + 30 + 30 values, two-sided permutation p (spearman_trend, 100,000
  permutations, seed 0), as the KL and steps trends.
* Pairing for AB4's exploratory addendum 3 analyses: policy s is the one
  trained at seed 100 + s and deployed at seed s (leaguetst/architect/runner.py),
  matched across the three separate steps items; they run only when all three
  hold the same ten deployment seeds.
* After the deadline, an arm finished in time if its queue status line
  (DONE ... rc=0 in results/logs/l4_queue_status.txt or ab4_queue_status.txt)
  is at or before 28 Nov 23:59 ET, otherwise if the last commit of its files
  is; an arm with neither counts as not run.
* Completeness as AB2 defines it (30 distinct seeds per prompted table; every
  policy deployed or stopped by the on-policy check). Until every arm is
  complete or 28 Nov 23:59 ET has passed, the family tables are labelled
  provisional and the missing tests count as not rejected (p = 1): a
  provisional rejection cannot be undone by the missing tests, a
  non-rejection can. After the deadline the AB1 rule applies as written.
* Blinding: the AB2 numbers are not pushed while AB4 runs, because AB2's
  ABL_P_ref_local and ABL_G_ref_local are also levels of AB4's steps trend.
* Which arm is the registered one: an arm counts only if its runs carry the
  item's method, backend local with one job per GPU, the registered model
  revision, no duplicate (method, seed), and commits that are clean, descend
  from the item's registration (c2dda8d for AB2, 15db163 for AB4) and hold the
  registered launcher (3919d683); for transfer items also the ten frozen files
  at those commits, compared with the digests of main's docs/e4_rerun.sha256 at
  a1751ae, never with the run commit's own copy (AB1), and training records with
  the item's steps, KL weight, learning rate 1e-4, league rivals, ETTh1 source,
  the 1.5B revision and seeds 100 to 109. An arm that fails any of these is not
  the registered arm and counts as not run; the reason is reported. A working-
  tree copy that differs from the pinned commit stops the script. The results
  stay provisional while the pin is not the local tip of origin/soumitra-leg2.
  After the deadline they are final only when the pin is that tip as fetched
  after the deadline: FETCH_HEAD must list soumitra-leg2 at the tip and be
  dated after 28 Nov 23:59 ET.
* The finished-in-time rule is conservative: an arm committed after the
  deadline without a DONE line counts as not run even if it finished in time,
  and the AB4 queue writes DONE only when errors.jsonl is empty, so an arm
  with an on-policy stop relies on its commit time. Soumitra is asked to
  commit results/logs/ab4_queue_status.txt with the runs.
* Descriptive only, no tests, and only for arms that pass the checks: the ILI
  RevIN-off share of the lookups of every RTX arm (as AB3 addendum 4 defines
  it for the Mac runs); ABL_P_ref_local against the Mac reference
  ABL_P_ref_mps (30 shared seeds) and against E3's ten A10 searches, on the
  same seeds; AB2's ETTh1 tables of the prompted RTX arms; search diagnostics
  (lookups, repeat, repaired and invalid rates) and training diagnostics of the
  RTX items; the GPU name per arm (AB1).
* Report: in docs/ablations.md the registered RTX families come before the Mac
  arms, which stay exploratory beside them, whether or not they agree (AB4).

## Amendment AB4 (2026-11-26, Diya's side, before any run of the items below)

Revised the same day after the critic's and the verifier's reviews, before
any run. Critic's verdict: docs/verdicts/AB4_registration.md.

What existed. No run of ABL_P_anon_local, ABL_P_repair_local,
ABL_G_steps30_local or ABL_G_steps120_local exists in git; Soumitra confirms
in his launch commit that results/runs/llm_local/ holds none of them, and
that his side computed no AUC, regret or test of any AB2 item (or names what
it computed). No registered AB-P or AB-G test has been computed on the RTX or
on Modal. The same tests were computed, exploratory, on the Mac (AB3), and
Anirudh saw their values. The author opened no Mac result file and no search
result of the AB2 items (of the AB2 records it read counts and settings
only), but read parts of AB3 addenda 3 and 4 and the Mac commit messages,
which describe the Mac step analyses qualitatively. The author has also seen
the E4 ILI results through the J3 re-score; the J2 league arm against E3
prompted Qwen is the 60-against-0 analogue on another card.

* Why, and why these references. AB1 gave ABL_P_ref, ABL_P_anon,
  ABL_P_repair, ABL_G_steps30 and ABL_G_steps120 to Anirudh on Modal. He did
  not launch them (AB3, 25 Nov 00:58 ET, before his Mac results), and they
  are never launched anywhere. docs/LEG2_anirudh.md and docs/LEG2_soumitra.md
  (committed 24 Nov in 7c2cb76, before any ablation result) send them to
  Soumitra's RTX queue with the local references, and the shared rule above
  (an arm and its reference run on the same backend and code digests) and
  AB1 ("local references serve only local arms") force those references. The
  J2 league arm ran on A10 and A10G cards (AB1), so it leaves the step trend
  and stays in the descriptive hardware check. Modal could not have run them
  anyway: about $8.15 of free credit (AB2) against about $11 and $13 plus $5.
* Items, on the AB2 card (NVIDIA GeForce RTX 4080 Laptop GPU), one job at a
  time, queue scripts/ablations/run_wp3_rtx_queue.sh, sha256 dc08a6404b4ffd9aad6af81bb206a40f2314d14b981677422dd9a25752b86e12,
  in this order:

| Item | Table | Command (scripts/ablate_llm.py ... --per-gpu 1) | Method |
|---|---|---|---|
| ABL_P_anon_local | ILI | prompted --dataset ILI --seeds 30 --model Qwen/Qwen2.5-1.5B-Instruct --anonymous | qwen_prompted_anon_1.5b_local |
| ABL_P_repair_local | ILI | the same with --no-constrained in place of --anonymous | qwen_prompted_repair_1.5b_local |
| ABL_G_steps30_local | ILI | transfer --source ETTh1 --target ILI --arms league:10 --steps 30 | grpo_league_from_ETTh1 |
| ABL_G_steps120_local | ILI | the same with --steps 120 | grpo_league_from_ETTh1 |
| ABL_P_anon_local | ETTh1 | as on ILI, --dataset ETTh1 | qwen_prompted_anon_1.5b_local |
| ABL_P_repair_local | ETTh1 | as on ILI, --dataset ETTh1 | qwen_prompted_repair_1.5b_local |

* Everything else as AB2: launcher scripts/ablate_llm.py unchanged (sha256
  3919d683..., commit 79977de), pins, packages, search seeds 0 to 29,
  training seeds 100 to 109 deployed at seeds 0 to 9, budget 100, the E4
  recipe apart from the steps, and the hand-stop, stale-lock, retried-run,
  completion, relaunch and per-table rules. The queue takes the AB2 queue's
  lock, refuses unless HEAD contains AB4 and the run-path code (leaguetst/,
  the launcher, llm_local.py, requirements-llm.txt) equals the AB2 commit
  c2dda8d, and logs the card and driver at start.
* Deadline for these arms: 28 Nov 18:00 ET. The queue starts no job after
  it and stops a running one at it; an arm unfinished then counts as not run
  (AB1). This leaves 18:00 to 23:59 ET for the analysis and the push, so the
  owner's 28 Nov 23:59 ET deadline for all teammate work stands.
* Where records live. results/ablations/rtx/<item>/<table>/, with any
  errors.jsonl and a retried.txt naming retried policies (one run name per
  line, written in the item's bring-back commit, never edited later). The
  queue copies the record files there after each item. In this commit the
  nine AB2 items move there with git mv, contents unchanged, from
  results/search/<item>/ and (training.jsonl) results/runs/<item>/ILI_T24/:
  AB2 registered results/runs/llm_local/, and docs/LEG2_soumitra.md L4 told
  Soumitra to copy records into results/search/, which scripts/picks.py and
  scripts/e5_referee.py read in full (docs/ISSUES.md, 25 Nov). No committed
  pick, K4 or E5 output was written while they were there. Their digests
  are frozen in results/ablations/rtx/AB2_records.sha256.
* References and tests, replacing AB2's Holm bullet for these arms. AB-P on
  ILI held-out AUC, Holm over 3: anon against ABL_P_ref_local, repair against
  ABL_P_ref_local, the scale trend (as AB2). AB-G on ILI held-out AUC, Holm
  over 2: the step trend with levels 0 (ABL_P_ref_local on ILI, 30
  searches), 30, 60 (ABL_G_ref_local) and 120, and the KL trend (as AB2).
  The tests are those defined above (AB-G, AB-P); trends are two-sided.
* Failures. Policies stopped by the on-policy check have no value and are
  left out of a trend (A26). Retried policies stay in it as they finished
  (AB1, AB2, A29). Beside each trend with a stopped or retried policy, every
  such value is set to the lowest and, separately, the highest value
  observed in that trend. These fills illustrate; they are not bounds.
  leaguetst/sensitivity.py is not used: it needs an arm under test, which a
  two-sided trend does not have. A trend with a level of fewer than two
  values is not run.
* Dependence (found in review, before any step arm runs). Training has no
  step-dependent schedule (constant-rate AdamW seeded by the training seed,
  leaguetst/architect/llm.py), and the levels share training and deployment
  seeds, so the 30-step policy of a seed is, up to GPU nondeterminism, a
  prefix of its 60- and 120-step policies. The registered step-trend p is
  then anti-conservative; it and its Holm decision are reported as
  registered, with this caveat. Registered secondary analyses, policy as
  unit, no Holm: (i) each policy's mean AUC over the trained levels it
  completed against the 30 untrained searches (common.compare); (ii) per
  policy with all three trained levels, the Spearman correlation of AUC
  with 30, 60 and 120 steps, exact two-sided sign flip over policies; (iii)
  diagnostic, the share of each 30- and 120-step policy's first 30
  training-log rows equal to the 60-step log of the same seed. The report
  calls the step result a dose-response only if (ii) has the same sign as
  the registered trend and its p is at most 0.05; otherwise, if (i) shows a
  difference, it says trained policies differ from the untrained model. The
  KL levels share seeds too (at step 1 the update does not depend on beta);
  with balanced levels this makes that test conservative, and the report
  says so.
* Code. scripts/ablations/llm_registered.py, sha256 0c101110afa8a46e0afd2fc831f6aec5822b257ee088c2cae1f819a4b70e583e (tests in
  tests/test_llm_registered.py), computes both families with common.compare
  (sha256 46aef3c196864a1f835505e58e2b1bef22940ca03219bb60887514039efa310b) for the pairs and, for the trends,
  llm_tests.spearman_trend (scripts/ablations/llm_tests.py,
  sha256 08c72a4c46dded669ebff913a45887ffe215caed24d10005fd27f808b34e9239; 100,000 permutations, seed 0, the observed
  labelling counted), the function of the Mac analysis. It checks every
  record's card, backend, pin, and commit (descending from AB2, and
  containing AB4 for the AB4 arms), and the frozen AB2 digests, per arm.
* When, enforced by the script. The families are computed once: when
  --check shows all 15 arms complete, or with --final only after 28 Nov
  18:00 ET (missing arms then count as not run, AB1; an unfinished ETTh1
  table does not make its ILI table not run, AB2). The script refuses
  --final before the deadline, refuses if results/ablations/LLM-registered.json
  exists, refuses on uncommitted records or code, refuses if common.py or
  llm_tests.py differ from the digests above, and stamps the time. No AB-P or
  AB-G value is computed before then, including the scale and KL trends,
  whose arms are already complete.
* Verification. A verifier re-scores both families with its own script,
  committed before llm_registered.py is run, and a critic attacks the
  result. If a bug is found after the run, the fix is a dated amendment, the
  families are recomputed once, both outputs are kept, and the report
  discloses it.
* Hardware check, descriptive. ABL_G_ref_local against the J2 league arm, as
  AB2. ABL_P_ref_local against Modal ABL_P_ref cannot be made (ABL_P_ref
  never ran); the E3 A10 prompted runs on the shared seeds are shown instead,
  labelled as not the registered check (E3 predates the pins).
* Anirudh's Mac items (AB3) stay exploratory. They are never pooled with
  these arms and never replace one.
* Report disclosure, fixed now: "The RTX AB-P and AB-G arms were registered
  on 26 Nov (AB4), after one author had analysed exploratory Mac runs of the
  same questions (AB3), and after the E4 results, which include an A10 and
  A10G analogue of the 60-step level, were known. Arms, references and tests
  follow rules written on 24 Nov before any ablation result; AB4 fixed the
  analysis code, the failure handling and the secondary step analyses. The
  Mac runs are exploratory and never pooled."

## Amendment AB6 (2026-11-27, Diya, before any AB-P or AB-G value is computed by this author, who has read none)

Two texts headed "Amendment AB4" register ABL_P_anon_local, ABL_P_repair_local,
ABL_G_steps30_local and ABL_G_steps120_local: Soumitra's (15db1631, 2026-11-26
01:32 ET; move addendum 7fd5085f, 01:38 ET) and Diya's (2ab29963, 17:21 ET,
written on main without knowledge of the first). The runs followed Soumitra's:
queue scripts/ablations/run_ab4_queue.sh, QUEUE_START at 15db1631 (01:32:52 ET)
and, after a laptop shutdown, 7fd5085f (05:21:14 ET); six jobs DONE rc=0,
QUEUE_END 18:25:15 ET, 26 Nov (results/logs/ab4_queue_status.txt).
run_wp3_rtx_queue.sh was not used. Both texts name the same items, launcher
(scripts/ablate_llm.py, sha256
3919d68337302590eda42f53ca10158ca27766bb488026b5a4fc8373c477b786), methods,
seeds, references, test statistics, Holm sizes and record paths under
results/ablations/rtx/. They differ in: the deadline (18:00 against 23:59 ET on
28 Nov; moot, every arm finished on 26 Nov); the AB2 manifest name
(AB2_records.sha256, 12 lines, contains every line of AB2_move.sha256, 9 lines);
and the llm_tests.py copy named for the trend (5abbd20, sha256
01b70835dd128001c78eceb040590b7e79ace2a17f260a3b98022cdbcd0ee0a6, against main,
sha256 08c72a4c46dded669ebff913a45887ffe215caed24d10005fd27f808b34e9239).
git diff 5abbd20 HEAD on that file touches only the module docstring and
registered_source(); spearman_trend, policy_level, STEP_LEVELS and N_PERM are
unchanged, and common.py
(46aef3c196864a1f835505e58e2b1bef22940ca03219bb60887514039efa310b) is identical
in both. No difference changes a test, family, reference, endpoint, seed or
record.

Resolution. For these four arms the two AB4 texts are one registration: on a
run-time rule Soumitra's governs (it predates every run); on analysis Diya's
governs (it alone fixes the analysis code by digest before any value existed).
scripts/ablations/llm_registered.py (sha256 0c101110afa8a46e0afd2fc831f6aec5822b257ee088c2cae1f819a4b70e583e, unchanged since 2ab29963) is
the computation of record and runs once, unchanged, without --final, since
--check shows all 15 arms complete. Its registered check "commit containing
AB4" is the heading "## Amendment AB4" in docs/prereg_ablations.md at the run
commit; 15db1631 and 7fd5085f satisfy it, and no run commit descends from
2ab29963. The verifier's blind recomputation (results/ablations/verify_rtx/,
committed before this run) and scripts/ablations/llm_rtx.py (AB5,
results/ablations/LLM-rtx.json) are the independent re-scores Diya's AB4
requires; scripts/ablations/rtx_tests.py (e6926d86, 18:44 ET, after the runs)
is a third re-score whose output is not yet committed. All are compared to the
record value by value once it exists; a disagreement is reported as found; the
record is recomputed only if a bug is shown, by a dated amendment, both
outputs kept. No record file is edited. Decided by a two-advocate arena with a
judge on 27 Nov (docs/verdicts/arena_AB6_2026-11-27.md).

### AB6 addendum 1 (2026-11-27, Diya, after the critic's review of AB6; after the record was computed)

Correction of fact, asked for by the critic (docs/verdicts/AB6.md). Diya's AB4
(2ab29963, 26 Nov 17:21 ET) was committed after five of the six AB4 jobs had
finished (DONE lines 02:09, 04:01, 05:36, 07:19 and 11:29 ET; the sixth,
ABL_G_steps120_local, finished 18:25 ET; results/logs/ab4_queue_status.txt).
Its "What existed" paragraph ("No run of ... exists in git") was therefore wrong
about the runs, though true of git (nothing was pushed before 18:44 ET), and
its author had seen no value. The registered secondary step analyses (i) to
(iii) and the reading rule of 2ab29963 were thus registered after the runs and
before any value was read by their author; they stay labelled as registered
secondary analyses with this caveat. Nothing else in AB4, AB5 or AB6 changes.

## Amendment AB7, part 1 (S1): equivalence bounds for registered nulls (2026-11-28, Anirudh, before results/ablations/TOST.json exists)

Status: secondary and post hoc. Proposed by the strategy scout (docs/strategy_scout_2026-11-27.md, section 3, row S1)
after every registered result had been seen. It adds no new runs, no new endpoint and no new claim; it re-reads the
registered nulls ("not rejected") against a fixed margin so that each carries a bound. Nothing here is, or can
become, an RQ1 claim or a claim under CLAUDE.md rule 6 (Welch t intervals, no paired block-bootstrap interval, no gate).

What a result means. A row is "bounded" when the method's mean is shown to lie within one pooled seed SD of its
comparator's mean at that budget. It does not mean the two perform the same; it means the difference, if any, is
inside the noise floor as A18 measures it. A row that is not bounded is not evidence of a difference: it says the data
cannot place the difference inside the margin, and the row's "margin needed" says how much wider the margin would
have to be.

Comparisons (fixed; the S1 list, nothing added or removed after the file exists).
(a) Picks against random search on the fresh seeds 4001 and 4002: every method that has a committed `vs_random` test in
    results/picks/ILI_T24_analysis.json and results/picks/ETTh1_T336_analysis.json, at budgets 25, 50 and 100, both
    tables, on the same seed-level fresh-seed validation MSE that scripts/picks.py analyze gathered (the incumbents of the
    E3 and E4 runs under results/search/, scored by the PICK rows of results/ledger.jsonl); the per-cell n is checked
    against the committed analysis file and the script stops on any mismatch. 36 rows per table, 72 in all.
(b) ILI held-out AUC over budgets 1 to 100, pooled seed-SD units, from common.by_seed exactly as every other analysis
    reads it: E4 league (grpo_league_from_ETTh1) against none (grpo_none_from_ETTh1), against the portfolio
    (portfolio_from_ETTh1) and against warm-started TPE (tpe_warm_from_ETTh1), all from results/search/E4/ILI_T24/*_runs.jsonl;
    and E3 prompted Qwen (qwen_prompted) against random, from results/search/E3/ILI_T24/cpu_runs.jsonl and
    qwen_prompted_runs.jsonl. 4 rows.

Margins (fixed in this commit, before any TOST value is computed; never tuned).
* Picks: one pooled seed SD of best validation MSE per table, the A18 anchor, exactly as leaguetst.search.replay
  Table.seed_sd computes it from the E1 ledger rows (the unit every regret in docs/ablations.md uses). Its published
  roundings are ILI 0.0098 and ETTh1 0.0132 (docs/ablations.md AB-N and ST robust; docs/STATE.md). The script
  carries these roundings as constants (PICK_MARGIN_EXPECTED) and refuses to run when the computed anchor does not round
  to them, so the margin cannot drift between this registration and the computation. The margin used is the exact
  Table.seed_sd value and is written into the output.
* AUC: one pooled seed SD. AUC is already in pooled-SD units, so the margin is 1.0 (AUC_MARGIN_SD).

Statistic. Two one-sided Welch t tests on the difference of means (TOST): H0_lower, diff <= -margin; H0_upper,
diff >= +margin; each at alpha 0.05; the TOST p is the larger of the two one-sided p values and the row is bounded
when p <= 0.05, which is the 90% Welch interval lying inside (-margin, +margin). Deterministic; no permutation. Per row
the file records: n, means, SDs, the difference, the 90% Welch interval, the margin, the two one-sided p values, the
TOST p, the decision, and "margin needed" (|difference| plus the 90% half-width, the smallest margin at which the row
would be bounded) with its ratio to the margin. For the picks the difference and the margin needed are also given in
SD units.

Holm. Over all rows of group (a) (72 rows, both tables together) and, separately, over all rows of group (b) (4 rows),
on the TOST p values; reported beside the unadjusted decision as a conservative reading, not as the primary one.

Output. results/ablations/TOST.json, written by scripts/ablations/tost.py through common.write_json, with
common.provenance (git hash, script sha256, package versions, input digests: results/ledger.jsonl, the two picks
analysis files, the E3 and E4 run files named above) and a status field reading: "post hoc (S1 of
docs/strategy_scout_2026-11-27.md); margins anchored to the A18 pooled seed SD; registered by amendment AB7 before this
file was computed". scripts/ablations/report.py renders it in a section after the ST power section (tost_section);
until the file exists that section says it has not been computed. Unit tests: tests/test_tost.py (synthetic values and
a toy table only; no real data was read while writing the script).

Order of events. This amendment is committed first; the script runs once afterwards, on that commit, and its output is
committed with it. The script refuses to write when scripts/ or leaguetst/ has uncommitted changes.

Script of record: scripts/ablations/tost.py, sha256 6817bd189aca1e4658a308cb6f1461e923b67723fd247151f2bba1a05ad1b662 at the commit of this amendment. Any later change to the
script, the margins or the comparison list is a new dated addendum, both outputs kept.

## Amendment AB7, part 2 (S2, S3, S4): CPU replay arms (2026-11-28, Anirudh, before any run)

Source: docs/strategy_scout_2026-11-27.md, section 3 rows S2, S3, S4, and section 2 (piBO, arXiv 2204.11051;
Rodrigues and Egele as cited from the 26 Nov reports). Script of record: scripts/ablations/ab7_arms.py,
sha256 686e9334acbbc70e093cf152ca8540185751dfc0fdf995d45cc7ad96fe0a6b37 (the committed digest; the run refuses a dirty tree, as llm_vs_baselines.py does).
Tests: tests/test_ab7_arms.py, on a synthetic full-size table only. Output: results/ablations/AB7-arms.json
(per-arm per-seed AUC and pick values, comparisons, mean with t interval per arm, provenance with the sha256
of the prior file and of E3's committed ILI runs) and the run records results/ablations/AB7-arms/ILI_T24.jsonl.
Nothing is written under results/search/. The report renders the file through report.ab7_section().

Common frame. Every arm is a method with the signature of E3's CPU methods, replayed by common.replay through
leaguetst.search.replay.Oracle on the E1 ILI_T24 table (3 seeds per config), budget 3,000 epochs (100 full
runs of 30), the charging rule of A6 (every distinct lookup charged once; a run stops when the next charge
would pass the budget), seeds range(30) as E3 and AB-X. random and tpe are re-run in this file as the
references so every comparison shares the oracle's common random numbers; the file also records, as a check,
the largest per-seed AUC difference between these re-runs and E3's committed cpu_runs.jsonl (expected 0).
ETTh1 is not run: it has one seed per config, so the reseed arm is undefined and every endpoint is in-sample.

Endpoints. (1) ILI held-out AUC: mean regret of the incumbent over budgets 1 to 100 in pooled seed-SD units,
E3's endpoint (common.by_seed), with one change that matters only for the reseed arm: the incumbent is scored
on the table seeds the run never saw (the drawn seed and, after a reseed, the second seed are both left out,
so a reseeded pick is scored on the third seed). For every other arm this equals common.by_seed exactly
(tested). (2) The pick at budget 100: the same held-out regret at 3,000 epochs. Both lower is better.

Arms and parameters (fixed here; none may be tuned after a run).

* reseed (S2, "reseed the incumbent"): random search for k = 40 distinct configs; then a second table seed
  for the top m = 10 by observed value, each charged 30 epochs regardless of early stopping (a conservative
  charge); the incumbent is thereafter the best 2-seed mean. The remaining budget is spent as random search
  on new configs, each trained once, and a new config whose single-seed value beats the incumbent's 2-seed
  mean is reseeded at once (same charge); configs with one seed never become the incumbent after the first
  reseed. The second seed is fixed by (run seed, config id) and is never the seed the run drew. Before the
  first reseed the arm is identical to random (same permutation, same incumbents).
* prior_random (S3a) and prior_tpe (S3b), piBO style. Prior: the per-field marginals of the configs the
  untrained Qwen 1.5B looked up on ETTh1 in E3, read from the committed
  results/search/E3/ETTh1_T336/qwen_prompted_runs.jsonl (method qwen_prompted, 10 runs; the charges column,
  one count per charged config; raw proposals are not stored, so repeats and invalid proposals are not
  counted), Laplace-smoothed with alpha = 1 over the ILI space's domains; the file's sha256 is recorded in the
  output. Weight of a config: prod_fields prior(field)^(beta/n), beta = N/10 = 10 with N = 100 configs, and
  n the 1-based index of the evaluation about to be made (piBO's schedule; n = 1 for the first draw).
  prior_random draws each unseen config with that weight (uniform over the feasible set otherwise).
  prior_tpe: the 10 start-up configs are drawn as prior_random draws them; afterwards optuna's multivariate
  TPE proposes as in E3's tpe() (same repair of an infeasible or repeated proposal to the nearest unseen
  config, raw proposal discarded), with its candidate acquisition l(x)/g(x) multiplied by the same factor
  (PriorTPESampler, a subclass overriding _compute_acquisition_func; the prior re-ranks the 24 candidates TPE
  draws from l(x), as piBO re-weights EI over its candidates). No leaguetst/ code is changed; the TPE loop is
  copied from leaguetst.search.replay.tpe. Nothing calls an LLM.
* first_random and first_tpe (S4 i, Rodrigues' common first configuration): the first evaluated config of
  every run is p16s8l3h8d16f2r2n1i (patch 16, stride 8, 3 layers, 8 heads, d_model 16, ff_ratio 2, dropout
  0.2, RevIN on): the field-wise median of the space (element len//2 of each sorted domain: patch 16, stride
  half, 3 layers, 8 heads, d_model 32, ff 2, dropout 0.2, RevIN on) is infeasible at ILI_T24, and the unique
  nearest feasible config by fields changed moves d_model to 16. Implemented as portfolio([first]) and
  tpe(warm_start=[first]) from leaguetst.search.replay; the script asserts the rule still yields this id.
* epoch1_top10 (S4 ii, Egele's one epoch then top-K): rounds of K = 100 random configs screened at epoch 1
  (charged 1 epoch each, 1/30 of a run) and the best 10 by the epoch-1 value trained in full, repeated until
  the budget is spent: screened_search(k=1, group=100, promote=10, use_referee=False). The table stores
  per-epoch validation curves, so the epoch-1 value is read directly (E2's chosen k on ILI is 1).

Registered comparisons, one Holm family of 5 (common.compare: seed-level permutation p, Welch t interval,
smallest detectable difference at 80% power; common.apply_holm):
1. reseed vs random, ILI held-out AUC; 2. reseed vs random, pick at budget 100;
3. prior_random vs random, AUC; 4. prior_tpe vs random, AUC; 5. prior_tpe vs tpe, AUC.
Controls, reported with unadjusted p and intervals, not in the family and not tested as hypotheses:
first_random vs random, first_tpe vs tpe, epoch1_top10 vs random, all AUC.

Reading rule. A rejection in the family is reported as a secondary, post hoc finding about the replay table
(the K7 scope of docs/ablations.md applies). These arms were designed after the failure analysis of the main
results and can never become an RQ1 claim or change G4; a null is reported with its detectable difference.
Every value in the report comes from AB7-arms.json through scripts/ablations/report.py.

Expected cost: CPU only, no GPU, no Modal, no LLM call. On a synthetic table of the same size the eight arms
take about 0.8 s per seed together (TPE-based arms 0.2 s each, the rest under 0.02 s), so 30 seeds run in
under a minute of compute, and a few minutes of wall time with table loading.

### AB3 addendum 5 (2026-11-28, exploratory, after the AB4 and E4 results were seen)

Written after the AB3 Mac results (addenda 3 and 4), the AB4 RTX results and
the E4 results were all seen, and after the lit-scout's report
(docs/strategy_scout_2026-11-27.md, section 2 and row S6). Everything here is
exploratory and changes no registered test, family size or endpoint. Per S6 it
is registered as a new hypothesis, not a rescue: the AB3 and E4 step-trend
results stand as reported, and nothing below revises them. The arms are never
pooled with the RTX arms (ABL_*_local) or with any registered item.

* What existed. AB3 trained ten GRPO league policies (training seeds 100 to
  109) on the ETTh1 table with scripts/ablations/llm_mps.py and deployed each
  once on ILI (deployment seeds 0 to 9) at 30, 60 and 120 steps, under
  results/ablations/mps/ABL_G_steps_mps/ILI_T24/ (three run files of ten
  records and training.jsonl of ten records). The LoRA adapters of every
  policy at every checkpoint were saved under
  results/runs/ABL_G_steps_mps/adapters/ (30 directories, gitignored, present
  on the Mac that trained them). The untrained reference ABL_P_ref_mps has 30
  ILI searches (seeds 0 to 29). Addendum 4's descriptive block showed the
  trained policies' ILI lookups almost all RevIN-off (96 to 100 percent by
  level against about 55 percent untrained; the critic's report gives 98
  percent pooled), the preference that wins on ETTh1 and loses on ILI, and the
  policies worse than the untrained model on ILI (the trained-at-all
  comparison of addendum 3). The scout's section 2 names the GRPO ingredients
  the literature diagnoses in this: within-group std normalisation of a
  near-tied reward (Dr. GRPO, 2503.20783), updates on all-tied groups (DAPO,
  2503.14476), the mode-seeking reverse KL (DPH-RL, 2509.07430; EvoTune,
  2504.05108) and an absolute instead of incumbent-relative reward (CALM,
  2505.12285). AB3's update has all of them.
* Hypothesis (new, exploratory). Removing the std normalisation and the
  all-tied updates, and optionally replacing the reverse KL by the forward KL,
  changes what a policy trained on ETTh1 does on ILI: a lower RevIN-off share
  of its ILI lookups and an ILI AUC closer to the untrained model's. A null
  (same collapse, same AUC) is a valid result and says the collapse is not
  these estimator choices.
* Code. scripts/ablations/llm_mps_repaired.py imports the model work (load,
  generate, sequence_logp for the rival scores), the search episode, the
  records (environment, append, base_job) and every frozen rule from
  llm_mps.py, and carries its own copy of train() with one flag per repair,
  each defaulting to the AB3 behaviour, so with no flags the update is
  llm_mps.py's exactly (tests/test_llm_mps_repaired.py checks the default
  advantage, KL and reward formulas against llm_mps.py's). Differences from
  llm_mps.py, all of them: (1) the advantage ``own - everyone.mean()`` without
  the std division when ``--advantage centered``; (2) a step whose eight own
  rewards are all equal after the wasted fill (``np.ptp(own) == 0``; the four
  rival rewards do not enter the test) makes no update and is logged as
  skipped when ``--skip-tied``; (3) the KL term is the exact token-level
  forward KL over the trie's allowed tokens, ``sum_a p_ref(a) (log p_ref(a) -
  log pi(a))``, instead of the k3 reverse estimator on the sampled token when
  ``--kl forward``, computed by a new function (sequence_logp_full) that
  returns the masked log-softmax for policy and reference, with -inf guarded;
  (4) ``--reward incumbent`` (not used by the arms below) applies the CALM form
  ``1 + delta`` if the proposal beats the incumbent and ``0.5 delta``
  otherwise, with ``delta`` the reward minus the incumbent's reward (``-log
  min(history.values())`` taken before the history update), to own and rival
  rewards before the wasted fill; (5) ``--revin-on-deploy`` builds the
  deployment trie from the RevIN-on configs only, with the full space in the
  prompt and the full table in the Oracle (a decoding constraint, not a prompt
  change); (6) ``--steps`` sets the training length (checkpoints at 30, 60 and
  120 up to it) and ``--searches N`` deploys each policy N times with seeds p,
  p + 10, p + 20; (7) the method name carries the flags
  (grpo_league_from_ETTh1_steps30_centered_tied_mps and so on; the default set
  is tagged ab3) so no run collides with AB3's, and every run and training
  record carries the git hash, the flag set and the label exploratory. Model,
  revision, prompt, trie construction, episode rules, recipe, group size 8,
  four league rivals, LoRA r 16, lr 1e-4, beta 0.04, the 0.05 on-policy check
  (a stopped policy is reported and not retrained) and the output layout are
  AB3's; the records are read by scripts/ablations/llm_tests.py's runs_of.
* Arms, each on the same Mac with the same code as its reference, item
  ABL_G_repair_mps, ETTh1 source, ILI target, 10 policies (training seeds 100
  to 109), 30 steps, 3 searches per policy (deployment seeds p, p + 10,
  p + 20; 30 searches per arm):
  * R1 = centered advantage + skip-tied (Dr. GRPO + DAPO dynamic sampling):
    method grpo_league_from_ETTh1_steps30_centered_tied_mps.
  * R2 = R1 + forward KL (DPH-RL, EvoTune):
    method grpo_league_from_ETTh1_steps30_centered_tied_fkl_mps.
  * R0 (deploy-only, no training) = the saved AB3 adapters at 30 steps
    deployed on ILI with the RevIN-on decoding trie, 3 searches per policy:
    method grpo_league_ab3adapters_from_ETTh1_steps30_revin_mps. It tests the
    decoding constraint on the policies that already collapsed; each record
    carries the adapter's sha256. It is the one arm whose policies are AB3's.
* References, same Mac, same code: the untrained prompted reference
  ABL_P_ref_mps on ILI (seeds 0 to 29, which contain every deployment seed
  above) and AB3's grpo_league_from_ETTh1_steps30_mps (seeds 0 to 9, the same
  policies at the same step with one search each). R1 and R2 differ from the
  AB3 arm in the flags only, and by the two extra searches per policy.
* Analysis: descriptive only, no test, no p value, no claim. Per arm: mean ILI
  AUC with a 95 percent interval over the 30 searches (and the policy-level
  mean over 10 policies, since a policy's three searches are dependent), the
  RevIN-off share of lookups as addendum 4 defines it, lookups and repeat,
  invalid and skipped-step rates, and the paired difference to the AB3 arm and
  to the reference on the shared deployment seeds. Units stay as in addendum
  3: policies for anything trained, search seeds for the reference. Written by
  the committed analysis code into the exploratory block of the report, never
  into a registered table, and never pooled with the RTX arms.
* Budget and outputs: about 4.5 Mac-hours by AB3's measured rate (training.jsonl
  and the run files of ABL_G_steps_mps: about 305 s for the first 30 steps of a
  policy, about 88 s per ILI search): R1 and R2 about 1 h 45 min each (10 x (305 s
  + 3 x 88 s) plus loading), R0 about 50 min (30 searches). One job at a time
  (peak memory about 29 GB), in the order R0, R1, R2, from one queue started on the
  commit of this addendum. Every run writes under results/ablations/mps/ABL_G_repair_mps/ILI_T24/
  and adapters under results/runs/ABL_G_repair_mps/adapters/. Nothing is
  written under results/search/ or to the ledger.
* Step size. The centered advantage is in reward units (-log validation MSE), so
  its magnitude differs from the std-normalised advantage's (about 1): R1 and R2
  change the effective step size as well as the estimator, and a smaller collapse
  could be smaller learning. training.jsonl records advantage_abs_mean and the
  ETTh1 reward per step for every policy; the report gives them beside each arm's
  ILI result, and a policy whose ETTh1 reward does not rise is read as "did not
  learn", not as "did not collapse".
* What this cannot show: with one source table and one target the arms cannot
  separate a repaired estimator from luck of ten training seeds; a difference
  here motivates a registered arm (prereg_E4 A31 form, GPU, Holm) and is not
  itself evidence for RQ1 or RQ3.

Launch (Mac, LLM venv, from the repo root; each relaunch keeps finished
policies and searches):

    .venv-llm/bin/python scripts/ablations/llm_mps_repaired.py steps --source ETTh1 --target ILI --policies 10 --steps 30 --searches 3 --advantage centered --skip-tied --item ABL_G_repair_mps
    .venv-llm/bin/python scripts/ablations/llm_mps_repaired.py steps --source ETTh1 --target ILI --policies 10 --steps 30 --searches 3 --advantage centered --skip-tied --kl forward --item ABL_G_repair_mps
    .venv-llm/bin/python scripts/ablations/llm_mps_repaired.py deploy-only --source ETTh1 --target ILI --policies 10 --level 30 --searches 3 --revin-on-deploy --item ABL_G_repair_mps

### AB3 addendum 6 (2026-11-28, exploratory, after the critic's review of addendum 5; while R0 runs, before any of its outputs or R1's or R2's was read)

Written after a critic's review of addendum 5 and while the queue of addendum 5 runs (started on its commit,
cdcebdfe, in the order R0, R1, R2). When this was written no output of item ABL_G_repair_mps had been opened,
listed or read: nothing under results/ablations/mps/ABL_G_repair_mps/, results/runs/ABL_G_repair_mps/ or
results/logs/repair_*. The author had read addendum 5, scripts/ablations/llm_mps_repaired.py, llm_mps.py,
llm_tests.py and report.py, and AB3's committed Mac outputs (ABL_G_steps_mps, ABL_P_ref_mps and
results/ablations/LLM.json, already reported). Nothing below changes what the queue runs. Everything here is
exploratory and changes no registered test, family size or endpoint; it adds one CPU reference and the analysis.

* Step size: the caveat of addendum 5 is wrong and is replaced by this one. Addendum 5 said the centered
  advantage changes the effective step size, so that a smaller collapse could be smaller learning. The update is
  AdamW (lr 1e-4) after the gradient norm is clipped at 1.0 (llm_mps.py train(), copied in
  llm_mps_repaired.py). Adam divides each update by the running RMS of the gradient, so a common scale on the
  whole loss mostly cancels (exactly for a constant scale, apart from eps 1e-8 and the clip), and both KL terms
  have zero gradient at the base model: the first updates of R1 and R2 are policy-gradient steps of about AB3's
  size whatever the scale of the advantage. What the scale changes is the balance inside the loss
  -A log pi + beta KL. Divided by mean |A|, the policy-gradient term keeps unit weight and the KL weight becomes
  the effective beta, beta / mean |A|. AB3's std-normalised advantage has mean |A| of order 1 (at most
  sqrt((8 + r) / 8), r <= 4 rivals), so its effective beta is about the nominal 0.04. The centered advantage is
  in reward units (-log validation MSE): ETTh1 configs differ little in reward, while a wasted proposal is
  filled with the group minimum minus 1, so mean |A| moves with the waste rate and can be far below 1, making
  the KL possibly tens of times stronger. Consequences: (a) R1 is Dr. GRPO and DAPO's skip together with a much
  stronger reverse KL, not the estimator change alone, and a smaller collapse in R1 can be policies held near
  the base model by the KL; (b) R2 against R1 swaps the KL type under that same strong weight, so it does not
  say what the forward KL would do at AB3's weight; (c) Adam's normalisation runs across steps, so a step whose
  |A| is large against the run's recent steps moves more than one whose |A| is small, a weighting AB3's
  per-step standardisation did not have; (d) the tied test sees the own rewards after the wasted fill, so a
  tied group is in practice one whose eight proposals were all wasted (repeats or invalid): AB3 updated on such
  a group (with rivals, a uniform negative advantage on the eight repeated samples; without rivals, A = 0 and a
  KL-only step), R1 and R2 make no update. An update of R1 or R2 always has mean |A| > 0, since its own rewards
  are not all equal.
  * Pre-specified reporting: per update, mean |A| (advantage_abs_mean, logged by llm_mps_repaired.py) and the
    effective beta, beta / mean |A|; per policy, its median over the updates; per arm, the median and range
    over policies; per step (1 to 30), the median over policies of the KL, mean |A| and effective beta, and the
    mean repeat and invalid rates, beside AB3's first 30 steps.
  * What AB3 logged. AB3's training.jsonl rows carry step, episode, loss, kl, reward_mean, invalid_rate,
    repaired_rate, repeat_rate, unique_rate, rivals, best_in_history, onpolicy_gap, onpolicy_mean,
    training_epochs, seconds and driver_gb: not the advantage, and not the group's rewards (only the mean of
    the valid own rewards), so AB3's mean |A| can be neither read nor rebuilt. What can be compared: (i) the KL
    per step and per policy, with the same estimator for R1 (the k3 estimate of the reverse KL on the sampled
    token, averaged over the completion's tokens; R2 logs the exact forward KL, see the manipulation check);
    (ii) a bound: for the std-normalised advantage over n = 8 + r rewards the squared advantages sum to n
    (population SD), so the eight own advantages have mean A^2 <= n / 8 and mean |A| <= sqrt((8 + r) / 8): 1 at
    r = 0 and 1.22 at r = 4, r logged per step. AB3's effective beta is therefore at least
    beta / sqrt((8 + r) / 8) = 0.033 at r = 4. That is a floor only: the logs give no ceiling (a step whose own
    rewards sit at the group mean has |A| near 0). The report gives R1's and R2's measured effective beta
    against the nominal 0.04 and AB3's floor, and the KL both logged; rebuilding AB3's |A| would need a rerun of
    AB3's update with the advantage logged (llm_mps_repaired.py with no flags logs it), which is not part of
    this addendum.
* R0 is an oracle diagnostic, and it gets a RevIN-on reference. R0's decoding trie keeps only the RevIN-on
  configs, a restriction chosen with knowledge of the target table: the RevIN-on half contains ILI's best
  config, and the best RevIN-off config has regret 1.03 SD (addendum 4). R0's RevIN-off share is 0 by
  construction (any other value is a bug) and is not an outcome, and its only references in addendum 5
  (ABL_P_ref_mps, AB3's steps30) are unconstrained, so any gain of R0 over them may be the restriction itself.
  * Reference (new, CPU, $0): random_revin_on, E3's random search restricted to the RevIN-on configs of the ILI
    table: leaguetst.search.replay.random_search through common.replay and run_method, search seeds 0 to 29
    (E3's seeds, which contain R0's deployment seeds p, p + 10, p + 20), E3's budget of 100 full runs
    (common.MAX_EPOCHS, 3,000 epochs), E3's observation-noise rule, the Oracle and the scoring on the full ILI
    table: held-out AUC over budgets 1 to 100 in pooled seed-SD units (common.by_seed), regret against the full
    table's best config. Script scripts/ablations/revin_on_reference.py, sha256 9dafdc364cd096f5e01a4714383fcf97c302e3fde1cc351a9ba1213101d23dbe; it writes
    results/ablations/revin-on-random.json and results/ablations/revin-on-random/ILI_T24.jsonl, refuses a dirty
    tree and refuses to run until this file carries its sha256. It has not been run on the real table (tests on
    a synthetic table only: tests/test_revin_on_reference.py).
  * What R0 is read for: R0 minus random_revin_on per policy (the policy's mean over its three searches minus
    the reference's mean over the same three seeds, n = 10) and per search (n = 30; equal seeds share the
    Oracle's draws), t intervals, no test. That difference, not R0 against the unconstrained references, is
    what R0 says about the AB3 policies inside the RevIN-on half. R0 against ABL_P_ref_mps and AB3's steps30 is
    still reported, labelled as including what the restriction buys.
* Manipulation check and updates. Addendum 5's "a policy whose ETTh1 reward does not rise is read as did not
  learn" has no statistic, and AB-L's calibration showed the reward slope is too liberal (it rises within an
  episode for a model that does not learn). The ILI RevIN-off share cannot be the check either: it is the
  outcome, and a share near the untrained model's reads the same whether the repair worked or the policies
  never moved.
  * Statistic, from fields both AB3's and the repaired training.jsonl log: per policy, the mean of the logged
    per-token KL to the base model over its last 5 updates at or before step 30 (all of them if it made fewer;
    none, and not moved, if it made no update). For distributions near the base model both KL directions equal
    half the chi-squared divergence to second order, so one threshold serves the reverse k3 estimate (AB3, R1)
    and the exact forward KL (R2) near it; values far above it are not compared across the two.
  * Threshold, descriptive, fixed now: a policy has moved from the base model when that mean is at least 0.002
    nats per token. Basis, read for this purpose from AB3's committed training.jsonl: at step 1, before any
    update, the logged KL of AB3's ten policies is 1.1e-4 to 1.9e-4 (numerical noise between the two bfloat16
    passes: the adapter starts at zero, so the policy is the base model), and the same statistic for AB3's ten 30-step policies, all of which
    collapsed (98 percent RevIN-off at 30 steps, addendum 4), runs from 0.0076 to 0.038 (median 0.0105). 0.002
    is ten times the largest step-1 value and about a quarter of AB3's smallest. An arm passes when at least 8
    of its 10 policies have moved; a policy the on-policy check stopped counts as not moved. Reading: an arm
    that fails is read as policies held near the base model (consistent with the stronger effective KL above),
    and a lower RevIN-off share or an AUC nearer the untrained model's is not read as an effect of the repaired
    estimator; an arm that passes still differs from AB3 in the KL weight as well as the estimator, so no
    difference is attributed to the estimator alone. Each arm's median is shown beside AB3's.
  * Updates: per policy, 30 minus the tied steps skipped minus the steps whose episode had no budget left
    (they log no row in either script), with both counts, beside AB3's first 30 steps (28 or 29 updates per AB3
    policy). R1 and R2 make fewer updates than AB3 when they skip tied steps; the check is computed on the
    updates they made.
* Analysis code, committed with this addendum and before any output of R0, R1 or R2 was read:
  scripts/ablations/repair_analysis.py (sha256 36438cc1c7d7f604b3d611536beb9f9a2be9fe9e70d8357ed008632e5c3e7f8c) and repair_section() in scripts/ablations/report.py,
  wired after the Mac section; tests/test_repair_analysis.py runs it on synthetic records only, with every
  path to the pilot replaced by a trap. It was written in a separate worktree of cdcebdfe, which holds no file
  of the pilot. Per arm: mean ILI held-out AUC with a 95 percent t interval over the 30 searches and over the
  10 policies (the unit); addendum 4's RevIN-off share of ILI lookups (llm_tests.revin_off_share), pooled and
  per policy; lookups and repeat and invalid rates (llm_tests.diagnostics); updates, tied skips and no-budget
  steps per policy; mean |A|, the effective beta, the KL at the last update and over the last five, and the
  manipulation check; the paired differences to AB3's steps30 (same training seed, deployment seed p; and the
  policy's mean minus that search) and to ABL_P_ref_mps on the shared seeds (per policy and per search); for
  R0, the same against random_revin_on. Descriptive only, no p value. It writes results/ablations/LLM-repair.json
  only when every arm is complete (every policy trained or stopped by the on-policy check, every search
  present), refuses a dirty tree, and the report section reads only that file, so a report generated while
  the pilot runs shows nothing from it.
* Conditions for any sentence entering the paper (the critic's): a critic reviews the outputs
  (results/ablations/LLM-repair.json and the rendered section) before any sentence is drafted; the policy is
  the unit, n = 10 per trained arm, and the 30-search intervals are secondary; the wording is limited to
  "exploratory; motivates a registered A31 arm" (no A31 arm is registered yet), with no claim of a fix, of an
  estimator's effect, or of evidence for RQ1 or RQ3; and nothing from the pilot is compared, in text, table or
  figure, with the RTX arms (ABL_*_local) or with the baselines.

### AB7 addendum 1 (2026-11-28, after the critic's review of AB7; after TOST.json and AB7-arms.json were computed)

Status: disclosure only. Written after results/ablations/TOST.json (8a9b2b71) and
results/ablations/AB7-arms.json (f1a5b588) had been computed and read, and after a
critic had reviewed both. It changes no test, margin, comparison, Holm family,
endpoint, script or value: scripts/ablations/tost.py and scripts/ablations/ab7_arms.py,
their sha256 digests in AB7 parts 1 and 2, and both output files stay as committed.
What changes is the wording of the report and two labelled exploratory additions to it
(scripts/ablations/report.py). The values quoted below are as report.py renders them in
docs/ablations.md (sections "ST: equivalence bounds" and "AB7, part 2"); where the two
differ, the report and the results files govern.

1. How the margin's multiple was chosen (part 1). The anchor of every TOST margin, the
   A18 pooled seed SD (Table.seed_sd), is external to the data being tested. The
   multiple, one SD, is not: the strategy scout chose it after the registered
   differences and their detectable effects had been seen
   (docs/strategy_scout_2026-11-27.md, row S1, which gives as its reason that one SD is
   "reachable given detectable effects of 0.0068 to 0.0103 on ILI"). Part 1's wording
   ("fixed in this commit, before any TOST value is computed; never tuned") is true of
   the commit; the report's earlier "not chosen from these data" and tost.py's
   docstring ("external to the data being tested") claim more than that for the
   multiple. The report now says so.

2. The margins are wide (part 1). The 1.0 SD AUC margin is wider than the whole spread
   of E3's ILI held-out AUC across methods (TPE 1.14 to prompted Qwen 1.81), and it
   contains the one E3 comparison that claims a win after Holm (ILI TPE vs random at
   budget 50, about -0.47 SD of held-out regret, docs/claims/E3.json; TPE's AUC gap
   over random is about -0.38 SD), which would itself count as bounded at this margin.
   The pick margin, one pooled seed SD, is about 80% of random search's own held-out
   pick regret at budget 100 on ILI (1.24 SD in E3). A bounded row therefore rules out
   only a difference larger than one seed SD; it is not evidence of no effect. The
   report now leads its TOST section with the margin needed per row (TOST.json
   margin_ratio) instead of the bounded counts.

3. Holm is the reading for any named row (part 1). Unadjusted, 65 of 72 pick rows are
   bounded; each is a statement about that row alone. After Holm over the 72 rows, 38
   are bounded, and that is the count to use for any sentence that names a row or a set
   of rows. The report gives the counts per table and budget (for example ETTh1 at
   budget 50: 2 of 12 bounded after Holm) and states that no prompted-Qwen pick row is
   bounded after Holm. Bounded does not mean no gain: four bounded rows have a 90%
   interval that excludes zero in the method's favour (ILI pg_league at 100 and TPE at
   25; ETTh1 pg_league at 25 and pg_uniform_rivals at 25), and the report lists them
   with their Holm decisions.

4. Repeated picks share one fresh value (part 1). A pick's fresh value is one number
   per config (the mean of its runs on fresh seeds 4001 and 4002; tost.py
   pick_values, scripts/picks.py fresh_values), so search seeds that pick the same
   config contribute the same value, the n values of a cell are not independent, and
   the Welch standard error is too small: every pick interval and TOST p is optimistic
   by an amount not estimated. The report shows the distinct configs per cell, read
   from the committed run traces that picks.py scores (as few as 11 distinct configs
   among TPE's 30 ILI picks at budget 100).

5. Order of events (part 1). The amendment (c59f7689) and the commit that added
   TOST.json (8a9b2b71) are 23 s apart by commit time, and TOST.json records the
   amendment's commit as its git hash. That no TOST value was computed or seen before
   the amendment was committed rests on the author's attestation and on tost.py's
   dirty-tree guard (it refuses to run while scripts/ or leaguetst/ has uncommitted
   changes), not on an independent timestamp. Part 2 ran from its amendment's commit
   (5d4c2a8d) and was committed about 24 minutes later (f1a5b588), on the same footing.

6. The S3 prior's source (part 2). Part 2 calls the prior "the per-field marginals of
   the configs the untrained Qwen 1.5B looked up on ETTh1 in E3", and AB7-arms.json's
   definition of prior_random says "untrained Qwen's ETTh1 field marginals". The
   prior counts the lookups (the charges column) of the 10 prompted Qwen searches on
   ETTh1 in E3, and those searches had ETTh1's feedback in their context: it is what
   they looked up while searching ETTh1, not the untrained model's knowledge alone.
   860 of its 1,039 lookups (83%) have RevIN off, against 50% of random search's ILI
   lookups (uniform over the feasible set) and 55% of prompted Qwen's own ILI lookups
   (results/ablations/LLM.json). Reading of the one rejection in the family, prior_tpe
   vs TPE (+0.46 SD [+0.24, +0.67], Holm p 0.0004), stated as the reading rule asks,
   as a secondary, post hoc finding about the replay table: it reads as negative
   transfer of ETTh1's winning preference (ETTh1's best config has RevIN off; ILI's
   best RevIN-off config has regret 1.03 SD), like the cross-table portfolios'
   rejections and the GRPO arms' RevIN collapse, not as a harm of the language
   model's knowledge; it is in-table held-out AUC, against a TPE whose in-table
   advantage over random does not replicate on the fresh-seed picks; and it shows that
   a piBO-style prior decaying at beta = N/10 did not wash out against TPE within
   N = 100 configs. No arm isolates the cause. The report renders the RevIN-off shares
   from the files, describes the prior by its source and states every null with its
   detectable difference.

7. Unpaired tests under shared random numbers (part 2). The registered tests
   (common.compare: seed-level permutation p, Welch interval) treat two arms as
   independent samples, although every arm runs the same search seeds through the same
   oracle (per-seed correlation of AUC about 0.68 for reseed against random and 0.98
   for first_random against random). Unpaired by registration, they are conservative
   under these shared random numbers. The report adds paired differences with t 95%
   intervals and the per-seed correlation, computed from AB7-arms.json's seed-sorted
   per-seed lists after checking that the run records hold the same seeds for every
   arm; the column is post hoc and exploratory, has no Holm, and changes no decision
   (for example, first_random vs random is -0.06 [-0.095, -0.024] paired, an
   unadjusted control).

8. The reseed arm's scoring (part 2). Its AUC is diluted: before its first reseed, after
   40 configs, the arm is random search with the same permutation and incumbents, so
   over the early budgets its AUC equals random's. Its pick is scored on one held-out
   table seed (the third), random's on two. Its second seeds, about 12 per run, cost
   about 12% of the 3,000-epoch budget. AB7-arms.json's "summary" block scores every
   arm E3's way (common.summarise leaves out only the drawn seed), which for the reseed
   arm counts the second seed a run saw (reseed AUC 1.264 there, 1.379 in "arms"). The
   registered values are the file's "arms" and "tests"; report.py never reads
   "summary", and the report says so.

### AB3 addendum 7 (2026-11-29, exploratory, disclosure only, after the pilot's outputs and the critic's review were read)

Status: disclosure only. Written after results/ablations/LLM-repair.json (computed once by
scripts/ablations/repair_analysis.py on eccb602f, committed in 30917e5e) and its rendering in
docs/ablations.md had been read, after a critic's review of both to the NeurIPS standard, and after an
independent verifier's recomputation of the file from the raw records (every value agreed except the
one field in (f)). It changes no analysis, value, reference or threshold: repair_analysis.py (sha256
36438cc1c7d7f604b3d611536beb9f9a2be9fe9e70d8357ed008632e5c3e7f8c, addendum 6), the manipulation
check (0.002 nats per token over the last 5 updates, 8 of 10 policies), the references (AB3's steps30,
ABL_P_ref_mps, random_revin_on) and LLM-repair.json stay as committed. What changes is the wording of
the report (repair_section in scripts/ablations/report.py): a reading block, arm definitions that say
when no tied group occurred, addendum 6's mean |A| beside the registered script's, the split of |A| by
waste, the number of policies behind each per-step median, and the count of the paired intervals. Every
value it shows comes from LLM-repair.json, except addendum 6's mean |A| and the split by waste, which
report.py reads from the pilot's committed training.jsonl only when LLM-repair.json names that file
with the same sha256. The values quoted below are as report.py renders them in docs/ablations.md
(section "Repaired GRPO on the Mac") or as read from the named records; where they differ, the report
and the results files govern.

(a) Git hashes and environment. Each job records runner.git_hash() when it starts. R0's 30 run records
carry cdcebdfe (addendum 5's commit, on which the queue started; results/logs/repair_queue_status.txt,
"QUEUE_START ... git cdcebdfe"). R1's and R2's 60 run records and 20 training records carry c5f3d84a:
HEAD moved while the queue ran (addendum 6 and the critic's fixes, c3e326f0 to c5f3d84a, were committed
13:23 to 13:34 ET on 28 Nov, while R0 ran; R1 started 14:56 ET). AB3's steps30 run and training records
carry 0929d26f. The pilot's import set was determined by importing llm_mps_repaired.py (with plateau.py,
which llm_mps.py imports lazily) and listing every module loaded from the repository:
scripts/ablations/llm_mps_repaired.py, llm_mps.py, plateau.py and common.py, and leaguetst/ (architect,
eval, models, search and utils modules); its table comes from results/ledger.jsonl (runner.table_rows),
and the queue script is scripts/ablations/run_repair_queue.sh.

    git diff --stat cdcebdfe c5f3d84a -- scripts/ablations/llm_mps_repaired.py scripts/ablations/llm_mps.py \
        scripts/ablations/plateau.py scripts/ablations/common.py leaguetst/ \
        scripts/ablations/run_repair_queue.sh results/ledger.jsonl

prints nothing: no file the pilot imports or reads changed between the two hashes. The 12 files that did
change (docs, revin_on_reference.py and its outputs, repair_analysis.py, report.py and tests) are not
imported by the pilot. The same command from 0929d26f to cdcebdfe, without llm_mps_repaired.py and the
queue script (neither existed at 0929d26f), also prints nothing, so AB3 and the pilot share every other
imported file and the table.
The env record of every run and training record (R0, R1, R2, AB3's ABL_G_steps_mps and ABL_P_ref_mps)
is identical apart from its git hash: backend mps, Apple M4 Pro (MPS), macOS 27.2.1, model revision
989aa7980e4cf806f80c7fef2b1adb7bc71aa306, torch 2.15.0, transformers 5.24.0, peft 0.22.0, accelerate
1.16.0, huggingface_hub 2.4.0, numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1.

(b) Wall time. From results/logs/repair_queue_status.txt: R0 ran 12:51:38 to 14:56:43 ET on 28 Nov
(about 2 h), R1 14:56:43 to 01:02:18 (about 10 h), R2 01:02:18 to 05:48:43 on 29 Nov (about 4.8 h):
about 17 h in all, against the 4.5 h addendum 5 estimated in total (R0 about 50 min, R1 and R2 about
1 h 45 min each). The likely cause is another MLX job on the same Mac competing for memory (the pilot's
peak is about 29 GB). The records are consistent with that but do not establish it: the mean seconds
per ILI search are 249 (R0), 209 (R1) and 121 (R2) against AB3's 92 (LLM-repair.json, diagnostics), and
the training seconds per policy (training.jsonl) are 1,245 to 5,378 for R1's ten policies and R2's first
four, against 287 to 295 for R2's last six, close to addendum 5's 305. Wall time affects no value:
budgets are counted in epochs, seeds are fixed, the scripts read the clock only to log seconds, every
job exited with rc=0, and repair_analysis.py found every policy trained and every search present.

(c) The skip never acted. No tied group occurred: 0 tied skips in each of the 20 trained policies
(LLM-repair.json, skipped_tied). R1 is therefore in effect the centered advantage alone (with its
effective KL weight), R2 that with the exact forward KL, and nothing in the pilot tests DAPO's dynamic
sampling. Addendum 5's description of R1 as "Dr. GRPO + DAPO dynamic sampling" names the flags that
were set, not what acted. The report's arm definitions now say "no update on tied groups (none
occurred)" (R1) and "no tied group occurred" (R2), computed from the file.

(d) The effective-KL ratio is an upper bound. The report used to give R1's and R2's effective beta
"against AB3's floor of 0.033". AB3 did not log the advantage, so its effective weight is known only to
be at least 0.033 (addendum 6). The report now says R1's median effective beta (1.573) is up to 48
times AB3's and R2's (1.421) up to 44 times: a bound, not an estimate. Per step, the median over
policies runs from 0.162 to 3.528 (R1) and 0.201 to 3.222 (R2) over the steps resting on at least 5
policies. The weight also swings from step to step, because |A| is bimodal by waste (verifier): updates
whose group had a repeated or invalid proposal have median |A| 0.196 (R1, 120 updates; R2 0.196, 114),
and those with none have 0.018 (R1, 162) and 0.020 (R2, 166), so the effective beta is about 11 (R1)
and 10 (R2) times larger on an update without waste. This is computed by report.py from training.jsonl.

(e) The reading the paper may carry is limited by addendum 6 and the critic. The wording stays
"exploratory; motivates a registered A31 arm". The policy is the unit (n = 10), and any sentence names
the confounds above: the centered advantage came with an effective KL weight up to 48 times AB3's, the
skip never acted, and R0 is an oracle diagnostic. The paper must not say:
  * that the repairs fix or mitigate the collapse (or any synonym);
  * that Dr. GRPO or DAPO was tested (the skip never acted, and the centered advantage changed the KL
    weight as well as the estimator);
  * that the forward KL helps (the pilot has no R2-vs-R1 paired row, so it says nothing about the KL
    type, and the KL type was swapped under the inflated weight);
  * that the repaired policies learned ETTh1 (the ETTh1 reward's change from the first 5 to the last 5
    steps is about the same in all three trained arms, +0.014, +0.010 and +0.008, the drift AB-L's
    calibration shows for a model that does not learn; 3 of 10 R1 and 2 of 10 R2 policies moved less
    than every AB3 policy; moved is not learned);
  * that R0 "matches the untrained model" without the oracle qualifier (that comparison includes what
    the RevIN-on restriction buys, and no untrained run restricted to RevIN-on exists; R0's matched
    reference is RevIN-on random search);
  * any p value, "significant", or a count of signs (worse for k of n) used as evidence; an interval of
    the 14 in the paired table that excludes zero is descriptive, not a finding;
  * any comparison, in text, table or figure, with the RTX arms (ABL_*_local) or the baselines;
  * anything about RQ1 or RQ3.

(f) A deviation of the registered code from the registered text (found by the verifier). Addendum 6
defines mean |A| as "per policy, its median over the updates; per arm, the median and range over
policies". repair_analysis.py (policy_training) takes each policy's mean over its updates instead, then
the median over policies. The registered script's value in LLM-repair.json is 0.121 (R1) and 0.112
(R2); by addendum 6's definition it is 0.0257 (policy range 0.0202 to 0.0347) for R1 and 0.0284 (0.0235
to 0.1102) for R2. The two differ because |A| is bimodal (d). repair_analysis.py is registered by sha256
and is not changed. The report shows both values, labelled "registered script: median of per-policy
means" and "addendum 6's definition: median of per-policy medians". No other value is affected: the
effective beta is computed per update as addendum 6 defines it (beta / |A| per update, the median per
policy, then the median and range over policies), and mean |A| enters no other value.

(g) Per-step medians resting on few policies (verifier). An episode that has run out of budget logs no
row, so at step 15 only 7 (AB3), 2 (R1) and 3 (R2) policies logged an update. R2's per-step effective
beta of 5.05 at step 15 rests on 3 policies. The per-step table now gives the number of policies behind
each median, and a median resting on fewer than 5 policies is not to be read (the per-step range in (d)
leaves such steps out).

(h) Other checks (verifier, re-read for this addendum). No policy was stopped by the on-policy check:
there is no errors.jsonl, and the largest onpolicy_mean in the pilot's training rows is 0.0064, against
addendum 5's limit of 0.05. The adapter_sha256 in each of R0's 30 records equals the sha256 of
adapter_model.safetensors in the AB3 steps30 adapter of the same policy (10 of 10;
results/runs/ABL_G_steps_mps/adapters/, gitignored, on the Mac that trained them), so R0 deployed AB3's
own 30-step policies.

docs/neurips_checklist.md now lists addendum 5 as "complete 29 Nov; descriptive; critic-reviewed
(addendum 7)".

### AB3 addendum 8 (2026-11-29, disclosure only, wording)

Addenda 5 to 7 and scripts/ablations/repair_analysis.py (its WORDING constant, registered by sha256 in addendum 6) limit
the pilot's wording to "exploratory; motivates a registered A31 arm". The label came from the strategy scout
(docs/strategy_scout_2026-11-27.md, row S6: "prereg_E4 A31"), which named the next free amendment number at the time.
On main, A31 is now an unrelated amendment (docs/PLAN.md, "Amendment A31, 27 Nov": the K7 claims rule in
scripts/replay.py and the test registration with table_best), so the label points at the wrong text. From this
addendum on, the wording is "exploratory; motivates a future registered GPU arm (a new dated amendment to
docs/prereg_E4.md)". report.py renders the corrected wording and quotes the registered one beside it;
repair_analysis.py and results/ablations/LLM-repair.json are unchanged. No value, reference, threshold or reading
changes. Every other condition of addenda 6 and 7 stands.

## Amendment AB7 (2026-12-01, Diya's session, before any AB7 value is computed and before any E4b value is read)

Descriptive and post hoc: designed after E3, E4, K4F and the PICK reseeds were seen, from the judge's plan
(docs/novelty_plan_2026-12-01.md, T0-2 and T0-3, revised with the critic's required changes). No claim under CLAUDE.md
rule 6 rests on AB7. It carries out A3's registered but undone "noise-floor band from the table's best config on fresh
seeds" (docs/PLAN.md, A3). Nothing in E4, E4b, their registrations or their wording limits changes. Part 1 never reads a
PICK_E4B ledger row, results/e4b/search/ or results/e4b/picks/, and a test in tests/ fails if its code does. Part 2 reads
results/e4b/analysis.json only after the registered E4b analysis (T1-1) is committed.

### Part 1: headroom audit (scripts/ablations/headroom.py, output results/ablations/AB7-headroom.json)

(a) X, per table t: the mean fresh-seed validation MSE of random search's picks (ledger item PICK only, seeds 4001 and
4002; E3 random search seeds 0 to 29, picks at budgets 25 and 50 by scripts/picks.py's rule; devices reported) minus a
near-oracle level, in pooled seed-SD units (ETTh1 0.0132, ILI 0.009787, as in docs/REPORT_DRAFT.md).
Primary near-oracle: ledger item E3b, seed 3001: the mean over the 5 configs with the lowest E1 Table.true_value among
the 64 with an E3b row (same recipe). Sensitivity reading: E6 table_best, the mean, over its E6 seeds other than 2021 to
2023 (the seeds that selected it), of each seed's lowest val_curve value in epochs 1 to 30 (ledger item E6), labelled
optimistic because it has no patience-10 stop. Endpoints: budget 25, budget 50 and their mean (the E4b endpoint).
Interval: percentile bootstrap, 4000 resamples, seed 0, resampling random search's seeds and, independently, the 5
configs (primary) or the E6 seeds (sensitivity).

(b) Y, per table t: at the E4b endpoint, the range of detectable_primary_n20_sd_units over the six pairs of
results/e4b/power.json[t].pairs (the range docs/REPORT_DRAFT.md prints); at budget 25 or 50, the range of
detectable_80 divided by the pooled seed SD over the results/ablations/ST-power.json rows "<t> picks: <m> vs random
@<b>". No other row enters.

(c) Class, per table and endpoint: "exists" if X's lower end is at least the largest Y; "absent" if X's upper end is
below the smallest Y; "undetermined" otherwise, or if the primary and sensitivity readings disagree. Fixed sentences:
plan section 5, N1 (descriptive, post hoc audit).

(d) ILI in-table, held out: near-oracles draw uniformly from the top q% (q = 1, 2.5, 5) by the mean of the other two
seeds; random search is replayed on those seeds (30 search seeds, E3's noise rule, holdout_build in
scripts/ablations/plateau.py) and scored on the held seed at budgets 25 and 50, each seed held out in turn. Reported:
the simulated power of E3's permutation test at its Holm level (2,000 draws, seed 7) and the number of search seeds
needed for 80% power.

(e) Optional, only with the owner's approval and only after PICK_E4B is fetched: retrain each table's top 5 configs at
seeds 4001 and 4002 under a new item ORACLE_AB7 on Zaratan MIG slices, recipe unchanged, ids listed and committed before
any run, about 2 SU charged to the manager. Reported as a check on (a) only.

### Part 2: break-even accounting (scripts/ablations/breakeven.py, output results/ablations/AB7-breakeven.json)

S_g: the mean source-training epochs per policy of each GRPO arm (E4: docs/E4b_diagnosis.md, D1; E4b:
targets.<t>.source_epochs of results/e4b/analysis.json, read only after T1-1). Delta*(t, b, K) = random search's mean
incumbent regret at budget b minus its regret at b + S_g / (30 K) full-run equivalents, in pooled seed-SD units, E3
harness, 30 search seeds; ILI held out, ETTh1 in-sample and labelled so; b in {25, 50}; K in {1, 10, 100}. Random search
is replayed to b + S_g / (30 K) full-run equivalents (at K = 1 about 290 to 374 beyond b, docs/E4b_diagnosis.md D1),
capped at the table's size, and a capped value is labelled. Beside it, from results/e4b/analysis.json only, the rows
"<t> T<h> grpo_league2_from_<src> vs random fresh@25+50" (advantage = -mean_diff) and "<t> T<h> random vs
grpo_league_e4_from_<src> fresh@25+50" (advantage = +mean_diff), over the pooled seed SD; none2 and norelabel2 have no
registered row against random and get none; labelled "different endpoint, same unit". SU per policy from zrun, reported
separately. Fixed sentence, per arm and target: "below the in-table break-even at every K (different endpoints,
descriptive)" if the upper end of its advantage interval is below the mean over b in {25, 50} of Delta*(K = 100);
otherwise the K values reached are listed.

AB7 note (1 Dec 2026, written after parts (a) to (c) were computed into results/ablations/AB7-headroom.json and before
any E4b value is read). Four points the text above left open were settled by the builder before that computation and
are recorded here: (1) AB7 states no interval level; 95% was used, the repository's convention (docs/prereg_E4b.md,
docs/PLAN.md A33). (2) The pooled SD constants are used as printed (0.0132, 0.009787); the exact table SD is stored
beside them. (3) The E6 sensitivity reading uses each table's own horizon (ETTh1 T=336, ILI T=24), at the E6 seeds
other than 2021 to 2023. (4) Bootstrap draws come from a fresh default_rng(0) per table and reading, search-seed draws
first, shared by the three endpoints. Part (d) is not computed: its text leaves open the choices listed under part_d
in the output (the noise rule against holdout_build, the top-q rounding, the content of one simulation draw, the Holm
level and family, permutations per test, how the held-out seeds combine, the definition of seeds needed, and the
endpoints). A dated note must fix them before (d) runs, and must say it was written after (a) to (c) were seen.

AB7 part 2 note (2 Dec 2026, Soumitra's session, T1-4, before any Delta* value is computed). Written after the
registered E4b analysis was committed (T1-1, 8721daf3), after this session read the four E4b rows against random
search and the source epochs that Part 2 uses (results/e4b/analysis.json; the rows are also printed in
docs/E4b_REPORT.md since 1 Dec), and after one timing run that replayed random search to 430 full-run equivalents on
both tables without computing any regret. No Delta* value, regret at an extended budget or SU per policy has been
computed. The text of Part 2 leaves the points below open; they are fixed here.
(1) Harness. "E3 harness" is scripts/replay.py's: the table is every E1 ledger row of the target and horizon (Table,
Space), random search is run_method(random_search, ...) at search seeds 0 to 29 with scripts/replay.py's
observation_noise (the exact table SD on ETTh1, 0 on ILI). Each seed is replayed once, to the largest budget its table
needs, and every Delta* of that table reads that one trace. Random search's order does not depend on the budget, so
each trace up to 100 full-run equivalents must equal E3's random run in results/search/E3/<t>/cpu_runs.jsonl (and its
noise_sd must equal the one used); the script stops if either differs.
(2) Regret. regret_from_trace with the run seed, as E3 scores it: on ILI the incumbent is scored on the table seeds
that run never saw (held out); on ETTh1 a one-seed incumbent is scored on its only seed (in-sample, labelled so, by
scripts/replay.py's rule), and the share of held-out incumbents is stored. Delta* is the mean over the 30 seeds of the
per-seed difference, divided by the pooled SD constant of part 1 (0.0132, 0.009787; the exact table SD stored
beside). The advantage rows use the same constant.
(3) Budget. b x 30 + S_g / K epochs, not rounded; the incumbent at a budget is the last config whose full lookup ended
at or below it. A value is "capped" when a run had looked up every config of the table before that budget; the
number of capped seeds is stored.
(4) Arms and S_g. E4: league and none trained on ETTh1 (target ILI); league, none and uniform trained on ILI (target
ETTh1); S_g is training_epochs_per_policy in results/e4b/diagnosis.json, the file docs/E4b_diagnosis.md D1 is printed
from. E4b: league2, league_e4, none2 and norelabel2 from targets.<t>.source_epochs. That dict's
grpo_league_from_<src> is E4's league arm; the script stops unless it equals the diagnosis value. Every arm gets
Delta*; only league2 and league_e4 have a registered row against random, so only they get an advantage and a sentence.
(5) Advantage. Each row's committed paired_interval (seed-paired percentile bootstrap, 95%, 4,000 resamples, seed 0).
"<t> T<h> grpo_league2_from_<src> vs random" gives -mean_diff with interval [-high, -low]; "<t> T<h> random vs
grpo_league_e4_from_<src>" gives +mean_diff with [low, high]; both over the pooled SD constant, labelled "different
endpoint, same unit".
(6) Sentence. U is the upper end of the advantage interval and D(K) the mean over b in {25, 50} of the arm's
Delta*(t, b, K). If U < D(100), the sentence is "below the in-table break-even at every K (different endpoints,
descriptive)". Otherwise the K in {1, 10, 100} with U >= D(K) are listed, in "reaches the in-table break-even at K =
<list> (different endpoints, descriptive)". If U < D(100) but U >= D(K) for a smaller K (possible only if Delta* is
not monotone in K), the registered sentence stands and the output flags the case.
(7) Delta*'s interval. Not registered. Beside each Delta*, a 95% percentile bootstrap over the 30 search seeds (4,000
resamples, a fresh default_rng(0) per value) is shown for information; it enters no rule.
(8) SU. From the cluster job manager's verified job records (su_used, one value per job), read from a folder given on
the command line; jobs are named by their ids and the hardware is labelled "hpc". For each E4b deployment job, SU per
policy is the job's SU divided by the GRPO policies trained in it, counted from results/e4b/search/<t>/*/training.jsonl
by the job id in each record. The same tasks also deployed every policy and ran the prompted arm, so the figure is a
job average, not split by arm. Jobs that trained no E4b policy (the smoke test, the pick reseeds) are listed per job
only. E4 trained on Modal and has no SU.
(9) Output. results/ablations/AB7-breakeven.json and a summary generated from it, results/ablations/AB7-breakeven.md.
Descriptive and post hoc; no claim under CLAUDE.md rule 6 rests on it.

**Alias note (2026-12-03).** The two AB7 registrations are AB7-A (28 Nov, Anirudh): TOST equivalence bounds and CPU replay arms, and AB7-B (1 Dec): headroom audit and break-even.

AB7 part (d) note (8 Dec 2026, Anirudh's session, T1-2, before any part (d) value is computed). Written after parts
(a) to (c) were computed and seen (results/ablations/AB7-headroom.json), after the registered E4b analysis, IS1 and the
critic's verdict on the fourth RQ1 attempt (docs/verdicts/RQ1_attempt4_plan.md) were read, and after this session built
a replay demo from E3, E4 and E4b traces that showed in-table regrets for search seeds 0 to 9. Before this note was
committed, the only reads of repository data for (d) were counts: seeds per config in the ILI and ETTh1 E1 tables, the
methods and seeds in E3's committed runs, and whether every pick of E3's random search, TPE, RE and ASHA at budgets 25
and 50 has both PICK seeds. No value of (d) or of (x) below has been computed. Code: scripts/ablations/headroom_d.py,
tested on synthetic tables only (tests/test_ab7_partd.py). The eight points (d) left open are fixed here.
(1) Lookups. E3's rule: the search table is every E1 row of ILI except held seed h; each lookup sees one of the two
remaining seeds, drawn per search seed and config by drawn_seed (leaguetst/search/replay.py), noise 0, as E3 ran ILI.
holdout_build's noise-free two-seed means are reported beside at n = 30 only. Before any replay, random search on the
full table at seeds 0 to 29 must reproduce E3's committed traces up to 50 full-run equivalents, or the script stops.
(2) Top q%. q% of 2,368 rounded to the nearest integer: 24, 59 and 118 configs, ranked by the mean of the two
non-held seeds, ties by config id.
(3) One draw. One simulated experiment holds n near-oracle values (each a config drawn uniformly, with replacement,
from the top set, scored at seed h) and n random-search values drawn with replacement from a pool: random search
replayed at search seeds 0 to 999 on the held-out table, its picks at budgets 25 and 50 from the same run. "30 search
seeds" is read as the test's size (30 against 30, as E3); the pool restricted to seeds 0 to 29 is reported beside at
n = 30.
(4) Holm level. E3's family as committed in docs/claims/E3.json: 22 tests at 0.05. The level is its first Holm step,
0.05 / 22, the level a single real effect must clear when the other 21 tests do not reject, which is what E3 found. The
last step (0.05) is reported beside as an upper bound. The 36-test family belongs to PICK's fresh-seed analysis, not
to E3's test.
(5) Relabellings. 100,000 Monte Carlo relabellings per simulated test, as permutation_test draws at 30 against 30,
with the observed labelling counted and permutation_test's tolerance. One relabelling set per n, shared by every
experiment (default_rng([7, 0, n])). At n = 10 permutation_test would enumerate exactly, and the Monte Carlo p differs
from it only by Monte Carlo error. An experiment counts when p is at most the level and the near-oracle's mean is
lower.
(6) Held seeds. Power is computed for each held seed separately. The reported power is the mean of the three, shown
with the minimum and maximum.
(7) Seeds needed. Both arms grow together (n per arm), and random search's values come from the 1,000-seed pool. Grid:
n = 10, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300. "Seeds needed" is the smallest grid n whose mean power reaches
0.80, otherwise "more than 300". It is given for every q and endpoint.
(8) Endpoints. Budget 25, budget 50 and their mean (the E4b endpoint). The near-oracle's value is the same at both
budgets; random search's value at the mean endpoint is the mean of its two picks' values at seed h.
Units: the value at seed h minus the best config's value at seed h, over 0.009787 (part 1's constant). Every cell has
2,000 experiments from default_rng([7, 2, h, q index, endpoint index, n]); the two sensitivity readings use 4 and 5 in
place of 2.
(x) Exploratory, not AB7's registered text, for planning RQ1's fourth attempt; not a claim. Power at the endpoint the
critic proposed (verdict, 2.3): 100 search seeds per arm, E4b's two-sided sign-flip test (signflip_mc,
scripts/e4b_analysis.py) at 0.0125 with 100,000 sign flips (default_rng([7, 1, 100])); an experiment counts when p is
at most 0.0125 and the policy's mean is lower. Tables: ETTh1 and ILI. Comparators: E3's random search, TPE, RE and ASHA
at search seeds 0 to 29, each seed's value the mean over budgets 25 and 50 of its pick's mean validation MSE at PICK
seeds 4001 and 4002 (picks by scripts/picks.py's rule; random search's must equal part 1's committed values, or the
script stops). A hypothetical policy lands, on each search seed, a near-oracle pick with probability pi (a value drawn
from part 1's primary or sensitivity near-oracle values) and otherwise a random-search pick (drawn from random
search's 30 values); pi = 0, 0.1, ..., 1. Every arm is resampled with replacement and independently, 2,000
experiments per cell (default_rng([7, 3, table index, reading index, 10 pi])). Reported: power against each
comparator, power of all four together (steps 2, 4, 5 and 6 of the critic's sequence), and the smallest pi with 80%.
Limits, stated with the output: two fresh seeds, where the critic proposes four; single-seed near-oracle values (E3b
seed 3001 on A10) or E6's optimistic reading; a two-point policy model; no pairing gain; tests 1 and 3 and the
co-conditions are not simulated, so the joint power is an upper bound on the sequence's power for such a policy. Item
13 of the verdict asks for power at the registered n and level from a committed script; this is not that registration.
Output: results/ablations/AB7-partd.json and its summary results/ablations/AB7-partd.md. AB7-headroom.json stays as
committed, and its part_d block ("computed": false) is superseded by the new file. Neither (d) nor (x) changes AB7's
class, N1 or any slot of the novelty plan. Descriptive and post hoc; no claim under CLAUDE.md rule 6 rests on them. An
independent verifier re-scores the output before any sentence from it enters the report.

AB7 part (d) note, correction (8 Dec 2026, Anirudh's session, after results/ablations/AB7-partd.json was computed and
after the independent verifier's report, results/verify/AB7/partd/README.md: PASS WITH FIXES, every value reproduced).
Three corrections to the text; no choice and no value changes. (a) Point (4)'s reason is wrong. Holm over the 22
p-values of docs/claims/E3.json rejects two tests: tpe vs random @50 (p 0.00111) and qwen_prompted vs tpe @25 (p
0.00155). E3's wins were withheld by K7, not by Holm. The level stays 0.05 / 22. It is the strictest step; a
near-oracle test ranked third would face 0.05 / 20, so the power at the first step is slightly conservative. (b) "The
best config's value at seed h" in the units means the lowest value at seed h over all configs, as plateau.py's
holdout_curve takes it, not the value of the table's best_id. This is a constant shift per h, and no power or
advantage depends on it. (c) The limits of (x) were promised "with the output" and were not in the first output. The
script now writes them to the JSON ("limits") and to the summary, and the summary calls the joint power an upper bound
and lists the calls within Monte Carlo error of 0.80. The script was re-run, and every value is identical to the run
the verifier checked; only the provenance changes.
