# Pre-registration: IS1, in-sample control and memoriser of E4b's version 2

Written on 3 Dec 2026 by Anirudh, before any IS1 run. No IS1 job has been submitted anywhere; the only runs are CPU
tests with synthetic tables (tests/test_is1.py). The machine-readable registration is docs/is1_registration.json, built
by leaguetst/search/is1_registry.py (a test checks that the two agree); where this text and the JSON differ, the JSON
holds. The launch steps are in docs/IS1_launch.md, the ready-to-submit job files in docs/is1_sbatch/.

## 1. Selection statement

IS1 was designed on 3 Dec 2026, after E4b's results were recorded (docs/verdicts/E4b.md) and seen by the whole team,
and after a planning round on what to run next (an improver's proposal, a critic's review, a judge's decisions). E4b had
two Holm rejections: league2 against norelabel2 on ETTh1, the only rejection in the method's favour, and league2 against
TPE on ILI, in TPE's favour. IS1 repeats no E4b test. It asks two questions E4b could not:

* IS: can version 2 learn to read a table when no transfer is needed? Its policies trained on a table are deployed on
  held-out relabellings of that table, and their lookups are compared with random search's.
* MEM: can the registered fresh-seed endpoint see a policy that knows the table? Policies trained on the table without
  relabelling are deployed on it, and their picks are compared with random search's.

Planning numbers were computed on 3 Dec from records that already existed: LQ of E4b's and E3's runs, E4b's
fresh-seed pair SDs, AB7's headroom and E4b's job SU. They were computed by the improver (its lq.py), the critic (a
re-run) and scripts/is1_analysis.py power (results/is1/power.json, which carries the script's sha256), and seen by the
coordinator, improver, critic, judge and builder. No IS1 value existed when any of them was computed.

## 2. What is reused, what runs, what does not change

* **Adopted policies.** IS and part of MEM reuse E4b's trained policies. E4b's grpo_league2_from_<other> and
  grpo_norelabel2_from_<other> policies were trained on table X at policy seed 100 + s, so deployed back on X they are
  in-sample policies. IS1 deploys them again, on X and on held-out copies of X: a new deployment of existing registered
  artefacts. Their E4b deployments and records are untouched. Adopted: IS on both tables at search seeds 0 to 19 (E4b's
  grpo_league2_<X>_seed100 to 119), MEM at seeds 0 to 9 on both tables (grpo_norelabel2_<X>_seed100 to 109).
* **Adoption rule, fixed before any data** (scripts/is1_adopt.py). `record` checks each adapter against E4b's training
  record in results/e4b/search/ (run name, policy seed, table, arm, code, steps, episode budget, item, model revision,
  git hash e7d4e3f4) and writes the adapter files' sha256 and the record's file, line and sha256 to
  results/is1/adopted.json; it is refused once any IS1 record exists. `expose` copies each adopted adapter from the path
  given on the command line (the E4b login's scratch or a group-readable copy the owner places) into the running login's
  $IS1_ADAPTERS under IS1's run name, checks its sha256 against adopted.json, and writes the provenance file the runner
  checks, so scripts/is1_run.py deploys it without training (it refuses to start if an adopted seed is not exposed). An
  adapter that is missing, ambiguous, does not match its record, or cannot be copied with the recorded sha256 is
  retrained by IS1's own path at the same policy seed; its adopted.json entry says so, before any IS1 deployment. The
  analysis reads an adopted policy's training record from E4b's file and line and checks the line's sha256. No byte
  digest of E4b's adapters was committed when they were trained, so an adapter's identity rests on its path (the run name)
  and its training record's metadata, with its sha256 recorded at adoption.
* **New trainings**: MEM at seeds 10 to 29 on ETTh1 and 10 to 19 on ILI (and any seed whose adoption fails). An IS1
  training job is E4b's version-2 job on the same table and policy seed; only the names, the output folder and the item
  differ (a test checks this). MEM on ETTh1 therefore mixes E4b's policies (seeds 0 to 9, trained 30 Nov at e7d4e3f4)
  and IS1's (seeds 10 to 29, at the merge commit of this registration); the code digests are the same.
* **Code**: E4b's version 2, unchanged. Every file in docs/e4b.sha256 and docs/e4_current.sha256 keeps its digest
  (scripts/e4b_analysis.py at its addendum-4 digest, 12b8f5fc..., recorded in docs/STATE.md). docs/is1.sha256 lists those
  files and IS1's new ones; scripts/is1_preflight.py checks it at the start of every job and saves the result. New files
  only: leaguetst/architect/is1_plans.py (a copy of e4b_plans.target_plan with source = target), scripts/is1_run.py (E4b's
  executor, imported), scripts/is1_adopt.py, leaguetst/search/is1_registry.py, scripts/is1_analysis.py,
  scripts/is1_gates.py, scripts/is1_preflight.py. llm2.train reads the table from job["rows"] and the prompt's dataset
  from job["dataset"], so source = target needs no change to a pinned file.
* **Identity**: records carry item "IS1", run names is1_<arm>_<table>_seed<100 + s> (E4b's are grpo_<arm>_<source>_seed<n>;
  a test checks that none coincide), method names is1_*, outputs under results/is1/ (never results/search/, which
  picks.py and e5_referee.py read, and never results/e4b/).
* **Model and environment**: Qwen/Qwen2.5-1.5B-Instruct at revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306, bf16, from
  an offline cache; requirements-llm.txt's versions; one environment tarball, whose name and sha256 every job's
  preflight.json records (the analysis flags more than one). The git hash is the owner's merge commit of this
  registration; every record carries it and the analysis flags more than one.
* The optional antithetic arm (every update sees both instance-norm maps) was not built and tested before this
  registration, so IS1 has no antithetic arm.

## 3. Arms, copies, seeds, login

Tables X = ETTh1 (T = 336) and ILI (T = 24). Policy seed 100 + s for search seed s (E4b's rule); the search seeds
include E4b's 0 to 19, so the reused comparator runs share the oracle's seed draws on the real table.

| block (submission order) | trained on | deployed on (method) | search seeds | adopted from E4b |
|---|---|---|---|---|
| IS ETTh1 | relabelled episodes of ETTh1 | ETTh1 (is1_league2_ETTh1), its held-out copy (_heldout) and that copy's instance-norm twin (_heldtwin); untrained Qwen on both copies | 0 to 19 | 0 to 19 |
| MEM ETTh1 | ETTh1 as is | ETTh1 (is1_norelabel2_ETTh1), the copy and twin (manipulation check) | 0 to 29 | 0 to 9 |
| IS ILI | relabelled episodes of ILI | as IS ETTh1 | 0 to 19 | 0 to 19 |
| MEM ILI | ILI as is | as MEM ETTh1 | 0 to 19 | 0 to 9 |

Comparators: random search replayed on CPU at seeds 0 to 499 on the real table (the IS comparator); E3's random runs
with fresh-seed values (the MEM comparator, seeds 0 to 29 on ETTh1, 0 to 19 on ILI); E4b's qwen_prompted_v2 and
grpo_league2_from_<other> on the real table, seeds 0 to 19 (descriptive rows only).

* **Copies** (critic B2). The held-out copy of seed s is league2.relabelling drawn from
  np.random.default_rng([41120312, table code, s]), over the fields llm2 relabels (the 74 architectures, n_heads,
  dropout, instance_norm), with the instance-norm map swapped on odd seeds. Training draws come from
  np.random.default_rng(100 + s), a different seed sequence, so a copy's architecture permutation is never a training
  one (a coincidence needs two equal draws of a permutation of 74 architectures; a test also checks every policy's first
  training map). The instance-norm map cannot be held out (two values), so every policy is deployed on the copy and on
  its twin (the copy with the instance-norm map swapped), and the IS endpoint is the mean of the two. Each job logs every
  copy's sha256 (copies.jsonl); the analysis recomputes and compares them. A copy is an ordinary llm2.search job whose
  rows are the copy's rows (config c holds the seeds, curves and epochs of config mapping[c], league2.relabel_table's
  convention; a test checks the two agree).
* Random search is label-equivariant: its outcome distribution on any copy equals its distribution on the real table,
  so its replay on the real table is the comparator for the copies. The replay is E3's random search with E3's
  observation noise; seeds 0 to 29 reproduce E3's random runs exactly (a test checks seeds 0 to 4 on both tables).
* **One login runs every IS1 job** (the adoption copies, the smoke, the four blocks, the picks): login-a by default,
  login-b as the registered alternative. Logins are labels; which person holds which login is kept out of the repository.
  "run_by" in docs/is1_registration.json is the one field edited by hand to switch, before the first IS1 job;
  docs/is1_sbatch/login-a/ and login-b/ hold a complete set of job files each. Nothing runs from Anirudh's login (he may
  not bill msai635-class, and his msml612-class balance is 0). Seeds run as array tasks of two seeds. Every record names
  its login label through e4b_run's --backend (hpc:<label>), with the host and Slurm job id that llm2 records; the
  analysis flags any record from a login other than run_by.
* **Device rules**: training and deployments on one A100 per task with two processes per GPU (E4b's); if the queue forces
  another GPU type, every remaining block moves together and the type is recorded. Picks only on 1g.5gb MIG slices of
  A100-SXM4-40GB: the preflight stops any other device and the analysis refuses a PICK_IS1 row from one.

## 4. Endpoints

* **LQ50** (IS test and the LQ rows), as in docs/is1_registration.json "lq": for one run, the distinct config ids of its
  full-fidelity charges, in charge order, up to the first charge that would take its cumulative charged epochs above
  1,500 (50 full-run equivalents); each lookup's value on the table the run searched is the best validation MSE at table
  seed 2021 on ETTh1 (in-sample, declared: most ETTh1 configs have only seed 2021) and Table.heldout_value(config, search
  seed) on ILI (the mean over the table seeds the run did not see); its regret is (value minus the minimum of the same
  value over every config of that table) divided by the real table's pooled seed SD; LQ is the mean regret over the
  lookups. IS on copies: the mean of the copy's and the twin's LQ. LQ25 (750 epochs) is reported beside every LQ50 row.
  LQ is a behaviour measure (where a method looks), not a search-performance measure: it rewards concentration and does
  not compare multi-fidelity methods.
* **Fresh-seed** (MEM test): E4b's endpoint verbatim, the mean over budgets 25 and 50 of the pick's mean validation MSE at
  fresh seeds 4001 and 4002 (scripts/picks.py's rule). Fresh values are the union of ledger items PICK_E4B and PICK_IS1,
  both trained on the same MIG device type; E3's item PICK (other devices) is not used. collect lists only configs with
  no row in either item, so no (config, seed) is trained twice; where both hold one, the PICK_E4B row is used. Random's
  picks at seeds 20 to 29 (no PICK_E4B rows) are trained under PICK_IS1. A pick on a copy is scored by the config whose
  observations it showed. E4b's inputs do not change: E4b reads only PICK_E4B, and a test checks that its registration
  and its view of PICK_E4B are unchanged by PICK_IS1 rows. The fresh-seed incumbent is reported beside every LQ row
  (random's replay has no picks, so E3's random runs stand in there).

## 5. Family, tests and descriptive rows

**Family "IS1", Holm over 2 tests, both on ETTh1** (the table that passed K7):

| test | design | predicted |
|---|---|---|
| T1 IS: is1_league2_ETTh1 on the copies (mean of copy and twin) minus random search, LQ50, seeds 0 to 19 | two-sample: 20 IS values against the 500 replayed random seeds; permutation test on the difference of means (leaguetst.eval.stats, 100,000 permutations); 95% interval by resampling each group (4,000 resamples, seed 0) | negative, -0.709 SD: half of RE's LQ50 gap over random search on ETTh1 (-1.417); TPE's -2.010 is the ceiling |
| T2 MEM: is1_norelabel2_ETTh1 minus random, fresh-seed, seeds 0 to 29 | paired by search seed: E4b's statistics (sign-flip permutation p, exact up to 20 pairs, 200,000 random sign patterns at 30; bootstrap interval over seeds, 4,000 resamples, seed 0) | negative, -0.865 SD: minus AB7's sensitivity headroom X on ETTh1 (table-best configs, results/ablations/AB7-headroom.json); not the primary X, since a memoriser of a one-seed table recalls one-seed winners, which regress on fresh seeds |

* A rejection in the predicted direction needs a Holm rejection, a lower mean and a 95% interval entirely below 0. The
  sign is recorded either way. A test needs at least 5 values per group (rule 6), otherwise it is not run and enters Holm
  at p 1; the family stays 2.
* Worst case (E4b's D5): every registered seed keeps its real value where the arm has one; a seed the arm under test
  lacks, failed or retried (a policy that started training twice, starts.jsonl) takes the worst value observed in either
  group, such a seed of a paired comparator the best; the same test is rerun and its own Holm reported. K-E4b-2 is
  computed per arm and table: at most 2 on-policy stops.
* Descriptive, no test (docs/is1_registration.json "descriptive"): IS and MEM on ILI against random (both fail rule 2,
  section 6); on each table, IS on the copies against untrained Qwen on the same copies (secondary: relabelling scrambles
  the untrained model's field prior, worth about 1 SD of LQ on real ETTh1, so this row may credit the trained arm with
  prior suppression); IS on real X against E4b's grpo_league2_from_<other> and qwen_prompted_v2 (reused runs); IS on the
  copies against IS on real X; MEM on real X against random (LQ); and the two rows below.
* Recency hypothesis (a hypothesis, not a finding): per IS policy, LQ50 on the copy whose instance-norm map equals its last
  training episode's map minus LQ50 on the other copy, paired, descriptive.
* Manipulation check, registered prediction: MEM's LQ50 on the copies (mean of copy and twin) is not below random search's,
  that is, the 95% interval of MEM on the copies minus random is not entirely below 0. If it is, the copies do not hide
  the table, and the IS reading is void on that table.
* Mechanism, descriptive: E4b's mechanism measures (instance-norm-on share, median table rank, architecture rank,
  near-repeat share) of IS and MEM on the real table, and the training health of every arm (adopted ones from E4b's
  records).

## 6. Power (results/is1/power.json; detectable difference at 80% power, first Holm level 0.05/2)

| row | n | predicted (SD) | SDs used | detectable | power at predicted | at half |
|---|---|---|---|---|---|---|
| T1 IS, ETTh1 (two-sample) | 20 against 500 | -0.709 | IS 0.887 (proxy: E4b's league2_from_ILI on ETTh1; unmeasured for IS), random 0.322 | 0.613 (normal: 3.083 x 0.199) | 0.91 | 0.32 |
| T2 MEM, ETTh1 (paired sign-flip) | 30 pairs | -0.865 | pair SD 1.366: E4b's norelabel2_from_ILI minus random, fresh-seed, 10 pairs | 0.808 (simulated sign-flip 0.592 x 1.366; normal 0.769) | 0.89 | 0.31 |
| IS, ILI (descriptive) | 20 against 500 | -0.378 | IS 0.861 (proxy), random 0.270 | 0.595 | 0.39 | 0.10 |
| MEM, ILI (descriptive) | 20 pairs | -0.514 | pair SD 2.044 (norelabel2_from_ETTh1 minus random, 10 pairs) | 1.512 | 0.13 | 0.05 |

* Rule 2: a registered test whose detectable difference exceeds its predicted effect is demoted to descriptive. Neither
  ETTh1 test is demoted; both ILI rows fail and are descriptive.
* T2's pair SD is the closest measured analogue: a policy trained without relabelling and deployed against random search
  on the fresh-seed endpoint (it was trained on the other table, so it is not a memoriser). With a stated pair SD of 1.0,
  T2 would detect 0.592 at 30 pairs (power 0.99); the measured analogue is the registered basis, which is why MEM on
  ETTh1 runs 30 seeds. The 1.366 comes from 10 pairs (95% range about 0.94 to 2.49); above a pair SD of about 1.46, T2's
  power at the predicted effect falls below 0.80.
* E4b's sign-flip simulation is stricter than the normal approximation (0.808 against 0.769 at 30 pairs); the simulated
  value is used for the paired test, the normal one for the two-sample test (500 replayed seeds).
* Planning LQ50 on ETTh1 (pooled seed SD units, against random's replay mean 5.356): RE -1.417, TPE -2.010, untrained Qwen
  (E4b) -0.993, E4b's league2_from_ILI -0.569. On ILI (held-out values, replay mean 3.772): RE -0.755, TPE -1.106,
  untrained Qwen +0.001, league2_from_ETTh1 +0.068. The improver's lq.py used three-seed in-sample means on ILI; the
  held-out values here are the registered ones.

## 7. Decision rule, fixed now

* If the ETTh1 manipulation check fails, the IS reading is void.
* If T1 rejects in the predicted direction: version 2 reads its training table in-sample, and its failure on our tables
  is transfer. NAS-Bench-201 Part B then uses version 2 with antithetic pairs.
* If T1 does not reject and its interval excludes the predicted effect (lower end above -0.709): version 2 cannot learn
  even in-sample. Part B's trained arm becomes the SFT warm start, with version 2 alone as the attribution arm.
* If T1 does not reject and its interval includes -0.709: undecided; reported as "not shown at n = 20 (detectable 0.61)".
* If T2 does not reject: the endpoint or the pick pipeline did not separate a policy that knows the table from random
  search. Stop and audit before any NAS-Bench-201 GPU work.
* scripts/is1_analysis.py analyze writes the branch that applies (analysis.json "decision").

## 8. Interpretation and wording, fixed now

* Allowed only with a T1 rejection in the predicted direction: "On relabelled copies of its training table (ETTh1),
  version 2's lookups had lower regret than random search's (LQ50, mean of the copy and its instance-norm twin): <diff>
  [a, b] pooled seed SD, Holm p". In-sample; no transfer and no RQ1 sentence.
* A non-rejection: "not shown at n = <n> (detectable <d>)", with the interval; never "cannot", "no effect" or
  "equivalent" except as the decision rule's branch above, worded as that branch.
* Allowed only with a T2 rejection in the predicted direction: "Policies trained on ETTh1 as is picked configurations with
  lower fresh-seed validation MSE than random search's: <diff> [a, b], Holm p; the endpoint can see a policy that knows
  the table".
* Descriptive rows: estimation sentences only, "the 95% interval for <row> is [a, b] SD on <table>; differences larger
  than |a| in the arm's favour are excluded", with the predicted effect and the detectable difference beside them.
* The recency row: "consistent with" or "not consistent with the recency hypothesis".
* IS1 is never pooled with E4b, and no IS1 number is combined with an E4b number: the reused runs and adopted policies
  enter only as registered here. IS1 is not an independent replication of anything.
* Every IS1 sentence carries "in-sample (trained and deployed on the same table); equal target epochs, source training
  not charged (A12); not equal compute (A6)".
* Never use: E4b's list ("repairs" or "fixes" E4; "transfer win"; "the league helps", "competitive", "self-play";
  "designs" or "learns to design" forecasters or transformers; "transfers architecture knowledge"; "matches", "equals" or
  "as good as" RE or TPE; "E4 failed because"; "RL helps" without "under version 2's decoding" and a per-target scope;
  any ILI-only "win"; "equal compute"; "RQ1 is answered positively" from E4b alone; any attribution to relabelling, rank
  advantages or rivals separately unless its own registered test rejects; anything implying E4b replaces E4), plus
  "learns to search", "learned to search", "search skill", any RQ1 sentence from an in-sample arm, any transfer sentence
  from IS1, "beats", "independent replication", "confirms", "proves", pooled numbers, and "the endpoint is blind" (the
  audit branch is worded as "the endpoint did not separate a memoriser from random search at n = 30"). The stricter rule
  on "search skill" (the critic's N1) is registered.

## 9. Stop rules and compute

| check | when | if it fails |
|---|---|---|
| K-IS1-0: pytest green; docs/is1.sha256 matches (each job's preflight); $IS1_ADAPTERS outside the git tree; the owner's written approval and her merge of this registration precede the first job's Slurm start; results/is1/adopted.json committed | before any job | no job |
| K-IS1-1: smoke on the running login (scripts/is1_run.py smoke on ETTh1 and on ILI, 3 steps, every arm and copy): no error, invalid 0, on-policy mean gap at most 0.05 | before the blocks | fix with a test and a dated note here, rerun; a second failure: IS1 is reported as not run |
| K-IS1-2: at most 2 of an arm's policies per table stop on the on-policy check | after training | the arm is reported failed on that table; tests use completed seeds with the worst case; no relaunch with a looser limit |
| K-IS1-3: budget, 1,000 SU for IS1 | before each block | `python scripts/is1_analysis.py budget --next "<block>"`: no new block is submitted if the measured spend (sacct, results/is1/jobs/) plus that block's projection would exceed 1,000 SU; a block not submitted is reported as not run |
| K-IS1-4: deployments and picks complete by 2026-12-07 23:59 ET | deadline | what is missing counts as missing (D5); the report says what did not run |

* No interim look: collect and analyze refuse to run while any registered IS1 run has neither finished nor failed,
  before the deadline; analyze also refuses while a MEM test run's or its comparator's picks lack fresh seeds. status
  reads only method and seed. No record value is read before every registered run has finished or failed or the
  deadline has passed.
* SU (E4b's unit costs from its verified job records: 6.15 per new policy, its first deployment and its share of
  prompted searches included; 0.73 per further deployment, so 2.19 per adopted policy; 0.7 per prompted search; 0.161
  per ETTh1 and 0.035 per ILI pick training; 3.49 per table's smoke): IS ETTh1 110.4, MEM ETTh1 199.9, IS ILI 80.2,
  MEM ILI 100.8, smokes 7.0 (ETTh1 and ILI); about 498 SU on the running login (415.7 on A100s, at most 75.6 for picks),
  against the 1,000 SU budget. A seed whose adoption fails costs about 5.4 SU more. Actual SU per job comes from sacct (results/is1/jobs/;
  docs/IS1_launch.md).
* Allocation: msai635-class, a class-wide shared allocation (Anirudh's sbalance of 3 Dec: limit 49.75 kSU, unused 23.13
  kSU, used 26.62 kSU; docs/is1_sbalance_2026-12-03.txt). The 1,400 SU figure used for E4b was the run manager's internal
  budget, not the allocation. The running login's own sbalance output is saved before its first job.
* Naming: scratch paths and host names remain in the run records, as in E4b, under the open naming row of 2 Dec
  (docs/ISSUES.md); job records committed from the cluster carry the login label instead of the user name. Job names use
  the login label (is1-<block>-login-a), never a person's or the cluster's name.

## 10. Owner record

IS1 cluster runs were approved verbally by the owner in the team meeting of 3 Dec 2026; recorded by Anirudh. The verbal
note is a bridge. The record a reviewer can check is the owner's written approval and her merge of this registration
commit, both before the first IS1 job's Slurm start time (commit time against sacct Start).

## Commands

    python scripts/is1_analysis.py power          # before any run (results/is1/power.json)
    python scripts/is1_adopt.py record --from <E4b adapters>   # then expose, commit results/is1/adopted.json
    python scripts/is1_analysis.py launch --write-sbatch docs/is1_sbatch
    python scripts/is1_analysis.py budget --next "<block>"     # before each block
    python scripts/is1_analysis.py status         # completeness and provenance, no values
    python scripts/is1_analysis.py collect        # then parts, the MIG arrays, collect_runs.py --item PICK_IS1
    python scripts/is1_analysis.py analyze
    python scripts/is1_gates.py

## Addendum 1 (3 Dec 2026, before any pick job trained anything)

Written by Anirudh's session from login-a's status report. What its author had seen: run counts, job states and SU from
that report and the preflight's message; no IS1 record value.

* **State reported from login-a.** The smoke and the four blocks ran at commit 4f01b1ba, all of them on H100 GPUs, under
  section 3's device rule (the A100 queue's start estimate was 10 Dec, after the deadline; every block moved together).
  65 of 65 array tasks completed; `is1_analysis.py status` reports 0 failed and 0 missing; the measured spend is 810.0 SU
  of the 1,000 SU budget (section 9's projection assumed A100 billing). The sacct dumps under results/is1/jobs/ are the
  record of these numbers.
* **What stopped.** Both submissions of the pick arrays (06, 07) stopped at the preflight before training anything.
  nvidia-smi -L prints a MIG slice on its own indented line under its GPU ("GPU 0: NVIDIA A100-SXM4-40GB (UUID: ...)",
  then "MIG 1g.5gb Device 0: (UUID: ...)"), so the registered name never occurs on one line and the one-line check
  stopped every task, on the right slice too. No PICK_IS1 row, checkpoint or record was written; the coming pick runs are
  the first, not reruns.
* **Change.** For a pick job, scripts/is1_preflight.py now requires both (a) torch.cuda.get_device_name(0) equal to the
  registered "NVIDIA A100-SXM4-40GB MIG 1g.5gb", the name every PICK_IS1 row stores (leaguetst/table.py) and the analysis
  checks, and (b) a "MIG 1g.5gb Device" line under an A100-SXM4-40GB GPU in nvidia-smi -L. The registered criterion is
  unchanged: picks only on 1g.5gb slices of A100-SXM4-40GB, and the analysis still refuses a PICK_IS1 row from any other
  device. Three tests in tests/test_is1.py: the cluster's layout passes; an H100, a full A100, a slice of an 80 GB A100,
  a larger slice, no GPU, and torch and nvidia-smi disagreeing all fail. In docs/is1.sha256 only the line of
  scripts/is1_preflight.py changes (b45b7930... to 129e8ddc...).
* **Commit.** The picks run at the commit with which the owner merges this addendum into main (M below). The searches
  stay at 4f01b1ba and are not rerun. Between 4f01b1ba and M, every file listed in docs/is1.sha256 except
  scripts/is1_preflight.py is byte-identical, and every pick job's preflight checks this, so the files the picks train
  and score with (scripts/run_local.py, scripts/picks.py, the pinned modules under leaguetst/) are unchanged. Files that
  other work adds to main in between are not on the pick path and are listed by `git diff --stat 4f01b1ba M`. The
  analysis's single-commit check covers the search records and their preflights; each PICK_IS1 row records its own
  commit, M. The cluster checkout moves from 4f01b1ba to M once, before the first pick job, and stays there.
* **Budget.** No block remains. The picks are projected at most 75.6 SU (section 9), so the total stays under the budget
  (810.0 + 75.6 = 885.6 of 1,000). `python scripts/is1_analysis.py budget` prints the measured spend before the arrays
  are submitted.
* **Naming (section 9, unchanged; restated because login-a asked).** Records are committed as written. The block
  records' host fields carry the cluster's domain, and the training records of newly trained policies carry scratch paths
  with the running user's name in "adapter" and "out_dir". Section 9 keeps scratch paths and host names in the run
  records, as in E4b, under the open naming row of 2 Dec. The login labels cover what IS1's own code writes: the backend,
  the job names, the job files, and the sacct dumps, where the user name is replaced. Records are never edited in place,
  because their sha256 values are logged (copies.jsonl, adopted.json, the gates). If the team settles that row, the scrub
  applies to E4b's and IS1's records together, as copies written by a script, after the verifier.
* **Deadline unchanged:** 2026-12-07 23:59 ET (K-IS1-4).
