# Pre-registration: IS1, in-sample control and memoriser of E4b's version 2

Written on 3 Dec 2026 by Anirudh, before any IS1 run. No IS1 job has been submitted anywhere; the only runs are CPU
tests with synthetic tables (tests/test_is1.py). The machine-readable registration is docs/is1_registration.json,
built by leaguetst/search/is1_registry.py (a test checks that the two agree); where this text and the JSON differ, the
JSON holds. The launch steps are in docs/IS1_launch.md.

## 1. Selection statement

IS1 was designed on 3 Dec 2026, after E4b's results were recorded (docs/verdicts/E4b.md) and seen by the whole team,
and after a planning round on what to run next (an improver's proposal, a critic's review and a judge's decisions on
it). E4b had two Holm rejections: league2 against norelabel2 on ETTh1, the only rejection in the method's favour, and
league2 against TPE on ILI, in TPE's favour. IS1 does not repeat any E4b test. It asks two questions E4b could not:

* IS: can version 2 learn to read a table when no transfer is needed? Train on a table, deploy on held-out relabellings
  of the same table, and compare its lookups with random search's.
* MEM: can the registered fresh-seed endpoint see a policy that knows the table? Train without relabelling on the table
  and deploy on it; compare its picks with random search's.

Planning numbers were computed on 3 Dec from records that already existed: LQ of E4b's and E3's runs, E4b's fresh-seed
pair SDs, AB7's headroom and E4b's job SU. They were computed by the improver (its lq.py), the critic (a re-run) and
scripts/is1_analysis.py power (results/is1/power.json, with its own sha256 inside), and seen by the coordinator,
improver, critic, judge and builder. No IS1 value existed when any of them was computed.

## 2. What runs, and what does not change

* Code: E4b's version 2, unchanged. Every file in docs/e4b.sha256 and docs/e4_current.sha256 keeps its digest
  (scripts/e4b_analysis.py at its addendum-4 digest, 12b8f5fc..., recorded in docs/STATE.md). docs/is1.sha256 lists
  those files and IS1's new ones; scripts/is1_preflight.py checks it at the start of every job and saves the result.
  New files only: leaguetst/architect/is1_plans.py (a copy of e4b_plans.target_plan with source = target),
  scripts/is1_run.py (E4b's executor, imported), leaguetst/search/is1_registry.py, scripts/is1_analysis.py,
  scripts/is1_gates.py, scripts/is1_preflight.py. llm2.train reads the table from job["rows"] and the prompt's dataset
  from job["dataset"], so source = target needs no change to a pinned file.
* Identity: records carry item "IS1", run names is1_<arm>_<table>_seed<100 + s> (E4b's are
  grpo_<arm>_<source>_seed<n>; a test checks that none coincide), method names is1_*, outputs under results/is1/ (never
  results/search/, which picks.py and e5_referee.py read, and never results/e4b/).
* Model and environment: Qwen/Qwen2.5-1.5B-Instruct at revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306, bf16, from an
  offline cache; requirements-llm.txt's versions; one environment tarball for all three logins, whose name and sha256
  every job's preflight.json records (the analysis flags more than one). The git hash is the owner's merge commit of
  this registration; every record carries it (llm2.environment) and the analysis flags more than one.
* The IS and MEM trainings re-train E4b's policies: the IS job on table X at policy seed 100 + s is E4b's league2 job
  trained on X at the same seed (only the names, the output folder and the item differ; a test checks this), and MEM on
  X at seeds 0 to 9 is E4b's norelabel2 job trained on X. E4b's adapters are not reused.
* The optional antithetic arm (every update sees both instance-norm maps) was not built and tested before this
  registration, so IS1 has no antithetic arm.

## 3. Arms, copies, seeds, shards

Tables X = ETTh1 (T = 336) and ILI (T = 24). Search seeds s = 0 to 19, policy seed 100 + s (E4b's rule), the same
search seeds as E4b, so the reused comparator runs share the oracle's seed draws on the real table.

| arm | trained on | deployed on (method) |
|---|---|---|
| IS: version 2 with relabelling | relabelled episodes of X | X (is1_league2_X), its held-out copy (_heldout) and that copy's instance-norm twin (_heldtwin) |
| MEM: version 2 without relabelling | X as is | X (is1_norelabel2_X), the same held-out copy and twin (the manipulation check) |
| untrained Qwen, version-2 decoding | none | the held-out copy and twin (is1_qwen_prompted_v2_X_heldout, _heldtwin) |
| random search, replayed on CPU | none | real X, search seeds 0 to 499 (the IS comparator) |
| reused: E3's random runs with their PICK_E4B picks | none | real X, seeds 0 to 19 (the MEM comparator) |
| reused: E4b's qwen_prompted_v2 and grpo_league2_from_<other> | E4b | real X, seeds 0 to 19 (descriptive rows only) |

* Copies (critic B2). The held-out copy of seed s is league2.relabelling drawn from
  np.random.default_rng([41120312, table code, s]), over the fields llm2 relabels (the 74 architectures, n_heads,
  dropout, instance_norm), with the instance-norm map swapped on odd seeds. Training draws come from
  np.random.default_rng(100 + s), a different seed sequence, so a copy's architecture permutation is never a training
  one (a coincidence needs two equal draws of a permutation of 74 architectures; a test also checks every policy's
  first training map). The instance-norm map cannot be held out (two values, each the training map in about half the
  episodes), so every IS policy is deployed on the copy and on its twin (the copy with the instance-norm map swapped),
  and the IS endpoint is the mean of the two. Each job logs every copy's sha256 (copies.jsonl); the analysis recomputes
  and compares them. A copy is an ordinary llm2.search job whose rows are the copy's rows (config c holds the seeds,
  curves and epochs of config mapping[c], league2.relabel_table's convention; a test checks the two agree).
* Random search is label-equivariant: its outcome distribution on any copy equals its distribution on the real table,
  so its replay on the real table serves as the comparator for the copies. The replay is E3's random search with E3's
  observation noise; seeds 0 to 29 reproduce E3's random runs exactly (a test checks seeds 0 to 4 on both tables).
* Logins are split by search seed, never by arm: Diya's login seeds 0 to 6, Soumitra's 7 to 13, Anirudh's 14 to 19;
  each runs every launched block for its seeds. Every record names its login through e4b_run's --backend
  (zaratan:<login>), with the host and Slurm job id that llm2 records; the analysis flags a seed outside its login's
  shard. Picks run on Anirudh's login.
* Device rules: training and deployments on one A100 per task with two processes per GPU (E4b's); if the queue forces
  another GPU type, every remaining block moves together and the type is recorded. Picks only on 1g.5gb MIG slices of
  A100-SXM4-40GB: the preflight stops any other device and the analysis refuses a PICK_IS1 row from one.

## 4. Endpoints

* **LQ50** (IS family and the LQ rows), as in docs/is1_registration.json "lq": for one run, the distinct config ids of
  its full-fidelity charges, in charge order, up to the first charge that would take its cumulative charged epochs above
  1,500 (50 full-run equivalents); each lookup's value on the table the run searched is the best validation MSE at table
  seed 2021 on ETTh1 (in-sample, declared: most ETTh1 configs have only seed 2021) and Table.heldout_value(config,
  search seed) on ILI (the mean over the table seeds the run did not see); its regret is (value minus the minimum of the
  same value over every config of that table) divided by the real table's pooled seed SD; LQ is the mean regret over the
  lookups. IS on copies: the mean of its held-out copy's and twin's LQ. LQ25 (750 epochs) is reported beside every LQ50
  row. LQ is a behaviour measure (where a method looks), not a search-performance measure: it rewards concentration and
  does not compare multi-fidelity methods.
* **Fresh-seed** (MEM family): E4b's endpoint verbatim, the mean over budgets 25 and 50 of the pick's mean validation MSE
  at fresh seeds 4001 and 4002 (scripts/picks.py's rule). Fresh values are the union of ledger items PICK_E4B and
  PICK_IS1: collect lists only configs with no row in either, so no (config, seed) is trained twice, and where both
  items hold one the PICK_E4B row is used. A pick on a copy is scored by the config whose observations it showed. E4b's
  inputs do not change: E4b reads only PICK_E4B, and a test checks that its registration and its view of PICK_E4B are
  unchanged by PICK_IS1 rows. The fresh-seed incumbent is reported beside every LQ row (random's replay has no picks, so
  E3's random runs at seeds 0 to 19 stand in there).

## 5. Family, tests and descriptive rows

**Family "IS1", Holm over 2 tests, both on ETTh1** (the table that passed K7):

| test | design | predicted |
|---|---|---|
| T1 IS: is1_league2_ETTh1 on the copies (mean of copy and twin) minus random search, LQ50 | two-sample: 20 IS values against the 500 replayed random seeds; permutation test on the difference of means (leaguetst.eval.stats, 100,000 permutations); 95% interval by resampling each group (4,000 resamples, seed 0) | negative, -0.709 SD: half of RE's LQ50 gap over random search on ETTh1 (-1.417); TPE's -2.010 is the ceiling |
| T2 MEM: is1_norelabel2_ETTh1 minus random, fresh-seed | paired by search seed 0 to 19: E4b's statistics (sign-flip permutation p, exact up to 20 pairs; bootstrap interval over seeds, 4,000 resamples, seed 0) | negative, -0.865 SD: minus AB7's sensitivity headroom X on ETTh1 (table-best configs, results/ablations/AB7-headroom.json); not the primary X, since a memoriser of a one-seed table recalls one-seed winners, which regress on fresh seeds |

* A rejection in the predicted direction needs a Holm rejection, a lower mean and a 95% interval entirely below 0. The
  sign is recorded either way. A test needs at least 5 values per group (rule 6), otherwise it is not run and enters
  Holm at p 1; the family stays 2.
* Worst case (E4b's D5): every registered seed keeps its real value where the arm has one; a seed the arm under test
  lacks, failed or retried (a policy that started training twice, starts.jsonl) takes the worst value observed in either
  group, such a seed of a paired comparator the best; the same test is rerun and its own Holm reported. K-E4b-2 is
  computed per arm and table: at most 2 on-policy stops.
* Descriptive, no test (registered rows in docs/is1_registration.json "descriptive"): IS and MEM on ILI against random
  (ILI's IS fails rule 2 and ILI's MEM too, see 6); on each table, IS on the copies against untrained Qwen on the same
  copies (paired; secondary: relabelling scrambles the untrained model's field prior, worth about 1 SD of LQ on real
  ETTh1, so this row may credit the trained arm with prior suppression); IS on real X against E4b's
  grpo_league2_from_<other> and against E4b's qwen_prompted_v2 (reused runs); IS on the copies against IS on real X;
  MEM on real X against random (LQ); and the two rows below.
* Recency hypothesis (a hypothesis, not a finding; critic N4): per IS policy, LQ50 on the copy whose instance-norm map
  equals its last training episode's map minus LQ50 on the other copy, paired, descriptive.
* Manipulation check, registered prediction (critic B3): MEM's LQ50 on the copies (mean of copy and twin) is not below
  random search's, that is, the 95% interval of MEM on the copies minus random is not entirely below 0. If it is, the
  copies do not hide the table, and the IS reading is void on that table.
* Mechanism, descriptive: E4b's mechanism measures (instance-norm-on share, median table rank, architecture rank,
  near-repeat share) of IS and MEM on the real table, and the training health of every arm.

## 6. Power (results/is1/power.json; detectable difference at 80% power, first Holm level 0.05/2)

| row | n | predicted (SD) | pair or group SDs | detectable | power at predicted | at half |
|---|---|---|---|---|---|---|
| T1 IS, ETTh1 (two-sample) | 20 against 500 | -0.709 | IS 0.887 (proxy: E4b's league2_from_ILI on ETTh1; unmeasured for IS), random 0.322 | 0.613 (normal: 3.083 x 0.199) | 0.91 | 0.32 |
| T2 MEM, ETTh1 (paired sign-flip) | 20 pairs | -0.865 | stated 1.0, unmeasured for a trained arm | 0.740 (simulated sign-flip; normal 0.689) | 0.95 | 0.38 |
| IS, ILI (descriptive) | 20 against 500 | -0.378 | IS 0.861 (proxy), random 0.270 | 0.595 | 0.39 | 0.10 |
| MEM, ILI (descriptive) | 20 pairs | -0.514 | stated 1.0 | 0.740 | 0.52 | 0.14 |

* Rule 2: a registered test whose detectable difference exceeds its predicted effect is demoted to descriptive. With the
  inputs above neither ETTh1 test is demoted; both ILI rows would fail and are descriptive.
* MEM's stated pair SD is a judgement: E4b's closest measured analogue, norelabel2 trained on ILI and deployed on ETTh1
  against random (fresh-seed, 10 pairs), has pair SD 1.37; with it T2 would detect 1.01 and have power 0.72, failing rule
  2. The stated 1.0 rests on MEM being a single-table memoriser (norelabel2's LQ spread on ETTh1 is 0.50 against league2's
  0.89). This is registered as an assumption; a non-rejection of T2 is reported with both numbers.
* E4b's sign-flip simulation is stricter than the normal approximation at 20 pairs (0.740 against 0.689); the simulated
  value is used for the paired test, the normal one for the two-sample test (500 replayed seeds).
* Planning LQ50 on ETTh1 (pooled seed SD units, against random's replay mean 5.356): RE -1.417, TPE -2.010, untrained
  Qwen (E4b) -0.993, E4b's league2_from_ILI -0.569. On ILI (held-out values, replay mean 3.772): RE -0.755, TPE -1.106,
  untrained Qwen +0.001, league2_from_ETTh1 +0.068. The improver's lq.py used three-seed in-sample means on ILI; the
  held-out values here are the registered ones.

## 7. Decision rule, fixed now

* If the ETTh1 manipulation check fails, the IS reading is void.
* If T1 rejects in the predicted direction: version 2 reads its training table in-sample, and its failure on our tables
  is transfer. NAS-Bench-201 Part B then uses version 2 with antithetic pairs.
* If T1 does not reject and its interval excludes the predicted effect (lower end above -0.709): version 2 cannot learn
  even in-sample. Part B's trained arm becomes the SFT warm start, with version 2 alone as the attribution arm.
* If T1 does not reject and its interval includes -0.709: undecided; reported as "not shown at n = 20 (detectable 0.61)".
* If T2 does not reject: the endpoint or the pick pipeline cannot see a policy that knows the table. Stop and audit before
  any NAS-Bench-201 GPU work.
* scripts/is1_analysis.py analyze writes the branch that applies (analysis.json "decision").

## 8. Interpretation and wording, fixed now

* Allowed only with a T1 rejection in the predicted direction: "On relabelled copies of its training table (ETTh1),
  version 2's lookups had lower regret than random search's (LQ50, mean of the copy and its instance-norm twin): <diff>
  [a, b] pooled seed SD, Holm p". In-sample; no transfer and no RQ1 sentence.
* A non-rejection: "not shown at n = 20 (detectable <d>)", with the interval; never "cannot", "no effect" or
  "equivalent" except as the decision rule's branch above, worded as that branch.
* Allowed only with a T2 rejection in the predicted direction: "A policy trained on ETTh1 as is picked configurations
  with lower fresh-seed validation MSE than random search's: <diff> [a, b], Holm p; the endpoint can see a policy that
  knows the table".
* Descriptive rows: estimation sentences only, "the 95% interval for <row> is [a, b] SD on <table>; differences larger
  than |a| in the arm's favour are excluded", with the predicted effect and the detectable difference beside them.
* The recency row is a hypothesis test only in name: "consistent with" or "not consistent with the recency hypothesis".
* IS1 is never pooled with E4b, and no IS1 number is combined with an E4b number: the reused comparator runs enter only
  as comparators. IS1 is not an independent replication of anything.
* Every IS1 sentence carries "in-sample (trained and deployed on the same table); equal target epochs, source training
  not charged (A12); not equal compute (A6)".
* Never use: E4b's list ("repairs" or "fixes" E4; "transfer win"; "the league helps", "competitive", "self-play";
  "designs" or "learns to design" forecasters or transformers; "transfers architecture knowledge"; "matches", "equals" or
  "as good as" RE or TPE; "E4 failed because"; "RL helps" without "under version 2's decoding" and a per-target scope;
  any ILI-only "win"; "equal compute"; "RQ1 is answered positively" from E4b alone; any attribution to relabelling, rank
  advantages or rivals separately unless its own registered test rejects; anything implying E4b replaces E4), plus
  "learns to search", "learned to search", "search skill", any RQ1 sentence from an in-sample arm, any transfer sentence
  from IS1, "beats", "independent replication", "confirms", "proves", pooled numbers, and "the endpoint is blind" (the
  decision rule's audit branch is worded as "the endpoint did not separate a memoriser from random search at n = 20").
  The coordinator's brief allowed "search skill" after an IS rejection; the critic's wording rule (N1) does not, and the
  stricter rule is registered.

## 9. Stop rules and compute

| check | when | if it fails |
|---|---|---|
| K-IS1-0: pytest green; docs/is1.sha256 matches (each job's preflight); the owner's written approval and her merge of this registration precede the first job's Slurm start | before any job | no job |
| K-IS1-1: smoke per login (scripts/is1_run.py smoke, 3 steps, every arm and copy): no error, invalid 0, on-policy mean gap at most 0.05 | before that login's runs | fix with a test and a dated note here, rerun; a second failure: that login runs nothing and its seeds count as missing (D5) |
| K-IS1-2: at most 2 of an arm's policies per table stop on the on-policy check | after training | the arm is reported failed on that table; tests use completed seeds with the worst case; no relaunch with a looser limit |
| K-IS1-3: the cap reading (docs/is1_cap.json, with the sshare and sacctmgr output) is committed before the first run; under R2 only the blocks that fit run | before launch | under R2, blocks run in the order IS ETTh1, MEM ETTh1, IS ILI, MEM ILI while the projected SU stays at most 85% of the SU left; a block that does not run is reported as not run |
| K-IS1-4: deployments and picks complete by 2026-12-07 23:59 ET | deadline | what is missing counts as missing (D5); the report says what did not run |

* No interim look: collect and analyze refuse to run while any registered IS1 run has neither finished nor failed,
  before the deadline; analyze also refuses while a MEM test run's picks lack fresh seeds. status reads only method and
  seed. No record value is read before every registered run has finished or failed or the deadline has passed.
* SU (E4b's unit costs from its verified job records: 6.15 per policy, deployment and its share of prompted searches
  included; 0.73 per extra deployment; 0.7 per prompted search; 0.161 per ETTh1 and 0.035 per ILI pick training; 3.49 per
  smoke): blocks IS ETTh1 218.8, MEM ETTh1 165.1, IS ILI 188.6, MEM ILI 155.0, smokes 10.5; R1 (each login its own
  cap) about 738 SU: Diya 236.2, Soumitra 236.2, Anirudh 265.6 (all picks). R2 with 578 SU left: IS ETTh1 and MEM ETTh1,
  about 394 SU (Diya 119.8, Soumitra 119.8, Anirudh 154.7). docs/is1_registration.json "su_plan" is the pre-launch sum
  for the reading actually recorded. There is no run-manager commitment guard: the submission order and this sum enforce
  the ceiling. Actual SU per job comes from sacct (results/is1/jobs/; docs/IS1_launch.md section 4).
* Accounts and naming: job scripts name the Slurm account; committed job records use the login labels (diya, soumitra,
  anirudh), not user names, and drop scratch paths. Host names in llm2's records are kept as the pinned code writes them
  (the open naming row of 2 Dec in docs/ISSUES.md).

## 10. Owner record

Cluster runs from three logins (Diya's, Soumitra's, Anirudh's) were approved verbally by the owner in the team meeting of
3 Dec 2026; recorded by Anirudh. The verbal note is a bridge. The record a reviewer can check is the owner's written
approval and her merge of this registration commit, both before the first IS1 job's Slurm start time (commit time
against sacct Start), and the sshare and sacctmgr output that decides R1 or R2, committed with docs/is1_cap.json before
the first run.

## Commands

    python scripts/is1_analysis.py power          # before any run (results/is1/power.json)
    python scripts/is1_analysis.py launch         # the job scripts of docs/IS1_launch.md
    python scripts/is1_analysis.py status         # completeness and provenance, no values
    python scripts/is1_analysis.py collect        # then parts, the MIG array, collect_runs.py --item PICK_IS1
    python scripts/is1_analysis.py analyze
    python scripts/is1_gates.py
