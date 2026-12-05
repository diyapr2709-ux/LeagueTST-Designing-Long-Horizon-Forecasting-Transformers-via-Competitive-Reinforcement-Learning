# Critic verdict: RQ1 fourth attempt (design v3), the rethink's RQ1a/RQ1b split, and the RQ2/RQ3 extensions

5 Dec 2026. Hostile, NeurIPS-standard critic. Read-only: no repo file edited, nothing run on a GPU or a cluster, no
API call. Nothing under data/ was opened (not even data/trainval/MANIFEST.json); results/final/ and
results/revalidation/ were not opened.

Read: CLAUDE.md; docs/STATE.md (two top entries); docs/PLAN.md (items, checks, A1 to A39; A5, A12, A13, A18, A23,
A31, A34, A35 and A24 addendum 4, A37 to A39 in full); docs/REPORT_DRAFT.md (all); docs/claims/E4.json;
results/ablations/AB7-headroom.json; docs/E4b_diagnosis.md; results/is1/summary.md; docs/verdicts/E4b.md;
docs/verdicts/IS1.md; docs/web_research_RQ1_2026-12-05.md; docs/web_research_RQ23_2026-12-05.md; the design
(scratchpad_c39700ea/rl_agent/design.md, version 3); the rethink (work/rethink_2026-12-05.md); the plan verifier
(work/verify_rq1_plan.md) and the prototype's credit code it tested (verify_rq1/rl_agent/multitable/rewards.py); the
uncommitted external-table pipeline in worktree .claude/worktrees/agent-a462f420253b6a515 (docs/external_tables.md,
configs/external_tasks.json, leaguetst/external/jobs.py, guard.py and fingerprint.py headers);
/Users/diyap/leaguetst_external/README.md.

Claude model prices and API behaviour are from the claude-api skill reference (cached 2026-11-03). Everything marked
"estimate" is my planning arithmetic, not a ledger value, and must not enter docs/ or the report (rule 5). Papers are
cited only through the two lit-scout records of this session, by their ids (S.. in the RQ1 record, L.. in the RQ2/RQ3
record), as rule 9 requires.

---

## 0. Verdict in one paragraph, and the ranked must-fix list

**REVISE.** Neither design v3 nor the rethink's plan can be registered today. The fourth attempt may run, but only
after RQ1's text is amended (v3 has no league), on a compute venue that is not the shared class allocation, as the
gated programme of section 2, and after the blocking fixes below. The rethink is right that the ETTh1 endpoint has
little room and that held-out tasks are the informative test; it is wrong to call the held-out-task question "RQ1a":
CLAUDE.md defines RQ1 on the tabular benchmark, so the held-out-task question is a new question and must never be
written as RQ1's answer. RQ2/RQ3: run A24 addendum 4 and A37 to A39 now; register the external instance-norm study
before the owner's test run and before any external table value is read; keep the approved pilot's shape.

Ranked must-fix list before anything is registered (details, sources and acceptance tests in section 3):

1. Amend RQ1 by a dated owner decision: drop "with a league" (and with it "competitive"), or keep a league arm.
2. Venue and cost: no 8B registration until a non-class venue is approved and recorded, a smoke run has measured the
   8B update, and the SU plan for Zaratan (picks and tables only) is written at 144 SU per H100-hour, never 90.
3. Correct the record: E4's primary family rejected in GRPO's favour against the ILI portfolio (p 1e-5 at both
   budgets); design.md section 9 says no earlier attempt did.
4. One primary family for RQ1, a single fixed sequence at alpha 0.0125 that starts with "the same LLM without RL"
   (the SFT student), with registered co-conditions; gate G4 taught to compute it before registration.
5. At least five independently trained policies (and five SFT students) per registered trained arm.
6. Reward and objective: fix the pick score now (tail or within-table rank), keep step credit below the search-level
   advantage (or drop it), variance-based dynamic sampling, KL 0 or a named direction, a MAIN preset that equals the
   registered config, and no dead switches.
7. Firewall: provenance allowlist for every training table; held-out hashes mandatory; the training checkout on the
   venue holds no results/ledger.jsonl, no E1 per-window files and no data/; the Tier C content fingerprint wired into
   the RL-time guard; no test-metric tables in the training mix.
8. Deployment integrity: targets only through replay.Oracle, no uncharged value on the deployment path, frozen
   adapter and script hashes committed before any target lookup, all arms in one batch.
9. Same-information controls: TPE warm-started from the training tables (in the sequence), a portfolio from them
   (descriptive), order-preserving anonymised deployments of every LLM arm, the untrained base with the same prompt.
10. Attribution: a shuffled-reward GRPO arm (three policies) and a feedback-permutation check, required before any
    "learns to search" or "learns from the reward" wording.
11. Spend gates: a one-policy, 40-update RL gate against its own SFT start on never-trained validation tables, an
    in-distribution gate before any target deployment, a calendar kill, and per-venue caps.
12. The held-out-task question (call it RQ1-T) registered separately, with HPO-B v3's official meta-test as its
    task-level endpoint; the four held-out forecasting tables are descriptive.
13. Disclosures registered before any run: fourth attempt; design shaped on E1's validation tables; AB7's headroom
    with both readings and its caveats; power computed by a committed script.
14. Claude arms: budget guard fixed (atomic check and record, Haiku's long-prompt tier, whole-search pre-reservation),
    server-side fallbacks off, contamination controls of section 5; no Fable 5.2 as a teacher.

Dropped as not needed for a sound claim (section 3.3): repairing and citing the toy arena; the 1.5B continuity arm;
the 1.5B one-switch ablation suite; the RLOO/REINFORCE family; referee shaping; HEBO and the other descriptive
optimisers; a wider design space.

---

## 1. The disputed facts, checked from the repo

### 1(a) Did E4's primary transfer family reject in GRPO's favour?

Yes, at the level of individual registered tests; no, at the level of the registered decision.

* Registration: A12 made the transfer test the primary RL comparison; A13 gave it two controls (the source table's
  top-n portfolio and TPE warm-started from it). The registered interpretation, printed under the E4 table in
  docs/REPORT_DRAFT.md: "a transfer win needs the league policy to beat both the portfolio and warm-started TPE after
  Holm".
* docs/claims/E4.json, family "E4 family 1 transfer", ETTh1 target, fresh-seed picks:
  * grpo_league_from_ILI vs portfolio_from_ILI @25: p 9.9999e-06 (the permutation floor), claims_win true, paired
    difference -0.0544 [-0.0760, -0.0307] MSE over 10 pairs, worst-case p 3e-05 (win true).
  * the same @50: p 9.9999e-06, claims_win true, -0.0562 [-0.0774, -0.0322], worst-case p 2e-05 (win true).
  * Means in REPORT_DRAFT: GRPO 1.1128 against the portfolio's 1.1684 @25, 1.1105 against 1.1674 @50.
  * grpo_league_from_ILI vs tpe_warm_from_ILI @25 and @50: p 0.0128 and 0.0100 with GRPO worse (+0.0191 and +0.0171
    MSE; paired intervals contain 0); the claims file records a Holm rejection against GRPO in the registered worst
    case (p 0.0027, 0.0025). By my Holm arithmetic over the family's six p-values, these two also clear Holm at 0.05 in
    the main analysis.
  * ILI target: GRPO vs warm TPE, AUC p 1e-05 against GRPO (+1.53 SD [+1.01, +2.09]); vs the portfolio p 0.642.
* Decision: "transfer win: no" on both targets (REPORT_DRAFT).
* The comparator GRPO beat was itself worse than random search: portfolio_from_ILI vs random is among the Holm
  rejections of the ETTh1 pick family (@25, @50, @100), at 1.168 against random's 1.089. GRPO's own picks (1.113) were
  also worse than random's by the means.

Reading. The verifier is right and design.md section 9 is wrong as written ("no earlier attempt rejected in the
method's favour on its primary family"); design.md contradicts itself in the next clause ("such as the scout's
report that E4 beat the portfolio"). Under the design's own Bonferroni over four attempts (0.0125), these two
rejections survive, so the programme-level statement "a GRPO architect beat a registered comparator in some
attempt" is already true and already uninformative. That is a misleading-win risk in its own right: anyone can quote
"p 1e-5" from E4. The registration must carry these rows with the comparator's weakness and the composite "no".

### 1(b) "With a league"

* CLAUDE.md, RQ1: "does a GRPO-trained LLM architect **with a league** beat random search, regularized evolution, TPE,
  ASHA and the same LLM without RL".
* Design v3 has no league or rivals anywhere (my grep of design.md: the word occurs only in "league2's rule",
  historical rows and paths). The verifier's grep of the prototype agrees.
* Precedent: E4b's version 2 already had none ("Version 2 has no league: its rivals are the policy's own earlier
  proposals", REPORT_DRAFT E4b header), and E4's registered league tests showed nothing (family 2: p 0.803, 0.257,
  0.687; the uniform-rival test on ILI not run, p 1 under A30; "competitive: no" on both targets). A5 then requires
  dropping "competitive". docs/E4b_diagnosis.md D5 explains why a rival-in-the-baseline league cannot change the
  expected update.

Reading. v3 cannot answer RQ1 as written. With a real chance of a positive result this time, the mismatch is no
longer cosmetic: a v3 win reported under RQ1's text would be read as a league result. Fix 1.

### 1(c) The headroom numbers

From results/ablations/AB7-headroom.json (analysis "AB7 part 1, headroom audit"; "post_hoc": true;
"descriptive": true; every class "undetermined"; part (d), the power to detect a near-oracle, "computed": false):

| reading (mean of budgets 25 and 50) | ETTh1, pooled seed SD | ILI, pooled seed SD |
|---|---|---|
| primary near-oracle minus random search's picks | 1.258 [0.800, 1.712] | 0.784 [0.209, 1.308] |
| sensitivity (table_best on E6 seeds 2024 to 2030, best in epochs 1 to 30) | 0.865 [0.268, 1.415] | 0.514 [-0.012, 1.013] |

* The design's and the rethink's "1.26 SD [0.80, 1.71] on ETTh1 and 0.78 SD [0.21, 1.31] on ILI" are the primary
  reading, correctly copied. Both documents omit the sensitivity reading, which is a third smaller, and on ILI its
  interval includes 0.
* What the near-oracle is: the mean of five configs (the lowest E1 multi-seed means among the 64 configs with an E3b
  row), each at E3b seed 3001 on Modal A10, against random search's picks at fresh seeds 4001 and 4002 on A10 and A10G.
  Cross-seed, cross-device and unpaired; a descriptive bound, not a measured ceiling.
* Other inputs checked: the memoriser (IS1 MEM) -0.009 [-0.014, -0.003] MSE on ETTh1 (the IS1 critic's conversion,
  about -0.65 pooled SD) and +0.000 [-0.004, +0.004] on ILI; the largest gap among random search, RE and TPE at the E4b
  endpoint 0.05 SD on ETTh1 and 0.33 on ILI (REPORT_DRAFT, E4b power line); median lookup rank TPE 416 against random's
  1,199 on ETTh1 and 295 against 1,179 on ILI (E4b_diagnosis D7); 0 of 82 tests against random search reject in a
  method's favour after Holm (E4b_diagnosis summary).
* The rethink's power arithmetic reproduces (my estimate: n = 100 pairs, pair SD 1.1, two-sided 0.00625, 80% power:
  detectable 0.39 SD; power 0.50 at 0.3 SD). Its P(win) of 0.12 to 0.18 is a subjective prior and must not be quoted
  as evidence.

Reading. The qualitative conclusion holds: on ETTh1's fresh-seed pick endpoint, a held-out learner has at most about
one seed SD of room (0.4% to 1.5% of validation MSE) and plausibly less; on ILI the room may be zero. The
registration must quote both readings, the construction of the near-oracle and "post hoc, descriptive".

### 1(d) Two further facts the plans rely on

* The external split is not committed. configs/external_tasks.json, the pipeline and its tests are untracked files in
  worktree agent-a462f420253b6a515 (git status), although docs/external_tables.md calls the split "committed". The
  Tycho tasks are excluded pending an owner rule, and the split note allows a redraw "before any table is built".
* The held-out side is small. The drawn split has 9 source groups: 6 train (13 tasks) and 3 held out (beijing_air,
  nn5_atm, solar_alabama: 4 tasks). The rethink plans "16 training tasks and 8 held-out (4 long, 4 short)"; that is not
  the split that exists. With 4 held-out tasks in 3 groups, a task-level test cannot reject at 0.05 (a two-sided
  Wilcoxon on 4 tasks has minimum p 0.125). Task-level power for the held-out question can only come from HPO-B's
  meta-test (86 test tables).
* The verifier attacked the prototype's guard (multitable/guard.py). The Tier C builder has its own, stronger guard
  (leaguetst/external/guard.py: compact-name matching that catches ETT-h1, ETTh1T336, nationalillness,
  transformer_oil_temperature, fluview, flunet, ilinet, covid) and a content fingerprint
  (leaguetst/external/fingerprint.py: sliding-window Pearson against ETTh1 and ILI trainval channels, threshold 0.98,
  stride-2 and log-inverted views). Both are uncommitted and unverified; neither is used at RL training time.

---

## 2. Verdict on RQ1

### 2.1 Should the fourth attempt run?

Yes, conditionally, and not as design v3. The case against is strong: three registered nulls, a fourth design built
by people who studied the targets' validation tables, an endpoint whose room is about one seed SD or less, a planned
1 policy-week of 8B RL with no venue, and a prototype that fails six of the verifier's seven checks. The case for is
that the questions that would explain the earlier nulls (does RL beat its own SFT start? does it transfer to tasks it
never saw?) have never been asked here, the lit-scout found no published pre-registered, equal-budget test of an
RL-fine-tuned LLM optimizer on held-out targets (RQ1 record, Q6), and a well-gated null is informative. Run it only in
the form below. If no non-class venue is approved by a registered date, the attempt is recorded as "not run for
compute"; with the owner's decision that Qwen3-8B is the only main base, there is no smaller fallback, and that is
the honest consequence, not a failed fallback.

### 2.2 Form: two registered questions, with fixed names

* **RQ1, amended (no league), on the tabular benchmark.** This is the project's registered answer and the only one
  that may be written as "RQ1". Primary: ETTh1 T=336. ILI T=24 is a robustness family (A11: no ILI-only win; K7
  failed on ILI). It keeps E4b's endpoint so the four attempts stay comparable.
* **RQ1-T (new): does GRPO make the 8B a better in-context searcher on tasks it never trained on?** Registered as a
  new question designed after three nulls, its own family, never pooled with RQ1 and never quoted as RQ1's answer.
  Primary endpoint: HPO-B v3's official meta-test (its five initial sets; normalized regret at 25 and 50 trials;
  task as the unit; paired Wilcoxon across tasks and a critical-difference diagram, S27, S29). The four held-out
  PatchTST tables (3 seeds each, held-out-seed regret, budgets fixed by a headroom audit on training-side tables only)
  are reported per task, descriptively.
* Why not promote RQ1a to primary, as the rethink proposes? Because switching RQ1's endpoint after three nulls is the
  textbook forking path, and RQ1's text names the benchmark. The rethink's interpretation table (its section 1.4)
  is adopted unchanged for reading the two together, and is registered.

### 2.3 RQ1's primary family and decision rule

* Endpoint (as E4b): per search seed, the mean over budgets 25 and 50 of the pick's validation MSE at fresh seeds 4001
  to 4004 (four, not two), one device type for every arm (MIG 1g.5gb), new ledger item. 100 search seeds per arm,
  paired by seed (shared Oracle draws). Budget 10 as a registered secondary family (Holm), not primary.
* **One fixed sequence at alpha 0.0125** (Bonferroni over four attempts), tests in this order, each at 0.0125, stopping
  at the first non-rejection (later tests recorded "not reached"):
  1. grpo_v3 vs sft_v3, the same base after the same SFT, without RL. This is "the same LLM without RL" in RQ1's
     sense whenever a warm start is used (and one always is: TPE episodes if no Claude tier passes).
  2. vs random search.
  3. vs TPE warm-started from the training tables' best configs (the A13 analogue; data-matched).
  4. vs TPE. 5. vs RE. 6. vs ASHA.
  "RQ1: yes" needs all six rejections with lower means and intervals below 0.
* Why one sequence, L first, instead of the design's two sequences at 0.00625: (i) a claim "beats random search" that
  does not also beat the same LLM without RL is the misleading win this project has already met (IS1: about 80% of
  the in-sample effect against random search was present without training; the untrained interval excluded more than
  0.289 SD in the trained arm's favour); (ii) one sequence at 0.0125 has more power than two at half the level
  (estimate, pair SD 1.1, n 100: 0.59 against 0.50 at 0.3 SD). The price, no classical-comparator claim unless RL beats
  its SFT start, is the point.
* **Co-conditions** (intersection-union; no alpha spent; all must hold for any credited rejection):
  * the same test on the order-preserving anonymised copy of ETTh1 (field names x1 to x8, value codes kept in order,
    no relabelling) rejects at the same level in the same direction. Random search, ASHA, RE's one-field mutation and
    Optuna's categorical TPE do not read names, so their runs are identical on the copy (a test must show it byte for
    byte); only the LLM arms are re-deployed. A within-field permuted copy is reported beside it, descriptive;
  * each of the five policies' mean paired differences lies on the win side;
  * the policy-level 95% interval (bootstrap over policies, then search seeds) excludes 0.
  The sign-flip p is conditional on the five trained policies, and every sentence says "these five policies".
* Secondary families (Holm within each, alpha 0.05, never RQ1): attribution (grpo_v3 vs the shuffled-reward arm;
  sft_v3 vs the untrained base; grpo_v3 vs the untrained base); the Claude family (section 5); budget 10; ILI.
* Equal epochs, stated exactly: against the cold comparators, equal target epochs, source training not charged (A12),
  not equal compute (A6). Only against the warm-started TPE does "equal total epochs" (RQ1's and rule 4's wording)
  hold, because the Tier C tables' PatchTST epochs feed both arms; those epochs are reported as cost.

### 2.4 Comparators, by question

| arm | RQ1 (ETTh1, ILI) | RQ1-T (HPO-B, held-out PatchTST tables) |
|---|---|---|
| grpo_v3 (5 policies) | test arm | test arm |
| sft_v3 (5 SFT students, one per policy seed) | sequence test 1 | sequence test 1 |
| random search | test 2 | test 2 |
| TPE warm-started from the training tables (same information) | test 3 | test 3 (per space, from meta-train) |
| TPE, RE, ASHA | tests 4 to 6 | TPE as test 4; RE and ASHA descriptive |
| portfolio from the training tables | descriptive (E4's portfolio was worse than random) | descriptive |
| untrained Qwen3-8B, same prompt and decoding | secondary attribution | secondary attribution |
| shuffled-reward GRPO (3 policies) | secondary attribution | secondary attribution |
| every LLM arm, order-preserving anonymised | co-condition | anonymised by default on HPO-B |
| Claude (section 5) | own secondary family | descriptive |

### 2.5 How many policies

Five grpo_v3 policies (each from its own SFT student; 20 search seeds each); five SFT students; three shuffled-reward
policies. The gate policy of 2.6 counts as policy 1 only if the registration says so before it is trained.

### 2.6 Gates that stop the spend (all registered before the first GPU minute)

| gate | when | passes when | if it fails |
|---|---|---|---|
| G-V, venue | before any 8B job | sponsor approval for Nexus recorded (dated amendment adding the venue beside rule 10; ISSUES entry); the venue never receives data/trainval/, results/ or the E1 per-window files | no 8B job; by the registered date, attempt 4 is "not run for compute" |
| G-S, smoke | before training | Qwen3-8B, 3 updates: no invalid proposal, sampler-trainer mean per-token gap at most 0.05, memory fits, minutes per update measured; the 150-update projection fits the venue cap | fix with a test and a dated note; second failure: owner's dated decision (a 7B base only if the owner approves it in writing); third: not run |
| G-RL, RL gate | after 40 updates of one policy | on at least 100 never-trained validation tables (HPO-B's validation split, held-back surrogates), grpo minus its SFT start has a paired 95% interval on the improving side, and its return drops under feedback permutation (S18) | stop the RL; report the gate result as attempt 4's outcome; no main run, no target deployment |
| G-ID, in-distribution | final checkpoints, before any target lookup | the K-V3-4 check (grpo_v3 above sft_v3 and the untrained base on validation tables) | no target deployment; the record says RL did not beat its start in-distribution |
| G-H, headroom (RQ1-T) | before any held-out table is read | the training-side headroom audit chooses the forecasting budgets (rethink KC-H) | forecasting held-out tables drop to descriptive |
| G-$ | throughout | Nexus GPU-hours, Zaratan SU (at most 3.0 kSU for everything after the 640 SU stale reservation is released), Claude dollars within registered caps | no new job past a cap; analyse what completed under E4b's worst-case rule |
| calendar | fixed date (rethink: 23 Dec for G-RL) | gate passed by the date | as G-RL's failure |

### 2.7 Owner decisions against rigour, plainly

* Qwen3-8B as the only main base: accepted. It is not a rigour problem; it is a feasibility problem. Zaratan cannot
  host it (16.4 GB of weights against 13.9 GB free; 21k to 37k SU at 144 SU per H100-hour against about 3.1 kSU left,
  verifier check 5) and must not be made to: the allocation is shared by the class. The least-bad option is the one
  above: the 8B runs on Nexus or not at all. The design's "Qwen2.5-7B fallback" and the rethink's "owner's fallback"
  contradict the decision as relayed; remove them or have the owner approve them in writing before registration.
* "Fix the caveats with new runs": right for five policies, the anonymised deployments, the shuffled-reward arm, the
  data-matched controls, the second and third fresh seeds and the external RQ3 study. Three caveats cannot be fixed by
  any run and stay as registered disclosures: this is a fourth attempt; the design was shaped on E1's validation
  tables (verifier 7.2); Qwen's and Claude's pretraining may hold PatchTST's published test-split results.
* The approved Zaratan table pilot: keep (section 4.4).
* Claude models in the plan: yes, as teacher (gated), as a secondary comparator family and as anonymised references;
  never in RQ1's sequence (section 5).

---

## 3. Must-fix list, ranked, with sources and acceptance tests

### 3.1 Blocking (in order of how badly the claim breaks without it)

1. **RQ1's text.** A dated owner decision amends CLAUDE.md's RQ1 to "a GRPO-trained LLM architect" and records that
   the league was tested in E4 (family 2, no difference shown; E4b_diagnosis D5) and is not part of v3; the title's
   "competitive" is not used for v3 (A5). Alternative, not recommended: a league arm with five policies in the
   sequence. [verifier 2; 1(b)]
2. **Venue, cost and measurement.** G-V and G-S as in 2.6; design.md's conversion corrected to 144 SU per H100-hour;
   Zaratan used only for MIG picks, tables and small jobs, never H100 or 8B; the 640 SU stale reservation released
   before any SU plan is written; Nexus facts (rethink 5.4) recorded from the wiki by whoever registers, since I could
   not check them. [verifier 1; rethink 5.4]
3. **The record.** design.md section 9 and the registration list E4's family-1 rejections exactly as in 1(a), with
   "the portfolio was itself worse than random search" and "transfer win: no"; the programme summary at 0.0125
   carries them. [verifier 10; 1(a)]
4. **The primary family and G4.** Section 2.3 registered verbatim; gate G4 computes the fixed sequence, the "not
   reached" entries and the three co-conditions from source, with tests on synthetic claims (a rejection at test 2
   after a non-rejection at test 1 must not be credited). [design 9; verifier 8, 9; rethink 3.2, 3.8, 3.9]
5. **Policies.** Five per trained arm; one SFT per policy seed; the hierarchical interval and per-policy means
   reported beside every test. [verifier 9; lit-scout Q3 item 4; rule 6 read on training seeds]
6. **Reward and objective.** (a) Fix the pick score now: tail score or within-table rank, not the linear percentile
   (near rank 36 the percentile has almost no spread, S52, S53) and not a 1.5B arena that then transfers to 8B. (b) The
   prototype's first-step credit is each proposal's own score minus the table mean (rewards.py, difference_rewards with
   base = scorer.mean when there is no incumbent), pooled at the one shared anchor; the verifier measured it at 3.5
   times the search-level advantage overall and 10 times at step 1 under the percentile score, which re-creates
   E4b's immediate per-proposal reward. Measure both SDs on the training distribution and register a step weight with
   ratio below 1, or set step credit to none (anchors coincide after step 1 in 0 of 1,396 steps, verifier); add a
   test. (c) Dynamic sampling by within-group variance, not exact equality (S44 is binary, S47); antithetic pairs kept
   together. (d) KL 0 (drops the reference pass; AB-G found 0, 0.04 and 0.1 indistinguishable) or a named direction
   (k3 in the loss follows KL(ref||pi)). (e) token_scale applied in update_policy or G3 deleted; a MAIN preset equal to
   the registered config, with a test. (f) An importance correction for the vLLM/HF gap, or a tighter stop rule.
   [verifier 4, 5, 13; lit-scout Q5 and Q6 item 3]
7. **Firewall.** (a) Training, SFT, base choice and checkpoint choice accept only tables built by a registered
   converter from a MANIFEST file (sha256) or by a seeded generator; held-out value hashes are mandatory, loaded from a
   committed file with its sha256 checked, and taken on converter inputs. (b) The checkout shipped to the training
   venue excludes results/, data/ and every E1 per-window file (sparse checkout), with a test that the trainer cannot
   import the ledger reader. (c) The Tier C builder's guard and fingerprint are committed, verified with the
   verifier's disguised copies as positive controls (verify_rq1/fp/), and every Tier C table's manifest carries its
   largest correlation, below 0.98; the RL-time guard reuses leaguetst/external/guard.py's compact matching and scans
   table descriptions and params. (d) Tables whose metric is a test metric (the NAS-Bench-201 export, icml-deepar's
   GluonTS scores) are dropped, or tables.py's "only validation values" sentence is corrected; dropping is cleaner.
   (e) The external split and pipeline are committed (Tycho settled first) before any table, the pilot included.
   [verifier 3, 10, 14; 1(d)]
8. **Deployment integrity.** Targets and held-out tables only through replay.Oracle with commit equal to the number
   of proposals; Episode.step's uncharged values unreachable on the deployment path; only charged lookups enter the
   prompt; in-list duplicates charged once (rule 4); tests. Adapter sha256s, the deployment script and the analysis
   script committed in a dated addendum before any target or held-out lookup; every arm deployed in one batch; the
   critic checks commit times against job times (E4b, IS1 precedent). [verifier 6; rethink 3.10, 3.12]
9. **Same-information controls.** As in 2.4. Warm-started TPE and the portfolio are built from the training-side
   Tier C tables by a registered rule (n configs, ordering) that never reads ETTh1 or ILI. [verifier 2, 7, 8; A13;
   rethink 3.6]
10. **Attribution.** The shuffled-reward arm with three policies (S48: Qwen gains even under random rewards), and the
    feedback-permutation check on validation tables for every LLM arm; both required before any mechanism wording.
    [rethink 3.7; lit-scout Q6 item 1]
11. **Gates.** As in 2.6, each with its threshold (delta for G-RL) written before training. [rethink 5.1]
12. **RQ1-T registration.** Question, HPO-B v3 protocol (meta-test untouched by training, SFT, base choice and
    checkpoint choice), comparators, the forecasting held-out tables' role (descriptive), the interpretation table,
    "designed after three nulls". [rethink 1.4, 1.5(b); lit-scout Q3]
13. **Disclosures.** In the registration, before any run: fourth attempt and the Bonferroni level; design shaped on
    E1's validation tables (dominant binary field, antithetic twins, G15's calibration on ETTh1's rank structure);
    AB7 with both readings and its construction; power for the registered n and level from a committed script
    (rule 5); "these five policies"; cost per arm in GPU-hours, SU and dollars. [verifier 7.2; 1(c)]
14. **Claude.** Section 5, plus the verifier's budget.py fixes (lock around check and record; Haiku 5.5's
    above-100K-token tier) and a whole-search reservation so no search is cut mid-way by the cap. [verifier 15]

### 3.2 Not blocking, do anyway

* Delete or document the Beijing zip's stray data.csv and test.csv (stock prices, 2018-07-02 to 2020-06-30) and
  replace HPO-B's firewall reason with the task-id resolution (verifier 14).
* Monitor the reasoning span's length and entropy (S47's echo trap); report a random-2x row (S34); report budget 25
  apart from 50.
* Record that the owner's test evaluation of E6 and RQ3C (if it comes first) informed no v3 choice.

### 3.3 Dropped, because a sound claim does not need them

* The toy arena: do not repair it, do not cite it. If cited at all, as "a sign check of the whole-search gradient on
  in-distribution surrogates; TPE beats the trained toy policy" (verifier 6, 11).
* The 1.5B continuity arm, the 1.5B one-switch ablations and the RLOO/REINFORCE family: scale transfer is assumed,
  not shown, so none of them bears on an 8B claim; owner's choice, never in a primary family, cut first.
* Referee shaping (G10): the design itself expects nothing.
* HEBO, SMAC, DEHB, BOHB rows: optional, descriptive, CPU.
* A wider design-space table on ETTh1 or ILI (rethink 1.5(d)): reopens designer knowledge of the targets.

---

## 4. RQ2 and RQ3

### 4.1 Order

1. **Now, CPU, already registered: A39, A38, A37, A24 addendum 4.** After the owner commits the integrated code, run
   once on the committed files the A37 test STATE names, then each script once so its record stamps a clean hash; the
   verifier re-scores; the critic reviews the captions. A38 and A39 are registered "before any test row", so they run
   before the owner's test evaluation. No new addendum is needed. Optional, by dated addendum before any value: A38's
   top-10% overlap (L6, L31). Required as a caption line, produced by report.py, not typed: on ETTh1 the near-tie
   threshold s is one label SD, so "separated" pairs are separated by about 0.71 SD of a difference of two single-seed
   labels (L-record section 5, item 3).
2. **Register the external instance-norm study (RQ3X) before the owner's test evaluation and before any external
   table value other than the pilot's cost and completeness checks is read.** If RQ3X is written after the ETTh1 test
   direction is known, its framing is test-informed.
3. **The owner's single test evaluation (final_v2: E6 and RQ3C)**, on its own schedule, after 1 and 2; not tied to RQ1.
4. **RQ3X analysis** on the training-side families as their tables arrive; the three RL-held-out groups only after
   RQ1-T's deployment, or after a dated decision that attempt 4 will not run.
5. **RQ2 on LCBench (RQ2L)**, CPU, registered first; any time after 1.
6. **E5 on v3's proposals**, only if attempt 4 deploys; registered before any proposal is scored.

### 4.2 RQ3X: what must be registered first

* Question: across independent source families, how often does the validation-period instance-norm direction
  (on minus off) take ETTh1's sign, and how often does a family's validation direction hold in a later segment? It
  speaks to RQ3's generality and never to A23's or RQ3C's test readings.
* Families: one task per source group of the external split by a written rule (for example the long task when the
  group has one, else the short; ties by name), fixed before any value; ETTh2 and ETTm2 out of every claim; exchange_fx
  labelled a random-walk control (L13, L14) and reported but registered in or out of the count now. The groups are not
  independent of each other by construction only where they share a source (Traffic and PEMS are one group already).
* Configs: the 148 twin pairs inside s296 (74 architectures x dropout 0.0 and 0.2, n_heads 4), one seed, the audited
  recipe; plus PatchTST/42's own shape for the family's shape (ETTh1's for long tasks, ILI's for short), instance norm
  on and off, at least five seeds each (rule 6), on MIG.
* Later segment, an owner decision: either (A) the external datasets' last 20%, which the pipeline now locks as
  "test", read once by inference on saved checkpoints after registration (needs a dated decision that rule 1 covers
  only ETTh1's and ILI's test split, and checkpoint saving in the pipeline), or (B) A38's construction on the
  external validation windows (no new rows; halves share the best-epoch choice; descriptive). (A) answers the
  question; (B) is the fallback.
* Metrics per family: E8's instance-norm share and direction; the share of twin pairs with off lower; PatchTST/42 on
  minus off with its interval; the same on the later segment.
* Statistics: unit = family; a descriptive base rate (a two-sided sign test needs at least 8 of 9 families, p 0.039,
  or 8 of 8 if exchange is left out, p 0.008; 7 of 8 gives p 0.07, so no test is promised); the shift moderator
  two-sided and descriptive, computed on the training block only (L21 and L23 disagree on its sign; L26 on leakage).
* May write: "In [k] of [n] external families, the RevIN-off twin had the lower validation MSE in more than half of
  the 148 twin pairs (validation, one seed, the A10 grid's widths, s296 sub-grid)." May not write: anything about
  ETTh1's test, "RevIN hurts", "dataset-specific" as a finding, "generalises", "significant".

### 4.3 RQ2L (LCBench matched sets): what must be registered first

Tasks (all 35); the lw/3seed config alignment check and its result, before any value; the referee recipe (E2's
features on LCBench curves; 300 random training configs per task; k by E2's rule on 150 random configs); the sets
(random, RE and TPE search-like sets at a fixed budget and seeds, quality-matched on the true value, plain); metrics
(tau-b, top-2 regret with A24 addendum 4's exact random-pair baseline); unit = task; Wilcoxon of search-like minus
matched across tasks; descriptive. Value: it tests whether "plain drop, no matched drop" is general (L29, L30, L31:
fidelity is task-specific). It says nothing about PatchTST or the architect and is never written as RQ2's answer
("a different referee on a different benchmark"). Not needed for a sound RQ2 statement; worth its zero GPU.
For the E5 extension on held-out external tables: s296 holds 296 configs, fewer than E2's 300 training configs, so the
referee recipe must be re-specified there before any held-out value exists (for example, trained on training-side
tables' curves and scored on held-out proposals, which is the screening use RQ2 implies).

### 4.4 Should the approved Zaratan pilot change shape?

No. Keep it as approved: 74 configs per task (one per architecture, n_heads 4, dropout 0.2, instance norm on) on the
three drawn training-side tasks.

* 74 architectures x instance norm on and off breaks the cap under the code's own rule. jobs.py sets each shard's
  limit at 1.5 x (configs x seconds + 200 s), rounded up to a quarter hour, and the worst case at shards x limit x
  7 SU per hour: as approved, 3 x 2.75 h x 7 = 57.75 SU; with 148 configs per task, 3 x 5.25 h x 7 = 110.25 SU, which
  plan refuses; even with the long task split into two shards, 4 x 2.75 x 7 = 77.0 SU (estimates from jobs.py's
  constants, 83 s per long and 18 s per short config).
* 37 architectures x on and off (74 per task) fits (57.75 SU) but buys nothing the full set does not: s296 contains
  all 148 twin pairs of every table. It would also put instance-norm twin values on three families before RQ3X is
  registered.
* The cost bias of an on-only pilot runs the safe way on this project's data (RevIN-on runs hit the 30-epoch cap far
  more often on ETTh1: 63.5% against 0.7%), but that is not guaranteed elsewhere. So the full-set SU cap must be set
  from the pilot's measured seconds per epoch times 30 epochs plus start-up for every config, not from the pilot's
  mean epochs.

---

## 5. The Claude arms

### 5.1 Where they belong

* **Teacher for the SFT warm start: Haiku 5.5, Sonnet 5.5, Opus 5.5.** Pilot on training-side tables only, paired
  with TPE by table and seed; a tier is used only if its paired interval against TPE lies above 0 (the cheaper tier on
  a tie); otherwise TPE episodes are the warm start. Action-only SFT targets; teacher text scrubbed.
* **Secondary comparator family:** one tier (the teacher tier if one passed, else Sonnet 5.5), deployed after the
  adapters are frozen, on ETTh1 and ILI, at least five search seeds per form. The order-preserving anonymised form is
  the only credited one; the named form is descriptive and labelled "contaminated". Never in RQ1's sequence; never
  "Claude beats" from a named deployment.
* **Anonymised references on RQ1-T** (HPO-B meta-test, held-out PatchTST tables): optional, descriptive, after the
  freeze.

### 5.2 Mandatory contamination and audit controls

1. Every credited Claude number comes from an order-preserving anonymised prompt; teacher episodes run only on
   anonymised training-side tables, so no named PatchTST prior is distilled into Qwen.
2. No prompt contains a dataset name, "PatchTST", "ETT", "ILI", arm names or any repository text; the prompt template's
   sha256 is registered and a test scans every logged prompt with the external guard's deny patterns.
3. A model whose release postdates the first public push of this repository (record created_at from the Models API) is
   barred from named target deployments and from teacher duty; the repository's own tables could be in its
   pretraining.
4. Exact model IDs (claude-haiku-5-5, claude-sonnet-5-5, claude-opus-5-5, claude-fable-5-2); response.model logged per
   call; server-side fallbacks off, since a fallback swaps the model mid-search; a refusal or a served-model mismatch
   is a failed search under E4b's worst-case rule.
5. Effort fixed per phase and recorded. These models reject temperature and seeds, and Opus 5.5 and Fable 5.2 always
   think, so a Claude search is not reproducible; the search seed fixes only the oracle's draws and initial configs.
   Full request and response transcripts saved with their sha256.
6. The first-group prior probe, named against anonymised, per Claude arm (descriptive).
7. No Claude call on ETTh1, ILI or a held-out table before the freeze; no Claude result changes a design choice after
   it.
8. Money: $0 until G-S passes; per-phase caps; whole-search pre-reservation at the worst case; the reserve never funds a
   new arm.

### 5.3 Fable 5.2 inside $200

Prices (skill reference): Haiku 5.5 $0.10/$0.50 per million input/output tokens ($0.50/$2.50 above 100K-token
prompts), Sonnet 5.5 $2/$10, Opus 5.5 $4/$20, Fable 5.2 $8/$40 (cache reads $0.20). Back-solving design.md's phase-1
table gives about 63 calls and, at 1,500 output tokens per call, about 94k output tokens per budget-50 episode
(estimate). Then (estimates, output tokens only):

| model | per budget-50 episode at 300 / 1,500 / 3,000 output tokens per call | five budget-100 searches at 1,500 | budget-50 episodes in $110 at 1,500 |
|---|---|---|---|
| Sonnet 5.5 | $0.19 / $0.94 / $1.89 | $11.8 | 116 |
| Opus 5.5 | $0.38 / $1.89 / $3.78 | $23.6 | 58 |
| Fable 5.2 | $0.76 / $3.78 / $7.56 | $47.2 | 29 |

* As a teacher: not sound. At twice Opus 5.5's price, $110 buys about 29 episodes at 1,500 output tokens per call
  against the roughly 300 the SFT plan assumes; thinking is always on, so low output counts are not assured; and a
  pilot of a few episodes cannot show it is a better teacher per dollar.
* As a comparator: sound only as an optional, descriptive, anonymised-only reference on ETTh1, five complete
  budget-100 searches (rule 6), funded from phase-2 money left unspent (for example when no tier passes the teacher
  gate), with a whole-search reservation, after a one-episode cost check on a training table. At 1,500 output tokens
  per call that is about $47; at 3,000 about $95, which the cap cannot carry. No test, no Holm family, no named form.

Allocation within $200: teacher pilot at most $35; teacher set at most $90, only if the gate passes; Claude comparator
family at most $45; Fable 5.2 reference at most $45 and only from unspent phase-2 money; reserve at least $25.

---

## 6. Wording for any future RQ1 sentence

### 6.1 Allowed (fill from committed files only)

* Result: "At equal target-table training epochs (source training not charged; not equal compute: [GPU-hours] of
  training on [n] external tables, [$] of API calls), the picks of five GRPO-trained Qwen3-8B policies (no league) had
  [lower | not different] fresh-seed validation MSE on ETTh1 T=336 than [comparator]: [difference] [95% interval],
  100 search-seed pairs, sign-flip p [p], registered level 0.0125 (fourth registered attempt; Bonferroni over four).
  Conditional on these five policies; policy-level interval [interval]; on the anonymised copy [difference]
  [interval]. Validation only."
* RL attribution: "No difference was shown between the GRPO-trained policies and the same model after SFT without RL
  ([difference] [interval]); the remaining tests of the registered sequence were not reached."
* Null: "Four registered attempts gave no evidence that a GRPO-trained LLM architect beats the same LLM without RL,
  random search, TPE, RE or ASHA on this benchmark's fresh-seed endpoint. The endpoint's room is small: a descriptive,
  post hoc near-oracle beat random search's picks by [x] [interval] seed SD on ETTh1 ([y] in a sensitivity reading),
  and the registered design could detect about [d] seed SD."
* Gate outcome: "Attempt 4 stopped at its registered RL gate: after 40 updates, the policy was not shown to improve on
  its SFT start on [n] validation tables it never trained on ([interval])."
* E4 record: "In E4, the league policy's picks on ETTh1 had lower fresh-seed MSE than a portfolio of the ILI table's
  best configurations (p 1e-5 at budgets 25 and 50); that portfolio was itself worse than random search, and E4's
  registered transfer win, which also required beating warm-started TPE, did not occur."
* RQ1-T, only from its own family: "On HPO-B v3's meta-test ([n] tasks), [result] at 25 and 50 trials (task-level
  Wilcoxon p [p]). This question was posed after three null attempts at RQ1."
* Equal total epochs only beside the warm-started TPE comparison.

### 6.2 Never write

* "league", "competitive", "competitive reinforcement learning", "LeagueTST beats" for any v3 result (A5).
* "learns to search", "in-context search skill", "uses the evaluated configs", "learns from the reward", unless test 1
  rejected, the shuffled-reward and feedback-permutation checks are on the predicted side, and the anonymised
  co-condition held.
* "RL improves" or "RL helps" from a comparison with the untrained base; "beats random search" (or any comparator)
  from a test not reached in the sequence, or without the same-LLM-without-RL result in the same sentence.
* "transfers", "generalises", "zero-shot", "to new datasets" or "to new search spaces" from ETTh1 or ILI; any RQ1
  sentence from RQ1-T; any pooling of attempts, of RQ1 with RQ1-T, or of forecasting held-out tables with HPO-B.
* "fully held out" (say "not trained on; the design was informed by E1's validation tables"); "ceiling" for AB7 (say
  "descriptive, post hoc near-oracle").
* "equal compute", "more efficient", "cheaper"; "equal total epochs" against a cold comparator.
* "significant" for a descriptive row; any p from a descriptive or not-reached row; "no gain" (say "no evidence of a
  gain"); "first" or "novel" (at most, "the lit-scout record found no published pre-registered test of this kind").
* Any ILI-only win; any test-split number beside a search method's name (A31); "state of the art", "designs
  transformers", "discovers architectures" (A11).
* Any Claude or Fable number from a named deployment as evidence; any Claude number without "not reproducible" and
  the contamination caveat; "Claude beats".
* "E4 beat the portfolio, so transfer works"; "a GRPO architect beat a registered comparator" without the
  comparator's weakness.
* "these policies" generalised to "the method" or "GRPO".

Verdict: REVISE
