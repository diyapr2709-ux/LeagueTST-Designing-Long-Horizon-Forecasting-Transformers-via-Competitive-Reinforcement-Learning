# Novelty plan, 1 Dec 2026 (judge of the three-scout arena)

Revised twice with the critic's required changes (REVISE, then REVISE on wording after the re-review; both verdicts
verbatim in docs/verdicts/novelty_plan_2026-12-01.md), before E4b is read. First revision: (REVISE, 1 Dec 2026, 17:20 ET; claim names checked against
docs/e4b_registration.json). No E4b value had been read by the judge, the critic or the committing session.

Written by the independent judge, read-only, at repo commit 705e70fd, from the three scout reports of 1 Dec and the
committed docs named below. No GPU, Modal or Zaratan job ran. Nothing under data/, results/final, results/e4b/search/ or
results/e4b/picks/ was opened and no PICK_E4B row was read, so the judge knows no E4b value. LeagueTST numbers are
quoted from the committed file named beside them and marked [q]. R = the judge re-opened the arXiv abstract page today
with curl; R+F = the judge also searched the arXiv HTML full text for the point stated; S = opened by a scout only.

## 1. Verdict

1. **New**, worded "we found no prior work that ...": an RL-trained LLM architect, its untrained self and classical HPO
   compared at equal training epochs on two enumerated, seeded forecasting-transformer tables, with every pick retrained
   on fresh seeds, preregistered tests and an independent re-score; a measured mechanism for the architect's failure,
   with a registered relabelling control; and a headroom audit of whether these tables could show any optimizer
   beating random search.
2. **Not new**: "LLM or RL search does not beat classical search", "first GRPO for HPO or NAS", a preregistered
   AI-agent-run research programme, rank-against-archive rewards, seed-averaging the incumbent, LLM priors in BO, and
   any league claim.
3. **The paper**: measurement and mechanism, unless the registered E4b primary family gives a win on ETTh1. Section 5
   fixes the framing from registered outputs alone.
4. **Tonight (T0)**: commit this file and amendment AB7 (headroom audit and break-even accounting, both descriptive)
   before `scripts/e4b_analysis.py analyze` runs. Nothing in E4 or E4b changes.
5. **Citations**: 57 abstract pages and 6 full texts re-opened; no id is fabricated and every title matches. One naming
   error in the repo (2611.12791 is not LM-Searcher), four scout overstatements (sections 2 and 8), and two new papers
   (2611.18235, 2606.05860) that are not scoops.

## 2. Citation check

| id | URL | title as on the page | verified | note |
|---|---|---|---|---|
| 2611.04338 | https://arxiv.org/abs/2611.04338 | Patching the Protocol: A Taxonomy of Pre-Registration Repairs in LLM-Proposer Experiments | yes, R+F | Full text confirms frozen criteria, a holdout scored once, equal-budget random-proposer controls and append-only changelogs. But the LLM is the object of study, not the researcher, so "AI-scientist pipeline" overstates it. |
| 2607.23002 | https://arxiv.org/abs/2607.23002 | Adversarial Test-Hardening for AI-Written Code: An Instrument Autopsy and a Pre-Registered Causal Estimate of the Critic Loop | yes, R | Two pre-registered experiments; adversarial review caught an artifact behind p = 9.5e-66. The critic is studied for code tests. |
| 2610.41157 | https://arxiv.org/abs/2610.41157 | Lineage Is Memory: Parent Inheritance and Feedback Disclosure in Short-Budget LLM-Guided Optimization | yes, R | 1,750 pre-registered runs at matched budgets. |
| 2606.11217 | https://arxiv.org/abs/2606.11217 | Preregistration for Experiments with AI Agents | yes, R | "Accepted at ICML 2026 as a Spotlight (Top 5%) Position Paper". About agents as experimental subjects, not as researchers. |
| 2609.34292 | https://arxiv.org/abs/2609.34292 | Pre-registered tests of solid-state-physics-inspired LLM compression: a cluster-level negative result at small-language-model scale | yes, R | A "three-month autonomous research-agent program"; predictions committed to git before pilot data; append-only catalogue; 17 of 18 studies negative. This takes the process claim. |
| 2609.39383 | https://arxiv.org/abs/2609.39383 | From Search to Signal: Search-Value Credit for Evolutionary Automatic Heuristic Design | yes, R+F | The abstract is positive (best mean on 3 of 4 tasks). Full text: 7 seeds, 2,000 responses, a Frozen control; SVC's interval against Frozen is above zero only on TSP; intervals are "descriptive 95%". "Trained about equal to frozen" is our reading, not the authors'. |
| 2607.07984 | https://arxiv.org/abs/2607.07984 | Agentic Neural Architecture Search | yes, R+F | Comments: "NeurIPS 2026". Full text: RE and random search "perform comparably, each winning on three of the six tasks"; "The search space matters more than the search algorithm". The 10-seed Wilcoxon is LLM phase vs the full pipeline. |
| 2610.23977 | https://arxiv.org/abs/2610.23977 | LLM Evolutionary Search Strategies Should be Compared by Tokens | yes, R | With tokens matched, evolution beats sampling by 5% or less on 12 of 15 pairs. No proposer training charged. |
| 2606.21641 | https://arxiv.org/abs/2606.21641 | When Is an LLM Worth It for Hyperparameter Optimization? A Budget-Matched Study on Tabular Data Finds the Warm-Start Is a Default Configuration, Not the Model | yes, R | 40 units, paired tests, bootstrap CIs; seeded random search catches up. |
| 2611.12791 | https://arxiv.org/abs/2611.12791 | Large Language Models as a Universal Searcher for Open-World Automated Machine Learning | yes, R+F | Not "LM-Searcher". Full text: LLaMA-3.1-8B full SFT on about 228,000 NAS-Bench-301 trajectories; GRPO on Qwen3-8B only for chain of thought; trained on one domain, claims cross-task generalization. |
| 2509.05657 | https://arxiv.org/abs/2509.05657 | LM-Searcher: Cross-domain Neural Architecture Search with LLMs via Unified Numerical Encoding | yes, R+F | "EMNLP 2025 Main". Predecessor of 2611.12791; 228k set, LLaMA-3.1-8B SFT; no GRPO in the full text. |
| 2611.02404 | https://arxiv.org/abs/2611.02404 | When Rewards Depend on the Group, GRPO Plays a Tournament | yes, R+F | alpha = -1/(K-1); for within-group win rates GRPO "cannot change" the objective; GRPO ends further from human opinion than the untrained model. 0 hits for "league" and "opponent". |
| 1912.03820 | https://arxiv.org/abs/1912.03820 | Meta-Learning without Memorization | yes, R | ICLR 2020. Without mutually exclusive tasks, the learner solves every task zero-shot and ignores task data; label shuffling is the standard fix. |
| 2212.04458 | https://arxiv.org/abs/2212.04458 | General-Purpose In-Context Learning by Meta-Learning Transformers | yes, R | NeurIPS 2022 Meta-Learning workshop. Memorizing versus generalizing as the number of tasks changes. |
| 2305.08298 | https://arxiv.org/abs/2305.08298 | Symbol tuning improves in-context learning in language models | yes, R | EMNLP 2023. Arbitrary labels force in-context use. |
| 2611.26084 | https://arxiv.org/abs/2611.26084 | RL Can Only Reinforce What It Sees Succeed | yes, R | RL turns hedging into decisions; toy models trained from scratch. |
| 2504.16078 | https://arxiv.org/abs/2504.16078 | LLMs are Greedy Agents: Effects of RL Fine-tuning on Decision-Making Abilities | yes, R | RL fine-tuning helps "by increasing exploration". No venue on the page. |
| 2202.02078 | https://arxiv.org/abs/2202.02078 | Heed the Noise in Performance Evaluations in Neural Architecture Search | yes, R | At an equal number of training runs, seed averaging helps every algorithm. Takes "reseed the incumbent". |
| 2311.15854 | https://arxiv.org/abs/2311.15854 | A systematic study comparing hyperparameter optimization engines on tabular data | yes, R | Normalizes between random and full grid search; closest prior to headroom. No held-out seeds or power in the abstract. |
| 1912.12522 | https://arxiv.org/abs/1912.12522 | NAS evaluation is frustratingly hard | yes, R | ICLR 2020. Many methods struggle to beat the average architecture. |
| 2403.04477 | https://arxiv.org/abs/2403.04477 | Hyperparameter Tuning MLPs for Probabilistic Time Series Forecasting | yes, R | PAKDD 2024. Its metadataset TSBench has 97,200 evaluations. Cite it by this title. |
| 2506.06482 | https://arxiv.org/abs/2506.06482 | TimeRecipe: A Time-Series Forecasting Recipe via Benchmarking Module Level Effectiveness | yes, R | Module-level benchmark, no search methods. The ETTh1, ILI and seed details are the scouts' reading, not re-checked. |
| 2001.00326 | https://arxiv.org/abs/2001.00326 | NAS-Bench-201: Extending the Scope of Reproducible Neural Architecture Search | yes, R | ICLR 2020 spotlight. Seeds per cell are the pragmatic scout's reading, not re-checked. |
| 2611.04838 | https://arxiv.org/abs/2611.04838 | Found by Search, Broken by a Shortcut: Transfer and Tampering of Searched Intrinsic Rewards | yes, R | Half quoted by the frontier scout. No registered difference on the training tasks, but on the held-out task CMA-ES beat random search "in all 3 registered comparisons". |
| 2509.17105 | https://arxiv.org/abs/2509.17105 | GRPOformer: Advancing Hyperparameter Optimization via Group Relative Policy Optimization | yes, R | GRPO for HPO already exists. |
| 2610.04517 | https://arxiv.org/abs/2610.04517 | EvoCast: Reliable Autonomous Research Agents for Iterative Forecasting Architecture Evolution | yes, R | Live LLM agents for forecasting architectures; no RL. |
| 2611.18235 | https://arxiv.org/abs/2611.18235 | NeoResearch: Literature- and Experience-Guided Autonomous Time Series Model Discovery | yes, R (new) | LLMs as forecasting researchers; no RL training or matched classical baselines in the abstract. Not a scoop. |
| 2606.05860 | https://arxiv.org/abs/2606.05860 | GenAutoML: An Agentic Framework for Dynamic Architecture Generation and Optimization in Time-Series Analysis | yes, R (new) | LLM code-writing architects on ETTh1, ETTm1, Weather; under review. Not a scoop. |
| 2611.25100 | https://arxiv.org/abs/2611.25100 | HapBO: Harnessed α-π Bayesian Optimization via Expert Natural Language Priors | yes, R | LLM or expert beliefs through a bounded multiplier; lowest aggregate regret on 40 HPOBench tasks. |
| 2611.40291 | https://arxiv.org/abs/2611.40291 | Alpha-Kitten: League Self-Play Beats Open-Source LLMs at a Stochastic Imperfect-Information Card Game | yes, R | League self-play under non-transitive wins. |

Also re-opened (R), title matching, cited in passing; URL pattern https://arxiv.org/abs/<id>:
- Optimizers and RL: 2610.09239, 2603.24647, 2605.07039 and 2601.16175 (no venue on page), 2609.36652, 2602.03876,
  2602.13575, 2504.13837 (no venue on page), 2506.02355, 2509.07430, 2503.20783, 1912.04871 (ICLR 2021), 2509.24261,
  2510.23393, 2606.29082, 2605.08756, 2505.12285, 2511.23473.
- Statistics and benchmarks: 2311.09480 (NAACL 2024), 2610.23700, 2506.19540 (AutoML 2025), 2304.10255 (IJCAI 2023),
  2502.01276 (AAAI-26), 2510.02721, 2405.15393 (NeurIPS 2024), 2005.02960, 2109.03670 (AutoML 2022).
- Scout-opened only (S): 2204.11051 (piBO), 2505.14756, 2609.19437, 2503.17994, 2609.35456, 2609.12418.

Scoop check: the judge ran three web searches (RL-trained LLM optimizer with relabelling; oracle-against-random headroom
with a minimum detectable effect; GRPO LLM NAS for forecasting against random search, TPE and RE). Nothing closer than the
papers above turned up. ICLR 2027 OpenReview submissions were not searched.

## 3. The contribution story

The field assumes that RL fine-tuning makes an LLM a better searcher (2504.16078), and that a searcher trained on one
domain carries over to others (2611.12791). Adjacent 2026 work already finds that LLM and RL proposers rarely beat
well-run classical search at matched cost (2609.39383, 2606.21641, 2610.23977, 2607.07984, 2603.24647), so that headline
is not ours. Only this project has a setting where every quantity is measured: enumerated, seeded tables; every pick
retrained on fresh seeds; registered tests with an independent re-score; and an architect whose failure can be read off
its lookups.

**C1. Measurement (holds whatever E4b shows).**
- In the pick reseeds registered before E4b, 0 of 82 tests against random search rejected in a method's favour
  [q: docs/E4b_diagnosis.md]; AB7 states whether even the table's best configs could have been shown better.
- Nearest: 2311.15854 (random-to-grid normalization), 1912.12522 (average architecture), 2202.02078 and 2005.02960
  (noise changes winners), 2311.09480 (tuning-curve bands), 2403.04477 (seeded forecasting tables, classical optimizers
  only), 2506.06482 (no search).
- New: a fresh-seed near-oracle set against the registered test's power, as a precondition for reading a null.

**C2. Mechanism (both outcomes are reported, worded as fixed in section 5).**
- E4 evidence: trained architects looked up instance-norm-on configs in 0.01 of ILI lookups, against 0.45 for the
  untrained model; the tables' rankings anti-correlate (Spearman -0.21) [q: docs/E4b_diagnosis.md]. Trained policies were
  +1.59 SD [+1.28, +1.90] worse than untrained on ILI [q: docs/ablations.md; secondary; Welch t interval, not a paired block bootstrap].
- E4b's norelabel2 and league2 arms test the memorization account: 1912.03820 and 2212.04458 in meta-learning,
  2305.08298 in in-context learning. Related results in other settings: 2611.02404, 2611.26084, 2506.02355.
- We found no prior work that uses bijections of one enumerated table's feasible set as the task distribution for RL of
  an LLM optimizer, with a no-relabelling control. Other routes to task diversity: 371 tasks with SFT (2606.29082),
  synthesized environments (2605.08756), NAS-Bench-301 sub-spaces with SFT (2611.12791).
- The rank reward has precedents (2609.36652, 2602.03876, 2602.13575); claim novelty only for the relabelling and the
  measured mechanism.

**C3. Accounting (descriptive).**
- Charged in kind for its training lookups, an RL architect must beat random search by Delta*(K) per deployment to break
  even.
- 2610.23977 charges tokens but no proposer training; 2511.23473 and 2609.39383 match counts without charging training
  against a classical method.

**Not claimed**: a league or competition effect, "designs" forecasters, "first" outside the "no prior work" form, or
equivalence with RE or TPE. RQ2 (the referee) is reported as registered and does not drive novelty (2609.35456,
2609.12418 [S]).

**Hostile readings and answers.** "A one-table policy obviously memorizes it (1912.03820)": trained-searcher papers
(2611.12791) report the opposite from one domain, and ours is a measured case with a registered causal arm. "Two tables,
one model family, 1.5B": scope every sentence to that; T2 item 1 widens the measurement side. "The benchmark cannot
resolve anything": C1 answers this either way, with both answers fixed before E4b is read.

## 4. Work items

### T0: commit tonight, before `scripts/e4b_analysis.py analyze` and before the pick jobs are fetched

**T0-1. Fix the framing.**
- Commit this file as docs/novelty_plan_2026-12-01.md, with a docs/STATE.md line giving its hash and stating that no E4b
  value had been read. After `analyze`, section 5 changes only by a dated note saying it was written after E4b was read.
- Claim: none. Cost: 0. Owner: the owner; the critic agent first checks section 5 against E4b's never-use list (15 min).
- Reading rules fixed by the commit:
  - Mechanism predictions use N14's interval rule (docs/prereg_E4b.md, addendum 2), not the mean-sign `as_predicted`
    field that scripts/e4b_analysis.py writes. No code change.
  - A win is `claims_win` true, plus G4 PASS, plus the verifier's agreement.

**T0-2. Amendment AB7 part 1, headroom audit (register tonight, compute in T1-2).**
Paste into docs/prereg_ablations.md as "Amendment AB7". Label it descriptive and post hoc, designed after E3, E4, K4F and
the PICK reseeds were seen. It carries out A3's registered but undone "noise-floor band from the table's best config on
fresh seeds" (docs/PLAN.md A3).
- (a) **X** = the mean fresh-seed validation MSE of random's picks (item PICK only, seeds 4001 and 4002; E3 random search seeds 0 to 29, picks at budgets 25 and 50 by scripts/picks.py's rule; devices reported) minus a
  near-oracle level, in pooled seed-SD units (0.0132 ETTh1, 0.009787 ILI [q: docs/REPORT_DRAFT.md]).
  - Primary near-oracle: the mean of the top 5 configs by table mean at E3b seed 3001 (ledger item E3b, seed 3001: the 5 configs with the lowest E1 Table.true_value among the 64 with an E3b row; same recipe).
    Sensitivity: E6 table_best, the mean, over its E6 seeds other than 2021 to 2023 (the seeds that selected it), of each seed's lowest val_curve value in epochs 1 to 30 (ledger item E6), labelled optimistic (no
    patience-10 stop).
  - Endpoints: budget 25, budget 50 and their mean (the E4b endpoint). Interval: percentile bootstrap, 4000 resamples,
    seed 0, resampling random search's seeds and, independently, the 5 configs (primary) or the E6 seeds (sensitivity).
- (b) **Y** = the detectable difference of the registered test at 80% power, from files committed before AB7:
  at the E4b endpoint, the range of detectable_primary_n20_sd_units over the six pairs of results/e4b/power.json[<t>].pairs (the range docs/REPORT_DRAFT.md prints); at budget 25 or 50, the range of detectable_80 divided by the pooled seed SD over the ST-power.json rows "<t> picks: <m> vs random @<b>". No other row enters.
- (c) **Class**: "exists" if X's lower end is at least the largest Y; "absent" if X's upper end is below the smallest Y;
  "undetermined" otherwise, or if the primary and sensitivity readings disagree.
- (d) **ILI in-table, held out.** Near-oracles draw uniformly from the top q% (q = 1, 2.5, 5) by the other two seeds'
  mean; random search is replayed on those seeds (30 search seeds, E3 noise rule, `holdout_build` in
  scripts/ablations/plateau.py). Score on the held seed at budgets 25 and 50. Report the simulated power of E3's
  permutation test at its Holm level (2,000 draws, seed 7) and the seeds needed for 80% power.
- (e) **Code**: scripts/ablations/headroom.py (reusing common.py, plateau.py, power.py) writes
  results/ablations/AB7-headroom.json. A test fails if any PICK_E4B row or results/e4b/search or results/e4b/picks path
  is read.
- (f) **Optional**, owner-approved, after PICK_E4B: retrain each table's top 5 configs at seeds 4001 and 4002 under new
  item ORACLE_AB7 on MIG slices, recipe unchanged, ids listed before any run. About 2 SU (rates in docs/prereg_E4b.md,
  addendum 1), charged to the manager. Reported as a check only.

**T0-3. Amendment AB7 part 2, break-even (register tonight, compute in T1-4).**
- S_g = the mean source-training epochs per policy of each GRPO arm (E4: docs/E4b_diagnosis.md D1; E4b: targets.<t>.source_epochs of results/e4b/analysis.json, read only after T1-1).
- Delta*(t, b, K) = random search's mean incumbent regret at budget b minus at b + S_g/(30K) full-run equivalents.
  Pooled-SD units, E3 harness, 30 seeds; ILI held out, ETTh1 in-sample and labelled; b in {25, 50}, K in {1, 10, 100}; random search is replayed to b + S_g/(30K) full-run equivalents (at K = 1 about 290 to 374 beyond b, docs/E4b_diagnosis.md D1), capped at the table's size, and a capped value is labelled.
- Beside it: from that file only, the rows "<t> T<h> grpo_league2_from_<src> vs random fresh@25+50" (advantage = -mean_diff) and "<t> T<h> random vs grpo_league_e4_from_<src> fresh@25+50" (advantage = +mean_diff), over the pooled seed SD; none2 and norelabel2 have no registered row against random and get none; labelled
  "different endpoint, same unit". SU per policy from zrun (48 SU per A100-hour [q: docs/prereg_E4b.md]), reported
  separately.
- Fixed sentence: per arm and target, "below the in-table break-even at every K (different endpoints, descriptive)" if the upper end of its advantage interval is below the mean over b in {25, 50} of
  Delta*(K = 100); otherwise, list the K values reached.

### T1: before the 3 Dec course report (priority order; the report needs T1-1, the rest are cut from the bottom)

- **T1-1. E4b registered analysis, unchanged.** `analyze`, then `scripts/gates.py --item E4b`, the verifier's re-score
  and the critic. The critic's verdict goes verbatim into docs/verdicts/E4b.md; a STATE row records the branch and every
  slot of section 5 with its output path. CPU; the PICK_E4B SU are already committed. Owner: the owner with the
  verifier and critic agents. Already registered.
- **T1-2. AB7 headroom audit.** Gives N1 and C1. CPU, about 4 hours with tests and the verifier re-score. Owner:
  analyst A (suggested: Anirudh, who wrote the AB3 and AB5 independent computations). Prereg: T0-2.
- **T1-3. "What is new" paragraph and fixes.** C1 to C3 in the "no prior work" form; section 6 as a checklist of claims
  not to make; an AI-use paragraph on the agents citing 2609.34292 and 2611.04338 (ICML 2027 requires an AI Disclosure
  Statement); the section 8 corrections. About 2 hours. Owner: the writer.
- **T1-4. Break-even, after T1-1.** Gives C3. CPU, about 2 hours. Owner: analyst B (suggested: Soumitra). Prereg: T0-3.

### T2: the follow-up paper (ranked; each item gets its own dated amendment first)

1. **Resolution audit across public multi-seed tables** (CPU; the spine of a benchmarks paper). AB7's script, unchanged,
   on NAS-Bench-201 (2001.00326), 2403.04477's metadataset and our tables, relating each table's resolution to whether
   RE, TPE and random search separate (2607.07984 asserts "space over algorithm" from six tasks). Data downloaded by a
   person, licences checked, validation columns only. 0 SU, 2 to 4 weeks.
2. **Relabelling-count dose (GPU).** 1, 4 or 16 fixed relabellings against a fresh one per episode, a task-count dose
   as in 2212.04458. Run only if M(t) is "supported" on at least one target. About 420 SU (30 policies per direction at
   about 7 SU each [q: docs/prereg_E4b.md]) plus picks, from the architecture agent's allowance, with the owner's
   approval.
3. **Objective arena, CPU first.** `factorized_controller` trained on mean reward, rank against the group, rank against
   strength-squared rivals, max@k with k = 4 (2510.23393) and a risk-seeking top 0.25 (1912.04871, 2509.24261); 30
   seeds, ILI held out, own Holm family; plus a one-page derivation that the within-group rank is constant-sum
   (2611.02404). The LLM version (about 350 SU) runs only if AB7 says "exists" on ILI and a tail objective wins after
   Holm.
4. **Optimism decomposition per method** (CPU, post hoc). Search-seen, unseen-seed and fresh-seed values; answers why
   TPE's in-table lead does not replicate (docs/ablations.md). Nearest prior 2506.19540.
5. **Prefix handover replay** (CPU). The untrained model's first 20 lookups (RE's population size) seed RE; a controlled
   test of 2607.07984's handover. ILI held out; picks only after an in-table rejection.
6. **ETTh1 seeds 2022 and 2023 for all configs** (Phase B item 1). About 770 SU (4,536 runs: 2,268 configs x 2 seeds, since the top 100 already have
   seeds 2022 and 2023 [q: docs/PLAN.md, E1]; about 0.17 SU each [q: docs/prereg_E4b.md]), architecture agent with approval; only for the benchmark route.
7. **Benchmark release** (Phase B item 3). Croissant, a split loader and code; the ETDataset licence is CC BY-ND 4.0
   [q: docs/prereg_ablations.md], so split CSVs are never redistributed.

SU summary: keep the RL remainder for PICK_E4B overruns and registered relaunches; T1 needs at most T0-2 (f), about
2 SU from the manager; T2 items 2, 3 (LLM version) and 6 total about 1,550 of the architecture agent's 2,500 SU, each
gated and each needing the owner's approval.

## 5. Fixed framings and decision rule (committed before E4b is read)

**Inputs**, all from docs/claims/E4b.json and results/e4b/analysis.json after G4 PASS and the verifier's independent re-score of every input below, including M and NR, which G4 does not recompute. Entry names are those of docs/e4b_registration.json, with <t> the target, <h> its horizon and <src> the other table. t is a target and src
the other table.
- W(t, c): `claims_win` of the entry "<t> T<h> grpo_league2_from_<src> vs <c> fresh@25+50", c in {qwen_prompted_v2, re, tpe, grpo_league_e4_from_<src>, grpo_none2_from_<src>, grpo_norelabel2_from_<src>}; W(t, dec) is that of "<t> T<h> qwen_prompted_v2 vs qwen_prompted fresh@25+50".
- L(t, c): the same entry with `rejected_after_holm` true and `paired_interval.low` > 0 (rule 6 interval, as for W).
- M(t): the N14 class (supported, refuted, undecided) of "grpo_league2_from_<src> minus qwen_prompted_v2" in
  `mechanism_predictions` (analysis.json targets.<t>): supported if predicted_sign is "+" and low > 0, or "-" and high < 0; refuted if the reverse; undecided otherwise, if the key is absent, or with fewer than 5 seed pairs (rule 6).
- NR(t): from the norelabel2 instance-norm interval (minus qwen_prompted_v2) and the descriptive endpoint row
  "norelabel2 vs qwen_prompted_v2" (addendum 1 and N14). Supported if both lie entirely on the predicted side; refuted
  if either lies entirely on the other side; undecided otherwise or with fewer than 5 pairs. Predicted side: predicted_sign of "grpo_norelabel2_from_<src> minus qwen_prompted_v2" for the share; paired_interval.low > 0 for the row "<t> T<h> grpo_norelabel2_from_<src> vs qwen_prompted_v2 fresh@25+50".
- WC(t, c): `worst_case.win` of a W entry; it fails when false and never changes the branch.
- A test or row recorded as not run (fewer than 5 pairs) is neither W nor L; its sentence becomes "<name> was not run (fewer than 5 completed pairs)".
- H(t): AB7's class at the E4b endpoint, from results/ablations/AB7-headroom.json after T1-2's re-score (with S-COST's T1-4 sentence, from results/ablations/AB7-breakeven.json, and its SU per arm, from zrun, the only inputs not from the two files above). It fills N1 only and never chooses a branch. If T1-2 is not done, N1 is omitted (with N-MECH's "and [N1]" and the release sentence's "and the headroom test") and N-PLAIN's title ends at "Tables"; if T1-4 is not done, S-COST omits the T1-4 sentence; the report says so.

**Branch.**
- **Gate**: if G4 fails or the re-score disagrees, no E4b result sentence is written and the report says so. CLAUDE.md
  applies (one fix and rerun; a second failure means docs/BLOCKED.md). The paper uses N-PLAIN, with the E4b block, the NR sentences and the M-sentence replaced by "E4b did not pass its gate and is not reported"; S-ATT stays.
- **WIN** if W(ETTh1, c) for some c in {qwen_prompted_v2, re, tpe}. ILI-only W never gives WIN (addendum 1 B4), and
  neither does W(ETTh1, grpo_league_e4_from_<src>) alone (B3).
- **N-MECH** if not WIN and NR(t) is supported on at least one target.
- **N-PLAIN** otherwise.

**Fixed sentences.**
- **S-E4**: "Version 2 did not show E4's negative transfer on t", if and only if W(t, grpo_league_e4_from_<src>). It shares a
  sentence with t's result against qwen_prompted_v2, and carries B3's caveat: "this contrast is expected to reject even
  if version 2 only returns to the untrained model's behaviour, so it is not evidence that, under version 2's decoding, RL helps on t".
- **S-RL**, from t's result against qwen_prompted_v2 (on ILI, W is S-ILI prefixed "Under version 2's decoding,", B4). W on ETTh1: "Under version 2's decoding, RL training gave better picks than
  the same model without RL on t". L: "The same model without RL gave better picks than version 2 on t". Neither: "No
  difference was shown between version 2 and the same model without RL on t", with the interval.
- **S-REL**: "Relabelling accounts for part of version 2's result on t", only if W(t, grpo_norelabel2_from_<src>). Otherwise nothing is
  credited to relabelling, rank advantages or rivals separately.
- **S-ILI**, for c in {qwen_prompted_v2, re, tpe}: "On the robustness table (ILI), version 2's picks were better than c's (a rejection on the robustness
  table, not an RQ1 result)", for each W(ILI, c). Never "win" on ILI.
- **S-LOSS**: "c's picks were better than version 2's on t", for each L(t, c), c other than qwen_prompted_v2.
- **S-WC**: add "not robust to the registered worst case" where WC fails.
- **S-COST**: every E4b sentence carries "Equal target epochs, source training not charged (A12); not equal compute
  (A6)", with SU per arm and the T1-4 sentence.
- **S-POW**: every non-rejection against RE or TPE carries the registered B6 text verbatim: "E4b cannot detect a
  difference of the size that separates random search, RE and TPE on this endpoint; a non-rejection against RE or TPE
  is expected whatever the method's merit and is not evidence of equivalence" [q: docs/prereg_E4b.md, B6]. Never
  "matches", "equals" or "as good as".
- **S-ATT**: "E4b is the third registered attempt at RQ1 (E4, K4F, E4b); no correction is made across attempts".
- **S-NOREL**: if L(t, grpo_norelabel2_from_<src>): "The same code without relabelling gave better picks than version 2
  on t"; if neither W nor L: "The registered no-relabelling arm was not separated from version 2 on t, so nothing is
  credited to relabelling".
- **S-RIV** (B5): if the entry "<t> T<h> grpo_league2_from_<src> vs grpo_none2_from_<src> fresh@25+50" has rejected_after_holm true: "On t, adding four strength-weighted
  earlier configs to the rank pool changed the picks"; else nothing.
- **S-DEC**: if W(t, dec): "For the untrained model, version 2's decoding gave better picks than E4's on t (mixed LLM
  backend)"; if L(t, dec), the reverse; else nothing.
- **NR sentence**, per target: supported: "A registered arm trained on the source table as is kept the source table's normalization
  choice and gave worse picks than the same model without RL on t (descriptive interval, no registered test)"; refuted: "A registered arm trained on the source
  table as is showed the opposite of the predicted <normalization choice | picks | normalization choice and picks, whichever interval lies on the other side> on t, so the diagnosis's first hypothesis is refuted
  there"; undecided: "A registered arm trained on the source table as is neither clearly showed nor ruled out the
  predicted negative transfer on t".
- **E4b block**, in every branch and in this order: S-E4 with S-RL per target, S-ILI, S-LOSS, S-WC, S-POW, S-REL or
  S-NOREL, S-RIV, S-DEC, S-COST, S-ATT. On ILI every rejection sentence other than S-ILI (which already carries it) adds "(a rejection on the robustness table)"
  (B4). Two targets give two chances to reach N-MECH; the report says so. Each sentence is emitted once; on ILI a W
  against qwen_prompted_v2 appears only as S-ILI.
- **N1**, per table. Exists: "the table's near-best configs beat random search's picks on fresh seeds by more than E4b's registered
  primary test detects at 80% power (descriptive, post hoc audit)". Absent: "even the table's near-best configs
  beat random search's picks on fresh seeds by less than E4b's registered primary tests detect, so even a near-perfect optimizer would have had under 80% power for a
  registered rejection at these budgets (descriptive, post hoc audit)". Undetermined: "the descriptive headroom audit cannot tell whether a near-perfect
  optimizer would have been detected".
- **M-sentence**, about version 2 as a bundle, never about relabelling alone. Version 2 "moved the architect's
  normalization choice toward the target table's, relative to the same model without RL" if M(t) is supported, "away from it" if refuted, and "did not
  measurably move it" if undecided.

**WIN.** Title: "A Preregistered Test of Domain-Randomized GRPO for a Small LLM Architect on
Seeded Forecasting-Transformer Tables".

Abstract: Standard GRPO on one table taught a Qwen2.5-1.5B architect that table's normalization preference, and in a
secondary registered test the trained policies searched a second table worse than the untrained model
[q: docs/ablations.md]. We registered a second version before running it. It relabels the source table by a random
bijection of its feasible set in every episode, decodes only configurations not yet evaluated, and rewards each proposal
by its rank against its group and strength-weighted earlier configurations, without per-group normalization. [If W(ETTh1, re) or W(ETTh1, tpe): "Trained on one table and then frozen, version 2's picks were better than those of
<each such c> on ETTh1 at equal target epochs." Otherwise: ETTh1's S-RL verbatim plus "at equal target epochs", and
ETTh1's S-RL is not repeated in the E4b block; ILI's stays.] Picks were scored on fresh seeds with a paired sign-flip test, Holm correction, a bootstrap interval over
search seeds, the registered worst case and an independent re-score. [The E4b block.] [NR sentence for each target.] [N1.]

Venue: ICML 2027 General, or TMLR.

**N-MECH.** Title: "A Preregistered Negative Result for RL-Trained LLM Architects on Seeded
Forecasting-Transformer Tables".

Abstract: Can RL turn a small language model into an architecture optimizer that beats classical search at equal
target-table training epochs? We enumerated two tables of 2,368 parameter-capped PatchTST-style configurations for long-horizon
forecasting (ETTh1, ILI) with exact, unshuffled validation MSE [q: docs/REPORT_DRAFT.md]. On them we compared a
GRPO-trained Qwen2.5-1.5B architect, the same model without RL, random search, regularized evolution, TPE, ASHA and a
learned screen at equal target-table training epochs (source training not charged). Every pick was retrained on fresh seeds and scored by preregistered tests that
an independent verifier re-scored. In the pick reseeds registered before E4b, no method beat random search after Holm correction
(0 of 82 tests) [q: docs/E4b_diagnosis.md], and [N1]. The tables are flat near the top: 50 and 59 configurations lie
within one seed SD of the best [q: docs/REPORT_DRAFT.md], and the two rankings anti-correlate
[q: docs/E4b_diagnosis.md]. In E4, policies trained on one table adopted its
normalization choice and, in a secondary registered test, searched the other table worse than the untrained model
[q: docs/ablations.md]. [NR sentence for each target]; where supported, the meta-learning memorization account predicts this (1912.03820). A registered second version, which also
relabels the source table by a random bijection in every episode, [M-sentence per target]; [S-E4 and S-RL per target;
S-ILI; S-LOSS; S-WC; S-POW; S-REL or S-NOREL; S-RIV; S-DEC]. Relabelling also removes what field names tell the model, which a secondary test found informative
[q: docs/ablations.md, AB-P], so a loss to the untrained model does not separate the two explanations. [S-COST.] [S-ATT.] We
release the code, the run records and the headroom test.

Venue: ICML 2027 Negative Results, or TMLR.

**N-PLAIN.** Title: "No Registered Win from an RL-Trained LLM Architect on Seeded Forecasting-Transformer Tables, and
How Much Gain the Tables Could Show".

Abstract: the N-MECH abstract through "... worse than the untrained model [q: docs/ablations.md].", then: [NR sentence for
each target.] Then the M-sentence, the E4b block with N-MECH's "Relabelling also removes ..." sentence before S-COST,
and the release sentence.

Venue: ICML 2027 Datasets, Evaluations and Benchmarks (needs T2 item 1), or TMLR.

The owner fills every slot from the output. The critic checks each filled sentence against this rule and the never-use
list, and the filled abstract goes into docs/verdicts/E4b.md beside the critic's verdict.

## 6. Dropped ideas

- **A preregistered, AI-reviewed, AI-run pipeline as the headline.** 2609.34292 already runs an autonomous
  research-agent programme with git-committed predictions; 2611.04338, 2607.23002 and 2610.41157 pre-register LLM
  studies; 2606.11217 gives a template. Kept only as T1-3's AI-use paragraph. The AI-review census (n = 1, self-report)
  is dropped.
- **"First" claims**: GRPO for HPO or NAS (2509.17105, 2611.12791); LLM forecasting-architecture search (2610.04517,
  2611.18235, 2606.05860, 2503.17994); preregistered ML negatives (2609.34292, 2611.04838, 2610.09239); trained no better
  than frozen (2609.39383); equal-budget LLM against classical (2606.21641, 2603.24647).
- **League, self-play or "competitive" framing.** E4b registered no league; rivals in the baseline cannot change the
  expected update (2611.02404); leagues pay off under non-transitive wins (2611.40291), and an MSE order is transitive.
- **Taken novelty claims**: a rank-against-archive reward (2609.36652, 2602.03876, 2602.13575); a decaying LLM prior in
  TPE or BO (2611.25100, 2204.11051, 2505.14756, 2609.19437); reseeding the incumbent (2202.02078).
- **TOST equivalence as its own item**: post hoc margins, and E4b's never-use list bans equivalence wording; the
  seeds-needed part is in AB7 (d). **Test-time GRPO on the target**: 100 full-run equivalents allow a few dozen groups
  of 8, far below test-time RL budgets (2601.16175, 2511.23473).
- **The bijection contamination test (science S4)**: 320 SU or more, confounded with legitimate semantic priors (AB-P's
  anonymised arm also changed the trie); E4b's relabelled arms already give part of it.
- **A benchmark-only datasets paper now**: two datasets and one ETTh1 seed for most configs [q: docs/PLAN.md, E1];
  2403.04477 is broader. Open only through T2 items 1, 6 and 7. **Landscape statistics and top-quantile importance**
  (pragmatic A3, A4): RQ3 description, not novelty; the team's choice after T1.

## 7. Venues

Verified (opened by the judge today):
- **ICML 2027** (https://icml.cc/Conferences/2027/CallForPapers): abstract 14 Jan 2027, paper 22 Jan 2027, AoE. Types
  (https://icml.cc/Conferences/2027/ContributionTypes) include Negative Results ("A failed experiment alone is not
  sufficient"; high bar) and Datasets, Evaluations and Benchmarks. An AI Disclosure Statement is required. An author may
  appear on at most one submission without an eligible reciprocal reviewer.
- **TMLR** (https://jmlr.org/tmlr/acceptance-criteria.html): rolling. Claims against evidence is "the most important
  criterion"; "novelty of the studied method is not a necessary criterion". The safest target in every branch.
- **ICLR 2027 workshops** (https://iclr.cc/Conferences/2027/WorkshopGuidelines): suggested deadline 1 Feb 2027,
  notification by 26 Feb 2027. Tiny and short tracks forbid AI-generated papers. Individual workshops were not verified.
- **NeurIPS 2026 E&D** (https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets): negative results in scope,
  Croissant required. The 2026 cycle has passed.

Not verified: NeurIPS 2027 (the dates page returned 404 today), AutoML 2027, ICBINB 2027, and any venue seen only in
search listings.

Recommendation: decide by 20 Dec. Choose ICML 2027 if T1-2 and T2 item 1 are on track; otherwise TMLR. A short version
can go to an ICLR 2027 workshop once a member has rewritten it.

## 8. Corrections to the existing docs and scout reports

1. **The LM-Searcher name.** docs/related_work_2026-11-26.md (lines 139, 485, 520 to 522, 573, 586, 614) calls 2611.12791
   "LM-Searcher". Its title is "Large Language Models as a Universal Searcher for Open-World Automated Machine Learning"
   (Hu et al. 2026); LM-Searcher is 2509.05657 (EMNLP 2025), its predecessor. The attributed details (LLaMA-3.1-8B SFT on
   about 228k NAS-Bench-301 trajectories; GRPO on Qwen3-8B for chain of thought only) are correct per the full text, so
   only the name changes. docs/STATE.md line 238 has the same label: keep the dated row and add a dated correction.
   docs/related_work.md [1.6] and docs/verdicts/external_comparison.md are already right. The pragmatic scout's "names
   no NAS-Bench-301 or GRPO" holds for the abstract only.
2. **The science scout** presents 2611.04338 and 2606.11217 as AI-scientist pipelines. They are an LLM-proposer study and
   a position paper on agents as subjects; 2609.34292 is the paper that takes the process claim.
3. **The frontier scout** omits 2611.04838's held-out result (CMA-ES beat random search in all 3 registered
   comparisons), and calls 2609.39383's intervals paired t intervals; they are "descriptive 95%".
4. **The science scout's slot N1** cites an E6 oracle-against-random comparison that was never run.
   docs/REPORT_DRAFT.md's E6 table has only patchtst42, table_best and table_best_revin_on (A23 made extra arms
   conditional on credit). N1 now comes from AB7.
5. **The science scout's framings** broke E4b's never-use list ("A preregistered repair"; "makes a 1.5B LLM architect
   transfer"), and its null abstract claimed "no method ... beats random search" for E4b arms, which E4b never tested.
   Section 5 replaces both.
6. **Smaller fixes.** The `as_predicted` flag in scripts/e4b_analysis.py is mean-sign only, so reports use N14 (T0-1).
   Cite 2403.04477 by its title (PAKDD 2024), since TSBench is only its metadataset. Cite only venues shown on an opened
   page; 2504.13837 and 2504.16078 show none.
