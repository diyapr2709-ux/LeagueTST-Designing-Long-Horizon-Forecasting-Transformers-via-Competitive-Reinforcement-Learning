Provenance note (owner's session, 3 Dec 2026): a reasoning document by a read-only analysis agent at HEAD cb01ed0f. Numbers are copied from the result files it names; values marked 'computed here' are arithmetic on those files and are not results until scripts/report.py emits them and the verifier re-scores them. The report uses only the wording allowed in docs/verdicts/. Not a registration.

# RQ2 reasoning: does the referee's ranking hold on the architect's own proposals?

Written 2026-12-03 at HEAD cb01ed0f for the owner and the report writers. Read-only session: nothing under data/ was
opened except that the task allowed data/trainval/MANIFEST.json (not needed, not opened); results/final/,
results/revalidation/ and every CSV or parquet were not opened; no new analysis was run. Every number below names the
file it was read from. Tags: "verified (file)" means read from that file as recorded; "computed here (file)" means a
small arithmetic step on values read from that file, done with .venv/bin/python in this session; "interpretation" means
my reading, not a recorded fact. Wording that enters the report must come from the allowed blocks of
docs/verdicts/E5_e4b.md; section 5 below respects them.

## 1. What the referee is, and what "holds on the proposals" can mean

The referee is one fixed model per table. Verified (scripts/fidelity.py, scripts/e5_referee.py,
leaguetst/search/replay.py `_features`): a scikit-learn GradientBoostingRegressor with 100 trees of depth 3 and
random_state 0, fitted on 300 configs to predict log(best validation MSE of the seed-2021 run). Its features are a one-hot
encoding of the eight mutable fields (patch_len, stride, n_layers, n_heads, d_model, ff_ratio, dropout, instance_norm)
plus the log validation curve and the log training curve of the seed-2021 run up to epoch k. The 300 training configs are
positions 150 to 449 of one fixed permutation (draw seed 150) of the configs that have a seed-2021 run; positions 0 to 149
are E2's 150 evaluation configs. E5 uses the same 300-config model and scores only configs outside those 300.

k per table. Verified (results/fidelity/ETTh1_T336.json, results/fidelity/ILI_T24.json): k is the value in 1, 2, 3
with the highest Kendall tau of plain epoch-k ranking against the final value, ties to the smaller k; it is not chosen by
the referee's own tau. ETTh1 T=336: epoch-k tau -0.064, -0.063, 0.277 at k = 1, 2, 3, so k = 3; the referee's tau
against the final value is 0.800, 0.824, 0.846. ILI T=24: epoch-k tau 0.177, 0.127, 0.088, so k = 1; the referee's tau
against the final value is 0.581, 0.586, 0.564, and against the three-seed mean 0.567, 0.580, 0.582. K1 (tau at least
0.5 at the chosen k) passes on both tables and the referee beats epoch-k ranking on both (A9), so it was kept.

Two facts about the calibration matter for RQ2. First, on ETTh1 the fidelity file's tau against the multi-seed mean
equals its tau against the seed-2021 final value to every digit at all three k (verified, results/fidelity/ETTh1_T336.json),
consistent with every evaluated config having one seed when E2 ran; the later AB-R rerun, with 9 of the 150 having three
seeds, gives 0.838 [0.809, 0.864] against the mean and 0.8456 against the seed-2021 value (verified,
results/ablations/AB-R.json, ETTh1_T336.e2_referee). Second, on ILI the one-seed ceiling, the tau of one full seed-2021
run against the three-seed mean, is 0.675 (verified, results/fidelity/ILI_T24.json tau_one_seed_final_vs_true), so the
referee at one epoch reaches 0.567 / 0.675 = 0.84 of what a full 30-epoch run of the same seed achieves (computed here,
results/fidelity/ILI_T24.json). Against the mean of the two seeds the referee never saw (2022 and 2023), its ILI tau is
0.458 [0.363, 0.550] (verified, results/ablations/AB-R.json, tau_independent_seeds; marked exploratory there), and the
config fields alone give 0.61 against the three-seed mean while the k = 1 curves alone give 0.30 (verified,
docs/ablations.md AB-R section, from results/ablations/AB-R.json).

The referee's advantage over epoch-k ranking at the chosen k is 0.568 on ETTh1 and 0.405 on ILI (computed here from the
two fidelity files), so A24's margin rationale ("0.05 is below one eighth of the advantage", eighths 0.071 and 0.051) is
arithmetically right (computed here).

Where the referee is used. Verified (leaguetst/search/replay.py lines 399 to 430 and 558 to 559): the only search method
that uses a referee is E3's "referee" replay arm (random groups of 8 screened at epoch k, 2 promoted per group, a fresh
gradient-boosted model refitted on every fully trained config so far once 10 exist). The GRPO architect's reward is the
full table lookup (PLAN E4: "table lookups as reward"); no league arm in E4 or E4b scores a proposal with the referee.
Interpretation: RQ2 is therefore an audit of a component the league never used, asked as a prerequisite for a design in
which the referee would score the architect's proposals at epoch k. The report should say that plainly and must not
imply the league ran with a referee.

What "holds on the proposals" can mean. Four readings, from the registered one outward.

(a) Registered (A24, addendum 2): for each architect arm, Kendall tau of the referee's prediction against the table's true
value on the arm's proposals is not lower than on quality-matched random sets by more than 0.05, judged by the lower end
of a t interval over runs at level 1 - 0.05/k. Matched means: for every proposal, a random pick among the 5 unproposed
configs with the same instance_norm value whose true value is nearest (verified, scripts/e5_referee.py; the pick is by
rank position within the instance_norm group over a window of 15 positions each side, with a whole-group fallback,
results/verify/E5_e4b/README.md). This asks whether the architect's specific choices are harder for the referee than
random configs with the same quality band and the same instance-norm mix.

(b) PLAN's original comparison: tau on the proposals against tau on plain random configs of the same size. This asks
whether the proposals, as a set, are as rankable as a random sample of the table.

(c) Absolute: is the referee's tau on the proposals at or above K1's 0.5? Not registered for proposals; descriptive.

(d) Decision-relevant: if the referee had to pick among the proposals, how far from the best proposal would its top-2
land? This is the registered secondary metric, top-2 regret in pooled seed-SD units, stored in every E5 file but not
rendered in the report (verified: results/e5/*.json summary.top2_regret_sd exists; the E5 table in docs/REPORT_DRAFT.md
has no such column).

Readings (a) and (b) can disagree, and on ETTh1 they do; that disagreement is the substance of RQ2.

## 2. What E4's and E4b's E5 results show, per table

The four files, their families and interval levels (verified): results/e5/ETTh1_T336.json, 4 methods, level 0.9875,
k = 3; results/e5/ILI_T24.json, 3 methods, level 0.9833, k = 1; results/e5/ETTh1_T336_e4b.json and
results/e5/ILI_T24_e4b.json, 5 methods each, level 0.99. Pooled seed SD 0.0132 (ETTh1) and 0.00979 (ILI). Runs are search
seeds; every run's scored set is its distinct proposals outside the 300 training configs, 84 to 107 configs per run on
ETTh1 and 114 to 144 on ILI (computed here from the per-run "n" fields). The verifier reproduced both E4b files bit for
bit from an independent implementation (verified, results/verify/E5_e4b/README.md).

The plain random sets reproduce E2's calibration: their mean tau is 0.827 to 0.835 on ETTh1 and 0.558 to 0.568 on ILI
(verified, the "plain" means in all four files), next to E2's 0.846 and 0.567. So the question is entirely about the
proposals and the matched sets.

ETTh1 T=336. Verified (results/e5/ETTh1_T336.json, results/e5/ETTh1_T336_e4b.json), tau_true on proposals, then the
difference against matched sets with its interval, then against plain sets:

- grpo_league_from_ILI (E4, 10 runs): 0.670; -0.046 [-0.103, +0.011]; -0.161 [-0.237, -0.084]; not shown.
- grpo_none_from_ILI (E4, 10): 0.635; -0.053 [-0.115, +0.008]; -0.195 [-0.311, -0.080]; not shown.
- grpo_uniform_from_ILI (E4, 5): 0.720; -0.041 [-0.088, +0.006]; -0.110 [-0.151, -0.069]; not shown.
- qwen_prompted (E4 era, 10): 0.733; +0.020 [-0.021, +0.060]; -0.095 [-0.141, -0.049]; shown (margin set after seen).
- grpo_league2_from_ILI (E4b, 20): 0.723; -0.006 [-0.030, +0.018]; -0.104 [-0.151, -0.057]; shown.
- grpo_league_e4_from_ILI (E4b harness, 20): 0.699; -0.039 [-0.062, -0.015]; -0.132 [-0.189, -0.074]; not shown.
- grpo_none2_from_ILI (E4b, 10): 0.742; -0.014 [-0.075, +0.048]; -0.087 [-0.175, +0.001]; not shown.
- grpo_norelabel2_from_ILI (E4b, 10): 0.735; -0.020 [-0.080, +0.040]; -0.096 [-0.139, -0.054]; not shown.
- qwen_prompted_v2 (E4b, 20): 0.772; -0.002 [-0.025, +0.022]; -0.056 [-0.081, -0.032]; shown.

The matched sets' mean tau is 0.689 to 0.774 on ETTh1 (verified, same files), well below the plain sets' 0.83. So on
ETTh1 restricting a random set to the proposals' quality band and instance-norm mix already costs 0.06 to 0.14 of tau;
after that restriction, four of the five E4b arms sit within 0.02 of their matched sets and E4's league code sits 0.039
below, with an interval entirely below zero whose lower end (-0.062) is below -0.05, so non-inferiority was not shown, and
whose upper end (-0.015) is above -0.05, so a drop beyond 0.05 was not shown either; that is the allowed reading. Interpretation: on ETTh1 the plain-random drop is mostly a property
of where the proposals land, not of the proposals being adversarial to the referee; the matched test was designed to
separate these two, and it does so for version 2's arms. It cannot say which part of "where they land" matters, the
narrow band or the instance-norm mix, because the match fixes both at once (see section 6, item 3).

Why the E4-era ETTh1 arms sit lowest (0.635 to 0.670). Verified (docs/E4b_diagnosis.md, ETTh1 target table, from
results/e4b/diagnosis.json): E4's league GRPO from ILI put 0.83 of its lookups on instance-norm-on configs (random search
0.51, prompted Qwen 0.17) with a median table rank of 1575 of 2,368 (random 1199, prompted Qwen 376), and 0.24 of its
proposals repeated an evaluated config. Verified (docs/REPORT_DRAFT.md E8 table): on ETTh1 instance_norm's main effect is
83.4% of the table's variance, lower mean with it off. Interpretation: those arms proposed mostly from the worse,
instance-norm-on half, where the referee's strongest feature is constant within the set and only architecture fields and
three epochs of curve remain to rank with. Version 2's ETTh1 instance-norm-on share was 0.49 (verified,
docs/verdicts/E4b.md, M row context: version 2 0.49, untrained 0.31, norelabel2 0.64, random 0.51), so its proposals mix
both halves, and its tau (0.723) is back near prompted Qwen's.

The one-seed label on ETTh1. Verified (results/verify/E5_e4b/README.md; docs/REPORT_DRAFT.md E5 caption): nearly every
pool config has one seed on ETTh1, so tau_true there is tau against the seed-2021 value except for the three-seed top 100.
Computed here (results/e5/ETTh1_T336*.json): the largest per-run gap between tau_true and tau_final is 0.002 for
grpo_league_from_ILI, 0.007 for grpo_league_e4, 0.010 for none2, 0.005 for norelabel2, 0.041 for league2 and 0.064 for
qwen_prompted_v2 (the arms that reach the three-seed top 100 more often). A24's headline and secondary metrics are the
same quantity on ETTh1 for the GRPO arms. The critic's final note requires ETTh1 RQ2 prose to say "against the table's
recorded value (one seed for most configs)" (verified, docs/verdicts/E5_e4b.md, final re-review).

ILI T=24. Verified (results/e5/ILI_T24.json, results/e5/ILI_T24_e4b.json):

- grpo_league_from_ETTh1 (E4, 10): 0.507; +0.072 [+0.003, +0.141]; plain -0.061 [-0.139, +0.018]; shown.
- grpo_none_from_ETTh1 (E4, 10): 0.520; +0.115 [+0.063, +0.168]; plain -0.045 [-0.108, +0.019]; shown.
- qwen_prompted (E4 era, 10): 0.549; +0.009 [-0.041, +0.059]; plain -0.015 [-0.068, +0.037]; shown.
- grpo_league2_from_ETTh1 (E4b, 20): 0.557; +0.025 [-0.023, +0.074]; plain -0.001 [-0.070, +0.068]; shown.
- grpo_league_e4_from_ETTh1 (E4b harness, 20): 0.531; +0.089 [+0.047, +0.130]; plain -0.034 [-0.090, +0.022]; shown.
- grpo_none2_from_ETTh1 (E4b, 10): 0.580; +0.040 [-0.014, +0.094]; plain +0.018 [-0.078, +0.114]; shown.
- grpo_norelabel2_from_ETTh1 (E4b, 10): 0.472; +0.061 [-0.030, +0.151]; plain -0.085 [-0.137, -0.033]; shown.
- qwen_prompted_v2 (E4b, 20): 0.553; +0.018 [-0.009, +0.044]; plain -0.012 [-0.040, +0.015]; shown.

On ILI the matched sets' mean tau is 0.405 to 0.540 (verified), below the plain sets' 0.56, and the proposals sit at or
above their matched sets for every arm, with the E4-code arms well above (+0.07 to +0.12). The critic's non-blocking note 2
calls this a property of the matched sets for those proposals, descriptive only, and A24 registers non-inferiority only, so
no superiority sentence is allowed (verified, docs/verdicts/E5_e4b.md). Against plain random configs no ILI arm is ranked
worse except the no-relabelling arm.

Why ILI differs from ETTh1. Interpretation, resting on verified inputs. (i) The referee is weaker on ILI in absolute terms
(0.57 against 0.84 on random configs), so there is less tau to lose; on ETTh1 a random set is easy because instance_norm
splits the table into two well separated halves (E8: 83% of variance), and any set that does not span both halves loses
that easy ordering. On ILI instance_norm's main effect is 3.3% (verified, docs/REPORT_DRAFT.md E8), so matching on it
removes little, and the matched sets are hard for a different reason: adjacent-rank neighbours drawn within a narrow band
are near ties under seed noise (pooled SD 0.0098 on a median MSE of 0.238, verified docs/REPORT_DRAFT.md tabular
benchmark table). (ii) On ILI the E4-code arms proposed from the instance-norm-off half almost exclusively (0.01 on share,
median rank 1420, verified docs/E4b_diagnosis.md ILI target table), yet their tau is not below plain by a shown margin;
on ILI the referee's skill is in the config fields (0.61 alone, verified docs/ablations.md AB-R), which still vary within
that half. (iii) The ETTh1 label is the referee's own training seed; the ILI label is a three-seed mean that the referee's
features see one third of. So the two tables measure different things: on ETTh1, how well three epochs of a run predict
that run's own end across configs; on ILI, how well they predict the config's expected value. Neither is "the referee
ranks the architect's choices worse than random choices" once quality is matched, except E4's league code on ETTh1 by
0.039.

The 10-run arms. Computed here (all four files): a non-inferiority call needs mean difference above (half-width - 0.05).
The 10-run arms' matched half-widths are 0.040 to 0.090 (the report caption computes the same range). Every 10-run GRPO
arm needed a mean improvement of +0.003 to +0.040 over matched sets, so such an arm can pass only when its proposals are
ranked better than matched sets, never when they are merely equal; only qwen_prompted on ETTh1 (half-width 0.040) could
have passed with a drop, of up to 0.010. The two ETTh1 10-run E4b arms (-0.014 and -0.020) needed +0.011 and +0.010. The
20-run arms needed -0.026 to -0.001. "Not shown"
on a 10-run arm is close to uninformative, which is why the critic forbids "inferior" for every "no" row.

The secondary metric nobody has rendered. Verified (results/e5/*_e4b.json summary.top2_regret_sd): the referee's top-2 among
the proposals is within one pooled seed SD of the best proposal on average for every arm on both tables, ETTh1 0.149
(league2) to 0.426 (qwen_prompted_v2), ILI 0.368 (none2) to 0.607 (qwen_prompted_v2); plain random sets of the same
size give 0.37 to 0.39 on ETTh1 and 0.43 to 0.49 on ILI. Computed here: in 8 of 20 league2 runs on ETTh1 and 4 of 20 on
ILI the referee's top-2 contained the best proposal (regret 0). The top-2 intervals that exclude zero are league2 against
matched (-0.222 [-0.388, -0.056]) and against plain (-0.239 [-0.356, -0.122]) on ETTh1 in the E4b file, and E4's
grpo_none_from_ILI against plain (-0.335 [-0.445, -0.225]) in the E4-era ETTh1 file; every ILI interval includes zero
(verified, all four files). No test is registered for this metric, and the matched top-2 values are noisy (the wide
intervals in the same files). Interpretation: the decision-relevant metric looks no worse on the
proposals than on random sets, but the sets are so flat that a regret under one SD is also what a random ranker would
often get; without a random-ranker baseline the number cannot be read as skill (section 6, item 5).

## 3. Is the referee's absolute quality sufficient, and what the flat tables imply

K1's threshold is 0.5 at the chosen k against the final value; both tables pass (0.846, 0.581; verified, fidelity files).
Against the mean of the seeds it never saw, ILI falls to 0.458 (verified, results/ablations/AB-R.json), below the K1 line,
and that column was not computed for ETTh1 (verified, docs/ablations.md AB-R: "not computed"). Interpretation: K1 was met on
the registered quantity; a stricter, seed-independent reading of the same threshold would not have been met on ILI, and
could not be checked on ETTh1. The report may say both, labelled.

Did tau translate into search value? Verified (docs/REPORT_DRAFT.md E3 tables, generated from results/search/E3/*/summary.json):
on ILI the referee arm's regret AUC is 1.22 against random 1.52, epoch-k 1.50 and TPE 1.14; the recorded comparison referee
vs random is p 0.5347 at budget 25 and 0.0352 at 50 with no claimed win (K7 fallback: table only; verified,
docs/REPORT_DRAFT.md recorded comparisons). On ETTh1 the referee arm's AUC is 1.63 against random 1.61 and epoch-k 1.68,
in-sample, no claims. Interpretation: a tau of 0.85 on ETTh1 bought nothing in replay while a tau of 0.58 on ILI came with a
lower, unclaimed, regret. This is the flat-top effect: tau over the whole table or over 100-config sets spanning the quality
range is mostly earned on the bulk, and the search decision lives at the top, where nothing orders the configs.

How flat. Verified (results/table_stats.json): 50 ETTh1 configs and 59 ILI configs lie within one pooled seed SD of the best
multi-seed mean, 340 and 282 within two; the seed-2021 winner of each table ranks 99th (ETTh1, among the 100 three-seed
configs) and 974th (ILI, among 2,368) on the other seeds' mean; over the ETTh1 top 100 the Spearman between the seed-2021
values and the mean of the other two seeds is 0.007 (0.62 and 0.56 for seeds 2022 and 2023, whose values did not select the
set); over all 2,368 ILI configs it is 0.59, 0.53, 0.58. Verified (docs/REPORT_DRAFT.md E3b table, from results/e3b/*.json):
live retrains agree with the table at Spearman 0.93 over 64 stratified configs on ETTh1 but 0.08 within the top 20, and 0.75
and 0.55 on ILI. Interpretation: within the top 2% of either table, one seed's values carry no ordering information, so no
ranker trained on one seed can order the leaders, whatever its tau on the bulk. On ILI the same within-one-SD ties bound
the tau any ranker can earn against a three-seed mean: a Kendall tau counts every pair, and pairs separated by less than
the seed noise are coin flips for the label itself. The one-seed ceiling of 0.675 (verified, results/fidelity/ILI_T24.json)
is that bound made concrete: even a full 30-epoch run of one seed reaches only 0.675 against the three-seed mean. The
referee's 0.567 is 84% of that ceiling (computed here).

The published analogue the report may cite (opened by the lit-scout on 2026-11-25 per docs/related_work.md; this session
opened nothing, and rule 9 requires the report writer to confirm these were opened in the report's own session):
NAS-Bench-101, Ying et al. 2019, arXiv 1902.09635 ([3.2]: top-10% rank correlation between 36 and 108 epochs is 0.365
while whole-table correlations are high); Klein and Hutter 2019, arXiv 1905.04970 ([3.1]: rank correlation between budgets
drops among the top configurations); NAS-Bench-301, Zela et al. 2020, arXiv 2008.09777 ([3.4]: a single stored seed is a
worse estimate of true performance than a surrogate); Yang et al. 2019, arXiv 1912.12522 (A13: two seeds of 32
architectures correlate at Kendall tau 0.48). All four say the same thing our tables say: ranking quality collapses at the
top and across seeds. Egele et al. 2023, arXiv 2307.15422 ([4.6]) is the one-epoch screening baseline our epoch-k arm is.

Sufficient for what. Interpretation. For screening the bulk of a random stream (E3's referee arm) the referee is as good as
its tau says, which is "better than epoch-k" on both tables and "possibly useful" only on ILI. For scoring an architect's
proposals as a cheap reward, which is the use RQ2 is a prerequisite for and which was never run, the E5 numbers say the
referee keeps its calibration-level accuracy on the proposals once quality is matched, but they also say the proposals
sit in a band where its accuracy is lower than on random configs (ETTh1) or where its accuracy is modest to begin with
(ILI). A reward signal with tau 0.55 to 0.75 against the table, on sets where one SD covers dozens of configs, would be a
noisy reward; nothing in results/ measures how noisy a reward GRPO can tolerate here, so the report should not speculate.

## 4. Threats to validity

Each threat is stated with what the files say about it and how the allowed wording already handles it.

(1) Margin set after prompted Qwen's intervals. Verified (docs/PLAN.md A24 addendum): the 0.05 margin was set on 24 Nov
after prompted Qwen's E5 intervals were seen (lower ends -0.017 on ILI and -0.003 on ETTh1 as quoted there). The GRPO arms
of E4 and E4b were scored after the margin existed, so their tests are confirmatory in timing; qwen_prompted and
qwen_prompted_v2 are not, and the critic's never-write list forbids "confirmed" for either. Interpretation: the margin's
stated rationale (one eighth of the referee's advantage over epoch-k) is a decision-relevance argument, not a power
calculation; a margin of 0.05 on a tau of 0.73 is a 7% relative drop on ETTh1 and 9% on a tau of 0.55 on ILI (computed here
from the E5 proposal means). Whether a 7% to 9% drop in tau would matter for a referee-as-reward design is unknown; say so.

(2) Matching on the quantity the tau is computed against. Verified (scripts/e5_referee.py): matched configs are chosen by
nearest true value within the same instance_norm group, and tau_true is computed against that same true value. This is
the right design for "same band, same mix" but it has two consequences. First, the matched set inherits the proposals'
label noise structure (adjacent ranks under seed noise), so the matched tau is itself a noisy, low number on ILI
(0.41 to 0.54), which makes "non-inferior to matched" an easy bar there; the plain-random column is the harder bar and the
report must show both (critic item 2, applied). Second, it answers a conditional question. The unconditional question,
"does the referee rank what the architect proposes as well as it ranks random configs", is answered no on ETTh1 for every
arm and roughly yes on ILI for every arm but norelabel2. The allowed RQ2 paragraph carries both answers, and any sentence
that omits the negative ETTh1 plain differences is on the never-write list (verified, docs/verdicts/E5_e4b.md).

(3) Runs as the unit. Verified (docs/verdicts/E5_e4b.md non-blocking note 4): runs are search seeds and a method's proposals
overlap heavily across runs. Interpretation: the referee is one fixed model, so its error on a particular config is the
same in every run that proposes it; 20 runs that share most of their configs are not 20 independent draws of the
referee's accuracy on "this architect's kind of proposal". The t interval over runs is honest about seed-to-seed variation
in which configs get proposed and in nothing else. Per-run tau_true ranges from 0.288 to 0.703 for league2 on ILI and
0.597 to 0.827 on ETTh1 (computed here, results/e5/*_e4b.json), so the run-level spread is large; a config-level resampling
(section 6, item 4) would show whether the ETTh1 league_e4 drop rests on a few configs.

(4) Power of the 10-run arms. Covered in section 2: half-widths 0.040 to 0.090 against a margin of 0.05, so every 10-run
GRPO arm could show non-inferiority only through a positive mean difference. The report caption already computes the
half-width range from the files (verified, docs/REPORT_DRAFT.md E5 caption: 0.040 to 0.090).

(5) The pool excludes the 300 training configs. Verified (results/verify/E5_e4b/README.md; scripts/e5_referee.py):
proposals among the referee's training configs are dropped before scoring, so each scored set is a subset chosen by the
training draw. The training set is 300 of 2,368, 12.7% of the table (computed here). Interpretation: the drop is random
with respect to the architect, so it does not bias the comparison, but it removes about one proposal in eight and means
"the architect's proposals" in E5 is "the architect's proposals the referee was not trained on". A design that trained the
referee on the search's own fully evaluated configs (E3's referee arm does this) would have no such gap; E5 cannot speak
to that design.

(6) Validation only, table only. Verified (CLAUDE.md rule 2; docs/PLAN.md A31 K7 rule): every number is exact validation
MSE on the replay table; K7 failed on ILI, so ILI results are stated for the table only. RQ2 has no test component and
needs none, but the report must not let "the referee ranks configs" slide into "the referee ranks forecasters", because the
label it ranks against is itself validation MSE of one or three seeds.

(7) Same-seed label on both tables. On ETTh1 the label is the training seed's own final value (section 2). On ILI the
three-seed mean contains the seed-2021 value, and the referee's tau falls from 0.567 to 0.458 when that seed is removed from
the label (verified, results/ablations/AB-R.json). E5's ILI numbers (0.47 to 0.58 on proposals) therefore include a
same-seed component of unknown size on the proposals; AB-R measured it only on E2's 150 random configs. Section 6, item 7.

(8) Family-size sensitivity. The critic computed that decisions are unchanged for families of 8, 9 or 10 methods and that
only norelabel2 on ILI would flip at k = 17 (verified, docs/verdicts/E5_e4b.md process checks), but this cannot enter the
report unless a committed script computes it (rule 5; never-write "robust to the family size").

(9) Prompt and decoding differ between E4 and E4b arms, and E4b's trie decodes only onto unseen configs (verified,
docs/prereg_E4b.md table: "trie of the configs not yet evaluated in the episode"; docs/E4b_diagnosis.md fixes). So the E4b
proposal sets have no repeats by construction while E4's had 0.24 to 0.32 repeats (verified, docs/E4b_diagnosis.md), and E5
scores distinct configs in both cases. The arms are therefore comparable on E5's metric, but league2 against league_e4 is
not a registered E5 contrast, and "version 2 repaired the referee drop" is on the never-write list.

## 5. The honest RQ2 answer, and sentences that would overclaim

Report paragraph, built only from the allowed blocks of docs/verdicts/E5_e4b.md and its final-re-review wording note:

"RQ2 asks whether the referee's ranking holds on the architect's own proposals. The referee (E2: gradient-boosted trees on
the config fields and the first k epochs, k = 3 on ETTh1 and k = 1 on ILI, trained on 300 random configs) ranks 150 random
configs at Kendall tau 0.846 on ETTh1 against the table's recorded value and 0.567 on ILI against the three-seed mean, and
beats plain epoch-k ranking on both tables. On ILI the referee's ranking holds on the architect's current proposals at the
registered margin: non-inferiority at 0.05 was shown for all five E4b arms (lower ends -0.030 to +0.047; 20 or 10 search
seeds), and against plain random configs no arm's proposals were ranked worse except the no-relabelling arm (-0.085
[-0.137, -0.033], 10). The referee's absolute tau on ILI is about 0.55. On ETTh1, against the table's recorded value (one
seed for most configs), non-inferiority at the registered 0.05 margin was shown on the proposals of version 2's league arm
(-0.006 [-0.030, +0.018], 20 search seeds) and of the untrained model with version-2 decoding (-0.002 [-0.025, +0.022], 20;
margin set after prompted Qwen's E4-era intervals were seen); it was not shown for the no-rivals arm (-0.014 [-0.075,
+0.048], 10) or the no-relabelling arm (-0.020 [-0.080, +0.040], 10), whose 10 seeds cannot show it unless the drop is near
zero; for E4's league code the tau was lower than on matched configs (-0.039 [-0.062, -0.015], 20), and neither
non-inferiority nor a drop beyond 0.05 was shown. Against plain random configs every ETTh1 arm's proposals were ranked worse
(differences -0.06 to -0.13): the proposals sit in a narrow quality band, and the matched comparison tests only whether that
band explains the drop. The referee was not used inside the league; E5 is an audit of whether it could be."

Every number in that paragraph is in results/e5/*.json, results/fidelity/*.json and docs/REPORT_DRAFT.md E2 and E5; the
report must render it through scripts/report.py (rule 5), not by pasting this text.

Sentences that would overclaim, with the reason:

- "The referee's ranking holds on the architect's proposals." Missing "ILI" or "at the 0.05 margin against quality-matched
  configs" (never-write list).
- "The referee fails on the GRPO proposals" or "is inferior on E4's code". A "no" is "not shown"; the league_e4 interval is
  above -0.05 at neither end, but the registered reading forbids "inferior".
- "The referee ranks E4's proposals better than random configs on ILI." An interval above zero is not a superiority finding
  under A24.
- "Version 2 repaired the referee drop seen on E4." No registered contrast between league2 and league_e4 in E5.
- "Prompted Qwen's non-inferiority confirms the referee." The margin was set after its intervals were seen.
- "The result is robust to the family size." No committed script computes it.
- "The referee ranks the proposals against the multi-seed mean on ETTh1." Most ETTh1 configs have one seed; say "against
  the table's recorded value (one seed for most configs)".
- "Tau 0.85 on ETTh1 shows the referee is reliable." Tau on the bulk; the top 20 are unordered by any one seed (E3b
  Spearman 0.08; table_stats 0.007), and the E3 referee arm did not beat random on ETTh1.
- "The league used the referee to score proposals." It did not; rewards were full table lookups.
- "The referee is good enough to serve as GRPO's reward." Nothing in results/ measures that.
- Any RQ2 sentence that omits that the ETTh1 plain-random differences are negative for every arm.
- "Top-2 regret shows the referee picks near-best proposals." The secondary metric is not rendered in the report yet, has no
  registered test, and lacks a random-ranker baseline.

## 6. Further CPU-only analyses that could sharpen RQ2, ranked by value per hour

The report is due today (2026-12-03, per the owner's memory note). Items 1 and 2 fit in the hours left; the rest are
for a revision or a later paper. None touches a GPU or a test row; all read results/ledger.jsonl, results/e5/*.json and the
run files under results/search and results/e4b/search. Every item must be generated by a committed script and re-scored by
the verifier before any number enters docs/ (rules 5 and 6).

1. Render top-2 regret in the E5 table (about 0.5 h). The values exist in every results/e5/*.json summary
   (top2_regret_sd: proposals, matched, plain, each with diff and interval). A24 names it the secondary metric and
   addendum 2 says "the plain-random comparison and top-2 regret are reported beside it"; the table shows neither top-2
   column, so a registered reporting promise is unmet. Registration note: none needed beyond A24 and addendum 2; a STATE
   line that the column was added from the existing JSON without recomputation, verifier check that the column equals the
   JSON to printed precision (extend results/verify/E5_e4b/report_table_check.txt). Caption must say: secondary, no test,
   pooled seed-SD units, intervals wide.

2. Referee against plain epoch-k ranking on the same proposal sets (1 to 2 h). A9 kept the referee because it beats
   epoch-k on 150 random configs; nobody has checked that on the proposals, which is the setting where a cheap screener
   would be used. The epoch-k value is in the ledger's val_curve; the computation is one more metric in
   scripts/e5_referee.py's per-run loop (tau of min(val_curve[:k]) against true on the proposals, matched and plain sets).
   Registration note: a dated A24 addendum 3, written before the run, naming the metric, the same runs and files, and that
   it is descriptive (no margin, no decision); report the referee-minus-epoch-k tau difference on proposals with a t
   interval over runs at the same level, beside the same difference on plain sets. Value: it tests whether "beats epoch-k"
   survives on the architect's band; if epoch-k collapses there as it does on random configs (ETTh1 k = 3: 0.277), the
   referee's relative worth on proposals is established even where its absolute tau drops.

3. Decompose the matched comparison (about 2 h). Two extra comparison sets per run: quality-matched ignoring instance_norm,
   and instance_norm-matched without quality matching (random within group). The three differences (both, band only, mix
   only) say how much of the ETTh1 plain-random drop is the band and how much the instance-norm mix. Registration note:
   descriptive addendum fixing the two set definitions and the 200 draws, no decision rule, computed for every arm in all
   four files; label as a decomposition of a recorded difference, not a new test.

4. Config-level uncertainty and the shared-config dependence (about 2 h). (a) Jaccard overlap of proposal sets between
   runs of one arm, to quantify the critic's note 4. (b) Leave-one-config-out influence: for each config in the union of an
   arm's proposals, the change in the arm's mean matched difference when that config is removed from every run; reports
   whether the ETTh1 league_e4 drop (-0.039) rests on a handful of configs. (c) A bootstrap over configs (resample the
   union with replacement, restrict every run's set to the resampled configs, recompute the mean difference), reported
   beside, not instead of, the registered t interval. Registration note: descriptive; the registered interval stays the
   registered one; state in advance that no flag changes on this basis.

5. What any ranker could do (about 2 h). For each proposal, matched and plain set: the share of config pairs whose true
   values differ by less than one pooled seed SD, and Kendall tau restricted to pairs separated by more than one SD. Plus a
   random-ranker baseline for top-2 regret (expected regret of two random picks from the same set), so item 1's column can
   be read. Registration note: descriptive; the 1 SD threshold fixed in the addendum before the run; no test. Value: it
   turns "the proposals sit in a narrow band that is harder to rank" from an interpretation into a measured share, and it
   bounds the tau the label itself permits on each set type.

6. The absolute reading (0.5 h). Per arm, the share of runs with tau_true(proposals) at or above 0.5 (K1's line), and the
   arm mean beside it. Registration note: descriptive re-use of K1's threshold on proposals, explicitly not a test and not a
   K-check; the table shows it with the caveat that K1 was defined on random configs. Low cost, moderate value: it gives
   the reader the one number they will ask for (is it above 0.5 on the proposals), with ILI norelabel2 at 0.472 as the one
   arm below (verified, results/e5/ILI_T24_e4b.json).

7. Seed-independent label on ILI (about 1 h). Recompute every ILI E5 metric against the mean of seeds 2022 and 2023 only,
   as AB-R did for E2's 150 configs. Registration note: exploratory addendum; the target changes, so the 0.05 margin and
   the non_inferior flags do not apply; report proposals, matched and plain taus and their differences with the same t
   interval, labelled exploratory. Not possible on ETTh1 (one seed). Value: removes the same-seed component from the ILI
   "holds" and shows whether the proposals' ranking survives on labels the referee never saw.

8. Pair-level block bootstrap over proposals treating configs as blocks (about 3 h). A fuller version of item 4(c) that
   also resamples the matched draws; only worth doing if a reviewer asks for an interval that reflects the shared-config
   structure. Registration note as item 4.

Not recommended: refitting the referee on the proposals or on more seeds (changes the E2 model, which A24 addendum 2
fixes), any analysis that scores test rows, and any new GPU run.

## Files read

CLAUDE.md; docs/PLAN.md (items, K1, A3, A9, A24 and both addenda); docs/STATE.md (E2, E5 entries of 23 Nov, 24 Nov,
3 Dec); results/fidelity/ETTh1_T336.json, results/fidelity/ILI_T24.json; scripts/fidelity.py; scripts/e5_referee.py;
leaguetst/search/replay.py (Table, `_features`, screened_search, method registry); results/e5/ETTh1_T336.json,
results/e5/ETTh1_T336_e4b.json, results/e5/ILI_T24.json, results/e5/ILI_T24_e4b.json; docs/verdicts/E5_e4b.md;
results/verify/E5_e4b/README.md; docs/REPORT_DRAFT.md (tabular benchmark, resolution, E2, E3b, E3, recorded comparisons,
E5, E8); docs/verdicts/E4b.md (head); docs/E4b_diagnosis.md (summary, deployment tables, fixes); docs/prereg_E4b.md (grep);
results/table_stats.json and scripts/table_stats.py (field definitions); results/ablations/AB-R.json and the AB-R section
of docs/ablations.md; scripts/ablations/referee.py (docstring); docs/related_work.md (sections 3 and 4, appendix table);
docs/HANDOFF_2026-12-01.md section 1d; docs/verdicts/neurips_audit_2026-11-26.md (C5, C6); docs/ISSUES.md and
docs/validation_log.md (E5 rows). Not opened: anything under data/, results/final/, results/revalidation/, any CSV or
parquet, any run file's contents beyond what the E5 JSON records.

## Ten-line summary for the owner

1. The referee is one fixed boosted-trees model per table (config one-hots plus log curves to epoch k; 300 training
   configs; k = 3 ETTh1, k = 1 ILI); it beats epoch-k and passes K1 on both tables (results/fidelity/*.json).
2. The league never used it; E5 audits a component for a design that was not run. The report must say so.
3. ILI: non-inferiority at 0.05 against quality-matched sets shown for all 8 arms across both files; against plain random
   sets no arm worse except norelabel2 (-0.085 [-0.137, -0.033]); absolute tau about 0.55 (results/e5/ILI_T24*.json).
4. ETTh1: shown for league2 and qwen_prompted_v2 (20 seeds) and E4-era qwen_prompted; not shown for the 10-run arms and
   the three E4-era GRPO arms; league_e4 is 0.039 below matched; every arm is 0.06 to 0.20 below plain random
   (results/e5/ETTh1_T336*.json).
5. The ETTh1 label is the referee's own training seed for most configs; its headline and secondary taus are the same
   quantity there, and the prose must say "against the table's recorded value (one seed for most configs)".
6. Matched sets are themselves hard (ETTh1 0.69 to 0.77, ILI 0.41 to 0.54 against plain 0.83 and 0.56), so "non-inferior
   to matched" is a conditional claim; the plain column is the unconditional one and is negative on ETTh1 for every arm.
7. Every 10-run GRPO arm needed a positive mean difference (+0.003 to +0.040) to pass; their "no" rows carry almost no
   information.
8. Tau on the bulk does not reach the top: 50 and 59 configs within one SD of the best, top-20 Spearman 0.08 on ETTh1,
   one-seed ceiling 0.675 on ILI; E3's referee arm did not beat random on ETTh1 (AUC 1.63 vs 1.61) and had no claimed
   win on ILI. Tau 0.55 to 0.85 is "better than epoch-k", not "sufficient as a reward".
9. The registered secondary metric, top-2 regret, is in every E5 JSON and not in the report; rendering it needs no new
   registration and is the highest-value hour left. A referee-vs-epoch-k check on the same proposals is the next.
10. The report paragraph in section 5 uses only the critic's allowed wording; the twelve overclaims listed under it are
    the sentences to strike if they appear.

Correction, 3 Dec 2026 (web lit-scout, docs/web_research_RQ2_2026-12-03.md section D1): the phrase "E5 is an audit of
whether it could be" in section 5 overreaches. Read instead: "The referee was not used inside the league. E5 scores
proposals from architects trained on table lookups, not against the referee; a policy optimized against a learned
scorer moves toward configs the scorer over-rates (Gao et al. 2022), so E5 is a necessary check for a referee-scored
design, not evidence that one would work." The original text is left as written.
