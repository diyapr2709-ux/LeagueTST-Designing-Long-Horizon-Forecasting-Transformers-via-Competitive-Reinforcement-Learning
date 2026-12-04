Provenance note (owner's session, 3 Dec 2026): written by a web-enabled read-only research agent acting as this session's lit-scout (CLAUDE.md rule 9). Section E lists every page it opened, with arXiv id or DOI and URL; the report may cite only those. No dataset was downloaded and no project detail was put into a search. Values quoted from the repository name their files; nothing here is a registration or a result.

# RQ2 web research: does the referee's ranking hold on the architect's own proposals?

Lit-scout and research note, 2026-12-03. Read-only on the repository. Opened in the repo: docs/reasoning_RQ2_2026-12-03.md,
docs/verdicts/E5_e4b.md, docs/verdicts/E5_epochk.md, docs/REPORT_DRAFT.md (benchmark, resolution, E2, E5, A24 addendum 3),
docs/PLAN.md (items, K1, A9, A24 and addenda 1 to 3), docs/related_work.md, docs/related_work_2026-11-26.md,
scripts/e5_referee.py, and docs/prereg_E4b.md (seed lines only). Nothing under data/, results/final/ or results/revalidation/
was opened; no dataset or benchmark file was downloaded; search queries used general technical phrases only; no analysis was
run on project data. Every web page below was read through WebFetch, which returns a model-written reading of the page. For
the entries marked [R] I also pulled the raw page into the scratchpad and checked the quoted sentence or number in the page
text. Numbers about this project are copied from the repo files named and are not results until scripts/report.py emits them.

Status of the reasoning document's section 6: item 1 (top-2 regret column) is rendered in the E5 table of
docs/REPORT_DRAFT.md; item 2 (referee against epoch-k on the same proposals) ran as A24 addendum 3 (critic ACCEPT,
docs/verdicts/E5_epochk.md). Items 3 to 8 are open; section C ranks them with new ones.

## A. Findings, each tagged with its source

### A1. Predictors lose rank correlation on optimizer-chosen, high-quality sets, even when their fit stays good

1. NAS-Bench-301 ran a leave-one-optimizer-out test: a surrogate fitted on every optimizer's data except one, scored on the
   held-out optimizer's architectures (Appendix E.5, Table 7). For the held-out predictor-guided optimizer BANANAS, sparse
   Kendall tau fell to 0.592 (LGB), 0.596 (XGB), 0.567 (GIN), against 0.76 to 0.83 for RE, DE, COMBO and TPE, while R^2
   stayed 0.909 to 0.911. The authors' reason, verbatim: "Predicting BANANAS in the LOOO fashion yields a lower rank
   correlation, because it predominantly selects well-performing architectures, which are harder to rank; however, the high
   R2 shows that the fit is still good." The converse also occurred: leaving out DARTS gave R^2 of -0.09 to -0.15 with
   sparse tau still about 0.78, "due to architectures with many skip connections in the DARTS data that are overpredicted."
   [S4, R]
2. White et al. built a search-like test set by mutating the five best of 50 random architectures, "potentially more closely
   resembling distributions encountered during an actual NAS run" (Section 1). There, "the model-based approaches have
   significantly worse performance compared to the uniform random setting", because "the average edit distance between
   architectures in the test set is low, making it significantly harder for model-based predictors to distinguish the
   performance of these architectures"; learning-curve and zero-cost predictors performed similarly to the random setting,
   and "boosted trees have comparatively stronger performance in this setting" (Section 4.1). Their main test sets are 200
   architectures drawn uniformly at random. [S1, R]
3. Zero-cost proxies: Spearman of synflow on NAS-Bench-201 CIFAR-100 is 0.76 globally and 0.42 on the top 10%; on the top 10%
   it is 0.18 for CIFAR-10 and 0.14 for NAS-Bench-101 (Table 9). The authors: "ranking of top models from a search space is
   also critically important for NAS algorithms" because "we ultimately care about finding those top models." [S5, R]
4. NAS-Bench-101: "the accuracies between 36 and 108 epochs across the top-10% of architectures have a 0.365 correlation"
   (Supplement S3, Figure 7), which the authors use to explain why Hyperband and BOHB gained little (Section 4.1). [S10, R]
   Klein and Hutter: "If only top-performing configurations are considered, the correlation decreases" (Section 3). [S11]
5. One-shot and zero-shot estimators: "better at distinguishing bad architectures (higher P@bottom5%) than distinguishing good
   ones (lower P@top5%)"; on NAS-Bench-301 a one-shot loss had Kendall tau 0.512 but P@top5% 13.8%, while one-shot accuracy
   had tau 0.381 and P@top5% 31.0% (Section 4.1). Estimators carry systematic biases by architecture type, and early in
   training "the larger the model, the easier it is to be underestimated" because larger models converge more slowly
   (Section 5.1). [S2, R]
6. WeakNAS: with limited samples, one predictor fitted to the whole space is "far from accurate to locate top architectures";
   the remedy is to refit weaker predictors progressively on the high-performance sub-space. [S7, abstract]

### A2. Recommended metrics

1. Ning et al. define P@topK (share of true top-K among predicted top-K), BR@K (best true normalized rank among the predicted
   top K) and WR@K, motivated by "Since the ability of differentiating between good architectures matters more than
   differentiating between bad ones, criteria that emphasize more on the relative order of architectures with good
   performances are desired" (Section 3). [S2, R]
2. Ji et al. 2025 use Kendall tau, Precision@T and N@K ("the best actual ranking among architectures with the top-K prediction
   scores"), stating that "the ability to identify well-performing architectures matters more than distinguishing the bad
   ones", and that N@K "directly reflects the result of a basic predictor-based NAS paradigm" (Section 4.1). [S8, R]
3. Sparse Kendall tau: Yu et al. share a rank between two architectures "if their stand-alone accuracies differ by less than a
   threshold (0.1% here)", because "Kendall-Tau is not robust; the ranking of the architectures might be affected by
   negligible performance differences" (Section 3). NAS-Bench-301 adopts it because Kendall tau "is sensitive to noisy
   evaluations", rounding to 0.1% before computing tau (Section 3.1.3). White et al. report Pearson, Spearman, Kendall and
   sparse Kendall tau. [S3; S4; S1]
4. Weighted Kendall tau (Vigna): "discordances between items with high rank are more important than those between items with
   low rank", extended to ties. [S31, abstract]

### A3. Learning-curve and hybrid predictors (the referee's family)

1. Baker et al.'s predictor is the referee's ancestor: a nu-SVR on validation-curve values and their first and second
   differences, architecture features and hyperparameters, trained on 100 randomly sampled configurations and then updated
   online with curves the search has fully observed (Sections 3.1, 3.3, Appendix C). Used for early stopping, "only the
   probability threshold Δ=0.99 resulted in recovering the top model consistently" (Section 4.1). The paper tests depth
   extrapolation but not the gap between the random training sample and the configurations a search proposes. [S6]
2. A 2026 study fits gradient-boosted trees on the first five epochs of telemetry plus sampled hyperparameters over 23,788 runs:
   R^2 0.92 to 0.99 for final accuracy on a held-out set of configurations, with useful prediction after one epoch. The
   abstract reports no evaluation on search-selected or top configurations. [S14, abstract]
3. Egele et al.: training every configuration for one epoch and keeping the top K matched multi-fidelity methods with "an
   order of magnitude less computation". [S13, abstract]

### A4. Seed noise bounds any ranker

1. Two training seeds of 32 random architectures rank them at Kendall tau 0.480 (Section 5.3). [S12, R]
2. A tabular entry is one noisy draw; a surrogate "learns to smooth out the noise" and had lower error against other seeds than
   the table itself on NAS-Bench-101 (Sections 2, 3.1.6). [S4, R]
3. Proxy reliability on LLM-generated architectures tracks the spread of their true quality. Adhikari, Timofte and Ignatov
   fully trained the top 20 delta-generated architectures per LLM for 50 epochs and correlated them with a first-epoch proxy:
   Mistral N = 16, SNR 0.330, Pearson 0.727, Spearman 0.926; Qwen N = 15, SNR 0.011, 0.633, 0.635; DeepSeek N = 12, SNR
   0.011, Pearson 0.076, Spearman 0.495, p 0.102, not significant (Table 1). Their closed form, under bivariate normality,
   makes rank reliability a monotone function of SNR = (cross-architecture variance) / (proxy residual variance), and they
   advise to "verify σ²_arch ≫ σ²_noise before trusting proxy-based rankings" (Appendix C). The companion paper attributes the
   DeepSeek result to a "pure-MNIST top-20" that "compresses full-training accuracy to a 0.7 p.p. range, leaving insufficient
   variance for rank discrimination" (Section 9). Small N, same group, preprints. [S16, R; S15]

### A5. Range restriction, from the selection literature

A predictor's correlation with an outcome, computed in a selected group, underestimates its correlation in the full
population: "the range of predictors as well as of the criterion variable is restricted and this attenuates the
predictor-outcome-correlation"; "attenuation due to range restriction is inversely associated with the selection rate"; and
selection on a compound of variables (indirect restriction) attenuates further. [S30]

### A6. Optimizing against a learned proxy moves outputs to where the proxy is wrong

"As we optimize against the proxy RM, the distribution of our samples shifts out of the training distribution of the RM, and
thus the relation between the proxy and gold scores weakens" (extremal Goodhart, Section 4.2.2). Regressional Goodhart: when
the proxy is the true reward plus noise, selecting on the proxy selects the noise, so the selected items' true reward falls
short of the proxy's prediction (Section 4.2.1). [S9, R] GRPO normalizes rewards "by subtracting the group average and
dividing by the group standard deviation" (Section 4.1.2), so a reward model used there acts through its ordering and spacing
within one group of samples. [S32]

### A7. LLM-driven search with a screener: what is reported about the screener

1. LLM-NAS (hardware-aware) scores LLM proposals with XGBoost on 13 zero-cost proxies, reporting Spearman "approximately 0.90
   with the ground truth" (Section 3.3), and states that the LLM "tends to repeatedly generate safe and familiar
   architectural patterns within limited search space" (Section 1). No correlation is reported on the LLM's own proposals.
   [S17]
2. RZ-NAS (LLM with training-free metrics), AutoBCI (a Forecaster agent predicting full-budget validation from early curves;
   abstract reports only MAE, 2.20 to 1.36 points with ten epochs), OpenArchEvo (surrogate chooses which LLM proposals get
   trained) and COLE (LM-embedding surrogate inside BANANAS, evaluated by random cross-validation; Section 4.1.1) do not report,
   in the parts opened, the screener's ranking quality on the LLM's own proposals against a control. [S18, S19, S20 abstract
   or poster only; S21 full]
3. LLM-PP (GPT-4 as predictor) has "a slight degradation in rank correlation coefficient compared to baseline predictors";
   transferable surrogates "can be used to filter out bad architectures" on new datasets. [S22, S23, abstracts]
4. The only measurement on LLM-generated candidates found is A4 item 3 (a first-epoch proxy, not a learned predictor, on
   12 to 16 architectures per LLM, no matched control). This rests on a handful of searches and pages, several read at abstract
   level, so it is not proof that no such study exists.

### A7b. Statistical practice

1. Colas et al.: "the bootstrap test should never be used for sample sizes below N = 50"; Welch's t-test is recommended for
   few seeds, with a lower alpha when in doubt (Sections 4.5, 5); t-tests with fewer than 5 seeds give high false-positive
   rates (Section 6). [S27, R]
2. Miller: compute clustered standard errors "when questions are drawn in related groups"; "clustered standard errors can be
   over 3X larger than naive standard errors" (Section 2.2); "we therefore recommend using the paired version of the standard
   error estimate wherever practicable" (Section 4.2). The standard error refers to a super-population of questions
   (Section 2). [S26, R]
3. Owen: for crossed, unbalanced random effects (two sets of entities both random), naive bootstrap sampling can be "seriously
   misleading"; the pigeonhole bootstrap resamples rows and columns separately and needs no fitted crossed model. [S25,
   abstract]
4. Bouthillier et al.: variance from data sampling, parameter initialization and hyperparameter choice "impact markedly the
   results"; adding sources of variation to an imperfect estimator brings it closer to the ideal one. [S28, abstract]
5. CONSORT noninferiority extension: "a prestated margin of noninferiority (Δ)" is defined, "specified and preferably justified
   on clinical grounds"; "judgment of the results in relation to the study hypothesis is based on the location of the whole CI
   in relation to Δ"; an interval that crosses the margin leaves the result "inconclusive". [S29]

## B. How each applies to RQ2 here

B1. E5 is a leave-one-optimizer-out test in miniature. The referee was fitted on 300 random configs and is scored on configs
chosen by an architect, which is NAS-Bench-301's LOOO design [S4]. The literature predicts exactly what E5 found on ETTh1: on
a set that "predominantly selects well-performing architectures", rank correlation falls although the fit may be fine.
Magnitudes are comparable: NAS-Bench-301's sparse tau was 0.76 to 0.83 on the held-out sets of RE, DE, COMBO and TPE and
about 0.59 on BANANAS's (the gradient-based optimizers GDAS, DrNAS and PC-DARTS also sat lower, 0.60 to 0.72); the ETTh1 referee falls from about 0.83 on plain random sets to 0.64 to 0.77 on proposals (docs/REPORT_DRAFT.md E5,
plain column -0.06 to -0.20 across both files). So the ETTh1 plain-random drop is the expected range-restriction effect [S30,
S5, S10, S11], not a sign that the architect found the referee's blind spots. The architect was never trained against the
referee, so there was no pressure to find them.

B2. The matched comparison is the right control for that effect, and the literature has no closer precedent. Range
restriction attenuates correlation in proportion to how narrow the selected set is [S30]; Adhikari et al.'s closed form makes
rank reliability a function of the set's spread relative to the predictor's residual [S16]. E5's matched set reproduces the
proposals' distribution of true values and instance-norm mix, so it equalizes the spread term and leaves the residual term,
which is the part that would reveal search-induced covariate shift. White et al.'s mutation sets and NAS-Bench-301's LOOO
compare only against uniform random sets [S1, S4]. The report may describe the matched design as a control for range
restriction; it should not call it standard.

B3. Which half of the referee should degrade. White et al. found model-based predictors degrade on search-like sets while
learning-curve predictors hold, and boosted trees hold comparatively well [S1]. The referee is a Baker-style hybrid [S6]: config
one-hots (model-based) plus k epochs of curves. On ILI, AB-R found the config fields alone give 0.61 and the k = 1 curves alone
0.30 against the three-seed mean (docs/reasoning_RQ2 section 1), so on ILI the referee leans on the part the literature
expects to degrade under shift; on ETTh1 its strongest feature, instance_norm, becomes constant within any set drawn from one
half. Ning et al.'s finding that early-epoch estimates underrate larger models [S2] gives a testable bias: if an arm proposes
larger or smaller models than random search, the referee's residual should shift with size (analysis C4).

B4. Kendall tau over the whole set is not the screener's decision metric. Every predictor paper above that cares about search
reports a top-focused metric beside tau (P@topK, BR@K, N@K, top-10% correlation) because the two diverge [S2, S5, S8]; the
NAS-Bench-301 BANANAS row shows a good fit with weak top ranking [S4]. E5's top-2 regret is the value analogue of N@2 / BR@2,
so the design already contains the right secondary metric, as A24 registered it. What is missing is a baseline: on a set
concentrated in a narrow band, a random pick of two is also close to the best. Without the random-ranker expectation the
rendered column (0.04 to 0.82 seed SD on proposals) cannot be read as skill. This is analysis C1.

B5. Noise floor. With 50 and 59 configs within one pooled seed SD of the best (docs/REPORT_DRAFT.md resolution table) and
matched neighbours drawn within 15 rank positions, many pairs in every set are closer than the label's noise; Kendall tau
counts them as full concordances or discordances. Sparse tau exists for this reason [S3, S4]. Near-ties lower tau equally in
expectation for proposals and their matched sets, so the matched difference is not biased by them, but its variance grows and
the absolute taus (0.41 to 0.54 for ILI matched sets) partly measure the label noise. The ILI one-seed ceiling (0.675) is a
concrete instance of A4 item 1 [S12]. Analysis C2 measures this per set.

B6. What the intervals cover. Per docs/prereg_E4b.md (line 41), "policy seed 100 + s deploys at search seed s", so each E4b
search seed is a separately trained policy. Runs are then independent draws of the arm's proposal set, and heavy config
overlap between runs reflects a concentrated policy, not dependence between runs. A t interval over search seeds is the
standard unit [S27], is preferred over a bootstrap at these run counts [S27], and the per-run proposals-minus-matched
difference is the paired design Miller recommends [S26]. The interval is conditional on one fitted referee (one 300-config
training draw), the recorded table values and their seed noise; Bouthillier et al.'s point is that the omitted sources
(here, the referee's training draw) can matter [S28]. The configs are not a sample from a larger population: the table is the
whole feasible space of 2,368 configs. So the crossed-design worry (runs and configs both random, [S25, S26]) applies only if
the report generalizes beyond this table, which it should not. If E4's arms also train one policy per seed, the same holds
for them; I did not check.

B7. The identical ILI norelabel2 sets (search seeds 5 and 6). If the two policies (policy seeds 105 and 106) were trained
independently and converged to the same output, counting both is correct under seeds-as-units; if they shared a checkpoint,
the run is counted twice. Checking the two adapters' hashes settles it; the current disclosure is safe either way.

B8. The margin. CONSORT asks for a prestated, justified margin and reads results by the whole interval's position against it
[S29]. For E4-era qwen_prompted the margin was set after its own intervals were seen, so its "yes" is not a test; for
qwen_prompted_v2 it was set on its predecessor's data, which the caption calls weaker evidence. The critic's "not shown"
equals CONSORT's "inconclusive"; league_e4 on ETTh1 (-0.039 [-0.062, -0.015]) is CONSORT's case of a significant
difference that leaves non-inferiority inconclusive, which the allowed wording already states. Two-sided intervals at
1 - 0.05/k give one-sided error 0.025/k for the non-inferiority call, the CONSORT convention (two-sided 95% for one-sided
2.5%) with Bonferroni.

B9. RQ2's purpose and Goodhart. The report says the referee was not used in the league, and the reasoning note ends "E5 is an
audit of whether it could be." Gao et al. show that once a policy is optimized against a learned proxy, its outputs leave the
proxy's training distribution and proxy and true scores diverge [S9]. E5's proposals come from architects rewarded by full
table lookups, which is the pre-optimization case. E5 therefore measures a necessary condition for a referee-scored design,
not its sufficiency. Under GRPO the reward would also act within groups of samples, normalized by group mean and SD [S32],
and on the source table during training, whereas E5 scores deployment proposals pooled over a whole search on the target
table. Both differences limit what E5 can say about the referee as a reward.

B10. Related-work claim to correct. docs/related_work_2026-11-26.md says "No prior paper tests a predictor on LLM-chosen
candidates specifically." Adhikari et al. 2026 [S15, S16] test a first-epoch proxy on LLM-generated architectures and find
reliability collapses when the LLM's pool is narrow, which is B1's mechanism. The defensible claim is narrower: among the
pages opened, no study tests a learned predictor on an LLM architect's own proposals against quality-matched controls.

## C. Further analyses, ranked by scientific value per hour for a report due now

All are CPU only, read results/ledger.jsonl, results/e5/*.json and the run files E5 already reads, and change no registered
flag. Each needs a dated A24 addendum written before any value is computed, a committed script with tests on synthetic
fixtures, the verifier's independent re-score and the critic before any number enters docs/ (rules 5 and 6). CPU time is
seconds to minutes for every item; the hours below are coding, tests and review. Items 1, 2 and 6 fit in one addendum.

C1. Random-ranker baseline for top-2 regret (new; the first half of the reasoning note's item 5). About 0.5 to 1 h.
What it shows: whether the rendered top-2 regret column (0.04 to 0.82 seed SD on proposals) reflects the referee's skill or
the flatness of the set. For each run's proposals, matched and plain sets, compute the exact expected regret of two uniform
picks: with true values sorted ascending v(1) to v(n), E = sum over i from 1 to n-1 of (v(i) - v(1)) (n - i) / C(n, 2), in
pooled seed-SD units; report it beside the referee's regret and their difference, t interval over search seeds at the file's
level. Registration note: descriptive, formula fixed in the addendum (no simulation, no generator seed), same runs, pool and
referee as E5; no margin, no decision. Literature: BR@K and N@K [S2, S8]; top-10% correlations [S5]; Baker's need for
Δ = 0.99 to keep the top model [S6]. Highest value per hour: it makes an already rendered registered metric readable.

C2. What the label permits on each set (rest of item 5, plus spread). About 1 h, same addendum.
What it shows: for each run and set type, (a) the SD and interquartile range of the true values, which turns "the proposals
sit in a narrow quality band" from an assertion into a measured ratio against plain sets; (b) the share of pairs whose true
values differ by less than one pooled seed SD; (c) Kendall tau restricted to pairs separated by more than one SD (a
pair-threshold sparse tau, which avoids the grid offset of the rounding version [S3, S4]). Expected pattern if B1 is right:
proposals' and matched sets' spread is below plain sets', the within-1-SD share is higher, and the matched difference
survives on the separated pairs. Registration note: descriptive; threshold equals each file's seed_sd, fixed before; state
that ETTh1's pooled SD comes from the three-seed top 100 and is assumed for the one-seed bulk. Literature: [S3, S4, S16, S30,
S12].

C3. Seed-independent label on ILI (item 7). About 1 h.
What it shows: whether the ILI "holds" survives on labels the referee never saw (mean of seeds 2022 and 2023). AB-R found the
referee's ILI tau falls from 0.567 to 0.458 on random configs when seed 2021 leaves the label; if proposals and matched sets
fall alike, the matched result stands; if not, the ILI reading has a same-seed component. Registration note: exploratory;
target changes, so the 0.05 margin and the flags do not apply; same t interval; not possible on ETTh1. Literature: one
stored seed is a noisy label [S4]; seed-to-seed tau 0.48 [S12].

C4. Referee bias and pick optimism on the proposals (new). About 1 h.
What it shows: tau ignores bias, yet the LOOO DARTS row shows a surrogate can rank well while overpredicting a whole region
[S4], and estimators misjudge architecture types systematically [S2]. Per run and set type: mean residual (prediction minus
target) and the residual of the referee's top-2 picks, against the referee's own target (log seed-2021 best) and against log
true, plus the residual's slope on model size (n_layers, d_model) to test the early-epoch size bias [S2]. Proposals' pick
residual more negative than matched sets' would be the regressional-Goodhart signature [S9] that a referee-as-screener design
would meet. Registration note: descriptive; both targets and the size fields fixed in advance; no decision. Literature: [S2,
S4, S9].

C5. Decompose the matched comparison (item 3). About 2 h.
What it shows: how much of the ETTh1 plain drop is the band and how much the instance-norm mix (band-only matching; mix-only
random sets within norm group). This is the direct versus indirect restriction split [S30]. Most informative for the E4-era
ETTh1 arms (0.83 instance-norm-on share); for league2 the mix is already near random (0.49 against 0.51, per the reasoning
note), so its drop is band by construction. Registration note: descriptive, set definitions and 200 draws fixed, all arms in
all four files. Literature: [S30, S1].

C6. Absolute reading (item 6). About 0.5 h, bundle with C1 and C2.
What it shows: per arm, the share of search seeds with tau on proposals at or above 0.5. Registration note: descriptive re-use
of K1's threshold, explicitly not a K-check; caption says K1 was defined on random configs. Low scientific value, near-zero
marginal cost.

C7. Overlap and fragility (items 4a and 4b). About 1.5 h.
What it shows: Jaccard overlap of proposal sets between search seeds of one arm (quantifies the critic's note 4), and
leave-one-config-out influence on the arm's mean matched difference (does ETTh1 league_e4's -0.039 rest on a few configs?).
Registration note: descriptive; no flag changes. Literature: clustered dependence [S26]; crossed designs [S25]. Read with B6:
overlap does not invalidate the t interval for this table.

C8. Referee training-draw sensitivity (new). About 1.5 h.
What it shows: the variance the registered interval conditions away. Refit the same gradient-boosted model on, say, 20
alternative 300-config draws from the non-E2-evaluation configs, rerun E5's differences, report their spread. Optionally refit
config-only and curve-only referees to see which half degrades on proposals [S1]. Registration note: exploratory sensitivity
that never replaces E2's model (the reasoning note's "not recommended: refitting the referee" concerns replacing it, which
this does not do); state that proposals inside each refit's training draw are dropped, as E5 does. Literature: [S28, S1].

C9. Config-level bootstrap or pigeonhole bootstrap (items 4c and 8). About 2 to 3 h. Lowest.
What it shows: uncertainty if configs were a sample from a larger space. Here the table is the whole feasible space, so this
answers a question RQ2 does not ask (B6). Do it only if a reviewer asks to generalize beyond the table; then use Owen's
pigeonhole bootstrap (resample search seeds and configs independently), which needs no fitted crossed model [S25].

Not recommended now: a weighted Kendall tau [S31] (another set-level metric without a decision; C1 and C2 cover the top and
the ties); replacing the E2 referee; any GPU run; any superiority test on ILI; anything touching test rows.

If no time remains for any addendum, the report can carry the limitations of section D instead; only C1 changes how an
already rendered column may be read, so it is the one to run if one can be run.

## D. Wording the literature supports or forbids

Does the literature say E5 has a flaw? Not in the computation. It supports three design limitations that the report must
state, one overreach in the internal reasoning's wording, and one related-work claim that is now wrong:

1. Scope against optimization (Gao et al. [S9]). The sentence "E5 is an audit of whether it could be" (docs/reasoning_RQ2,
   section 5) overreaches. Replace with: "The referee was not used inside the league. E5 scores proposals from architects
   trained on table lookups, not against the referee; a policy optimized against a learned scorer moves toward configs the
   scorer over-rates (Gao et al. 2022), so E5 is a necessary check for a referee-scored design, not evidence that one would
   work." The report caption's "E5 audits a component of a design that was not run" is acceptable with that sentence beside
   it.
2. Headline metric (Ning et al. [S2]; Ji et al. [S8]; Abdelfattah et al. [S5]; NAS-Bench-301 [S4]). "Holds" must be scoped
   to rank correlation over the proposal set. Supported: "E5's headline is Kendall tau over each run's distinct proposals;
   predictor studies in NAS report top-focused metrics beside it because the two diverge (for example, a surrogate with R^2 0.91
   had sparse tau 0.59 on a predictor-guided optimizer's architectures). E5's registered secondary metric, top-2 regret, is
   that kind of metric; it has no test and, until a random-pick baseline is shown, cannot be read as skill."
3. What the intervals cover (Bouthillier et al. [S28]; Colas et al. [S27]). Supported: "t intervals over search seeds, one
   trained policy per seed, conditional on the one fitted referee and the recorded table values; they do not include variance
   from the referee's 300-config training draw or from the labels' seed noise. A t interval rather than a bootstrap follows
   Colas et al. (2019) at these run counts." Say "the referee" (one fitted model), never "gradient-boosted referees".
4. The ETTh1 plain drop. Supported, with "consistent with" until C2 measures spread: "On ETTh1 the referee ranks every arm's
   proposals worse than plain random configs. This is consistent with range restriction: a predictor's rank correlation falls
   on any set narrowed toward good configs (Zela et al. 2020, leave-one-optimizer-out; Abdelfattah et al. 2021; Ying et al.
   2019; Klein and Hutter 2019), and the matched comparison holds the band and the instance-norm mix fixed." The allowed block
   in docs/verdicts/E5_e4b.md keeps priority; this adds a citation, not a claim.
5. Non-inferiority vocabulary (CONSORT [S29]). "Not shown" may be glossed as "inconclusive at the 0.05 margin", CONSORT's term,
   if the critic agrees. Mark the E4-era qwen_prompted rows "post hoc margin" in the row itself, not only in the caption,
   because CONSORT's margin is prestated and that margin was set on those rows' own intervals.
6. Related work (Adhikari et al. [S15, S16]). Replace "No prior paper tests a predictor on LLM-chosen candidates
   specifically" with: "Adhikari et al. (2026) validated a first-epoch proxy on 12 to 16 LLM-generated architectures per model
   and found its rank correlation tracks the spread of the pool (Spearman 0.926, 0.635, and 0.495 not significant); among the
   pages we opened, no study tests a learned predictor on an LLM architect's proposals against quality-matched controls.
   LLM-driven searches that use a screener report its quality on benchmark or held-out samples (Zhu et al. 2025)."

Forbidden by the literature (in addition to the never-write lists in docs/verdicts/E5_e4b.md and E5_epochk.md):

- "The referee could serve as the architect's reward" or "E5 shows the referee is usable inside the league" [S9].
- "The architect's proposals are adversarial to the referee" or "the architect exploits the referee": the architect was never
  trained against it, and the plain drop is what range restriction predicts [S4, S30].
- "Tau of about 0.7 on the proposals means the referee picks near-best proposals" [S2, S4, S5].
- "Top-2 regret under one seed SD shows skill" before C1's baseline exists.
- "First test of a predictor on LLM-proposed candidates" [S15, S16].
- "The matched design is the standard evaluation" (no source opened uses it; it is a defensible extension of LOOO and
  mutation-set evaluations [S1, S4]).
- Any claim about configs outside the 2,368-config table (B6).

## E. Sources opened

Read mode: "full" means the HTML full text was opened and searched for the passages cited (long pages were read in parts;
where WebFetch returned only part of a page this is noted); "abstract" means only the abstract page. [R] marks a raw-text
check of the cited sentence or number.

- S1. How Powerful are Performance Predictors in Neural Architecture Search? White, Zela, Ru, Liu, Hutter. 2021 (NeurIPS
  2021). arXiv 2104.01177. https://arxiv.org/abs/2104.01177 (abstract) and https://ar5iv.labs.arxiv.org/html/2104.01177
  (full; first 100,000 of 113,465 characters). [R]
- S2. Evaluating Efficient Performance Estimators of Neural Architectures. Ning, Tang, Li, Zhou, Liang, Yang, Wang. 2020
  (NeurIPS 2021). arXiv 2008.03064. https://arxiv.org/abs/2008.03064 (abstract) and
  https://ar5iv.labs.arxiv.org/html/2008.03064 (full; first 100,000 of 152,204 characters). [R]
- S3. How to Train Your Super-Net: An Analysis of Training Heuristics in Weight-Sharing NAS. Yu, Ranftl, Salzmann. 2020.
  arXiv 2003.04276. https://ar5iv.labs.arxiv.org/html/2003.04276 (full, metrics section and Appendix B).
- S4. Surrogate NAS Benchmarks: Going Beyond the Limited Search Spaces of Tabular NAS Benchmarks (NAS-Bench-301). Zela,
  Siems, Zimmer, Lukasik, Keuper, Hutter. 2020 (v4 2022). arXiv 2008.09777. https://ar5iv.labs.arxiv.org/html/2008.09777
  (full, both parts, including Appendix E.5 Table 7 and F.3). [R]
- S5. Zero-Cost Proxies for Lightweight NAS. Abdelfattah, Mehrotra, Dudziak, Lane. 2021 (ICLR 2021). arXiv 2101.08134.
  https://ar5iv.labs.arxiv.org/html/2101.08134 (full; Tables 9 and 10). [R]
- S6. Accelerating Neural Architecture Search using Performance Prediction. Baker, Gupta, Raskar, Naik. 2017. arXiv
  1705.10823. https://ar5iv.labs.arxiv.org/html/1705.10823 (full).
- S7. Stronger NAS with Weaker Predictors (v1: Weak NAS Predictors Are All You Need). Wu, Dai, Chen, Chen, Liu, Yu, Wang,
  Liu, Chen, Yuan. 2021 (NeurIPS 2021). arXiv 2102.10490. https://arxiv.org/abs/2102.10490 (abstract).
- S8. Loss Functions for Predictor-based Neural Architecture Search. Ji, Feng, Fan, Sun. 2025. arXiv 2506.05869.
  https://arxiv.org/abs/2506.05869 (abstract) and https://arxiv.org/html/2506.05869 (full). [R]
- S9. Scaling Laws for Reward Model Overoptimization. Gao, Schulman, Hilton. 2022 (ICML 2023). arXiv 2210.10760.
  https://ar5iv.labs.arxiv.org/html/2210.10760 (full). [R]
- S10. NAS-Bench-101: Towards Reproducible Neural Architecture Search. Ying, Klein, Real, Christiansen, Murphy, Hutter. 2019.
  arXiv 1902.09635. https://ar5iv.labs.arxiv.org/html/1902.09635 (full). [R]
- S11. Tabular Benchmarks for Joint Architecture and Hyperparameter Optimization. Klein, Hutter. 2019. arXiv 1905.04970.
  https://ar5iv.labs.arxiv.org/html/1905.04970 (full; one sentence used).
- S12. NAS evaluation is frustratingly hard. Yang, Esperança, Carlucci. 2019 (ICLR 2020). arXiv 1912.12522.
  https://ar5iv.labs.arxiv.org/html/1912.12522 (full). [R]
- S13. Is One Epoch All You Need For Multi-Fidelity Hyperparameter Optimization? Egele, Guyon, Sun, Balaprakash. 2023. arXiv
  2307.15422. https://arxiv.org/abs/2307.15422 (abstract).
- S14. Predicting Deep Neural Network Training Outcomes from Early Training Telemetry. Naik, Nguyen, Singh. 2026. arXiv
  2608.03709. https://arxiv.org/abs/2608.03709 (abstract).
- S15. Delta-Based Neural Architecture Search: LLM Fine-Tuning via Code Diffs. Adhikari, Timofte, Ignatov. 2026. arXiv
  2605.04903. https://arxiv.org/abs/2605.04903 (abstract) and https://arxiv.org/html/2605.04903 (full; first 100,000 of
  113,610 characters).
- S16. Convergence Theory for Iterative LLM-Based Neural Architecture Search: A Parametric Cross-Entropy Framework with
  Closed-Form Proxy Reliability. Adhikari, Timofte, Ignatov. 2026. arXiv 2605.30103. https://arxiv.org/abs/2605.30103
  (abstract) and https://arxiv.org/html/2605.30103 (full; first 100,000 of 104,982 characters; Table 1). [R]
- S17. LLM-NAS: LLM-driven Hardware-Aware Neural Architecture Search. Zhu, Zhang, Huang. 2025. arXiv 2510.01472.
  https://arxiv.org/html/2510.01472v4 (full).
- S18. RZ-NAS: Enhancing LLM-guided Neural Architecture Search via Reflective Zero-Cost Strategy. Ji, Zhu, Yuan, Huang. 2025
  (ICML 2025). No arXiv id seen. https://icml.cc/virtual/2025/poster/46224 (poster abstract only).
- S19. AutoBCI: Forecast-Guided Agentic Neural Architecture Discovery for EEG-Based Brain-Computer Interfaces. Jiang, Ding,
  Zhang, et al. 2026. arXiv 2609.35456. https://arxiv.org/abs/2609.35456 (abstract).
- S20. Large Language Model-Guided Evolutionary Discovery of Native Neural Architectures for Spiking Sequence Modeling
  (OpenArchEvo). Zhao, Wu, Zhu, Lu. 2026. arXiv 2609.40258. https://arxiv.org/abs/2609.40258 (abstract).
- S21. Towards Code-Oriented LM Embeddings for Surrogate-Assisted Neural Architecture Search. Somu, Balakrishnan, Kravtsov,
  McDaniel, Zutty. 2026. arXiv 2605.15649. https://arxiv.org/html/2605.15649v1 (full).
- S22. LLM Performance Predictors are good initializers for Architecture Search. Jawahar, Abdul-Mageed, Lakshmanan, Ding.
  2023 (ACL Findings 2024). arXiv 2310.16712. https://arxiv.org/abs/2310.16712 (abstract).
- S23. Transferrable Surrogates in Expressive Neural Architecture Search Spaces. Qin, Kadlecová, Pilát, Cohen, Neruda,
  Crowley, Lukasik, Ericsson. 2025. arXiv 2504.12971. https://arxiv.org/abs/2504.12971 (abstract).
- S24. Rank-Reliable Teacher-Guided Fitness Approximation for Expensive Evolutionary Optimization: A TinyML Architecture Search
  Study. Garai, Samui. 2026. arXiv 2609.30553. https://arxiv.org/abs/2609.30553 (abstract; opened, not cited above: its rank
  measurements are on a fixed population, not on search-generated candidates).
- S25. The pigeonhole bootstrap. Owen. 2007 (Annals of Applied Statistics 1(2)). arXiv 0712.1111.
  https://arxiv.org/abs/0712.1111 (abstract).
- S26. Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations. Miller. 2024. arXiv 2411.00640.
  https://arxiv.org/html/2411.00640v1 (full). [R]
- S27. A Hitchhiker's Guide to Statistical Comparisons of Reinforcement Learning Algorithms. Colas, Sigaud, Oudeyer. 2019.
  arXiv 1904.06979. https://ar5iv.labs.arxiv.org/html/1904.06979 (full). [R]
- S28. Accounting for Variance in Machine Learning Benchmarks. Bouthillier et al. 2021. arXiv 2103.03098.
  https://arxiv.org/abs/2103.03098 (abstract).
- S29. Reporting of Noninferiority and Equivalence Randomized Trials: Extension of the CONSORT 2010 Statement. Piaggio,
  Elbourne, Pocock, Evans, Altman. 2012. JAMA 308(24):2594-2604. No arXiv id; DOI 10.1001/jama.2012.87802.
  https://jamanetwork.com/journals/jama/fullarticle/1487502 (full; first 100,000 of 129,893 characters).
- S30. Correcting the predictive validity of a selection test for the effect of indirect range restriction. Zimmermann,
  Klusmann, Hampe. 2017. BMC Medical Education 17:246. No arXiv id; DOI 10.1186/s12909-017-1070-5.
  https://pmc.ncbi.nlm.nih.gov/articles/PMC5725878/ (full).
- S31. A Weighted Correlation Index for Rankings with Ties. Vigna. 2014 (arXiv v3, October 2014; venue not checked).
  arXiv 1404.3325. https://arxiv.org/abs/1404.3325 (abstract).
- S32. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO). Shao, Wang, Zhu, et al.
  2024. arXiv 2402.03300. https://ar5iv.labs.arxiv.org/html/2402.03300 (full; first 100,000 of 106,924 characters;
  Sections 4.1.2 and 4.2).

Opened but not usable, not cited: Inference for the Generalization Error, Nadeau and Bengio, NIPS 1999,
https://papers.nips.cc/paper_files/paper/1999/file/7d12b66d3df6af8d429c1a357d8b9e1a-Paper.pdf (PDF text not extractable);
Implications of direct and indirect range restriction, Hunter, Schmidt and Le 2006,
https://www.biz.uiowa.edu/faculty/fschmidt/meta-analysis/Hunter_Schmidt_Le_2006.pdf (PDF text not extractable);
https://arxiv.org/pdf/2008.03064v3 (PDF not extractable; the ar5iv HTML was used). Not opened: the Springer page of Nadeau and
Bengio 2003 (login redirect); https://ar5iv.org/html/2104.01177 (redirect only, followed to the labs URL above).

Rule 9 note: earlier scouts' citations (for example NAS-Bench-101, Klein and Hutter, Yang et al., Egele et al.) were reopened
this session as S10 to S13, so they may be cited from this list; anything in docs/related_work*.md not listed here was not
opened this session.

## Ten-line summary

1. E5 is a leave-one-optimizer-out test in miniature; NAS-Bench-301's version found sparse tau of about 0.59 on a
   predictor-guided optimizer's set (RE, DE, COMBO, TPE: 0.76 to 0.83) while R^2 stayed 0.91, as good architectures are harder to rank.
2. So the ETTh1 drop against plain random configs is the range restriction the literature predicts, and the matched comparison
   is a sound control for it; no source opened uses matching, so do not call it standard.
3. The computation has no flaw the literature exposes; the t interval over search seeds is standard and preferred to a
   bootstrap at these run counts (Colas et al. 2019), and the per-run paired difference follows Miller (2024).
4. Each E4b search seed is its own trained policy (prereg_E4b line 41), and the table is the whole space, so config overlap does
   not invalidate the interval; state that it is conditional on one fitted referee and the recorded labels.
5. Wording flaw: "E5 is an audit of whether it could be [used]" overreaches; Gao et al. (2022) show proxies fail once a policy
   is optimized against them, so E5 is a necessary check for a referee-scored design, not evidence it would work.
6. Predictor papers report top-focused metrics (P@topK, BR@K, N@K) beside tau because they diverge; E5's top-2 regret is that
   metric but needs a random-pick baseline before it can be read as skill.
7. Related-work fix: Adhikari et al. (2026) did test a first-epoch proxy on LLM-generated architectures (reliability tracks pool
   spread; one LLM not significant); the gap is a learned predictor on an LLM's proposals with matched controls.
8. Rank of open analyses: C1 random-pick baseline for top-2 regret, C2 spread and near-tie share with sparse tau, C3 ILI
   seed-independent label, C4 referee bias and pick optimism, C5 band-versus-mix decomposition.
9. Lower: C6 share of seeds with tau at or above 0.5 (bundle with C1 and C2), C7 overlap and leave-one-config-out, C8 referee
   refit sensitivity; last, C9 config bootstrap, which answers a question about configs outside the table.
10. C1, C2 and C6 fit one descriptive A24 addendum (seconds of CPU, about 2 h with verifier and critic); if none can run,
    put section D's scope, metric and interval limitations in the report.
