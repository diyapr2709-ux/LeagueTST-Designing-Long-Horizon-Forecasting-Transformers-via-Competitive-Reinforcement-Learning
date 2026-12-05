# Lit-scout, RQ2 and RQ3: what a multi-dataset study on the external collection would add (5 Dec 2026)

Provenance. Written 2026-12-05 by a read-only lit-scout agent (CLAUDE.md rule 9). Repo files read: CLAUDE.md,
docs/STATE.md (two top entries), docs/REPORT_DRAFT.md (E5, A24 addendum 3, E8, A23 item 1, E6, RQ3C), docs/PLAN.md
(settings, GPU budget, A10, lines 630 to 749: A24 addendum 4, A37, A38, A39), docs/web_research_RQ2_2026-12-03.md,
docs/web_research_RQ3_2026-12-03.md, and /Users/diyap/leaguetst_external/README.md. Nothing under data/, results/ or
the external raw/ folders was opened; no job, no GPU, no API call. Search queries used general technical phrases only.

Method. Full texts were downloaded as arXiv HTML (or ar5iv) into the session scratchpad, stripped to plain text with a
standard-library script, and every quoted sentence below was found by grep in that text ([R] in the table). Two PDFs
(Hutter et al. 2014; Demšar 2006) were text-extracted locally with a standard-library script. Pages marked "abstract"
were read through WebFetch (a model-written reading). Venues are given only where an opened page states them; otherwise
"venue not checked". Project numbers are copied from the repo files named and are validation-only.

Relation to the 3 Dec reports. Those reports covered: range restriction and leave-one-optimizer-out (RQ2), top-focused
metrics, CONSORT margins, Goodhart; the ETTh1 test-split RevIN direction, global against local importance, A36
block bootstrap, selection optimism (RQ3). This report does not repeat them. It answers the question they did not:
what the literature says about studying PatchTST design choices and referee fidelity across many datasets, and how such
a study should be built from the external collection. Papers that the 3 Dec reports also used were reopened this
session and are cited here only for points those reports did not make.

## Sources

Opened column: [R] full text, quotes checked by grep in the raw text; "PDF" full PDF text extracted locally;
"abstract" abstract page only (WebFetch reading).

| id | title | venue (as stated on an opened page) | year | arXiv | URL | opened |
|---|---|---|---|---|---|---|
| L1 | An Efficient Approach for Assessing Hyperparameter Importance (Hutter, Hoos, Leyton-Brown) | ICML, PMLR 32 | 2014 | none | https://proceedings.mlr.press/v32/hutter14.pdf | yes, PDF |
| L2 | Hyperparameter Importance Across Datasets (van Rijn, Hutter) | KDD 2018, DOI 10.1145/3219819.3220058 | 2018 | 1710.04725 | https://arxiv.org/html/1710.04725 | yes [R] |
| L3 | Tunability: Importance of Hyperparameters of Machine Learning Algorithms (Probst et al.) | JMLR 20 | 2019 | 1802.09596 | https://arxiv.org/html/1802.09596 ; https://www.jmlr.org/papers/v20/18-444.html | yes [R] |
| L4 | Importance of Tuning Hyperparameters of Machine Learning Algorithms (Weerts et al.) | arXiv, venue not checked | 2020 | 2007.07588 | https://arxiv.org/html/2007.07588 | yes [R] |
| L5 | To tune or not to tune? An Approach for Recommending Important Hyperparameters (Bahmani et al.) | KDD 2021 AutoML workshop (arXiv comment) | 2021 | 2108.13066 | https://arxiv.org/html/2108.13066 | yes [R] |
| L6 | On the Hyperparameter Loss Landscapes of Machine Learning Models: An Exploratory Study (Huang et al.) | arXiv, venue not checked | 2023 | 2311.14014 | https://arxiv.org/html/2311.14014 | yes [R] |
| L7 | PED-ANOVA: Efficiently Quantifying Hyperparameter Importance in Arbitrary Subspaces (Watanabe et al.) | IJCAI 2023 (arXiv comment) | 2023 | 2304.10255 | https://arxiv.org/html/2304.10255 | yes [R] |
| L8 | HyperSHAP: Shapley Values and Interactions for Explaining Hyperparameter Optimization (Wever et al.) | AAAI-26 (arXiv comment) | 2025 | 2502.01276 | https://arxiv.org/html/2502.01276 | yes [R] |
| L9 | Auto-PyTorch Tabular / Auto-Pytorch: Multi-Fidelity MetaLearning for Efficient and Robust AutoDL (Zimmer, Lindauer, Hutter; introduces LCBench) | arXiv, venue not checked | 2020 | 2006.13799 | https://arxiv.org/html/2006.13799 | yes [R] |
| L10 | Hyperparameter Importance Analysis for Multi-Objective AutoML (Theodorakopoulos et al.) | ECAI 2024 (journal-ref) | 2024 | 2405.07640 | https://arxiv.org/html/2405.07640 | yes [R] |
| L11 | Analysing differences between algorithm configurations through ablation (Fawcett, Hoos) | Journal of Heuristics 22(4):431-458, DOI 10.1007/s10732-014-9275-9 | 2016 | none | https://ideas.repec.org/a/spr/joheur/v22y2016i4d10.1007_s10732-014-9275-9.html | abstract |
| L12 | Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift (Kim et al.) | ICLR 2022 | 2022 | none | https://iclr.cc/virtual/2022/poster/6034 | abstract (OpenReview PDF returned 403) |
| L13 | A Time Series is Worth 64 Words (PatchTST; Nie et al.) | ICLR 2023 (arXiv comment) | 2022 | 2211.14730 | https://arxiv.org/html/2211.14730 | yes [R] |
| L14 | Are Transformers Effective for Time Series Forecasting? (DLinear; Zeng et al.) | arXiv, venue not checked | 2022 | 2205.13504 | https://arxiv.org/html/2205.13504 | yes [R] |
| L15 | TFB: Towards Comprehensive and Fair Benchmarking of Time Series Forecasting Methods (Qiu et al.) | PVLDB 2024 (arXiv comment) | 2024 | 2403.20150 | https://arxiv.org/html/2403.20150 | yes [R] |
| L16 | Exploring Progress in Multivariate Time Series Forecasting: Comprehensive Benchmarking and Heterogeneity Analysis (BasicTS+; Shao et al.) | IEEE TKDE (arXiv comment) | 2023 | 2310.06119 | https://arxiv.org/html/2310.06119 | yes [R] |
| L17 | Deep Time Series Models: A Comprehensive Survey and Benchmark (TSLib; Wang et al.) | arXiv, venue not checked | 2024 | 2407.13278 | https://arxiv.org/html/2407.13278 | yes [R] |
| L18 | The Capacity and Robustness Trade-off: Revisiting the Channel Independent Strategy (Han, Ye, Zhan) | arXiv ("under review") | 2023 | 2304.05206 | https://arxiv.org/html/2304.05206 | yes [R] |
| L19 | Channel Dependence, Limited Lookback Windows, and the Simplicity of Datasets (Abdelmalak et al.) | arXiv, venue not checked | 2025 | 2502.09683 | https://arxiv.org/html/2502.09683 | yes [R] |
| L20 | On the Role of Reversible Instance Normalization (Berthelier et al.) | arXiv | 2026 | 2603.11869 | https://arxiv.org/html/2603.11869 | yes [R] |
| L21 | TimeRecipe: A Time-Series Forecasting Recipe via Benchmarking Module Level Effectiveness (Zhao et al.) | ICLR 2026 (ML Anthology page) | 2025 | 2506.06482 | https://arxiv.org/html/2506.06482 ; https://mlanthology.org/iclr/2026/zhao2026iclr-timerecipe/ | yes [R] |
| L22 | TSGym: Design Choices for Deep Multivariate Time-Series Forecasting (Liang et al.) | arXiv | 2025 | 2509.17063 | https://arxiv.org/html/2509.17063 | yes [R] |
| L23 | Beyond Holistic Models: Systematic Component-level Benchmarking of Deep Multivariate TSF (TSCOMP; Liang et al.) | KDD 2026 Datasets and Benchmarks Track (arXiv comment) | 2026 | 2605.26562 | https://arxiv.org/html/2605.26562 | yes [R] |
| L24 | Hyperparameter Tuning MLPs for Probabilistic Time Series Forecasting (TSBench; Madhusudhanan et al.) | PAKDD 2024 (arXiv comment) | 2024 | 2403.04477 | https://arxiv.org/html/2403.04477 | yes [R] |
| L25 | Cherry-Picking in Time Series Forecasting (Roque et al.) | AAAI-25 (arXiv comment) | 2024 | 2412.14435 | https://arxiv.org/html/2412.14435 | yes [R] |
| L26 | Forecast Evaluation for Data Scientists: Common Pitfalls and Best Practices (Hewamalage et al.) | arXiv, venue not checked | 2022 | 2203.10716 | https://arxiv.org/html/2203.10716 | yes [R] |
| L27 | GIFT-Eval: A Benchmark for General Time Series Forecasting Model Evaluation (Aksu et al.) | arXiv | 2024 | 2410.10393 | https://arxiv.org/html/2410.10393 | yes [R] |
| L28 | How Powerful are Performance Predictors in Neural Architecture Search? (White et al.) | NeurIPS 2021 (arXiv comment) | 2021 | 2104.01177 | https://arxiv.org/html/2104.01177 | yes [R] |
| L29 | NAS-Bench-Suite: NAS Evaluation is (Now) Surprisingly Easy (Mehta et al.) | ICLR 2022 (arXiv comment) | 2022 | 2201.13396 | https://arxiv.org/html/2201.13396 | yes [R] |
| L30 | NAS-Bench-Suite-Zero: Accelerating Research on Zero Cost Proxies (Krishnakumar et al.) | NeurIPS 2022 Datasets and Benchmarks (arXiv comment) | 2022 | 2210.03230 | https://arxiv.org/html/2210.03230 | yes [R] |
| L31 | TransNAS-Bench-101 (Duan et al.) | CVPR 2021 (arXiv comment) | 2021 | 2105.11871 | https://arxiv.org/html/2105.11871 | yes [R] |
| L32 | Zero-Cost Proxies for Lightweight NAS (Abdelfattah et al.) | ICLR 2021 (arXiv comment) | 2021 | 2101.08134 | https://arxiv.org/html/2101.08134 | yes [R] |
| L33 | Is One Epoch All You Need For Multi-Fidelity Hyperparameter Optimization? (Egele et al.) | arXiv | 2023 | 2307.15422 | https://arxiv.org/html/2307.15422 | yes [R] |
| L34 | HPO-B: A Large-Scale Reproducible Benchmark for Black-Box HPO based on OpenML (Arango et al.) | arXiv, venue not checked | 2021 | 2106.06257 | https://arxiv.org/html/2106.06257 | yes [R] |
| L35 | Statistical Comparisons of Classifiers over Multiple Data Sets (Demšar) | JMLR 7 | 2006 | none | https://www.jmlr.org/papers/volume7/demsar06a/demsar06a.pdf | yes, PDF |
| L36 | Should we really use post-hoc tests based on mean-ranks? (Benavoli et al.) | JMLR 17 (jmlr.org page) | 2016 | 1505.02288 | https://arxiv.org/html/1505.02288 ; https://www.jmlr.org/papers/v17/benavoli16a.html | yes [R] |
| L37 | Statistical comparison of classifiers through Bayesian hierarchical modelling (Corani et al.) | arXiv, journal version not checked | 2016 | 1609.08905 | https://arxiv.org/html/1609.08905 | yes [R] |
| L38 | Evaluating time series forecasting models: an empirical study on performance estimation methods (Cerqueira et al.) | Machine Learning 109:1997-2028 (journal-ref) | 2020 | 1905.11744 | https://arxiv.org/html/1905.11744 | yes [R] |
| L39 | Model Selection for Time Series Forecasting: Empirical Analysis of Different Estimators (Cerqueira, Torgo, Soares) | arXiv, venue not checked | 2021 | 2104.00584 | https://arxiv.org/html/2104.00584 | yes [R] |
| L40 | Model Assessment and Selection under Temporal Distribution Shift (Han, Huang, Wang) | arXiv | 2024 | 2402.08672 | https://arxiv.org/html/2402.08672 | yes [R] |
| L41 | Wild-Time: A Benchmark of in-the-Wild Distribution Shift over Time (Yao et al.) | NeurIPS 2022 Datasets and Benchmarks (arXiv comment) | 2022 | 2211.14238 | https://arxiv.org/html/2211.14238 | yes [R] |
| L42 | HyperTime: Hyperparameter Optimization for Combating Temporal Distribution Shifts (Zhang et al.) | arXiv, venue not checked | 2023 | 2305.18421 | https://arxiv.org/html/2305.18421 | yes [R] |
| L43 | Hierarchical Proxy Modeling for Improved HPO in Time Series Forecasting (H-Pro; Jati et al.) | ACM, DOI 10.1145/3580305.3599378 | 2022 | 2211.15092 | https://arxiv.org/html/2211.15092 | yes [R] |
| L44 | Overtuning in Hyperparameter Optimization (Schneider et al.) | AutoML Conf 2025 (arXiv comment) | 2025 | 2506.19540 | https://arxiv.org/html/2506.19540 | yes [R] |
| L45 | Falsifiable Compositional Reasoning in Time Series Forecasting (Xue et al.) | arXiv preprint (Nov 2026) | 2026 | 2611.25388 | https://arxiv.org/html/2611.25388 | yes [R] |
| L46 | YAHPO Gym (Pfisterer et al.) | AutoML Conf 2022 (arXiv comment) | 2021 | 2109.03670 | https://arxiv.org/html/2109.03670 | yes, not cited |
| L47 | HPOBench (Eggensperger et al.) | NeurIPS 2021 Datasets and Benchmarks (arXiv comment) | 2021 | 2109.06716 | https://arxiv.org/html/2109.06716 | yes, not cited (no fidelity-correlation passage found) |
| L48 | NAS-Bench-360 (Tu et al.) | NeurIPS 2022 Datasets and Benchmarks (arXiv comment) | 2021 | 2110.05668 | https://arxiv.org/html/2110.05668 | yes, not cited |

Not opened, not used as evidence: the RevIN paper itself (https://openreview.net/pdf?id=cGDAkQo1C0p returned
"Error 403"); the Springer page of Fawcett and Hoos (login redirect); JAHS-Bench-201 (search snippets only); Moussa et
al. 2024 on quantum-network importance (search snippet only); the Neural Processing Letters version of L39 (search
snippet only; the opened arXiv HTML is used); Biedenkapp et al. 2017 and CAVE 2018, Tashman 2000, Bergmeir et al. 2018,
Nadeau and Bengio 2003 (not reopened this session, so not citable from this report). One discrepancy: a search snippet
gave L39's loss as "1.2% to 2.3%"; the opened HTML says "0.28% to 0.58%", which is what is quoted below.

## 1. Hyperparameter and design-choice importance across many datasets

### 1a. How many datasets

| study | datasets | configs per dataset, seeds | source |
|---|---|---|---|
| fANOVA, Auto-WEKA case | 21 available, 5 shown | data from one SMAC run per dataset | L1: "Thornton et al. (2013) made available the performance data for each of 21 datasets"; Table 1 is "based on data from one SMAC run" |
| van Rijn and Hutter | 100 (OpenML100) | 250,195 runs in total | L2: "this analysis is based on the performance data of 250,195 algorithm runs over the 100 datasets" |
| Probst et al. | 38 | surrogate per dataset, 10-fold CV | L3: "a large-scale benchmarking study based on 38 datasets from the OpenML platform" |
| Weerts et al. | 59 | random search runs | L4: "We apply our methods in a benchmark study using 59 datasets from OpenML." |
| Bahmani et al. | 200 | 898,507 runs | L5: "across 200 datasets obtained from the OpenML" |
| Huang et al. | 63 datasets, over 1,500 landscapes | over 11M configurations | L6: "over 1,500 HP loss landscapes induced on 6 representative ML models and 63 datasets" |
| LCBench | 35 | 2,000 configs, 3 seeds, 3 budgets | L9: "randomly sampling 2000 configurations and evaluating each of them across 35 datasets and three budgets. Each evaluation is performed with three different seeds" |
| TSBench (forecasting) | 20 Monash datasets | 4,800 configs, 50 epochs | L24: "We evaluate 4800 configurations per dataset for 20 datasets, each evaluated for 50 epochs" |
| TSCOMP (forecasting) | 13 | constrained orthogonal (pairwise-coverage) design | L23: "13 standard long-term forecasting benchmarks" |
| TimeRecipe (forecasting) | "dozens" | over 10,000 experiments, 4 seeds | L21: "all results are based on the average over four random seeds" |
| TSGym (forecasting) | 10 | sampled component combinations | L22: "evaluating 16 design dimensions across 10 benchmark datasets" |
| Berthelier et al. (RevIN) | 3 real + 1 synthetic | 5 seeds | L20: "Electricity, Solar, and Traffic ... as well as a controlled synthetic dataset"; "Each experiment is repeated across 5 random seeds." |
| PED-ANOVA | JAHS CIFAR-10 in the main text, 2 more in the appendix | lattice of 41,343,750 points | L7 |
| HyperSHAP | 4 benchmarks | surrogate games | L8: "we rely on four HPO benchmarks: lcbench ..., rbv2_ranger ..., PD1 ..., and JAHS-Bench-201" |

Statistical sample size. Demšar (L35) sets the unit: "the sample size in the following section will refer to the
number of data sets used, not to the number of training/testing samples drawn from each individual set ... The sample
size can therefore be as small as five and is usually well below 30." Roque et al. (L25), on forecasting: "increasing
the number of datasets tested from 3 to 6 reduces the risk of incorrectly identifying an algorithm as the best one by
approximately 40%", and with four datasets "46% of methods could be deemed best in class, and 77% could rank within the
top three".

### 1b. How generality across datasets is reported

1. Per-dataset shares as a distribution, never one pooled share. van Rijn and Hutter (L2): "violinplots of each
   hyperparameter’s variance contribution, across all datasets ... each data point represents V_j/V for one dataset";
   Bahmani et al. (L5) repeat this for 200 datasets. Probst et al. (L3): "an empirical distribution of performance
   differences over datasets, which might be directly visualized or summarized ... by using mean, median or quantiles."
2. Ranks with a test, because raw scales do not compare. L2: "When evaluating experiments across a wide range of
   datasets, performance scales become a confounding factor"; their figures show "a Nemenyi test over the average ranks
   of the hyperparameters". L3: "averaging the mean squared error on several datasets does not make a lot of sense, as
   the scale of the outcome of different regression problems can be very different." TimeRecipe (L21): "Since error
   scales vary significantly across datasets, we use averaged rank scores". TSCOMP (L23): "we employ Standardized MSE to
   eliminate scale discrepancies." Demšar (L35): "If the results on different data sets are not comparable, their
   averages are meaningless."
3. Verification by a second, independent notion of importance. L2 reruns random search with each hyperparameter fixed,
   and warns that fixing at one value misleads: "fixing a very important hyperparameter to a good default value would
   result in labelling it not important (this indeed happened in various cases in our preliminary experiments)".
4. Held-out datasets. L2 builds priors "for each dataset under investigation ... based on the empirical performance
   data from the 99 other datasets"; L3 uses "10-fold cross-validation across datasets"; L4 computes defaults "using only
   performance data related to the other M−1 datasets"; HPO-B (L34) fixes dataset-level splits: "80% of the datasets to
   meta-train, 10% to meta-validation, and 10% to meta-test".
5. Variance share is not "worth tuning". L2 itself: "a given set of hyperparameters is responsible for a high variance
   on many datasets, but the best performance is typically achieved with the same set of values. We note that this
   method will flag such hyperparameters as important, although it could be argued that they have appropriate defaults
   and do not need to be tuned." Weerts et al. (L4) make this the critique of variance shares: "a hyperparameter for which
   one specific setting always performs well is considered important, as it explains variance in performance. However,
   such a parameter does not require extensive tuning." Their alternative is a paired, non-parametric non-inferiority
   test across datasets of "the risk of not tuning a particular hyperparameter".
6. Cross-dataset agreement of rankings. Huang et al. (L6) use Spearman, a shake-up score and top-γ overlap: "the
   measured performance reveal clear Spearman correlations (median >0.65) across datasets ... the overlap between the
   top-10% regions, as indicated by the γ-set similarity, also achieves medians around 40%", with "outliers in Fig. 4
   that reveal little landscape similarity between tasks". LCBench (L9): "the performance distribution varies strongly
   across different tasks", and "the final set of best configurations contains 22 unique configurations from 35
   datasets".
7. Forecasting-specific aggregate models. TSCOMP (L23) uses "Generalized Linear Mixed Models (GLMM) to estimate the
   independent effect of each component while controlling for dataset and horizon variability", an ANOVA of variance
   shares, and Cohen's d by data characteristic. TimeRecipe (L21) tests characteristic-module associations "via t-tests"
   and lists all with "p-value ≤ 0.05"; the opened text mentions no multiplicity correction (grep for Bonferroni, Holm,
   multiple testing and false discovery found nothing).
8. Aggregated games. HyperSHAP (L8) defines multi-dataset games whose value is "an aggregation operator, e.g., the mean
   or a quantile of the game values obtained for the datasets", which "reveals which hyperparameters are generally worth
   tuning, rather than just data-specific importance".

### 1c. How interactions are handled

* fANOVA (L1): importance is "the fraction of variance it explains: F_U = V_U / V"; across its scenarios "the main
  effects accounted for a substantial fraction of the overall performance variation" (20 to 88% in that sentence) and
  "pairwise interaction effects were also important in several cases, explaining up to 45% of the overall performance
  variation." It also defines importance in good regions by capping: "all remaining performance variation characterizes
  regions of the space with performance better than y_max", with Table 2 columns for "improvements over 25% quantile"
  and "improvements over the default".
* van Rijn and Hutter (L2) show "the three most important interaction effects" per algorithm but drop them from the rank
  test: "The interaction effects are left out to meet the independent input assumptions of the Nemenyi test."
* Probst et al. (L3) measure pairs as "joint gain ... when tuning not only one of the two hyperparameters individually,
  but both of them jointly".
* HyperSHAP (L8): "most of the explanatory power is captured by interactions up to the third order".
* TSCOMP (L23) designs for pairwise interactions: "Pairwise coverage balances interaction analysis with computational
  tractability."
* Global against local (2023 onward): PED-ANOVA (L7): "the original f-ANOVA formulation is inapplicable to the subspaces
  most relevant to algorithm designers, such as those defined by top performance", "because we potentially miss
  important HPs in a local space if the global HPI of these HPs are dominated by the most important HP." LCBench (L9):
  "In contrast to fANOVA, the LPI assigns the largest overall importance to the learning rate".
* Ablation paths: Fawcett and Hoos (L11, abstract): "more than 95 % of the performance gains between default
  configurations and optimised configurations" are explained by 1 to 4 parameter changes; the 2024 multi-objective
  extension (L10) "creates an ablation path from the default configuration to a target configuration by changing the
  hyperparameter with the largest increase in performance in each iteration".

What this means here. E8's 83% instance_norm share is one point of a van Rijn-style violin. Every opened study that
makes a general importance statement uses at least 10 datasets (forecasting: TSGym 10, TSCOMP 13, TSBench 20) and
usually 35 to 200 elsewhere, reports per-dataset distributions with ranks, and verifies by a second notion of
importance. The literature also warns (L2, L4) that a dominant variance share can belong to a choice that simply has one
right value per dataset; for RQ3 the question "does the right value change across datasets?" is the informative one.

## 2. Time-series forecasting design choices across datasets, and evaluation pitfalls

### 2a. Normalisation: the direction depends on the dataset, and the moderator is contested

* PatchTST (L13), Table 11, public test splits, PatchTST/42 with (+in) and without (-in) instance normalisation, MSE:
  Traffic 0.367 against 0.425 (T=96), 0.434 against 0.488 (T=720); Electricity 0.130 against 0.131 (T=96), 0.202 against
  0.201 (T=720); Weather 0.152 against 0.156 (T=96), 0.249 against 0.248 (T=336), 0.320 against 0.313 (T=720). Authors:
  "instance normalization improves the forecasting performance slightly on two models." PatchTST's Table 2 sizes
  (Weather 52,696 x 21, Traffic 17,544 x 862, Electricity 26,304 x 321) match the README's weather_jena, traffic_862 and
  electricity_321, so published test-split directions exist for three external datasets (Traffic large and positive,
  Electricity a tie, Weather mixed).
* Berthelier et al. (L20), PatchTST backbone, 5 seeds: "First, instance normalization is not uniformly best across
  tasks." On Traffic, "which exhibits low temporal and spatial heterogeneity, instance normalization increases the
  distributions’ distance. This would explain the degraded performance in Table 1."
* TimeRecipe (L21): "while instance normalization generally improves performance across many LTSF benchmarks, its
  performance on the PEMS datasets is degraded"; and "instance normalization, which is specifically designed to handle
  distribution shifts, is most beneficial when shifts are large or seasonality is low."
* TSCOMP (L23), 13 datasets: "Series Normalization emerges as the primary driver of performance within the contemporary
  design space, explaining 63.0% of total performance variance", and "Standard instance normalization (RevIN) fails under
  high shift, necessitating stationarity-inducing methods like Stationary Norm".
* TSGym (L22), 10 datasets without PEMS: "Series Normalization (Fig. 2(a)) proves universally effective, with RevIN and
  Stationary achieving the lowest MSE (top 25th percentile) across diverse datasets".
* RevIN (L12, abstract only): motivated by "Statistical properties such as mean and variance often change over time".

Reading. A dominant normalisation share is common (TSCOMP 63% across datasets; E8 83% within one table), and the sign
varies by dataset (PEMS, Traffic). The moderator is contested: TimeRecipe says instance normalisation helps most "when
shifts are large", TSCOMP says RevIN "fails under high shift". No directional moderator hypothesis has a consensus prior,
so any shift-moderator test should be registered two-sided.

### 2b. Patching, lookback, channel independence

* Patch length (L13): "The ideal patch length may depend on the dataset, but P between {8,16} seems to be general good
  numbers." TSGym (L22): "patch-wise encoding shows strong performance across most datasets, whereas inverted encoding
  proves particularly effective on the traffic dataset."
* Lookback. Abdelmalak et al. (L19): "the optimal lookback window varies across models and datasets"; "failing to do so
  can invert performance rankings". TSLib (L17) ran "Look-back Searching" over {96, 192, 336, 512} "to ensure a fair and
  reliable comparison". TSBench (L24): "the importance of tuning the context length". DLinear (L14): Transformer
  baselines' "performance deteriorates or stays stable when the look-back window size increases"; PatchTST (L13): "our
  model gains performance improvement with increasing look-back window".
* Channel independence. TFB (L15): "when correlations among variables are not pronounced, PatchTST that does not
  consider channel dependencies is better." Han, Ye, Zhan (L18): "CI has high capacity and low robustness, while CD has
  low capacity and high robustness", and the per-channel ACFs "exhibit substantial differences between training and
  testing phases". TSGym (L22): channel-independent methods win "with the exception of traffic and ILI". Abdelmalak et
  al. (L19): standard datasets "exhibit very limited dependence among channels". (The A10 grid fixes channel independence,
  so this is scope, not a factor.)

### 2c. Dataset heterogeneity and families

* BasicTS+ (L16): "In the temporal aspect, we classify datasets into those with stable patterns, significant distribution
  drift, and unclear patterns"; "Basic neural networks generally outperform advanced ones on datasets with significant
  distribution drift and datasets with unclear patterns"; "most LTSF studies only validate on datasets lacking clear
  patterns like ETT or ExchangeRate. Our experimental results show that this can create an illusion of progress."
* TFB (L15) scores datasets on trend, seasonality, stationarity, shifting, transition and correlation, and finds "Linear-
  based methods excel when the dataset shows an increasing trend or significant shifts."
* Families are not independent. TSGym (L22): "datasets tend to cluster based on inherent properties, such as domain
  (e.g., ETT family) and temporal frequency". NAS-Bench-Suite (L29) weights by family: "Results are weighted by search
  space; e.g., each of the three NAS-Bench-201 benchmarks are weighted by 1/3." In the external collection, PEMS03/04/07/08
  and traffic_862 are all Caltrans PeMS, weather_jena and jena_roof_raw are both MPI-BGC Jena, solar_AL and
  monash_solar_10min are the same data (README), and ETTh2/ETTm2 are ETTh1's sister series.
* Random-walk data. PatchTST (L13) left Exchange out: "if a market is efficient, the best prediction for x_t will be
  just x_{t-1}"; DLinear (L14): the Repeat baseline "surprisingly outperforms all Transformer-based methods on
  Exchange-Rate (around 45%)".

### 2d. Evaluation pitfalls

* drop_last. TFB (L15): implementations "often employ a “Drop Last” trick in the testing phase"; "Discarding those
  last-batch testing samples is inappropriate unless all methods use the same strategy." Abdelmalak et al. (L19): "we
  address data-loading biases noted in [17] by setting drop_last=False during testing."
* Unequal lookbacks. L19: "IRPA [21] explores variable lookbacks for its own method but maintains L=96 for baselines,
  potentially overstating gains."
* Test-set selection and leakage. TFB (L15) says only "The optimal result is then selected from these evaluations",
  without naming the split. Hewamalage et al. (L26): "data leakage can happen by performing smoothing, decomposition
  (mode decomposition), normalisation etc. over the whole series before partitioning for training and testing. Data
  leakage can happen even when extracting features such as tsfeatures ..., catch22 ... that are not constant over time".
  This applies to any dataset-characteristic score (TFB's shifting value) used as a moderator: compute it on the
  training block only.
* Metric scale. BasicTS+ (L16): "evaluating prediction performance on normalized data can yield seemingly very low
  prediction errors"; aggregation across datasets must use ranks or standardised scores (1b, item 2).
* Retraining protocol. TSBench (L24): "the community lacks consensus on whether the forecasting model should be retrained
  on the validation split".
* Dataset selection. Roque et al. (L25), quoted in 1a. The README's decision 7 ("New tasks are never chosen by comparing
  them with the ETTh1 or ILI tables") is the guard the literature asks for; it should be extended to "chosen by a written
  rule before any table value exists".

## 3. Ranking fidelity of cheap proxies across tasks (RQ2)

### 3a. Fidelity measured on one task does not transfer

* NAS-Bench-Suite (L29), 25 settings: "the best method substantially changes between these two subsets. For example, NAO
  is the top-performing predictor across NAS-Bench-101 and NAS-Bench-201, yet it achieves very poor performance on the
  rest of the benchmarks." On predictor families: "the best predictor when tuned on each individual benchmark is XGBoost,
  with average rankings of 1.57 and 1.23" (RF default, XGBoost tuned), and "XGBoost (when tuned) does generalize well
  across all 25 search spaces". On transferring tuned settings: "it is not sufficient to tune hyperparameters on one NAS
  benchmark and deploy on other benchmarks". Note for the referee: its model class (gradient-boosted trees) is the one
  that ranks best on average, but that is an average rank across tasks, not a per-task fidelity guarantee.
* NAS-Bench-Suite-Zero (L30), 13 proxies on 28 tasks: "no ZC proxy performs consistently across all benchmarks";
  "Several methods, such as snip and grasp, perform well on the NAS-Bench-201 tasks, but on average are outperformed by
  params and flops on the other benchmarks"; "benchmarks that are based on the same or similar search spaces are highly
  correlated with respect to the ZC proxy scores"; and "Many ZC proxies do exhibit different types of biases".
* White et al. (L28): "none of the six zero-cost methods perform well on the larger DARTS search space."
* Abdelfattah et al. (L32): "only synflow was robust across all datasets for both global and top-10% rank correlation";
  synflow's global/top-10% pairs were (0.76/0.42) on one benchmark and (0.37/0.14) on a larger one.
* LCBench (L9), low against high fidelity, per dataset: Spearman per dataset and budget pair, Table III averages
  (12, 50 epochs) 0.91 ± 0.07 (non-adaptive schedule) on the small space; on the larger space, "the correlation is quite
  low on some datasets".
* TransNAS-Bench-101 (L31), cross-task: "The correlations among tasks shrink quickly if we plot the graphs with only the
  top 50% networks’ performance information. Some tasks still have relatively strong correlations, but others rapidly
  drop to below zero." Direct transfer of the best architecture from other tasks: "The results are significantly worse
  than all the search algorithms."

### 3b. Metrics and baselines the literature uses

* Kendall tau and sparse Kendall tau (L28; E5 already uses tau-b), Spearman (L9, L29, L30, L6), top-K correlation
  (L32 top-10%; L31 top-50%), top-γ overlap and shake-up (L6), regret and normalised regret (L29 transfer regret; L34:
  "normalized regret and the mean ranks"), average rank across tasks with critical-difference plots (L34, L35).
* Trivial baselines: parameter count and FLOPs (L30: "params and flops" outperform several proxies), the one-epoch
  top-K policy (L33: "researchers should (1) always use the suggested baseline in benchmarks and (2) broaden the
  diversity of MF-HPO benchmarks to include more complex cases"), and random-set against search-like sets (L28's
  mutation sets, reported in the 3 Dec RQ2 report). E5's epoch-k comparison (A24 addendum 3) is the L33-type baseline; a
  parameter-count baseline is not yet in the project.

## 4. Validation-to-test disagreement under temporal shift

No test row of this project is read or implied below. The question is what the literature measures and how.

* Estimator choice. Cerqueira et al. (L38), 62 real series: "In general, holdout applied with multiple randomized testing
  periods (Rep-Holdout) provides the most accurate performance estimates"; "for real-world time series with potential
  non-stationarities we conclude that approaches that maintain the temporal order of data provide better error
  estimations."
* How often selection picks the best. Cerqueira, Torgo, Soares (L39), 3,111 series, 50 models: "the accuracy of the
  estimators for selecting the most appropriate solution ranges from 7% to 10%. Overall, the forecasting performance loss
  incurred due to incorrect the model selection ranges from 0.28% to 0.58%", and "the performance loss is considerably
  larger for smaller time series".
* Validation-test period mismatch in forecasting HPO. H-Pro (L43): "The classical temporal cross-validation framework for
  hyperparameter optimization (HPO) often leads to poor test performance because of a possible mismatch between
  validation and test periods"; "HPO trial selected with the best validation error often results in worse test errors in
  those scenarios." HyperTime (L42), on a classification dataset named Electricity with chronological splits:
  "validation loss is positively correlated with test loss in general, but when the validation loss is close to the
  lowest, configurations with the same validation loss may still have significantly different test losses."
* Rates. Overtuning (L44): "In approximately 10% of cases, overtuning leads to the selection of a seemingly optimal HPC
  with worse generalization error than the default or first configuration tried." Huang et al. (L6), train against test
  landscapes: "when zooming into the top-10% regions, we saw that the majority of our studied scenarios reveal low γ-set
  similarities."
* A 2026 preprint with PatchTST and RevIN in the pool (L45, synthetic plus one real dataset, shift constructed by the
  authors): "Spearman rank correlation with shift MSE is ρ=+0.077 (p=0.455)" across 96 configurations on the synthetic
  set, and as the number of candidates grows to 96 "selection misses the observational pool’s top-quartile shift models
  in 100% of trials". Treat as a preprint result on a constructed shift.
* Designs. Han, Huang, Wang (L40): "in the presence of distribution shift, the validation data may no longer accurately
  represent the test cases", answered by "an adaptive rolling window approach". HyperTime (L42): "(1) construct
  validation sets from different time periods and treat them as different proxies for the unseen test data, and (2)
  consider both the average validation loss and worse-case validation loss". Wild-Time (L41): a fixed split (Eval-Fix)
  and a stream (Eval-Stream), each reported as "average performance" and "Worst-time performance". GIFT-Eval (L27): "the
  final 10% of each dataset ... to testing" with "A non-overlapping rolling evaluation method".
* Gap. None of the opened papers reports, for a PatchTST-style configuration grid on long-horizon benchmarks, how often
  the instance-normalisation direction or the configuration ranking measured on one validation period holds in the next
  period. That is the base rate RQ3's ETTh1 reading lacks, and the external collection can measure it on data that are
  not ETTh1 or ILI.

## 5. Verdict

### Does the literature say external tables would strengthen RQ2 and RQ3?

RQ3: yes, for generality, and this is the main gap. Two tables cannot carry a general statement (1a: every general
importance claim opened uses 10 to 200 datasets; L35: the unit is the dataset; L25: 3 to 6 datasets cuts wrong-best risk
by about 40%). The literature also says what the new tables will likely show: the normalisation share is often dominant
(L23), its sign varies by dataset (L13 Table 11 Traffic against Electricity, L20, L21 PEMS), and the moderator is
contested (L21 against L23). So the useful RQ3 question is not "is RevIN good" but "is ETTh1's validation pattern (RevIN
off lower, 83% share) common or rare across independent families, and how often does a validation-period direction hold
in the following period". The external tables cannot speak to ETTh1's registered A23 or RQ3C test readings and must not
change them.

RQ2: partly. Fidelity is task-specific (3a: L29, L30, L28, L9, L31), so the referee's E5 result on two tables says
nothing about a third; only more tables can. But RQ2's object is the architect's proposals, which need the fourth-attempt
architect. Without it, external data can test RQ2's mechanism (does the plain drop come from range restriction, with
matched sets showing no loss?) but not the architect.

### Study 1 (RQ3, with the Q4 base rate): instance-norm twins across external families, with a later held-out segment

* Families, fixed by written rule before any value (L25; README decision 7), one dataset per family (L22, L29): for
  example weather_jena (not also jena_roof_raw), electricity_321, one PeMS dataset (traffic_862 or one PEMS0x, not
  several), monash_solar_10min, monash_australian_electricity_demand, monash_oikolab_weather, beijing_air_quality, and
  exchange_rate as a random-walk control (L13, L14). About 8 families. Exclude ETTh2 and ETTm2 from every claim (sister
  series of ETTh1, cut copies, README decision 6). Exclude series too short for L = 336 with T = 336 (FRED-MD 728 rows,
  NN5 791 rows; L39: selection loss "considerably larger for smaller time series").
* Size. From the README shapes, with an assumed 70% training share, rows x channels per epoch relative to ETTh1's training
  block (8,640 x 7): weather_jena about 13x, electricity_321 about 98x, traffic_862 about 175x, solar about 83x, PEMS04
  flow about 60x, oikolab about 9x, Australian demand about 13x, one Beijing station about 4.5x, exchange about 0.7x
  (arithmetic, not measured). Large-channel sets are infeasible at full width; draw a fixed random subset of channels
  (for example 7 to 21) with a recorded seed before any training.
* Splits (L15, L38, L41): chronological train / validation / later segment (for example 6:2:2), the later segment cut
  into at least two consecutive blocks; scaling statistics and any characteristic score from the training block only
  (L26); exact unshuffled windows, no drop_last (L15, L19).
* Configs per family: the 74 A10 architectures at one (heads, dropout) pair fixed by rule (not by ETTh1 values), each at
  instance_norm on and off: 148 configs, 1 seed, the E1 recipe and 30-epoch cap; 3 seeds on 16 twin pairs for a per-family
  seed-SD yardstick; PatchTST/42 itself on and off at 5 seeds (CLAUDE.md rule 6) as the claim-bearing contrast. About 220
  runs per family, about 1,800 for 8 families, close to one E1 table in run count if channels are subsampled; convert to
  SU with zrun's measured rate before registering. Lookback 336 and T = 336 throughout (E8's setting); a second lookback
  on 2 or 3 families only if the budget allows (L19, L24).
* Outputs per family: E8's instance_norm main-effect share and lower-mean direction on the 148-config table; the 74
  paired on-minus-off differences (median, share with off lower); PatchTST/42 on minus off over 5 seeds; the same three
  on each later block from the saved checkpoints (inference only); validation-to-later Spearman over the 148 configs and
  within each instance_norm half, top-10% overlap (L6), and the later-block rank of the validation-best config (L39).
* Statistics (L35, L36, L37): unit = family. Primary, registered: across families, the count of families whose
  PatchTST/42 on-minus-off sign on validation matches the sign on the later blocks; with 8 families a two-sided sign test
  needs 8 of 8 for p < 0.05 (7 of 8 gives p = 0.07), so state this as a descriptive base rate unless more families are
  added. Secondary: Wilcoxon signed-rank across families for the validation direction; a Bayesian hierarchical model with
  a region of practical equivalence (L37: "we can predict the probability that the ... new data set will lie in the rope
  or to the left or right of it") for the probability of RevIN-off-lower on a new family; per-family shares as a
  violin with ranks (L2). The shift moderator (TFB shifting value, training block only) as a two-sided, descriptive
  Spearman across families (L21 and L23 disagree on its sign).
* Calibration case. Traffic is the sharpest check: the public test split shows a large PatchTST/42 instance-norm gain
  (0.367 against 0.425 at T = 96, L13), while L20 reports RevIN losing to standard normalisation on Traffic under another
  protocol. If this project's recipe makes RevIN-off lower on Traffic validation too, that points at recipe or period,
  not dataset; if not, ETTh1 looks dataset-specific. This compares with literature numbers only, never with ETTh1 test.
* Firewall and coordination. The later segments of external datasets are not this project's test split, but using them
  needs the owner's written approval and a registration before any external value. If the same tables feed the
  fourth-attempt RL, the RL must see only the training and validation tables, never the later blocks. Hold 2 or 3 families
  out of RL training by rule (L34's meta-test split) so that Study 2 tier B has unseen tables.

### Study 2 (RQ2): referee fidelity across tasks

* Tier A, zero GPU, can run now: replicate E5's matched-set design on LCBench's 35 tasks (lcbench_lw curves;
  lcbench_3seed for a seed-noise threshold if its configs align with lw, which must be checked). Per task: fit the E2
  referee recipe on 300 random configs (config fields plus first-k epochs, k by E2's rule); score Kendall tau-b on (i)
  random sets, (ii) search-like sets from regularised evolution and TPE runs at a fixed epoch budget (L28's mutation sets),
  (iii) quality-matched random sets as in E5. Baselines: epoch-k (L33), a config-only model, and parameter count (L30).
  Metrics: tau-b, a sparse tau at the seed-noise threshold, top-2 regret with the exact random-pair baseline (A24
  addendum 4's formula), and Spearman for comparison with L9's Table III. Unit = task; Wilcoxon across tasks on
  search-like minus matched; per-task distribution. What it shows: whether "plain drop, no matched drop" is general across
  tasks. What it cannot show: anything about PatchTST or the LLM architect (3a says fidelity does not transfer).
* Tier B, only with the fourth attempt: on each RL-held-out table (ETTh1, ILI and the 2 or 3 held-out external
  families), E5's matched test on the architect's own proposals, unit = table, summarised with the hierarchical model
  (L37). Each held-out family then needs a full table (at least the referee's 300 random configs plus every proposal).

### Are A24 addendum 4, A37, A38 or A39 mis-specified?

No computation is mis-specified by any opened source. Four points, each of which would need a new dated addendum before
any value is computed (STATE says none has run):

1. A38 (split-half). Whole-set Spearman can be high while the top region disagrees (L6: train-test Spearman median above
   0.7 with low top-10% overlap; L31: correlations "shrink quickly" in the top half). A38 has within-half Spearman and
   the rank of the other half's best; the literature would add a top-γ overlap (top 10% in each half, L6). Addition, not a
   defect.
2. A37 (within-half ANOVA). Within each instance_norm half the shares are still global statistics over that half; the
   local-importance literature adds a top-quantile variant (L1's capping at the 25% quantile; L7's top-γ). L2 and L4
   also say a variance share does not mean a choice must be tuned. A37's "May not write" list already blocks "win"
   language, which matches L4.
3. A24 addendum 4, item (2) (my arithmetic, not a literature finding). The near-tie threshold s is one seed SD of a single
   label. The SD of a difference between two single-seed labels is √2·s (most ETTh1 labels), and between two 3-seed means
   √(2/3)·s (ILI). So "separated" pairs are separated by about 0.71 difference-SDs on ETTh1 and 1.22 on ILI. The
   sparse-tau literature uses fixed thresholds, so the registered s is defensible; one caption sentence should state
   this.
4. A39 (seed-level optimism). Three selection seeds make the Welch interval wide; the registered reading is already
   descriptive. L45 shows the winner's curse growing with the number of candidates compared on the same windows, which is
   the window-level part A39 states it does not measure (2,368 configs on ETTh1's windows).

### One-line ranking

1. Study 1 (RQ3 plus the Q4 base rate): highest value; needs owner approval for later-segment use, about 1,800 runs with
   channel subsampling, and a registration before any external value.
2. Study 2 tier A (RQ2 mechanism on LCBench): lower value but zero GPU and runnable now; tier B only follows the fourth
   attempt.
3. For the registered A24 addendum 4 and A37 to A39: no defect; optionally add the top-γ overlap to A38 and a top-quantile
   variant to A37 by addendum before they run, and one caption sentence on the near-tie threshold.
