Provenance note (owner's session, 3 Dec 2026): written by a web-enabled read-only research agent acting as this session's lit-scout (CLAUDE.md rule 9). Section E lists every page it opened, with arXiv id or DOI and URL; the report may cite only those. No dataset was downloaded and no project detail was put into a search. Published numbers quoted here are about public benchmarks, not this project's test split, which is unopened. Nothing here is a registration or a result. Checked in the code on 3 Dec: every config is standardised with training-block statistics (leaguetst/data/datasets.py), and instance_norm adds RevIN without affine parameters (leaguetst/models/revin.py), so 'RevIN off' means global z-scoring only.

# RQ3 ("which design choices win?"): web literature review and how it applies (lit-scout, 3 Dec 2026)

Provenance. Written 2026-12-03 by a read-only web research agent acting as this session's lit-scout. Repository
files read: docs/reasoning_RQ3_2026-12-03.md, docs/verdicts/E8.md, A36.md, RQ3C_registration.md, the E8, A23 item 1,
E6 and RQ3C sections of docs/REPORT_DRAFT.md, docs/RQ3_test_plan_2026-12-03.md, docs/PLAN.md (settings, A7, A8, A10,
A11, A23, A35 with addenda 1 to 3, A36), docs/related_work.md, docs/related_work_2026-11-26.md, docs/feasible_set.md,
leaguetst/models/revin.py and the scaling code in leaguetst/data/, and data/trainval/MANIFEST.json (split borders only).
Nothing else under data/, nothing under results/final/ or results/revalidation/, and no ledger value was read. No
dataset or benchmark file was downloaded. The one command run on the repository was a code-only feasibility check
(leaguetst.search.feasible_all, listing architectures, no values) used in section C2. Search queries used general
technical phrases only. Pages were read through WebFetch, which returns a model-written reading of the page; numbers
quoted from papers are as that reading gave them, and table numbers from Nie et al. were fetched twice and agreed.
"Project numbers" below are copied from docs/REPORT_DRAFT.md or the reasoning document and are validation only.
Nothing here predicts this project's test-split values.

## A. Findings

### A1. Instance normalisation on ETTh1 in published work (all on the public test split)

1. PatchTST ablation [S1, full text]. Table 11, "supervised PatchTST with instance normalization (+in)" or without
   (-in), ETTh1 test MSE, PatchTST/42: 0.375 against 0.388 (T=96), 0.414 against 0.430 (192), 0.431 against 0.454
   (336), 0.449 against 0.494 (720). PatchTST/64: 0.370/0.385, 0.413/0.417, 0.422/0.439, 0.447/0.478. With
   normalisation is lower at every horizon for both models, and for /42 the gap grows with horizon (0.013, 0.016,
   0.023, 0.045). The authors call the gain slight: "instance normalization improves the forecasting performance
   slightly on two models". The same table is not uniform elsewhere: Weather T=720 for /42 is 0.320 with and 0.313
   without, ETTm1 T=336 for /64 is 0.369 with and 0.362 without; ETTh2 and ILI lose heavily without it (ILI /42 at
   T=24: 1.522 against 3.489). Models "are determined by validation data"; main results at seed 2021.
2. DLinear paper [S2, full text]. "Clear distribution shifts between training and testing data can be observed in
   ETTh1, ETTh2, and ILI" (Appendix D.1), and "Simply normalization via the last value from the lookback window can
   greatly relieve the distribution shift problem" (Appendix C.1). ETTh1 test MSE, Linear against NLinear (last-value
   normalisation) against DLinear (no instance-level normalisation): 0.375/0.374/0.375 (96), 0.418/0.408/0.405 (192),
   0.479/0.429/0.439 (336), 0.624/0.440/0.472 (720). The normalised variant's advantage appears at 336 and 720.
3. RLinear [S3, full text v1 plus the v2 abstract]. RevIN "significantly improves the forecasting accuracy" of the
   models studied, and "comparing one method with others which do not use RevIN may lead to unfair results due to its
   advantage"; it also warns that "Directly applying normalization to input data may erase this statistical
   information and lead to poor predictions". RLinear on ETTh1 test (L=336): 0.366, 0.404, 0.420, 0.442. No clean
   with/without ablation on ETTh1 is given.
4. RevIN itself [S4, abstract only; the OpenReview paper and PDF were behind a verification wall]. Designed for
   distribution shift in which "Statistical properties such as mean and variance often change over time"; the original
   has a learnable affine transform. The project's RevIN has no affine parameters (leaguetst/models/revin.py:
   "matching the PatchTST implementation with the affine option switched off"), and "instance_norm off" still
   z-scores every variable with training-split statistics (leaguetst/data/trainval.py standardizer).
5. Split calendar [S5, dataset section]. ETT: "The train/val/test is 12/4/4 months." The project's manifest has
   train_end 8,640 and val_end 11,520 hourly rows (360 and 480 days). If the series starts on 1 July 2016, as the
   DLinear dataset description gives (its rendered date text was garbled, [S2]), validation covers about late June to
   late October 2017 and test about late October 2017 to late February 2018: different seasons. This is calendar
   arithmetic on public split metadata, not a reading of any row.
6. No opened paper reports a RevIN ablation on the ETTh1 validation split, or a validation-against-test comparison of
   the normalisation effect on ETTh1. The behaviour this project sees on validation is therefore not documented in the
   literature either way.

### A2. When instance normalisation does not help or hurts

1. On the Role of Reversible Instance Normalization [S6, full text]. Compares none, standard (global z-score with
   training statistics), RevIN without affine, and RevIN with affine, on PatchTST (DLinear in the appendix), on
   Electricity, Solar, Traffic and a synthetic set, with temporal "new dates" test splits and 5 seeds (one seed for
   Traffic at the two longest settings). ETTh1 is not included. Findings: "instance normalization is not uniformly
   best across tasks"; on Traffic, standard normalisation beats RevIN at every lookback-horizon setting; RevIN by
   "removing scale and offset from the input ... discards potentially predictive context"; "the additional affine
   layer (parameters alpha and beta) is not beneficial in practice"; "RevIN does not address all forms of
   heterogeneity". Horizon dependence is not analysed systematically.
2. Abdelmalak et al. [S7, full text, first 100k characters]. Appendix Table 13 (T=96): PatchTST-CI on ETTh2 0.298 with
   RevIN against 0.287 without; ETTm1 0.314 against 0.313; "While this was not universally true for PatchTST in our
   tests, it holds for most models in existing studies"; on chaotic ODE data "the models without RevIN outperform
   their counterparts". Protocol: Optuna 20 trials per model, dataset and horizon, "best variant selected via
   validation MSE", drop_last=False at test, 5 seeds. They also show that a fixed lookback "can invert performance
   rankings".
3. Mechanism papers (abstracts only). Non-stationary Transformers [S8]: stationarising inputs can cause
   "over-stationarization", losing information needed for real-world forecasts. Dish-TS [S9]: shift has an
   intra-space part (within the input) and an inter-space part (between input and horizon), and instance statistics
   of the input do not cover the second. SAN [S10]: instance normalisation assumes all time points of an instance share
   statistics, which is "too idealized", and overlooks the input-to-horizon gap. FAN [S11]: instance normalisation is
   "limited to expressing basic trends and are incapable of handling seasonal patterns". Fu and Yang [S12]: standard
   RevIN "catastrophically fails on datasets with extreme outliers" (MSE up 683%).
4. Reading across A1 and A2 (mine, not a paper's): instance normalisation trades in-distribution level and scale
   information for robustness to level and scale shift. Where the evaluation period resembles training in level, an
   unnormalised (globally z-scored) model can use the level; where it has shifted, the normalised model wins. On
   ETTh1 the published test-split evidence (A1.1 to A1.3) is on the normalised side, more so at long horizons, and the
   DLinear authors name train-test shift on ETTh1 as the reason. The literature does not say what happens on the
   ETTh1 validation months, and says the sign of the effect depends on the dataset and period.

### A3. Hyperparameter-importance methodology

1. fANOVA [S13, abstract]. Random-forest marginals plus a functional ANOVA give "the importance of both single
   hyperparameters and of interactions"; "a few hyperparameters account for most performance variation".
2. Importance across datasets [S14, full text]. "By design, functional ANOVA operates on the result of a single
   hyperparameter optimization procedure on a single dataset"; importance is the variance share of marginals, shares
   sum to one; the authors needed 100 datasets for general statements; ranges fixed to Auto-sklearn's, sensitivity to
   ranges not tested; evaluation noise not discussed.
3. PED-ANOVA [S15, full text, first 100k characters]. Global importance is "inapplicable to the subspaces most
   relevant to algorithm designers, such as those defined by top performance"; "we potentially miss important HPs in a
   local space if the global HPI of these HPs are dominated by the most important HP"; it defines importance inside the
   top-gamma quantile set and shows cases where global and local rankings disagree.
4. CAVE [S16, full text extracted from the PDF]. Introduces local parameter importance (LPI): the variance of
   predicted cost when one parameter is varied around a given configuration, as a share of the sum over parameters.
   Verifies that "Parameter importance changes depending on the instance set at hand" and "Local and global parameter
   importance analysis do not necessarily agree"; "A globally important parameter may not be important in a local
   analysis since it might already be set to a well-suited parameter value".
5. Ablation analysis [S17, abstract]. Walks from a default to an optimised configuration one parameter change at a
   time; in the scenarios studied "more than 95 %" of the gain is explained by changing 1 to 4 parameters. Surrogate
   ablation [S18, abstract] replaces runs by a performance model; on a complete lookup table no surrogate is needed.
6. Sampling bias and uncertainty [S19, abstract]. HPO data concentrated in good regions "induces a sampling bias";
   the remedy is confidence bands and analysis inside sub-regions. Shapley-based explanations [S20, abstract] give
   additive local and global attributions with interactions and cover ablation and tunability as special cases.
7. Dependent inputs [S21, abstract]. Sobol'-type (ANOVA) indices "present a difficult interpretation in the presence
   of statistical dependence between inputs"; Shapley effects "allocate the mutual contribution (due to correlation and
   interaction) of a group of inputs to each individual input". Tunability [S22, abstract] is an alternative measure
   (gain from tuning against a default); the opened page does not give its definition.
8. A forecasting precedent [S23, full text]. TSBench runs fANOVA over MLP forecasters on Monash data with 3 seeds per
   configuration; context length "needs to be carefully tuned per dataset"; normalisation (NLinear's last-value
   subtraction) was fixed, not part of the importance analysis.
9. Block bootstrap [S24, abstract]. Block-bootstrap accuracy depends on block length, chosen by empirical selectors
   whose guarantees are asymptotic in the series length; the setting covered includes variance estimation "under the
   smooth function model", which is where a variance share (a smooth function of per-config means) belongs. Künsch
   (1989) and Politis (2003) would be the standard references but their Project Euclid pages returned no content, so
   they are not cited. None of the opened sources covers a bootstrap with about four blocks.
10. I found no published procedure for qualifying an importance share computed from a single-seed, single-horizon,
    epoch-capped table. The literature's qualifiers are: one dataset (S14), the grid's ranges (S14, S15), global
    against local (S15, S16), sampling bias (S19), and dependence between inputs (S21).

### A4. Validation-to-test generalisation and benchmark critiques

1. Selection bias [S25, abstract]. Variance in a model-selection criterion "introduces the potential for over-fitting
   in model selection"; the effect "can be surprisingly large" and "often of comparable magnitude to differences in
   performance"; common evaluation practice is "susceptible to a form of selection bias".
2. Minimum-error optimism [S26, abstract]. The minimum cross-validation error is "biased downward as an estimate of the
   test error" at the chosen value; a correction can be estimated from the selection process itself.
3. Overtuning [S27, abstract]. "In approximately 10% of cases" the validation-best configuration generalises worse
   than the default or first configuration; awareness needed "particularly in the small-data regime".
4. Temporal shift [S28, abstract]. Under temporal distribution shift, error estimation and model selection need
   adaptive rolling windows and pairwise comparisons. [S29, abstract]: for non-stationary real series "the most
   accurate estimates are produced by out-of-sample methods that preserve the temporal order of observations".
5. LTSF benchmark practice. TFB [S30, full text]: implementations "often employ a 'Drop Last' trick in the testing
   phase", which "causes unfair comparisons" (PatchTST on ETTh2 moves from 0.4203 to 0.3483 as batch size grows);
   performance "varies with changing experimental settings, e.g., splits among training/validation/testing data" and
   the normalisation method; its 8-set hyperparameter selection does not say which split chooses. No champions [S31,
   abstract]: "slight changes to experimental setups or current evaluation metrics drastically shift the common
   belief". Cherry-picking [S32, abstract]: with four datasets 46% of methods can be made best and 77% top three;
   going from 3 to 6 datasets cuts the risk of picking the wrong best by about 40%. Seeking SOTA [S33, abstract]:
   standard sets are dominated by seasonal cycles; asks for structural breaks and drift. Pitfalls [S34, abstract]:
   non-stationarity drives common evaluation mistakes. ILI [S35, full text]: "too small and idiosyncratic to serve as
   reliable benchmarks" with "significant distribution drift between the training and testing sets". Lookback [S7]:
   a fixed lookback can invert rankings.

## B. How each finding applies to RQ3 here

### B1. The validation direction on ETTh1 is opposite to the published test-split direction

Project numbers (validation, verified): RQ3C RevIN-off minus bridge on PatchTST/42's own shape is +0.0059, -0.0125,
-0.0818, -0.2306 at T=96, 192, 336, 720 (docs/REPORT_DRAFT.md RQ3C section); the table_best RevIN-on twin is worse
than table_best by 0.029, 0.088, 0.227 at T=192 to 720. Published test numbers for the same public benchmark and the
same model size (A1.1): without normalisation is worse by 0.013, 0.016, 0.023, 0.045. The signs agree at T=96 and are
opposite from T=192, and the horizon trends run in opposite directions. The DLinear numbers (A1.2) show the same
published pattern for linear models, and the DLinear authors attribute it to train-test shift on ETTh1.

What this does and does not mean. It gives the risk already recorded in docs/STATE.md (the DLinear precedent:
RevIN-less models lower on validation, higher on test) direct support in the literature, now for PatchTST/42's own
shape. It does not predict this project's test values: the published runs use a different recipe (no Adam beta1 0.95,
no epoch-1 warm-up, possibly drop_last at test per [S30], one seed, possibly the affine RevIN), and the in-paper
contrast is the only like-for-like part. The registered instruments are the right ones: the A7 rank check (42 off,
22 on among the 64), the one-sided A23 twin test (whose H1 is exactly the published direction), and RQ3C (whose H1 is
the validation direction). Under RQ3C outcome (c) the descriptive ratio interval is what will show whether the
direction reversed, so it must be printed whatever p says.

### B2. What "on" and "off" are, in the literature's terms

On is RevIN without affine parameters; off is global z-scoring with training statistics. In Berthelier et al.'s
taxonomy [S6] this is "standard normalization" against "RevIN (w/o alpha, beta)", the comparison in which Traffic
favoured standard normalisation and Electricity and Solar favoured RevIN. Calling the off arm "no normalisation" would
be wrong, and the RevIN label should carry "without affine". The affine-free choice is the one [S6] recommends, so it
is not a weakness, but it differs from the original RevIN [S4].

### B3. E8 is a global importance statement; the literature says that answers a different question

E8 is a balanced two-way ANOVA on a complete table, which for the crossed factors is the exact functional ANOVA on
that finite grid (no surrogate error). Three literature points limit what it can say:

* Global importance is dominated by the largest factor and can hide what matters among good configurations
  [S15, S16]. With instance_norm at 83% of the sum of squares, the architecture fields' table-wide shares are not
  evidence that they do not matter near the top. The within-half shares in the reasoning document (patch length 0.40
  of the RevIN-off half) are the literature's "local" view and should go through report.py and the verifier.
* Importance depends on the dataset [S14, S16]. The ETTh1/ILI reversal (83% off against 3% on) and the -0.21
  Spearman between the two tables are this result in miniature. Two datasets cannot carry a general statement; [S14]
  used 100 and [S32] shows how few datasets mislead.
* The five architecture fields are not crossed; Sobol'/ANOVA-type per-field shares are hard to interpret with
  dependent inputs and Shapley effects are the recognised fix [S21, S20]. The report's current caveat is the honest
  minimum.

"Which design choices win" in the HPI literature is answered by ablation or local importance around the configurations
being compared [S16, S17], not by a variance share. RQ3's ETTh1 question is in practice "what separates table_best
from PatchTST/42", and the project has the table to answer it by exact lookups (C2).

### B4. Uncertainty of the shares

The A36 window-block interval is a recognised kind of method for a smooth function of means of dependent data [S24],
but its theory is asymptotic in the number of blocks and none of the opened sources supports a coverage statement at
about four blocks. The critic's "coarse, window-sampling only" label is what the literature allows. Seed noise is not
covered, and it is heteroscedastic here: the RevIN-on half of the ETTh1 table has an SD of values of 0.0054, below the
pooled seed SD of 0.0132 measured on the (all RevIN-off) top 100, and E6/RQ3C seed SDs are mostly larger for the off
arms (T=192: 0.0059 against 0.0019 for table_best against its twin; 0.0137 against 0.0023 for RevIN-off against the
bridge; T=720 RQ3C is the exception, 0.0062 against 0.0096). So 0.0132 is an off-half yardstick only.

### B5. Selection optimism

The project's seed-level measurement (table_best +0.0096 on fresh seeds at T=336, about a tenth of the gap) is the
kind of optimism [S25, S26] describe and is consistent with them. The window-level part, the one that matters for
test, is the regime question of B1: one validation period, a dataset with documented train-test shift [S2], and about
four independent 28-day blocks at T=336 (A36), which is effectively the small-data regime where overtuning is most
frequent [S27]. The literature's remedy before a test is an order-preserving out-of-sample check inside the data one
may use [S28, S29]; the project has the per-window files to do this on validation alone (C1).

### B6. Scope limits the literature asks to state

Lookback fixed at 336 on ETTh1 [S7]; the normalisation effect is lookback-dependent by construction because RevIN's
statistics are taken over the lookback. One recipe [S31]. Two datasets [S32]. No drop_last, so numbers are not
comparable with published ETTh1 tables [S30] (A11 already says so). ILI is unreliable as a benchmark [S35] (A11 already
calls it a robustness check).

### B7. Does the literature say the RQ3 design or wording has a flaw?

* Design: no fatal flaw. Given the published ETTh1 shift, the three registered test-split readings are what the
  literature would ask for. Two weaknesses are documented in the literature: (i) the RQ3 answer leans on a global
  variance share, which by [S15, S16] cannot say which choices make the good configurations good; (ii) every RQ3
  statement and the selection itself rest on one four-month validation period of a dataset with documented
  train-test shift [S2, S5], with no temporal check inside validation yet. Both are fixable on CPU (C1 to C3).
* Wording: the RevIN label omits "without affine" and the off arm is sometimes read as "no normalisation" (B2); any
  sentence that lets "RevIN off is better on ETTh1" stand without the split qualifier is contradicted by published
  test-split ablations (B1). "Design choices win" should not be attached to E8's shares.

## C. Ranked open analyses (value per hour, report due now)

Done: item 1 (RQ3C validation reading and backend offset, in docs/REPORT_DRAFT.md) and item 3 (A36 window-block
interval). Each item below needs a dated registration note before any value is computed, a script writing into
results/, report.py rendering, and a verifier re-score (rules 5 and 6). None touches the test split. Costs are CPU
hours for script plus tests plus run.

C1. Temporal stability inside validation (open item 2, extended). 1.5 to 2 h. Rank 1.
What: from the local per-window files, (a) per validation month and per horizon, the arm differences table_best minus
PatchTST/42 and twin minus table_best (E6, 200 files) and RevIN-off minus bridge (RQ3C, 80 files, unselected, same
device), with the count of seeds of each sign; (b) a split-half check on the E1 ETTh1 table (2,368 files): first half
against second half of the validation windows with a gap between them, Spearman of the 2,368 half-means overall and
within each instance_norm half, and the share of the 1,184 twin pairs with off lower in each half. Shows: whether the
orderings that the A7 rank check, the A23 twin and RQ3C will read on test are stable across adjacent periods inside
validation; it is the pre-test, validation-only analogue of the rank check. Registration note: month assignment by
window start (as results/revin_prediction.json); split at the median window; gap of L + T windows so that no input or
target hour is shared (or T if only targets must be disjoint; fix one); statistics as listed; "descriptive, validation
only, committed before any test row, not a prediction of test values"; caveats that every run's best epoch was chosen
on all validation windows and table_best was selected on them, so only the RQ3C contrast is free of selection. At
T=720 a window spans 44 days, so month labels are coarse. Literature: [S2, S5, S28, S29, S6].

C2. Ablation path and local factorial between PatchTST/42's in-grid neighbour and table_best (new). Under 1 h.
Rank 2.
What: start at p16 s8 l3 h4 d16 f4 r0.3 instance_norm on (PatchTST/42 with ff ratio 4 in place of its out-of-grid 8),
end at table_best p12 s12 l4 h2 d16 f4 r0.3 off. The fields that differ are stride mode, patch length, depth, heads
and instance_norm. A code-only check of the feasible set (leaguetst.search.feasible_all) shows the architectures
p16s8, p16s16 and p12s12 at depths 3 and 4 (d16, f4) are in the grid and p12s6 is not, so 24 of the 32 corners are
lookups, including a complete 2^4 factorial at full stride (patch 16 or 12, depth 3 or 4, heads 4 or 2, on or off).
Report the Fawcett-Hoos greedy path both ways (ablation is path dependent) and exact Shapley values with pairwise
interactions over the 16-corner factorial, on E1 seed-2021 validation MSE, with 3-seed means beside where they exist.
Shows: in the HPI literature's own form, which of the changes separate the two configs inside the grid at 30 epochs,
and whether instance_norm interacts with the other three fields at these corners. Registration note: start, end,
corners, value and path rule fixed; "descriptive, validation, one seed, 30-epoch cap, in-grid; not an RQ3C prediction;
no test implication"; seed-SD yardstick per instance_norm half (B4). Literature: [S16, S17, S18, S20].

C3. Local importance in the top quantile and within halves (open item 6, reframed). 30 to 60 min. Rank 3.
What: main-effect and two-way shares inside the top 100 by 3-seed mean (gamma about 4.2%, all RevIN off) and inside
each instance_norm half at seed 2021, with the standard error of a 3-seed mean (0.0076) printed beside the spread.
Shows: the global-against-local contrast [S15, S16] in E8's units; expected to show that little is resolved among the
leaders, which states the flatness formally. Registration note: descriptive; the top set was selected on seed 2021,
so shares use the 3-seed means and the selection bias is stated [S19]. Literature: [S15, S16, S19].

C4. Seed-level selection optimism with an interval (open item 4). About 1 h. Rank 4.
What: table_best's best-in-30 validation value on seeds 2024 to 2030 against its 3 selection seeds, bootstrap over
seeds, both datasets, PatchTST/42 and the twin as unselected controls. Shows: how much of the E6 validation gap is
seed luck (the reasoning document's +0.0096 at T=336). Registration note: descriptive, validation gap only, no test
implication. Literature: [S25, S26, S27]. Value is capped because the window-level component stays unmeasured.

C5. Seed variance by normalisation (new, small). About 30 min. Rank 5.
What: per horizon, the seed-SD ratio of each RevIN-off arm to its RevIN-on counterpart (table_best against twin,
RevIN-off against bridge), with a bootstrap interval over the 10 seeds. Shows: whether off trades lower mean
validation MSE for higher seed variance, which [S25] links to over-fitting in selection; it also documents that the
pooled SD 0.0132 is an off-half yardstick. Registration note: descriptive, validation. Literature: [S25].

C6. Twin-pair off advantage by shape group (open item 5). About 1 h. Rank 6.
What: the 1,184 E1 pairs grouped by patch length, stride, depth, ff ratio and dropout. Shows: interaction of
normalisation with architecture across the whole grid. Partly superseded by C2 (local interactions at the corners
that matter) and by RQ3C's validation reading, so lower now. Literature: [S16, S20].

C7. Shapley effects for the five uncrossed architecture fields (new). About 2 h. Rank 7.
Replaces the non-orthogonal per-field shares with an allocation the literature accepts for dependent inputs [S21,
S20]. Low value for this report: the architecture share is 8% and the fields' table-wide shares are not what RQ3 needs.

C8. A36 block-length sensitivity at blocks 336 and 168 (critic's non-blocking suggestion). About 20 min. Rank 8.
Display only, never for selection; [S24] says results depend on block length. Low value.

GPU runs. The literature does not make a strong case for any before the report. The most defensible is a
rolling-origin re-validation inside the train split (train on months 1 to 8, validate on months 9 to 12) for
table_best, its twin, PatchTST/42 and the RevIN-off arm, 4 horizons, 5 seeds: 80 runs at about 7 min on a MIG slice,
about 9.3 slice-hours, about 65 SU [S28, S29]. Its case is moderate, not strong: it changes the training length, the
test is the real out-of-sample period, and a post-test run would need its own registration. An ILI 2^3 decomposition
(320 runs at about 1 min, about 37 SU) is not recommended: ILI is an unreliable benchmark [S35] and a robustness check
under A11. A second seed of the full ETTh1 table (about 580 SU) is not justified: 1,184 paired differences already
average out seed noise for the on/off effect.

## D. Wording the literature supports or forbids

Supported (each still subject to the critic and report.py):
* Name the factor precisely: "instance normalisation (RevIN without affine parameters) against global z-scoring with
  training-split statistics" [S6, S4]; never "with and without normalisation".
* A separate literature-context paragraph, with no project number in it: "Published ablations on the public ETTh1
  benchmark report the opposite direction on its test split: PatchTST/42 with instance normalisation has lower test
  MSE than without at all four horizons, by a margin that grows with horizon (Nie et al., Table 11), and last-value
  normalisation helps a linear model most at long horizons, which Zeng et al. attribute to a train-test distribution
  shift on ETTh1. The normalisation result here is validation-only and is not a statement about RevIN on ETTh1; the
  registered A23 and RQ3C readings test it once."
* "E8's shares are global over the A10 grid at T=336; importance among the best configurations can differ (Watanabe et
  al. 2023; Biedenkapp et al. 2018), and the within-half shares are given for that reason."
* "Importance depends on the dataset (van Rijn and Hutter 2018; Biedenkapp et al. 2018); with two datasets no general
  statement is made."
* "All RQ3 statements hold at lookback 336 (ETTh1) under one recipe; lookback and recipe can change rankings
  (Abdelmalak et al. 2025; Brigato et al. 2025)."
* For A36: "a block bootstrap over validation windows, about four blocks; block-bootstrap accuracy depends on block
  length (Nordman and Lahiri 2014), so the interval is a coarse display".
* Under any RQ3C outcome, print the descriptive RevIN-off / bridge ratio and interval so a reversal is visible.

Forbidden, or unsupported by the literature:
* "RevIN hurts on ETTh1", "RevIN off is better for ETTh1" or "for long horizons", without "on validation, in this
  grid and recipe": contradicted by [S1, S2] on the test split.
* "Instance normalisation is the most important hyperparameter of PatchTST": one grid, one dataset, one horizon
  [S14, S15, S16].
* "Architecture does not matter" from a dominated global share [S15, S16] (already on the critic's list).
* Calling the off arm "no normalisation" [S6], or citing published ETTh1 numbers beside this project's (drop_last and
  recipe differ [S30]).
* "The validation-selected configuration generalises" or any reading of the E6 validation gap as an expected test gap
  [S25, S26, S27].
* Any coverage claim for the A36 interval [S24].
* "fANOVA" for E8 (already forbidden; S13 and S14 define fANOVA as a model-based marginal decomposition).
* Citing RevIN's long-horizon benefit from secondary summaries: the paper itself could not be opened, so cite only its
  ICLR abstract page.

## E. Sources opened (this session, 2026-12-03)

"Full" means the text was read through WebFetch (model-written reading of the whole page or the stated part);
"abstract" means only the abstract page.

S1. A Time Series is Worth 64 Words: Long-term Forecasting with Transformers (PatchTST). Nie, Nguyen, Sinthong,
Kalagnanam. 2022 (ICLR 2023). arXiv 2211.14730. https://arxiv.org/abs/2211.14730 (abstract page) and
https://ar5iv.labs.arxiv.org/html/2211.14730 (full, first 100,000 of 107,563 characters, Table 11 read twice).
S2. Are Transformers Effective for Time Series Forecasting? (DLinear). Zeng, Chen, Zhang, Xu. 2022. arXiv 2205.13504.
https://arxiv.org/abs/2205.13504 (abstract page) and https://ar5iv.labs.arxiv.org/html/2205.13504 (full).
S3. Revisiting Long-term Time Series Forecasting: An Investigation on Linear Mapping (v2 retitled "... Affine
Mapping"). Li, Qi, Li, Xu. 2023, v2 2026. arXiv 2305.10721. https://arxiv.org/abs/2305.10721 (abstract) and
https://ar5iv.labs.arxiv.org/html/2305.10721 (full, v1).
S4. Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift. Kim, Kim, Tae,
Park, Choi, Choo. ICLR 2022. No arXiv id. https://iclr.cc/virtual/2022/poster/6034 (abstract); also opened
https://github.com/ts-kim/RevIN (README) and https://seharanul17.github.io/RevIN/ (project page). The paper at
https://openreview.net/forum?id=cGDAkQo1C0p and https://openreview.net/pdf?id=cGDAkQo1C0p could not be opened
(verification wall).
S5. Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting. Zhou, Zhang, Peng, Zhang, Li,
Xiong, Zhang. 2020 (AAAI 2021). arXiv 2012.07436. https://ar5iv.labs.arxiv.org/html/2012.07436 (full, dataset section).
S6. On the Role of Reversible Instance Normalization. Berthelier, Nabil, Le Naour, Niamke, Perlaza, Neglia. 2026.
arXiv 2603.11869. https://arxiv.org/abs/2603.11869 (abstract) and https://arxiv.org/html/2603.11869v1 (full).
S7. Channel Dependence, Limited Lookback Windows, and the Simplicity of Datasets: How Biased is Time Series
Forecasting? Abdelmalak, Madhusudhanan, Choi, Kloetergens, Yalavarthi, Stubbemann, Schmidt-Thieme. 2025, v3 2026.
arXiv 2502.09683. https://arxiv.org/abs/2502.09683 (abstract) and https://arxiv.org/html/2502.09683v3 (full, first
100,000 of 151,300 characters).
S8. Non-stationary Transformers: Exploring the Stationarity in Time Series Forecasting. Liu, Wu, Wang, Long. 2022.
arXiv 2205.14415. https://arxiv.org/abs/2205.14415 (abstract).
S9. Dish-TS: A General Paradigm for Alleviating Distribution Shift in Time Series Forecasting. Fan, Wang, Wang, Wang,
Zhou, Fu. 2023 (AAAI 2023). arXiv 2302.14829. https://arxiv.org/abs/2302.14829 (abstract).
S10. Adaptive Normalization for Non-stationary Time Series Forecasting: A Temporal Slice Perspective (SAN). Liu,
Cheng, Li, Huang, Liu, Xie, Chen. NeurIPS 2023. No arXiv id found. https://neurips.cc/virtual/2023/poster/72816
(abstract). The proceedings PDF
https://papers.neurips.cc/paper_files/paper/2023/file/2e19dab94882bc95ed094c4399cfda02-Paper-Conference.pdf came back
as undecodable binary and was not read.
S11. Frequency Adaptive Normalization For Non-stationary Time Series Forecasting (FAN). Ye, Deng, Zou, Gui. 2024
(NeurIPS 2024). arXiv 2409.20371. https://arxiv.org/abs/2409.20371 (abstract).
S12. Noise or Signal? Deconstructing Contradictions and An Adaptive Remedy for Reversible Normalization in Time Series
Forecasting. Fu, Yang. 2025. arXiv 2510.04667. https://arxiv.org/abs/2510.04667 (abstract).
S13. An Efficient Approach for Assessing Hyperparameter Importance (fANOVA). Hutter, Hoos, Leyton-Brown. ICML 2014,
PMLR 32. No arXiv id. https://proceedings.mlr.press/v32/hutter14.html (abstract).
S14. Hyperparameter Importance Across Datasets. van Rijn, Hutter. 2017 (KDD 2018). arXiv 1710.04725.
https://arxiv.org/abs/1710.04725 (abstract) and https://ar5iv.labs.arxiv.org/html/1710.04725 (full).
S15. PED-ANOVA: Efficiently Quantifying Hyperparameter Importance in Arbitrary Subspaces. Watanabe, Bansal, Hutter.
2023 (IJCAI 2023). arXiv 2304.10255. https://arxiv.org/abs/2304.10255 (abstract) and
https://ar5iv.labs.arxiv.org/html/2304.10255 (full, first 100,000 of 136,716 characters).
S16. CAVE: Configuration Assessment, Visualization and Evaluation. Biedenkapp, Marben, Lindauer, Hutter. LION 12,
2018. DOI 10.1007/978-3-030-05348-2_10 (Springer page redirected to a login and was not read).
https://ml.informatik.uni-freiburg.de/wp-content/uploads/papers/18-LION12-CAVE.pdf (full; WebFetch returned the PDF
as binary and its text was extracted locally with a short standard-library script, then the files were deleted).
S17. Analysing differences between algorithm configurations through ablation. Fawcett, Hoos. Journal of Heuristics
22(4):431-458, 2016. DOI 10.1007/s10732-014-9275-9.
https://ideas.repec.org/a/spr/joheur/v22y2016i4d10.1007_s10732-014-9275-9.html (abstract).
S18. Efficient Parameter Importance Analysis via Ablation with Surrogates. Biedenkapp, Lindauer, Eggensperger, Hutter,
Fawcett, Hoos. AAAI 2017. DOI 10.1609/aaai.v31i1.10657. https://mlanthology.org/aaai/2017/biedenkapp2017aaai-efficient
(abstract). https://ojs.aaai.org/index.php/AAAI/article/view/10657 was refused (bot protection).
S19. Explaining Hyperparameter Optimization via Partial Dependence Plots. Moosbauer, Herbinger, Casalicchio, Lindauer,
Bischl. 2021 (NeurIPS 2021). arXiv 2111.04820. https://arxiv.org/abs/2111.04820 (abstract).
S20. HyperSHAP: Shapley Values and Interactions for Explaining Hyperparameter Optimization. Wever, Muschalik,
Fumagalli, Lindauer. 2025 (AAAI-26). arXiv 2502.01276. https://arxiv.org/abs/2502.01276 (abstract).
S21. Shapley effects for sensitivity analysis with correlated inputs: comparisons with Sobol' indices, numerical
estimation and applications. Iooss, Prieur. 2017, v7 2019. arXiv 1707.01334. https://arxiv.org/abs/1707.01334
(abstract).
S22. Tunability: Importance of Hyperparameters of Machine Learning Algorithms. Probst, Bischl, Boulesteix. 2018. arXiv
1802.09596. https://arxiv.org/abs/1802.09596 (abstract).
S23. Hyperparameter Tuning MLP's for Probabilistic Time Series Forecasting (TSBench). Madhusudhanan, Jawed,
Schmidt-Thieme. 2024. arXiv 2403.04477. https://arxiv.org/html/2403.04477v1 (full).
S24. Convergence rates of empirical block length selectors for block bootstrap. Nordman, Lahiri. Bernoulli 20(2),
2014. arXiv 1403.3275. https://arxiv.org/abs/1403.3275 (abstract).
S25. On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation. Cawley, Talbot. JMLR
11:2079-2107, 2010. No arXiv id. https://www.jmlr.org/papers/v11/cawley10a.html (abstract).
S26. A bias correction for the minimum error rate in cross-validation. Tibshirani, Tibshirani. Annals of Applied
Statistics 3(2), 2009. arXiv 0908.2904. https://arxiv.org/abs/0908.2904 (abstract).
S27. Overtuning in Hyperparameter Optimization. Schneider, Bischl, Feurer. 2025 (AutoML 2025). arXiv 2506.19540.
https://arxiv.org/abs/2506.19540 (abstract).
S28. Model Assessment and Selection under Temporal Distribution Shift. Han, Huang, Wang. 2024. arXiv 2402.08672.
https://arxiv.org/abs/2402.08672 (abstract).
S29. Evaluating time series forecasting models: An empirical study on performance estimation methods. Cerqueira,
Torgo, Mozetic. 2019 (Machine Learning 109, 2020). arXiv 1905.11744. https://arxiv.org/abs/1905.11744 (abstract).
S30. TFB: Towards Comprehensive and Fair Benchmarking of Time Series Forecasting Methods. Qiu, Hu, Zhou, Wu, Du,
Zhang, Guo, Zhou, Jensen, Sheng, Yang. PVLDB 17(9), 2024. arXiv 2403.20150. https://arxiv.org/html/2403.20150v4 (full,
two readings).
S31. There are no Champions in Supervised Long-Term Time Series Forecasting. Brigato, Morand, Strømmen, Panagiotou,
Schmidt, Mougiakakou. 2025, v2 2026 (TMLR). arXiv 2502.14045. https://arxiv.org/abs/2502.14045 (abstract).
S32. Cherry-Picking in Time Series Forecasting: How to Select Datasets to Make Your Model Shine. Roque, Soares,
Cerqueira, Torgo. 2024 (AAAI-25). arXiv 2412.14435. https://arxiv.org/abs/2412.14435 (abstract).
S33. Seeking SOTA: Time-Series Forecasting Must Adopt Taxonomy-Specific Evaluation to Dispel Illusory Gains. Saqur,
Bergmeir, Horvath, Schmidt, Rudzicz, Lyons. 2026. arXiv 2603.15506. https://arxiv.org/abs/2603.15506 (abstract).
S34. Forecast Evaluation for Data Scientists: Common Pitfalls and Best Practices. Hewamalage, Ackermann, Bergmeir.
2022. arXiv 2203.10716. https://arxiv.org/abs/2203.10716 (abstract).
S35. Simple Feedfoward Neural Networks are Almost All You Need for Time Series Forecasting (title as printed). Sun, Wu,
Boning. 2025. arXiv 2503.23621. https://arxiv.org/abs/2503.23621 (abstract) and https://arxiv.org/html/2503.23621
(full, ILI passages).

Opened but not used as evidence: A Unified Hyperparameter Optimization Pipeline for Transformer-Based Time Series
Forecasting Models, Xu, Wu, Li, Danoy, Bouvry, 2025, arXiv 2501.01394, https://arxiv.org/abs/2501.01394 (abstract; no
importance analysis on the page). Could not be read: Künsch 1989 (Annals of Statistics 17(3), DOI
10.1214/aos/1176347265) and Politis 2003 (Statistical Science 18(2), DOI 10.1214/ss/1063994977) on projecteuclid.org,
both returned empty pages; not cited. Search-result snippets (for example a FreqLite paper, arXiv 2606.01339, and a
blog summary of RevIN) were not opened and are not cited.

## Summary (10 lines)

1. Published ETTh1 test-split ablations run opposite to this project's validation result: PatchTST/42 with instance normalisation is lower at all four horizons, gap growing with horizon (Nie et al. Table 11: +0.013 to +0.045 without it); last-value normalisation helps linear models most at 336 and 720, attributed to ETTh1 train-test shift (Zeng et al.).
2. This gives the recorded DLinear risk direct literature support for PatchTST/42's own shape; it is not a prediction of the project's test values, which the registered rank check, A23 twin (H1 = the published direction) and RQ3C (H1 = the validation direction) settle once.
3. No opened paper reports RevIN on the ETTh1 validation split; Berthelier et al. 2026 (no ETTh1) find instance normalisation "not uniformly best", standard z-scoring beating RevIN on Traffic, the affine layer useless, and RevIN discarding predictive level information.
4. The project's "on" is RevIN without affine and "off" is global z-scoring with training statistics; the report should name them so and never call off "no normalisation".
5. HPI literature: global importance (E8's 83%) is space-, range- and dataset-specific and hides local importance among good configs (PED-ANOVA, CAVE); "which choices win" is answered by ablation or local importance around the compared configs (Fawcett and Hoos), and uncrossed fields need Shapley effects (Iooss and Prieur).
6. The A36 window-block interval is a recognised kind of method for smooth functions of dependent means, but no source supports coverage at about four blocks; "coarse, window-sampling only" is the right label; seed noise is heteroscedastic (off noisier), so 0.0132 is an off-half yardstick.
7. Selection optimism literature (Cawley and Talbot; Tibshirani and Tibshirani; overtuning) fits the measured +0.0096 seed-level part; the window-level part needs an order-preserving temporal check (Cerqueira et al.; Han et al.).
8. Ranked CPU work: C1 temporal stability inside validation (per month and split-half, incl. RQ3C and the 2,368-config split-half Spearman), C2 ablation path and 2^4 local factorial between PatchTST/42's in-grid neighbour and table_best (24 of 32 corners are table lookups), C3 top-quantile and within-half importance, then C4 seed optimism, C5 seed-SD ratio, C6 shape groups, C7 Shapley effects, C8 block-length sensitivity.
9. No GPU run has a strong literature case before the report; a rolling-origin re-validation (about 65 SU) is moderate at best, an ILI 2^3 path (about 37 SU) is not recommended (ILI unreliable).
10. Flaws the literature identifies: RQ3 leans on a global variance share and on one validation period of a shifted dataset; wording must add the split qualifier, the precise normalisation names, lookback 336 and one recipe, and must not say "RevIN hurts on ETTh1" or attach "win" to E8.
