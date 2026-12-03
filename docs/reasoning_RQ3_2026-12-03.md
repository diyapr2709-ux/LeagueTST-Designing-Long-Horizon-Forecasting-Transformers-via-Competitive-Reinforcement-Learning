Provenance note (owner's session, 3 Dec 2026): a reasoning document by a read-only analysis agent at HEAD cb01ed0f. Numbers are copied from the result files it names; values marked 'computed here' are arithmetic on those files and are not results until scripts/report.py emits them and the verifier re-scores them. The report uses only the wording allowed in docs/verdicts/. Not a registration.

# RQ3, "which design choices win?": a reasoning document for the owner and the report writers

Written 2026-12-03 from the checkout at 808e64f8 (one STATE-only commit after the cb01ed0f named in the brief; no
result file differs). Read-only session. Nothing under data/ was opened; results/final/, results/revalidation/,
every CSV and parquet, results/zaratan/arch-20261203-170450-rq3c-etth1-mig and results/runs/RQ3C were not opened;
no RQ3C value exists in anything read here. Every number names its file. Labels: "verified (file)" means a value
that a verifier has independently re-scored or that the report prints from the ledger; "computed here (file)" means
a value computed in this session with .venv/bin/python from that file and not re-scored by anyone; "interpretation"
means my reading. Computed-here numbers are for the owner's orientation and must go through scripts/report.py and
the verifier before any of them enters docs/ or the report (rule 5, rule 6).

## 0. The frame RQ3 lives in

RQ3 asks which design choices win. Three pieces of evidence exist and they measure three different things, as the
critic's item 7 sentence fixes (verified, docs/verdicts/E8.md; docs/REPORT_DRAFT.md line 345):

* E8 measures the normalisation effect inside the table's grid at one horizon and one seed (ETTh1 T=336) or three
  seeds (ILI T=24), on validation at the 30-epoch cap.
* The E6 twin (A23 item 2) measures it for one config, table_best, at 10 seeds and 100 epochs, on validation, at
  four horizons.
* RQ3C (A35) tests whether it transfers to PatchTST/42's own shape, which is outside the grid, and is the only one
  of the three with a registered reading on the test split.

Scope that applies to everything below (verified, docs/PLAN.md A10; docs/feasible_set.md): the feasible set is
2,368 configs, 74 distinct architectures (patch length, stride, layers, width, feed-forward ratio) each repeated 32
times over heads, dropout and instance_norm; widths 16 (2,080 configs) and 32 (288); channel-independent only. RQ3
treats width and channel handling as fixed by the cap, so "architecture" means patch length, stride, depth and
feed-forward ratio at widths 16 and 32.

## 1. What the tables say

### 1a. The instance_norm main effect on ETTh1 and its reversal on ILI

Verified (results/anova/ETTh1_T336.json; results/verify/E8/README.md): on the ETTh1 T=336 table, seed 2021, raw
validation MSE, the two-way ANOVA sum-of-squares shares are architecture 0.082, training setting 0.852, interaction
plus seed noise 0.066 (one seed, so the two cannot be separated). The instance_norm main effect is 0.834 of the total
sum of squares; marginal means 1.1061 with instance_norm off and 1.1660 with it on. On the log scale
(results/anova/ETTh1_T336_log.json) the share is 0.829. The verifier's sensitivity run with 3-seed means where
available gives 0.839 (results/verify/E8/README.md).

Verified (results/anova/ILI_T24.json): on ILI T=24, three seeds, the shares are architecture 0.288, training setting
0.204, interaction 0.180, seed noise 0.329. The instance_norm main effect is 0.033, marginal means 0.2383 off and
0.2332 on: the lower mean is with instance_norm on. Log scale 0.037 (results/anova/ILI_T24_log.json).

Interpretation: the direction reverses between the two tables and the share falls by a factor of about 25. This is
why no "in general" statement about instance normalisation is available from the tables (the critic says the same,
docs/verdicts/E8.md non-blocking). The two tables also disagree as a whole: Spearman between the ETTh1 and ILI
rankings over the 2,368 configs is -0.211 and the top-100 sets share no config (verified, results/table_stats.json).

Computed here (results/ledger.jsonl, E1 ETTh1 seed 2021): the 1,184 twin pairs that differ only in instance_norm
have on-minus-off quartiles +0.0493, +0.0609, +0.0714; the smallest is -0.0030 and the largest +0.1136; 99.5% of
pairs exceed one pooled seed SD (0.0132, results/table_stats.json) and 98.1% exceed two. The group means by patch
length and stride run from +0.0453 (patch 24, half stride, the group that holds the one reversed pair) to +0.0742
(patch 8); by dropout from +0.0539 (0.0) to +0.0652 (0.3). Interpretation: inside this grid at T=336 the off
advantage is close to uniform over shapes, which is what an 83% main effect means in concrete terms; the only hint
of interaction is that the advantage is a little smaller with longer patches at half stride and a little larger with
more dropout.

### 1b. The architecture fields and why their shares are confounded

Verified (results/anova/ETTh1_T336.json): main-effect shares patch_len 0.042, n_layers 0.015, dropout 0.014,
d_model 0.0006, n_heads 0.0006, ff_ratio 0.0004, stride 0.00001. Verified (results/verify/E8/README.md): the five
architecture fields are not crossed under the A10 cap, so their main-effect shares do not sum to the architecture
share (0.058 against 0.082) and are not an orthogonal split; the three setting fields are fully crossed (4 x 4 x 2).

Interpretation: with instance_norm taking 83%, the architecture fields' table-wide shares are computed against a
total dominated by a factor they do not touch, so they look negligible. The honest way to see them is inside each
instance_norm half, where that factor is constant.

Computed here (results/ledger.jsonl, E1 ETTh1 seed 2021, main-effect share of the within-half sum of squares):

* RevIN-off half (1,184 configs, SD of values 0.0181, range 1.0654 to 1.1741): patch_len 0.400 (means 1.0838 at
  patch 8, 1.0936 at 12, 1.1008 at 16, 1.1180 at 24), dropout 0.104, n_layers 0.097; n_heads 0.005, d_model 0.001,
  ff_ratio 0.001, stride 0.000.
* RevIN-on half (SD 0.0054, range 1.1547 to 1.1858): patch_len 0.244, n_layers 0.212, dropout 0.108, d_model 0.033,
  ff_ratio 0.029, n_heads 0.009, stride 0.001.

Interpretation: once normalisation is held fixed, patch length is the one architecture field with a clear signal on
ETTh1 (the span of its means in the off half, 0.034, is about 2.6 pooled seed SDs), depth and dropout have small
effects (shallower and more dropout lower), and stride, feed-forward ratio, width and heads have none that a single
seed can see. The within-half SD in the off half (0.0181) is only 1.4 pooled seed SDs, so most within-half variation
at one seed is noise. Note that E8's own "best architecture" by marginal means (patch 8, full stride, 2 layers, width
16, ff 2; results/anova/ETTh1_T336.json) is not table_best's shape (patch 12, full stride, 4 layers, 2 heads, ff 4,
dropout 0.3, off; results/table_stats.json best_id p12s12l4h2d16f4r3n0i). The space is not additive enough, or not
resolved enough, for marginal bests to compose into the winner.

Computed here (results/ledger.jsonl, E1 ILI 3-seed means): within the RevIN-on half of ILI, dropout 0.290, stride
0.278 (half 0.2230 against full 0.2381), patch_len 0.191 (patch 24 lowest at 0.2274), n_layers 0.090, ff_ratio 0.013.
Verified (results/anova/ILI_T24.json): table-wide, stride 0.134, dropout 0.150, patch_len 0.119, n_layers 0.036.
Interpretation: on ILI the table's main effects point at the fields table_best (patch 24, half stride, 4 layers,
dropout 0.3, on; results/table_stats.json) actually has, so the ILI winner is where the marginal means say it should
be, unlike ETTh1. ILI's seed noise share (0.329) is the largest single component, which is the other reason ILI
cannot carry a design-choice claim.

### 1c. Flatness near the top: can the table rank its leaders at all?

Verified (results/table_stats.json): ETTh1 pooled seed SD 0.0132; 50 configs within one SD of the best 3-seed mean,
340 within two; the seed-2021 winner ranks 99, 30 and 20 on the other seeds and on the top 100 the Spearman between
seed 2021 and the mean of the other seeds is 0.007. ILI: pooled SD 0.0098, 59 within one SD, 282 within two.

Verified (results/e3b/ETTh1_T336.json): live retrain at seed 3001 against the table over 64 configs gives Spearman
0.931 over all 64 and 0.080 within the top 20; mean signed gap -0.0017, interval [-0.0042, +0.0009]; K7 passes.
ILI (results/e3b/ILI_T24.json): 0.748 and 0.550; mean gap +0.0042 [+0.0013, +0.0070]; K7 fails on bias.

Computed here (results/ledger.jsonl, results/e3b/ETTh1_T336_ids.txt): the ETTh1 E3b top 20 by table mean are all
RevIN off and their table means span 1.0687 to 1.0762, a range of 0.0075, which equals the standard error of a
3-seed mean at the pooled SD (0.0132 / sqrt(3) = 0.0076). The top 100 by 3-seed mean run 1.0687 (1st), 1.0762
(20th), 1.0817 (50th), 1.1158 (100th). The live top-20 gap is -0.0013 on ETTh1 (-0.10 pooled SD) against +0.0126
(+1.28 pooled SD) on ILI, where the winner's curse that failed K7 sits (STATE 23 Nov quotes 1.6 SD in the
median-SD unit then in use).

Interpretation: the ETTh1 table ranks its halves (off against on) and its coarse strata, and it cannot rank its
leaders: a Spearman of 0.08 within 20 configs whose means differ by one standard error is what pure noise gives. So
RQ3's ETTh1 answer from the table is one bit (normalisation off) plus a weak preference for shorter patches, more
dropout and fewer layers; it is not "this architecture". ILI's table ranks its leaders somewhat (0.55) but is biased
at the top.

## 2. The 30-epoch cap question

What the check shows. Verified (docs/REPORT_DRAFT.md A23 item 1 section; results/verify/E8/README.md follow-up):
on ETTh1 seed 2021, 760 of 2,368 runs had their best epoch at the cap, 752 of 1,184 RevIN-on and 8 of 1,184
RevIN-off (32.1% / 63.5% / 0.7%). The registered 100-epoch, patience-100 retrain of 20 twin pairs (item REVIN) gives
on-minus-off means +0.0585 at the cap and +0.0615 at 100 epochs, with off lower in 19 of 20 pairs both times; RevIN-on
best epochs at 100 are bimodal (10 pairs at 11 to 24, 10 at 82 to 100); RevIN-off best epochs median 66, 16 of 20
beyond the cap. The gap did not shrink when both twins trained to 100 epochs.

Computed here (results/ledger.jsonl, items REVIN and E1): the RevIN-on twins gained on average 0.0005 from the extra
70 epochs (largest gain 0.0017) and the RevIN-off twins gained 0.0035 (largest 0.0077). In all 40 REVIN runs the
minimum over the first 30 epochs reproduces the E1 value within 0.0006, and exactly in most, although 24 REVIN runs
were on A10 and 16 on A10G while E1's ETTh1 rows are 2,011 A10G and 557 A10: the same seed gives the same first 30
epochs on either card.

Interpretation. The cap artefact that the critic feared ran the other way: the configs that were cut off at 30
epochs were the RevIN-on ones, but letting them run to 100 bought them almost nothing, while the RevIN-off configs,
which were not at the cap, gained more. Half the RevIN-on runs put their best epoch past 80 only because their curves
are flat there under the type3 schedule, not because they were still improving. The 30-epoch cap therefore does not
explain the off advantage at T=336.

What it does not show. One seed (2021), 20 pairs chosen along the off ranking, one horizon, validation only, no
interval (the critic's rule-6 status for E8 is "descriptive, verified, no interval", STATE 3 Dec). It says nothing
about the test split and nothing outside the grid. It also does not test the recipe: both twins use the audited
recipe (rule 3), so a RevIN-on model that wants a different schedule is not in scope and cannot be, by the rules.
The E6 arms (100 epochs, patience 100, 10 seeds) corroborate for one config at four horizons: table_best's
RevIN-on twin is worse than table_best by 0.0289, 0.0881 and 0.2274 at T=192, 336 and 720 and equal at T=96
(computed here, results/ledger.jsonl; matches docs/REPORT_DRAFT.md E6 table).

## 3. E6 on validation

### 3a. The three ETTh1 arms per horizon

Computed here (results/ledger.jsonl, item E6, 10 seeds each; every value matches the docs/REPORT_DRAFT.md E6 table
generated by scripts/report.py):

| T | PatchTST/42 | table_best | RevIN-on twin | table_best / PatchTST | twin / PatchTST | twin minus table_best |
|---|---|---|---|---|---|---|
| 96 | 0.6761 | 0.6828 | 0.6826 | 1.010 | 1.010 | -0.0002 |
| 192 | 0.9218 | 0.8958 | 0.9248 | 0.972 | 1.003 | +0.0289 |
| 336 | 1.1651 | 1.0747 | 1.1629 | 0.922 | 0.998 | +0.0881 |
| 720 | 1.4425 | 1.2044 | 1.4317 | 0.835 | 0.993 | +0.2274 |

Four-horizon means 1.0514, 0.9645, 1.0505 (computed here; docs/RQ3_test_plan_2026-12-03.md prints 0.9644 for
table_best from the same rows, a rounding difference). Per seed, table_best / PatchTST/42 on the four-horizon
endpoint lies between 0.903 and 0.929 and is below 1 on all 10 seeds; twin / PatchTST/42 lies between 0.988 and
1.007 and is below 1 on 5 of 10 seeds; twin / table_best between 1.079 and 1.098 (computed here).

ILI (computed here, same file): PatchTST/42 0.2190, 0.2136, 0.2127, 0.2273 and table_best 0.2115, 0.1901, 0.1861,
0.2080 at T=24, 36, 48, 60; four-horizon means 0.2181 and 0.1989; per-seed ratio 0.874 to 0.956, below 1 on all 10
seeds. No ILI twin exists because ILI's table_best already has instance_norm on (A23).

### 3b. What the twin implies

Interpretation: on validation the twin minus table_best gap (0.029, 0.088, 0.227 at T=192, 336, 720) matches the
table_best minus PatchTST/42 gap (0.026, 0.090, 0.238) nearly one for one, and at T=96 both are zero or slightly
negative (table_best is 0.0067 worse than PatchTST/42 there, about 2.4 of table_best's own seed SDs of 0.0028 and 2.8 of
PatchTST/42's 0.0024, and so is the twin). So on this one shape, switching instance_norm on removes the whole advantage at every horizon, and the
shape with instance_norm on is indistinguishable from PatchTST/42 within seed noise. The allowed sentence is exactly
this and no more: "On validation, the table_best RevIN-on twin sits at PatchTST/42's level at all four ETTh1
horizons (E6, 10 seeds, 100 epochs)" (docs/verdicts/E8.md). It does not say the converse (that PatchTST/42's shape
would gain from switching off), which is RQ3C's question, and it does not say anything about test.

Two further observations from the same rows (computed here, results/ledger.jsonl), both interpretation: the
advantage grows with horizon (ratio 1.010, 0.972, 0.922, 0.835), and PatchTST/42's best epoch is early at the long
horizons (median 10.5 at T=336, 6 at T=720) with its epoch-30 value above its best (1.1734 against 1.1651; 1.4814
against 1.4425; docs/REPORT_DRAFT.md E6 table), while table_best peaks later (median 26 and 23). The RevIN-on models
reach their best validation value early and then drift up on validation at long horizons under this recipe; the off
models keep improving longer. This is descriptive and recipe-bound.

### 3c. The cross-device split and whether it can matter

Verified (docs/PLAN.md A35 addendum 1 item 4; STATE 3 Dec): E6's ETTh1 PatchTST/42 arm ran 25 of 40 runs on NVIDIA
A10 and 15 on A10G (per horizon 5/5, 7/3, 7/3, 6/4), while table_best and its twin ran on A10G only, so the E6 ETTh1
primary is cross-device inside Modal. Computed here (results/ledger.jsonl): ILI's PatchTST/42 is 5/5 at every
horizon and ILI's table_best 3/7, 3/7, 3/7, 2/8; E1 ETTh1 itself is 2,011 A10G and 557 A10; E3b ETTh1 is all A10.

Three measurements bound the device effect for this model, all computed here from results/ledger.jsonl:

1. Within E6's ETTh1 PatchTST/42 arm, the A10 mean minus the A10G mean (different seeds on each card, so seed noise
   is mixed in) is +0.0023, +0.0017, -0.0009, +0.0060 at the four horizons, against per-run seed SDs of 0.0024,
   0.0022, 0.0050, 0.0099.
2. Same seed, different card: the 40 REVIN runs reproduce E1's first-30-epoch value within 0.0006 (section 2),
   across A10 and A10G in both directions.
3. Same config and seed across platforms: 264 ETTh1 pick configs were trained both on the Zaratan MIG 1g.5gb slices
   (item PICK_E4B) and on Modal (item PICK, seeds 4001 and 4002). MIG minus A10 over 133 pairs: mean +0.00013,
   median 0.00000, largest 0.0056, 91% within 0.001. MIG minus A10G over 131 pairs: mean -0.00008, median 0, largest
   0.0058, 83% within 0.001. MIG minus MPS over 22 pairs: mean -0.00024, largest 0.0015. On ILI the MIG-minus-Modal
   differences are at most 0.0004 (218 pairs) while MIG minus MPS reaches 0.0397 (22 pairs): MPS is the one backend
   that moves this model, on ILI.

Interpretation: at the effect sizes of table_best against PatchTST/42 (0.026 to 0.238 at T=192 to 720, four-horizon
0.087) the A10/A10G split cannot matter; a per-run device offset bounded near 0.001 in the median and 0.006 in the
worst case is one to two orders of magnitude below the gap. For the twin-against-PatchTST/42 comparison the
differences themselves (-0.0023 to +0.0065 per horizon, -0.0009 on the four-horizon endpoint) are within seed noise
and within the range a device offset could move, so "at PatchTST/42's level" should be read as "indistinguishable
within seed noise and device offsets", which is the same conclusion. The twin-against-table_best comparison is
same-device (both A10G). The bound at 100 epochs is not measured (measurements 2 and 3 are at the 30-epoch recipe),
which is why A35 reports the bridge offset rather than assuming it.

## 4. RQ3C: what the registered control arm can and cannot settle

Registered (verified, docs/PLAN.md A35 and addenda 1 to 3; docs/verdicts/RQ3C_registration.md): two arms on ETTh1,
patchtst42_revin_off (PatchTST/42's shape, patch 16, stride 8, 3 layers, 4 heads, width 16, ff ratio 8, dropout 0.3,
instance_norm off; outside the grid because ff ratio 8 is not in {1, 2, 4}) and patchtst42_bridge (PatchTST/42
itself), seeds 2021 to 2030, four horizons, the audited recipe at 100 epochs, on the MIG slices (addendum 3). The
secondary reading on the test split, once, inside final_v2: H1, revin_off below bridge on the per-seed four-horizon
mean, one-sided exact two-sample permutation over the 184,756 relabellings, "lower" meaning p at most 0.05
uncorrected; outcomes (a) p at most 0.05 and the descriptive interval of table_best minus revin_off (two-level
bootstrap, cross-device, offset beside it) includes zero: "the ETTh1 gain is consistent with the normalisation
setting alone"; (b) p at most 0.05 and that interval below zero: "normalisation and the searched shape both
contribute"; (c) p above 0.05: "a RevIN-off effect on PatchTST/42's shape is not shown; the ETTh1 gain is not
attributed to normalisation alone". None of these licenses "the architecture contributes" or "the architecture claim
rests on ILI". Fallback: if any of the 80 checkpoints fails the NumPy validation preflight within 1e-6, final_v2 is
not built, the test runs on final_v1 and RQ3C is validation-only.

What it can settle (interpretation): one thing cleanly, whether switching instance_norm off on PatchTST/42's own
shape lowers test MSE, with both arms on one device and 10 seeds each, so no device offset enters the p-value. Under
(a) the project can say the ETTh1 gain over PatchTST/42 is consistent with the normalisation setting alone; that is
the strongest RQ3 sentence available in this project and it is still a one-shape, one-dataset, one-test statement
about a secondary with an uncorrected p. Under (b) the shape search added something on top, for this one pair of
shapes. Under (c) nothing is attributed and nothing is denied.

What it cannot settle (interpretation): it cannot separate "PatchTST/42's shape" from "ff ratio 8", the one field by
which that shape leaves the grid; it cannot speak for shapes other than the two it trains; it cannot give a
magnitude (the ratio interval is descriptive, no threshold claim, A35 addendum 1 non-blocking); it cannot be
corrected for multiplicity across the ETTh1 secondaries (A23 twin, Phase 0 ratio, RQ3C), which is stated; and the
(a)/(b) distinction rests on a cross-device interval (table_best on A10G against revin_off on MIG), so if the
descriptive offset (bridge minus E6's PatchTST/42, which mixes device and job type: three concurrent one-thread
workers against one four-thread process) turns out comparable to table_best minus revin_off, (a) against (b) is
ambiguous and must be reported as such. The PICK_E4B/PICK evidence of section 3c (median zero, worst 0.006 per run
at 30 epochs) makes a large offset unexpected; a large one would itself be a finding about the 100-epoch regime or
the job type and should be written up as that, not folded into (a) or (b).

The role of the same-device bridge (interpretation): it is the change the critic forced and it is what makes H1
readable at all. Without it the only PatchTST/42 reference would be E6's cross-platform, cross-job-type arm, and a
RevIN-off "gain" of the size seen on the table (0.05 to 0.07 at T=336) could not be told apart from a platform shift
of unknown size at 100 epochs. With it, the p-value is clean and the offset becomes a separately reported number.

A validation-only reading arrives first (verified, A35 addendum 1 non-blocking 6): RQ3C's validation comparison is
free of E6's selection optimism, because neither arm was chosen on the validation windows, and may be shown labelled
validation-only; the registered reading stays the test. Interpretation, for the owner only and not for the report
before the test: the in-grid neighbours of PatchTST/42's shape (patch 16, stride 8, 3 layers, 4 heads, width 16,
ff ratio 4 in place of 8) have on-minus-off values of +0.0532, +0.0587, +0.0632, +0.0695 at dropout 0.0 to 0.3 on
E1 seed 2021 at T=336 (computed here, results/ledger.jsonl), and ff_ratio's main-effect share is 0.0004
(results/anova/ETTh1_T336.json). So a validation off-advantage on PatchTST/42's shape at T=336 of roughly that size
would be in line with the table; its absence would say ff ratio 8 or the 100-epoch regime behaves differently from
the grid. Either way this is validation; the critic's never-write list forbids any E8 number beside the word test,
and the DLinear precedent (section 5) is the reason.

The ILI side (interpretation): there is no ILI control arm and the plan says none is needed because ILI's table_best
already has instance_norm on (docs/RQ3_test_plan_2026-12-03.md section 3). ILI's table_best differs from PatchTST/42
in three fields, stride 12 against 2, 4 layers against 3, ff ratio 1 against 8 (computed here from the E6
model_config rows, results/ledger.jsonl); two of PatchTST/42's values (stride 2, ff ratio 8) are outside the grid.
An analogous ILI control is well-defined as a run (PatchTST/42's ILI shape with one field changed, or with
instance_norm off to test the direction reversal on that shape), but no single arm decomposes a three-field
difference; a clean decomposition is the 2^3 path, 8 cells x 10 seeds x 4 horizons = 320 runs, and it would be run on
a dataset that A11 calls a robustness check, whose E6 validation wins A23 says not to cite, whose table failed K7 on
bias (results/e3b/ILI_T24.json), and whose seed noise (PatchTST/42 SD 0.0164 at T=24; four-horizon endpoint SD 0.0054
against a gain of 0.019, computed here) is large relative to the effect. The ILI story that exists is descriptive and
in-grid: the table's main effects (half stride, patch 24, dropout 0.3, more layers; results/anova/ILI_T24.json) point
at table_best's own choices. It cannot be tested on the test split because no ILI control arm exists, and the report
should say so rather than lean on it.

## 5. The selection-optimism problem

Where it comes from (verified, docs/PLAN.md E1, A2, A23; STATE 23 Nov): table_best was chosen on the ETTh1 T=336
validation windows, first among 2,368 configs at seed 2021 and then among the top 100 by 3-seed mean. E6 scores it on
the same validation windows at T=336 and on the same validation months at the other three horizons. On ILI all
horizons share the validation weeks used to select, which is why A23 says the ILI E6 validation wins are not cited as
evidence. The plan doc records the risk before any test row (docs/RQ3_test_plan_2026-12-03.md section 1).

Two layers of optimism, interpretation with measurements:

1. Seed level: the three selection seeds are the luckiest of a noisy draw. Computed here (results/ledger.jsonl, E6
   table_best, ETTh1 T=336, best value in epochs 1 to 30 so it is comparable to E1): seeds 2021 to 2023 average 1.0686
   (E1's 3-seed mean is 1.0687), seeds 2024 to 2030 average 1.0782, a shift of +0.0096, about 0.73 pooled seed SD and
   about 2.8 standard errors of the 7-seed mean. The two arms that were not selected on seeds move -0.0009
   (PatchTST/42) and +0.0019 (the twin). On ILI table_best shifts +0.0151 but PatchTST/42 shifts +0.0102 too, so ILI's
   shift is mostly seed noise. The seed-level optimism on ETTh1 is therefore about 0.01, against a gap to PatchTST/42
   of 0.09 at T=336; the registered E6 endpoint uses all 10 seeds and so carries three selection seeds in ten.
2. Window level: the config was chosen for these validation months. Nothing on validation can measure this. The
   precedent (verified, docs/PLAN.md A7; STATE 23 Nov late evening): on ETTh1, DLinear, which has no RevIN, had lower
   validation MSE than PatchTST/42 at all four horizons but higher test MSE. Those numbers sit in the stage-1 records
   (results/README.md says they hold test MSE scored before the lock) and were not opened here. table_best is also a
   RevIN-less model that beats PatchTST/42 on validation, so the precedent applies to it directly. The committed
   pre-test prediction (verified, results/revin_prediction.json) is that the RevIN-off advantage is positive in all
   four validation months, 0.0380, 0.1019, 0.0255, 0.0862, with 96% to 100% of pairs off-better in every month and a
   fitted slope of +0.0068 per month; "no reversal predicted". Interpretation: the advantage is robustly positive on
   validation but varies four-fold between adjacent months, so it is regime-dependent, and the test months are a
   further regime. The prediction is honest and it is weak.

The registered rank check (verified, docs/PLAN.md A7, A31; scripts/build_prereg_spec.py; scripts/eval_test.py
lines 178 to 186): the 64 E3b checkpoints per dataset form a rank check, validation-to-test Spearman and its p over
the 64 runs, no selection, no extra training, no threshold. Computed here (results/e3b/ETTh1_T336_ids.txt,
results/ledger.jsonl): the ETTh1 64 are 42 RevIN off and 22 on; the top 20 are all off with table means spanning one
standard error; the other 44 span 1.0765 to 1.1858 and are 22 off, 22 on. The ILI 64 are 26 off and 38 on.

How to read each outcome (interpretation):

* Spearman near the validation-only live-against-table value, 0.93 on ETTh1 (results/e3b/ETTh1_T336.json): the coarse
  ordering transfers, including the on/off axis; the E6 primary can be read at face value as a validation-to-test
  transfer of ordering, still with no magnitude claim.
* Spearman near zero or negative on ETTh1: the dominant axis has reversed on test, the DLinear pattern, and the E6
  primary and every RQ3 sentence must be read with that in front of it. Because 42 of the 64 are off and the off/on
  split dominates validation, this is exactly the failure mode the check can see.
* Intermediate values: partial transfer; report the number and say no more.
* Within the top 20 nothing is expected on either outcome: validation itself orders them at 0.08, so a low Spearman
  among the leaders on test is not news and a high one would be luck. The report should not compute or quote a
  top-20 test Spearman as if it meant something.
* A descriptive split of the 64 by instance_norm (test MSE of the 42 off against the 22 on) is not registered. If the
  owner wants it, it must be added by dated note before any test row is read and labelled descriptive.

## 6. The honest RQ3 answer today, and its branches

Today (validation only, before any test row; allowed wording from docs/verdicts/E8.md and docs/verdicts/
RQ3C_registration.md). Within the A10 grid on the ETTh1 T=336 table (one seed, validation MSE, 30-epoch cap), the
instance_norm main effect accounts for 83% of the sum of squares; on ILI T=24 (3 seeds) for 3%, favouring
instance_norm on. Descriptive two-way ANOVA; no interval; verifier re-score at results/verify/E8/. RQ3 treats width
and channel handling as fixed by the parameter cap (A10); "architecture" means patch length, stride, depth and
feed-forward ratio at widths 16 and 32. 63.5% of RevIN-on and 0.7% of RevIN-off ETTh1 runs reached the 30-epoch cap;
the registered 100-epoch pair check (A23 item 1, item REVIN) gives on-minus-off +0.0585 at the cap and +0.0615 at
100 epochs with off lower in 19 of 20 pairs both times, so the gap did not shrink when both twins trained to 100
epochs. On validation, the table_best RevIN-on twin sits at PatchTST/42's level at all four ETTh1 horizons (E6, 10
seeds, 100 epochs). The ETTh1 table cannot order its leaders: 50 configs lie within one pooled seed SD of the best
and the live-retrain Spearman within the top 20 is 0.08, so beyond the normalisation setting the table supports only
weak within-grid preferences (shorter patches, more dropout, fewer layers) that one seed cannot confirm. On ILI the
direction of the normalisation effect reverses and the winner's fields follow the table's main effects, but the ILI
table is biased at the top (K7 failed) and ILI is a robustness check. Whether the effect transfers to PatchTST/42's
own shape is RQ3C's registered secondary; its reading follows A35 addendum 1 and is on the test split, once. No RQ3
statement about the test split exists today.

Branches after the owner's single test evaluation (the wording is fixed by docs/RQ3_test_plan_2026-12-03.md
section 6 and A35 addendum 1; "significant" only for the Holm-corrected primaries):

* Primary, table_best against PatchTST/42, Holm over the two datasets: rejection on ETTh1 gives "lower test MSE than
  PatchTST/42"; with the Phase 0 ratio interval entirely below 0.95 at level 1 - 0.05/2, "more than 5% lower test MSE
  than PatchTST/42 (registered secondary)"; lower but the interval reaches 0.95, "the 5% margin is not shown"; not
  lower, reported as such with the rank check beside it. scripts/ratio_test.py computes R as the ratio of means over
  seeds and horizons with the two-level bootstrap (seed rows per arm, one shared circular window-block resample per
  horizon of length input length plus horizon, 4,000 resamples, seed 0) and reports extra pairs without a claim
  (verified, scripts/ratio_test.py).
* A23 twin secondary, one-sided, H1 the twin below table_best on test: not rejected, the RevIN-off choice held on
  test for this config; rejected, the validation picture reversed on test and the report says the twin was lower,
  with no swap (A23 item 2).
* RQ3C secondary: (a), (b) or (c) verbatim from A35 addendum 1, the offset beside the (a)/(b) interval, and the
  validation-only RQ3C comparison shown labelled as such. Under (a) the RQ3 paragraph becomes: on ETTh1 the gain over
  PatchTST/42 is consistent with the normalisation setting alone (one shape, one dataset, uncorrected secondary).
  Under (b): normalisation and the searched shape both contribute, for this pair of shapes. Under (c): not
  attributed. Never "the architecture contributes".
* Rank check: the Spearman over 64 per dataset, read as in section 5, descriptive.
* If the preflight fallback fires, RQ3C is validation-only, the test runs on final_v1, and the RQ3 paragraph keeps
  its last sentence unchanged except that RQ3C's registered test reading did not happen; say why.

## 7. CPU-only analyses that could sharpen RQ3 before the deadline

Ranked by value per hour. Each is a proposal, not run here; each needs a dated registration note before it runs,
output through a script into results/, scripts/report.py rendering, and a verifier re-score before any sentence uses
it. None touches the test split.

1. RQ3C validation-only comparison, when the fetch is recorded (near zero hours). revin_off against bridge on
   validation per horizon and on the four-horizon endpoint, same device, 10 seeds, plus the descriptive offset bridge
   minus E6's PatchTST/42 per horizon with each E6 run's GPU beside it (A35 addendum 1 item 4). Value: the first
   ETTh1 normalisation comparison free of selection optimism, and the offset number that decides whether (a)/(b)
   will be readable. Registration: already covered by A35 addendum 1 ("may be shown labelled validation-only"); add
   the script name and digest by dated note. Must not be written as a prediction of the test.
2. Per-month validation difference of the E6 arms (1 to 2 hours). From the 200 E6 per-window files
   (results/runs/E6/*/perwindow/*.npy; 2,689 windows at T=192, for instance), compute table_best minus PatchTST/42 and
   twin minus table_best by validation month per horizon, as results/revin_prediction.json did for the E1 pairs. Value:
   a committed pre-test prediction for the primary comparison itself, not only for the RevIN pairs, and a direct view
   of regime dependence. Registration: dated note naming the month assignment (window start, as revin_prediction.json)
   and "descriptive, no interval, committed before any test row".
3. Block bootstrap of the instance_norm share over validation windows (1 to 2 hours). The A1 files exist for ETTh1
   (2,368 files of 2,545 windows each, results/runs/E1/ETTh1_T336_s2021/perwindow/); recompute the two-way ANOVA on
   each circular block resample of windows and report the interval of the instance_norm share and of the architecture
   share. Value: the critic's suggested rule-6 interval for E8 at no GPU cost (docs/verdicts/E8.md non-blocking).
   Caveat to register: 2,545 windows at block length 336 give about 7.6 non-overlapping blocks, at 672 about 3.8, so
   the interval will be coarse; the four-fold month-to-month variation of the off advantage already predicts a wide
   one. Registration: fix the block length (A8's T, or eval_test's input length plus horizon; state which), 4,000
   resamples, seed 0, "interval only, no claim". ILI cannot be done locally: no E1 ILI per-window files are under
   results/runs/ (computed here, directory listing); they would have to be collected from the diyapr volume, and the
   ILI share is 3% anyway.
4. Seed-level selection optimism of table_best, with an interval (1 hour). Formalise section 5's +0.0096: E6
   table_best's best-in-30 value on seeds 2024 to 2030 against the E1 3-seed mean, bootstrap over the seven seeds,
   both datasets, with PatchTST/42 and the twin as unselected controls. Value: puts a number on how much of the E6
   validation gap is seed luck (about a tenth on ETTh1 at T=336). Registration: descriptive; concerns the validation
   gap only; no test implication.
5. Twin-pair off advantage by shape group, with seed-2021 noise stated (1 hour). The 1,184 E1 pairs grouped by patch
   length, stride, depth, feed-forward ratio and dropout (section 1a preview). Value: the only in-grid evidence on
   whether the normalisation effect interacts with architecture, which bears on how far the E6 twin result can be
   expected to carry across shapes. Registration: descriptive, validation, in-grid; must not be presented as an RQ3C
   prediction in the report.
6. ANOVA inside the top 100 on the 3-seed means (30 minutes). All 100 are RevIN off (computed here), so this is
   architecture plus heads and dropout only, with the standard error of a 3-seed mean (0.0076) printed beside the
   spread. Expected answer: nothing inside the leaders is resolved. Value: states the flatness in E8's own units.
   Registration: descriptive. The table-wide 3-seed sensitivity (0.839 against 0.834) is already recorded in
   results/verify/E8/README.md and needs no re-run.
7. "Main effects per horizon from the top-100 reseeds" is not well-defined: E1 and its reseeds exist at one horizon
   per dataset (T=336, T=24). The only multi-horizon RQ3 evidence is E6's three arms and, after the fetch, RQ3C's
   two. Drop it, or restate it as item 2.

Citations available for the RevIN context, already opened by the lit-scout on 2026-11-25 (docs/related_work.md
rows A27, A28; also docs/related_work_2026-11-26.md line 413): Kim et al., Reversible Instance Normalization, ICLR
2022, https://iclr.cc/virtual/2022/poster/6034 (no arXiv id recorded in the file); Berthelier et al., On the Role of
Reversible Instance Normalization, 2026, arXiv 2603.11869, https://arxiv.org/abs/2603.11869, which the scout
summarises as finding several RevIN components "redundant or even detrimental". PatchTST (Nie et al., arXiv
2211.14730) and DLinear (Zeng et al., arXiv 2205.13504) are in the same file. Rule 9 requires the lit-scout to
re-open whatever the report cites in the report-writing session; nothing else should be cited for RevIN.

## Summary for the owner (10 lines)

1. On the ETTh1 T=336 table (one seed, validation, 30-epoch cap, A10 grid) instance_norm off is 83% of the sum of squares (results/anova/ETTh1_T336.json, verified); on ILI T=24 it is 3% and favours on (results/anova/ILI_T24.json). No "in general" statement exists.
2. The 30-epoch cap does not explain it: at 100 epochs the 20 twin pairs' on-minus-off went from +0.0585 to +0.0615, off lower in 19 of 20 both times, and the RevIN-on twins gained 0.0005 on average from the extra epochs (docs/REPORT_DRAFT.md A23 item 1; results/ledger.jsonl).
3. Inside the RevIN-off half, patch length is the only architecture field with a visible signal (computed here, 40% of within-half variance, patch 8 best); stride, ff ratio, width and heads show nothing at one seed; E8's marginal-best shape is not table_best's shape.
4. The ETTh1 table cannot rank its leaders: 50 configs within one pooled seed SD of the best, E3b Spearman 0.08 within the top 20, whose means span one standard error (results/table_stats.json; results/e3b/ETTh1_T336.json). RQ3's ETTh1 answer from the table is one bit plus weak preferences.
5. E6 on validation: table_best / PatchTST/42 is 1.010, 0.972, 0.922, 0.835 across the four horizons and its RevIN-on twin 1.010, 1.003, 0.998, 0.993; the twin minus table_best gap matches the table_best minus PatchTST/42 gap almost one for one at T=192 to 720 (results/ledger.jsonl, matching the report's E6 table).
6. The A10/A10G split in E6's PatchTST/42 arm cannot matter at these effect sizes: same-seed runs reproduce across cards within 0.0006 (REVIN against E1) and MIG-against-Modal pairs of the same config and seed differ by 0 in the median and at most 0.006 (264 PICK_E4B/PICK pairs), against a gap of 0.087 on the four-horizon endpoint.
7. RQ3C can settle one thing on test, whether the RevIN-off switch lowers PatchTST/42's own shape, with the same-device bridge keeping the p-value clean; outcomes (a), (b), (c) are the only sentences allowed, none licenses "the architecture contributes", and the (a)/(b) split depends on a cross-device offset that must be printed beside it. ILI has no control arm and no single arm could decompose its three-field difference.
8. Selection optimism is real and measured at the seed level: table_best's fresh seeds 2024 to 2030 are +0.0096 worse than its selection seeds at T=336 on validation (0.73 pooled SD), while the unselected arms move -0.0009 and +0.0019; the window-level part is untestable before the test, and the DLinear precedent (lower validation, higher test, RevIN-less) applies to table_best directly.
9. The registered rank check over the 64 E3b configs (42 off / 22 on on ETTh1) will show whether the on/off axis survives on test; a near-zero or negative Spearman is the DLinear pattern; the top 20 carry no rank information on any outcome.
10. Highest-value CPU work before the deadline: the RQ3C validation-only reading and offset when the fetch lands; a per-month pre-test prediction for the E6 primary from the 200 E6 per-window files; the block-bootstrap interval of the instance_norm share from the 2,368 ETTh1 per-window files (ILI files are not local). All need a dated note first, report.py rendering and a verifier re-score before use.
