# Verifier report: RQ1 fourth-attempt plan (materials A to D), 5 Dec 2026

Independent verifier. Nothing was registered, committed or run on a GPU; no Modal, no Zaratan, no Claude API call.
Repo files were read only. data/ was opened only under data/trainval/ (ETTh1.csv and national_illness.csv, for
fingerprinting); results/final/ and results/revalidation/ were not opened. The held-out lookup tables were rebuilt only
through leaguetst.architect.runner.table_rows (config, seed, curves, best_val_mse, epochs_run: train and validation
fields). The prototype was copied to /private/tmp/claude-501/s/446197880188/scratchpad/verify_rq1/rl_agent and run there.
All verifier scripts and outputs are under /private/tmp/claude-501/s/446197880188/scratchpad/verify_rq1/ (listed at the end).
Arithmetic marked "estimate" is planning arithmetic, not a ledger value (CLAUDE.md rule 5).

## 1. The seven checks

| # | Check | Verdict | One-line reason |
|---|---|---|---|
| 1 | GRPO correctness | FAIL | Estimator formulas match hand derivations, but in the main config (percentile score) the step credit is 3.5x the search-level advantage overall and 10x at the first step, so the update is mostly an immediate per-proposal reward (E4b's failure mode); the length-normalisation switch is never applied by the trainer; no preset matches the design's main config. |
| 2 | Budget fairness (rule 4) | FAIL | Epoch accounting in env.py matches replay.Oracle, but Episode.step returns observed values of configs it did not charge, Tier C spends PatchTST epochs and external meta-data that only the architect gets (A13's portfolio and warm-started TPE controls are dropped), and named prompts hand the LLM a prior the baselines lack. |
| 3 | Hold-out guard | FAIL | Passes fluview, ILINet, FluNet, covid, COVID-19, nationalillness, ILITOTAL, ETT-h1, ETT_h1, ETTh1T336 and transformer_oil_temperature; the hash rule misses every value transform (x1.0001, +1e-6, rounding, log, the converter's own maximise flip; for ILI also float32, seed means, dropped seed); the hash rule is off by default; there is no raw-series check, so a disguised ETTh1 or ILI file feeding Tier C passes. |
| 4 | Data firewall | PASS (3 minor fixes) | No denied name, header or content: across 5,027 external series the largest long-window correlation is 0.892 with ETTh1 and 0.921 with ILI, against at least 0.9907 and 0.9939 for disguised copies; ETTh2/ETTm2 end 2017-10-23 23:00 / 23:45, ETTh1's test starts 2017-10-24 00:00; no lookup benchmark holds ETT or ILI; licence claims match the sources. |
| 5 | Cost | FAIL | 70 to 120 H100-h is a plausible central estimate but unmeasured (my range 65 to 178); the 145 to 260 core omits items; at 144 SU per H100-h the core is 20.9k to 37.4k SU, 6.7 to 12.1 times the 3.1 kSU LeagueTST has left and 1.0 to 1.8 times the whole class's 20.94 kSU; the 8B weights (16.4 GB) do not fit the 13.9 GB free on zt-msai635; design.md converts at 90 SU per H100-h, which is wrong. |
| 6 | Toy evidence | FAIL | Every cited number reproduces exactly, but the arena is unpaired (the policy's sampling changes which tables later arms see), so its 0.02 gaps are inside noise; paired re-evaluation over 4 training seeds: trained minus shuffled +0.003 to +0.031 (1 of 4 intervals excludes 0), TPE beats the trained policy in all 4; "shuffled stays near 0" fails on 8 new seeds (-0.45 to +0.58); it shows a gradient-sign check in-distribution, not transfer. |
| 7 | Misleading-win risks | FAIL | No league (RQ1 says "with a league"); the design was shaped on the held-out tables' known structure; named deployments carry PatchTST test-split knowledge into the classical comparisons; 3 policies with a test conditional on them; the multiplicity paragraph misstates E4 (a favourable primary rejection exists); training rewards include external test-split metrics although tables.py promises validation only. |

## 2. Findings with evidence

### Check 1. GRPO correctness (FAIL)

What is correct (verified by hand on tiny examples; script verify_rq1/check_objective.py):

* Group advantage (objective.py:77-91). Returns [1, 2, 3, 6]: GRPO [-2, -1, 0, 3]; std_norm divides by the population SD
  sqrt(3.5): [-1.069, -0.535, 0, 1.604]; RLOO equals r_i minus the mean of the others: [-2.667, -1.333, 0, 4]; REINFORCE
  with baseline 2.5: [-1.5, -0.5, 0.5, 3.5]. All match the code. A flat group gives zeros (no division by zero) and is
  dropped by is_flat (train.py:127).
* Clipped surrogate (objective.py:94-114). Ratios [0.7, 0.9, 1.3, 1.25, 0.75] with advantages [-2, -1, 3, 3, 1] and clip
  0.2/0.28: hand weights [0, -0.9, 0, 3.75, 0.75] equal the code and a finite-difference gradient of
  min(rA, clip(r)A). Clip fraction 2/7 and surrogate mean 1.0857 match. At a ratio exactly on a boundary the code gives
  the full weight where the subgradient is half; measure zero, harmless.
* KL (objective.py:117-121). k3 = exp(d) - d - 1 with d = ref - new equals the hand value (0.04264); its sample mean
  over 200,000 draws is 0.02532 against the exact KL(pi||ref) 0.02527. The weight -beta(1 - exp(d)) equals minus beta
  times the finite-difference derivative.
* Step credit (train.py:116-137, rewards.py:148-163). Two searches, gains [0.1, 0.3] and [0.2, 0.0] at the shared empty
  anchor, [0.05, -0.05] and [0.0, 0.2] at distinct anchors, returns 0.9 and 0.7: hand advantages
  [0.075, 0.175, 0.125, 0.075, -0.075, -0.175, -0.15, -0.05] equal the code; the "difference" variant also matches.

What is wrong or missing:

1. The step credit swamps the terminal reward in the main config (script verify_rq1/check_credit.py, 20 surrogate
   tables of 2,048 configs, budgets 25 and 50, 8 searches x 8 proposals, step_weight 0.5 as in rewards.py:48):

   | score | SD of search advantage | SD of 0.5 x step credit, all steps | first step | later steps | ratio |
   |---|---|---|---|---|---|
   | percentile (design's main, G15) | 0.0137 | 0.0477 | 0.1458 | 0.0091 | 3.5 |
   | tail | 0.1282 | 0.0284 | 0.0686 | 0.0185 | 0.2 |

   Under percentile the gradient is dominated by the first step's credit, which (base = the table's mean score,
   rewards.py:115) is each proposal's own percentile minus the pooled mean: an immediate per-proposal reward, the
   reward the scout and E4b_diagnosis identified as teaching a preference rather than a search. G8's "pays for the
   endpoint" does not hold in the main config. The GiGPO anchors also coincide only at the empty start (the 8 searches
   diverge after step 1: on the same 20 tables, 0 of 1,396 later steps shared an anchor), so G9 is "difference" plus
   one pooled first step.
2. Length normalisation is a dead switch. objective.token_scale (objective.py:124-133) is tested but never called;
   train.update_policy (train.py:140-166) ignores AlgoSpec.aggregation, so the G3 ablation (token_mean, seq_mean) changes
   nothing in the prototype.
3. No preset equals the design's main config. AlgoSpec defaults (objective.py:39-52) are kl 0.0 and warmup 0, while
   design.md G11/G12 say KL 0.005 to the SFT start and a 10-update warmup. "An ablation changes exactly one field from
   the main config" cannot be checked in code.
4. KL direction and staleness. Used as a loss term, k3's expected gradient equals the gradient of KL(ref||pi), not
   KL(pi||ref): on a 3-way softmax, E[grad] = [0.100, -0.100, 0.000] equals grad KL(ref||pi) exactly, while grad
   KL(pi||ref) = [0.099, -0.094, -0.005]. In inner epochs after the first, the KL samples come from the old policy with no
   ratio. Small at beta 0.005, but the registration should name the direction.
5. Dynamic sampling drops a table when its 8 terminal returns tie (train.py:127) even though step credit still carries
   signal (a tied group kept without dynamic sampling gives advantages [-0.025, 0.025, ...]).
6. Sampler/trainer mismatch (vLLM versus HF) is handled only by a stop rule (mean gap 0.05); the update uses HF-recomputed
   old log-probabilities as if the HF policy had sampled. An importance correction for the engine gap (a truncated
   sampler-to-trainer ratio) is the usual fix and should be registered or the stop rule tightened.
7. Antithetic twins can be split: the update keeps the first 32 non-flat groups (train.py:189-203) and the sampler
   truncates to n (curriculum.py:188), so a base table and its twin can land on opposite sides of the cut.

### Check 2. Budget fairness against rule 4 (FAIL)

* The accounting itself matches leaguetst/search/replay.py: each distinct config is charged the epochs of its drawn
  seed once (env.py:92-104 against replay.py:176-195), repeats are free (env.py:93-94), early-stopped runs are charged
  epochs_run, and the run stops at the first charge that would pass the budget (env.py:97-99, replay.py:178-179).
* Free information path: Episode.step returns StepOutcome.observed for every proposal (env.py:128), including proposals
  it did not charge. Demonstrated: with commit=2 of 8, 2 configs were charged and 8 values returned; with a 25-epoch
  budget, the value of the config refused for budget was returned. Nothing reads it today (run_search uses only .done),
  but the deployment code (llm3.py) is unwritten. It must not exist on the deployment path.
* Training-only truth (Episode.denoised, difference_rewards calling observe() on uncharged proposals, rewards.py:98-116)
  is fine for training tables, but the same Episode class must not be used for target deployments; the design says the
  targets go through replay.Oracle (design.md:258-262), which is the right rule and should be enforced by a test.
* Epochs and information only the architect gets: Tier C trains PatchTST (the audited recipe) on 15 external datasets
  (design.md:81-88), epochs no baseline gets, and the architect meta-learns from about 900 external tables. A12 lets
  source training go uncharged, but A13 (PLAN.md:174-177) paired that with two controls that use the same source
  information (a portfolio of the source's top configs and TPE warm-started with them). The design drops both. With
  Tier C on the PatchTST grid, a win could be meta-learning from external tables, not the GRPO-trained LLM.
* Prompt-side information: the prompt carries the table's description and field names (prompt.py:54-57). On the named
  target this gives the LLM whatever it learned in pretraining about PatchTST on ETTh1 and ILI, which comes from
  published test-split results (check 7). Random search, TPE, RE and ASHA are label-equivariant and get none of it.

### Check 3. Hold-out guard (FAIL)

Attack script verify_rq1/guard/attack_guard.py, results in verify_rq1/guard/attack_results.json. Held-out hashes were
computed the way design.md:117 asks (value_hashes of the E1 ETTh1 T=336 and ILI T=24 validation tables: 2,368 each).

| Variant (lineage dropped, renamed) | ETTh1 | ILI |
|---|---|---|
| exact values; relabelled; anonymised; 300-config subsample; truncated to 100 configs | refused | refused |
| values x 1.0001; x 2; + 1e-6; rounded to 6 significant digits; log; maximise flip (10 - v + 1e-6, the transform converters.from_records applies, converters.py:50-53) | passes | passes |
| relative noise 1e-6 | refused on 1 coincident config of 2,368 | passes |
| float32 round trip | refused on 25 coincident configs | passes |
| seed means; one seed dropped | refused (its 2,268 one-seed configs are unchanged) | passes |
| seeds re-ordered | refused (2,296) | refused (308 coincidences only) |

Names (dataset field, values changed): refused for ETTh1, etth1_T96, ETTm1, ettm1-15min, ETT-small/ETTh1.csv, ILI,
ILI_T24, flu, influenza, national_illness, national-illness, weighted_ili, ETTh2, ettm2. Passes for ETTh1T336, ETT-h1,
ett_small_h1, ETT_h1, transformer_oil_temperature, ILINet, ilinet_weekly, FluView, fluview, FluNet, nationalillness,
ILITOTAL, covid, covid_deaths, COVID-19, sars_cov_2, respiratory_surveillance. The cause is exact-token matching
(guard.py:46-53) and a short list (guard.py:33-35) without fluview, ilinet, flunet or covid.

Structural gaps:

* The hash rule is off unless the caller passes hashes: train_policy defaults held_out_hashes=() (train.py:172), and
  tests/test_guard.py:49 asserts that a disguised copy passes without them.
* The guard never sees raw series. A Tier C table built from a renamed, channel-permuted, rescaled, offset, subsampled,
  truncated, noised or reversed copy of ETTh1 or ILI has new values (fresh trainings), so it passes both the name and
  hash rules. Nothing in multitable/ checks series content.
* table.description and params (prompt text) are not checked; teachers.scrub covers teacher text only.

A content check would close the raw-series gap. My detector (verify_rq1/fp/fingerprint.py: sliding-window Pearson
against trainval windows) scores the disguised copies as follows (minimum over channels):

| Disguise | ETTh1 windows of 2,016 h | ILI windows of 208 weeks |
|---|---|---|
| renamed, channel-permuted, rescaled x3.7+12, negated, truncated, time-reversed | 1.0000 | 1.0000 (renamed, rescaled, reversed, truncated) |
| 15-minute interpolated (ETTm1-like), via the hourly views | 1.0000 | |
| 10% SD noise | 0.9907 | 0.9939 |
| daily mean (daily windows of 168) | 1.0000 | |
| ETTh1 every 2nd hour (subsampled query set, 168) | 1.0000 | |
| ILI every 2nd week | | 0.59 to 0.89: missed without a subsampled ILI query set |

### Check 4. Data firewall (PASS, with three minor fixes)

(a) Names, headers, content.
* 156 files in raw/ (MANIFEST verification: 156 declared, 156 on disk); no file or zip member name matches
  etth1, ettm1, ili, illness, influenza, flu, covid or national (find, and zipfile listing of all 57 members).
* Headers: only ETTh2/ETTm2 carry ETT's columns (HUFL ... OT, expected); weather, exchange, electricity and traffic carry
  the conventional "OT"; no file has an ILI column (% WEIGHTED ILI, ILITOTAL, NUM. OF PROVIDERS, AGE 0-4).
  Tycho holds 8 diseases (diphtheria, hepatitis A, measles, mumps, pertussis, polio, rubella, smallpox), 1916w01 to
  2011w52, no influenza.
* Content: 5,027 series (with hourly, daily and weekly views) against ETTh1 and ILI trainval windows. Largest |r|:

  | Query windows | max over all external series | where |
  |---|---|---|
  | ETTh1, 2,016 h (long) | 0.892 | ETTm2 OT (sister series) |
  | ETTh1, daily means, 168 d | 0.953 | ETTm2 OT |
  | ILI, 208 weeks (long) | 0.921 | Tycho measles, New Jersey (epidemic seasonality) |
  | ETTh1, 336 h (short) | 0.971 | exchange_rate column 4 (noise floor of short windows) |
  | ILI, 52 weeks (short) | 0.9975 | Jena roof Tlog against ILI "NUM. OF PROVIDERS" (a trend; noise floor) |

  Short windows saturate for any smooth series, so only the long windows separate copies: every external series stays
  at or below 0.921, every disguised copy at or above 0.9907. No near-duplicate. Aligned on dates, ETTh2's OT correlates
  0.80 with ETTh1's OT over 2016-07-01 to 2017-10-23 (other channels at most 0.25), which is why the date cut matters.
(b) Date cut. ETTh2 cut file: 11,520 rows, last 2017-10-23 23:00; ETTm2: 46,080 rows, last 2017-10-23 23:45; no uncut
  file remains. Under 12/4/4 months of 30 days from 2016-07-01, ETTh1's test starts at row 11,520 = 2017-10-24 00:00
  and ends before row 14,400 = 2018-02-21 00:00; data/trainval/ETTh1.csv ends 2017-10-23 23:00. ILI's trainval ends
  2016-10-18; its test is 2016-10-25 to 2020-06-30 (rows 773 to 965 counted weekly from 2002-01-01).
(c) Lookup benchmarks. Task lists read from the files: icml-deepar (electricity, exchange-rate, m4 x6, solar, traffic,
  wiki-rolling), FCNet (naval, parkinsons, protein, slice), XGBoost (10 LIBSVM sets), NAS-Bench-201 (cifar10, cifar100,
  ImageNet16-120), PD1 (cifar10/100, fashion_mnist, imagenet, lm1b, mnist, svhn, translate_wmt, uniref50). Pattern grep
  for etth/ettm/illness/influenza/ilinet/fluview/covid over every lookup file, the streamed LCBench-3seed zip and the
  PD1 jsonl: 0 hits. HPO-B's 191 ids all resolve as OpenML supervised-classification tasks
  (https://openml.org/api/v1/json/task/list/...), on datasets with id at most 40,536. OpenML does host ETTh1
  (data id 46209), ETTm1 (46211) and ILINet (46213), but no task on them and none in HPO-B, so the README's reason
  ("ETT/ILI ... cannot appear") is wrong while its conclusion holds.
(d) Licences, against the sources opened today:
  ETDataset LICENSE is CC BY-ND 4.0 (https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/LICENSE); Jena page says
  "Terms of Use (as per Creative Commons CC-BY-4.0)" (https://www.bgc-jena.mpg.de/wetter/weather_data.html); UCI 321 and
  501 pages say CC BY 4.0 (https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014,
  https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data); Caltrans: "considered in the public
  domain ... However, the California Department of Transportation does make use of copyrighted data"
  (https://dot.ca.gov/conditions-of-use); Zenodo API gives cc-by-4.0 for records 4659727, 4654833, 4656117, 5184708,
  4656144, 12608992 (https://zenodo.org/api/records/<id>); GitHub licence API: geoalgo/A-Quantile-based-Approach...
  Apache-2.0, automl/LCBench Apache-2.0, machinelearningnuremberg/HPO-B MIT, Davidham3/STSGCN Apache-2.0,
  D-X-Y/NAS-Bench-201 MIT, google-research/hyperbo Apache-2.0, laiguokun/multivariate-time-series-data and
  sebastianpinedaar/hpo-data no licence (https://api.github.com/repos/<repo>/license); HF cards: thuml/Time-Series-Library
  cc-by-4.0, Davidham3/pems-stsgcn apache-2.0 (https://huggingface.co/api/datasets/<id>); figshare 11662422 and 12408707
  (LCBench data) state no licence (https://api.figshare.com/v2/articles/<id>); PD1's LICENSE file is CC BY 4.0. The
  README's claims and its "unclear" flags (Exchange, Solar LSTNet copy, HPO-B data, LCBench inferred) match.

Minor firewall findings:
* The UCI Beijing zip holds two undeclared files, data.csv and test.csv: daily stock prices (Date, Open, High, Low,
  Close, Adj Close, Volume) from 2018-07-02 to 2020-06-30, inside ILI's test window, plus a JPG and a nested zip. Not
  influenza data and not used, but they are not in MANIFEST or the README; delete the zip (the 12 CSVs are extracted)
  or record the members.
* HPO-B's firewall reason in MANIFEST.json should be replaced by the id resolution above.
* NAS-Bench-201's export holds only test accuracy, icml-deepar's metrics are GluonTS test-set scores, and FCNet's and
  XGBoost's split is unstated (MANIFEST's own notes). Not this project's test rows, but see check 7.

### Check 5. Cost (FAIL: not feasible within the limits)

Measured inputs: IS1's sacct shows billing=144 per H100 GPU-hour (results/is1/jobs/login-a_24403270.sacct line 2) and
7 per MIG 1g.5gb slice-hour; IS1's 30 version-2 policies at 1.5B ran 52 to 58 steps in 243 to 299 s each, two per H100
(results/is1/search/*/norelabel2_*/training.jsonl), about 2.45 GPU-seconds per 8-completion step with its update;
IS1's ETTh1 picks cost 17.6 SU (jobs 24405709 and 24405710) at about 0.15 to 0.16 SU per training. Coordinator's live
facts: LeagueTST cap 4.0 kSU with 897.7 used (about 3.1 kSU left), msai635-class 20.94 kSU unused for the whole class,
msml612-class 0, zt-msai635 13.9 GB free, zt-msml612 20.8 GB free, LLM env pack deleted.

First-principles estimate per 8B update (verify_rq1/cost/cost_model.py):
* 32 tables x 8 searches x about 8 steps x 8 proposals = 16,384 completions of about 150 tokens = 2.46M decode tokens
  (the surrogate runs average 9.7 steps per search, so 8 is not high).
* KV for Qwen3-8B is 147,456 bytes per token; a search with a 1,800-token mean prompt and 8 completions needs 0.44 GB,
  so a 30 GB pool holds 67 searches (design says about 75; it leaves out the completions' KV).
* Decode is bandwidth-bound: with paged attention reading each sequence's prefix, 55 to 66 ms per step, 8k to 10k
  tokens/s, 4 to 5 minutes; with shared-prefix (cascade) attention 33k to 40k tokens/s, about 1 minute. Prefill 1.6M
  tokens adds about 1 minute. The trie logits processor (unmeasured) multiplies decode time by 1 to 3. Generation:
  2 to 14 minutes (design: 3 to 7).
* Training: 256 packs of 3,100 tokens, 2 inner epochs with recompute, plus old-log-prob and reference passes:
  1.04e17 FLOPs (design 1.3e17), 4.3 to 6.9 minutes at 250 to 400 TFLOP/s (design 6 to 9).
* Per update 8.7 to 23.7 minutes, central 14.2 (design 9 to 16); per policy 22 to 59 H100-h; 3 policies 65 to 178
  H100-h, central 106 (design 70 to 120).
* At IS1's measured HF speed a version-3 update would take about 84 minutes even at 1.5B (2,048 steps x 2.45 s); the
  design's 2.5 to 4 minutes for 1.5B depends entirely on vLLM with a trie processor, which nobody has run here.

Verdicts on each claim, within the live limits:

| Claim | Supported? | SU at 144 per H100-h | Feasible? |
|---|---|---|---|
| 8B main arm 70 to 120 H100-h (3 policies) | plausible as a central estimate; upper end low (my high case 178); unmeasured | 10.1k to 17.3k | No: 3.3 to 5.6 times the 3.1 kSU left; even one 8B policy (23 to 40 H100-h, 3.3k to 5.8k SU) exceeds it. Qwen3-8B's 16.4 GB of weights exceed the 13.9 GB free on zt-msai635; zt-msml612's 20.8 GB cannot hold weights plus a rebuilt LLM/vLLM env |
| core 145 to 260 H100-h | the rows add up, but the G15 score arena (2 x 100 updates at 1.5B, 8 to 13 h), checkpoint evaluations every 25 updates, retries and the IS1 history (H100 jobs at 1.9 times their projection) are missing; 160 to 330 is more defensible | 20.9k to 37.4k | No: 6.7 to 12.1 times the LeagueTST remainder and 1.0 to 1.8 times the whole class's unused 20.94 kSU |
| up to 1.5k SU of picks | yes (0.15 to 0.17 SU per ETTh1 training measured) | 1.0k to 1.5k | Alone yes, but it uses 32 to 48% of the 3.1 kSU and leaves 11 to 15 H100-h for all training |
| 21k to 37k SU conversion | correct at 144 | | design.md:337-339 converts at 90 SU per H100-h (13k to 23k), which understates by 1.6x and must be corrected |
| Tier C 75 to 120 A100-h | overestimated: the coordinator's 0.20 SU per A100 run or 0.17 per MIG run gives about 74 to 92 SU per 460-training table, 1.1k to 1.4k SU for 15 | 3.6k to 5.8k as planned on A100 | No as planned; on MIG about 1.1k to 1.4k, a third to half of what is left |
| lean variant 100 to 170 H100-h | as above | 14.4k to 24.5k | No |

A100 40GB alternative for 8B LoRA GRPO: both engines resident need 32.8 GB for two weight copies, so it fits only with
vLLM sleep mode (offload weights during training): training phase about 21.6 GB (weights, LoRA r32 with AdamW, activation
checkpoints, one recomputed layer); generation phase 16.4 GB of weights plus a 17 GB KV pool (38 searches). About 24 to
42 minutes per update (1.4 to 1.2 TB/s, 110 to 150 TFLOP/s, 1 minute of swapping), 61 to 106 A100-h per policy, 184 to
318 A100-h for 3 policies = 8.8k to 15.3k SU at 48 SU/h: roughly the same SU as H100 (H100 is 3 times the rate and 2 to
3 times faster), 2.5 to 3 times the wall time, and still 2.8 to 4.9 times what is left. MIG slices (5 GB) cannot hold an
8B model. What 3.1 kSU buys: 21.5 H100-h, 65 A100-h or 443 MIG slice-hours; after the core picks, about 12 to 15 H100-h:
at most the 1.5B arm with 1 to 3 policies of about 100 updates, and only if vLLM delivers the design's 2.5 to 4 minutes
per update. zrun ships only committed HEAD plus data/trainval/, so the 4.85 GB external folder also has no sanctioned
route to the cluster.

### Check 6. Toy evidence (FAIL: the numbers reproduce, the reading does not)

* Reproduction: `toy_arena.py 10 40 tail` gives exactly untrained 0.386, TPE 0.442, Thompson 0.419, reader 0.428,
  trained 0.407, shuffled 0.384, fixed-preference 0.359 (design.md:401-404); `toy_seeds.py` gives exactly seeds 0 to 3:
  real 0.69/0.41/0.47/0.50, shuffled -0.07/-0.09/-0.03/0.11 (design.md:404-405); 96 tests pass in 4.3 s.
* New seeds (verify_rq1/runs/): toy_seeds seeds 4 to 11: real 0.64, 0.63, 0.80, 0.47, 0.53, 1.26, 0.70, 0.49; shuffled
  -0.26, 0.10, 0.11, -0.45, 0.15, 0.58, 0.26, -0.14. Real exceeds shuffled in 12 of 12 seeds, but "the shuffled control's
  stays near 0 (-0.09 to 0.11)" is false: it ranges -0.45 to +0.58.
* toy_arena with new training/evaluation seeds (2/207, 3/307, 4/407): trained 0.392, 0.367, 0.407; untrained 0.381,
  0.390, 0.386; shuffled 0.370, 0.401, 0.395. With seed 3 the trained policy is below both the untrained and the
  shuffled policy.
* The arena is unpaired: evaluate() (toy_arena.py:23-30) draws tables and search seeds from the rng that the policy also
  samples from, so after the first table each arm sees different tables. Two copies of the uniform policy (untrained
  and RandomTeacher) differ by -0.012, +0.021 and -0.031 across my reruns, as large as the gaps the design cites.
* Paired re-evaluation (verify_rq1/rl_agent/toy_arena_paired.py: 300 common tables and search seeds, training unchanged,
  training seeds 1 to 4; seed 1 is the design's run):

  | training seed | trained minus untrained [95%] | trained minus shuffled [95%] | TPE minus trained [95%] |
  |---|---|---|---|
  | 1 | +0.011 [-0.014, +0.036] | +0.008 [-0.017, +0.031] | +0.060 [+0.035, +0.084] |
  | 2 | +0.030 [+0.006, +0.054] | +0.031 [+0.004, +0.057] | +0.041 [+0.014, +0.066] |
  | 3 | +0.020 [-0.005, +0.045] | +0.003 [-0.023, +0.028] | +0.050 [+0.024, +0.075] |
  | 4 | +0.036 [+0.011, +0.060] | +0.016 [-0.010, +0.042] | +0.035 [+0.011, +0.059] |

  The hand-set reader (w = 3) beats the untrained policy by +0.052 [+0.035, +0.070].
* Reading. Train and evaluation tables come from the same surrogate prior on the same 1,024-config space with no
  anonymisation or relabelling gap, and the toy policy has evidence-following built in as its only transferable
  parameter. "Real versus shuffled" therefore shows that the whole-search gradient pushes that built-in weight up on
  average (a sign check of the trainer), weakly (1 of 4 paired intervals excludes 0). It does not show that a multi-table
  signal transfers across table families, to PatchTST tables, or to an LLM, and the trained policy stays below TPE.

### Check 7. What would make a win misleading (FAIL)

1. No league. RQ1 (CLAUDE.md) asks about "a GRPO-trained LLM architect with a league"; version 3 has no rivals or league
   anywhere (grep of design.md and multitable/), and A5 (PLAN.md:129-132) drops "competitive" when the league ties
   random rivals. A version-3 win would answer a different question unless RQ1 is amended before registration.
2. The targets are not fresh. Three attempts and the E4b diagnosis studied the ETTh1 and ILI validation tables, and the
   design is built on what they showed: a binary field that dominates one table and flips on the other (surrogate
   concentration 0.5 "so one field sometimes dominates", antithetic twins on the "dominant reversible field"), the
   per-value summary that makes such a field visible, and G15's calibration on ETTh1's rank structure ("random search
   at budget 50 ... picks near rank 36", design.md:158-160). This is design selection on the held-out tables' validation
   structure; "fully held out" overstates it.
3. Pretraining contamination in the classical comparisons. Qwen's (and the Claude teacher's) pretraining may hold
   PatchTST's published ETTh1 and ILI results, which are test-split results (design.md:223-226). L1 (against the
   untrained base) controls for that; C1 to C4 (random, TPE, RE, ASHA) do not, and the anonymised deployments are only
   descriptive (design.md:298-299). Teacher episodes on Tier C or on surrogates over the named PatchTST grid can also
   distil that prior into the student.
4. Three policies. The primary test is a sign-flip over 100 search seeds conditional on 3 trained policies
   (design.md:264-267); it answers "do these 3 policies beat X", and a hierarchical bootstrap over 3 clusters has poor
   coverage. Rule 6's five seeds are met only by search seeds; E4 and E4b trained 10 to 20 policies per arm.
5. Multiplicity paragraph misstates the record. design.md:279-281 says no earlier attempt rejected in the method's
   favour on its primary family. E4's family 1 (transfer, primary under A12) rejected for grpo_league_from_ILI against
   portfolio_from_ILI on ETTh1 at p 1e-5 at both budgets (mean 1.113 against 1.168 MSE at @25, docs/claims/E4.json).
   It survives Bonferroni at 0.0125. The programme summary must carry it, with its weak comparator stated.
6. Training rewards are not all validation values. tables.py:8 says "Only validation values ever enter a table", and
   converters.py:34 defaults the metric label to "validation error", but NAS-Bench-201's export has only test accuracy
   and icml-deepar's CRPS comes from GluonTS test sets. Not this project's test rows, so not a rule 1 breach, but the
   registered statement would be false and the training reward would not mirror the deployment pick (validation) to
   fresh-seed endpoint.
7. Compute. "Equal target epochs, source training not charged; not equal compute" is stated (design.md:258-262), which
   satisfies A6/A11 wording; the missing A13 controls (check 2) are the substantive gap.

## 3. Other findings (not among the seven checks)

* Claude budget guard (budget.py): prices match the claude-api skill reference cached 2026-11-03 (Haiku 5.5
  $0.10/$0.50, Sonnet 5.5 $2/$10 with cache reads at $0.10, Opus 5.5 $4/$20 with cache reads at $0.20; Opus 5.5 always
  thinks). Two gaps: Haiku 5.5 bills $0.50/$2.50 above 100K-token prompts, which the table ignores; check() and record()
  are not atomic, so concurrent teacher calls can each pass the check and overshoot the cap.
* Design table rows for Tier C (5 to 8 A100-hours per table) conflict with the scout's and the coordinator's measured
  MIG and A100 per-run costs (check 5).
* The scout's recommended group size (16) and 300 to 500 updates per policy were cut to 8 and 150 without a stated reason.

## 4. Fixes required before the fourth attempt can be registered

Blocking:

1. Compute (check 5). Either obtain and record an allocation that covers the registered arms (the core needs 20.9k to
   37.4k SU, more than the class's unused 20.94 kSU) or re-scope to what 3.1 kSU buys: no 8B arm; the 1.5B arm only,
   1 to 3 policies, picks on MIG, Tier C on MIG or dropped. Correct design.md:337-339 to 144 SU per H100-h. Before any
   number is registered, a smoke run must measure minutes per update with vLLM and the trie processor, and peak memory;
   resolve storage (16.4 GB of 8B weights against 13.9 GB free) and the route for the external data to the cluster.
2. RQ1 wording (check 7.1). Amend RQ1 by a dated owner decision (drop "with a league", or keep a league arm), before
   registration, and say that version 3 tests a GRPO-trained LLM without a league.
3. Guard (check 3). (a) Make held_out_hashes mandatory and non-empty in train_policy, TableSampler and
   build_sft_dataset, loaded from the committed hash file with its sha256 checked; (b) match denied names as
   substrings of the separator-stripped canonical name and add fluview, ilinet, flunet, covid, covid19, sarscov,
   ilitotal, nationalillness, etth1, ettm1 and "transformer oil"; (c) switch to a provenance allowlist: a training table
   is accepted only if it was built by a registered converter from a MANIFEST file (sha256) or by a seeded generator,
   and hashes are taken on the converter's input records before any transform; (d) add a raw-series content check to
   the Tier C builder (long-window correlation against the ETTh1 and ILI trainval channels, threshold 0.98, with
   hourly, daily, weekly and every-2nd-step views), with the disguised copies above as positive-control tests;
   (e) scan description and params text.
4. Credit balance (check 1.1). Register a step_weight per score that keeps the step credit below the search-level
   advantage (measure both SDs on the training distribution and report them), or make the step credit relative to the
   step's own group only (drop the table-mean base at the empty start); add a test that the main config's gradient is
   not dominated by first-step credit.
5. Code matches the design (check 1.2, 1.3). Apply token_scale in update_policy (or delete G3), add a MAIN preset equal
   to design.md's table (KL 0.005 to the SFT start, 10-update warmup, cosine to 10%, LoRA settings) with a test, and
   name the KL direction (k3 in the loss follows KL(ref||pi)).
6. Free information (check 2). Make Episode.step return values only for charged configs, or remove StepOutcome.observed
   from any deployment path, and add a test that target deployments go through replay.Oracle with commit equal to the
   number of proposals and that only charged lookups enter the history and the prompt.
7. Comparators that use the same external information (check 2, A13). If Tier C is built: a portfolio of the
   Tier C tables' best configs and TPE warm-started with it, in the C sequence or as a registered secondary family. If
   Tier C is not built, say so and keep A13's reason in the registration.
8. Contamination (check 7.3). Make the order-preserving anonymised deployment (names x1..x8, codes kept in order) the
   primary deployment for the C sequence, or co-primary with the named one with both required for a win; run teacher
   episodes only on anonymised tables.
9. Policies (check 7.4). Train at least 5 policies per registered arm (rule 6 read on training seeds), state the claim
   as conditional on the trained policies, and require that the hierarchical interval over policies also excludes 0
   for a win.
10. Record (check 7.5, 7.6). Correct design.md:279-281 to carry E4's favourable family-1 rejection against
    portfolio_from_ILI; label every training table's metric (validation, test, CV or unstated) in the manifest and
    either drop test-only tables (NAS-Bench-201 export, icml-deepar) or correct tables.py:8 and the registration text.
11. Toy evidence (check 6). Fix the arena to evaluate all arms on the same tables and seeds, report several training
    seeds with paired intervals, and replace "stays near 0" and any "transfer" reading with "a sign check of the
    whole-search gradient on in-distribution surrogates; TPE beats the trained toy policy".

Non-blocking:

12. State in the registration that ETTh1 and ILI shaped the design (check 7.2); if budget allows, designate one or two
    Tier C datasets as fresh secondary targets before any table on them is built or inspected.
13. Register an importance correction or a tighter limit for the vLLM/HF gap; keep antithetic pairs together when
    groups are dropped or truncated; let dynamic sampling keep tied groups that carry step credit.
14. Firewall housekeeping: delete or document the Beijing zip's stray data.csv/test.csv (stock prices, 2018-07-02 to
    2020-06-30), and replace HPO-B's firewall reason with the task-id resolution.
15. budget.py: lock around check and record, and add Haiku 5.5's above-100K tier.

## 5. Files

Under /private/tmp/claude-501/s/446197880188/scratchpad/verify_rq1/:
* check_objective.py, check_credit.py: hand checks of the objective and the credit balance.
* guard/attack_guard.py, guard/attack_results.json: guard attacks.
* fp/fingerprint.py, fp/summarize.py, fp/out_a.json to out_f.json, fp/log_*.txt: content fingerprint and controls.
* lookup/hpob_ids.json, lookup/hpob_tasks_resolved.json: HPO-B id resolution.
* cost/cost_model.py: cost arithmetic.
* rl_agent/toy_arena_seeded.py, rl_agent/toy_arena_paired.py, rl_agent/toy_seeds_more.py and runs/*.out, runs/*.json:
  toy reruns.
