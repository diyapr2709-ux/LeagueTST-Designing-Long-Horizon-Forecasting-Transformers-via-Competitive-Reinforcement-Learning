PASS WITH FIXES

# RQ2-LCB (A41) code verifier report, 8 Dec 2026

Code checked: branch worktree-agent-af74e49657eb0ca39 at 09c037a9 (leaguetst/lcbench/, scripts/rq2lcb_align.py,
scripts/rq2lcb_convert.py, scripts/rq2lcb.py, the scripts/report.py diff against 78ebde3e, tests/test_rq2lcb.py),
against A41 in docs/PLAN.md (with E3 to E6 applied), the owner decisions of 8 Dec on rules 1, 5 and 6,
configs/rq2lcb.json and docs/verdicts/RQ3X_RQ2LCB.md.

What I read from the LCBench files: structure only. That means key names, types and list lengths of the first config
object of data_2k_lw.json and of bench_full.json (streamed from the zip), plus the budget and seed key sets of the first
40 3seed configs. I read no metric value and no epoch value. I ran none of rq2lcb_align.py, rq2lcb_convert.py or
rq2lcb.py on real files. I used no GPU and no network, and committed nothing.

My scratch work is in /private/tmp/claude-501/s/446197880188/scratchpad/verify_rq2lcb/:
* indep.py: my own implementations; it imports none of the developer's functions and uses replay.Oracle only for
  accounting;
* compare.py, compare_table.py, fuzz_stream.py, check_report.py, debug_re.py and debug_re2.py: the comparisons;
* compare_report.json: the comparison results.

Verdict in one line: the statistics, draws, snap, TPE, referee, label and report gating match my independent code
exactly. RE does not match its own text: it draws the new value before the coordinate. Four readings or output choices
need a dated note before any value, and a few small guards are needed. None of this needs a new design.

## Required before merge and run

R1 (code bug). leaguetst/lcbench/search.py:48 reads
`point[int(rng.integers(len(point)))] = rng.random()`.
Python evaluates the right-hand side first, so the code draws the new value before the coordinate. The module
docstring (search.py:13), the test's own reference (tests/test_rq2lcb.py:466-467) and A41's wording ("one coordinate,
chosen uniformly, redrawn uniformly in [0, 1]") all put the coordinate first. Because PCG64 caches half a 64-bit word
for 32-bit draws, the two orders agree on some seeds and not on others:
* on the developer's own synth_space fixture, seeds 2, 4, 6 and 8 differ from the test's reference;
* the test passes only because it is parametrised on seeds 0 and 3;
* on my fixture, 4 of 10 seeds diverge at lookup 20 or 22;
* with the value drawn first, my RE matches the developer's on 10 of 10 seeds.

An independent verifier following A41's text would get different RE sets and fail the within-1e-9 re-score gate. Fix:

```python
            j = int(rng.integers(len(point)))  # the coordinate first, then its new value (A41's order)
            point[j] = rng.random()
```

Then parametrise test_re_matches_a_written_out_reference_and_spends_exactly_the_budget (tests/test_rq2lcb.py:479)
over seeds 0 to 9.

R2 (dated note: readings that hold together). scripts/rq2lcb.py:298-322 and scripts/report.py:1101-1127 print every
bullet whose condition holds. A41's "May write" allows "The reading sentence that the rule above selects" (singular),
and the bullets are not mutually exclusive. Combinations that can hold together:
* plain drop with matched non-inferiority, plus matched drop;
* no plain rejection, plus matched drop;
* no plain rejection, plus matched rejection with search higher;
* matched drop, plus plain rejection with search higher.

On a synthetic summary (matched difference about -0.006, tight) the section printed both "consistent with range
restriction ... non-inferior at E5's margin 0.05" and "the referee ranks search-chosen configs worse than random
configs of the same label range" for the same method. A dated note must fix the rule before any value: either every
holding sentence in registration order (the code as is), or a stated precedence. The code then follows the note.

R3 (dated note: the narrowness word). scripts/rq2lcb.py:276-280 chooses "narrower than" when the median over tasks of
search label SD divided by plain label SD is below 1. A41 gives no rule for this word. A point estimate choosing the
word is the pattern the critic objected to in 2.1 item 2. The note must fix the rule: this one, or another such as
"narrower than" only when the ratio is below 1 on a stated share of tasks.

R4 (dated note: the label in the aligned branch). leaguetst/lcbench/table.py:85 gives an id the three-seed mean only
when its 3seed budget-50 config block equals lw's. Ids whose block differs (at most 1% per task in this branch) get no
label and so are not eligible. A41's text gives the mean to every id with three finite seeds. The choice is
defensible, since the 3seed run of a different config is not this config's value. But it changes the eligible set and
therefore the default_rng(150) draw, so it must be written down before any value.

R5 (licence clause). scripts/rq2lcb.py:150 writes each run's "set_ids" (about 100 config ids per run, 20 runs, 35
tasks) to results/rq2lcb/per_task.json. A41 (Stated now) says "committed outputs hold per-set metrics only". Either
replace the field with a digest, `"set_ids_sha256": draws_digest([proposed])`, which is enough for the verifier, or
record a dated note that config ids (indices, not LCBench values) may be committed.

R6 (one run at a clean commit). checked_git_hash records "-dirty" but does not refuse. Callers:
* scripts/rq2lcb.py:374;
* scripts/rq2lcb_convert.py:136;
* scripts/rq2lcb_align.py:69.

A41's Gates require "one run at a clean commit". In each script, add
`if git_hash.endswith("-dirty"): raise StopRun("uncommitted changes in " + ", ".join(DIRTY_PATHS))` before any input
is opened.

R7 (non-positive cross-entropy; dated note plus a guard). The stops at referee.py:67-68 and 89-90 (a non-positive
validation cross-entropy at epochs 1 to k, or a non-positive epoch-50 value of a training config) and the
constant-coordinate stop at table.py:134-137 are consistent with E2's recipe, which is undefined there. They are not
in A41's Refusals, so they need a line in the dated note.

TPE is not guarded at all. search.py:75 takes math.log(value) of the epoch-50 value of any eligible config, and
eligibility (finite only) does not exclude 0. A zero would raise an unregistered ValueError mid-run. Add a per-task
check in analyse_task, before the referee is fitted, that every eligible id's epoch-50 value and epochs-1-to-3 values
are above 0. If any is not, raise StopRun with the task and count. Nothing is written either way.

R8 (prior exposure, at run time). rq2lcb.py takes `--prior-exposure seen|not_seen` (rq2lcb.py:362) from the
operator. docs/ISSUES.md (2026-12-08 entry) records that LCBench validation values were displayed before A41: APSFailure
config 0's final validation cross-entropy and log entries, and the guard's value statistics for three tasks. A41's
condition is therefore met, and the run must use `--prior-exposure seen`, unless the committer records otherwise in
docs/STATE.md first. Better: read the value from a committed file rather than a free flag.

## Item 1: A41 clauses and config keys mapped to code

| A41 clause or config key | Code | Status |
|---|---|---|
| Inputs, SHA-256 against the MANIFEST and the config; 3seed streamed from the zip, never extracted | schema.py:61-90; stream.py:181-188 | yes (the MANIFEST entries match the config; checked on structure) |
| 35 tasks in MANIFEST order | schema.py:93-100 | yes |
| Test-field drop (case-insensitive, at parse time) | stream.py:29-43, 161 | yes (Item 3) |
| Metric; final value = epoch 50 | table.py:36-39; parse.py:111-115 | yes |
| Ascending integer id order everywhere | schema.py:111-115; rq2lcb_convert.py:60-66; table.py:56-59 | yes |
| Alignment: 7 hyperparameters within 1e-12 relative; share over lw ids; epoch 1 and 50 indices; stop and write nothing | align.py:23-67; schema.py:138-140; parse.py:45-64; rq2lcb_align.py:40-60 | yes; parse.py:45-64 is stricter (see note A) |
| Keys pinned by unique suffix (critic R.6 recommendation) | schema.py:103-108; parse.py:39-42, 94-99, 158-159 | yes; extra relative to A41's text, as the critic recommended |
| Branch rule and label | align.py:54-64; table.py:71-87 | yes, except R4 |
| Eligibility; refusal below 1,000 | table.py:98-101; rq2lcb.py:184-187 | yes |
| default_rng(150) permutation; 150 for k, 300 for training; pool | referee.py:41-44, 81-88 | yes (matches mine exactly) |
| k rule (round 6, ties to the smaller k) | referee.py:51-54 | yes; same rule as fidelity.py:81 |
| GBR(100, 3, 0); features; target; config-only model; parameter-count sign | referee.py:57-108 | yes (predictions equal mine exactly) |
| Unit cube from all of the task's configs; log for 3 coordinates | table.py:125-138, 174-178 | yes (4.4e-16 against my base-10 cube) |
| Snap: nearest unseen eligible config, Euclidean, ties to the smaller id | table.py:154-163 | yes (0 mismatches in 3,000 tie-heavy cases) |
| RE (20, 5), initial population from the run's generator, snapped population | search.py:36-54 | R1 (draw order) |
| TPE, multivariate, 10 start-up trials, sampler seed, FAIL tell, completed trial with cube coordinates and log value | search.py:57-85 | yes (3 of 3 seeds identical to mine) |
| Seeding as replay.run_method; 100 lookups, 50 epochs each, charged once; noise 0 | search.py:99-107 (replay.run_method) | yes (every run spends 5,000 epochs on 100 distinct configs) |
| Set = looked-up configs minus the 300; runs below 5 skipped before the draw | rq2lcb.py:142-145 | yes |
| 200 matched (E5's matched_set, one group) then 200 plain; default_rng(0) per task; RE seeds 0-9 then TPE seeds 0-9 | rq2lcb.py:97-112, 136-157, 194-197 | yes (all 38 draw digests equal mine) |
| tau_true, tau_final, top-2 regret over s_t, R, excess, label SD, near-tie share, separated tau, three baselines, referee minus epoch-k | rq2lcb.py:114-129; table.py:90-95 | yes (largest difference 2.7e-15) |
| Per-task means; diff = search minus the mean of the draws | rq2lcb.py:160-174 | yes |
| Missing value below 5 scored runs, counted | rq2lcb.py:208-212, 404-405 | yes (uses search.min_set_size; note B) |
| T1-T4: exact Wilcoxon (zeros dropped and counted), Holm 0.05, HL with its 95% interval, task bootstrap (4,000, seed 0) used by no reading | stats.py:53-133; rq2lcb.py:237-250 | yes (all differences 0) |
| Non-inferiority: HL at 0.975, lower end above -0.05 | rq2lcb.py:251-256; stats.py:136-137 | yes (E3 to E6 applied) |
| Descriptive rows; spread | rq2lcb.py:257-280 | yes, except R3 |
| Readings: RE reads T3 and T1, TPE reads T4 and T2 | rq2lcb.py:298-322 | yes, except R2 |
| Power arithmetic | stats.py:140-145; rq2lcb.py:285-287 | yes (0.48 and 0.58 at n = 35) |
| Coincidence share within 1e-9, reported only | table.py:104-122; rq2lcb.py:202 | yes (absolute tolerance) |
| Outputs written once, together, with git hash, inputs, k per task and refusals | rq2lcb.py:369-433 | yes, except R5 and R6 |
| Converter: derived npz plus MANIFEST outside the repository, no test field, runs once | rq2lcb_convert.py:80-129 | yes |
| Report section after E5; sentences only with both markers | report.py:1040-1201, 1394 | yes (Item 4) |

Config keys are read from configs/rq2lcb.json, except these, which are hard-coded to equal values:
* inputs.lw.curve_points (52; never checked; the structure read shows 52-point lw curves);
* alignment.epochs_to_identify (search.py and parse.py use 1 and LAST_EPOCH = 50);
* search.methods and statistics.holm_family and readings (rq2lcb.py:71, 237-238, 301);
* search.epochs_per_lookup (search.py:33) and search.noise_sd (search.py:102);
* comparison_sets.generator (rq2lcb.py:139).

None of these differs from the config. "layout" is an expectation, checked by parse.py.

### The developer's seven choices

1. Align before convert: consistent with A41. It is the order of "Committed before the first value" items 2 and 3,
   followed by "Then the conversion once". The converter re-derives alignment and stops on any difference
   (rq2lcb_convert.py:94-101).
2. Aligned branch with a mismatched config block (label withheld, id not eligible): needs a dated note (R4).
3. Hodges-Lehmann keeps zero differences: consistent. A41 drops zeros for the test only, and HL is defined on all n
   differences. Optional: say so in the section text.
4. Every holding reading printed: needs a dated note (R2).
5. "Narrower than" when the median ratio is below 1: needs a dated note (R3).
6. 1e-9 absolute coincidence tolerance: consistent. The share is reported only and selects nothing; cross-entropy
   values are of order 0.01 to 10.
7. Stops on non-positive cross-entropy or a constant cube coordinate: consistent in kind, since the registered
   formulas are undefined there and a stop writes nothing. It needs a dated note, and TPE needs the guard (R7).

### What the code does that A41 does not say (for the same dated note; none blocking on its own)

* (A) parse.py:45-64 requires each of epochs 1 to 50 exactly once, at consecutive indices. A41 requires only epoch 1
  and epoch 50 to be identified. Stricter, so it can only stop.
* schema.py:118-126 reads JSON true as 1 for a hyperparameter.
* referee.py:70 floors training cross-entropy at 1e-12 before the log, as replay._features does.
* stats.py:113-121 and rq2lcb.py:216-221: a test without data enters Holm with p = 1, and a test's direction is the
  sign of the HL estimate (with T+ against its null mean when the estimate is 0). This agrees with the Wilcoxon
  direction.
* rq2lcb.py:285: the power sentence uses the number of scored tasks rather than a fixed 35.
* report.py:1085: the plain fields add "; n tasks" when that count differs from the matched test's.
* alignment.json records structure extras: id range, seed keys, ids without budget 50, curve lengths.

### Non-blocking recommendations

* (B) rq2lcb.py:208 uses search.min_set_size for "five scored runs". Same number, different meaning: add
  refusals.min_scored_runs or a comment.
* rq2lcb.py:232 drops tasks whose tau_true difference is not finite without counting them. Count and print them as
  missing values.
* rq2lcb.py:394: with --workers above 1, a StopRun in one task waits for every submitted task. Use
  `pool.shutdown(cancel_futures=True)` on error.
* Record numpy, scipy, scikit-learn and optuna versions in the output head; TPE sets and GBR fits depend on them. Here
  they are 2.5.4, 1.18.1, 1.9.1 and 5.1.0.
* rq2lcb_convert.py:44-55: also check that alignment.json's config SHA-256 equals the current config's.

## Item 2: independent re-implementation, maximum differences

| Quantity | Fixtures | Maximum difference against the developer |
|---|---|---|
| Exact Wilcoxon p, T+, zero count | 72 vectors: n from 1 to 35, rounded ties, zeros, all-zero (n = 7 and 35), empty, constant, symmetric | 0; also 0 against brute-force enumeration (n up to 14) and against scipy's exact test (no ties) |
| HL estimate and interval at 95% and 97.5% | the same 72 | 0; critical index equals brute-force enumeration for n = 1 to 15 at both levels |
| Holm, adjusted p and reject flag | 500 random families of 4 (including p = 1 and boundary values) | 0; flags identical |
| Matched and plain draws in E5's stream order | 20 runs (RE 0-9, TPE 0-9) on a 550-id pool with tied labels; one run short after removing training ids | SHA-256 of all 19 x 2 x 200 sets identical; the short run is skipped before drawing in both |
| Set metrics (tau_true, tau_final, top-2 regret, R by enumeration over pairs, excess, spread, baselines) | the same sets | 2.7e-15 |
| Cube and snap | 300 configs; 400 points on a quarter grid with exact ties; 3,000 queries with random seen sets | cube 4.4e-16; snap 0 mismatches |
| RE through replay.Oracle | 400 configs, seeds 0-9 | 4 of 10 sequences differ (R1); 10 of 10 identical with the developer's draw order; accounting exact in all runs |
| TPE through replay.Oracle | the same space, seeds 0-2 | 0 (identical 100-lookup sequences) |
| Space smaller than the budget | 60 configs | RE and TPE each look up all 60 once, then stop |
| Per-task values and summary (T1-T4, Holm, NI at 97.5%) | 35 tasks: 1 refused; 2 with 4 scored TPE runs (missing); 2 with all-zero differences | 0; n_tasks 34, 32, 34, 32 and 2 zeros each in both |
| Label (both branches), eligibility, s_t, coincidence share; referee draw, k, sign, pool, predictions, config-only model, epoch-k | a synthetic 1,300-id task with non-finite curves, missing seeds, mismatched blocks and 40 exact coincidences | s_t 3.5e-18; all others 0 or identical |

## Item 3: the test-field drop and file reads

* stream.decoder installs object_pairs_hook=drop_test_pairs (stream.py:34-43). json calls the hook for every object
  at every depth, including objects inside lists, as the object is built. So no returned object, array, feature or
  output holds a test key. Task and config keys at the two outer levels are checked too (stream.py:161).
* A test value is decoded inside the parser and discarded before the object exists. Any JSON parser must do this, and
  it meets A41's "dropped at parse time".
* Fuzz test: 300 random documents with "test" keys in any case at depths 1 to 5, outer-level test keys, escaped and
  non-ASCII keys, and chunk sizes from 1 character to 1 MiB, giving 1,800 parses. Every result equals json.loads
  followed by a recursive drop, with no test key anywhere.
* Real files (structure only). Every test field contains "test" and is dropped:
  * lw log: Train/test_result, Train/test_cross_entropy, Train/test_balanced_accuracy;
  * lw results: final_test_cross_entropy, final_test_accuracy, final_test_balanced_accuracy, test_split;
  * 3seed per-seed results: the same four.

  No test metric sits under a key without "test". The pinned keys will be Train/val_cross_entropy,
  Train/train_cross_entropy and epoch (lw log), model_parameters (lw results) and final_val_cross_entropy (3seed),
  each a unique suffix. The 3seed ids are not in ascending order in the file and some configs lack a seed; the code
  sorts the ids and reads a missing seed as nan.
* The derived arrays are checked again for test names and shapes before use (table.py:42-59; rq2lcb.py:350-351;
  rq2lcb_convert.py:110-114).
* File reads: configs/rq2lcb.json, the external MANIFEST.json, the two raw inputs, results/rq2lcb/alignment.json, and
  the derived MANIFEST and npz files.
* Nothing reads logs/lookup/*.stats.json, data/, results/final/, results/revalidation/ or the ledger. The imported
  e5_readability, e5_referee, e5_epochk, fidelity, leaguetst.ledger and replay read no file at import.

## Item 4: scripts/report.py

* Gating: I rendered rq2lcb_section from synthetic summaries in four scenarios: drop on both comparisons, plain drop
  with non-inferiority, no difference, and search higher.
  * Registered sentences print only when both RQ2LCB/rq2lcb_verified and RQ2LCB/critic_accept exist.
  * None print with no marker, with the verifier's marker only, with the critic's marker only, or with
    RQ23/critic_accept present.
  * With prior_exposure "seen", every sentence carries the caveat.
  * Every sentence ends with A41's closing line.
* Unchanged behaviour: sentences_released and withheld_note gained a `critic` parameter defaulting to CRITIC_MARKER
  (report.py:427-436). The three existing callers (report.py:195, 508, 544) pass two arguments, so their result and the
  withheld text are byte-identical to before. rq2lcb_section returns [] when summary.json is absent, so main's output
  is unchanged until the run.
* Never-write list: I scanned the full rendered section in all four scenarios for "significant", "skill", "robust",
  "generalis/z", "equivalent", "no drop", "lose as much", "same as on ETTh1", "explains E5", "confirms E5", "balanced",
  "PatchTST", "ILI", "LLM", "answers RQ2" and "test".
  * The only hit is the table column header "test" (a statistical test). No LCBench test value can print, because
    none is read.
  * Bootstrap intervals appear only in the table marked "used by no reading", and descriptive rows carry no p.
  * "E5's ETTh1 pattern was not reproduced here" is A41's own registered reading text.
  * Before the markers exist, the tables (HL, p, Holm, "rejects at 0.05", NI yes/no) print without sentences, as the
    existing E5 and E8 sections do.

## Item 5: tests

* tests/test_rq2lcb.py: 71 passed (exit 0).
* With the ten existing test files that import report.py (test_ablations, test_e4b_analysis, test_e5_epochk,
  test_fresh_claims, test_report_test_section, test_anova_halves, test_split_half, test_e5_readability,
  test_selection_optimism, test_tost): 259 passed, 8 skipped, 0 failed.
* The test for R1 passes only by the choice of seeds (Item 1, R1).

The tracked files in the worktree are unchanged. Some git-ignored __pycache__ files under leaguetst/ were refreshed by
my scratch imports.

---

Confirmation: PASS

# Confirmation of the fixes at 5b32a05b (9 Dec 2026)

Checked: `git diff 09c037a9..5b32a05b` (leaguetst/lcbench/schema.py, search.py, table.py; scripts/rq2lcb.py,
rq2lcb_align.py, rq2lcb_convert.py, report.py; configs/rq2lcb_exposure.json; tests/test_rq2lcb.py), against R1 to R8
above and the developer's dated-note draft (/Users/diyap/leaguetst_sessions/work/rq2lcb_dated_note_draft.md). No LCBench
file was opened. All checks ran in the scratchpad: compare2.py, check_stops.py and check_report2.py in
/private/tmp/claude-501/s/446197880188/scratchpad/verify_rq2lcb/.

* R1: confirmed. search.py:48-49 now draws the coordinate first, then its value. Against my own A41-order RE, 10 of 10
  seeds give identical 100-lookup sequences (4 of 10 differed before). Accounting is exact: 5,000 epochs on 100
  distinct configs per run. TPE still matches on 3 of 3 seeds. The reference test now runs seeds 0 to 9.
* R2: confirmed. select_reading (rq2lcb.py) chooses one reading in the stated order. The `assert choice in holding`
  cannot fail: each branch's choice is a bullet whose condition holds. report.py prints only `selected`, and
  summary.json keeps `holding`.
  * On synthetic summaries, a matched drop that is also non-inferior selects matched_drop, so the earlier
    contradictory pair no longer prints.
  * The sentence wording is superseded by the critic's D1, confirmed separately below.
* R3: confirmed as a rule. spread_reading takes the 95% Hodges-Lehmann interval of the per-task log label-SD ratio:
  over 200 random fixtures it differs from my own by 0, and the word agrees in every case. The median is printed and
  chooses nothing. The three-way word and the reading texts are superseded by the critic's D2, confirmed separately
  below.
* R4: no code change was needed. The behaviour is recorded in the note draft, and the critic accepted it (N.3).
* R5: confirmed. per_task.json holds `set_ids_sha256` (the SHA-256 of the sorted ids, built as the draws' digests are),
  and no config id is written. My recomputed digests equal the developer's for all 19 scored runs. The draw digests and
  set metrics (largest difference 2.7e-15) are unchanged.
* R6: confirmed, and it cannot be skipped from a checkout.
  * require_clean (schema.py) is the first statement of rq2lcb_align.run and rq2lcb_convert.run. In rq2lcb.main it
    follows directly after checked_git_hash, before the exposure record, the MANIFEST or any input is read.
  * With a "-dirty" hash, all three stopped with StopRun before my input-opening sentinels were reached. A clean hash
    went on to the input step.
  * LEAGUETST_GIT_HASH cannot hide a dirty tree inside a checkout: checked_git_hash then still returns HEAD plus
    "-dirty". Only a copy without .git (the existing cluster mechanism) skips the dirty test.
  * rq2lcb.py's DIRTY_PATHS now include configs/rq2lcb_exposure.json and results/rq2lcb/alignment.json, so both must
    be committed before the run.
* R7: confirmed. table.preflight is called unconditionally in analyse_task, after the 1,000-id refusal and before
  seed_sd, the referee fit and any search. I made referee_mod.build, run_search and seed_sd raise if called; then:
  * a zero epoch-50 value stopped before any of them;
  * a negative epoch-3 value stopped before any of them;
  * a constant momentum coordinate stopped before any of them;
  * a zero at epoch 4 did not stop (it is outside k = 1 to 3, as the note says);
  * a zero training value did not stop (it is floored, as in replay).

  StopRun survives pickling with its reason, and with --workers above 1 the pool cancels pending tasks. Nothing is
  written in any stop.

  The check is per task. With one worker, a stop on a later task comes after earlier tasks' searches, but no value is
  printed or written. A global preflight pass before the first task would save compute; it is optional.
* R8: confirmed. The --prior-exposure flag is gone. read_exposure reads configs/rq2lcb_exposure.json ("seen", source
  docs/ISSUES.md 2026-12-08), refuses any other value or an empty source, and records the file's digest. With "seen",
  every rendered sentence carries the caveat.
* Recommendations taken:
  * non-finite task differences are counted per test (`non_finite_tasks`);
  * package versions are recorded in both outputs;
  * convert checks alignment.json's config SHA-256;
  * the five-run rule is commented.
* Tests: tests/test_rq2lcb.py with the ten existing report test files gave 282 passed, 8 skipped, 0 failed (exit 0).
  The skips are ConfigSpace and smac imports, and four real-ledger tests.

This confirmation covers the code at 5b32a05b. The registered sentence texts must then follow the critic's D1 and D2
(A41 note 1). A41 note 1 must be committed to docs/PLAN.md before any LCBench file is opened, and the next commit's
changed lines are confirmed below.

---

Confirmation: PASS

# Confirmation of 426b6b9f against A41 note 1 with the critic's D1 and D2 (9 Dec 2026)

Checked: `git diff 5b32a05b..426b6b9f`:
* scripts/report.py rq2lcb_sentences and the section text;
* scripts/rq2lcb.py spread_reading, reading and analyse_task;
* configs/rq2lcb.json;
* tests.

I checked these against D1 and D2 (/Users/diyap/leaguetst_sessions/work/critic_registrations_RQ3X_RQ2LCB.md, N.6)
and the updated note draft (/Users/diyap/leaguetst_sessions/work/rq2lcb_dated_note_draft.md). No LCBench file was
opened.

Method: check_d1d2.py (scratchpad folder above) builds summaries through the developer's summarise for 9 scenarios,
each under both exposure values and for both methods (36 checks). It then compares every reading sentence and every
narrowness sentence character for character with D1 and D2's texts. I write the expected strings myself and compute
the narrowness word with my own Hodges-Lehmann code on the per-task log ratios. The 9 scenarios:
* matched drop with non-inferiority and the epoch-k clause;
* matched drop without non-inferiority;
* matched higher;
* plain higher;
* plain drop with non-inferiority, once for each of the three narrowness words;
* plain drop, unresolved;
* no plain rejection.

Result: 0 mismatches.
* D1, within-margin clause: when the selected matched-drop reading is also non-inferior, the sentence adds "; the drop
  lies within E5's margin 0.05 (non-inferiority shown, Hodges-Lehmann [d], 97.5% interval [lo, hi])" after "of the same
  label range". The epoch-k clause follows it. Without non-inferiority there is no clause.
* D1, search-higher text: "the referee's tau on search-chosen sets was higher than on [quality-matched | plain] random
  sets (Hodges-Lehmann [d], 95% interval [lo, hi], Holm-adjusted [h])". This is exact for both comparisons.
* D2, the word: spread_reading gives "narrower than" when the uncorrected 95% Hodges-Lehmann interval of the per-task
  log label-SD ratio lies below 0, "wider than" when it lies above 0, and otherwise "not shown to be narrower than". It
  agreed with my computation in every case, and the median chooses nothing. The second "May write" sentence matches
  D2, including "(95% interval of the ratio [lo, hi])".
* D2, the reading: "consistent with range restriction" appears only with "narrower than". With "wider than" or "not
  shown to be narrower than", the plain-drop-with-non-inferiority reading prints D2's alternative sentence word for
  word, ending "so a narrower label SD is not shown to explain the drop". The section text says "uncorrected and
  descriptive (no p, no Holm)".
* Exactly one reading sentence prints per method. With exposure "seen", every sentence carries the caveat, and every
  sentence ends with A41's closing line.
* configs/rq2lcb.json: the only change is the added refusals.min_scored_runs: 5, which the note records. analyse_task
  uses it for missing method values, and search.min_set_size keeps its own meaning (the five-config set minimum).
* Tests: tests/test_rq2lcb.py with the ten existing report test files gave 290 passed, 8 skipped, 0 failed (exit 0).
  They now cover each D1 and D2 case.

Conditions before any LCBench file is opened (unchanged from A41 and the critic's N.0):
* A41 note 1, with D1 and D2 word for word, must be committed to docs/PLAN.md. It is in neither main's checkout nor
  this branch's at the time of writing.
* configs/rq2lcb.json is final before rq2lcb_align.py runs, because the converter checks alignment.json's config digest
  against the current one.
