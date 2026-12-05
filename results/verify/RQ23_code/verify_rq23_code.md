# Verifier review: code for A24 addendum 4, A37, A38 and A39 (uncommitted, on top of f8dba46f)

Verifier: independent agent, 5 Dec 2026. The repo was not edited, staged or committed. None of the four analyses was run on
real ledger or result files, and no value they would compute from real data was printed. The only reads of real files were
structural checks (key names, row counts, seed sets, booleans) listed in section 6.

## Verdicts

- A24 addendum 4 (scripts/e5_readability.py and its report.py sections): **PASS WITH FIXES**. The statistics, replay and refusal match the registration exactly. Two report.py defects: a caption clause that becomes false when every replay is refused, and a verifier marker that a FAIL would also satisfy.
- A37 (scripts/anova.py --instance-norm and its report.py section): **PASS WITH FIXES**. The computation is exact. The half output records no git hash (CLAUDE.md rule 7), and the registered byte-for-byte test on the committed files is opt-in and has not run.
- A38 (scripts/split_half.py, the anova_blockboot.py refactor and its report.py section): **PASS**. Optional recommendations only.
- A39 (scripts/selection_optimism.py and its report.py section): **PASS**. Minor notes only.

## 1. Clause-by-clause mapping and deviations

### A24 addendum 4 (PLAN.md, commit 9bb611f2)

| Clause | Code | Status |
|---|---|---|
| Four E5 files are the inputs; e4 replays `<setting>.json` over results/search, e4b replays `<setting>_e4b.json` over results/e4b/search only | e5_readability.py:89-102, 295 (calls e5_referee.run_files unchanged, only_extra for e4b) | matches |
| Same referee (E2 model, same 300 training configs, same k), pool, matching groups | e5_readability.py:292 (e5_epochk.fit_referee, unchanged and committed), 164-185 (matcher is a copy of e5_referee.py:113-129 with the generator passed in) | matches |
| Same 200 matched and 200 plain draws per run, same generator stream | :196 default_rng(0); :207-208 consume matched then plain in E5's order; metrics consume no draws | matches (my own replay agrees, section 3) |
| e5_referee.py unchanged | not in `git diff f8dba46f` | matches |
| Refuse unless every recorded per-run tau_true, tau_final and top2_regret_sd (proposals, matched, plain) reproduces within 1e-12 | :81 TOLERANCE, :231-251 check, :314-315 | matches |
| Extra refusal conditions: recorded k, seed_sd and interval_level must match, and so must the recorded sources list when present | :306-313 | stricter than the text. Consistent with "no tolerance is relaxed". Fine. |
| A refused file is named in the output and left out; no tolerance relaxed | :317-325 (written with reproduced=false and methods={}), :337-342, :380 (exit 1); no CLI flag can change the tolerance | matches |
| Only the methods the recorded file lists are reported | :300 listed = recorded methods; :200-202 runs of other methods are skipped before they touch the generator | matches |
| (1) R = sum over i (n-i)(v(i)-v(1)) / (C(n,2) s), exact, with s = the file's seed_sd; excess = top-2 regret minus R | :105-116, :153-155, :294 | matches. top2 uses the rebuilt sd and R uses the recorded s; the two are required to agree within 1e-12 (:308), so the excess is consistent. |
| (2) E4b only: SD (ddof 1); share of pairs with abs(dv) < s; tau over pairs with abs(dv) >= s as (C - D) / pairs | :119-135, :156-158, :301 | matches. A pair the prediction ties counts in the denominator only; the report states this. |
| (3) ILI E4b only, exploratory: tau-b against the mean of seeds 2022 and 2023, on E5's same draws | :138-144, :159-160, :301 (heldout only when tag e4b and dataset ILI) | matches. scipy kendalltau defaults to tau-b, as in E5. |
| Per method: mean over search seeds on proposals, and proposals minus matched and minus plain, with the t interval at 1 - 0.05/k (k = methods in the file) | :254-276, :303 | matches |
| Outputs `<setting>_readability.json` and `<setting>_readability_e4b.json` with the git hash | :89-94, :373, :377 | matches |
| Tests on synthetic fixtures, including the closed form against brute-force enumeration | tests/test_e5_readability.py:40-58 | matches |
| report.py: R2-1 values as a column beside E5's regret column; (2) and (3) as one table under E5 | report.py:651-657 (column), 738-751 (cell), 754-792 (table) | matches |
| Stated now (ETTh1 s, label caveat) | report.py:676-678, verbatim | matches |
| Stated now: the seen seed is in the label for "about two thirds" of ILI proposals | e5_readability.py:214-218, 273-275, 328-331 (extra count); report.py:760-765 prints the share computed from the file | Extra output, but it replaces a typed number with a computed one (rule 5). Acceptable. |
| Stated now: norelabel2 seeds 5 and 6 proposed one identical set, counted twice | report.py:725-735 ("identical sets counted once per search seed as above", which refers to e5_duplicates_note) | covered in the column caption. Not repeated in the spread-table caption (minor). |
| Reading: descriptive, no margin, no flag; 0.05 margin does not apply to (3) | report.py:735, 770-776 | matches |
| Every RQ2 sentence using these values also states that on ETTh1 the referee ranks every arm's proposals worse than plain random | report.py:691-701, used in both captions | matches, and computed from E5's plain column (it adapts if any arm is not negative) |
| Never write: "skill", "picks near-best proposals", "screener or reward", "significant", ordering arms by these metrics, "range restriction explains the drop", a new "holds" from (3), "independent proposal sets" | report.py:676-792 contain none (static scan and test_e5_readability.py:418-420); rows are sorted by method name, not by value | matches, except finding A24-F1 |

**Findings for A24 addendum 4:**

- **A24-F1 (must fix), report.py:609-611.** `regret_clause` switches to "is read against the expected regret of a random pair from the same set (A24 addendum 4)." as soon as *any* `*_readability*.json` exists, including a refused one (reproduced=false, no R value). I reproduced this on synthetic files (check_report.py): with only a refused readability file, every cell says "refused (E5 not reproduced)" but the caption still says the regret is read against the random-pair baseline. That sentence would then be false, and it would drop the "not read as skill until a baseline is shown" qualifier. The clause dates from f8dba46f (report.py:415-416 there), but only the new code makes it reachable. Fix: key the clause on `[r for r in readable.values() if r["reproduced"]]`. When some files are refused, say that the rows marked refused have no baseline and keep the old clause for them. Add a test for this case.
- **A24-F2 (should fix), report.py:721.** The verifier state keys on `results/verify/E5_readability/README.md` existing. A FAIL README also satisfies this check, and I reproduced that the report then prints "Verifier re-score: results/verify/E5_readability/." This copies the E5_epochk precedent (report.py:847), but the E6 critic's re-review item 2 asks for a PASS marker. The other three new sections use `*_verified` markers. Use a `readability_verified` marker written only on PASS.
- A24-n1 (note), e5_readability.py:138-144. A config in the ILI pool without seed 2022 or 2023 raises ValueError: the script crashes, it does not write a named refusal. The registration is silent. On the real ledger every ILI T=24 config has exactly seeds 2021, 2022 and 2023 (structural check), so this cannot trigger.
- A24-n2 (note). The spread table (report.py:778-792) shows matched and plain *means* for the SD and near-tie share, not the differences with intervals. The JSON has them, and the registered sentence ("[x] against [y] for plain random sets") needs only the means. tests/test_e5_readability.py checks intervals with er.t_interval itself, so they were not checked independently; I checked them myself (section 3).
- A24-n3 (note). The record does not store the generator seed (0) or NEAREST and MIN_PROPOSALS. They are fixed constants identical to E5's. Adding them to the record would make rule 7 explicit.

### A37

| Clause | Code | Status |
|---|---|---|
| Rows E8 used: E1 ETTh1 T=336, seed 2021, the first row appended; E1 ILI T=24, seeds 2021-2023 | anova.py:45-48 (table_rows, unchanged filter), :70-76 (first `seeds` rows per config in ledger order) | matches. Structural check: for every ETTh1 T=336 config the first appended row is seed 2021; every ILI T=24 config has exactly seeds 2021, 2022 and 2023. |
| Split by instance_norm; each half 74 x 16, balanced; halves are design levels | :62-69, :84-85 (full-product check) | matches. 74 x 16 is not asserted, but it is recorded and printed. |
| `--instance-norm {true,false}` keeps only the rows with that value before the unchanged computation; writes `results/anova/<setting>_in_<on|off>.json` | :139-150, :122-125, :59-119 | matches |
| Extra: a half is refused if it would keep a different number of seeds per config than the whole table | :63-69 | Stricter. It guarantees "the rows E8 used". Fine. |
| Without the option, every committed results/anova/*.json is reproduced byte for byte (test) | tests/test_anova_halves.py:116-126 (synthetic, against a hand copy of the old main); :129-134 (real files, **skipped unless LEAGUETST_REAL_FILES=1**) | See A37-F2. I ran the *actual* f8dba46f anova.py and the new one on four synthetic ledgers: byte-identical. |
| Raw scale, both halves, both tables | :143-144 (`--log` refused with `--instance-norm`) | matches |
| Report under E8: per-half architecture, setting and interaction shares (interaction plus noise on ETTh1, noise separate on ILI); each field's main-effect share and lowest-mean value; non-orthogonality note | report.py:422-471, 1118-1119 | matches |
| Reading: descriptive, validation, no interval, verifier re-score in results/verify/E8/ | report.py:438-442 | matches ("pending verifier re-score" until halves_verified exists) |
| May write sentence | report.py:466-470 | matches the template; ILI gets "3 seeds" and its cap |
| Never write ("the architecture contributes", "does not matter", "adds little", combinations at PatchTST/42 or table_best values, links to table_best, RQ3C or test, "fANOVA", "significant", ETTh1 "interaction" without "plus seed noise") | report.py:422-471 contain none (static scan); column header "interaction (+ seed noise where seeds = 1)" and caption "interaction plus seed noise where seeds = 1 (ETTh1)" | matches |

**Findings for A37:**

- **A37-F1 (must fix, rule 7), anova.py:98-119 and :150.** The half output records no git hash and does not record the `--table` item. The whole-table files never had a hash (a pre-existing gap), but A37 creates new records. Fix: add `git_hash` (checked_git_hash(ROOT, ("leaguetst", "scripts"))) and `table` to the result *only when `--instance-norm` is given*, so the whole-table output stays byte-identical. Add a test that the half file carries both keys and that the whole-table bytes are unchanged.
- **A37-F2 (must do before A37 runs).** The registered "(test)" reproducing every committed results/anova/*.json is `test_committed_anova_files_are_reproduced_byte_for_byte` (tests/test_anova_halves.py:129-134). It is skipped by default (4 skips in my run). After the commit and before `--instance-norm` runs, the owner (or the verifier after the commit) must run `LEAGUETST_REAL_FILES=1 .venv/bin/python -m pytest tests/test_anova_halves.py -k committed` once and record the result. I did not run it, because it reads the real ledger.
- A37-n1 (note). Inside a half, instance_norm has one level, so its share is 0 up to rounding. The report prints "one level (True/False)", which is correct. An entirely constant half would give nan shares with RuntimeWarnings, not a refusal. That cannot happen on real data.
- A37-n2 (placement, critic's call). report.py:1119 appends the A37 and A38 paragraphs directly after E8's closing paragraph ("Published ablations on the public ETTh1 test split ... A23 and RQ3C readings test it once on this project's test split"). A37's never-write list forbids any link from a within-half effect to RQ3C or the test, and A38's forbids statements about the RQ3C arms. Neither new paragraph makes such a link, but placing them before that paragraph, or under their own sub-heading, avoids an implied one.

### A38

| Clause | Code | Status |
|---|---|---|
| 2,368 seed-2021 per-window files of E1 ETTh1 T=336 under A36's checks (sha256; mean within 1e-4 of best_val_mse; else refuse) | split_half.py:92-104; anova_blockboot.py:65-94 (refactor, unchanged logic) | matches. Structural check: 2,368 files, 2,368 distinct seed-2021 rows, all with a sha256, input_len 336. |
| N windows per file in time order | leaguetst/table.py:61-68 (loader order); leaguetst/data/device_loader.py:71 (val: shuffle=False, drop_last=False); datasets.py:200-203 (stride-1 windows) | matches |
| h = floor((N - (L+T)) / 2), L+T = 672; first windows 0..h-1, second the last h; no shared hour | split_half.py:31, 36-47, 97-99 (every row must have L+T = 672) | matches (test_split_half.py:19-28 and my own check) |
| Per-config mean over each half | :80 | matches |
| Spearman over all 2,368 configs and within each instance_norm half; rank in each half of the other half's best, overall and within each half | :50-57, 68-73, 76-89 | matches |
| No interval; no subset selected on validation values | n/a | matches |
| Output results/temporal/ETTh1_T336_splithalf.json with the git hash; synthetic tests; printed under E8; ILI not covered | :33, 107-116 (hash at :113); tests/test_split_half.py; report.py:474-502, 1119 | matches |
| Reading and May write | report.py:486-501 | matches (wording identical) |
| Never write ("stable on test", "generalises", "robust", "confirmed", "consistently", "significant", expectations for A7, A23 or RQ3C, statements about table_best, PatchTST/42 or RQ3C arms) | report.py:474-502 contain none; only config ranks are printed, no config ids | matches |

Optional for A38:
- A38-n1, split_half.py:60-65. An exact tie at the lowest half-mean refuses the whole output. The registration is silent, and real float per-window means make a tie essentially impossible unless two files are identical. Reporting both tied configs would be gentler.
- A38-n2, split_half.py:55-57. Ranks are "1 + the number strictly below", so a tie takes the lowest rank. The registration does not specify this; one caption clause would state it.
- A38-n3, report.py:489-491. The registered sentence is printed as soon as the file exists, with "pending verifier re-score" on a trailing line. A39 withholds its sentences until the marker exists (E6 critic re-review item 1(b)). For consistency, A37's sentences (report.py:466-470) should also be withheld until halves_verified exists, and A38's until splithalf_verified exists. This meets the "say pending" rule as written, so it is not blocking.

### A39

| Clause | Code | Status |
|---|---|---|
| E6 rows at ETTh1 T=336 (table_best, patchtst42, table_best_revin_on) and ILI T=24 (table_best, patchtst42) | selection_optimism.py:31, 66-75 | matches. Structural check: E6 config_id holds the arm name, with exactly one row per seed 2021-2030 per arm and setting. |
| Value = best validation MSE in epochs 1-30 (the A23 column) | :40-48 (min of val_curve[:30]), identical to report.py's A23 column (min(c[:30])) | matches |
| The final value beside it | :99 (best_val_mse), :106 | see A39-n1 |
| Mean over seeds 2024-2030 minus mean over seeds 2021-2023, Welch 95% (Welch-Satterthwaite) | :33-36, 51-63, 104-105 | matches |
| patchtst42 and the twin as controls; table_best's E1 values at seeds 2021-2023 beside, for reference | :103-108, 78-88 | matches. Structural check: E6 table_best's config id resolves to exactly one E1 row per seed 2021-2023 at both settings. |
| Output results/optimism/selection_seeds.json with the git hash; synthetic tests; one table under E6 | :37, 114-127 (hash at :119); tests/test_selection_optimism.py; report.py:143-196, 1121 | matches |
| Stated now (A10/A10G split, window-level part not measured, other horizons not read) | report.py:156-159; GPU per seed recorded at :100 and printed per arm | matches |
| May write | report.py:185-189 | matches, adding "(dataset T=h)" and printing "below" with abs(d) when d < 0. That is a faithful adaptation; tests/test_selection_optimism.py:167-171. |
| Never write (fraction of the gap, "remaining gap is real", test implication, "significant", other horizons) | report.py:143-196 contain none; sentences withheld until results/verify/E6/optimism_verified exists (:193-195) | matches |

Notes for A39 (none blocking):
- A39-n1, :106 and report.py:120-134. A Welch difference and interval are also computed and printed for the best-epoch (final) value. The registration says only "the final value beside it". Applying the Method to both values is a defensible reading, but it is an extension; the critic should accept it or ask for means only.
- A39-n2, :57-58. The zero-variance guard tests `va + vb == 0` exactly. With two mathematically constant blocks (0.4 x3, 0.41 x7), numpy's var returns about 1e-33, so the guard does not fire and df comes from rounding noise (3.43 here; my code gives 2.0). Both intervals have zero width and the endpoints agree to 1e-16. Real E6 values cannot be constant; a relative tolerance would make the guard robust.
- A39-n3. A missing or duplicate seed, or an absent arm, refuses the whole output (:70-72). The registration is silent; refusing is conservative and does not silently drop rows.

## 2. CLAUDE.md rules on the new code paths

- Validation only; exact, unshuffled windows; no drop_last: yes. A38 reads per-window validation files written with shuffle=False and drop_last=False (device_loader.py:71). A37, A39 and A24-4 read best_val_mse, val_curve and Table.true_value, all validation. No model is evaluated.
- No test rows, results/final/ or results/revalidation/: none of the five changed or new scripts, or their tests, reference these paths. The ledger has no key containing "test" (structural check of key names). report.py's pre-existing test_section (report.py:1073) reads results/final when it exists; it is not part of these sections.
- Fixed seeds: the e5_readability generator is default_rng(0), as in E5; the referee uses random_state 0. The other scripts are deterministic.
- Git hash and config in every record: e5_readability, split_half and selection_optimism all record a checked hash and their configuration. **anova.py halves do not (A37-F1).** `__pycache__` is git-ignored, so running the scripts after a commit stamps a clean hash.
- Numbers reach docs only through report.py: no values exist yet. results/optimism/ and results/temporal/ do not exist, and there are no `*_in_*.json` or `*_readability*.json` files. The REPORT_DRAFT.md diff contains no A37-A39 or addendum 4 values. The other consumers of results/e5 and results/anova (report.py:332, 595-596, 843; anova_blockboot.py:118; ablations/power.py) are unaffected by the new file names.

## 3. Independent re-implementation (my own numpy code; developer functions not imported)

Code is in /private/tmp/claude-501/s/446197880188/scratchpad/verify_rq23/: independent.py, compare_a24.py, compare_a37.py, compare_a38_a39.py and check_report.py. Everything ran on synthetic fixtures only.

- **A24-4: 0 disagreements at 1e-9.**
  - Unit level, 120 cases with n from 2 to 60: continuous values, heavy ties, constant values, differences of exactly s, tied and constant predictions. R checked against pair enumeration and a second counting route; near-tie share and separated-pair tau by explicit pair loops; tau-b by my own pair counting against scipy; t intervals at 0.05, 0.05/4 and 0.05/5. set_values was also checked on a mock table, including the held-out label.
  - End to end on my own synthetic ILI root: e5_referee.py (unchanged) wrote the recorded files, with values rounded to create ties. I wrote my own replay of E5's stream (groups, ±15 window, 5 nearest, matched then plain draws) and my own metrics. Every per-run value and every summary mean and interval agreed for e4 (63 values) and e4b (72 values), with an unlisted method's file sorted *between* listed files, and a transfer file.
  - Edge cases: a listed arm absent today gives a refusal ("sources ..." plus value mismatches), not a silent drop. An extra run of a listed method in an E4-era folder with no sources gives a refusal ("4 recorded runs, 5 replayed"). An unlisted run placed inside a listed file is skipped and the file still reproduces. A missing seed for the held-out label raises ValueError.
- **A37: 0 disagreements at 1e-9.** My shares come from least-squares model comparison (RSS differences) on the full 74 x 32 synthetic grid, set against anova.compute(instance_norm=...). Main-effect shares and lowest-mean values were computed by my own grouping. Cases: ETTh1-like (1 seed plus 100 extra RevIN-off rows), ILI-like (3 seeds), and ties (rounded values) for each. Edge cases: a missing seed on one RevIN-on config refuses the off half (it would read 3 seeds against E8's 2); an absent config is refused (not a full product); a constant half gives nan shares. **Old and new anova.py, and old and new anova_blockboot.py, gave byte-identical output** (4 anova cases plus the blockboot case).
- **A38: agreement to 2.2e-16 on identical half-means** (180 comparisons with heavy ties). h, the half bounds, the no-shared-hour property, the cross ranks and the best-config ids all agree. In 5 synthetic tie cases my first pass differed by up to about 4e-3. The cause: my Python `sum` and numpy's pairwise mean round mathematically equal half-means differently (gap 1e-16), which changes which values count as tied. Given the same half-means, the two implementations agree to 2.2e-16. This is not a method difference, and real float per-window means cannot produce such ties except for identical files. An exact tie at the best is refused (A38-n1); a missing per-window file is refused.
- **A39: 0 disagreements at 1e-9** on difference and interval endpoints (200 Welch cases including ties and one constant block) and on analyse() over a synthetic ledger. That ledger included a run shorter than 30 epochs, GPUs split between two cards, and a distractor at another horizon. The only gap was df in the doubly constant case (A39-n2); the endpoints still agree. A missing seed and an absent arm are both refused.

## 4. The four test files

`.venv/bin/python -m pytest tests/test_e5_readability.py tests/test_anova_halves.py tests/test_split_half.py tests/test_selection_optimism.py`: **59 passed, 4 skipped** (the 4 real-file A37 tests). The working tree was unchanged afterwards. The tests check registered behaviour, not only that the code runs:
- e5_readability: closed form against enumeration with ties; hand-built pair spread; end-to-end replay of the unchanged e5_referee at 1e-12; refusal at 1e-9 and acceptance at 1e-13; unlisted methods skipped; sources refusal; per-set values rebuilt from the table, including the tau-b label and the seen-seed count; report column, table, captions and forbidden words. Gaps: intervals are checked with er.t_interval itself, and nothing tests the regret clause when every file is refused (A24-F1).
- anova_halves: byte identity against a transcription of the pre-A37 main (I confirmed it against the real f8dba46f file); half equals the computation on the kept rows (tautological, but that *is* the registered method); seed-count and product refusals; `--log` refused; report wording and forbidden words. Gap: the real-file test is opt-in (A37-F2).
- split_half: h formula and no shared hour; Spearman against scipy with ties; hand-built cross ranks; A36 refusals; report sentence and forbidden words.
- selection_optimism: Welch against a hand computation and scipy's `ttest_ind(...).confidence_interval`; seed blocks, refusals, short curves; E1 reference with a missing seed; sentences withheld until the marker; "below" wording.

## 5. report.py gating

- With no result files, all four sections are empty: A24-4 adds no column and keeps "not read as skill"; A37, A38 and A39 return [] (check_report.py and the tests). A37 and A38 also render only when E8 renders, and A39 only when E6 renders (report.py:1118-1121).
- Before the verifier markers exist: A39 prints its table and withholds its sentences. A37 and A38 print table and sentence, labelled "pending verifier re-score" (A38-n3). A24-4 prints "Verifier re-score pending." but keys on README.md (A24-F2).
- Never-write: a static scan of report.py:143-196, 409-502 and 676-792 finds none of the registered forbidden words. The only "table_best" and "PatchTST" mentions are in A39's section, which A39 allows. The single sentence that becomes false is A24-F1.

## 6. Real files touched (structure only, no analysis values)

Key names and method lists of the four E5 files (E4-era files have no `sources`; recorded level = 1 - 0.05/len(methods) for all four). E6 arm names and seed sets. Presence of `model_config.instance_norm` on every E1 row. E1 first-appended seed and seeds-per-config counts. Per-window file count and seed-2021 row checks. Whether table_best's config id resolves in E1. Whether E6 curves have at least 30 epochs and a gpu key. data/ was not opened; neither were results/final/ or results/revalidation/.

## 7. What must change before the owner commits

1. **report.py:609-611 (A24-F1):** derive `regret_clause` from the *reproduced* readability files, not from file existence. If some files are refused, say that refused rows have no baseline. Add a test where every readability file is refused.
2. **report.py:721 (A24-F2):** key the A24-4 verifier line on a PASS marker (for example results/verify/E5_readability/readability_verified), not on README.md. Update test_e5_readability's expectation.
3. **anova.py (A37-F1):** when `--instance-norm` is given, add `git_hash` (checked_git_hash(ROOT, ("leaguetst", "scripts"))) and `table` to the result. Leave whole-table output byte-identical. Add a test for both.

After the commit, before the single A37 run: run `LEAGUETST_REAL_FILES=1 .venv/bin/python -m pytest tests/test_anova_halves.py -k committed` once and record the outcome (A37-F2).

Recommended, not blocking:
- Withhold the A37 and A38 sentences until halves_verified and splithalf_verified exist, as A39 does (A38-n3).
- Place the A37 and A38 paragraphs before E8's closing "Published ablations ... test split ... RQ3C" paragraph (A37-n2).
- State the A38 rank convention, and consider reporting rather than refusing a tie at the best (A38-n1, A38-n2).
- A relative zero-variance guard in welch (A39-n2).
- Have the critic accept or drop the Welch interval on the best-epoch value (A39-n1).
- Repeat the norelabel2 duplicate-set note in the spread-table caption (A24 "Stated now").
