# A24 addendum 3 (the referee against epoch-k ranking on the same proposals): critic's verdict, 2026-12-03

Reviewed commit 7755b9cf (results/e5/*_epochk_*.json; verifier PASS in results/verify/E5_epochk/). First round: REVISE,
seven blocking items on the report's caption and labels, applied in scripts/report.py e5_epochk_section with every
number computed from the files (verifier citation; qwen_re rows labelled and the e4 family sizes against E5's computed;
what the referee uses that epoch-k lacks, with the fidelity values at the chosen k; the one "no" row read as not shown
with its per-run differences; identical proposal sets detected from the per-run values and disclosed in this caption and
E5's; the margin rationale noted as not re-derived; the relation to E5's plain column). The report follows verbatim; a
re-review line is appended when it arrives.

Verdict: REVISE

Process checks (read-only). 79b205c6 (rule) 17:33:47; e4b30927 (code) 17:38:28; c4cae6ed (merge) 17:39:22; results/e5/*_epochk_*.json mtimes 17:39:43 to 17:39:55; 7755b9cf 17:40:12. I re-ran scripts/e5_epochk.py for all four setting/tag pairs into the scratchpad with out_path redirected: all four outputs are byte-identical to the committed files. report.e5_epochk_section() is byte-identical to the draft section. tests/test_e5_epochk.py: 9 tests pass. The addendum fixes the rule (best validation MSE in epochs 1 to k of the seed-2021 curve), k (the table's chosen k), the interval (t over runs, level 1 - 0.05/k), the flag (interval above 0), the family (methods in the file) and the output paths; nothing a result could steer was left open except the qwen_re ambiguity in item 2 below, and no flag flips under either reading. The code's `min(obs.val_curve[: min(k, obs.epochs_run)])` differs from the addendum's "epochs 1 to k" only when len(val_curve) != epochs_run or epochs_run < k; in the ledger's E1 seed-2021 rows (2368 per table) len(val_curve) == epochs_run for every row and no row has epochs_run below the table's k, so the clause changed no value. MIN_PROPOSALS 5 and dropping training-set proposals match E5; the e4b rows' seeds and n equal the E5 e4b rows for all ten arms.

Blocking items (all on scripts/report.py e5_epochk_section and the draft's "## A24 addendum 3" caption, docs/REPORT_DRAFT.md; no number changes)

1. Verifier. results/verify/ has no epochk folder. Add to the caption: "Verifier re-score pending; the four files reproduce byte for byte under the critic's re-run." Until results/verify/E5_epochk/ exists, no sentence outside this table may cite the result (rule 6).

2. qwen_re rows (both e4 files). The addendum says both "every run E5 scored" and "the E4 files under results/search"; E5 never scored qwen_re (results/e5/ETTh1_T336.json has 4 methods, ILI_T24.json 3), and the code's default glob (e5_referee.run_files) picked results/search/K4F up, so the e4 families are 5 and 4, one more than E5's. Label those two rows "qwen_re (not scored by E5; mixed backend: search on MPS, A33)" and add to the caption, computed from the files: "The e4 files count {n} (ETTh1) and {n} (ILI) methods, one more than the E5 families of 24 to 27 Nov, because K4F's qwen_re run files sit under results/search; no flag changes under the smaller family (every e4 lower end is at least +0.204)." The last clause may be printed only if report.py recomputes it.

3. What the referee has that epoch-k lacks. The caption presents two rankers of "the same proposals" as if equal-cost. Add: "The referee's features are the config fields and the first k validation and training values (replay._features), and it was fitted on the final values of 300 fully trained random configs; the epoch-k value uses neither. On ILI, k = 1 is the validation MSE after one epoch at the recipe's first-epoch rate eta/25. Epoch-k ranked 150 random configs at tau {0.277} (ETTh1, k = 3) and {0.220} (ILI, k = 1, vs true) (results/fidelity/); on the proposals its mean tau per arm is {min} to {max}." Numbers from results/fidelity/*.json and the epochk files, not typed.

4. The one "no" row (ETTh1 grpo_norelabel2_from_ILI, 10 runs, +0.270 [-0.011, +0.550]). Caption: "'no' means the difference was not shown above 0 at the file's level; it is not a finding that epoch-k matches the referee." Allowed beside it, if computed by report.py: "all 10 per-run differences are positive (+0.017 to +0.979); the arm's epoch-k tau ranges from -0.268 to +0.728 across seeds, the widest spread of any arm, which is what widens the interval."

5. Dependence in the unit. ILI grpo_norelabel2_from_ETTh1 search seeds 5 and 6 (results/e4b/search/ILI_T24/s4-5 and s6-7) proposed the identical set of 160 distinct configs (different order); the epochk and E5 e4b files each hold two identical run rows for them (referee 0.468, epoch-k 0.078). Its "10 runs" are 9 distinct proposal sets and the t interval counts one set twice. Disclose it in this caption and in the E5 caption (it was undetected at the E5 ACCEPT), computed from the run files by report.py or recorded by the verifier; no number is changed.

6. A24's margin rationale. A24 set 0.05 as "below one eighth of the referee's advantage over epoch-k" (0.40 ILI, 0.57 ETTh1, on random configs). On the proposals the advantage is 0.27 to 0.63 and falls below 0.40 for ETTh1 none (0.370), uniform (0.368), league_e4 (0.377), norelabel2 (0.270) and for ILI qwen_re (0.306), qwen_prompted (0.348), league2 (0.381), prompted_v2 (0.385). Add: "The advantage on the proposals ({min} to {max}) is smaller than the 0.40 and 0.57 A24 cited for random configs when it set the 0.05 margin; the margin was not re-derived and no E5 flag depends on it." Never write that the margin rationale "holds on the proposals".

7. Relation to E5. Add one sentence: "On ETTh1 the referee ranks every arm's proposals worse than plain random configs (E5, plain column, -0.06 to -0.20) and better than those proposals' own epoch-k value; both are true at once because epoch-k is a weak ranker on either set. This table is descriptive and does not change any E5 non-inferiority row."

Non-blocking notes

1. docs/STATE.md says "Merged (c4cae6ed; 14 tests)"; tests/test_e5_epochk.py has 9 test functions and 9 pass. Correct the count or say what 14 counts.
2. The e4 "yes" rows for the E4-era GRPO arms use the proposal sets that E5 showed "not shown" against matched configs on ETTh1; keep the two readings apart in prose (item 7).
3. Per-run epoch-k tau is negative in some runs of six arms (down to -0.268); a ranker with tau near 0 is the comparator, so "beats" is cheap. Prefer "is above".
4. The "runs" column is search seeds; write "search seeds" in prose (E5 verdict note 4).
5. This result does not change the RQ2 answer in docs/verdicts/E5_e4b.md; its Allowed and Never-write blocks stand.

Allowed wording

"On every arm and both tables the referee's Kendall tau against the table value on the architect's proposals was higher than the tau of the proposals' own epoch-k validation value (ETTh1 k = 3, ILI k = 1): mean differences +0.27 to +0.63, with the 0.99 (or 0.9875) t interval over search seeds above 0 for 18 of 19 arms; for ETTh1's no-relabelling arm (10 seeds) the interval reached -0.011. The referee uses the config fields and 300 fully trained random configs; the epoch-k value uses neither, and on ILI it is one epoch at the warm-up rate. This is a descriptive companion to E5: it says the referee ranks the proposals better than their early-epoch value does, not that its ranking holds on the proposals, which A24's matched test answers, and on ETTh1 the referee still ranks the proposals worse than plain random configs."

"The referee's advantage over epoch-k is smaller on the proposals than on 150 random configs for most arms."

Never write

- "The referee beats early-epoch ranking on the proposals" without naming what the referee additionally uses (config fields, 300 full trainings).
- "The referee's ranking holds on the architect's proposals" on the basis of this table.
- "Epoch-k matches the referee" or "the advantage disappears" for the ETTh1 no-relabelling row; "no" is "not shown".
- Any ordering of arms by their referee-minus-epoch-k difference (no registered contrast between arms).
- "Confirms A9" or "the margin rationale holds on the proposals".
- "20 independent proposal sets"; "10 runs" for ILI norelabel2 without the seeds 5 and 6 note.
- Any sentence citing this table outside it before results/verify/E5_epochk/ exists.

Edited and committed nothing; opened no data/, results/final, results/revalidation, CSV/parquet, results/runs/RQ3C or results/zaratan/arch-20261203-170450-rq3c-etth1-mig. Scratch outputs: /private/tmp/claude-501/s/867703060776/scratchpad/epochk/ETTh1_T336_epochk_e4.json, ETTh1_T336_epochk_e4b.json, ILI_T24_epochk_e4.json, ILI_T24_epochk_e4b.json (byte-identical to results/e5/*_epochk_*.json).

## Re-review of 1b7c4754 (verbatim)

Verdict: REVISE

Checked, read-only: e5_epochk_section() and e5_section() are byte-identical to docs/REPORT_DRAFT.md; results/verify/E5_epochk/ exists with the verifier's PASS (own code, largest difference 0.0, referee_tau equals E5's tau_true run by run, no run dropped); qwen_re rows labelled "not scored by E5; mixed backend, A33"; family sizes (5 vs 4, 4 vs 3), smallest e4 lower ends (+0.240, +0.204), fidelity values at the chosen k, the "no" row's per-run figures (10 of 10 positive, +0.017 to +0.979; epoch-k -0.268 to +0.728) and the seeds 5, 6 identical set (in both captions via e5_duplicates_note) are computed from the files and agree with my recomputation; column "search seeds"; 9 tests pass; STATE's test count corrected ("9 new tests, 14 with the two neighbouring files"); docs/verdicts/E5_epochk.md holds the first-round report verbatim including the closing line. Two sentences in the new caption are wrong, both in scripts/report.py e5_epochk_section:

Blocking items

1. Plain-column range. `plain` pools both e4b files (the dict comprehension keeps ETTh1 and ILI), so the sentence "on ETTh1 the referee ranks every E4b arm's proposals worse than plain random configs (E5 plain column, -0.13 to +0.02)" cites ILI none2's +0.018 as an ETTh1 value and contradicts its own "worse". Restrict to the ETTh1 e4b file (ETTh1 plain diffs are -0.132 to -0.056). Expected text after the fix: "(E5 plain column, -0.13 to -0.06)". Regenerate the draft.

2. "the advantage is smaller on the proposals than on random configs for most arms" is typed prose and false on ILI: against the fidelity advantage at the chosen k (tau_true: ETTh1 0.568, ILI 0.348), the proposal advantage is smaller for 8 of 10 ETTh1 arms and 1 of 9 ILI arms. Compute it per table over both tags and replace with: f"the advantage is smaller on the proposals than on random configs for {n_below} of {n} arms on ETTh1 and {n_below} of {n} on ILI". My first-round wording ("for most arms") was the source; rule 5 applies regardless.

Non-blocking

- A24's cited 0.40 and 0.57 are tau-vs-final advantages; the caption's 0.348 and 0.568 are tau-vs-true. Add "(tau against the table value; A24 cited the tau-vs-final figures 0.40 and 0.57)" so the mismatch is not read as an error.

Allowed and Never-write blocks of docs/verdicts/E5_epochk.md stand unchanged. Append this re-review verbatim to docs/verdicts/E5_epochk.md.

Edited and committed nothing; opened no data/, results/final, results/revalidation, CSV/parquet, results/runs/RQ3C or results/zaratan/arch-20261203-170450-rq3c-etth1-mig.

Applied after this re-review: the plain range is computed from the ETTh1 e4b file alone; the "smaller than on random configs" count is computed per table against the fidelity advantage at the chosen k; the tau-vs-final note added.

## Final re-review of 348be975 (verbatim)

Verdict: ACCEPT

Checked, read-only: report.e5_epochk_section() and e5_section() are byte-identical to docs/REPORT_DRAFT.md; the plain-column range is computed from the ETTh1 e4b file alone and renders "-0.13 to -0.06", matching the five ETTh1 plain diffs (-0.132 to -0.056); the smaller-than-random count renders "8 of 10 arms on ETTh1 and 1 of 9 arms on ILI", equal to my recomputation against the fidelity tau-vs-true advantages at the chosen k (0.568, 0.348), with the tau-vs-final note (A24's 0.40 and 0.57) beside it; the duplicate-set clause (ILI norelabel2 seeds 5, 6), verifier citation (results/verify/E5_epochk/, PASS) and qwen_re labels are unchanged; both re-reviews are in docs/verdicts/E5_epochk.md verbatim; 9 tests pass; working tree clean.

Non-blocking, for the final prose: the Allowed and Never-write blocks of docs/verdicts/E5_epochk.md stand. Any RQ2 sentence that uses this table must keep "ranks the proposals better than their own epoch-k value" apart from "holds on the proposals" (A24's matched test answers the latter), and must not omit that on ETTh1 the referee ranks every arm's proposals worse than plain random configs. Append this line to docs/verdicts/E5_epochk.md.

Edited and committed nothing; opened no data/, results/final, results/revalidation, CSV/parquet, results/runs/RQ3C or results/zaratan/arch-20261203-170450-rq3c-etth1-mig.

## Re-check of the identical-set clause at 94dcf0c2 (verbatim)

Verdict: ACCEPT

Checked, read-only: the E5 and A24 addendum 3 captions in docs/REPORT_DRAFT.md are byte-identical to report.e5_section() and report.e5_epochk_section(); results/is1/adopted.json entries 25 and 26 (arm norelabel2, table ETTh1, seeds 5 and 6, status adopted) carry distinct adapter sha256 values (e9cd2bc1..., 1701cdcc...); the two run records (results/e4b/search/ILI_T24/s4-5 and s6-7) differ in groups, trace, steps and duplicate counts while charging the same 160 distinct configs. The clause "search seeds 5, 6 proposed the identical set from distinct trained adapters (sha256 in results/is1/adopted.json); the t interval counts that set twice, once per search seed" states both facts correctly, computed from the record. The adapter_note fallbacks (same adapter; adapters not in the record) are not exercised and are correct as written. Nothing appended. Edited and committed nothing; opened no data/, results/final, results/revalidation, CSV/parquet, results/runs/RQ3C or the named zaratan folder.
