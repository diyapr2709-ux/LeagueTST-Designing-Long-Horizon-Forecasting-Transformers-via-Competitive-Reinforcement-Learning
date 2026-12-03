# E5 on the E4b proposals (A24 addendum 2): critic's verdict, 2026-12-03

Reviewed commit 1b06d72c (results/e5/ETTh1_T336_e4b.json, results/e5/ILI_T24_e4b.json). First round: REVISE, seven
blocking items on the report's E5 section and the handoff wording, applied in scripts/report.py (e5_section: the
"non-inferiority shown" column, the plain-random column, the caption with the family sizes, the margin disclosure, the
registration sentence and the "as recorded 27 Nov" row label) and docs/HANDOFF_2026-12-01.md (dated correction of
section 1d). Verifier re-score: see results/verify/E5_e4b/ when recorded. The critic's first-round report follows
verbatim; a re-review line is appended when it arrives.

Verdict: REVISE

Process checks (read-only): 62bf1346 (rule) 16:16:30; results/e5/*_e4b.json mtimes 16:17 and 16:18; 1b06d72c 16:18:22. The scoring takes about 30 s per table: I re-ran both tables into the scratchpad with out_path redirected and the outputs are byte-identical to the committed JSON after dropping the tag, so the files follow the rule commit in time. The E4b run files have been on disk since e3e9e266 (1 Dec 16:10), two days before the rule; that no unrecorded scoring happened in between rests on the session's word. Addendum 2 fixes nothing a result could have steered (arms, k = 5, margin, interval, output paths), and A24 already named every GRPO deployment arm confirmatory. Decisions are unchanged if the family were 8, 9 or 10 methods (recomputed from the JSON); only norelabel2 on ILI would flip at k = 17.

Blocking items

1. docs/REPORT_DRAFT.md E5 table, column "non-inferior" yes/no (scripts/report.py e5_section, lines 221 and 228). "no" covers two facts: for grpo_none2 and grpo_norelabel2 on ETTh1 (10 runs, half-widths about 0.06) and the three E4-era ETTh1 arms the interval includes 0, so the result is "not shown"; for grpo_league_e4_from_ILI the interval is entirely below 0. Rename the column "non-inferiority shown" and add to the caption: "'no' means not shown at the 0.05 margin; it is not a finding of inferiority. A 10-run arm has a half-width of about 0.06, so it can show non-inferiority only when its mean drop is near zero."

2. docs/REPORT_DRAFT.md E5 section. A24 and addendum 2 say the plain-random comparison and top-2 regret are "reported beside" the matched test; the table shows neither. Add the plain-random tau_true difference with its interval as a column (same JSON, through report.py). Without it the reader cannot see that on ETTh1 every E4b arm's proposals are ranked worse than plain random configs (all intervals below 0 except none2, upper end +0.001), the comparison PLAN first specified.

3. docs/REPORT_DRAFT.md E5 caption. Add: "Four files, four Bonferroni families (k = 3, 4, 5, 5); no correction across files; the E4 arms' rows are shown as recorded on 24 to 27 Nov and are not re-read (A24 addendum 2)."

4. grpo_league_e4_from_ILI on ETTh1 (-0.039 [-0.062, -0.015], 20 runs). Allowed: "On ETTh1 the referee's tau on E4's league code (re-run from E4b's harness) is lower than on quality-matched random configs; non-inferiority at 0.05 was not shown, and a drop beyond 0.05 was not shown either." Never: "inferior", "the referee fails on E4's proposals", or any sentence crediting version 2 with repairing it (league2 against league_e4 is not a registered E5 contrast).

5. Margin disclosure in the E5 section: "The 0.05 margin was set on 24 Nov after prompted Qwen's E4-era intervals were seen (A24 addendum). The GRPO arms of E4 and E4b were scored after it. qwen_prompted_v2 is the same untrained model with new decoding, so its pass is weaker evidence than the GRPO arms' and is reported, not credited." Addendum 2's "scored like the GRPO arms, not as a reference" does not remove the taint for the one arm whose behaviour set the margin.

6. docs/HANDOFF_2026-12-01.md section 1d: "on ETTh1 non-inferior for prompted Qwen and not for the three GRPO arms" reads a non-rejection as a rejection. Do not carry it into the report; align with item 1.

7. One registration sentence in the E5 section: "The E4b run files were committed 1 Dec; the E5 extension (A24 addendum 2) was committed 3 Dec about two minutes before the scoring, which takes about 30 s per table; the files reproduce byte for byte."

Non-blocking notes

1. The matched test (matching on the multi-seed mean, the same quantity the tau is computed against, within the same instance_norm group) answers "is the referee's accuracy on the proposals explained by their quality band and instance-norm mix". It does not answer "does the referee rank the proposals as well as random configs": on ETTh1 it does not, and the report must say so beside the matched result. On ILI the two agree.
2. On ILI grpo_league_e4's interval sits above 0 (+0.089 [+0.047, +0.130]). A24 registers non-inferiority only; this is not a superiority finding. Its matched-set tau (0.443) is low while its proposal tau (0.531) is below plain (0.565); the same pattern is in the E4-era ILI file for the E4-code arms. It is a property of the matched sets for those proposals, descriptive only.
3. The referee's absolute tau on ILI is about 0.55 at k = 1; "holds" there means that modest ranking is not worse on the proposals.
4. Runs are search seeds; a method's proposals overlap heavily across runs. Write "20 search seeds", not "20 independent proposal sets".
5. My family-size sensitivity cannot enter the report unless report.py computes it (rule 5).
6. The 27 Nov ILI file would widen on today's default path (k 3 to 4); the recorded one is shown. Label those rows "as recorded 27 Nov" in the row, not only in the caption.

Allowed wording

ETTh1 T=336 (E4b arms): "On ETTh1, non-inferiority of the referee's ranking at the registered 0.05 margin was shown on the proposals of version 2's league arm (-0.006 [-0.030, +0.018], 20 search seeds) and of the untrained model with version-2 decoding (-0.002 [-0.025, +0.022], 20; margin set after prompted Qwen's E4-era intervals were seen). It was not shown for the no-rivals arm (-0.014 [-0.075, +0.048], 10) or the no-relabelling arm (-0.020 [-0.080, +0.040], 10), whose 10 seeds cannot show it unless the drop is near zero. For E4's league code the tau was lower than on matched configs (-0.039 [-0.062, -0.015], 20); neither non-inferiority nor a drop beyond 0.05 was shown. Against plain random configs every arm's proposals were ranked worse (differences -0.06 to -0.13): the proposals sit in a narrow quality band, and the matched comparison tests only whether that band explains the drop."

ILI T=24 (E4b arms): "On ILI, non-inferiority at 0.05 was shown for all five E4b arms (lower ends -0.030 to +0.047; 20 or 10 search seeds); against plain random configs no arm's proposals were ranked worse except the no-relabelling arm (-0.085 [-0.137, -0.033], 10). The referee's absolute tau on ILI is about 0.55."

RQ2 overall: "On ILI the referee's ranking holds on the architect's current proposals at the registered margin. On ETTh1 it holds on version 2's league proposals and the untrained model's, is not shown for the two 10-seed arms, and is lower on E4's code. Relative to plain random configs the referee ranks the architect's ETTh1 proposals worse on every arm."

Never write

- "The referee's ranking holds on the architect's proposals" without "ILI" or "at the 0.05 margin against quality-matched configs" attached.
- "Inferior", "the referee fails" or "breaks down" for any "no" row; "no" is "not shown".
- "The referee is better on league_e4's proposals on ILI" or any superiority reading of an interval above 0.
- "Version 2 repaired the referee drop seen on E4" (no registered contrast).
- "Confirmed" or "confirmatory" for qwen_prompted or qwen_prompted_v2.
- "Robust to the family size" unless a committed script computes it.
- Any RQ2 sentence that omits that the ETTh1 plain-random differences are negative for every arm.

Edited and committed nothing; opened no data/, results/final or results/revalidation. Scratch outputs: /private/tmp/claude-501/s/867703060776/scratchpad/e5/ETTh1_T336_critic.json and /private/tmp/claude-501/s/867703060776/scratchpad/e5/ILI_T24_critic.json (identical to the committed files).

## Re-review of 8d1a2ce6 (verbatim)

Verdict: REVISE

One remaining item (mine in origin, but rule 5 applies):

1. scripts/report.py e5_section caption, "A 10-run arm has a half-width of about 0.06": a typed number. The matched half-widths of the 10-run arms in the files are 0.061 and 0.060 (ETTh1 none2, norelabel2) and 0.054 and 0.090 (ILI none2, norelabel2), so "about 0.06" is also wrong for one of them. Compute it from the files. Exact replacement: f"The 10-run arms' matched half-widths are {lo:.3f} to {hi:.3f}, so a 10-run arm can show non-inferiority only when its mean drop is near zero." with lo and hi the min and max over methods with runs == 10 of (high - low) / 2 of tau_true matched across the loaded files; drop the sentence when no 10-run arm exists. Regenerate the draft.

Checked and holding: report.e5_section() output is byte-identical to the draft's E5 section; the seven items are applied as worded (column renamed "non-inferiority shown", plain-random column from the right JSON fields, family sizes 4, 5, 3, 5 computed from the files, margin and registration disclosures, "(E4 arms, as recorded 27 Nov)" label, docs/HANDOFF_2026-12-01.md 1d dated correction, STATE line). docs/verdicts/E5_e4b.md matches my report except that the closing line ("Edited and committed nothing; opened no data/, results/final or results/revalidation. Scratch outputs: ...") was dropped; append it or state the omission, since the header says verbatim.

Non-blocking: the caption's "about 30 s per table" and "reproduce byte for byte" rest on the critic's scratch run until results/verify/E5_e4b/ records the verifier's own re-run; mark them "(critic's re-run; verifier pending)" until then.

Read-only; edited and committed nothing; opened no data/, results/final or results/revalidation.

Applied in the next commit: the half-width sentence is computed from the files, the omitted closing line is appended above, and the reproduction clause is marked "(critic's re-run; verifier pending)".

## Final re-review of f9869050 (verbatim)

Verdict: ACCEPT

Checked, read-only: report.e5_section() output is byte-identical to the draft's E5 section; the half-width sentence is computed from the files as specified (0.040 from qwen_prompted in the 27 Nov ETTh1 file, 0.090 from grpo_norelabel2 on ILI; my own recomputation over every 10-run arm in results/e5/*.json gives the same min and max); the reproduction clause cites results/verify/E5_e4b/, whose README states bit-for-bit agreement under the verifier's independent implementation and no non_inferior flag flips under another generator seed; report_table_check.txt confirms every e4b row against the JSON; the verifier's two disclosures (training-set proposals dropped before scoring; ETTh1 tau_true mostly the seed-2021 value) are in the caption; the omitted closing line and my re-review are in docs/verdicts/E5_e4b.md verbatim; the working tree is clean.

Non-blocking, for the final report's prose: by the verifier's disclosure, on ETTh1 the headline tau_true is, for most configs, tau against the seed-2021 value, the seed the referee's features use, so there the headline and A24's "secondary" tau_final are nearly the same quantity. Any ETTh1 RQ2 sentence should say "against the table's recorded value (one seed for most configs)" rather than "against the multi-seed mean". The Allowed and Never-write blocks in docs/verdicts/E5_e4b.md stand unchanged.

Edited and committed nothing; opened no data/, results/final or results/revalidation.
