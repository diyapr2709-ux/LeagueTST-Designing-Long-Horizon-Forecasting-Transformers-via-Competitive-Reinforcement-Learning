# E4b: critic's verdicts and the filled framing

Results committed at 8721daf3 (analysis run at a84a4f86). Verifier re-score: PASS (results/verify/E4b/README.md). The
filled framing below follows docs/novelty_plan_2026-12-01.md section 5 and includes the critic's required changes.


Filled by Diya's session from docs/claims/E4b.json and results/e4b/analysis.json at 8721daf3 (analysis run at a84a4f86),
and results/ablations/AB7-headroom.json (0fb867ba, verifier PASS). The verifier re-scored every input below
(results/verify/E4b/README.md, PASS). Units: validation MSE for the endpoint rows (mean over budgets 25 and 50 at fresh
seeds 4001 and 4002), instance-norm-on share for the M and NR share rows; paired by search seed, first arm minus
second, 95% bootstrap interval. Analysis code: scripts/e4b_analysis.py sha256 12b8f5fc... (addendum 4).

The framing rule (docs/novelty_plan_2026-12-01.md section 5, final at b402985b, 17:32 ET) was committed after the E4b search records (e62beff9), from which the lookup shares behind M and the NR share are computed, and after zrun had fetched and parsed the ILI pick records (16:51 ET; no value printed, and the session states none was read), but before the ETTh1 pick records were fetched (17:42 to 17:49 ET) and before any PICK_E4B row entered the ledger (0723545c, 17:50 ET); AB7 (0fb867ba) reads no PICK_E4B record; the predicted signs and N14's classes were registered on 30 Nov (9a98b347, 56783363).

### Inputs read

| input | ETTh1 (src ILI) | ILI (src ETTh1) |
|---|---|---|
| W vs qwen_prompted_v2 | no (-0.0010 [-0.0074, +0.0057], 20 pairs) | no (+0.0061 [-0.0007, +0.0133], 20) |
| W vs re | no (+0.0015 [-0.0081, +0.0115], 20) | no (+0.0071 [+0.0018, +0.0129], 20; Holm no) |
| W vs tpe | no (-0.0000 [-0.0064, +0.0065], 20) | no; L yes (+0.0095 [+0.0038, +0.0156], 20; Holm yes) |
| W vs grpo_league_e4_from_src | no (-0.0224 [-0.0398, -0.0061], 20; Holm no) | no (-0.0041 [-0.0107, +0.0029], 20) |
| W vs grpo_none2_from_src | no (-0.0018 [-0.0145, +0.0097], 10) | no (-0.0030 [-0.0130, +0.0064], 10) |
| W vs grpo_norelabel2_from_src | yes (-0.0252 [-0.0346, -0.0146], 10; Holm yes; worst case win yes) | no (-0.0063 [-0.0163, +0.0036], 10) |
| W(t, dec): qwen_prompted_v2 vs qwen_prompted | no (+0.0045 [-0.0062, +0.0156], 10) | no (+0.0010 [-0.0047, +0.0056], 10) |
| M: league2 minus qwen_prompted_v2, instance-norm-on share | +0.1795 [+0.1383, +0.2259], 20, predicted "-": refuted | +0.0409 [-0.0263, +0.1106], 20, predicted "+": undecided |
| NR share: norelabel2 minus qwen_prompted_v2 | +0.3369 [+0.2765, +0.3901], 10, predicted "+": predicted side | -0.0540 [-0.1091, -0.0056], 10, predicted "-": predicted side |
| NR row: norelabel2 vs qwen_prompted_v2 (endpoint) | +0.0208 [+0.0109, +0.0295], 10: low > 0, predicted side | +0.0090 [-0.0030, +0.0197], 10: neither side |
| NR(t) | supported | undecided |
| H(t), AB7 class at the E4b endpoint | undetermined | undetermined |
| not-run tests | none | none |

Gate: G4 PASS (14 comparisons recomputed, 1 claimed win holds after Holm); G1, G2, G3, G5 PASS; G6 awaits the critic.

### Branch

WIN: no W(ETTh1, c) for c in {qwen_prompted_v2, re, tpe}. N-MECH: NR(ETTh1) is supported. Branch: **N-MECH**.
Two targets give two chances to reach N-MECH; the report says so.

### Fixed sentences, filled

- S-E4: none (no W against grpo_league_e4_from_src on either target).
- S-RL, ETTh1: "No difference was shown between version 2 and the same model without RL on ETTh1"
  (-0.0010 [-0.0074, +0.0057], 20 pairs).
- S-RL, ILI: "No difference was shown between version 2 and the same model without RL on ILI"
  (+0.0061 [-0.0007, +0.0133], 20 pairs).
- S-ILI: none.
- S-LOSS: "TPE's picks were better than version 2's on ILI (version 2 minus TPE, +0.0095 [+0.0038, +0.0156], 20 seed
  pairs; a rejection on the robustness table)".
- S-WC: none (the one W entry holds in the registered worst case).
- S-POW, attached to the non-rejections against RE (ETTh1, ILI) and TPE (ETTh1): "E4b cannot detect a difference of
  the size that separates random search, RE and TPE on this endpoint; a non-rejection against RE or TPE is expected
  whatever the method's merit and is not evidence of equivalence".
- S-REL, ETTh1: "Relabelling accounts for part of version 2's result on ETTh1: the same code without relabelling gave
  worse picks than version 2 there (version 2 minus that arm, -0.0252 [-0.0346, -0.0146], 10 seed pairs), a contrast
  with that arm, not a gain over the same model without RL, which version 2 did not show".
- S-NOREL, ILI: "The registered no-relabelling arm was not separated from version 2 on ILI, so nothing is credited to
  relabelling".
- S-RIV: none. S-DEC: none.
- S-COST: "Equal target epochs, source training not charged (A12); not equal compute (A6)". SU from zrun, by job (the
  arms of a shard ran in one job, so SU is not separable by arm; a deviation from section 5's "SU per arm", stated in
  the report): wave 1 ILI 230.19 and ETTh1 237.61, wave 2 ILI 134.92
  and ETTh1 135.75, smoke 6.99, PICK_E4B ILI 12.36 and ETTh1 63.78. T1-4 (break-even) is not done yet, so its sentence
  is omitted and the report says so.
- S-ATT: "E4b is the third registered attempt at RQ1 (E4, K4F, E4b); no correction is made across attempts".
- NR, ETTh1 (supported): "A registered arm trained on the source table as is kept the source table's normalization
  choice and gave worse picks than the same model without RL on ETTh1 (descriptive interval, no registered test)".
- NR, ILI (undecided): "A registered arm trained on the source table as is neither clearly showed nor ruled out the
  predicted negative transfer on ILI".
- M, ETTh1 (refuted): version 2 "moved the architect's normalization choice away from the target table's, relative to
  the same model without RL".
- M, ILI (undecided): version 2 "did not measurably move it".
- N1 (both tables undetermined): "the descriptive headroom audit cannot tell whether a near-perfect optimizer would have
  been detected".

### N-MECH abstract, filled

Title: "A Preregistered Negative Result for RL-Trained LLM Architects on Seeded Forecasting-Transformer Tables".

Can RL turn a small language model into an architecture optimizer that beats classical search at equal target-table
training epochs? We enumerated two tables of 2,368 parameter-capped PatchTST-style configurations for long-horizon
forecasting (ETTh1, ILI) with exact, unshuffled validation MSE. On them we compared a GRPO-trained Qwen2.5-1.5B
architect, the same model without RL, random search, regularized evolution, TPE, ASHA and a learned screen at equal
target-table training epochs (source training not charged). Every pick was retrained on fresh seeds and scored by
preregistered tests that an independent verifier re-scored. In the pick reseeds registered before E4b, no method beat
random search after Holm correction (0 of 82 tests), and the descriptive headroom audit cannot tell whether a
near-perfect optimizer would have been detected. The tables are flat near the top: 50 and 59 configurations lie within
one seed SD of the best, and the two rankings anti-correlate. In E4, policies trained on one table adopted its
normalization choice and, in a secondary registered test, searched the other table worse than the untrained model. A
registered arm trained on the source table as is kept the source table's normalization choice and gave worse picks
than the same model without RL on ETTh1 (descriptive interval, no registered test). A registered arm trained on the
source table as is neither clearly showed nor ruled out the predicted negative transfer on ILI. On ETTh1, where it is supported, the meta-learning memorization account
predicts this (1912.03820). A registered second version, which also relabels the source table by a random bijection in every
episode, moved the architect's normalization choice away from the target table's, relative to the same model without
RL, on ETTh1, and did not measurably move it on ILI. No difference was shown between version 2 and the same model
without RL on ETTh1 (version 2 minus that model, -0.0010 [-0.0074, +0.0057] validation MSE, 20 seed pairs) or on ILI
(+0.0061 [-0.0007, +0.0133]). TPE's picks were better than version 2's on ILI (version 2 minus TPE, +0.0095 [+0.0038,
+0.0156], 20 seed pairs; a rejection on the robustness table).
Against RE on both tables and TPE on ETTh1, E4b cannot detect a difference of the size that separates random search,
RE and TPE on this endpoint; a non-rejection against RE or TPE is expected whatever the method's merit and is not
evidence of equivalence. Relabelling accounts for part of version 2's result on ETTh1: the same code without
relabelling gave worse picks than version 2 there (version 2 minus that arm, -0.0252 [-0.0346, -0.0146], 10 seed
pairs), a contrast with that arm, not a gain over the same model without RL, which version 2 did not show; on ILI the
registered
no-relabelling arm was not separated from version 2, so nothing is credited to relabelling there. Relabelling also
removes what field names tell the model, which a secondary test found informative, so version 2's comparison with the
untrained model does not separate the two explanations. Equal target epochs, source training not charged (A12); not equal compute
(A6); Zaratan SU are reported by job in the report, because the arms of a shard ran in one job. E4b is the third registered attempt at RQ1 (E4, K4F, E4b); no correction is made across attempts. We release the
code, the run records and the headroom test.

### Report body, descriptive (no test; from results/e4b/analysis.json and summary.md)

- Instance-norm-on share of lookups, ETTh1 target: version 2 0.49, the same model without RL 0.31, random search 0.51,
  the no-relabelling arm 0.64. ILI target: version 2 0.51, random search 0.50, the same model without RL 0.47, the
  no-relabelling arm 0.42.
- On ILI, version 2 was descriptively worse than random search (+0.0065 [+0.0004, +0.0133], 20 pairs, sign-flip p
  0.067) and nominally
  worse than RE (p 0.020, not after Holm).
- Replication check (descriptive): E4's league arm re-run on Zaratan A100s minus E4's Modal deployments, ILI -0.0088
  [-0.0119, -0.0057], negative in 10 of 10 pairs; ETTh1 +0.0035 [-0.0237, +0.0327], negative in 6 of 10. On ILI,
  re-running the same registered arm on other hardware moved the endpoint about as much as the effects being tested.

## Critic's verdict on the result and the first filled draft, verbatim

Verdict: REVISE, conditional on the verifier's PASS on every input, including M and NR. The process and the branch hold. Four wording changes are required.

Process.
- Section 5 (b402985b, 17:32) and AB7 (0fb867ba, 17:45) were committed before PICK_E4B was fetched (0723545c, 17:50). Neither file changed afterwards.
- Addendum 4 (a84a4f86) came after the PICK_E4B rows were in the ledger but before any output existed. analyze builds the claims in memory and prints nothing before the crash point. The fix is 7 lines in the descriptive mechanism().
- Addendum 4 cannot change M or NR: every league2, norelabel2 and qwen_prompted_v2 run has full lookups (20, 10 and 20 runs counted on both targets). The script digest is 12b8f5fc, as recorded in STATE. docs/e4b_registration.json has not changed since addendum 2. Addendum 4 is legitimate, minimal and disclosed.
- No forking path. The predicted signs have been in the code since 9a98b347 (30 Nov) and follow from each table's instance-norm preference. The analysis used B7's less favourable comparator: against league_e4, M would hold on both targets by the means. N14's interval rule overrode analysis.json's mean-based as_predicted=true on ILI.
- One gap. The E4b search records, from which M and the NR share are computed, were committed at e62beff9 (16:10), before section 5 (17:21). Only the fresh-seed endpoint was blind when the framing rule was fixed. The rest rests on the session's word.

Branch. I recomputed every input from docs/claims/E4b.json and analysis.json.
- W(ETTh1, c) is false for qwen_prompted_v2, re and tpe.
- NR(ETTh1) is supported: share +0.337 [+0.276, +0.390] (predicted +) and row +0.0208 [+0.0109, +0.0295], both on the predicted side, 10 pairs. NR(ILI) is undecided because the row spans 0.
- M is refuted on ETTh1 and undecided on ILI.
- The only L is L(ILI, tpe). W(ETTh1, norelabel2) holds with WC true. No seeds are missing and no on-policy stops occurred.
- N-MECH is correct.
- Every number in the abstract traces to a committed file: 2,368 and 50/59 in REPORT_DRAFT.md, 0 of 82 in E4b_diagnosis.md, 1912.03820 with its URL in the novelty plan, SU in results/zaratan/*/zaratan_verify.json.

Your questions.
- S-REL overstates by implication. Version 2's ETTh1 result against the untrained model is a null, so "part of version 2's result" can only mean the contrast with norelabel2. The test is sound: exact sign-flip 6/1024, 9 of 10 pairs negative, Holm in the family of 6, worst case unchanged. But it is one rejection at 10 pairs on one table, in the third attempt.
- The M-sentence is coherent beside S-REL once S-REL is scoped. M compares lookups with the untrained model; S-REL compares picks with norelabel2. Descriptively, version 2's ETTh1 instance-norm-on share was 0.49, between the untrained model's 0.31 and norelabel2's 0.64, and next to random search's 0.51 (ILI: 0.51 against random's 0.50).
- On ILI only S-LOSS is a rejection, and it carries the robustness tag. Nothing else about ILI needs it.

Required changes:
1. S-REL, filled sentence and abstract.
   Old: "Relabelling accounts for part of version 2's result on ETTh1; on ILI the registered"
   New: "Relabelling accounts for part of version 2's result on ETTh1: the same code without relabelling gave worse picks than version 2 there (version 2 minus that arm, -0.0252 [-0.0346, -0.0146], 10 seed pairs), a contrast with that arm, not a gain over the same model without RL, which version 2 did not show; on ILI the registered"
2. Intervals. Section 5 says S-RL comes "with the interval", and rule 6 applies.
   Old: "No difference was shown between version 2 and the same model without RL on ETTh1 or on ILI. TPE's picks were better than version 2's on ILI (a rejection on the robustness table)."
   New: "No difference was shown between version 2 and the same model without RL on ETTh1 (version 2 minus that model, -0.0010 [-0.0074, +0.0057] validation MSE, 20 seed pairs) or on ILI (+0.0061 [-0.0007, +0.0133]). TPE's picks were better than version 2's on ILI (version 2 minus TPE, +0.0095 [+0.0038, +0.0156], 20 seed pairs; a rejection on the robustness table)."
   Make the same edit to S-LOSS in the filled-sentences list.
3. The abstract implies a loss to the untrained model that did not happen on either table.
   Old: "so a loss to the untrained model does not separate the two explanations."
   New: "so version 2's comparison with the untrained model does not separate the two explanations."
4. Add this new sentence to the report's E4b method paragraph and to the filled file's header: "The framing rule (docs/novelty_plan_2026-12-01.md section 5) and AB7 were committed after the E4b search records (e62beff9), from which the lookup shares behind M and the NR share are computed, and before the fresh-seed endpoint (PICK_E4B, 0723545c) existed; the predicted signs and N14's classes were registered on 30 Nov (9a98b347, 56783363)."

What a NeurIPS reviewer would say. They would credit the registration, the independent re-score and the wording discipline, then reject on informativeness:
- The endpoint cannot separate random search, RE and TPE (B6), and AB7 cannot tell whether even a near-perfect optimizer would have been detected.
- The tables are flat near the top and anti-correlated, so RL trained only on the source table is set up to fail on the target.
- There is one 1.5B LoRA policy trained for 60 GRPO steps.
- Version 2 was designed after E4 failed and is the third attempt, with no correction across attempts.
- The only rejection in version 2's favour is an ablation contrast at 10 pairs.
They would ask for a benchmark with measurable headroom, training on many tables, and a replication of the ETTh1 contrast.

Honest takeaway for the 3 Dec report: On two seeded PatchTST tables at equal target-table epochs, three registered attempts (E4, K4F, E4b) gave no RQ1 win for a GRPO-trained Qwen2.5-1.5B architect. In E4b, version 2 was not separated from the same model without RL on either table, and it lost to TPE on the robustness table. The one registered rejection in its favour is an ablation: on ETTh1, the same code without relabelling gave worse picks (10 pairs). So relabelling limited the harm seen without it; it did not add search skill. Descriptively, version 2's lookups were about as indifferent to instance norm as random search's. The endpoint cannot separate the classical searchers and the headroom audit is undetermined, so the answer to RQ1 on this benchmark is "no evidence of a gain", not "no gain".

Optional:
- Put the descriptive shares in the report body: ETTh1 0.49 against 0.31 (untrained), 0.51 (random) and 0.64 (no relabelling); ILI 0.51 against 0.50 (random).
- "Where supported, the meta-learning ..." could become "On ETTh1, where it is supported, the meta-learning ...", because "this" now follows the ILI clause.
- The NR wording "kept the source table's normalization choice" covers a 0.64 share. "Shifted its lookups toward" with the +0.34 interval is more exact.
- Report the E4-arm replication check on ILI: the A100 re-run minus E4's Modal deployments is -0.0088 [-0.0119, -0.0057], 10 of 10 pairs. Backend effects are as large as the effects being tested.
- In the body, say that on ILI version 2 was descriptively worse than random search (+0.0065 [+0.0004, +0.0133]) and nominally worse than RE (p 0.020, not after Holm).
- The title's "RL-Trained LLM Architects" generalizes beyond one small model. Consider "a Small RL-Trained LLM Architect".
- analysis.json does not record the analysis code's git hash (rule 7); only the commit message names a84a4f86. Cite the 12b8f5fc digest in the report.
- S-COST gives SU per job, not per arm as section 5 asks. State that deviation in the report.
- The inputs table says the units are validation MSE, but the M and NR share rows are shares.

I edited and committed nothing. I opened no test rows, results/final or vault.

## Critic's re-review, verbatim (E4b section)

Applied in the next commit: changes 1 to 4, the optional ILI shares and p 0.067, and the optional full re-score of
every PICK_E4B row behind the ETTh1 rejection (58 of 58 rows, worst gap 3.9e-08, results/verify/E4b/
rescore_etth1_attribution.json). scripts/e4b_report.py now reads a Holm rejection against version 2 as the
comparator's, with a test; docs/E4b_REPORT.md was regenerated and was never committed in its earlier form.

Verdict: REVISE. Your four earlier changes are in the filled framing word for word: S-REL in the list and the abstract, the intervals on S-RL and S-LOSS, "version 2's comparison with the untrained model", and the new header sentence. The optional changes you applied are correct. 12b8f5fc is the digest of scripts/e4b_analysis.py at a84a4f86 and at HEAD. The per-job SU add up to zrun's E4b total of 821.59. The units note matches the registered endpoint, and the shares match E4b_REPORT.md. Branch N-MECH, the gates and the inputs hold. Four things still need fixing, and the first is my own sentence.

1. The sentence I required last time is false for ILI. zrun fetched and parsed the 352 ILI pick records at 16:51 ET (/Users/diyap/leaguetst_zaratan/verify_log.md; fetch lock 16:44). That was before section 5 (7c9049e0 at 17:21, b402985b at 17:32). The ETTh1 fetch (17:42 to 17:49) did come after section 5. I withdraw "Section 5 and AB7 were committed before PICK_E4B was fetched". Replace the sentence in the header (line 13) and add it to the E4b section of docs/REPORT_DRAFT.md, where it is still missing. Add "Two targets give two chances to reach N-MECH" there as well.
   Old: "The framing rule (docs/novelty_plan_2026-12-01.md section 5) and AB7 were committed after the E4b search records (e62beff9), from which the lookup shares behind M and the NR share are computed, and before the fresh-seed endpoint (PICK_E4B, 0723545c) existed; the predicted signs and N14's classes were registered on 30 Nov (9a98b347, 56783363)."
   New: "The framing rule (docs/novelty_plan_2026-12-01.md section 5, final at b402985b, 17:32 ET) was committed after the E4b search records (e62beff9), from which the lookup shares behind M and the NR share are computed, and after zrun had fetched and parsed the ILI pick records (16:51 ET; no value printed, and the session states none was read), but before the ETTh1 pick records were fetched (17:42 to 17:49 ET) and before any PICK_E4B row entered the ledger (0723545c, 17:50 ET); AB7 (0fb867ba) reads no PICK_E4B record; the predicted signs and N14's classes were registered on 30 Nov (9a98b347, 56783363)."
2. The uncommitted docs/E4b_REPORT.md contradicts S-LOSS. The cause is in scripts/e4b_report.py: sentences() turns every non-win into "no difference shown", so it misreads a Holm rejection against version 2. Handle that case for every comparator (rejected_after_holm with low > 0), add a test, regenerate the file, and change "addenda 1 to 3" to "addenda 1 to 4". Do not commit the current file.
   Old: "On ILI (the robustness table, A11), league2 against TPE: +0.0095 [+0.0038, +0.0156], no difference shown, which is expected whatever the method's merit (power.json) and is not evidence of equivalence."
   New: "On ILI (the robustness table, A11), league2 against TPE: +0.0095 [+0.0038, +0.0156], a Holm rejection in TPE's favour (a rejection on the robustness table)."
3. The body reports only one table and uses a causal label. (I suggested the ILI-only wording last time.)
   Old: "- Backend check on ILI: E4's league arm re-run on the Zaratan A100 minus E4's Modal deployments, -0.0088 [-0.0119, -0.0057], 10 of 10 pairs; backend effects are as large as the effects being tested."
   New: "- Replication check (descriptive): E4's league arm re-run on Zaratan A100s minus E4's Modal deployments, ILI -0.0088 [-0.0119, -0.0057], negative in 10 of 10 pairs; ETTh1 +0.0035 [-0.0237, +0.0327], negative in 6 of 10. On ILI, re-running the same registered arm on other hardware moved the endpoint about as much as the effects being tested."
4. The header still says work is pending. Old: "Pending: the verifier's independent re-score of every input below and the critic's check." New: "The verifier re-scored every input below (results/verify/E4b/README.md, PASS)."

Optional: give the ILI shares of the untrained model (0.47) and the no-relabelling arm (0.42) beside 0.51 and 0.50. Put sign-flip p 0.067 beside the "worse than random search" row. Re-score every PICK_E4B row behind the ETTh1 rejection, since G2 sampled 115 of 748.

## Critic's final check of the round-2 fixes, verbatim

Its non-blocking notes were handled in the same commit as this record: the handoff's disclosure line aligned with the
header; the docstring of scripts/e4b_report.py says "addenda 1 to 4"; the test now exercises the untrained-model loss
branch; the SU-by-job and T1-4 statements, and the ETTh1 no-relabelling rejection in the registered readings, are
listed in docs/HANDOFF_2026-12-01.md for the 3 Dec report.

Verdict: ACCEPT

I checked these myself, read-only. I edited and committed nothing, and I opened no test rows, results/final or vault.

1. Change 1 holds. My "New" sentence appears exactly once in the header of docs/verdicts/E4b.md and once in the E4b section of docs/REPORT_DRAFT.md (compared with whitespace normalized). The old "before the fresh-seed endpoint existed" wording is gone from both. "Two targets give two chances to reach N-MECH" is in the draft. I ran report.e4b_section() alone, because test_section() would read results/final, and its output appears verbatim in the draft. The times check out: commits e62beff9 16:10, b402985b 17:32, 0fb867ba 17:45 and 0723545c 17:50. In zrun's log the ILI picks were fetched at 21:51:58Z (16:51 ET) and ETTh1 at 22:49:40Z (17:49 ET).
2. Change 2 holds. loses() is exactly section 5's L: a Holm rejection with low > 0. It is applied to the untrained model, E4's arm, RE and TPE. I fed it a synthetic case where every comparator rejects on both targets, and all eight readings came out on the comparator's side, with the robustness tag on ILI only. tests/test_e4b_analysis.py passes, 13 of 13, the new test included. docs/E4b_REPORT.md is byte-identical to a fresh regeneration I wrote to scratch. Its ILI TPE line is my exact text and it says "addenda 1 to 4". No other line misreads a test: every "no difference shown" has rejected_after_holm false.
3. Changes 3 and 4 hold. The replication check gives both tables with my exact text, and the numbers match the descriptive rows (-0.0088, 10 of 10; +0.0035, 6 of 10). "The verifier re-scored every input below (results/verify/E4b/README.md, PASS)." is in the header, and no "Pending" is left.
4. The optional items hold. The ILI shares 0.47 and 0.42 and sign-flip p 0.067 match E4b_REPORT.md. The re-score JSON says 29 configs, 58 of 58 rows, worst gap 3.87e-08, none over 1e-6. The script selects exactly the picks behind the test: seeds 0 to 9, which are the test's seeds, and budgets 25 and 50. I re-derived the 29 picks from the stored traces with my own reader and got the same set. Those picks reproduce the test's a_values and b_values with zero difference, and they have only seeds 4001 and 4002.
5. Section 5 and the never-use list still hold. The abstract follows N-MECH's slot order (the fills are at lines 76 to 110 of the verdict file). The banned terms appear only as section 5's required "not equal compute" and as internal "win" labels on the ETTh1 attribution row, not in the abstract.

Not blocking:
- docs/HANDOFF_2026-12-01.md lines 18 to 19 still say "only the fresh-seed endpoint was blind when the rule was fixed". For ILI that now rests on the session's word, so align it with the header.
- The abstract says SU are "reported by job in the report", and section 5 says the report states that T1-4 was omitted. REPORT_DRAFT.md has neither yet; the 3 Dec report must.
- The new test does not exercise the untrained-model loss branch.
- The docstring of scripts/e4b_report.py still says "addenda 1 and 2".
- The registered readings in E4b_REPORT.md leave out the ETTh1 no-relabelling rejection; it appears only in the table.
