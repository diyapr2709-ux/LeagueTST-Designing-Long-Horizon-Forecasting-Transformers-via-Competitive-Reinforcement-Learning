# Critic verdict on docs/novelty_plan_2026-12-01.md, section 5 and AB7 (1 Dec 2026, before E4b is read)

Reviewed: the judge's draft (scratchpad copy, before the commit). Every required change below was applied mechanically
before the commit, with one adjustment checked against docs/e4b_registration.json: claim names carry no trailing " E4b"
(the registered names end in "fresh@25+50"). The optional suggestions on S-POW (B6 text verbatim), S-E4 (B3 caveat),
devices, the K = 1 cap, the two-targets note, the Welch label and the T2 item 6 count were applied too. Line numbers
refer to the draft. A re-review of the committed file follows.

Critic's final verdict, verbatim:

Verdict: REVISE. The branch order (Gate, then WIN, then N-MECH, then N-PLAIN) is exhaustive and mutually exclusive. WIN needs an ETTh1 claims_win against qwen_prompted_v2, re or tpe, which agrees with B3, B4 and G4. Nothing adds an arm, seed or test to E4b. Twelve of the spot-checked quotes match their files: 0 of 82, 0.01 against 0.45, Spearman -0.21, +1.59 [+1.28, +1.90], 0.0132 and 0.009787, 50 and 59, 2,368, CC BY-ND 4.0, 48 SU/h, about 7 SU. Four problems block the commit:
- The WIN abstract claims "the first two attempts gave no registered gain". docs/claims/E4.json has two claims_win entries, E4 league against portfolio_from_ILI on ETTh1 at 25 and 50.
- M and NR choose the branch, but G4 does not recompute them, and mechanism_predictions needs only 2 pairs (rule 6 needs 5).
- Y and the X sources need judgement calls. ST-power.json mixes raw MSE, SD units and Spearman rows, and results/e3b/*.json holds summaries only.
- Several registered tests (none2, decoding, a norelabel2 loss) and the ILI wording have no fixed sentence.
Line numbers (L) refer to the plan file. Mirror changes 15 to 18 into the uncommitted AB7 draft at docs/prereg_ablations.md L858-901.

Required changes (old -> new):
1. L211: "all from the registered `analyze` output after G4 PASS and the verifier's agreement." -> "all from docs/claims/E4b.json and results/e4b/analysis.json after G4 PASS and the verifier's independent re-score of every input below, including M and NR, which G4 does not recompute."
2. L213: "`claims_win` for "grpo_league2_from_src vs c", for c in {qwen_prompted_v2, re, tpe, grpo_league_e4}." -> "`claims_win` of the entry "<t> T<h> grpo_league2_from_<src> vs <c> fresh@25+50 E4b", c in {qwen_prompted_v2, re, tpe, grpo_league_e4_from_<src>, grpo_none2_from_<src>, grpo_norelabel2_from_<src>}; W(t, dec) is that of "<t> T<h> qwen_prompted_v2 vs qwen_prompted fresh@25+50 E4b"."
3. L214: "Holm-rejected with league2's mean higher." -> "the same entry with `rejected_after_holm` true and `paired_interval.low` > 0 (rule 6 interval, as for W)."
4. L215: "W or L for the attribution test against grpo_norelabel2_from_src." -> "W, L or neither for c = grpo_norelabel2_from_<src>."
5. L217: "`mechanism_predictions`." -> "`mechanism_predictions` (analysis.json targets.<t>): supported if predicted_sign is "+" and low > 0, or "-" and high < 0; refuted if the reverse; undecided otherwise, if the key is absent, or with fewer than 5 seed pairs (rule 6)."
6. L220: "undecided otherwise." -> "undecided otherwise or with fewer than 5 pairs. Predicted side: predicted_sign of "grpo_norelabel2_from_<src> minus qwen_prompted_v2" for the share; paired_interval.low > 0 for the row "<t> T<h> grpo_norelabel2_from_<src> vs qwen_prompted_v2 fresh@25+50"."
7. L221: "- WC: `worst_case.win` for each test used." -> "- WC(t, c): `worst_case.win` of a W entry; it fails when false and never changes the branch."
8. L226: "The paper uses N-PLAIN without the E4b clause." -> "The paper uses N-PLAIN, with the E4b block, the NR sentences and the M-sentence replaced by "E4b did not pass its gate and is not reported"; S-ATT stays."
9. L235: "from t's result against qwen_prompted_v2. W:" -> "from t's result against qwen_prompted_v2 (on ILI, W is S-ILI prefixed "Under version 2's decoding,", B4). W on ETTh1:"
10. L240: "- **S-ILI**: "On the robustness table (ILI) alone," -> "- **S-ILI**, for c in {qwen_prompted_v2, re, tpe}: "On the robustness table (ILI),"
11. L250: "registered tests detect, so the headroom existed and no method reached it"" -> "registered test detects at 80% power (descriptive, post hoc audit)"". L251: "so no method could have produced a" -> "so even a near-perfect optimizer would have had under 80% power for a". L252: "registered win at these budgets"" -> "registered rejection at these budgets (descriptive, post hoc audit)"". The old wording made claims, but AB7 says no claim rests on it, and AB7 reads no E4b value.
12. L255: "toward the target table's" if" -> "toward the target table's, relative to the same model without RL" if"
13. Insert after L248:
"- **S-NOREL**: if L(t, grpo_norelabel2_from_<src>): "The same code without relabelling gave better picks than version 2 on t"; if neither W nor L: "The registered no-relabelling arm was not separated from version 2 on t, so nothing is credited to relabelling".
- **S-RIV** (B5): if the league2 vs none2 entry has rejected_after_holm true: "On t, adding four strength-weighted earlier configs to the rank pool changed the picks"; else nothing.
- **S-DEC**: if W(t, dec): "For the untrained model, version 2's decoding gave better picks than E4's on t (mixed LLM backend)"; if L, the reverse; else nothing.
- **NR sentence**, per target: supported: "A registered arm trained on the source table as is kept its normalization choice and gave worse picks than the same model without RL on t"; refuted: "... did not show the predicted negative transfer on t, so the diagnosis's first hypothesis is refuted there"; undecided: "... neither clearly showed nor ruled out the predicted negative transfer on t".
- **E4b block**, in every branch and in this order: S-E4 with S-RL per target, S-ILI, S-LOSS, S-WC, S-POW, S-REL or S-NOREL, S-RIV, S-DEC, S-COST, S-ATT. On ILI every rejection sentence adds "(a rejection on the robustness table)" (B4)."
14. Abstracts:
   - L258: ""Relabel, Then Reinforce: A Preregistered Test" -> ""A Preregistered Test". The old title credits relabelling and RL even when W(ETTh1, norelabel2) or W(ETTh1, qwen_prompted_v2) is false.
   - L266: "[each c with W(ETTh1, c)]" -> "[each c in {RE, TPE} with W(ETTh1, c); if none, ETTh1's S-RL instead]". This stops grpo_league_e4 from being listed against B3.
   - L268: "[S-ILI or ILI's S-RL.] [S-REL, or: "The" -> "[The E4b block.] [NR sentence for each target.] [N1.]". Delete L269 and L270, which carry the false "no registered gain" clause.
   - L274: ""Learned the Wrong Landscape: A Preregistered" -> ""A Preregistered". The old title is the banned "E4 failed because" in another form.
   - L278: "training budgets? We" -> "target-table training epochs? We".
   - L281: "learned screen at equal training epochs." -> "learned screen at equal target-table training epochs (source training not charged)."
   - L282 and L84: "In the registered pick reseeds," -> "In the pick reseeds registered before E4b,".
   - L285: "The RL architect failed in a measurable way: policies" -> "In E4, policies".
   - L287-288: from "A registered arm" through "(1912.03820)." -> "[NR sentence for each target]; where supported, the meta-learning memorization account predicts this (1912.03820)." The old text reported only the targets where NR was supported.
   - L290: "S-ILI; S-LOSS]." -> "S-ILI; S-LOSS; S-WC; S-POW; S-REL or S-NOREL; S-RIV; S-DEC]."
   - L291: "[S-COST.] We" -> "[S-COST.] [S-ATT.] We".
   - L296: ""No Registered Gain from" -> ""No Registered Win from". N-PLAIN can hold ILI or league_e4 rejections.
   - L299-301: replace the quoted "A registered arm ... there." with "[NR sentence for each target.]"
   - L301: "the S sentences, S-COST and the" -> "the E4b block and the".
15. L136: "(item PICK only, seeds 4001 and 4002)" -> "(item PICK only, seeds 4001 and 4002; E3 random search seeds 0 to 29, picks at budgets 25 and 50 by scripts/picks.py's rule)". L137: "(results/e3b/*.json, same recipe)" -> "(ledger item E3b, seed 3001: the 5 configs with the lowest E1 Table.true_value among the 64 with an E3b row; same recipe)".
16. L138: "best value in epochs 1 to 30 over 10 seeds (results/e6/)" -> "the mean, over its E6 seeds other than 2021 to 2023 (the seeds that selected it), of each seed's lowest val_curve value in epochs 1 to 30 (ledger item E6)". L141: "blocks = search seed (random) and config or seed (oracle)." -> "resampling random search's seeds and, independently, the 5 configs (primary) or the E6 seeds (sensitivity)."
17. L143: "results/ablations/ST-power.json and results/e4b/power.json (pre-run). Both give ranges." -> "at the E4b endpoint, the range of detectable_primary_n20_sd_units over the six pairs of results/e4b/power.json[<t>].pairs (the range docs/REPORT_DRAFT.md prints); at budget 25 or 50, the range of detectable_80 divided by the pooled seed SD over the ST-power.json rows "<t> picks: <m> vs random @<b>". No other row enters."
18. T0-3. L159-160: "E4b: `source_epochs` from `analyze`" -> "E4b: targets.<t>.source_epochs of results/e4b/analysis.json, read only after T1-1". L162: "each arm's registered paired difference against random search (E4b: the descriptive rows), labelled" -> "from that file only, the rows "<t> T<h> grpo_league2_from_<src> vs random fresh@25+50" (advantage = -mean_diff) and "<t> T<h> random vs grpo_league_e4_from_<src> fresh@25+50" (advantage = +mean_diff), over the pooled seed SD; none2 and norelabel2 have no registered row against random and get none; labelled". L165: ""below break-even at every K" if no interval's upper end of the advantage over random reaches" -> "per arm and target, "below the in-table break-even at every K (different endpoints, descriptive)" if the upper end of its advantage interval is below the mean over b in {25, 50} of".

Optional:
- S-POW: use B6's registered text exactly, as in docs/REPORT_DRAFT.md L287. That text says "cannot detect a difference of the size that separates"; the plan's quoted version is paraphrased. Add B3's caveat to S-E4: "expected to reject even if version 2 only returns to the untrained model's behaviour".
- X mixes PICK cuda and mps rows. E3b on ILI has bias_ok false, a live-minus-table gap of about +0.43 SD. Report the devices.
- At K = 1, Delta* needs random replays of about 290 to 374 full-run equivalents beyond budget b (E4 D1). State the harness cap.
- Two targets give two chances to reach N-MECH; say so. The +1.59 SD interval is a Welch t interval, not a paired block bootstrap; label it in the abstracts.
- T2 item 6: "4,736" is not in docs/prereg_E4b.md. ETTh1's top 100 already have seeds 2022 and 2023 (PLAN E1), so the count is 2,268 x 2 = 4,536.
