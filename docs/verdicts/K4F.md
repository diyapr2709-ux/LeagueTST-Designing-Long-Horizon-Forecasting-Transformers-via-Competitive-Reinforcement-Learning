# Critic's verdict: amendment A33 (K4 fallback, Qwen as RE's mutation step), 2026-11-28, before any run

Reviewed: A33 (docs/PLAN.md), leaguetst/architect/qwen_re.py, scripts/qwen_re.py, tests/test_qwen_re.py,
the scripts/picks.py FALLBACK_METHODS family. Read-only; no model loaded; no test row opened.

## First review: REVISE (five required changes, all applied before the commit)

1. Random-stream wording: the pairing shares only the initial population and the oracle's seed draws (A33 text replaced).
2. What counts as the fallback failing: no Holm rejection is a negative RQ1 result, not a failed fallback; it fails only if no table completes 10 seeds by the deadline (added).
3. Rule 6: verifier re-score of the K4F runs and PICK rows before any claim; paired bootstrap over search seeds 0 to 9, seed as block (added).
4. A non-rejection is "no difference shown" with the interval (added).
5. Code: a parsed answer outside the allowed children is not used; it goes to RE's mutation and counts as a fallback; test added.
Optional applied: MutationLog.reasons filled and written to records.

## Re-check (verbatim)

All five required changes are in place. The 20 tests in tests/test_qwen_re.py and tests/test_replay.py pass, including the new seen-child test. [...] One trivial point, no change needed. If the loop rejected a child the mutator had marked "model child", that call would be filed under "model child" in `reasons` while counting as a fallback. For `QwenMutator` this cannot happen: its options already exclude seen configs, and every option is a known config. A33 can be registered and launched as is.

Verdict: ACCEPT

# Critic's verdict: K4F result (A33), 29 Nov (verbatim)

Reviewed after the runs, the picks and the verifier's re-score (results/verify/K4F/, VERDICT PASS). Read-only; no test row opened, no model loaded, no GPU used; the critic's checks were in the session scratchpad (critic_K4F/).

## Findings

Blocking: none.

Non-blocking
1. Registration followed: seeds 0 to 9 per table, every run within 3000 epochs, first 20 charges equal RE's at every seed, every model child one unseen field from its parent, one fallback (ETTh1 seed 9, charge 95, never an incumbent). All other analysis keys equal 94b7f806. Addendum 1 was committed one second before batch 3; the aborted 21:28 list held only GRPO's five left-out budget-100 ids (checked), no values, and RE's cells were already complete, so neither touches the test. Gap: A33 wants "mixed backend: search on MPS" on every qwen_re number; report.py prints one section line. Label the qwen_re row and the fallback line.
2. Power: paired intervals are 0.76 to 1.44 pooled seed SD wide (ETTh1), 0.95 to 1.13 (ILI); the 80% detectable difference under Holm-3 is about 1.1 to 1.3 and 0.8 to 0.9 SD, no smaller than the best-to-worst spread of all non-transfer methods. At budget 25 only about 6 (ETTh1) and 14 (ILI) children exist, most incumbents come from the shared population and 4 and 5 pairs tie: @25 barely tests mutation. The point estimate changes sign between unpaired and paired in 3 of 6 cells. t intervals also contain 0. "No difference shown" is right; nothing stronger is.
3. Threats: MPS values enter 4 of 30 qwen_re cells (ETTh1), 1 of 30 (ILI), none of RE's; dropping or replacing them by E1 means leaves every p above 0.23. Hibernation inflates wall time only (keep K4F seconds out of cost tables). The dirty hash is provenance only (re-scored within 1.3e-8). The shared population makes the unpaired test conservative.
4. Process: G6 passes on the registration's ACCEPT and G4 has no K4F claims file, so no gate checks this result; rule 6 rests on 10 seeds, the paired search-seed bootstrap and the verifier's PASS. Append this verdict to docs/verdicts/K4F.md, commit results/verify/K4F/ with the PLAN and ISSUES edits, log the outcome in STATE, and close the "open until batch 3" ISSUES row when the draft is regenerated.

## Gates

K4F: all six PASS (G1 314 passed, 4 skipped, MPS test deselected, tree carrying another session's uncommitted E4 edits; G5 10 runs per table within 3000 epochs; G6 on the registration verdict). PICK: all six PASS (G2 127 rows re-scored, worst gap 3.3e-8; G6 on PICK.md's batch-1 ACCEPT).

## Wording

May use: "K4 failed: league GRPO did not beat prompted Qwen or RE on median fresh-seed MSE. Its registered fallback, base Qwen2.5-1.5B as RE's mutation step (qwen_re, 10 search seeds, mixed backend: search on MPS), showed no difference from RE at budgets 25, 50 and 100 on either table: no Holm rejection, and every paired interval over search seeds contains 0. The test detects only large differences, and at budget 25 the shared initial population dominates. RQ1 is answered negatively on this benchmark at equal training epochs." Descriptive K4 reading: "qwen_re's medians fall on both sides of RE's; league GRPO's medians are above both at budgets 25 and 50."

May not use: "qwen_re matches, equals or is as good as RE"; "the LLM does not help evolution"; "qwen_re improves RE on ILI" (unpaired means, or in-table ILI regret, which K7 rules out and A33 never tested); qwen_re beats or trails prompted Qwen (untested; A10 against MPS); "equal compute" (A11); any GRPO conclusion from qwen_re; "the fallback failed" or "rescues RQ1". SD-unit numbers come from report.py, not this verdict.

## Verdict

The fallback ran as registered; the verifier's independent re-score reproduces every incumbent, p value, Holm decision and interval, and nothing I checked could move the registered test. The result is a low-power non-detection, correctly worded as "no difference shown" and correctly a negative RQ1 result, not a failed fallback. Accepted with the label, record-keeping and wording limits above.

Verdict: ACCEPT
