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
