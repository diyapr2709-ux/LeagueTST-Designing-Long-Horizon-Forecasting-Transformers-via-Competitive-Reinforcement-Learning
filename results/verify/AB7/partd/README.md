# Independent verification: results/ablations/AB7-partd.json and .md

Verdict: **PASS WITH FIXES**. Every number is reproduced. The fixes are text only: limits the note requires are
missing from the output, two threshold calls depend on Monte Carlo noise, and one rationale sentence in the note is
wrong.

Built from the note text and the shared harness only; the builder's script and tests were not opened. Code:
`verify.py`, output: `verify_out.json` (about 85 s). Monte Carlo uses its own seeds (`default_rng([20261208, ...])`),
4,000 experiments per cell and 100,000 relabellings or sign flips per test.

## Deterministic (105 checks, all pass, max abs diff 0)
- E3 harness: replaying the full 3-seed ILI table at seeds 0 to 29 matches the committed random traces up to 1,500
  epochs (0 mismatches). Committed noise_sd is 0.
- (d) `pool_values` for 3 held seeds, 3 endpoints and 1,000 seeds; random_pool; fallback_picks (0); near-oracle
  n/mean/SD for top 24/59/118; advantages; noise-free pool mean/SD: all exact (diff 0.0).
- (x) comparator_values and summaries for random, TPE, RE and ASHA on both tables; random's raw values equal
  AB7-headroom.json `mean_25_50`; near-oracle mean/SD/n; expected_advantage_sd at every pi: all exact.
- Rules: level 0.05/22; top_n is 24, 59, 118; seeds_needed_80 and pi_needed_80 each match the JSON's own grid
  (0 mismatches); held-seed mean/min/max are consistent.
- The .md: all 19 table rows regenerate from the JSON exactly.

## Monte Carlo: 0 cells flagged (rule: max(0.035, 3 SE))
- The largest gap is (d) q=1%, mean endpoint, n=30, first step. Theirs: 0.2238. Mine: 0.2383. Pooled over 4
  independent runs (16,000 experiments per held seed), mine is 0.2409. That is +0.017, about 3 binomial SE, mostly
  from held seed 2022 (0.303 against 0.334). It is not flagged, and the same experiments at @25 and @50 agree to 0.002.
- Calls that sit on the 0.80 edge:
  - (x) ILI primary pi=0.8 against TPE: theirs 0.807, mine 0.8001 over 4 runs. So "pi for 80% vs TPE = 0.8" could as
    easily be 0.9.
  - (d) q=1% mean n=150: 0.7973 (mine 0.7974). "Seeds needed = 200" holds, but only by 0.003.

## Deviations and wording
1. The note says limits are "stated with the output". The JSON and .md omit: single-seed near-oracle values (E3b seed
   3001 on A10) or E6's optimistic reading; the two-point policy model; no pairing gain; that the joint power is an
   **upper bound** on the sequence's power; and that this is not the item-13 registration. The .md heading "Power of
   all four classical steps jointly" should carry "upper bound".
2. The rationale in note (4), "the other 21 tests do not reject, which is what E3 found", is not what
   docs/claims/E3.json shows. Holm over its 22 p-values rejects 2 tests: tpe vs random @50 (p 0.00111) and
   qwen_prompted vs tpe @25 (p 0.00155). E3's claims were withheld by K7, not by Holm. 0.05/22 is still the strictest
   level, so the power figures are conservative.
3. "Best config's value at seed h" was implemented as the minimum over configs at h (plateau.holdout_curve's
   reference). Using the table's best_id would move every value by 0.33, 0.56 or 1.91 SD, but no power or advantage
   would change.
4. The .md reports none of the (d) side readings: the last step, e3_seeds_only and noise_free. They are in the JSON.
