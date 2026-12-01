# AB7 part 1 (a) to (c): independent verifier re-score, 1 Dec 2026

Verdict: PASS. The verifier rebuilt AB7 part 1 (a) to (c) from the registration in docs/prereg_ablations.md (Amendment
AB7 and its dated note) before reading scripts/ablations/headroom.py. Every point estimate, interval end and class
matches results/ablations/AB7-headroom.json (largest difference 2.2e-16). The classes ("undetermined" on both tables at
budgets 25, 50 and their mean, primary and sensitivity) also hold at 90% and 99% intervals, with the exact table SD and
with the bootstrap draw order reversed.

Notes from the verifier:
* headroom.py reads the ledger through read_rows, which parses every line with json.loads, PICK_E4B rows included, and
  then drops rows by item; its test proves no field other than item is used. So "never reads a PICK_E4B row" holds in
  the "item field only" sense, not literally. The verifier's own reader (safe_ledger.py) skips such lines before
  parsing.
* The code does not assert the E3b "same recipe"; the verifier checked it by hand (one recipe per table, equal to E1's).

Files: verify.py, safe_ledger.py, compare.py, checks.py (the verifier's code), verify_out.json (its output).
