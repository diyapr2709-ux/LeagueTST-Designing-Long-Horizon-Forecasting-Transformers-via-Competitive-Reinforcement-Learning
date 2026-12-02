# E4b: independent verifier re-score, 1 Dec 2026

Verdict: PASS. The verifier's code imports nothing from leaguetst or scripts. It reads the E1 and PICK_E4B ledger rows
and the registered run folders, and rebuilds every run's incumbent trace from its charges and the E1 table; the traces
equal the stored ones for every registered run, asha included. All 14 registered tests match docs/claims/E4b.json and
results/e4b/analysis.json (largest difference 6.9e-18); all 22 descriptive rows reproduce; the mechanism means match
exactly. Branch of docs/novelty_plan_2026-12-01.md section 5, from the verifier's own numbers: N-MECH. No seed failed,
went missing or was retried, so every worst case equals its main test.

Notes:
* analysis.json pairs mechanism seeds in shard-file order (0, 1, 10 to 19, 2 to 9), which moves the share bootstrap
  bounds by at most 0.002 against numeric order; no class changes (logged in docs/ISSUES.md).
* Addendum 4 (addendum4_check.py): the old and new mechanism() give identical output on the 20 arms with full lookups;
  the old one fails only on asha. No registered test calls mechanism().
* Gates (gates_wrapper.py runs scripts/gates.py unchanged, pointing G2's re-score at the main checkout's data/trainval,
  whose manifest is identical; the re-score checks each CSV's sha256): PICK_E4B G1 to G5 PASS, G2 re-scored 115 rows,
  worst gap 3.6e-08; E4b G1 to G5 PASS. G6 needs the critic's ACCEPT for both.
* Draft gaps found and fixed before the critic's re-review: SU are per job, not per arm (stated as a deviation); the
  abstract's ILI NR sentence restored to its fixed wording; the abstract's S-RL intervals added.

Files: rescore.py, rescore.json, branch.py, addendum4_check.py, addendum4_check.json, gates_wrapper.py,
gates_PICK_E4B.txt, gates_E4b.txt (gate logs; final runs in gates_*_final.txt), verify_out.json.
