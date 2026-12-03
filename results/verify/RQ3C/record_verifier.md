# RQ3C record: independent verifier, 2026-12-03 (HEAD 7b84844f). Verdict: PASS

No tracked file changed; only data/trainval opened, through leaguetst.eval.rescore.validation_windows.

1. Provenance (check12.py): the 80 RQ3C ledger rows (lines 11837 to 11916) equal the job's ledger_rows.jsonl row for
   row (plus appended_at, which leaguetst/ledger.py adds to every row); git_hash 40a6d054 (A35 addendum 3, an ancestor of
   HEAD; leaguetst/ and configs/ unchanged since) in all 80; every source names job24405724_<task> with task k mapped to
   horizon H[k % 4] and seed block k // 4 as registered; gpu MIG 1g.5gb; training equals E6's ETTh1 dict; the bridge
   config equals E6 patchtst42's and revin_off differs only in instance_norm; 2 arms x 4 horizons x seeds 2021 to 2030,
   each once, 100 epochs, 0 diverged.
2. Files (check12.py): all 240 files exist; all 160 digests equal the rows; per-window lengths 2785, 2689, 2545, 2161;
   largest per-window-mean gap to val.mse 2.5e-8; val.mse equals best_val_mse in all 80 rows; zaratan_verify PASS.
3. Independent torch re-score (check3.py): seed 2025, each arm at each horizon, leaguetst PatchTST on CPU, float32,
   strict state-dict load: largest gap to val.mse 1.65e-8; largest per-window gap to the saved file 7.1e-7.
4. Report section "RQ3C (A35)" (check45.py): every printed number reproduced from the ledger, 0 mismatches; the section
   reads val.mse, identical to best_val_mse for all 160 rows involved.
5. E6 arms table, RQ3C rows (check45.py): all 8 rows match (mean, SD, epoch-30 columns).

Defects: none.
