# Critic's verdict: PICK_E4B (E4b pick reseeds at fresh seeds 4001 and 4002, Zaratan MIG 1g.5gb)

Ledger item PICK_E4B: 748 rows appended at 0723545c from zrun jobs rl-20261201-162618-pick-ILI (Slurm 24375701) and
rl-20261201-161944-pick-ETTh1 (Slurm 24375700), code a91b2fda. Verifier: gate G2 re-scored 115 rows, worst gap 3.6e-08
(results/verify/E4b/gates_PICK_E4B.log); every one of the 58 rows behind the ETTh1 attribution rejection re-scored,
worst gap 3.9e-08 (results/verify/E4b/rescore_etth1_attribution.json). Checkpoints are kept out of git
(results/runs/PICK_E4B/**/*.pt in .gitignore) and stay on this machine and on Zaratan.

Critic's final verdict, verbatim:

Verdict: ACCEPT
Checks I ran with my own script, on the ledger and the registered run folders:
- Rows: 748 in total, 176 ILI and 198 ETTh1 configs, each at seeds 4001 and 4002. No duplicates, and every config_id matches its model_config.
- Registered pick rule: I took the incumbents at 750 and 1,500 epochs from all 180 registered runs per target (11 arms, no seed missing, no run without an incumbent). They give exactly the 176 and 198 listed ids. Every pick has both seeds, and there are no extra rows.
- N9 (one device type): all 748 rows ran on "NVIDIA A100-SXM4-40GB MIG 1g.5gb" (cuda), in two zrun MIG arrays of 40 and 8 tasks. analysis.json lists one device per target.
- Provenance: git a91b2fda in every row. The training recipe is identical to E1's per dataset (beta1 0.95, epoch-1 factor 0.04, official schedules). best_val_mse is the exact validation MSE, not the drop_last value. No row diverged.
- zrun: PASS on both jobs; 704 and 792 checkpoint and per-window hashes match. SU 12.36 and 63.78; E4b total 821.59 of 1,400 (K-E4b-3).
- K-E4b-4: picks finished 1 Dec 16:29 to 17:39 ET and were appended at 17:50 ET. The last deployment ended 30 Nov 15:28 ET. Both deadlines are met.
- G2 (verifier): 115 rows re-scored, worst gap 3.6e-08.
Not blocking: commit a91b2fda says "the 80 registered runs per target", but the picks come from all 180 runs (80 E4b plus 100 existing), as the prereg requires. Record in docs/STATE.md that the ILI pick records were on disk from 16:51 ET.
