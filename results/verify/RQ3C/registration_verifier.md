# RQ3C registration (A35): independent verifier, 2026-12-03, before any run

Checked against commit c5638097 (the A35 commit). Verdict: PASS.

1. PASS. sha256 of scripts/run_local.py = 024bcd2af6e5613cc50d6b6375d1c3e090bb9055b76def002bf48788335fe7a1; the same string in docs/is1.sha256, docs/e4b.sha256 and `git show 74018b60:scripts/run_local.py`.
2. PASS. `shasum -a 256 -c docs/rq3c.sha256`: all 6 lines OK.
3. PASS. patchtst42_bridge.model_config equals patchtst42_config("ETTh1") and the single distinct model_config of the 40 E6 ETTh1 patchtst42 ledger rows; patchtst42_revin_off differs only in instance_norm; both arms list 2021 to 2030; epochs and patience 100 equal the E6 rows' training.
4. PASS. The driver's job dict, out_dir layout and worker call match scripts/run_local.py; the dry run printed 40 pairs, 80 runs and wrote nothing.
5. PASS. run_entries writes records/<key>.json, ckpt/<key>.pt, perwindow/<key>.npy with config_id = the arm name; build_prereg_spec.py builds the same checkpoint path.
6. PASS. build_prereg_spec.py --items defaults to E6 and the filter is equivalent to the old one.
7. PASS. report.py regenerates docs/REPORT_DRAFT.md byte-identical; against 5e97caa1 only the E6 header sentence changed.
8. PASS. 32 tests passed (test_rq3_control_run.py 8, test_is1.py 21, test_e5_referee.py 3).
9. PASS. 4 x 50/60 x 144 = 480.0 SU. E6 rows on A10G ran 1.00 to 1.07 s per epoch (100 to 116 s per run); at that rate a task of 20 runs takes about 37 min plus the 143 s import and about 1 min start, so 50 min holds; expected about 250 SU. Observation: the model is launch-bound (A100 only 1.5x faster than A10G), so an A100 at 48 SU/h would cost about a third as much for similar wall time; the owner's choice, not a defect.
10. PASS. No em dash or TODO in the changed files.

Observations, no blocker: build_prereg_spec.py keys arms by (dataset, config_id) without the item, so an RQ3C arm named like an E6 arm would merge silently (names do not collide today); the driver does not check the device before the loop (zrun's probe refuses a task whose device label differs from the request, exit 97).
