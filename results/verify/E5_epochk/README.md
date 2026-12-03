# A24 addendum 3 (the referee against epoch-k on the same proposals): independent verifier re-score, 2026-12-03

Scope: results/e5/ETTh1_T336_epochk_e4.json, ETTh1_T336_epochk_e4b.json, ILI_T24_epochk_e4.json, ILI_T24_epochk_e4b.json
(written once at c4cae6ed by scripts/e5_epochk.py; checked at bfd549e9, files byte-identical). Verdict: PASS.

* rescore_epochk.py (own code; only leaguetst.ledger.read_rows and replay.Space/_features reused, as the registration
  names them) reproduces every per-run entry and every summary field of all four files with largest absolute difference
  0.0; flags identical; no run skipped by the five-proposal floor (45, 80, 40, 80 runs).
* Levels 0.99 (5 methods) and 0.9875 (4 methods); k 3 on ETTh1 and 1 on ILI, equal to results/fidelity chosen_k; every
  pool config has epochs_run >= k; no epoch-k ties.
* Sources: the e4 tag lists every results/search run file of the setting (E3 qwen_prompted, E4 arms, K4F qwen_re); the
  e4b tag exactly the 40 shard files, none from results/search.
* referee_tau equals E5's tau_true(proposals) run by run (0.0) for every run E5 scored; the 10 qwen_re runs per table are
  not in the 27 Nov E5 files.
* Notes: the e4 family includes K4F's qwen_re (29 Nov), so its k_methods and levels differ from the 27 Nov E5 files
  (disclosed in STATE and PLAN); on ETTh1 the target is mostly the seed-2021 best itself, shared by both sides, so the
  comparison is fair but largely in-seed; summarise handles one run (nan interval, flag False), unused here.
