# rl4 training data v2: Tier A and Tier C tables, teacher episodes and the training bundle

Built by `scripts/rl4_build_tables.py` with `leaguetst/rl4/tablefile.py` (table files and the bundle's lists),
`leaguetst/rl4/teachers.py` (CG18) and `leaguetst/rl4/freeze.py` (CG19). Tests: `tests/test_rl4_build_tables.py`,
synthetic files only. Nothing here is a result. Every count, refusal and digest is written by the script into
`/Users/diyap/leaguetst_external/tables/v2/MANIFEST.json`; none is typed here. v1 (8 Dec, the data agent's build) and
its 2,000 early teacher episodes are set aside (ISSUES 8 Dec) and never read. No stage has run on real files yet.

## What each stage does (A42.5, A42.23)

* `tier-a` (CG15). Tier A tables through `tables.from_records` by A42.5's converter rule: a numeric field with more
  than 4 values binned at quartiles of the configuration values, a score to maximise flipped, the records of one cell
  kept as that cell's draws (never averaged), at least 100 cells. Each table goes through HeldOutGuard with the
  committed fingerprints before it is written.
  * HPO-B v3: the three split files' keys give the (search space, task) lists; meta-train tables go to the pool,
    meta-validation tables to V. The converter refuses a pair its side's file does not list and any meta-test pair,
    and the meta-test file is never converted (keys only). Metric split "unstated" on every HPO-B table, admitted by
    A42.5's HPO-B-only flag (`ProvenanceAllowlist.unstated_sources`); the meta-test file and the archive are refused
    sources (F3). `--hpob-rule tasks` (not A42.5's rule) also refuses a table whose task id is a meta-test task in
    another space; the manifest counts such tables either way.
  * LCBench data_2k_lw, once A41's items 1 to 3 are tracked and unchanged in the checkout: read through
    `leaguetst.lcbench` (test keys dropped at parse), the epoch-50 validation cross-entropy as the value, epochs 1 to
    50 as the curve, 50 epochs charged.
  * PD1: best validation error rate, with the validation error-rate curve when every trial has one; test keys
    dropped at parse.
  * NAS-Bench-201, icml-deepar, FCNet and XGBoost: refused rows, never opened.
* `tier-c` (CG17). XT's seed-2021 s296 rows per training-side task, from the external ledger: the split checked by
  its digest (pinned from the committed XT_PILOT spec), a held-out or ablation task refused, RQ3X rows and paths
  refused (A40 R8), the task manifest's content-check maximum below 0.98 carried as the table's series check, the
  rows' digest registered as the table's source.
* `teachers` (CG18). `leaguetst.rl4.teachers.run_teachers` on the training side (built pool drawn by source, Tier B
  over the PatchTST and Tier A spaces, MAIN_V4's reward, the full guard): 500 tables from the sampler seeded
  20261208, 4 TPE episodes per table at search seeds 0 to 3, budget 50, k = 8; the best 2 per table kept; R written.
  Claude replacement is table by table, in the sampler's order, while four whole-search reservations fit the teacher
  cap; a table with a failed Claude search keeps TPE's episodes. Refused without `--a42-commit`.
* `bundle`. Pool and V Tier A table files, pool.json, v.json (with V's surrogate and search seeds), tier_b.json,
  tier_c_sources.json, the external MANIFEST and the teacher rows; then `guard.build_bundle_record` and
  `guard.write_bundle_files_manifest`. At the venue `make_core(bundle=...)` reads the pool through
  `tablefile.bundle_pool`, every file checked against the committed manifest.

XT-derived outputs (per-table returns on Tier C tables among them) are written with `freeze.write_hidden` and never
printed; the freeze record (`freeze.write_freeze_record`) carries their sha256 only.

## Order

`tier-a`, `tier-c` (when XT's tables exist), then, after A42's commit, `teachers --a42-commit <sha>`, then `bundle`,
then the owner commits `leaguetst/rl4/training_bundle_manifest.json`.
