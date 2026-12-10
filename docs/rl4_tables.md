# rl4 training data v1: Tier A tables, split, Tier B recipe, teacher episodes

Built by `scripts/rl4_build_tables.py` (tests: `tests/test_rl4_build_tables.py`, synthetic fixtures only). Nothing
here is a result: it is training data for RQ1's fourth attempt. Every count, refusal, digest, seed, size and wall time
is written by the script into `/Users/diyap/leaguetst_external/tables/v1/MANIFEST.json` (and `SUMMARY.md` beside it);
none is typed here. The tables and episodes stay outside the repository.

The script imports only `leaguetst.rl4` `tables`, `guard`, `baselines`, `env`, `core` and `interfaces`, plus the
registered preset `objective.MAIN_V4` (the teacher's reward must be the student's). No GPU, network or API. It never
opens `data/`, `results/final/` or `results/revalidation/`; the guard's pinned fingerprint file (built from
`results/ledger.jsonl` validation values) is its only contact with ETTh1 or ILI.

## Stages

1. **tier-a.** Every lookup benchmark in `/Users/diyap/leaguetst_external/raw/lookup/` becomes candidate tables
   through `tables.from_records` (numeric fields with more than 4 values binned at quantiles into 4 codes; constant
   fields dropped; scores to maximise flipped). Per family:
   * HPO-B v3: meta-train and meta-validation only, one table per (search space, OpenML task), metric accuracy. The
     metric is labelled `cv` when the task's OpenML estimation procedure is a cross-validation (procedures 1, 2, 3,
     from the OpenML task list the plan verifier cached on 5 Dec) and `unstated` otherwise (refused by default).
     The meta-test file is read for its object keys only (space and task ids, never X or y); its ids are written
     into the manifest and its sha256 is removed from the guard's allowlist. HPO-B v3 splits (search space, task)
     pairs: no meta-train or meta-validation table is a meta-test pair, but many sit on a task id that the
     meta-test holds under another search space. Default rule `tasks`: every such table is refused before its
     values are converted, so no OpenML task of the meta-test reaches training, selection or checkpoint choice in
     any space. Rule `pairs` (HPO-B's official protocol, `--hpob-heldout pairs`) refuses the meta-test pairs only
     and is for a dated decision; the manifest counts the tables it would add back. The augmented meta-train file
     is not used.
   * LCBench `data_2k_lw` (all 35 tasks), **gated on the RQ2-LCB registration** (A41, main commit 78ebde3e): a
     separate registered study uses LCBench, so the builder opens no LCBench file unless that commit is in the
     checkout and its commit time has passed; the manifest's `gates.lcbench` records the commit, its time and the
     build's first LCBench read time. Without the commit the family is one `deferred` row and its split draw waits.
     Tables: validation cross-entropy per epoch (epoch labels 1 onward), value = best epoch, charged in epochs,
     curves kept for partial lookups; configs that fall into one binned cell are reduced to the first in LCBench's
     own config order (binning redone until no cell holds two) so the curves survive; test curves are discarded
     while parsing. The 3-seed LCBench set is not used.
   * Disclosure: before the RQ2-LCB commit, while this builder was being written on 8 Dec, LCBench was opened for
     format inspection (the stats file, the first config record of `data_2k_lw`, the first record of the 3-seed
     zip) and a three-task smoke conversion was run and then deleted on the coordinator's instruction. The manifest's
     `notes` carry the same record.
   * PD1: one table per (dataset, model, batch size), the four files combined (the PD1 README: safe to combine
     phases); value `best_valid/error_rate`; trials in one binned cell are averaged (from_records' rule), a
     non-finite trial makes its cell diverged. Provenance names the unmatched phase-1 file; all four files and
     their sha256 are listed per table.
   * FCNet and XGBoost: metric split not stated by the export, labelled `unstated`, so the guard refuses them
     unless a dated decision passes `--allow-unstated-metric`.
   * NAS-Bench-201 export and Syne Tune icml-deepar: only test metrics (test accuracy; GluonTS test-set CRPS), no
     validation column, labelled `test` and refused (no flag admits them).

   Every candidate meets, in order: the HPO-B meta-test rule, the id rule (no id may contain ett, ili, flu, etth,
   ettm or illness after separators are removed), A's guard (names, provenance against the external MANIFEST's
   sha256 values, metric, and the mandatory held-out value fingerprints on the table and on its converter input),
   then the size rule (at least 200 configs and at least 3 fields after binning). Refusals and drops are listed
   per table with their reason and counted per class. A kept table is written as one deterministic `.npz` (no
   pickle) that `load_table` turns back into a `tables.Table`, checked against its content digest.

2. **Split** (same stage, before any training stage can run). Per benchmark family, by a seed fixed per family
   (`derive_seed("split:<family>")`) over ids sorted by name: HPO-B keeps its own meta-validation split; LCBench
   gives two tasks (two without replacement over the sorted kept LCBench ids); every other family gives
   max(1, round(10%)) of its kept tables. Per-family seeds mean one family's presence never moves another's draw.
   Meta-validation tables are never trained on and never searched by a teacher.

3. **tier-b.** A recipe, not tables: per slot the seed, the space and `tables.SurrogatePrior`'s fixed defaults
   (never fitted to ETTh1 or ILI). Counts: 2,000 training and 100 validation surrogates over the PatchTST feasible
   space (2,368 configs, the deployment action space), 1,000 training surrogates over training-side Tier A spaces
   and 50 validation surrogates over meta-validation Tier A spaces. Why these counts: MAIN_V4 draws 150 updates x 32
   tables = 4,800 tables per policy, about 60% of them surrogates under the core's default mixture, so about 3,000
   training surrogates are each seen about once per policy (no landscape is revisited often enough to memorise),
   while the set stays fixed and auditable; two thirds sit on the PatchTST space because synthetic priors over the
   deployment space are the best-supported source of transfer (docs/web_research_RQ1_2026-12-05.md, Tier B before
   Tier A); the 150 validation surrogates join HPO-B's validation split for checkpoint choice and the G-RL gate
   (at least 100 never-trained validation tables). Each slot has 20 candidate seeds fixed in advance; the first
   the guard accepts is kept and every refused seed is recorded. Each entry is generated once at build time, so
   its content digest is in the manifest and `verify` regenerates it exactly.

4. **teachers** (the attempt-4 critic's ruling: 2,000 TPE episodes as 500 training tables x 4, best 2 per table).
   500 distinct training-side tables: every training Tier A table once, the rest Tier B training entries drawn
   without replacement; shuffled by a fixed seed, budgets alternating 25 and 50 full-run equivalents. Each table
   gets 4 Optuna multivariate TPE searches at one budget, one proposal per step, each with its own search seed.
   Each group goes through `core.Core`: the guard checks the table again, the core assigns its view (named or
   anonymised, as the student sees tables), and `Core.teacher_episode` runs each search on `env.Episode`
   (replay.Oracle accounting, 64-step cap, idle limit 8) and scores it with MAIN_V4's reward (budget-25 searches
   pick at 25 only). The best 2 of each table's 4 by terminal return (ties by episode id, the order of
   `leaguetst.rl4.llm.sft.select_episodes`) are marked `selected` and also written to
   `episodes/teacher_episodes_selected.jsonl`. Output: one JSON line per trajectory with its seeds, the opaque
   table code and the real id, the view's label maps, the history once, and per step the history length, budget
   used and proposals; `trajectory_steps` expands a line into `episode_rows`' per-step rows and
   `load_trajectories` rebuilds `interfaces.Trajectory` objects. Regularized evolution stays available
   (`make_teacher("re")`) but is not in the v1 plan.

5. **verify.** Every Tier A file's sha256 and content digest, every Tier B entry regenerated, the episode file's
   sha256.

## Rebuild

From the repository root, with leaguetst/rl4 present:

    .venv/bin/python scripts/rl4_build_tables.py all --workers 8 --note "<disclosure text>"

or stage by stage: `tier-a --note ...`, then `tier-b`, `teachers` and `verify`, each with `--workers 8`. v1's
Tier A and Tier B were built by one `all` run at commit dd544186 (the manifest's top-level `git`); that run was
stopped in its teacher stage when the critic's ruling changed the teacher plan, and `teachers` and `verify` were
then run at fe4b1b15 (their own `git` fields). The Tier A and Tier B generation code is identical at the two
commits (fe4b1b15 only adds a `git` field to the tier-b manifest section, absent from v1's). The
seeds are fixed in the script (`BASE_SEED` and the `derive_seed` labels), so a rebuild reproduces the same files
byte for byte. The manifest also records the sha256 of every leaguetst/rl4 module used, of the external
MANIFEST.json and of every output file.
