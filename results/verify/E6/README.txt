Verifier, E6 (independent re-score), run 5 Dec 2026 against HEAD f8dba46f (results/ledger.jsonl and
docs/REPORT_DRAFT.md identical to HEAD; scripts/report.py and docs/PLAN.md had uncommitted edits made at 00:43
by another session while this ran — see newtable_check.txt).

Files (all code written here; nothing imported from scripts/ for any number):
  gitobj.py, spec_at_commit.py  read .git objects directly (no git command): commit presence/time, spec files at commit
  provenance.py -> provenance.txt/json      ledger rows vs records, ckpt/perwindow sha256, row_id, config, recipe, GPU
  selection.py  -> selection.txt/json       A7/A23 arm choice recomputed from E1 ledger rows
  table_rescore.py -> table_rescore.txt     every cell of the committed E6 section recomputed from the ledger
  regen_textcheck.py -> regen_textcheck.txt committed section == HEAD report.py arms_section output (text only)
  numpy_rescore.py -> numpy_rescore_sample.* (40 ckpts, 2 per cell) and numpy_rescore_all.* (all 200)
                       own float64 NumPy forward pass, validation windows from data/trainval only
  descriptive.py -> descriptive.txt         best-epoch and last-epoch numbers for the critic flags
  e1_vs_e6_curves.txt                       E6 table_best seeds 2021-2023 vs the E1 selection runs
  newtable_check.py -> newtable_check.txt   uncommitted arms_section output vs my numbers (snapshot)
