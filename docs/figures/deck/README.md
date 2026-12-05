# Deck figures (3 Dec 2026)

Nine figures for the 4 Dec slides, each drawn by `scripts/deck_figures.py` from committed result
files only (no number typed by hand). Each PNG carries its own source footnote. SVGs are the same
figures as vectors. Regenerate with any Python that has matplotlib and numpy:
`python scripts/deck_figures.py` (writes here; `.venv` does not have matplotlib and was not changed).

Status key. **Accepted**: the registered analysis behind the figure has a verifier PASS and a critic
ACCEPT; the verdict file's permitted sentences bind the caption. **Descriptive**: a summary of
committed files, allowed on a slide as a picture of the data, not as a tested claim.

| File | Slide it serves | What it shows | Source files | Status |
|---|---|---|---|---|
| F1_benchmark_flat_top | Benchmark / why search is hard | Per-config distance from the best, in pooled seed SDs; count within one SD | results/ledger.jsonl (E1), results/search/E3/*/summary.json | Descriptive |
| F2_e3_anytime_regret | Replay on the tables (E3) | Regret of the incumbent vs budget, six methods, bootstrap bands | results/search/E3/*/summary.json | Descriptive (ETTh1 partly in-sample) |
| F3_e4b_forest | RQ1 result (E4b) | Version 2 minus each comparator, paired intervals; orange = Holm rejection | results/e4b/analysis.json | Accepted (docs/verdicts/E4b.md) |
| F4_rq1_picks_vs_random | RQ1 history before E4b | Fresh-seed picks per method vs random search's band, budget 50 | results/picks/*_analysis.json | Descriptive (Holm flags from the file) |
| F5_mechanism_revin_share | RQ1 mechanism | Share of lookups with instance norm on, per arm and table | results/e4b/analysis.json (mechanism) | Descriptive; say "consistent with", never "because" |
| F6_rq3_e6_validation | RQ3 (E6) | Best config in the space vs PatchTST/42 by horizon, validation only | results/ledger.jsonl (E6) | Descriptive; test split not opened |
| F7_rq2_referee_tau | RQ2 (E2) | Kendall tau with the final ranking: referee vs epoch-k screening | results/fidelity/*.json | Descriptive; not verifier re-scored |
| F8_ab7_headroom | Why the nulls are undetermined | Near-oracle advantage vs the detectable range at 80% power | results/ablations/AB7-headroom.json | Descriptive, post hoc (verifier PASS) |
| F9_rq3_variance_by_field | RQ3 design choices | Share of table variance per field, main effects | results/ablations/RQ3.json | Descriptive |

Wording on every slide follows docs/verdicts/E4b.md and docs/verdicts/IS1.md: no "beats", "win",
"competitive", "first", "because it learned", "the league helps"; "null result", not "negative result".
Method names in F2 and F4 are the identifiers from the result files. No IS1 figure is included: IS1
appears on the deck only as the two permitted sentences in docs/verdicts/IS1.md, if at all.
