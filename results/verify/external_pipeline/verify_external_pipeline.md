PASS WITH FIXES

# Independent verification of the external-table pipeline (commit 8c2d086a, branch worktree-agent-a462f420253b6a515)

Verifier: independent, read-only. Nothing in the worktree or the main checkout was edited, staged or committed.
No GPU, network, Modal, Zaratan, Nexus or Claude API. results/final/ and results/revalidation/ were not opened.
data/trainval/ of the main checkout was read for the fingerprint attack only (ETTh1.csv 11,520 rows and
national_illness.csv 773 rows, the train and validation copies; no test row exists there).

Paths below are relative to the worktree
/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning/.claude/worktrees/agent-a462f420253b6a515/
unless absolute.

## Verdict in one paragraph

The pipeline does what the developer's report says in every load-bearing respect: the manifest role, firewall
and cut checks, the digest checks, the manifest-only file reads, the row-order splits, the train-only
standardisation, the train-and-validation-only task folders, the seeded split with digest pinning, the audited
recipe reuse and the whole-curve records are all present at the lines cited below; 146 tests pass; the dry run
passes for all 20 non-excluded tasks (pyarrow now installed, so both PEMS tasks and both ETT2 ablations run) and
refuses the two Tycho tasks exactly as the config's `excluded` reasons say; the pilot's 57.8 SU worst case is
arithmetically right. Two guard claims are not true as stated and must be fixed before merge (both are a few
lines, F1 and F2); the content check has gaps that the doc overstates (F3, doc fix required now, code hardening
recommended as a follow-up); the rest are notes. None of the three pilot sources (PEMS08 flow, Jena roof, UCI
electricity) is a plausible carrier of ETTh1 or ILI content, so the pilot itself is not at risk from F3.

## Required before merge

### F1. The "no"-word exception is wider than claimed and lets denied names through in the manifest name field

Claim: "in a manifest entry's name field only, the word after 'no' is dropped before matching (so Project
Tycho's 'no influenza' passes, while 'no influenza; ILINet' and every column are refused)".

Code: `leaguetst/external/guard.py:67`
`NEGATED_WORD = re.compile(r"(?<![a-z])(?:no|non|without|excluding)[-_ ]+[a-z0-9]+")`, applied in
`guard.match` at `guard.py:92-93` when `negation=True`, which `check_entry` passes for the `name` field
(`guard.py:74,125`) and `check_task` passes for the stored `source.dataset` (`leaguetst/external/tasks.py:485`,
so also at plan, run and check time).

Measured with `guard.match(text, negation=True)`:

| text | result |
|---|---|
| `no influenza` | passes (intended) |
| `no influenza; ILINet` | refused (ILI) as claimed |
| `not influenza` | refused as claimed (`not` is not in the list) |
| `no-flu`, `no  flu`, `no_etth1` | pass |
| `no ETTh1` | **passes** |
| `non ILI` | **passes** |
| `without covid` | **passes** |
| `excluding ETTh1` | **passes** |
| `no influenza, no ILI` | **passes** (both words dropped) |

So a manifest entry named "ETT transformer data, no ETTh1" clears the name check. The folder, file names,
columns and the content check still apply, so this is not a complete bypass, but the claim is false and the
exception grants far more than the one Tycho phrase it exists for.

Fix (verified on the cases above): drop only a negated influenza or flu mention, nothing else:

```python
# guard.py:67
NEGATED_WORD = re.compile(r"(?<![a-z])no[-_ ]+(?:influenza|flu)(?![a-z])")
```

With this, `no influenza`, `no flu` and `no-flu` pass in the name field, `no influenza; ILINet`, `no ETTh1`,
`non ILI`, `without covid`, `excluding ETTh1`, `no_etth1` and `no influenza, no ILI` are refused. Update the
docstring at `guard.py:15-16` and the doc row at `docs/external_tables.md:27` ("the word after 'no' is
dropped" becomes "a negated influenza or flu mention is dropped"), and add `no ETTh1`, `non ILI` and
`no influenza, no ILI` to the refused cases of `tests/test_external_tasks.py:410-414`.

### F2. Fullwidth Unicode spellings of a denied name pass

`guard.match` lowercases and strips `[^a-z0-9]` (`guard.py:66,91,94`) without Unicode normalisation.
`ＥＴＴｈ1` (fullwidth letters) and `ETTh１` (fullwidth digit) return `""` from both `match` and the compact
pass, because the fullwidth characters are removed as separators. A zero-width space (`ett​h1`) is caught.
A CSV header or tsf attribute can carry fullwidth characters, so this is a real, if unlikely, disguise.

Fix (verified): normalise first.

```python
# guard.py: add `import unicodedata`; in match():
low = unicodedata.normalize("NFKC", str(text)).lower()
```

Add `ＥＴＴｈ1` and `ETTh１` to `VERIFIER_NAMES` in `tests/test_external_tasks.py` (the list used at line 300).

### F3. The content check's coverage is overstated in the doc; qualify it now, harden later

Claim (`docs/external_tables.md:28`): "Tests refuse rescaled, offset, rounded, float32, log, log10, embedded,
renamed and every-second-week copies. A copy kept every third step is not caught."

I built 80 disguised copies from the trainval files and called `fingerprint.content_check` directly
(script: /private/tmp/claude-501/s/446197880188/scratchpad/attack_fingerprint.py, log beside it). Caught at or
above 0.98 (as claimed): exact, rescaled, negated, rounded (to integer 0.9985, to 1 decimal float32 1.0000),
log e / log10 / log2 (via the exp forms), sqrt (0.9988 OT, 0.9997 HUFL, 0.9885 ILITOTAL), square (0.996), cube
(0.985), clipped 5-95%, rank transform (0.998), every second step at both phases, 2-step means (0.9975 ETTh1,
0.9911 ILI), EMA a=0.5 and a=0.2, rolling means 3 and 7, two halves swapped, 1,440-row blocks shuffled, any
contiguous block of the reference (rows 0-1500, 2000-9000, ILI rows 0-150), stride-2 plus log plus rescale,
stride-2 plus 10% noise, 10% added noise (0.9877 ETTh1, 0.9900 ILI), channel-permuted whole copies.

Not caught (largest |r| in brackets):

* **Embedded excerpts shorter than window + half step.** The reference windows start on a fixed grid
  (`fingerprint.windows_of`, `fingerprint.py:75-80`: starts 0, 720, 1440, ... for ETTh1; 0, 104, ... for ILI).
  An excerpt placed at an arbitrary reference offset is wholly inside some window only when it is at least
  1,440 + 720 = 2,160 ETTh1 rows (or 208 + 104 = 312 ILI rows) long. ETTh1 OT rows 2000-3440 (1,440 rows)
  inside a random walk: 0.872; 1,000 rows: 0.937; 720 rows: 0.930; 500 rows: 0.891. ILI OT 208 weeks inside a
  walk: 0.816; 150 weeks: 0.843. The developer's test (`tests/test_external_tasks.py:321-322`) embeds 2,000
  rows, which is why it passes. For ILI this means an excerpt of up to 40% of its train-and-validation rows is
  not caught.
* **Added noise of 20% of the channel's standard deviation or more** (ETTh1 0.954, ILI 0.971); 25%: 0.929.
* **A copy with 1% of rows randomly dropped** (ILI 0.975, ETTh1 0.948); 5% dropped: 0.89 / 0.84. A copy
  missing a few timestamps therefore passes.
* **Resampling other than stride 2**: every third or fourth step (0.81 / 0.80 ETTh1; 0.84 / 0.86 ILI),
  6-hourly and daily means of ETTh1 (0.74 / 0.78), 4-week means of ILI (0.82), linear upsampling x2 and x4
  (0.85 / 0.88; the x4 case is a proxy for a renamed ETTm1 file at 15-minute steps, which the name guard
  denies but the content check would not), ILI upsampled x7 (0.83), time warps of 0.9x and 1.1x (0.82 / 0.87).
* **Reversed** (0.86 / 0.85), **differenced** (0.56 / 0.55), **cumulative sum** (0.91), **small added linear
  trend** (ETTh1 +0.005 per row: 0.956; a large trend on ILI is caught because it is tiny next to the counts).

Required now (doc): replace the sentence at `docs/external_tables.md:28` with an honest coverage statement,
for instance: "Caught: affine, rounding, float32, log (any base), sqrt and other monotone maps of the whole
range, smoothing, stride-2 subsamples and 2-step means, any contiguous block, and excerpts of at least 2,160
ETTh1 rows or 312 ILI rows embedded in other data. Not caught: shorter embedded excerpts, copies with 20% or
more added noise or 1% or more rows dropped, strides of 3 or more, coarser means, interpolated upsamples (a
renamed ETTm1 would pass by content; it is denied by name), reversed, differenced or integrated copies."
Also qualify the module docstring at `fingerprint.py:1-11`.

Recommended follow-up (code, not needed for the pilot, whose three sources carry no ETTh1 or ILI content):
(a) add a second, shorter window tier (ETTh1 720 rows, ILI 104 rows) so that excerpts of 1,080 ETTh1 rows or
156 ILI rows and longer are caught; check the dry-run maxima first, since shorter windows raise spurious
correlations (today's largest real-data values at 1,440 rows are 0.954 for ETTh2 vs ETTh1 and 0.9155 for
exchange_daily_short vs ETTh1); (b) add reference variants at strides 3, 4, 6 and 24 and linear upsamples x2
and x4 of ETTh1, and strides 3 and 4 and 2- and 4-week means of ILI, which costs nothing at build time;
(c) record in the task manifest which window tier and variant produced the maximum.

## Claims verified (file:line)

| Claim | Where | Verified |
|---|---|---|
| Role must be main_training, or ablation_only with the flag; firewall decision starts with ALLOWED | `guard.py:141-156` (`check_role`), called from `tasks.py:296` | yes; `decision.upper().startswith("ALLOWED")` at :150 |
| ETTh2/ETTm2 must be recorded as cut before 2017-10-24 | `guard.py:79` `ETT_CUTOFF`, `:152-155` requires `cut_applied` and `last_timestamp_kept[:19] < cutoff` | yes; real manifest: ETTh2 last kept 2017-10-23 23:00:00, ETTm2 2017-10-23 23:45:00, both `original_file.sha256` present. 2016-07-01 00:00 + 11,520 h = 2017-10-24 00:00, so the cutoff equals ETTh1's val_end |
| A file equal to the uncut original's digest is refused | `guard.py:174-183`, called `tasks.py:301` | yes |
| A file equal to a trainval or source digest is refused | `guard.py:159-171`, `tasks.py:300`; `held_out_digests` returns the empty set when the manifest is missing (`:162-163`), but the content check then fails closed (`fingerprint.py:44-48`), confirmed with `--trainval-dir data/` (no MANIFEST.json there) | yes |
| Name guard refuses the listed names | `guard.py:35-65`; measured: fluview, ILINet, FluNet, covid, COVID-19, nationalillness, national_illness, ILITOTAL, ETT-h1, ETT_h1, ETTh1T336, ETTm1, transformer_oil_temperature, influenza, plus etth1, "ETT h 1", "e.t.t.h.1", ETTh1_cut, oil_temp, OilTemperature, weighted_ili, "% WEIGHTED ILI", flu-like, fluid, SARS-CoV-2, sarscov2, KDDCup2018, Illness, respiratory, pneumonia all refused; ETTh2/ETTm2/ETT2 refused without the flag | yes, except F1 and F2 |
| Content check on every chosen channel, stride-2 references, log undone, refuse at 0.98, maximum recorded, fail closed without or with altered references | `fingerprint.py:27-29,38-58,61-67,130-151`; called before any write at `tasks.py:385`; references' digests and row counts checked `:44-50`; tampered-reference test at `tests/test_external_tasks.py:357-372` | yes; coverage overstated (F3) |
| Manifest-only reads, archives never read, lookup benchmarks refused | `tasks.py:235-247` (`source_entry`), `guard.py:135-138` (`check_not_archive`, called `tasks.py:292`), `tasks.py:229-231` (verification problems), `:298-299` (SHA-256 must match) | yes |
| Splits by row order, no dates or calendar features | no date parsing anywhere in `readers.py`; `drop_columns` by name (`readers.py:78-83,220-223`); Tycho keyed on integer `epi_week` (`readers.py:181-182,186`) | yes |
| Standardised with training statistics | `tasks.py:520-522` (`Standardizer.fit(values[train])`) | yes |
| At most 7 channels by a seeded rule | `readers.py:25,36-41`, rule text in the manifest `tasks.py:411` | yes |
| Training windows capped at 8,000 | `tasks.py:68,250-264`; cap 14,453 rows for long gives exactly 8,000 train windows (dry run confirms) | yes |
| Two shapes, long L336 T336 60/20/20, short L104 T24 70/10/20 | `tasks.py:99-102`, borders `:267-271`, same arithmetic as `leaguetst.data.datasets.split_borders` | yes |
| Only train and validation rows written; MANIFEST with sha256 per file | `tasks.py:380` (`fill_kept(values, offset, offset + val_end)`), `:436-446`; ffill uses `values[:end]` only (`:318`); folder must hold exactly two files (`:488-490`); test split raises `TestSplitLocked` (`:514-515`) | yes. Note: `aggregate` at `:366` and `leading_missing_rows` at `:368` run over the whole series, so group means of the block's own test rows are computed and then discarded (never written, never a statistic); the manifest's `train_stats` use `kept[:train_end]` (`:441-443`) |
| Seeded split (20261205), 6 train and 3 held-out groups, pilot seed 20261206 | `split.py:49-78`; I re-drew both from the seeds and got the committed lists exactly (held out: beijing_air, nn5_atm, solar_alabama; pilot: pems08_long, jena_roof_weekly_short, electricity_daily_short); `check_split` enforces the re-draw (`split.py:81-104`) | yes |
| plan refuses an uncommitted config, a task outside the split, a changed split; run refuses a changed digest | `scripts/external_table.py:105-117,135-146`; `jobs.py:128` (`side_of` before the folder is read); `jobs.py:221-225` (digest and side at run) | yes |
| Records keep the whole validation curve | `table.py:93` (`fit.history`), checked per epoch in `jobs.py:340-348` | yes |
| Pilot worst case about 57.8 SU on MIG, refused above 75 | `jobs.py:59-65,156-162`; see arithmetic below | yes |
| check applies the doc's pass criteria | `jobs.py:310-383` matches `docs/external_tables.md:179-193` | yes |
| Every spec defaults to `--gpu mig`; runner refuses another device label | `jobs.py:63,106,213-215`; `scripts/external_table.py:255` | yes |
| Audited recipe, reusing leaguetst/table.py's training and record format | `jobs.py:142,232-234` (`recipe(dataset, 30, 10)` pinned and re-derived at run), `table.py:39-118` mirrors `leaguetst/table.py:71-156` field for field plus `external_task`; `configs/patchtst42_etth1.yaml` and `_ili.yaml` give adam_beta1 0.95 and first_epoch_lr_factor 0.04 (= 1/25), schedules type3 and constant; `leaguetst/training/trainer.py:93-100,153`; validation loader `shuffle=False, drop_last=False` (`tasks.py:539`) | yes; the ILI-equivalence test at `tests/test_external_tasks.py:884` passes |
| Nothing reads or writes data/ beyond data/trainval/ | the only `data/` paths are `guard.py:33` and `tasks.py:69` (both `data/trainval`), `scripts/external_table.py:238` (default `--trainval-dir`); `load_benchmark_frame(trainval_dir, name)` reads `data/trainval/ETT-small/ETTh1.csv` and `illness/national_illness.csv` after digest and row-count checks | yes |
| No path reads results/final/ or results/revalidation/ or writes a test row | grep over `leaguetst/external/*.py` and `scripts/external_table.py`: no reference to either folder; writes go to the tasks root (outside the repo), `results/external/specs/`, `<runs-root>/<item>/...` records, checkpoints, per-window errors and timing logs | yes |
| Task folders live outside the repo | `guard.py:186-192`, applied to external root and tasks root at build (`tasks.py:356-357`), plan, run and check (`scripts/external_table.py:50-56`); config paths are `/Users/diyap/leaguetst_external/{,tasks}` | yes (note N3) |

## Tests

`.venv/bin/python -m pytest tests/test_external_tasks.py tests/test_external_jobs.py tests/test_external_split.py -q`
from the worktree with the main checkout's venv: **146 passed, 0 failed** (exit 0; about 4 minutes, the
ILI-equivalence test trains on CPU).

## Dry run on the real external folder

`scripts/external_table.py make-task --all --dry-run --allow-ett2-ablation --trainval-dir <main>/data/trainval`
(worktree code, main checkout's venv with pyarrow): exit 0, nothing written (no `tasks/` folder exists before
or after). All 20 non-excluded tasks pass every guard and the content check:

| task | shape, step | rows (train) | windows train/val | block offset / series rows | missing cells (fill) | max abs r ETTh1 / ILI | test rows not written |
|---|---|---|---|---|---|---|---|
| jena_weather_long | long, 60 min | 7026 (5269) | 4598 / 1422 | 0 / 8782 | 0 (ffill) | 0.718 / 0.881 | 1756 |
| jena_roof_2010_long | long, 10 min | 11563 (8671) | 8000 / 2557 | 10302 / 52704 | 5 in one channel (ffill) | 0.908 / 0.862 | 2890 |
| electricity_long | long, 60 min | 11563 (8671) | 8000 / 2557 | 2205 / 26304 | 0 | 0.847 / 0.641 | 2890 |
| traffic_long | long, 60 min | 11563 (8671) | 8000 / 2557 | 982 / 17544 | 0 | 0.771 / 0.672 | 2890 |
| oikolab_weather_long | long, 60 min | 11563 (8671) | 8000 / 2557 | 63477 / 100057 | 0 | 0.842 / 0.878 | 2890 |
| australian_demand_long | long, 60 min, 5 ch | 11563 (8671) | 8000 / 2557 | 16038 / 115368 | 0 | 0.794 / 0.692 | 2890 |
| beijing_aotizhongxin_long | long, 60 min | 11563 (8671) | 8000 / 2557 | 112 / 35064 | 117, 697 in two channels (ffill) | 0.832 / 0.867 | 2890 |
| solar_long | long, 60 min | 7008 (5256) | 4585 / 1417 | 0 / 8760 | 0 | 0.848 / 0.788 | 1752 |
| pems03_long | long, 5 min | 11563 (8671) | 8000 / 2557 | 22 / 26208 | 0 | 0.563 / 0.840 | 2890 |
| pems08_long (pilot) | long, 5 min | 11563 (8671) | 8000 / 2557 | 2950 / 17856 | 0 | 0.556 / 0.830 | 2890 |
| nn5_daily_short | short, daily | 633 (553) | 426 / 57 | 0 / 791 | 0 | 0.341 / 0.572 | 158 |
| electricity_daily_short (pilot) | short, daily | 877 (767) | 640 / 87 | 0 / 1096 | 0 | 0.844 / 0.778 | 219 |
| traffic_daily_short | short, daily | 585 (511) | 384 / 51 | 0 / 731 | 0 | 0.772 / 0.721 | 146 |
| australian_demand_weekly_short | short, weekly, 5 ch | 549 (480) | 353 / 46 | 0 / 686 | 0 | 0.519 / 0.882 | 137 |
| exchange_daily_short | short, daily | 6071 (5311) | 5184 / 737 | 0 / 7588 | 0 | 0.9155 / 0.857 | 1517 |
| jena_roof_weekly_short (pilot) | short, weekly | 923 (807) | 680 / 93 | 0 / 1153 | 0 (ffill) | 0.216 / 0.880 | 230 |
| beijing_changping_daily_short | short, daily | 1169 (1022) | 895 / 124 | 0 / 1461 | up to 12 per channel (ffill) | 0.381 / 0.785 | 292 |
| etth2_long_ablation (flag) | long, 60 min | 9216 (6912) | 6241 / 1969 | 0 / 11520 | 0 | 0.954 / 0.828 | 2304 |
| ettm2_long_ablation (flag) | long, 15 min | 11563 (8671) | 8000 / 2557 | 11324 / 46080 | 0 | 0.843 / 0.872 | 2890 |

`--all` skipped tycho_measles_weekly_short and tycho_pertussis_weekly_short as excluded. Run by name
(`make-task --task ... --dry-run`), both are refused, exit 1: measles "channel 0 is 14.3% missing in the kept
rows, above max_missing_fraction 0.1"; pertussis "the channel pool is empty" (no state reaches 95% coverage).
This matches the config's `excluded` reasons.

Observations from the dry run (not defects): ETTh2 vs ETTh1 reaches 0.954, the highest real-data value and a
reminder that the sister transformer sits close to the 0.98 line (it is ablation-only in any case).
exchange_daily_short reaches 0.9155 against ETTh1 with daily FX rows against hourly windows, a spurious match
of smooth random-walk-like series; any tightening of the threshold or shortening of the window would need to
be checked against this task first. exchange_daily_short keeps a channel named `OT` (the exchange file's target
column); `OT` alone is not denied, which is right, since ETTh2 shares the name.

## Pilot SU arithmetic

`jobs.py:156-162` with `EST_SECONDS_PER_CONFIG = {"long": 83, "short": 18}`, start-up 200 s, margin 1.5, MIG
7 SU per hour, one time limit for every shard:

* long shard: 1.5 x (74 x 83 + 200) = 9,513 s; short shards: 1.5 x (74 x 18 + 200) = 2,298 s;
* time limit = max, rounded up to a quarter hour: 9,513 s -> 02:45:00 (2.75 h);
* worst case = 3 shards x 2.75 h x 7 SU/h = 57.75 SU, reported as 57.8; below the 75 SU cap, so the spec is
  accepted. Recomputed independently; correct.

Against the 30 Nov measurement (3.99 s per epoch for PatchTST/42 at ETTh1 T=336 on a 1g.5gb slice,
docs/prereg_E4b.md:288): 30 epochs x 3.99 s = 120 s per config, so 74 configs = 8,880 s + 200 s start-up =
9,080 s, which still fits the 02:45:00 limit (9,900 s), with a 9% margin rather than 50%. Had 120 s been the
estimate, the limit would be 04:00:00 and the worst case 84 SU, above the cap. The 83 s figure is defensible:
the ledger's PICK_E4B rows on MIG (396 ETTh1 T=336 configs, grid architectures) have mean wall 71.7 s, median
63.9 s, max 245 s, mean 28.9 epochs; PatchTST/42 at d_model 16 is not the grid's mean. pems08_long has the same
window counts as ETTh1 T=336 (8,000 train windows, 7 channels), so the ETTh1 timing transfers. Expected pilot
cost at those means is about 12 SU for the long shard and about 3 SU for each short shard (ILI measured 0.38 s
per epoch), about 18 SU in all. Residual risk: if the long shard times out at 02:45:00, its finished records are
kept (`table.py:161-163` resumes) and a relaunch costs up to another 19.25 SU, so two launches could total
77 SU. Note N1 suggests a doc sentence.

## Notes (no change required for the merge)

N1. Doc: say in `docs/external_tables.md:107` that the 75 SU worst case assumes one launch per shard and that
a timed-out shard's relaunch is extra.

N2. `tasks.py:235-243` `source_entry`: an entry whose `folder` is missing or empty gives `Path("")`, which is
`Path(".")` and is in every relative path's `parents`, so such an entry would claim every file. The real
manifest has a folder on every entry (checked). Hardening: `if not entry.get("folder"): continue`.

N3. `guard.check_outside_repo` uses `REPO_ROOT = parents[2]` of the running `guard.py` (`guard.py:32`). From a
worktree that is the worktree, so a tasks root inside the main checkout would not be refused by code running
in a worktree. The config's paths are outside both; zrun ships the committed code only.

N4. `tasks.py:115-118` `_relative`: `Path(path).parts` runs before the `isinstance(path, str)` test, so a
non-string raises `TypeError` rather than the intended `ValueError`. Cosmetic.

N5. The doc's "Sources" table (`docs/external_tables.md:59`) still says the repo venv lacks pyarrow and that
the PEMS tasks were not dry-run; both PEMS tasks now pass the dry run (table above). Update the sentence at
`:66-68` after merging.

N6. Owner's call, as the doc says: the Tycho tasks remain excluded, so the pilot and the split are
unaffected; relaxing the cap means redrawing the split before any table exists.

N7. `fingerprint.content_check` runs on the kept rows after fill, so a channel that is heavily forward-filled is
compared in its filled form; this is the right side to compare (it is what would be written).

## Files read

leaguetst/external/{__init__,guard,fingerprint,readers,tasks,split,table,jobs}.py, scripts/external_table.py,
configs/external_tasks.json, docs/external_tables.md, tests/test_external_{tasks,jobs,split}.py (whole files
or the sections cited), leaguetst/data/trainval.py and device_loader.py, leaguetst/table.py:1-175,
leaguetst/training/trainer.py (TrainingConfig and learning_rate_at), leaguetst/utils/io.py,
configs/patchtst42_{etth1,ili}.yaml, data/trainval/MANIFEST.json (main checkout),
/Users/diyap/leaguetst_external/MANIFEST.json (entries' identifying fields only), results/ledger.jsonl
(timing fields of PICK items only), docs/prereg_E4b.md:286-290.
