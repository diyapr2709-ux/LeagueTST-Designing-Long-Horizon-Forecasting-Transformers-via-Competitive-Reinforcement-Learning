# External lookup tables (RQ1, fourth attempt)

Code for PatchTST lookup tables on public datasets other than the two benchmarks, so that the LLM architect can be
trained on many tables while ETTh1 and ILI stay held out. Nothing here has trained on real data; the tests use
synthetic fixtures only. Data provenance and the deny decisions are in `/Users/diyap/leaguetst_external/README.md`
and `MANIFEST.json` (outside the repository).

## Pieces

* `leaguetst/external/guard.py`: the deny list, the manifest role, firewall and cut checks, the digest checks.
* `leaguetst/external/readers.py`: one reader per file format, the missing-value and aggregation steps (no torch).
* `leaguetst/external/fingerprint.py`: the content check that refuses a disguised copy of ETTh1 or ILI by its values.
* `leaguetst/external/tasks.py`: builds a task folder from one or more raw files and reads it back for training.
* `leaguetst/external/split.py`: the seeded training and held-out split of the tasks, and the pilot's draw.
* `leaguetst/external/table.py`: one table entry, the `leaguetst.table.run_entry` path with the task folder as data.
* `leaguetst/external/jobs.py`: config subsets, job specs packed for Slurm, the pilot check and the cost summary.
* `scripts/external_table.py`: `make-task` (with `--dry-run`), `plan`, `run`, `check`, `cost`.
* `configs/external_tasks.json`: the proposed tasks, the committed split and the paths to raw files and task folders.
* Tests: `tests/test_external_tasks.py`, `tests/test_external_jobs.py`, `tests/test_external_split.py`.

RQ3X (docs/PLAN.md, Amendment A40; constants in `configs/rq3x.json`):

* `leaguetst/external/isolation.py` (R3): block fields through make-task's code path, the per-file row mapping, the
  Jena time map and the isolation check; `make-task` refuses a task whose used rows meet a later segment listed in
  `results/rq3x/families.json` (R8).
* `leaguetst/external/later.py` (R1, R2, R4): `make-later` writes a family task's later rows to the Mac later store;
  the one logged loader (`results/external/later_access.log`); CPU scoring; checkpoint retention checks.
* `leaguetst/external/rq3x_guard.py` (R8): refusals of RQ3X rows and paths for every RL input; the later-file scan.
* `leaguetst/external/rq3x_records.py`, `rq3x_config.py`: record precedence and validity; registration checks.
* `leaguetst/external/jobs.py` subsets `y16` and `pt42` (R5, R6), MIG only (R7), the RQ3X booking cap (R9).
* `scripts/rq3x_families.py`, `scripts/rq3x_later.py`, `scripts/rq3x_analysis.py`; report.py's RQ3X section.
* Tests: `tests/test_external_later.py`, `tests/test_rq3x_families.py`, `tests/test_rq3x_later.py`,
  `tests/test_rq3x_analysis.py` (synthetic fixtures in `tests/rq3x_fixtures.py`).

Readings the RQ3X code verifier accepted (results/verify/RQ3X/code_verify.md, section 3) and the fixes after it:

* R9's "one relaunch included": the bookings of every RQ3X_Y16 and RQ3X_PT42 spec plus one relaunch of the largest
  shard. A spec's booking is array size x the largest shard's time limit, as zrun books one `--time` for every array
  task. RQ3X specs are written only to `results/external/specs/` under A40's names (`RQ3X_Y16_s<seed>[_<shape>].json`,
  `RQ3X_PT42_<shape>.json`, `RQ3X_S296_s2021[_<task>].json`), and the cap reads that whole folder. A PatchTST/42 spec
  runs exactly the ten registered seeds, one spec per task.
* The pilot's seconds per epoch replace the planning value for grid configs (y16, s296) only; PatchTST/42 keeps 3.99 s
  (long) and 0.38 s x W / 549 (short).
* Item 4's validation sign comes from the CPU re-score (one device and one code path for both segments); item 1's
  record sign is stored beside it. Each later half carries PatchTST/42's d, r, block-bootstrap interval and sign
  agreement, descriptive.
* Per-window arrays: `later_scores/<task>/<item>/<key>_s<seed>.npy` (later segment) and `..._val.npy` (CPU validation),
  outside the repository, files 0444, digests in `results/rq3x/later/<task>.json`.
* Owner decisions (stage T without final_v2; RQ3X_S296) are one full line (60 characters or more) quoted from a dated
  `## Owner decision...` block of committed docs/PLAN.md, naming final_v2, or RQ3X_S296 and the task.
* Jena roof files: per-file first and last timestamps and row counts come from per_file of
  `logs/jena_roof_raw.inspect.json` at the SHA-256 configs/rq3x.json pins (the note on A40 of 8 Dec 2026); weather.csv's
  from its one-file MANIFEST entry. families.json records them with the reader's row count; make-task's R8 check reads
  those recorded times and fails closed.
* ETTh2 and ETTm2: never read by RQ3X code; a task that reads no file a candidate reads and no Jena-pair file shares no
  source row with any candidate and is listed in families.json under `tasks_not_read` with its files.
* The scorer writes a family's later refusal only when families.json records it or the access log records a registered
  build refusal (missing-data cap, finiteness, content check, no later window); any other loader refusal stops that task
  and writes nothing. The analysis refuses while any stage task lacks scorer output, and checks every scorer row and
  spec digest against the current records and specs.
* Refusals, item 3's one relaunch covers configs without a record: run_task_entries resumes past existing records, so a
  diverged or off-recipe record keeps its ledger row and its config stays refused. A rerun that appended a second ledger
  row for the same key makes both scripts refuse (conflicting rows); no later row is chosen over an earlier one.

## Rules and where they are enforced

| Rule | Enforcement |
|---|---|
| Raw files and task folders live outside the repository | `guard.check_outside_repo` on the external root and the tasks root (build, plan, run, check) |
| Only declared forecasting files are read | Every file must be listed under a `datasets` entry of the external MANIFEST.json (nested keys such as Beijing's station files included) and match its SHA-256; anything else on disk, such as the stray `data.csv` and `test.csv` stock-price files in the UCI Beijing zip, is refused; an archive (zip, tar) is never read, even when listed, since its members are not the listed file; a file of a `lookup_benchmarks` entry is refused; a manifest whose `verification.problems` is not empty is refused |
| ETTh1, ETTm1, ILI, national_illness, influenza or flu, FluView, FluNet, ILINet, NREVSS, COVID-19, pneumonia, respiratory surveillance and KDD Cup 2018 are refused by name | `guard.match`, case-insensitive, twice: word-boundary patterns on the name as written, and substring patterns on the name with every separator removed, so "ETT-h1", "ETT_h1", "ETTh1T336", "nationalillness", "ILITOTAL" and "transformer_oil_temperature" are caught, and any name containing "flu" (influenza, FluView, FluNet, also "fluid") is refused. It runs on the task name, every part of every file path, the identifying fields of the manifest entry (name, folder, URLs, upstream, variable names, columns, disease names), every column, tsf attribute, Parquet column and channel name, every category value of a long-format file (all of it, not only the filtered rows), and again on the task manifest at plan, run and check time. Only the entry's `name` may hold a negated mention: the word after "no" is dropped there first, so Project Tycho's "no influenza" passes and "no influenza; ILINet" does not. A test covers each name the RL prototype's guard let through |
| A renamed or disguised copy is refused by its values | `fingerprint.content_check`, before a row is written: every chosen channel's kept rows against every channel of the train and validation copies of ETTh1 and ILI in `data/trainval/` (read for this check only; digests checked; `--trainval-dir`), by sliding-window Pearson correlation (reference windows of 1,440 rows for ETTh1 and 208 for ILI, half overlapping, at every lag), with each reference also at stride 2 in both phases and each channel also after exp(ln(b) (x - max x)) for b in e, 10, 2 (which undoes a log copy). Refused at a largest absolute correlation of 0.98 or more; the largest is recorded in the task manifest (`content_check`) and printed by `make-task`. No references, no build. Tests refuse rescaled, offset, rounded, float32, log, log10, embedded, renamed and every-second-week copies. A copy kept every third step is not caught |
| Roles | The manifest `role` must be `main_training`, or `ablation_only` with `--allow-ett2-ablation`; anything else is refused. The firewall decision must start with ALLOWED |
| ETTh2 and ETTm2 only as an ablation, cut before the held-out window | Refused by name without the flag. With it, the entry must record `cut_applied` and a `last_timestamp_kept` before 2017-10-24 00:00:00 (`guard.ETT_CUTOFF`, where ETTh1's validation ends). The task manifest then says `ablation_only`, and plan and run refuse it without the flag |
| No renamed copy of a held-out or uncut file | The source SHA-256 must not equal any digest in `data/trainval/MANIFEST.json` (the only file under `data/` the code opens) or the `original_file` digest of a cut external file |
| At most 7 channels, seeded | `numpy.random.default_rng(channel_seed).choice`, kept in pool order; seed, rule, pool size and names in the task manifest |
| At most 8,000 training windows, seeded | The longest contiguous block whose training split holds no more, at an offset from `default_rng(block_seed)`; offset, rule and seed in the manifest |
| Row order only | Dates are never parsed. Date and calendar columns are dropped by name (`drop_columns`); `append_files` follow `file` row after row; `aggregate_rows` averages consecutive groups of rows over their present cells; a long-format file (Tycho) is pivoted on its integer time key, which orders rows and is never a feature; no calendar feature exists |
| Missing values | Empty and NA cells, `na_strings` (Tycho's `\N`) and numeric `missing_values` (Jena's -9999) are missing. `fill` "ffill" drops the leading rows before every channel has a value and carries each channel's last earlier value forward, using rows before the block's end only; "zero" writes 0; "none" refuses. A channel more than `max_missing_fraction` (default 0.1) missing in the kept rows refuses the build. Counts and longest runs per channel are in the task manifest |
| Two shapes | long: input 336, horizon 336, 60/20/20 (ETTh1's 12/4/4 months as a ratio), steps of an hour or less, ETTh1's recipe. short: input 104, horizon 24, 70/10/20 (ILI's split), daily or weekly steps, ILI's recipe. Monthly data fit neither and are refused |
| No test rows | Only rows before `val_end` are written; test rows are not filled, checked or used for a statistic. A task folder must hold exactly `MANIFEST.json` and `trainval.npy`; the test split raises `TestSplitLocked` |
| Training-split scaling | The standardizer is fitted on the training rows when the task is read, as `build_trainval_splits` does |
| Audited recipe | Specs pin `leaguetst.table.recipe(<shape's reference dataset>, 30, 10)`; the runner and the pilot check refuse any other. The entry path is `run_entry`'s, and a test shows a short task cut from the synthetic ILI file trains to the same validation MSE, history and per-window errors as the ILI table path |
| Same record format, whole curve | Records carry every `run_entry` field plus `external_task` (name, shape, manifest digest). `history` holds every epoch's validation MSE (with learning rate, training loss and seconds), as E1's records do, so best-epoch and epoch-30 values can be read from any table; a test checks one entry per epoch run and that its minimum is the best |
| Split before any table | See "Split" below: drawn with a fixed seed, committed in the config, re-drawn and digest-pinned in every spec |

## Sources

Every forecasting dataset of the external MANIFEST.json (19 on 5 Dec) and how the code handles it:

| Folder | Format | Proposed tasks |
|---|---|---|
| ETTh2, ETTm2 (`ablation_only`) | csv | `etth2_long_ablation`, `ettm2_long_ablation` (flag needed; skipped by `--all`) |
| weather_jena | csv | `jena_weather_long` (hourly) |
| jena_roof_raw | csv, 43 files in a row | `jena_roof_2010_long` (two files, 10-minute steps, CO2 dropped), `jena_roof_weekly_short` (all files, weekly) |
| exchange_rate | csv | `exchange_daily_short` (licence unclear: private use, decision 3) |
| electricity_321, traffic_862 | csv | hourly long and daily short tasks |
| solar_AL | headerless gzip csv | readable; not proposed (the Monash copy is used, decision 11) |
| monash_solar_10min, monash_oikolab_weather | tsf | `solar_long`, `oikolab_weather_long` |
| monash_australian_electricity_demand | tsf | `australian_demand_long` (hourly), `australian_demand_weekly_short` |
| monash_nn5_daily | tsf | `nn5_daily_short` |
| monash_fred_md | tsf | refused: monthly steps fit neither shape |
| PEMS03, PEMS08 | Parquet list columns | `pems03_long`, `pems08_long` (5-minute flow); `make-task` needs pyarrow (`requirements-ablations.txt` pins 26.0.1; installed in the repo venv on 5 Dec) |
| PEMS04, PEMS07 | Parquet list columns | readable; not proposed |
| beijing_air_quality | csv, one file per station | `beijing_aotizhongxin_long`, `beijing_changping_daily_short` |
| tycho_level1 | long-format csv | `tycho_measles_weekly_short`, `tycho_pertussis_weekly_short`: excluded from the split (below) |

`make-task --all --dry-run --allow-ett2-ablation` runs every guard and step on the real files, writes nothing and
prints shapes, channel names, missing-cell counts and the content check's largest correlations only. On 5 Dec it
passed, content check included, for every task (the PEMS tasks after pyarrow 26.0.1 was installed in the repo venv;
the independent verifier's dry run on 5 Dec passed all 20 non-excluded tasks) except the two Tycho tasks, which the missing-data cap refused even with the coverage
rule (a series joins a long-format pool only when it reports at `pool_min_coverage` of the time keys that can only
be training rows). Whether to relax that cap for Tycho, fill its unreported weeks another way or drop it is the
owner's call; it must be settled, and the split redrawn, before any table is built.

Task selection never compares new tasks with the ETTh1 or ILI tables; diversity is judged among new tasks only.
The tasks in `configs/external_tasks.json` are a proposal for the owner to confirm. Tasks cut from one source (the
hourly and daily electricity tasks, say) use different channel seeds and may overlap in time; the split keeps them
on one side.

## Split

`configs/external_tasks.json` holds a `split` section, drawn on 5 Dec before any external table existed
(`leaguetst.external.split.make_split`, seed 20261205, one held-out group per stratum). Tasks are grouped by
source family (one station, city or sensor network per group: Jena 2020 and the roof files are one group,
Traffic and both PEMS sets another), and a whole group goes to one side, so no held-out table shares a source
with a training table. Groups are stratified by the shapes they hold (long only, short only, both) and one group
of each stratum is held out, drawn with `numpy.random.default_rng(seed)`; both sides therefore hold long and short
tasks. ETTh2 and ETTm2 sit outside the draw in `ablation`; the Tycho tasks sit in `excluded` with the reason.

Enforcement: `check_split` re-draws the split from its seed and groups and refuses any difference; `plan` refuses
a config that is not committed in git, a task outside the split (before its folder is read), and a split whose
digest differs from that of any spec already in the output folder; every spec pins the split's digest and each
task's side; `run` refuses a shard when the shipped config's split no longer has that digest. So the split cannot
change once a spec, and hence a table, exists. Held-out tables are built with the same code; only training-side
tables may train the architect.

## Subsets

Nested sub-grids of the 2,368 feasible configs, each holding the 74 architectures equally often, with `n_heads`
at PatchTST/42's 4: pilot (74; dropout 0.2, instance norm on), s296 (dropout 0.0 or 0.2, instance norm on or off),
s592 (dropout 0.0 to 0.3, instance norm on or off), all (2,368). A record of a smaller subset is a record of
every larger one.

## Specs

A table spec holds one shape (one time limit fits every shard) and packs at least 100 configs per Slurm array task
(`--per-task`, dealt round robin in grid order). The pilot spec holds exactly the split's three pilot tasks, 74
configs each, one array task per task, logs wall time per config (`timing/shard<i>.jsonl`, plus a summary with the
start-up seconds) and is refused when its worst case passes 75 SU (`jobs.PILOT_SU_CAP`, the owner's approval). Every
spec runs on MIG slices unless `plan --gpu` says otherwise (tables are launch-bound, so a slice is the cheapest per
config); the GPU type is pinned in the spec, its billing sets the worst case, and `run` refuses an array task whose
zrun device label is of another type. The spec pins each task's manifest digest and side and the split's digest;
`run` refuses a task folder or split that differs. `plan` prints a suggested `--time`, the worst-case SU from
planning estimates and the matching `zrun submit` line; `cost` gives the pilot's
measured times and, from zrun's `zaratan_sacct.json`, the measured SU. The pilot's configs are not a random sample
of a table (all have instance norm on), so a table's cost per config can differ; the summary gives the pilot's
mean epochs for that adjustment.

## Getting the tasks onto Zaratan

zrun ships the committed code only and never ships `data/`; the job's `data/trainval` is a link to the read-only
copy at `/scratch/zt1/project/msai635/user/diyapr/leaguetst/data/trainval`, and `remote.py scan` fails a job when
any other file sits under `leaguetst/data/`. The task folders therefore go beside it, never inside it:

```
/scratch/zt1/project/msai635/user/diyapr/leaguetst/external/tasks/<task>/{MANIFEST.json,trainval.npy}
```

(the project's shared area works the same way; only the path changes). Only task folders are copied, never
`raw/`, which holds the full series. The owner copies them from the Mac over the open ControlMaster connection:

```
cd /Users/diyap/leaguetst_external/tasks && shasum -a 256 */MANIFEST.json */trainval.npy > ../tasks.sha256
rsync -a --chmod=F444 -e "ssh -o BatchMode=yes" /Users/diyap/leaguetst_external/tasks/ \
    zaratan:/scratch/zt1/project/msai635/user/diyapr/leaguetst/external/tasks/
rsync -a -e "ssh -o BatchMode=yes" /Users/diyap/leaguetst_external/tasks.sha256 \
    zaratan:/scratch/zt1/project/msai635/user/diyapr/leaguetst/external/
ssh -o BatchMode=yes zaratan 'cd /scratch/zt1/project/msai635/user/diyapr/leaguetst/external/tasks && sha256sum -c ../tasks.sha256'
```

Jobs point at the copy with `--tasks-root` (or `LEAGUETST_EXTERNAL_TASKS`); every shard re-checks the guard, the
folder contents, the values digest and the manifest digest pinned in the spec.

### What zrun would need (not changed here)

1. `remote/task.sh`: export `LEAGUETST_EXTERNAL_TASKS=$B/external/tasks`, so commands carry no data path, and
   record it in `task.json`.
2. `remote/remote.py scan`: an `external` section beside `trainval`: every folder under `external/tasks` holds
   exactly `MANIFEST.json` and `trainval.npy`, read-only, with the digest its manifest states; no other file
   under `external/` except `tasks.sha256`; the task names and channels pass the same deny patterns. `zrun`'s
   `verify` would add it to check 5 (data).
3. Nothing else: today's `FORBIDDEN_COMMAND` lets the run command through, the records pass checks 2 to 4 as
   table records, and `zrun place --prefix results/runs/XT_PILOT` works as for any item.

## Pilot

The owner approved a pilot of the 74 pilot configs on three external tasks, capped at 75 SU on MIG slices, then
the full set if it passes. Its tasks are drawn from the training side of the committed split (seed 20261206: one
long task, one short task from another group, one more from a third group) and stored in `split.pilot.tasks`:
`pems08_long`, `jena_roof_weekly_short` and `electricity_daily_short`. `plan --subset pilot` takes them by default
and refuses any other set.

On the Mac, after the owner confirms the task list and installs pyarrow in the venv (needed for `pems08_long`):

```
.venv/bin/python scripts/external_table.py make-task --task pems08_long jena_roof_weekly_short electricity_daily_short
.venv/bin/python scripts/external_table.py plan --item XT_PILOT --subset pilot --seed 2021 \
    --tasks-root /Users/diyap/leaguetst_external/tasks --out results/external/specs/XT_PILOT_s2021.json
```

`make-task` needs the train and validation copies of ETTh1 and ILI in `data/trainval/` for the content check (they
are there in the main checkout; a worktree passes `--trainval-dir`). Before planning, read each task manifest's
`train_stats`, `missing` and `content_check`. Commit the spec, copy the task folders (above), then submit one array
of three MIG tasks (`plan` prints this line with the time limit; the long shard sets it):

```
zrun submit --agent rl --worktree <worktree> --gpu mig --array 3 --time 02:45:00 --name xt-pilot -- \
  'python scripts/external_table.py run --spec results/external/specs/XT_PILOT_s2021.json --index $ZRUN_TASK --tasks-root /scratch/zt1/project/msai635/user/diyapr/leaguetst/external/tasks --device cuda'
```

### Pass criteria

After `zrun fetch <job>`, the pilot passes only when
`python scripts/external_table.py check --spec results/external/specs/XT_PILOT_s2021.json --runs results/zaratan/<job> --tasks-root /Users/diyap/leaguetst_external/tasks`
prints PASS, which means:

1. complete and finite: every one of the 222 configs has a record, none failed, and every record's best and
   per-epoch validation MSE are finite, with one curve entry per epoch run whose minimum is the best;
2. recipe: the spec's and every record's training settings equal the audited table recipe (Adam beta1 0.95,
   epoch-1 rate eta/25, official schedule, 30 epochs, patience 10), with the task's input length and horizon;
3. git hash: every record carries one clean 40-character commit;
4. no test rows: every record names the task manifest the spec pinned, and each task folder holds only
   `MANIFEST.json` and `trainval.npy`, with as many rows as `val_end` and the test rows counted but not written;
5. measured SU per config is reported: zrun's `zaratan_sacct.json` gives every shard's billing times elapsed time,
   and `check` and `cost` report the total and the SU per config, which also sets the budget for the full set.

The full set then follows the same steps with `--item XT --subset s296` (or `s592`, `all`), one spec per shape and
side, `--tasks` naming the tasks, and the `--time` its `plan` prints.

## After a job

`zrun fetch`, then `zrun place <job> --prefix results/runs/<item>`. Append the fetched `ledger_rows.jsonl` to a
separate ledger, `results/external/ledger.jsonl` (`leaguetst.ledger.append_rows(rows, path=...)`), not to
`results/ledger.jsonl`, so the main ledger, the input of every registered analysis, stays as it is (report.py,
table_stats.py and build_prereg_spec.py load all of it and filter by item).

## Limits of the content check (independent verifier, 5 Dec 2026)

The verifier ran 80 disguised copies of ETTh1 and ILI through `content_check`. Caught: affine, negated, rounded,
float32, log (e, 10, 2), sqrt, square, cube, clipped, rank-transformed, stride-2 subsamples (both phases), 2-step
means, EMA and rolling means, block shuffles, any contiguous block of the reference, 10% added noise, channel
permutation. Not caught, so name matching and provenance are the only defence against them: excerpts shorter than
one window plus half a step embedded at an arbitrary offset (1440 ETTh1 rows gave 0.87; 208 ILI weeks 0.82),
20% or more added noise, 1% of rows dropped at random, strides 3 and 4, 6-hourly, daily or 4-week means, linear
upsamples (a renamed ETTm1 passes by content and is refused by name only), time warps, reversal, differencing,
cumulative sums, a small added trend. Recommended hardening before any table is built from a source whose
provenance is not a registered public dataset: a second, shorter window tier (720 and 104 rows) and reference
variants at strides 3, 4, 6 and 24 and at upsamples 2 and 4. The three pilot sources (PEMS08, Jena roof,
Electricity) carry no plausible ETTh1 or ILI content, so the pilot is not at risk.

The 75 SU pilot cap assumes one launch per shard; a long shard that times out and is relaunched once would bring
two launches to about 77 SU, so a relaunch is a new decision, not automatic.
