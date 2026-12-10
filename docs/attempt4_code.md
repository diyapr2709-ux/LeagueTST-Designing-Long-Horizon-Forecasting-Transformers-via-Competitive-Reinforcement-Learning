# Attempt-4 code (RQ1, fourth attempt): what is built and how it fits

Code only: nothing here has run on a GPU, on real tables or against the Claude API. Numbers are registered values or
arithmetic on them, not results. Venue: Zaratan GPUs on msai635-class (owner's decision of 8 Dec).

## Modules

* RL core (`leaguetst/rl4/`): `tables.py`, `guard.py` (held-out guard on the Mac; `BundleGuard` in training
  processes, which never open the fingerprints), `anonymize.py`, `env.py`, `rewards.py`, `objective.py` (presets),
  `league.py`, `baselines.py`, `core.py` (Core, TableSampler, `make_core`, seed ranges), `arena.py` (deployment
  harness and `step_rules`), `probes.py`, `analysis.py` (G4: `primary_sequence_from_files`), `toy.py`.
* LLM layer (`leaguetst/rl4/llm/`): prompt and parser, screens, decoder (transformers or vLLM), LLMPolicy, pinned
  models (`REGISTERED`: Qwen3-8B and the 7B fallback), GRPOTrainer with resume and the run contract, SFT, artifacts
  and arms, pre-flight, `firewall.py` (audit hook and symlink refusal); `claude/` (spend guard, client, policy).
* Scripts: `scripts/rl4_launch/` (`train.py`, `smoke.py` = G-S, `prepare_checkout.sh`, `attempt4.sbatch`,
  `zaratan_job.sh`, `zaratan_stage.sh`, `zaratan_8b.py`, `zaratan.sh` for MIG jobs only), `rl4_gates.py`,
  `rl4_power.py`, `rl4_cost.py`, `rl4_pick_count.py`, `rl4_template_digests.py`, `rl4_signal_check.py`.

## How they fit

`train.py grpo --arm A --bundle B` builds the arm's preset, its core (`make_core(preset, seed=policy index,
bundle=B)`; no other core, objective module or core setting is offered), the decoder (96
reasoning, 8 forced close, 192 answer, cap 296 = token-sum constant), the policy and `TrainConfig.from_preset`. A
registered run refuses early stopping, another reasoning span, cap, encoding, temperature or LoRA, updates other
than 150 or the ladder's 100, and a core without the training bundle's guard record; the core refuses any other
preset-derived field. An SFT student trains at its own index as seed. Per update: one draw of 40 tables (20
antithetic pairs, seeds below 1e9), 16 searches each at k = 8 at every step (rivals: 3 earlier checkpoints of the
policy, never the base, plus 1 classical rival at k = 1); `core.batch_advantages` applies the shuffled control (in
shuffled_v3), each group's capped step credit, the 1e-6 floor and the streaming filter on pairs (window 64; its first
8 units face only the floor, A42.6's warm-up clause), at most 32 groups with a pair never split. The full state
is saved after every update; `run(resume=True)` continues bit-exact; MismatchStop, a non-finite loss or a firewall
breach fail the policy, three interruptions of one update too. Deployment and gates search at idle 8 and cap 58 (LLM)
or idle 50 (classical). G4 runs S_L and S_G at 0.00625 with level passing, p* = max(main, worst case, anonymised
copy) under the co-conditions, family L at Holm 0.025 (descriptive against a 3-policy uniform_v3).

Training tables pass `BundleGuard`: names, provenance and metric rules first; then a generator table (a surrogate
this process built from its seed, or a copy of one) on its provenance; a registered copy (relabel, antithetic, partial
shuffle, subsample) that this process derived from a recorded table, by its root digest and registered transforms;
any other table only by its own content digest in the bundle's guard record. `tables.made_here` registers every
surrogate and copy with a digest of its values, seeds, epochs, curves and latent values and its provenance when it is
made, so a table with forged derived or generator
provenance, one read from the bundle or a file, and one changed after it was made are refused; a copy's root digest
comes only from a registered parent. The guard record (CG29): `guard.build_bundle_record` runs HeldOutGuard with the
committed fingerprints over the bundle's file tables on the Mac and writes `guard_record.json`;
`write_bundle_files_manifest` writes `leaguetst/rl4/training_bundle_manifest.json` (sha256 per bundle file) for the
commit; `BundleGuard.from_bundle` refuses a missing manifest or record, a record whose sha256 differs from the
manifest's entry, and one written under other fingerprints. HPO-B v3's unstated-metric allowance (A42.5) comes from
its entry in the bundle's copy of the external MANIFEST (`external_MANIFEST.json`, also sha256-checked) and reaches both
guards; any other unstated source is refused, and HPO-B's meta-test file and its archive are refused sources whatever
the converter does. Every update's draws are logged with builder, root digest and transforms.
Gates read finished policies only (DONE.json and the summary's final checkpoint, no firewall-log line for the chain)
and one search set per policy, keyed by adapter sha256, V table digests, seeds and preset, published atomically with
the first writer winning and shared by G-RL, G-ID, G-FP and G-DIV.

## Arms

grpo_v3 (MAIN_V4, S_G), league_v3 (MAIN_V4_LEAGUE, S_L), uniform_v3 (MAIN_V4_UNIFORM, family L), shuffled_v3
(MAIN_V4_SHUFFLED, 3 policies), sft_v3 (the SFT students). E4B_LIKE is an ablation preset, not an arm.

## Zaratan path

* 8B jobs never run in zrun's job layout. `prepare_checkout.sh` makes a read-only sparse checkout of the commit
  without results/, data/ or the fingerprints; `zaratan_8b.py` books the worst case in zrun's registry (`zrun book`,
  checked before sbatch, recorded with the Slurm id after) and submits `attempt4.sbatch` with the card of the stage.
  It refuses a booking past C_train (`rl4_cost.c_train` from zrun's registry before a smoke; A42-M's after it), a
  fifth attempt-4 job, a policy out of W5's start order, and a card other than A42-M's. Each job runs
  `zaratan_job.sh`: the packed vLLM environment unpacked to node-local /tmp, the pre-flight (kill date, checkout and
  clean tree, forbidden paths in arguments and environment, symlinks, group quota plus 5 GiB, weights against the
  revision's published sha256 list), and the audit hook in every Python process (vLLM workers included).
* The quota is read when the job starts (`preflight.group_quota`, `beegfs-ctl --getquota --gid zt-msai635`): worst-case
  writes (A42-M's per stage after the smoke) plus 5 GiB, and 10,000 chunk files, must fit.
* The hook's roots: `$LEAGUETST/data`, `$LEAGUETST/runs`, `$LEAGUETST/code` (zrun's code copies), the checkout's
  results/ and any later root; shell strings (redirections, separators, $VAR and ${VAR} from the process's or the
  subprocess's environment, command substitutions, globs), `sh -c`, cwd-relative paths and os.spawn/exec are
  resolved and refused. A logged breach fails the policy at its next link and keeps it out of the gates.
* Smokes are booked once; a finished job counts at its spend; no policy but grpo_v3 p0 starts before G-RL passes, and
  `--grl` takes only an rl4_gates g-rl record committed unchanged; an H100 smoke needs the A100 result and
  `rl4_cost.h100_smoke_needed`. Training jobs read the bundle at `$LEAGUETST/rl4/bundle/training`.
* `fetch_checkpoints.py` copies a policy's checkpoints and the league snapshots older than the oldest one in its
  logged pool (each with the sha256 record the trainer writes when it saves a snapshot; a newer folder may be a pool
  member whose row is not written yet) to the Mac, checks every copy, and only then deletes them on scratch, keeping
  A42.4's set (the latest resume state, the league pool's snapshots, grpo_v3 p0's update-40 adapter and every final
  adapter). It refuses while any job of the policy's chain is queued or running by zrun's registry and sacct.
* Precision: bfloat16 only. A card without native bfloat16 (V100) is not eligible for any stage and is never smoked
  (W3). zrun offers mig, a100 and h100.
* G-S (`smoke.py`): one 90-minute job per card on 2 tables: one update's rollout and update pass as grpo_v3 and as
  league_v3 (pool seeded with the start adapter and two fresh LoRA copies), t_D from 8 deployment searches, t_V from 8
  V-type searches, t_H from 2 searches of 105 lookups, t_F from one SFT epoch over TPE rows, the billed rate from
  sacct, peak device memory (vLLM's pool included); passes on (a), (b), (c); `measure.json` with its sha256. A gap
  above 0.05 (MismatchStop) or a device out-of-memory error stops the smoke and is written as (b) or (c) failed, so
  the card is not eligible; any other error writes no measure.json (no gate result). A100 first; H100 only when
  `rl4_cost.h100_smoke_needed` says so.
* Records carry no host name and no absolute path.

## Open points (owner)

1. The published sha256 list of Qwen3-8B at the pinned revision must be committed as
   `leaguetst/rl4/llm/weights_sha256.json` (written by `zaratan_stage.sh weights`); the pre-flight refuses until then.
2. zrun gained a `book` subcommand (backup of the folder before the change: `~/leaguetst_zaratan_backup_20261209`).
3. Before the training bundle and the freeze: critic C15 to C25. Building the bundle: `build_bundle_record` on the
   Mac, then `write_bundle_files_manifest`, then commit `leaguetst/rl4/training_bundle_manifest.json`; training jobs
   are refused until it is committed. Check that HPO-B v3's external MANIFEST entry has "HPO-B" (or "hpob") in its
   name or folder (`guard.UNSTATED_METRIC_ENTRY`); if not, its tables are refused as unstated.
4. Confirm on a GPU node that `beegfs-ctl --getquota --gid zt-msai635` runs and prints the group's line; if not,
   every job is refused at its pre-flight.
