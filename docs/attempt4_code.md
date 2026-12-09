# Attempt-4 code (RQ1, fourth attempt): what is built and how it fits

Code only: nothing here has run on a GPU, on real tables or against the Claude API. Numbers below are preset values
or arithmetic on them, not results. Venue: Zaratan through zrun (owner's decision of 8 Dec; Nexus dropped).

## Modules

* `leaguetst/rl4/interfaces.py`: the shared contract (Observation, StepOutput, SearchPolicy, Trajectory).
* RL core: `tables.py` (Tier A, B, C tables with provenance), `guard.py` (held-out guard and fingerprints),
  `anonymize.py`, `env.py` (Episode on `replay.Oracle`), `rewards.py`, `objective.py` (AlgoSpec, losses, presets),
  `league.py`, `baselines.py`, `core.py` (Core, TableSampler, `make_core`, seed ranges), `arena.py` (deployment
  harness, `step_rules`), `probes.py`, `analysis.py` (G4), `toy.py`.
* LLM layer: `llm/` (prompt and parser, screens, two-phase decoder on transformers or vLLM, LLMPolicy, pinned models,
  GRPOTrainer and TrainConfig with resume, SFT, run artifacts and arms, launch stack, pre-flight, synthetic timing
  core) and `claude/` (spend guard, client, Claude policy).
* Scripts: `scripts/rl4_launch/` (`train.py` sft, grpo, compare; `smoke.py`; `zaratan.sh`, `zaratan_job.sh`,
  `zaratan_stage.sh`, `zaratan_8b.py`), `rl4_gates.py`, `rl4_power.py`, `rl4_cost.py`, `rl4_pick_count.py`,
  `rl4_template_digests.py`, `rl4_signal_check.py`.

## How they fit

`train.py grpo --arm A` takes the arm's preset (`artifacts.ARM_PRESETS`), builds the core
(`core.make_core(preset=...)`), the decoder (`DecodeSpec.capped(296, 96)`: 96 reasoning, 8 forced close, 192
answer), the policy (`feasible=core.feasible`) and `TrainConfig.from_preset`. The trainer refuses an lr, importance
cap or completion cap unlike the AlgoSpec and calls `core.check_config` (every preset-derived field) before any
rollout. Per update: one draw of 40 tables (20 antithetic pairs; seeds below 1e9, never M or V), 16 searches each at
8 proposals per step (league rivals: 3 checkpoints, plus 1 classical rival at 1 proposal per step), then
`core.batch_advantages` on the whole draw: the shuffled control across the draw's tables in shuffled_v3, each group's
transform, baseline and capped step credit, groups below SD 1e-6 dropped, the streaming variance filter on pairs
(window 64, both twins kept or dropped), at most 32 groups with a pair never split. The trainer keeps exactly what
the core keeps; the loss equals `objective.token_weights`. The full state is saved after every update and
`run(resume=True)` continues bit-exact; MismatchStop or a non-finite loss fails the policy, three interruptions of
the same update fail it, anything else resumes. Deployment and probes run LLM searches at idle 8 and cap 58 and
classical ones at idle 50. G4 (`analysis.primary_family`) runs S_L and S_G at 0.00625 with level passing, p* =
max(main, worst case, anonymised copy) under the co-conditions, and family L at Holm 0.025.

## Arms (`artifacts.ARMS`)

| Arm | Preset | For |
|---|---|---|
| grpo_v3 | MAIN_V4 | the trained arm without a league (S_G) |
| league_v3 | MAIN_V4_LEAGUE | the league arm (S_L), rivals inside the reward |
| uniform_v3 | MAIN_V4_UNIFORM | uniform rivals, A5's control (family L) |
| shuffled_v3 | MAIN_V4_SHUFFLED | rewards shuffled across a draw's tables (attribution), 3 policies |
| sft_v3 | SFT students | student i starts policy i of every trained arm |

E4B_LIKE is an ablation preset, not an arm. The continuity model cannot be selected by any launcher.

## Zaratan (owner's decision, 8 Dec)

* `zaratan.sh` calls zrun (msai635-class only) for any GPU zrun offers (mig 7, a100 48, h100 144 SU per GPU-hour),
  reserves the worst case against attempt 4's SU booking cap and KILL_DATE in a Mac usage ledger, and refuses only
  the continuity model, test-side paths and GPU types zrun lacks. `zaratan_8b.py` builds the smoke, SFT, training-link
  and gate jobs; each runs `zaratan_job.sh` (kill date, sha256 check of the staged weights, the vLLM environment).
* Runs write under `/scratch/zt1/project/msai635/user/diyapr/leaguetst/rl4/attempt4`, so a policy is a chain of
  jobs each started with `--resume` (zrun has no dependencies: the next link is submitted when the last ends;
  `train` refuses while a job of the same name is queued or running).
* Weights: Qwen3-8B at the pinned revision in the Hugging Face cache `.../leaguetst/hf` (zrun's read-only cache),
  with `Qwen3-8B-<revision>.sha256`, staged once by the owner (`zaratan_stage.sh weights qwen3-8b`, login node) and
  made read-only. The vLLM environment (`requirements-rl4-gpu.txt`, vLLM 0.34.0) is built once by
  `zaratan_stage.sh env` into `.../leaguetst/rl4/env/venv-vllm`. About 16.4 GB plus 8 GB of the group's 26 GiB: no
  packed copy of the environment and no 7B fallback beside the 8B.
* Smoke spec (`zaratan_8b.SMOKE_SPEC`): one short 8B run per card, 3 updates as grpo_v3 and 4 as league_v3 with
  snapshots every update, at the registered sizes; it records seconds per update, decode tokens per second, peak
  memory against 0.95 of the card (read from the device), t_D through the arena, and SU per update in
  `measure.json` with its sha256. A100 and H100 in bfloat16 with vLLM sleep mode; V100 is not offered by zrun.

## Open points

1. Batch size: 40 tables drawn x 16 searches = 640 rollouts per update, up to 32 groups (512 searches) kept;
   about 73 lookups and 10 steps per budget-50 search on Tier B. The smoke times it; the ladder cuts in order.
2. V100: needs zrun to offer it (the owner's tool); it would run in float16 under the same mismatch stop.
3. Quota: the weights and the vLLM environment nearly fill the group's free space; imports from scratch are slow
   without a packed environment.
4. `rl4_power.py` was run on the E4b ETTh1 pair SDs (`results/attempt4/power.json`); the robust seed SD column is
   empty until that SD is computed.
5. Alpha within RQ1 is fixed (two sequences at 0.00625, family L at 0.025); the registration cites the code above.
6. Before the training bundle and the freeze (critic C15 to C25): Tier A converters, pool weighting by source, the
   Tier C split check, the teacher runner, XT-derived outputs without display, the freeze refusal, the target-table
   builder with A18's offset, the HPO-B harness, a batched deployment path, classical arms on the keep copy, and
   span length and entropy per update.
