# Attempt-4 code (RQ1, fourth attempt): what is built and how it fits

Code only; nothing here has run on a GPU, on real tables or against the Claude API. Numbers below are preset values
or arithmetic on them, not results.

## Modules

* `leaguetst/rl4/interfaces.py`: the one shared contract (Observation, StepOutput, SearchPolicy, Trajectory).
* RL core (developer A), `leaguetst/rl4/`: `tables.py` (one Table type for Tier A benchmarks, Tier B surrogates,
  Tier C PatchTST records, with provenance), `guard.py` (held-out guard: names, provenance, metric, raw series,
  value fingerprints in `heldout_fingerprints.json`), `anonymize.py` (x1... names, integer codes), `env.py`
  (Episode: every lookup charged by `replay.Oracle`), `rewards.py` (tail score, group rank, batch variance filter,
  step credit, shuffled control), `objective.py` (AlgoSpec, losses, presets), `league.py`, `baselines.py`,
  `core.py` (Core and TableSampler, what the trainer calls; `make_core` for the launchers), `probes.py`,
  `arena.py`, `analysis.py`, `toy.py`, `scripts/rl4_signal_check.py`.
* LLM layer (developer B), `leaguetst/rl4/llm/`: `prompt.py` (prompt and strict parser), `screens.py` (held-out id
  screen, prompt scan), `generate.py` (two-phase decoder on transformers or vLLM), `policy.py` (LLMPolicy),
  `models.py` (pinned Qwen revisions, tiny test model), `trainer.py` (GRPOTrainer, TrainConfig), `sft.py`,
  `artifacts.py` (run layout, adapter sha256, arms), `stack.py`, `preflight.py`, `synthetic.py` (timing core only).
  `leaguetst/rl4/claude/`: spend guard, client, Claude search policy. `scripts/rl4_launch/`: `train.py`
  (sft, grpo, compare), `smoke.py`, Nexus and Zaratan templates.

## How they fit

`train.py grpo --arm A` takes the arm's preset (`artifacts.ARM_PRESETS`), builds the core with
`leaguetst.rl4.core:make_core(preset=...)`, the decoder with `DecodeSpec.capped(preset.trainer.max_new_tokens,
reasoning)`, the policy with `feasible=core.feasible`, and `TrainConfig.from_preset(preset, arm)`; TrainConfig's
own defaults are read from MAIN_V4. GRPOTrainer refuses a run whose `peak_lr`, `is_cap` or completion cap
disagrees with the AlgoSpec, and calls `core.check_config(cfg, algo)` (group size, LLM proposals per step, league
sizes) before any rollout. Per update it draws 40 tables (32 + 8) from the core (guard, opaque `tab` + 12 hex ids,
anonymised view when a name would trip the prompt scan), runs every group's searches in lockstep at 8 proposals
per step, scores each group with the core (`finish_group`, or `finish_league_group` with the checkpoint rivals it
ran plus the core's classical rival at 1 proposal per step), then hands the whole draw to
`core.batch_advantages`: `rewards.batch_advantages` (the variance filter over the batch, antithetic twins
together, step credit scaled by the batch's search-advantage SD and capped), after `rewards.shuffle_rewards`
across the batch's tables in the shuffled arm. The trainer keeps exactly the groups the core keeps. The loss
composes the objective's per-term functions; a test checks it equals `objective.token_weights` off-policy with the
importance cap and KL. `core.update_stats()` puts each update's step-credit ratio and anchor hit rates in
`updates.jsonl`; checkpoints carry the commit, adapter sha256, full config (preset included) and venue.

## Presets and arms (`leaguetst/rl4/objective.py`, `artifacts.ARMS`)

| Arm | Preset | What it is for |
|---|---|---|
| grpo_v3 | MAIN_V4 | the main trained arm (RQ1's "GRPO-trained architect") |
| league_v3 | MAIN_V4_LEAGUE | MAIN_V4 plus rivals inside the reward: 3 earlier checkpoints and 1 classical baseline, strength-weighted (owner's league arm) |
| uniform_v3 | MAIN_V4_UNIFORM | the league with uniform rivals (A5's control for "competitive") |
| shuffled_v3 | MAIN_V4_SHUFFLED | rewards shuffled across the batch's tables (attribution control) |
| sft_v3 | (the SFT students) | student i is the start of policy i of every trained arm ("the same LLM without RL") |
| (none) | E4B_LIKE | E4b's update for an ablation; not wired as an arm |

MAIN_V4: tail score, group rank, groups of 16 on 32 tables (+8 oversampled), keep the top 75% of the batch by
return SD, step credit at 0.25 of the search advantage's SD (never above 0.5), clip 0.2/0.28, 2 inner epochs x 4
minibatches, Dr. GRPO token sum over the 296-token completion cap (96 reasoning, 8 forced close, 192 answer), KL 0,
truncated importance weight 2, lr 2e-5, LoRA r32, 150 updates, 8 proposals per LLM step and 1 per classical step,
step cap 58 (`Preset.max_steps`), pick budgets 25 and 50 full runs.

## Open owner points (for the registration)

1. Batch size: MAIN_V4 keeps 32 tables x 16 searches = 512 searches per update (A's value, twice v3's 256);
   with the 8 oversampled tables 640 searches are rolled out and the filter keeps the top 75% of the 20
   antithetic pairs, about 30 groups (480 searches) for the gradient. At 8 proposals per step a budget-50 search
   on Tier B surrogates takes about 1,500 / 20.5 = 73 lookups, about 10 steps. The 8B smoke must time an update
   before 150 updates x 5 policies x 4 arms is costed; 16 x 16 or 8 x 32 halves it.
2. The completion cap follows 8 proposals per step: 296 tokens (A had 128 for 1 proposal per step); AlgoSpec's
   token_sum_constant moved with it. The smoke's answer-parse and forced-close rates should confirm the split.
3. Alpha split between the plain family (grpo_v3) and the league family (league_v3 and its uniform control) in
   RQ1's fixed sequence.
4. Nexus: jobs do not resume (a 3-day QoS limit per job; nexus_train.sbatch reserves 72 GPU-hours per policy), at
   most 4 GPUs per user; `UPDATES` lowers the updates if the measured time needs it. Owner to confirm the QoS limits
   and whether resume is needed.
5. `PYTHON_MODULE` in nexus_env.sbatch and nexus_common.sh is a placeholder for the Nexus module that provides
   Python 3.12; its name must be filled in before the environment job.
6. `make_core` builds Tier B surrogates over the PatchTST space and Tier B meta-validation tables; the Tier A and
   Tier C pools join through `TableSampler(pool=...)` once the external tables exist and pass the guard.
7. The smoke checks peak memory against the card it runs on (read from the device: A6000 48 GB, A5000 24 GB),
   within 95% of it.
