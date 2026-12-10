"""GRPO over whole searches, around the RL core (design.md section 5).

One update:

1. draw ``tables_drawn`` training tables from the core (the screens refuse
   any held-out name before a step is sampled); on each, run ``group_size``
   complete searches with the current policy, sharing the group's seed draws,
   every search of every table stepped in lockstep so one generate call
   serves them all; in league mode, also run ``league_rivals`` searches on the
   same table by frozen earlier checkpoints of this policy (snap0000 is the
   start adapter; never the untrained base), chosen
   by the core;
2. score each table's group with the core (finish_group, or
   finish_league_group in league mode); with the core's ``batch_advantages``
   hook (leaguetst.rl4.core.Core) the whole draw goes to the core at once and
   the trainer keeps exactly the groups it keeps (the registered variance
   filter, step credit and shuffled control over the batch); a core without
   the hook gets B's rule: the objective's group advantages of the terminal
   returns plus each step's credit, a group with equal returns and no step
   credit dropped (dynamic sampling), the first ``tables_per_update`` kept;
   a second draw (``draw_rounds``) runs only while fewer than
   ``tables_per_update`` groups are kept;
3. recompute the completions' log-probabilities under the current adapter
   (the old policy of the clipped ratio; the sampler's own log-probabilities
   feed the mismatch stop, A22's 0.05 per token, and, if ``is_cap`` is set,
   a truncated importance weight min(exp(old - sampled), is_cap) per token
   for the sampler/trainer gap), and the reference's if the KL weight is
   above 0;
4. ``inner_epochs`` passes over ``minibatches`` minibatches: the loss is
   -sum(weight * logp) with the weights from objective.clipped_weights (times
   the truncated importance weight) and objective.kl_weights in the preset's
   KL direction (times the ratio), scaled by objective.token_scale with the
   preset's token_sum_constant; together they equal
   objective.token_weights (a test checks it); gradient clipping, AdamW, the
   objective's warmup and schedule.

Resume (A42.6): after every update the full state (trainable weights,
optimiser, learning-rate step, every random generator, the core's filter
window, league records and the snapshot pool) is saved to state/state.pt;
run(resume=True) continues from it, bit-exact, so a policy runs as a chain of
jobs. MismatchStop or a non-finite loss writes FAILED.json and the policy is
never run again; any other interruption is infrastructure and resumes, unless
the same update has been started MAX_STARTS times. DONE.json marks a
finished policy.

Every ``eval_every`` updates the policy searches the core's meta-validation
tables at fixed seeds (paired across checkpoints); every
``checkpoint_every`` updates the adapter is saved with sha256 and the full
config (artifacts.py). With a vLLM sampler the new adapter is saved and
re-registered after each update, and the engine sleeps while the trainer
runs (colocate).

The objective is leaguetst.rl4.objective (developer A). The trainer calls
its MAIN (or the arm's preset's AlgoSpec), group_advantages, is_flat,
clipped_weights, kl_weights, token_scale and lr_at, with the signatures used
below. TrainConfig.from_preset gives the config an arm's preset fixes; the
trainer refuses a learning rate, importance-weight cap or completion cap
that disagrees with the AlgoSpec, and calls the core's optional
check_config(cfg, algo) before any rollout.
"""

from __future__ import annotations

import importlib
import json
import os
import math
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from leaguetst.rl4.interfaces import Observation, StepOutput, Trajectory
from leaguetst.rl4.llm import artifacts
from leaguetst.rl4.objective import MAIN_V4, MAIN_V4_LEAGUE
from leaguetst.rl4.llm.firewall import FirewallBreach
from leaguetst.rl4.llm.generate import derive_seed, use_adapter
from leaguetst.rl4.llm.policy import LLMPolicy, LLMStepOutput, step_many
from leaguetst.rl4.llm.screens import refuse_held_out

MIN_TABLES = 32


class SearchEnv(Protocol):
    """One search on one table, stepped by the trainer."""

    done: bool

    def observation(self) -> Observation: ...

    def submit(self, output: StepOutput) -> None: ...


class RLCore(Protocol):
    """What the trainer needs from the RL core. Optional hooks: proposals_per_step(obs, k),
    batch_advantages(groups, algo), select_rivals(pool, n, table, rng),
    finish_league_group(learner_envs, rival_envs, rival_names), record_league(row), check_config(cfg, algo),
    update_stats()."""

    def training_tables(self, n: int, update: int, rng: np.random.Generator) -> Sequence[Any]: ...

    def table_id(self, table: Any) -> str: ...

    def new_search(self, table: Any, search_seed: int, group_seed: int) -> SearchEnv: ...

    def finish_group(self, envs: Sequence[SearchEnv]) -> list[Trajectory]: ...

    def validation_tables(self) -> Sequence[Any]: ...


class MismatchStop(RuntimeError):
    """Sampled and recomputed log-probabilities differ by more than the registered limit; ``gap`` is the measured mean
    gap per token (the smoke records it as criterion (b) failed)."""

    def __init__(self, message: str, gap: float | None = None):
        super().__init__(message)
        self.gap = gap


class NonFiniteLoss(RuntimeError):
    """A minibatch's loss or gradient norm is not finite."""


class PolicyFailed(RuntimeError):
    """The policy was marked failed (FAILED.json); it is never relaunched."""


MAX_STARTS = 3
"""An update started this many times without finishing makes the policy failed (three infrastructure failures)."""


def _preset_values(preset: Any) -> dict[str, Any]:
    """The TrainConfig fields a preset (leaguetst.rl4.objective.Preset) fixes."""
    t, league = preset.trainer, preset.league
    values: dict[str, Any] = dict(
        updates=t.updates, tables_per_update=t.tables_per_update, tables_drawn=t.tables_per_update + t.oversample_tables,
        group_size=preset.reward.group_size, k=t.llm_proposals_per_step, max_steps=preset.max_steps,
        peak_lr=preset.algo.lr, max_grad_norm=t.grad_clip, is_cap=preset.algo.sampler_ratio_cap,
        league=league is not None, draw_rounds=t.draw_rounds, train_fraction=t.train_fraction)
    if league is not None:
        values.update(league_rivals=league.snapshot_rivals, snapshot_every=league.checkpoint_every,
                      pool_size=league.max_checkpoints)
    return values


def device_peak_gb() -> float:
    """Peak device memory in GiB: torch's own peak, or total minus free if larger (vLLM's pool is not torch's)."""
    import torch

    free, total = torch.cuda.mem_get_info()
    return max(torch.cuda.max_memory_allocated(), total - free) / 2**30


REGISTERED_REASONING = 96
REGISTERED_ENCODING = "values"
LADDER_UPDATES = 100
"""Step 5 of A42.14's cut ladder: the only update count besides the preset's that a registered run may use."""


def run_contract_problems(cfg: Any, policy: Any, lora: Mapping[str, Any], preset: Any) -> list[str]:
    """What a registered (non-smoke) run may not change (A42.4, A42.6): early stopping, the 96-token reasoning span and
    192 answer tokens, the values encoding, the preset's temperature and LoRA, and the update count (150, or 100 after
    ladder step 5)."""
    from leaguetst.rl4 import objective as registered
    from leaguetst.rl4.llm.models import LORA_TARGETS

    t = preset.trainer
    spec, decode = policy.prompt_spec, policy.generator.spec
    problems = []
    arm_preset = getattr(registered, artifacts.ARM_PRESETS[cfg.arm])
    if cfg.patience is not None:
        problems.append("early stopping (patience) is not registered")
    if spec.reasoning_tokens != REGISTERED_REASONING or decode.reasoning_tokens != REGISTERED_REASONING:
        problems.append(f"the reasoning span must be {REGISTERED_REASONING} tokens")
    if decode.max_tokens != t.max_new_tokens:
        problems.append(f"completions must be capped at {t.max_new_tokens} tokens (answer {decode.answer_tokens})")
    if spec.encoding != REGISTERED_ENCODING:
        problems.append(f"the prompt encoding must be {REGISTERED_ENCODING!r}")
    if decode.temperature != t.temperature:
        problems.append(f"temperature {decode.temperature} is not the preset's {t.temperature}")
    want = {"r": t.lora_rank, "lora_alpha": t.lora_alpha, "lora_dropout": t.lora_dropout}
    if any(lora.get(k) != v for k, v in want.items()):
        problems.append(f"LoRA {({k: lora.get(k) for k in want})} is not the preset's {want}")
    if set(lora.get("target_modules") or ()) != set(LORA_TARGETS):
        problems.append(f"LoRA targets {sorted(lora.get('target_modules') or ())} are not {sorted(LORA_TARGETS)}")
    registered_updates = arm_preset.trainer.updates
    if cfg.updates not in (registered_updates, LADDER_UPDATES) or t.updates not in (registered_updates, LADDER_UPDATES):
        problems.append(f"updates {cfg.updates} is neither the registered {registered_updates} nor the ladder's "
                        f"{LADDER_UPDATES}")
    return problems


def bundle_problems(core: Any) -> list[str]:
    """A registered run's core must guard with the training bundle's checked guard record (A42.7, A42.23 CG29)."""
    if not getattr(getattr(core, "guard", None), "record_sha256", None):
        return ["a registered run guards with the training bundle's guard record (make_core(bundle=...), "
                "train.py --bundle; A42.23 CG29)"]
    return []


_MAIN = _preset_values(MAIN_V4)
_LEAGUE = _preset_values(MAIN_V4_LEAGUE)


@dataclass(frozen=True)
class TrainConfig:
    """One trained policy's run; arms differ from the main config in one field at a time. The preset fields'
    defaults are read from MAIN_V4 (the league sizes from MAIN_V4_LEAGUE); an arm's run uses from_preset."""

    arm: str = "grpo_v3"
    policy_index: int = 0
    updates: int = _MAIN["updates"]
    tables_per_update: int = _MAIN["tables_per_update"]
    tables_drawn: int = _MAIN["tables_drawn"]
    draw_rounds: int = _MAIN["draw_rounds"]
    min_tables: int = MIN_TABLES
    group_size: int = _MAIN["group_size"]
    k: int = _MAIN["k"]
    max_steps: int = _MAIN["max_steps"]
    train_fraction: float = _MAIN["train_fraction"]
    micro_batch: int = 4
    peak_lr: float = _MAIN["peak_lr"]
    max_grad_norm: float = _MAIN["max_grad_norm"]
    eval_every: int = 10
    eval_searches: int = 2
    checkpoint_every: int = 10
    patience: int | None = None
    mismatch_limit: float = 0.05
    is_cap: float | None = _MAIN["is_cap"]
    seed: int = 0
    colocate: bool = True
    league: bool = False
    league_rivals: int = _LEAGUE["league_rivals"]
    snapshot_every: int = _LEAGUE["snapshot_every"]
    pool_size: int = _LEAGUE["pool_size"]
    smoke: bool = False
    rerun_tag: str | None = None

    @classmethod
    def from_preset(cls, preset: Any, arm: str, **overrides: Any) -> "TrainConfig":
        """The config an arm's preset fixes; ``overrides`` set the run's own fields (policy index, seed, rerun tag,
        evaluation cadence, a smoke's sizes)."""
        return cls(**{"arm": arm, **_preset_values(preset), **overrides})

    def __post_init__(self) -> None:
        if self.arm not in artifacts.TRAINED_ARMS:
            raise ValueError(f"unknown trained arm {self.arm}; trained arms are {artifacts.TRAINED_ARMS}")
        if self.league != (self.arm in artifacts.LEAGUE_ARMS):
            raise ValueError(f"league mode runs exactly in the league arms {artifacts.LEAGUE_ARMS}")
        if self.min_tables < MIN_TABLES and not self.smoke:
            raise ValueError(f"a registered run uses at least {MIN_TABLES} tables per update; smoke runs say smoke=True")
        if self.tables_per_update < self.min_tables:
            raise ValueError(f"tables_per_update {self.tables_per_update} is below min_tables {self.min_tables}")
        if self.tables_drawn < self.tables_per_update or self.group_size < 2:
            raise ValueError("tables_drawn must cover tables_per_update and a group needs at least 2 searches")
        if not 0 < self.train_fraction <= 1:
            raise ValueError("train_fraction must be in (0, 1]")


@dataclass
class _Run:
    env: SearchEnv
    policy: LLMPolicy
    index: int
    steps: list[tuple[Observation, StepOutput]] = field(default_factory=list)


@dataclass
class _Item:
    prompt: list[int]
    completion: list[int]
    mask: np.ndarray
    sampled: np.ndarray
    advantage: float


def sequence_logprobs(model, prompts: Sequence[list[int]], completions: Sequence[list[int]], temperature: float,
                      device: str, pad_id: int, with_grad: bool):
    """Per-token log-probabilities of each completion after its prompt, at the sampling temperature.

    Rows are left-padded with explicit position ids, so a padded row scores
    as it would alone; only the completion positions' logits are kept.
    """
    import torch

    lengths = [len(c) for c in completions]
    width = max(len(p) + len(c) for p, c in zip(prompts, completions))
    longest = max(lengths)
    ids = torch.full((len(prompts), width), pad_id, dtype=torch.long)
    attention = torch.zeros((len(prompts), width), dtype=torch.long)
    for i, (p, c) in enumerate(zip(prompts, completions)):
        row = list(p) + list(c)
        ids[i, width - len(row):] = torch.tensor(row, dtype=torch.long)
        attention[i, width - len(row):] = 1
    positions = (attention.cumsum(-1) - 1).clamp(min=0)
    ids, attention, positions = ids.to(device), attention.to(device), positions.to(device)
    context = torch.enable_grad() if with_grad else torch.no_grad()
    with context:
        logits = model(input_ids=ids, attention_mask=attention, position_ids=positions, use_cache=False,
                       logits_to_keep=longest + 1).logits[:, :-1].float()
        logp = torch.log_softmax(logits / float(temperature), dim=-1)
        chosen = logp.gather(-1, ids[:, width - longest:].unsqueeze(-1)).squeeze(-1)
    return [chosen[i, longest - n:] for i, n in enumerate(lengths)]


class GRPOTrainer:
    """Trains one policy's LoRA adapter on the RL core's tables."""

    def __init__(self, model, tokenizer, policy: LLMPolicy, core: RLCore, cfg: TrainConfig, root: str | Path,
                 model_spec, algo=None, objective=None, adapter: str = "policy", ref_adapter: str | None = None,
                 device: str = "cpu", extra_config: dict[str, Any] | None = None):
        import torch

        self.objective = objective or importlib.import_module("leaguetst.rl4.objective")
        self.algo = algo if algo is not None else self.objective.MAIN
        self.model, self.tokenizer, self.policy, self.core, self.cfg = model, tokenizer, policy, core, cfg
        self.adapter, self.ref_adapter, self.device = adapter, ref_adapter, device
        self.backend = policy.generator.backend
        if self.backend.shares_model and policy.adapter != adapter:
            raise ValueError("with a shared model the policy must sample from the adapter being trained")
        self.out = artifacts.policy_dir(root, cfg.arm, cfg.policy_index, cfg.rerun_tag)
        self.out.mkdir(parents=True, exist_ok=True)
        self.params = [p for p in model.parameters() if p.requires_grad]
        if not self.params:
            raise ValueError("the model has no trainable parameters; attach a trainable LoRA adapter first")
        self.optimizer = torch.optim.AdamW(self.params, lr=cfg.peak_lr, weight_decay=0.0)
        torch.manual_seed(derive_seed(cfg.seed, cfg.policy_index, 11))
        self.rng = np.random.default_rng(derive_seed(cfg.seed, cfg.policy_index, 12))
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self.temperature = policy.generator.spec.temperature
        self.constant = float(self._spec("token_sum_constant", policy.generator.spec.max_tokens))
        self._check_contract(policy)
        self.update_index = 0
        self.pool: dict[str, LLMPolicy] = {}
        self.pool_paths: dict[str, Path] = {}
        self.best: tuple[float, int] | None = None
        self.stale = 0
        self.config = {"train": cfg, "algo": artifacts.plain_config(self.algo), "prompt": policy.prompt_spec,
                       "decode": policy.generator.spec, "model": model_spec.record(), "lora": self._lora_record(),
                       "adapter": adapter, "ref_adapter": ref_adapter, "backend": type(self.backend).__name__,
                       "objective_module": getattr(self.objective, "__name__", str(self.objective)),
                       **(extra_config or {})}
        (self.out / "run.json").write_text(json.dumps(artifacts.plain_config(
            {"config": self.config, "git_hash": artifacts.git_hash(), "venue": artifacts.venue(),
             "versions": artifacts.versions()}), indent=1, sort_keys=True))

    def _lora_record(self) -> dict[str, Any]:
        config = getattr(self.model, "peft_config", {}).get(self.adapter)
        if config is None:
            return {}
        return {k: (sorted(v) if isinstance(v, set) else v) for k, v in config.to_dict().items()}

    def _spec(self, name: str, default: Any) -> Any:
        return getattr(self.algo, name, default)

    def _check_contract(self, policy: LLMPolicy) -> None:
        """Refuse a run whose config, update rule, decoder and core disagree, before any rollout."""
        problems = []
        lr = self._spec("lr", None)
        if lr is not None and float(lr) != float(self.cfg.peak_lr):
            problems.append(f"peak_lr {self.cfg.peak_lr} is not the AlgoSpec's lr {lr}")
        if hasattr(self.algo, "sampler_ratio_cap") and self.algo.sampler_ratio_cap != self.cfg.is_cap:
            problems.append(f"is_cap {self.cfg.is_cap} is not the AlgoSpec's sampler_ratio_cap "
                            f"{self.algo.sampler_ratio_cap}")
        if self._spec("aggregation", "token_sum") == "token_sum" and policy.generator.spec.max_tokens > self.constant:
            problems.append(f"completions may run to {policy.generator.spec.max_tokens} tokens, above the "
                            f"token_sum_constant {self.constant:g} (the registered completion cap)")
        if not self.cfg.smoke:
            preset = getattr(self.core, "preset", None) or MAIN_V4
            problems += run_contract_problems(self.cfg, policy, self._lora_record(), preset)
            problems += bundle_problems(self.core)
        if problems:
            raise ValueError("; ".join(problems))
        check = getattr(self.core, "check_config", None)
        if check is not None:
            check(self.cfg, self.algo)

    def _k_for(self, obs: Observation) -> int:
        hook = getattr(self.core, "proposals_per_step", None)
        return int(hook(obs, self.cfg.k)) if hook is not None else int(self.cfg.k)

    def _run_searches(self, specs: Sequence[tuple[Any, int, int, LLMPolicy]], tag: int) -> tuple[list[_Run], int]:
        """Lockstep searches; returns the runs and how many hit max_steps before the env ended them."""
        runs = [_Run(self.core.new_search(t, s, g), p, i) for i, (t, s, g, p) in enumerate(specs)]
        for step in range(self.cfg.max_steps):
            active = [r for r in runs if not r.env.done]
            if not active:
                break
            observations = [r.env.observation() for r in active]
            items = [(r.policy, o, self._k_for(o),
                      derive_seed(self.cfg.seed, self.cfg.policy_index, tag, r.index, step))
                     for r, o in zip(active, observations)]
            for r, o, out in zip(active, observations, step_many(items)):
                r.env.submit(out)
                r.steps.append((o, out))
        return runs, sum(not r.env.done for r in runs)

    def _select_rivals(self, table: Any) -> list[str]:
        names = list(self.pool)
        hook = getattr(self.core, "select_rivals", None)
        if hook is not None:
            chosen = list(hook(names, self.cfg.league_rivals, table, self.rng))
        else:
            chosen = [names[int(i)] for i in self.rng.integers(len(names), size=self.cfg.league_rivals)]
        unknown = [c for c in chosen if c not in self.pool]
        if unknown:
            raise KeyError(f"the core chose rivals outside the pool: {unknown}")
        return chosen

    def _advantages(self, trajectories: Sequence[Trajectory]) -> list[list[float]]:
        """B's advantages for a core without batch_advantages: group advantage of the terminal returns plus each
        step's credit from the core."""
        returns = [float(t.terminal_reward) for t in trajectories]
        group = self.objective.group_advantages(returns, self._spec("estimator", "grpo"),
                                                std_norm=self._spec("std_norm", False))
        return [[float(group[i]) + float(r) for r in t.step_rewards] for i, t in enumerate(trajectories)]

    def collect(self, update: int) -> tuple[list[tuple[str, list[Trajectory], list[_Run], list[list[float]]]], dict]:
        """Groups of complete searches on non-flat training tables, with per-step advantages."""
        cfg, kept, drawn, flat, filtered, capped = self.cfg, [], 0, 0, 0, 0
        all_returns: list[float] = []
        batch = getattr(self.core, "batch_advantages", None)
        for round_index in range(cfg.draw_rounds):
            if len(kept) >= cfg.tables_per_update:
                break
            tables = list(self.core.training_tables(cfg.tables_drawn, update, self.rng))
            ids = [self.core.table_id(t) for t in tables]
            refuse_held_out(ids)
            drawn += len(tables)
            specs, owners = [], []
            for ti, table in enumerate(tables):
                group_seed = derive_seed(cfg.seed, cfg.policy_index, update, round_index, ti)
                for j in range(cfg.group_size):
                    specs.append((table, derive_seed(group_seed, j), group_seed, self.policy))
                    owners.append((ti, "learner", None))
                if cfg.league:
                    for r, name in enumerate(self._select_rivals(table)):
                        specs.append((table, derive_seed(group_seed, 1000 + r), group_seed, self.pool[name]))
                        owners.append((ti, "rival", name))
            runs, n_capped = self._run_searches(specs, derive_seed(update, round_index))
            capped += n_capped
            finished = []
            for ti, table in enumerate(tables):
                learners = [r for r, o in zip(runs, owners) if o[0] == ti and o[1] == "learner"]
                if cfg.league:
                    rivals = [(r, o[2]) for r, o in zip(runs, owners) if o[0] == ti and o[1] == "rival"]
                    finish = getattr(self.core, "finish_league_group", None)
                    if finish is None:
                        raise AttributeError("league mode needs core.finish_league_group(learners, rivals, names)")
                    trajectories = list(finish([r.env for r in learners], [r.env for r, _ in rivals],
                                               [n for _, n in rivals]))
                else:
                    trajectories = list(self.core.finish_group([r.env for r in learners]))
                if len(trajectories) != len(learners):
                    raise ValueError("the core returned a trajectory count unlike the group's")
                for traj, run in zip(trajectories, learners):
                    if len(traj.step_rewards) != len(run.steps):
                        raise ValueError(f"table {ids[ti]}: {len(traj.step_rewards)} step rewards for "
                                         f"{len(run.steps)} steps")
                returns = [float(t.terminal_reward) for t in trajectories]
                all_returns += returns
                record = getattr(self.core, "record_league", None)
                if cfg.league and record is not None:
                    record({"update": update, "table_id": ids[ti], "learner_returns": returns,
                            "rivals": [o[2] for o in owners if o[0] == ti and o[1] == "rival"]})
                no_credit = all(abs(float(r)) <= 1e-12 for t in trajectories for r in t.step_rewards)
                is_flat = no_credit and self.objective.is_flat(returns, self._spec("flat_threshold", 1e-9))
                finished.append((ids[ti], trajectories, learners, is_flat))
            if batch is not None:
                for (code, trajectories, learners, is_flat), advantages in zip(
                        finished, batch([f[1] for f in finished], self.algo)):
                    if advantages is None:
                        flat += int(is_flat)
                        filtered += int(not is_flat)
                    else:
                        kept.append((code, trajectories, learners, [list(map(float, a)) for a in advantages]))
                continue
            for code, trajectories, learners, is_flat in finished:
                if self._spec("dynamic_sampling", True) and is_flat:
                    flat += 1
                elif len(kept) < cfg.tables_per_update:
                    kept.append((code, trajectories, learners, self._advantages(trajectories)))
        steps = [out for _, _, runs, _ in kept for run in runs for _, out in run.steps]
        llm = [s for s in steps if isinstance(s, LLMStepOutput)]
        stats = {"tables_drawn": drawn, "groups_kept": len(kept), "flat_dropped": flat, "filtered": filtered,
                 "steps_capped": capped,
                 "return_mean": float(np.mean(all_returns)) if all_returns else None,
                 "return_sd": float(np.std(all_returns)) if all_returns else None,
                 "kept_return_mean": float(np.mean([t.terminal_reward for _, ts, _, _ in kept for t in ts]))
                 if kept else None,
                 "steps": len(steps), "accepted_per_step": float(np.mean([len(s.proposals) for s in steps]))
                 if steps else None,
                 "answer_errors": sum(1 for s in llm if s.error), "rejected": sum(len(s.rejected) for s in llm),
                 "forced_close": sum(1 for s in llm if s.forced_close),
                 "eos_in_reasoning": sum(1 for s in llm if s.finish == "eos_in_reasoning"),
                 "reasoning_tokens_mean": float(np.mean([s.reasoning_tokens for s in llm])) if llm else None,
                 "completion_tokens_mean": float(np.mean([len(s.token_ids) for s in llm])) if llm else None}
        core_stats = getattr(self.core, "update_stats", None)
        if core_stats is not None:
            stats["core"] = core_stats()
        return kept, stats

    def _items(self, kept) -> list[_Item]:
        items = []
        use_kl = float(self._spec("kl", 0.0)) > 0
        for _, _, runs, advantages in kept:
            for run, adv in zip(runs, advantages):
                for (_, out), a in zip(run.steps, adv):
                    if not isinstance(out, LLMStepOutput) or not out.token_ids:
                        continue
                    if self.cfg.train_fraction < 1 and self.rng.random() >= self.cfg.train_fraction:
                        continue
                    mask = np.asarray(out.loss_mask, dtype=bool)
                    if not mask.any() or (a == 0.0 and not use_kl):
                        continue
                    items.append(_Item(out.prompt_ids, out.token_ids, mask, np.asarray(out.logprobs, dtype=float),
                                       float(a)))
        return items

    def _logprob_pass(self, items: Sequence[_Item], adapter: str | None) -> list[np.ndarray]:
        out = []
        self.model.eval()
        with use_adapter(self.model, adapter):
            for start in range(0, len(items), self.cfg.micro_batch):
                chunk = items[start:start + self.cfg.micro_batch]
                rows = sequence_logprobs(self.model, [i.prompt for i in chunk], [i.completion for i in chunk],
                                         self.temperature, self.device, self.pad_id, with_grad=False)
                out += [r.detach().cpu().numpy().astype(float) for r in rows]
        return out

    def token_weights(self, new: np.ndarray, old: np.ndarray, sampled: np.ndarray, advantage: float,
                      ref: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, float]]:
        """Per-token weights g of one completion's sampled tokens (loss -sum(g * new), g held fixed), before the
        aggregation scale: the clipped surrogate times min(exp(old - sampled), is_cap), plus the ratio times the KL
        term in the AlgoSpec's direction; objective.token_weights row by row."""
        obj = self.objective
        weights, diag = obj.clipped_weights(new, old, np.full(np.shape(new), float(advantage)),
                                            self._spec("clip_low", 0.2), self._spec("clip_high", 0.28))
        weights = np.asarray(weights, dtype=float)
        stats = {"clip_fraction": float(diag.get("clip_fraction", 0.0)), "ratio_max": float(diag.get("ratio_max", 1.0))}
        if self.cfg.is_cap is not None:
            correction = np.minimum(np.exp(old - sampled), self.cfg.is_cap)
            weights = weights * correction
            stats["is_weight"] = float(correction.mean())
        if ref is not None:
            kl_w, k3 = obj.kl_weights(new, ref, float(self._spec("kl", 0.0)), self._spec("kl_direction", None))
            weights = weights + np.exp(new - old) * np.asarray(kl_w, dtype=float)
            stats["kl_k3"] = float(k3)
        return weights, stats

    def train_on(self, items: Sequence[_Item], update: int) -> dict[str, Any]:
        """The clipped-surrogate update on one batch of completions."""
        import torch

        obj, spec = self.objective, self.algo
        old = self._logprob_pass(items, self.adapter)
        gaps = np.concatenate([np.abs(o[i.mask] - i.sampled[i.mask]) for o, i in zip(old, items)])
        mismatch = {"mean": float(gaps.mean()) if gaps.size else 0.0, "max": float(gaps.max()) if gaps.size else 0.0}
        if mismatch["mean"] > self.cfg.mismatch_limit:
            raise MismatchStop(f"sampled and recomputed log-probabilities differ by {mismatch['mean']:.4f} per token",
                               gap=mismatch["mean"])
        kl = float(self._spec("kl", 0.0))
        ref = self._logprob_pass(items, self.ref_adapter) if kl > 0 else None
        lr = self.cfg.peak_lr * float(obj.lr_at(update, self.cfg.updates, int(self._spec("warmup", 0)),
                                                float(self._spec("lr_floor", 0.1)), self._spec("schedule", "cosine")))
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        aggregation = self._spec("aggregation", "token_sum")
        clip_fracs, ratio_max, k3s, grad_norms, losses, is_means = [], [], [], [], [], []
        self.model.train()
        with use_adapter(self.model, self.adapter):
            for _ in range(int(self._spec("inner_epochs", 1))):
                order = self.rng.permutation(len(items))
                for batch in np.array_split(order, min(int(self._spec("minibatches", 1)), len(items))):
                    lengths = [int(items[i].mask.sum()) for i in batch]
                    scale = np.asarray(obj.token_scale(lengths, aggregation, self.constant * len(batch)), dtype=float)
                    self.optimizer.zero_grad(set_to_none=True)
                    total = 0.0
                    for start in range(0, len(batch), self.cfg.micro_batch):
                        micro = batch[start:start + self.cfg.micro_batch]
                        new = sequence_logprobs(self.model, [items[i].prompt for i in micro],
                                                [items[i].completion for i in micro], self.temperature, self.device,
                                                self.pad_id, with_grad=True)
                        terms = []
                        for j, i in enumerate(micro):
                            item = items[i]
                            chosen = new[j][torch.as_tensor(item.mask, device=new[j].device)]
                            values = chosen.detach().cpu().numpy().astype(float)
                            weights, diag = self.token_weights(values, old[i][item.mask], item.sampled[item.mask],
                                                               item.advantage,
                                                               ref[i][item.mask] if ref is not None else None)
                            clip_fracs.append(diag["clip_fraction"])
                            ratio_max.append(diag["ratio_max"])
                            if "kl_k3" in diag:
                                k3s.append(diag["kl_k3"])
                            if "is_weight" in diag:
                                is_means.append(diag["is_weight"])
                            weights = weights * scale[start + j]
                            terms.append(-(torch.as_tensor(weights, dtype=chosen.dtype, device=chosen.device)
                                           * chosen).sum())
                        loss = torch.stack(terms).sum()
                        loss.backward()
                        total += float(loss.detach())
                    grad_norms.append(float(torch.nn.utils.clip_grad_norm_(self.params, self.cfg.max_grad_norm)))
                    if not (math.isfinite(total) and math.isfinite(grad_norms[-1])):
                        raise NonFiniteLoss(f"update {update}: loss {total}, gradient norm {grad_norms[-1]}")
                    self.optimizer.step()
                    losses.append(total)
        self.model.eval()
        return {"items": len(items), "tokens": int(sum(i.mask.sum() for i in items)), "lr": lr,
                "mismatch": mismatch, "clip_fraction": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
                "ratio_max": float(np.max(ratio_max)) if ratio_max else 1.0,
                "kl_k3": float(np.mean(k3s)) if k3s else None, "grad_norm_mean": float(np.mean(grad_norms)),
                "loss_sum": float(np.sum(losses)), "optimizer_steps": len(grad_norms),
                "is_weight_mean": float(np.mean(is_means)) if is_means else None}

    def _sync(self, update: int) -> None:
        """Serve the new adapter from a sampler that does not share the model (vLLM)."""
        if self.backend.shares_model:
            return
        path = artifacts.save_adapter(self.model, self.adapter, self.out / "live" / f"update_{update:04d}")
        self.backend.add_adapter(self.policy.adapter, path)
        for old in sorted((self.out / "live").glob("update_*"))[:-2]:
            shutil.rmtree(old, ignore_errors=True)

    def snapshot(self, update: int) -> str:
        """Freeze the current adapter as a league member."""
        name = f"snap{update:04d}"
        path = artifacts.save_adapter(self.model, self.adapter, self.out / "league" / f"snapshot_{update:04d}")
        digest = artifacts.record_snapshot(path)
        self.backend.add_adapter(name, path)
        self.pool[name] = LLMPolicy(name, self.policy.generator, self.policy.prompt_spec, self.policy.chat_kwargs,
                                    name, self.policy.feasible)
        self.pool_paths[name] = path
        snapshots = [n for n in self.pool if n.startswith("snap")]
        while len(snapshots) > self.cfg.pool_size:
            oldest = snapshots.pop(0)
            del self.pool[oldest]
            self.pool_paths.pop(oldest, None)
            if self.backend.shares_model and oldest in getattr(self.model, "peft_config", {}):
                self.model.delete_adapter(oldest)
        artifacts.append_jsonl(self.out / "league.jsonl", {"update": update, "snapshot": name,
                                                           "path": str(Path(path).relative_to(self.out)),
                                                           "adapter_sha256": digest, "pool": list(self.pool)})
        return name

    def evaluate(self, update: int) -> float:
        """Mean terminal return on the meta-validation tables at fixed, paired seeds."""
        start = time.perf_counter()
        tables = list(self.core.validation_tables())
        ids = [self.core.table_id(t) for t in tables]
        refuse_held_out(ids)
        specs, owner = [], []
        for ti, table in enumerate(tables):
            group_seed = derive_seed(77, ti)
            for j in range(self.cfg.eval_searches):
                specs.append((table, derive_seed(group_seed, j), group_seed, self.policy))
                owner.append(ti)
        runs, capped = self._run_searches(specs, derive_seed(77, 0))
        per_table = []
        for ti in range(len(tables)):
            group = [r.env for r, o in zip(runs, owner) if o == ti]
            per_table.append(float(np.mean([t.terminal_reward for t in self.core.finish_group(group)])))
        value = float(np.mean(per_table)) if per_table else float("nan")
        if self.best is None or value > self.best[0]:
            self.best, self.stale = (value, update), 0
        else:
            self.stale += 1
        artifacts.append_jsonl(self.out / "eval.jsonl", {"update": update, "validation_return": value,
                                                         "per_table": dict(zip(ids, per_table)),
                                                         "steps_capped": capped,
                                                         "seconds": time.perf_counter() - start,
                                                         "best": list(self.best)})
        return value

    def checkpoint(self, update: int, validation: float | None) -> dict[str, Any]:
        return artifacts.save_checkpoint(self.model, self.adapter, self.out / "checkpoints" / f"update_{update:04d}",
                                         self.config, {"update": update, "validation_return": validation,
                                                       "arm": self.cfg.arm, "policy_index": self.cfg.policy_index})

    def update(self, update: int) -> dict[str, Any]:
        """One collect-and-train step; returns its metrics row."""
        import torch

        self.update_index = update
        cuda = str(self.device).startswith("cuda")
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        before = (self.policy.generator.totals.new_tokens, self.policy.generator.totals.seconds)
        start = time.perf_counter()
        kept, stats = self.collect(update)
        rollout = time.perf_counter() - start
        items = self._items(kept)
        row: dict[str, Any] = {"update": update, **stats}
        train_seconds = 0.0
        if items:
            if self.cfg.colocate:
                self.backend.sleep()
            mark = time.perf_counter()
            try:
                row.update(self.train_on(items, update))
            except (MismatchStop, NonFiniteLoss) as stop:
                row["stopped"] = str(stop)
                artifacts.append_jsonl(self.out / "updates.jsonl", row)
                raise
            finally:
                if self.cfg.colocate:
                    self.backend.wake()
            train_seconds = time.perf_counter() - mark
            self._sync(update + 1)
        else:
            row["no_update"] = True
        tokens = self.policy.generator.totals.new_tokens - before[0]
        gen_seconds = self.policy.generator.totals.seconds - before[1]
        row.update({"seconds_rollout": rollout, "seconds_train": train_seconds,
                    "seconds_update": time.perf_counter() - start, "decode_tokens": tokens,
                    "decode_tokens_per_s": tokens / gen_seconds if gen_seconds > 0 else None,
                    "peak_gb": device_peak_gb() if cuda else None})
        return row

    def _state_path(self) -> Path:
        return self.out / "state" / "state.pt"

    def save_state(self, done: int, checkpoints: dict[int, str], last_saved: int | None) -> None:
        """The full state after ``done`` updates, written atomically."""
        import torch

        core_state = getattr(self.core, "state_dict", None)
        state = {"done": done, "checkpoints": dict(checkpoints), "last_saved": last_saved,
                 "params": {n: p.detach().cpu().clone() for n, p in self.model.named_parameters() if p.requires_grad},
                 "optimizer": self.optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
                 "numpy_rng": self.rng.bit_generator.state, "best": self.best, "stale": self.stale,
                 "pool": {name: str(path) for name, path in self.pool_paths.items()},
                 "core": core_state() if core_state is not None else None}
        path = self._state_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)

    def load_state(self) -> dict[str, Any]:
        """Restore the state save_state wrote; returns it."""
        import torch

        state = torch.load(self._state_path(), weights_only=False)
        named = dict(self.model.named_parameters())
        with torch.no_grad():
            for name, value in state["params"].items():
                named[name].copy_(value.to(named[name].device))
        self.optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        self.rng.bit_generator.state = state["numpy_rng"]
        self.best, self.stale = state["best"], state["stale"]
        for name, path in state["pool"].items():
            self.backend.add_adapter(name, path)
            self.pool[name] = LLMPolicy(name, self.policy.generator, self.policy.prompt_spec, self.policy.chat_kwargs,
                                        name, self.policy.feasible)
            self.pool_paths[name] = Path(path)
        load_core = getattr(self.core, "load_state_dict", None)
        if state["core"] is not None and load_core is not None:
            load_core(state["core"])
        return state

    def _truncate_logs(self, done: int) -> None:
        """Drop log rows written after the saved state (an interrupted update is redone)."""
        for name, limit in (("updates.jsonl", done - 1), ("eval.jsonl", done), ("league.jsonl", done)):
            path = self.out / name
            if path.exists():
                keep = [line for line in path.read_text().splitlines()
                        if line.strip() and json.loads(line)["update"] <= limit]
                path.write_text("".join(line + "\n" for line in keep))

    def _mark_failed(self, update: int, reason: str) -> None:
        (self.out / "FAILED.json").write_text(json.dumps({"update": update, "reason": reason,
                                                          "git_hash": artifacts.git_hash(), "venue": artifacts.venue()},
                                                         indent=1, default=str))

    def _count_start(self, update: int) -> None:
        """Record that ``update`` is being started; the MAX_STARTS-th start of the same update marks the policy failed."""
        path = self.out / "state" / "starts.json"
        starts = json.loads(path.read_text()) if path.exists() else {}
        starts[str(update)] = starts.get(str(update), 0) + 1
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(starts, sort_keys=True))
        if starts[str(update)] > MAX_STARTS:
            reason = f"update {update} interrupted {MAX_STARTS} times"
            self._mark_failed(update, reason)
            raise PolicyFailed(reason)

    def run(self, resume: bool = False) -> dict[str, Any]:
        """All updates with evaluation, checkpoints, league snapshots and early stopping; with ``resume``, continue from
        the saved state (a finished policy returns its summary, a failed one raises PolicyFailed)."""
        cfg = self.cfg
        if (self.out / "FAILED.json").exists():
            raise PolicyFailed((self.out / "FAILED.json").read_text())
        from leaguetst.rl4.llm.firewall import ENV_LOG, breaches_of

        breaches = breaches_of(os.environ.get(ENV_LOG), f"attempt4-{cfg.arm}-p{cfg.policy_index}")
        if breaches:
            self._mark_failed(-1, f"firewall breach in an earlier job of this policy: {breaches[0]}")
            raise PolicyFailed(breaches[0])
        if resume and (self.out / "DONE.json").exists():
            return json.loads((self.out / "summary.json").read_text())
        first, checkpoints, last_saved = 0, {}, None
        if resume and self._state_path().exists():
            state = self.load_state()
            first, checkpoints, last_saved = state["done"], dict(state["checkpoints"]), state["last_saved"]
            self._truncate_logs(first)
        else:
            self._sync(0)
            if cfg.league:
                self.snapshot(0)
        if first > 0:
            self._sync(first)
        rows = [json.loads(line) for line in (self.out / "updates.jsonl").read_text().splitlines() if line.strip()] \
            if first > 0 and (self.out / "updates.jsonl").exists() else []
        stopped = cfg.patience is not None and self.stale >= cfg.patience and first > 0
        for update in range(first, cfg.updates):
            if stopped:
                break
            self._count_start(update)
            try:
                row = self.update(update)
            except (MismatchStop, NonFiniteLoss, FirewallBreach) as failure:
                self._mark_failed(update, f"{type(failure).__name__}: {failure}")
                raise
            done = update + 1
            if cfg.league and done % cfg.snapshot_every == 0:
                self.snapshot(done)
            validation = None
            if done % cfg.eval_every == 0 or done == cfg.updates:
                validation = self.evaluate(done)
                row["validation_return"] = validation
            if done % cfg.checkpoint_every == 0 or done == cfg.updates:
                checkpoints[done] = self.checkpoint(done, validation)["adapter_sha256"]
                last_saved = done
            artifacts.append_jsonl(self.out / "updates.jsonl", row)
            rows.append(row)
            self.save_state(done, checkpoints, last_saved)
            stopped = cfg.patience is not None and self.stale >= cfg.patience
        if rows and last_saved != rows[-1]["update"] + 1:
            final = rows[-1]["update"] + 1
            checkpoints[final] = self.checkpoint(final, rows[-1].get("validation_return"))["adapter_sha256"]
        summary = {"updates": len(rows), "seconds_per_update": [r["seconds_update"] for r in rows],
                   "best": list(self.best) if self.best else None, "checkpoints": checkpoints,
                   "stopped_early": len(rows) < cfg.updates}
        (self.out / "summary.json").write_text(json.dumps(artifacts.plain_config(summary), indent=1))
        (self.out / "job.json").write_text(json.dumps(artifacts.plain_config(
            {"git_hash": artifacts.git_hash(), "venue": artifacts.venue(), "versions": artifacts.versions(),
             "adapter_sha256": checkpoints, "best": summary["best"], "config": self.config}), indent=1,
            sort_keys=True))
        (self.out / "DONE.json").write_text(json.dumps({"updates": len(rows), "git_hash": artifacts.git_hash()}))
        return summary
