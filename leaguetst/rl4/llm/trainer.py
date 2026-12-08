"""GRPO over whole searches, around the RL core (design.md section 5).

One update:

1. draw ``tables_drawn`` training tables from the core (the screens refuse
   any held-out name before a step is sampled); on each, run ``group_size``
   complete searches with the current policy, sharing the group's seed draws,
   every search of every table stepped in lockstep so one generate call
   serves them all; in league mode, also run ``league_rivals`` searches on the
   same table by frozen past snapshots of this policy (or the base), chosen
   by the core;
2. score each table's group with the core (finish_group, or
   finish_league_group in league mode); advantages are the objective's group
   advantages of the terminal returns plus each step's credit from the core
   (or the core's own ``advantages`` hook); a group with equal returns and no
   step credit is dropped (dynamic sampling); keep the first
   ``tables_per_update`` (at least 32) non-flat groups;
3. recompute the completions' log-probabilities under the current adapter
   (the old policy of the clipped ratio; the sampler's own log-probabilities
   feed the mismatch stop, A22's 0.05 per token, and, if ``is_cap`` is set,
   a truncated importance weight min(exp(old - sampled), is_cap) per token
   for the sampler/trainer gap), and the reference's if the KL weight is
   above 0;
4. ``inner_epochs`` passes over ``minibatches`` minibatches: the loss is
   -sum(weight * logp) with the weights from objective.clipped_weights and
   objective.kl_weights, scaled by objective.token_scale; gradient clipping,
   AdamW, the objective's warmup and cosine schedule.

Every ``eval_every`` updates the policy searches the core's meta-validation
tables at fixed seeds (paired across checkpoints); every
``checkpoint_every`` updates the adapter is saved with sha256 and the full
config (artifacts.py). With a vLLM sampler the new adapter is saved and
re-registered after each update, and the engine sleeps while the trainer
runs (colocate).

The objective is leaguetst.rl4.objective (developer A). The trainer calls
AlgoSpec (or MAIN), group_advantages, is_flat, clipped_weights, kl_weights,
token_scale and lr_at, with the signatures used below.
"""

from __future__ import annotations

import importlib
import json
import math
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from leaguetst.rl4.interfaces import Observation, StepOutput, Trajectory
from leaguetst.rl4.llm import artifacts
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
    advantages(trajectories, algo), select_rivals(pool, n, table, rng),
    finish_league_group(learner_envs, rival_envs, rival_names), record_league(row)."""

    def training_tables(self, n: int, update: int, rng: np.random.Generator) -> Sequence[Any]: ...

    def table_id(self, table: Any) -> str: ...

    def new_search(self, table: Any, search_seed: int, group_seed: int) -> SearchEnv: ...

    def finish_group(self, envs: Sequence[SearchEnv]) -> list[Trajectory]: ...

    def validation_tables(self) -> Sequence[Any]: ...


class MismatchStop(RuntimeError):
    """Sampled and recomputed log-probabilities differ by more than the registered limit."""


@dataclass(frozen=True)
class TrainConfig:
    """One trained policy's run; arms differ from the main config in one field at a time."""

    arm: str = "grpo_v3"
    policy_index: int = 0
    updates: int = 150
    tables_per_update: int = MIN_TABLES
    tables_drawn: int = 40
    draw_rounds: int = 2
    min_tables: int = MIN_TABLES
    group_size: int = 8
    k: int = 8
    max_steps: int = 64
    train_fraction: float = 1.0
    micro_batch: int = 4
    peak_lr: float = 2e-5
    max_grad_norm: float = 1.0
    eval_every: int = 10
    eval_searches: int = 2
    checkpoint_every: int = 10
    patience: int | None = None
    mismatch_limit: float = 0.05
    is_cap: float | None = None
    seed: int = 0
    colocate: bool = True
    league: bool = False
    league_rivals: int = 4
    snapshot_every: int = 10
    pool_size: int = 8
    smoke: bool = False
    rerun_tag: str | None = None

    def __post_init__(self) -> None:
        if self.arm not in artifacts.ARMS:
            raise ValueError(f"unknown arm {self.arm}")
        if self.league != (self.arm == "league_v3"):
            raise ValueError("league mode runs exactly in the league_v3 arm")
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
        self.algo = algo if algo is not None else getattr(self.objective, "MAIN", None) or self.objective.AlgoSpec()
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
        self.constant = float(policy.generator.spec.max_tokens)
        self.baseline: float | None = None
        self.update_index = 0
        self.pool: dict[str, LLMPolicy] = {}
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

    def _k_for(self, obs: Observation) -> int:
        hook = getattr(self.core, "proposals_per_step", None)
        if hook is not None:
            return int(hook(obs, self.cfg.k))
        return max(1, min(self.cfg.k, math.ceil(obs.budget_total - obs.budget_used)))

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
        hook = getattr(self.core, "advantages", None)
        if hook is not None:
            return [list(map(float, a)) for a in hook(trajectories, self.algo)]
        returns = [float(t.terminal_reward) for t in trajectories]
        estimator = self._spec("estimator", "grpo")
        baseline = self.baseline if estimator == "reinforce" else None
        group = self.objective.group_advantages(returns, estimator, std_norm=self._spec("std_norm", False),
                                                baseline=baseline)
        return [[float(group[i]) + float(r) for r in t.step_rewards] for i, t in enumerate(trajectories)]

    def collect(self, update: int) -> tuple[list[tuple[str, list[Trajectory], list[_Run], list[list[float]]]], dict]:
        """Groups of complete searches on non-flat training tables, with per-step advantages."""
        cfg, kept, drawn, flat, capped = self.cfg, [], 0, 0, 0
        all_returns: list[float] = []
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
                threshold = self._spec("flat_threshold", 1e-9)
                if (self._spec("dynamic_sampling", True) and no_credit
                        and self.objective.is_flat(returns, threshold)):
                    flat += 1
                    continue
                if len(kept) < cfg.tables_per_update:
                    kept.append((ids[ti], trajectories, learners, self._advantages(trajectories)))
        if all_returns:
            decay = float(self._spec("baseline_decay", 0.9))
            mean = float(np.mean(all_returns))
            self.baseline = mean if self.baseline is None else decay * self.baseline + (1 - decay) * mean
        steps = [out for _, _, runs, _ in kept for run in runs for _, out in run.steps]
        llm = [s for s in steps if isinstance(s, LLMStepOutput)]
        stats = {"tables_drawn": drawn, "groups_kept": len(kept), "flat_dropped": flat, "steps_capped": capped,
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

    def train_on(self, items: Sequence[_Item], update: int) -> dict[str, Any]:
        """The clipped-surrogate update on one batch of completions."""
        import torch

        obj, spec = self.objective, self.algo
        old = self._logprob_pass(items, self.adapter)
        gaps = np.concatenate([np.abs(o[i.mask] - i.sampled[i.mask]) for o, i in zip(old, items)])
        mismatch = {"mean": float(gaps.mean()) if gaps.size else 0.0, "max": float(gaps.max()) if gaps.size else 0.0}
        if mismatch["mean"] > self.cfg.mismatch_limit:
            raise MismatchStop(f"sampled and recomputed log-probabilities differ by {mismatch['mean']:.4f} per token")
        kl = float(self._spec("kl", 0.0))
        ref = self._logprob_pass(items, self.ref_adapter) if kl > 0 else None
        lr = self.cfg.peak_lr * float(obj.lr_at(update, self.cfg.updates, int(self._spec("warmup", 0)),
                                                float(self._spec("lr_floor", 0.1))))
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        clip_low, clip_high = self._spec("clip_low", 0.2), self._spec("clip_high", 0.28)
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
                            weights, diag = obj.clipped_weights(values, old[i][item.mask],
                                                                np.full(values.shape, item.advantage), clip_low,
                                                                clip_high)
                            weights = np.asarray(weights, dtype=float)
                            clip_fracs.append(float(diag.get("clip_fraction", 0.0)))
                            ratio_max.append(float(diag.get("ratio_max", 1.0)))
                            if ref is not None:
                                kl_w, k3 = obj.kl_weights(values, ref[i][item.mask], kl)
                                weights = weights + np.asarray(kl_w, dtype=float)
                                k3s.append(float(k3))
                            if self.cfg.is_cap is not None:
                                correction = np.minimum(np.exp(old[i][item.mask] - item.sampled[item.mask]),
                                                        self.cfg.is_cap)
                                is_means.append(float(correction.mean()))
                                weights = weights * correction
                            weights = weights * scale[start + j]
                            terms.append(-(torch.as_tensor(weights, dtype=chosen.dtype, device=chosen.device)
                                           * chosen).sum())
                        loss = torch.stack(terms).sum()
                        loss.backward()
                        total += float(loss.detach())
                    grad_norms.append(float(torch.nn.utils.clip_grad_norm_(self.params, self.cfg.max_grad_norm)))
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
        self.backend.add_adapter(name, path)
        self.pool[name] = LLMPolicy(name, self.policy.generator, self.policy.prompt_spec, self.policy.chat_kwargs,
                                    name, self.policy.feasible)
        snapshots = [n for n in self.pool if n.startswith("snap")]
        while len(snapshots) > self.cfg.pool_size:
            oldest = snapshots.pop(0)
            del self.pool[oldest]
            if self.backend.shares_model and oldest in getattr(self.model, "peft_config", {}):
                self.model.delete_adapter(oldest)
        artifacts.append_jsonl(self.out / "league.jsonl", {"update": update, "snapshot": name, "path": str(path),
                                                           "pool": list(self.pool)})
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
            except MismatchStop as stop:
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
                    "peak_gb": torch.cuda.max_memory_allocated() / 2**30 if cuda else None})
        return row

    def run(self) -> dict[str, Any]:
        """All updates with evaluation, checkpoints, league snapshots and early stopping."""
        cfg = self.cfg
        self._sync(0)
        if cfg.league:
            self.pool["base"] = LLMPolicy("base", self.policy.generator, self.policy.prompt_spec,
                                          self.policy.chat_kwargs, None, self.policy.feasible)
            self.snapshot(0)
        rows, checkpoints, last_saved = [], {}, None
        for update in range(cfg.updates):
            row = self.update(update)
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
            if cfg.patience is not None and self.stale >= cfg.patience:
                break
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
        return summary
