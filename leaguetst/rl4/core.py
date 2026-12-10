"""The RL core as leaguetst/rl4/llm/trainer.py (developer B's GRPOTrainer) calls it.

``Core`` implements trainer.RLCore: training_tables(n, update, rng), table_id(t), new_search(t, search_seed,
group_seed), finish_group(envs), validation_tables(), and the optional hooks proposals_per_step(obs, k),
batch_advantages(groups, algo), select_rivals(pool, n, table, rng), finish_league_group(learner_envs, rival_envs,
rival_names), record_league(row), check_config(cfg, algo) and update_stats().

* Every table the core hands out passes the held-out guard, B's id screen (``table_id`` is an opaque code) and its
  prompt scan (a table whose field names or values would trip it is shown anonymised).
* A search is a CoreSearch around an Episode (replay.Oracle accounting): the oracle's seed is the group seed, so
  the group's searches share the seed draws; a step with no proposals is accepted and counts toward the idle
  limit (8 steps without a charge end the search, before the trainer's step cap, Preset.max_steps).
* finish_group returns one Trajectory per search with the terminal reward (rewards.score_search) and one step
  reward per submitted step: the step credit, already weighted and capped relative to the group's search
  advantage (B adds it to its group advantage of the terminal returns).
* The ``batch_advantages`` hook gives B the registered advantages of one draw's groups at once (A42.6): in the
  shuffled-reward arm (preset.shuffle_rewards) rewards.shuffle_rewards first permutes returns and step rewards
  across the draw's tables; each group's advantages are the preset's transform and baseline (league2's pooled ranks
  with rivals) plus its capped step credit; a group whose return SD is below ``min_return_sd`` is dropped; the
  rest pass the streaming variance filter (StreamingFilter, window 64) applied to antithetic pairs, a pair kept when
  the mean of its two return SDs reaches the (1 - keep_fraction) quantile of the last 64 pairs' means, both twins
  kept or dropped together (S47's top-75% rule in streaming form); in draw order the kept groups are used up to
  ``tables_per_update`` (32), a pair counting as two and never split. A dropped group comes back as None and B's
  trainer keeps exactly the groups the core keeps; ``advantages`` is the same rule for one group.
* In league mode B runs the checkpoint rivals it chose through ``select_rivals`` (strength-weighted from the
  core's records); finish_league_group adds the classical rivals the core runs itself on the same table and seed
  (at the preset's classical proposals per step), scores every rival's search, and puts their returns inside the
  group's reward.
* check_config(cfg, algo) refuses a trainer config that disagrees with the preset before any rollout;
  update_stats() hands the trainer one update's step-credit ratios, anchor hit rates and filter counts.

TableSampler draws an update's training tables: Tier B surrogates over the given spaces and pool tables (Tier A
or C) as they are, relabelled, partially shuffled or subsampled, with antithetic twins kept in pairs. A pool table
drawn as it is comes back as a per-draw copy (Table.tagged), and a pair id is set on per-draw copies only
(tables.antithetic_pair), so a shared pool table is never written to and two draws of it are two units. A pool draw
first picks a source uniformly among the pool's sources (params["pool_source"]: HPO-B v3 meta-train, LCBench, PD1,
Tier C), then a table uniformly within it (A42.5, CG16). A surrogate's space follows the same two-step rule (the
critic's note to A42 and A43, item 3): a family drawn uniformly among the PatchTST feasible space and each admitted
Tier A source, then, for a Tier A source, the space of one of that source's pool tables drawn uniformly. A sparse
Tier A table is relabelled only on the fields a block relabelling allows and is drawn as it is when none does; a
table with no reversible field has no twin and is a unit of one (note item 2). ``draw_shares`` gives the realised
share of each draw kind from the draws the core logs.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from leaguetst.rl4.anonymize import View, anonymised_view, identity_view, relabel, relabel_fields
from leaguetst.rl4.env import Episode, TableObservation, run_search, step_seed
from leaguetst.rl4.guard import HeldOutGuard, name_hit
from leaguetst.rl4.interfaces import Observation, SearchPolicy, StepOutput, Trajectory
from leaguetst.rl4.league import League, weighted_draw
from leaguetst.rl4 import objective
from leaguetst.rl4.objective import IDLE_STEPS, AlgoSpec, Preset, is_flat
from leaguetst.rl4.rewards import (Group, RewardSpec, Scorer, batch_advantages, score_search, search_advantages,
                                   shuffle_rewards)
from leaguetst.rl4.tables import (Space, SurrogatePrior, Table, antithetic_pair, partial_shuffle, patchtst_space,
                                  reversible_fields, subsample, surrogate_table)

IDLE_LIMIT = IDLE_STEPS
TRAIN_SEED_LIMIT = 10**9
"""Tier B training surrogates are drawn with seeds below this; the seed ranges below are never trained on."""
M_SEED_BASE = 10**9
"""Meta-validation surrogates (make_core): M_SEED_BASE + 1000 * core seed + i, i < 1000."""
V_SEEDS = range(2 * 10**9, 2 * 10**9 + 100)
"""The registered validation set V's surrogate seeds."""


def surrogate_seed(table: Table) -> int | None:
    """The generator seed of a Tier B table and of tables derived from one, else None."""
    source = str(table.provenance.source)
    return int(source[5:]) if table.provenance.root_builder == "generator.surrogate" and source.startswith("seed:") else None


def held_seed(seed: int | None) -> bool:
    """Whether a generator seed belongs to M or V (at or above TRAIN_SEED_LIMIT)."""
    return seed is not None and seed >= TRAIN_SEED_LIMIT
DIAGNOSTICS = ("ratio_unscaled", "ratio_final", "ratio_final_first", "anchor_hit_rate", "anchor_hit_rate_later")


# A copy of leaguetst/rl4/llm/screens.py's PROMPT_DENY (developer B), used when that module is not installed.
_PROMPT_DENY = (
    r"ett[hm]?\d?", r"ili", r"illness", r"influenza", r"flu", r"fluview", r"ilinet", r"covid\w*",
    r"transformer[ _-]?oil", r"electricity[ _-]?transformer", r"patch[ _-]?tst", r"league[ _-]?tst", r"dlinear",
    r"informer", r"autoformer", r"fedformer", r"timesnet", r"league\d*", r"norelabel\d*", r"grpo\w*",
    r"qwen\w*", r"claude", r"anthropic", r"prereg\w*", r"ledger", r"trainval", r"msml\d*", r"msai\d*",
    r"zaratan", r"nexus", r"leaguetst",
)
_PROMPT_RE = re.compile(r"(?<![a-z0-9])(?:" + "|".join(_PROMPT_DENY) + r")(?![a-z0-9])", re.IGNORECASE)


def _prompt_hits(text: str) -> list[str]:
    """B's prompt scan when the LLM layer is installed, else its copy here and the guard's name rule."""
    try:
        from leaguetst.rl4.llm.screens import prompt_hits
    except ImportError:
        hits = [m.group(0) for m in _PROMPT_RE.finditer(str(text))]
        return hits or ([str(text)] if name_hit(str(text)) else [])
    return prompt_hits(text)


def prompt_safe(table: Table) -> bool:
    texts = list(table.space.fields) + [v for f in table.space.fields for v in table.space.domains[f] if isinstance(v, str)]
    return not any(_prompt_hits(t) for t in texts)


class StreamingFilter:
    """Variance filtering one unit (an antithetic pair, or a single table) at a time: keep a unit whose mean return SD
    reaches ``min_return_sd`` and the (1 - keep_fraction) quantile of the last ``window`` units' means, except that
    while the window holds fewer than ``warm`` (8) means a unit faces only the minimum, as A42.6's filtering bullet
    registers ("except that while the window holds fewer than 8 means ..."). A unit is tested against the means already
    in the window and its own mean enters after the test; the window is part of the saved state."""

    def __init__(self, spec: RewardSpec, window: int = 64, warm: int = 8):
        self.spec, self.warm = spec, warm
        self.recent: deque[float] = deque(maxlen=window)

    def keep(self, sd: float) -> bool:
        ok = sd >= self.spec.min_return_sd
        if ok and len(self.recent) >= self.warm and self.spec.keep_fraction < 1.0:
            ok = sd >= float(np.quantile(list(self.recent), 1.0 - self.spec.keep_fraction))
        self.recent.append(sd)
        return ok


def group_step_advantages(group: Group, spec: RewardSpec) -> tuple[list[list[float]], list[list[float]], dict]:
    """(advantages, step credits) per own search and step for one group: the single-group form of batch_advantages
    (filtering left to the caller), and its diagnostics."""
    out = batch_advantages([group], replace(spec, keep_fraction=1.0, min_return_sd=0.0))
    adv = out.advantages[0]
    search = search_advantages(group, spec) if not spec.immediate else np.zeros(len(group.own))
    credit = [[a - float(search[i]) for a in row] for i, row in enumerate(adv)]
    return adv, credit, out.diagnostics


class CoreSearch:
    """One search, stepped by the trainer: .done, .observation(), .submit(StepOutput)."""

    def __init__(self, table: Table, view: View, budget_full_runs: float, group_seed: int,
                 first: Mapping[str, Any] | None = None, idle_limit: int = IDLE_LIMIT, public_id: str | None = None):
        self.table, self.group_seed = table, int(group_seed)
        self.episode = Episode(table, budget_full_runs, group_seed, view, first=first, idle_limit=idle_limit,
                               public_id=public_id)
        self.steps: list[tuple[Observation, StepOutput]] = []

    @property
    def done(self) -> bool:
        return self.episode.done

    def observation(self) -> TableObservation:
        return self.episode.observation()

    def submit(self, output: StepOutput) -> None:
        if self.episode.done:
            raise RuntimeError("the search is over")
        self.steps.append((self.episode.observation(), output))
        self.episode.step(list(output.proposals))


def _main_effect_shares(table: Table) -> dict[str, float]:
    y = np.log(table.true_array()) if np.all(table.true_array() > 0) else table.true_array()
    total = float(np.var(y))
    out = {}
    for f in table.space.fields:
        idx = table.space.index[f]
        counts = np.bincount(idx)
        means = np.bincount(idx, weights=y) / np.maximum(counts, 1)
        out[f] = float(np.sum(counts * (means - y.mean()) ** 2) / len(y) / total) if total > 0 else 0.0
    return out


@dataclass
class TableSampler:
    """An update's training tables; see the module docstring. ``mixture`` weights "surrogate", "pool",
    "relabelled", "shuffled" and "subsample"."""

    spaces: Sequence[Space]
    pool: Sequence[Table] = ()
    mixture: Mapping[str, float] = field(default_factory=lambda: {"surrogate": 0.6, "relabelled": 0.2, "pool": 0.1,
                                                                   "shuffled": 0.05, "subsample": 0.05})
    prior: SurrogatePrior = SurrogatePrior()
    antithetic: bool = True
    shuffle_fraction: float = 0.25
    subsample_share: float = 0.5

    def tier_a_sources(self) -> dict[str, list[Table]]:
        """The admitted Tier A sources (HPO-B v3 meta-train, LCBench, PD1) with their pool tables."""
        out = {s: [t for t in tables if t.provenance.tier == "A"] for s, tables in self.sources().items()}
        return {s: tables for s, tables in out.items() if tables}

    def surrogate_space(self, rng: np.random.Generator) -> Space:
        """Note item 3's two-step rule: a family uniformly among PatchTST (``spaces``) and each admitted Tier A source,
        then the space of one of that source's pool tables, uniformly; with no Tier A source, a PatchTST space."""
        tier_a = list(self.tier_a_sources().values())
        if tier_a:
            family = int(rng.integers(1 + len(tier_a)))
            if family:
                tables = tier_a[family - 1]
                return tables[int(rng.integers(len(tables)))].space
        return self.spaces[int(rng.integers(len(self.spaces)))]

    def sources(self) -> dict[str, list[Table]]:
        """The pool by source, sources in sorted order and tables in pool order."""
        out: dict[str, list[Table]] = {}
        for table in self.pool:
            out.setdefault(str(table.params.get("pool_source") or table.provenance.tier), []).append(table)
        return dict(sorted(out.items()))

    def _base(self, kind: str, update: int, index: int, rng: np.random.Generator) -> Table:
        seed = int(rng.integers(TRAIN_SEED_LIMIT))
        if kind == "surrogate" or not self.pool:
            return surrogate_table(self.surrogate_space(rng), seed, f"sur-u{update}-{index}-{seed}", self.prior)
        by_source = list(self.sources().values())
        tables = by_source[int(rng.integers(len(by_source)))]
        parent = tables[int(rng.integers(len(tables)))]
        drawn = parent.tagged(draw=f"u{update}-{index}")  # every pool-derived draw carries its position (its code)
        if kind == "pool":
            return drawn
        free = relabel_fields(parent.space)
        moved = relabel(drawn, seed, free) if free else drawn
        if kind == "shuffled":
            return partial_shuffle(moved, seed + 1, self.shuffle_fraction)
        if kind == "subsample":
            return subsample(moved, seed + 1, max(1, int(round(self.subsample_share * len(parent.space)))))
        return moved

    def __call__(self, n: int, update: int, rng: np.random.Generator) -> list[Table]:
        kinds = [k for k, w in self.mixture.items() if w > 0]
        weights = np.array([self.mixture[k] for k in kinds], dtype=float)
        out: list[Table] = []
        while len(out) < n:
            table = self._base(kinds[int(rng.choice(len(kinds), p=weights / weights.sum()))], update, len(out), rng)
            fields = reversible_fields(table.space) if self.antithetic and len(out) + 1 < n else []
            if fields:
                shares = _main_effect_shares(table)
                out += antithetic_pair(table, max(fields, key=lambda f: shares[f]), f"u{update}-{len(out)}")
            else:
                out.append(table)
        return out[:n]


class Core:
    """trainer.RLCore over guarded tables, with the registered rewards (``preset``) and an optional league."""

    def __init__(self, sampler: Callable[[int, int, np.random.Generator], Sequence[Table]], validation: Sequence[Table],
                 guard: Any, preset: Preset, anonymise_share: float = 0.5,
                 orders: Sequence[str] = ("keep", "reverse", "shuffle"),
                 first: Mapping[str, Mapping[str, Any]] | None = None, window: int = 64, seed: int = 0):
        self.sampler, self.guard, self.preset = sampler, guard, preset
        self.spec: RewardSpec = preset.reward
        self.anonymise_share, self.orders, self.first = anonymise_share, tuple(orders), dict(first or {})
        self.rng = np.random.default_rng(seed)
        self.filter = StreamingFilter(self.spec, window)
        self.league = League(preset.league) if preset.league is not None else None
        self.league_log: list[dict] = []
        self._diagnostics: list[dict[str, Any]] = []
        self.draws: list[dict[str, Any]] = []
        self._views: dict[int, View] = {}
        self._groups: dict[int, Group] = {}
        self._scorers: dict[int, Scorer] = {}
        self._names: dict[str, str] = {}
        self._feasible: dict[int, tuple[Any, set]] = {}
        guard.check(validation)
        self._validation = list(validation)
        for t in self._validation:
            self._assign_view(t, self.rng)

    def _assign_view(self, table: Table, rng: np.random.Generator) -> None:
        anonymise = rng.random() < self.anonymise_share or not prompt_safe(table)
        order = self.orders[int(rng.integers(len(self.orders)))] if anonymise else "named"
        self._views[id(table)] = (anonymised_view(table.space, order, int(rng.integers(2**31 - 1))) if anonymise
                                  else identity_view(table.space))

    def training_tables(self, n: int, update: int, rng: np.random.Generator) -> list[Table]:
        tables = list(self.sampler(n, update, rng))
        held = [t.table_id for t in tables if held_seed(surrogate_seed(t))]
        if held:
            raise ValueError(f"tables {held} come from M or V seeds (at or above {TRAIN_SEED_LIMIT}); never trained on")
        self.guard.check(tables)
        self.draws += [{"update": update, "table": self.table_id(t), "builder": t.provenance.builder,
                        "root_builder": t.provenance.root_builder, "root_digest": t.provenance.root_digest or None,
                        "transforms": list(t.provenance.transforms)} for t in tables]
        self._groups.clear()
        for t in tables:
            self._assign_view(t, rng)
        return tables

    def validation_tables(self) -> list[Table]:
        return list(self._validation)

    def check_config(self, cfg: Any, algo: AlgoSpec | None = None) -> None:
        """Refuse a trainer config (B's TrainConfig) or update rule that disagrees with this core's preset."""
        p, t = self.preset, self.preset.trainer
        want: dict[str, Any] = {
            "group_size": p.reward.group_size, "k": t.llm_proposals_per_step, "max_steps": p.max_steps,
            "peak_lr": p.algo.lr, "is_cap": p.algo.sampler_ratio_cap, "max_grad_norm": t.grad_clip,
            "updates": t.updates, "tables_per_update": t.tables_per_update,
            "tables_drawn": t.tables_per_update + t.oversample_tables, "draw_rounds": t.draw_rounds,
            "train_fraction": t.train_fraction, "league": p.league is not None}
        if p.league is not None:
            want.update(league_rivals=p.league.snapshot_rivals, snapshot_every=p.league.checkpoint_every,
                        pool_size=p.league.max_checkpoints)
        wrong = [f"{name} {getattr(cfg, name, None)!r} (preset {value!r})" for name, value in want.items()
                 if getattr(cfg, name, None) != value]
        if algo is not None and algo != p.algo:
            wrong.append("the update rule is not the preset's AlgoSpec")
        if wrong:
            raise ValueError(f"the trainer config disagrees with preset {p.name}: " + "; ".join(wrong))

    def table_id(self, table: Table) -> str:
        """An opaque code ("tab" and 12 hex digits) that B's id screen and prompts can never read a name in. Every
        draw made from a pool table (as it is, relabelled, shuffled or subsampled, and its twin) carries its draw
        position in params["draw"], which enters the hash, so two draws of one pool table get two codes even when
        they keep its id or pick the same relabelling; the code still reveals neither the table's id nor its
        source."""
        key = table.table_id + (f"|draw:{table.params['draw']}" if "draw" in table.params else "")
        code = "tab" + hashlib.sha256(key.encode()).hexdigest()[:12]
        self._names[code] = table.table_id
        return code

    def name_of(self, code: str) -> str:
        return self._names[code]

    def view_of(self, table: Table) -> View:
        return self._views.get(id(table)) or identity_view(table.space)

    def new_search(self, table: Table, search_seed: int, group_seed: int) -> CoreSearch:
        return CoreSearch(table, self.view_of(table), self.spec.search_budget, group_seed, self.first.get(table.table_id),
                          public_id=self.table_id(table))

    def teacher_episode(self, table: Table, teacher: SearchPolicy, group_seed: int, k: int | None = None) -> Trajectory:
        """One search by a teacher (TPE, a Claude model) on a training table, as a Trajectory with its terminal
        reward and step credit, ready for leaguetst.rl4.llm.sft.episode_rows; ``k`` defaults to the preset's LLM
        proposals per step, so the rows train the student at the k it will be prompted with."""
        k = self.preset.trainer.llm_proposals_per_step if k is None else k
        env = self.new_search(table, group_seed, group_seed)
        step = 0
        while not env.done and step < self.preset.max_steps:
            obs = env.observation()
            env.submit(teacher.step(obs, self.proposals_per_step(obs, k), step_seed(group_seed, step)))
            step += 1
        return self._trajectories([env], [])[0]

    def proposals_per_step(self, obs: Observation, k: int) -> int:
        """k at every step, never cut near the end of the budget (A42.3): training prompts as deployment does; the
        Episode stops at the first lookup the budget refuses."""
        return int(k)

    def feasible(self, obs: Observation, config: Mapping[str, Any]) -> bool:
        """Whether a config (in the observation's labels) is one of the table's valid configs (for B's policy)."""
        configs = getattr(obs, "configs", ())
        cached = self._feasible.get(id(configs))
        if cached is None or cached[0] is not configs:
            cached = (configs, {repr(sorted(c.items())) for c in configs})
            self._feasible[id(configs)] = cached
        return repr(sorted(config.items())) in cached[1]

    def _scorer(self, table: Table) -> Scorer:
        scorer = self._scorers.get(id(table))
        if scorer is None or scorer.table is not table:
            scorer = self._scorers[id(table)] = Scorer(table, self.spec.score, self.spec.regret_clip)
        return scorer

    def _trajectories(self, envs: Sequence[CoreSearch], rivals: Sequence[float]) -> list[Trajectory]:
        table = envs[0].table
        scores = [score_search(e.episode, self.spec, self._scorer(table)) for e in envs]
        group = Group(table.table_id, scores, list(rivals), table.params.get("pair"))
        if len(envs) >= 2:
            _, credit, _ = group_step_advantages(group, replace(self.spec, group_size=len(envs)))
        else:
            credit = [[0.0] * len(s.steps) for s in scores]
        out = [Trajectory(self.table_id(table), list(e.steps), s.terminal, c, float(e.episode.spent))
               for e, s, c in zip(envs, scores, credit)]
        self._groups[id(out[0])] = group
        return out

    def finish_group(self, envs: Sequence[CoreSearch]) -> list[Trajectory]:
        return self._trajectories(envs, [])

    def select_rivals(self, pool: Sequence[str], n: int, table: Table, rng: np.random.Generator) -> list[str]:
        """``n`` checkpoint rivals from B's pool, strength-weighted from the core's records (uniform in the
        uniform-rival arm)."""
        names = list(pool)
        weights = None
        if self.league is not None and self.league.spec.rival_mode == "strength":
            means = {m: float(np.mean(self.league.wins[m])) for m in names if self.league.wins.get(m)}
            everyone = [means.get(m, 1.0) for m in names]
            r = np.asarray(everyone)
            weights = np.array([(r <= x).sum() / len(r) for x in r]) ** 2
        return weighted_draw(names, n, weights, rng)

    def finish_league_group(self, learner_envs: Sequence[CoreSearch], rival_envs: Sequence[CoreSearch],
                            rival_names: Sequence[str]) -> list[Trajectory]:
        """The learners' trajectories with every rival's return inside the reward: B's checkpoint rivals plus the
        classical rivals the core runs on the same table and seed."""
        if self.league is None:
            raise ValueError("this core's preset has no league")
        table, seed = learner_envs[0].table, learner_envs[0].group_seed
        scorer = self._scorer(table)
        returns = [score_search(e.episode, self.spec, scorer).terminal for e in rival_envs]
        names = list(rival_names)
        baselines = [n for n, kind in self.league.kinds.items() if kind == "baseline"]
        for j, name in enumerate(weighted_draw(baselines, self.league.spec.classical_rivals,
                                               self.league.weights(baselines), np.random.default_rng(step_seed(seed, 99)))):
            episode = Episode(table, self.spec.search_budget, seed, self.view_of(table), first=self.first.get(table.table_id))
            run_search(self.league.members[name], episode, self.preset.trainer.classical_proposals_per_step,
                       step_seed(seed, 500 + j))
            returns.append(score_search(episode, self.spec, scorer).terminal)
            names.append(name)
        out = self._trajectories(learner_envs, returns)
        own = [t.terminal_reward for t in out]
        for name, r in zip(names, returns):
            self.league.record(name, r, own)
        self.league_log.append({"table_id": table.table_id, "rivals": names, "rival_returns": returns, "own": own})
        return out

    def record_league(self, row: Mapping[str, Any]) -> None:
        self.league_log.append(dict(row))

    def _group_of(self, trajectories: Sequence[Trajectory]) -> Group:
        group = self._groups.get(id(trajectories[0]))
        if group is None:
            raise KeyError("advantages need the trajectories finish_group returned")
        if len(group.own) != self.spec.group_size:
            raise ValueError(f"the trainer ran {len(group.own)} searches per group; the preset registers "
                             f"{self.spec.group_size} (set TrainConfig.group_size to it)")
        return group

    def batch_advantages(self, groups: Sequence[Sequence[Trajectory]],
                         algo: AlgoSpec | Any = None) -> list[list[list[float]] | None]:
        """The registered advantages of one draw's groups (see the module docstring): per group, one advantage per
        search and step, or None for a group that is flat, filtered, or past the cap."""
        scored = [self._group_of(t) for t in groups]
        if self.preset.shuffle_rewards:
            scored = shuffle_rewards(scored, int(self.rng.integers(2**31 - 1)))
        units: dict[str, list[int]] = {}
        for i, g in enumerate(scored):
            units.setdefault(g.pair if g.pair is not None else f"#{i}", []).append(i)
        out: list[list[list[float]] | None] = [None] * len(scored)
        cap, taken = self.preset.trainer.tables_per_update, 0
        for members in units.values():
            sds = [float(np.std([s.terminal for s in scored[i].own])) for i in members]
            live = [i for i, sd in zip(members, sds) if sd >= self.spec.min_return_sd]
            keep = bool(live) and self.filter.keep(float(np.mean(sds)))
            fits = keep and taken + len(live) <= cap
            for i, sd in zip(members, sds):
                adv, _, diag = group_step_advantages(scored[i], self.spec)
                used = fits and i in live
                if used:
                    out[i] = adv
                self._diagnostics.append({"groups": 1, "kept": int(used), "flat": int(i not in live),
                                          **({k: float(diag[k]) for k in DIAGNOSTICS if k in diag} if used else {})})
            taken += len(live) if fits else 0
        return out

    def advantages(self, trajectories: Sequence[Trajectory], algo: AlgoSpec | Any = None) -> list[list[float]]:
        """batch_advantages for one group, zeros when it is dropped; the shuffled control needs a draw."""
        if self.preset.shuffle_rewards:
            raise ValueError("the shuffled-reward control permutes across a draw's tables; use batch_advantages")
        adv = self.batch_advantages([trajectories], algo)[0]
        return adv if adv is not None else [[0.0] * len(t.steps) for t in trajectories]

    def state_dict(self) -> dict[str, Any]:
        """What the core carries across updates (for the trainer's resume): its generator, the filter's window, the
        league's win records and log."""
        return {"rng": self.rng.bit_generator.state, "filter": list(self.filter.recent),
                "league_wins": {k: list(v) for k, v in self.league.wins.items()} if self.league is not None else None,
                "league_log": list(self.league_log)}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.rng.bit_generator.state = state["rng"]
        self.filter.recent.clear()
        self.filter.recent.extend(state["filter"])
        if self.league is not None:
            self.league.wins = {k: list(v) for k, v in (state["league_wins"] or {}).items()}
        self.league_log = list(state["league_log"])

    def update_stats(self) -> dict[str, Any]:
        """What was scored since the last call: groups, kept and flat counts, the largest and mean step-credit ratio
        (step credit SD over search advantage SD, capped at max_step_ratio) and the anchor hit rates; then starts
        afresh."""
        rows, self._diagnostics = self._diagnostics, []
        draws, self.draws = self.draws, []
        out: dict[str, Any] = {"draws": draws, "groups": sum(r["groups"] for r in rows),
                               "kept": sum(r["kept"] for r in rows),
                               "flat": sum(r["flat"] for r in rows), "max_step_ratio": self.spec.max_step_ratio}
        for key in DIAGNOSTICS:
            values = [r[key] for r in rows if key in r and math.isfinite(r[key])]
            out[f"{key}_mean"] = float(np.mean(values)) if values else None
            if key.startswith("ratio_final"):
                out[f"{key}_max"] = float(np.max(values)) if values else None
        return out


def make_core(preset: Preset | str = "MAIN_V4", validation: int = 16, seed: int = 0,
              space: str | Mapping[str, Sequence[Any]] = "patchtst", anonymise_share: float = 0.5,
              manifest: str | None = None, prior: Mapping[str, Any] | None = None, bundle: str | None = None,
              bundle_manifest: str | None = None) -> Core:
    """The core the launch scripts build (scripts/rl4_launch/train.py, smoke.py): Tier B surrogates over the PatchTST
    feasible space (or the given field domains), ``validation`` meta-validation surrogates at fixed seeds, and the
    training-side guard (guard.BundleGuard: names, provenance and metric, and the training bundle's record of the
    Mac's full guard pass for any table built from a file). With ``bundle`` (the training bundle's folder) the guard
    reads the bundle's guard record through BundleGuard.from_bundle, checked against ``bundle_manifest`` (default the
    committed guard.BUNDLE_MANIFEST), and the registered sources and HPO-B's unstated-metric sources come from the
    bundle's copy of the external MANIFEST when the committed manifest lists one (else ``manifest``). A registered run
    is refused without a bundle (trainer.run_contract_problems). A training process never opens the held-out
    fingerprints (L1). ``preset`` is a Preset or the name of one in leaguetst.rl4.objective. With a bundle, the pool
    is the bundle's Tier A and Tier C tables (tablefile.bundle_pool, which never opens V's files), drawn by source
    (CG16), and a surrogate's space is drawn by the same two-step rule (TableSampler.surrogate_space)."""
    if isinstance(preset, str):
        preset = getattr(objective, preset)
    grid = patchtst_space() if space == "patchtst" else Space.product(dict(space))
    surrogate_prior = SurrogatePrior(**{k: tuple(v) if isinstance(v, list) else v for k, v in dict(prior or {}).items()})
    guard = bundle_guard(bundle, bundle_manifest, manifest)
    if not 0 <= validation <= 1000:
        raise ValueError("at most 1000 meta-validation tables per core seed")
    held = [surrogate_table(grid, M_SEED_BASE + seed * 1_000 + i, f"val-{seed}-{i}", surrogate_prior)
            for i in range(validation)]
    pool: list[Table] = []
    if bundle:
        from leaguetst.rl4.tablefile import bundle_pool

        pool = bundle_pool(bundle, bundle_manifest)
    sampler = TableSampler([grid], pool=pool, prior=surrogate_prior)
    return Core(sampler, held, guard, preset, anonymise_share=anonymise_share, seed=seed)


def bundle_guard(bundle: str | None = None, bundle_manifest: str | None = None, manifest: str | None = None):
    """The training venue's guard (make_core's, and the gates' on V's Tier A tables): BundleGuard over the bundle's
    checked guard record, with the registered sources and HPO-B's unstated-metric sources from the bundle's copy of
    the external MANIFEST (else ``manifest``), the Tier C source digests and the held-out task names."""
    import json

    from leaguetst.rl4.guard import (EXTERNAL_MANIFEST, TIER_C_SOURCES, BundleGuard, ProvenanceAllowlist, bundle_file,
                                     bundle_lists)

    if bundle and manifest is None and bundle_lists(EXTERNAL_MANIFEST, bundle_manifest):
        manifest = str(bundle_file(bundle, EXTERNAL_MANIFEST, bundle_manifest))
    allowlist = ProvenanceAllowlist.from_manifest(manifest) if manifest else ProvenanceAllowlist()
    if bundle and bundle_lists(TIER_C_SOURCES, bundle_manifest):
        extra = json.loads(bundle_file(bundle, TIER_C_SOURCES, bundle_manifest).read_text())
        allowlist = replace(allowlist, sources=allowlist.sources | frozenset(extra["sha256"]),
                            held_out_tasks=frozenset(extra.get("held_out_tasks", ())))
    return BundleGuard.from_bundle(bundle, allowlist, bundle_manifest) if bundle else BundleGuard(allowlist)


DRAW_KINDS = ("surrogate", "pool", "relabelled", "shuffled", "subsample")


def draw_kind(draw: Mapping[str, Any]) -> tuple[str, bool]:
    """(kind, is an antithetic twin) of one logged draw, from its root builder and transforms alone. A relabelled
    draw of a table that allows no relabelling was drawn as it is and counts as "pool"."""
    transforms = list(draw.get("transforms") or [])
    twin = bool(transforms) and transforms[-1] == "generator.antithetic"
    base = transforms[:-1] if twin else transforms
    if "generator.partial_shuffle" in base:
        return "shuffled", twin
    if "generator.subsample" in base:
        return "subsample", twin
    if "generator.relabel" in base:
        return "relabelled", twin
    return ("surrogate" if draw.get("root_builder") == "generator.surrogate" else "pool"), twin


def draw_shares(draws: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The realised share of each draw kind over the logged draws (twins counted with their own kind) and the share
    of twins (A42.5's mixture as drawn; the critic's note item 2)."""
    kinds = [draw_kind(d) for d in draws]
    n = len(kinds)
    return {"draws": n, "shares": {k: (sum(kind == k for kind, _ in kinds) / n if n else 0.0) for k in DRAW_KINDS},
            "twin_share": sum(twin for _, twin in kinds) / n if n else 0.0}
