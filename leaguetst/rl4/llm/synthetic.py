"""Synthetic tables and a lockstep search env, for timing runs and CPU tests only (never results).

The smoke run must measure seconds per update and tokens per second before
any cost is registered, and it may run before the RL core is merged, so this
module gives the trainer a core with the same protocol (trainer.RLCore) and
realistic sizes: 8 fields, 2,304 configs, budgets in full runs, k configs per
step, about 16 tokens per history line. Values are additive effects plus one
interaction plus seed noise; the terminal return is the percentile of the
true value of the observed-best pick (0 with no lookup). ``timing_jitter``
adds noise to the return so groups are never flat when a random test model
proposes nothing valid; it exists for timing and must stay 0 anywhere else.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from leaguetst.rl4.interfaces import Observation, StepOutput, Trajectory
from leaguetst.rl4.llm.prompt import config_key

NAMES = ("depth", "width", "heads", "patch", "stride", "dropout", "rate", "norm")
DOMAINS = ((2, 3), (64, 128), (4, 8, 16), (8, 16, 24), (4, 8, 12, 16), (0.0, 0.1, 0.2, 0.3), ("constant", "cosine"),
           (True, False))


@dataclass
class SyntheticTable:
    table_id: str
    fields: dict[str, list[Any]]
    true: dict[tuple[str, ...], float]
    noise_sd: float
    anonymised: bool
    sorted_true: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def value(self, config) -> float:
        return self.true[config_key(config, list(self.fields))]

    def percentile(self, value: float) -> float:
        """Share of the table's configs at or above this true value (lower is better), as (N - rank) / (N - 1)."""
        n = len(self.sorted_true)
        rank = int(np.searchsorted(self.sorted_true, value, side="right"))
        return (n - max(rank, 1)) / (n - 1)


def make_table(seed: int, anonymised: bool = False, n_fields: int = 8) -> SyntheticTable:
    rng = np.random.default_rng(seed)
    names = list(NAMES[:n_fields])
    domains = [list(d) for d in DOMAINS[:n_fields]]
    if anonymised:
        names = [f"x{i + 1}" for i in range(n_fields)]
        domains = [[f"v{j}" for j in range(len(d))] for d in domains]
    fields = dict(zip(names, domains))
    effects = [rng.normal(0, 0.05, len(d)) for d in domains]
    pair = rng.normal(0, 0.03, (len(domains[0]), len(domains[1])))
    true = {}
    for combo in itertools.product(*[range(len(d)) for d in domains]):
        value = 0.5 + sum(e[i] for e, i in zip(effects, combo)) + pair[combo[0], combo[1]]
        config = {f: fields[f][i] for f, i in zip(names, combo)}
        true[config_key(config, names)] = float(value)
    table = SyntheticTable(f"synthetic_{seed}", fields, true, 0.01, anonymised)
    table.sorted_true = np.sort(np.fromiter(true.values(), dtype=float))
    return table


class SyntheticEnv:
    """One search: each new config costs one full run; a repeat costs nothing and adds nothing."""

    def __init__(self, table: SyntheticTable, budget: float, search_seed: int, max_wasted: int = 3):
        self.table, self.budget = table, float(budget)
        self.rng = np.random.default_rng(search_seed)
        self.history: list[tuple[dict[str, Any], float, float]] = []
        self.seen: set[tuple[str, ...]] = set()
        self.steps: list[tuple[Observation, StepOutput]] = []
        self.used, self.wasted, self.done = 0.0, 0, False
        self.max_wasted = max_wasted

    def observation(self) -> Observation:
        return Observation(self.table.table_id, self.table.fields, list(self.history), self.used, self.budget,
                           self.table.anonymised)

    def submit(self, output: StepOutput) -> None:
        self.steps.append((self.observation(), output))
        new = 0
        for config in output.proposals:
            if self.used + 1 > self.budget:
                break
            key = config_key(config, list(self.table.fields))
            if key in self.seen or key not in self.table.true:
                continue
            self.seen.add(key)
            observed = self.table.true[key] + float(self.rng.normal(0, self.table.noise_sd))
            self.history.append((dict(config), observed, 1.0))
            self.used += 1
            new += 1
        self.wasted = 0 if new else self.wasted + 1
        self.done = self.used + 1 > self.budget or self.wasted >= self.max_wasted

    def terminal(self) -> float:
        if not self.history:
            return 0.0
        pick = min(self.history, key=lambda h: h[1])[0]
        return self.table.percentile(self.table.value(pick))


class SyntheticCore:
    """trainer.RLCore over synthetic tables."""

    def __init__(self, budget: float = 50, anonymised_share: float = 0.5, validation: int = 4,
                 timing_jitter: float = 0.0, seed: int = 0, n_fields: int = 8):
        self.budget, self.share, self.jitter, self.n_fields = budget, anonymised_share, timing_jitter, n_fields
        self.rng = np.random.default_rng(seed)
        self._validation = [make_table(10_000 + i, anonymised=i % 2 == 1, n_fields=n_fields)
                            for i in range(validation)]

    def training_tables(self, n: int, update: int, rng: np.random.Generator) -> list[SyntheticTable]:
        return [make_table(int(rng.integers(2**31 - 1)), anonymised=bool(rng.random() < self.share),
                           n_fields=self.n_fields) for _ in range(n)]

    def table_id(self, table: SyntheticTable) -> str:
        return table.table_id

    def new_search(self, table: SyntheticTable, search_seed: int, group_seed: int) -> SyntheticEnv:
        return SyntheticEnv(table, self.budget, search_seed)

    def finish_group(self, envs: Sequence[SyntheticEnv]) -> list[Trajectory]:
        out = []
        for env in envs:
            reward = env.terminal() + (float(self.rng.normal(0, self.jitter)) if self.jitter else 0.0)
            out.append(Trajectory(env.table.table_id, list(env.steps), reward, [0.0] * len(env.steps), env.used))
        return out

    def finish_league_group(self, learners: Sequence[SyntheticEnv], rivals: Sequence[SyntheticEnv],
                            names: Sequence[str]) -> list[Trajectory]:
        """Timing stand-in for the league reward: each learner's return minus the rivals' mean return."""
        base = float(np.mean([env.terminal() for env in rivals])) if rivals else 0.0
        out = self.finish_group(learners)
        return [Trajectory(t.table_id, t.steps, t.terminal_reward - base, t.step_rewards, t.epochs_charged)
                for t in out]

    def validation_tables(self) -> list[SyntheticTable]:
        return list(self._validation)


def make_core(**kwargs: Any) -> SyntheticCore:
    return SyntheticCore(**kwargs)
