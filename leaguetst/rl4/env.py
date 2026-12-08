"""A search on one table, charged in training epochs by leaguetst.search.replay.Oracle itself.

Every lookup goes through replay.Oracle, so the accounting is the one every earlier method was charged by: the
first lookup of a config sees one of its seeds, fixed by (search seed, config id); a one-seed table with a noise SD
adds a fixed offset per (search seed, config); each distinct config is charged the epochs its drawn run used, once
(early-stopped runs what they used); a partial lookup charges only the epochs not charged before; the first charge
that would pass the budget ends the search. A repeat, in a later step or in the same list, is free.

The policy sees only an Observation: the charged lookups in order, in its view's labels. ``Episode.step`` returns a
value only for a proposal it charged now or charged before (a repeat); a proposal refused for budget, invalid, or
not run after the search ended gets no value. Nothing on this path reads an uncharged value; training-only truth
lives in rewards.Truth.

A proposal may ask for a partial lookup (ASHA) by carrying PARTIAL_KEY with an epoch count; tables without curves
refuse it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from leaguetst.rl4.anonymize import View, identity_view
from leaguetst.rl4.interfaces import Config, Observation, SearchPolicy, StepOutput, Trajectory
from leaguetst.rl4.tables import Table
from leaguetst.search.replay import BudgetExhausted, Oracle

PARTIAL_KEY = "__epochs__"
STATUSES = ("charged", "partial", "repeat", "invalid", "over_budget", "not_run")


@dataclass(frozen=True)
class TableObservation(Observation):
    """An Observation plus what a proposer needs to stay inside the table: every valid config (in the view's labels,
    sorted by value positions, an order that does not depend on the labels), the full-run length in epochs, whether
    partial lookups are allowed, and the step index."""

    configs: tuple[Config, ...] = ()
    full_run_epochs: int = 1
    partial_allowed: bool = False
    step_index: int = 0


@dataclass
class StepResult:
    statuses: list[str]
    values: list[float | None]
    epochs: list[int]
    done: bool


@dataclass
class StepRecord:
    """One step in the table's own config ids (for rewards and audits; never shown to a policy)."""

    index: int
    cids: list[str | None]
    statuses: list[str]
    charged: list[str]
    anchor: frozenset[str]
    """Configs fully evaluated before the step."""
    incumbent_before: str | None
    incumbent_after: str | None
    spent_after: int


def config_key(config: Mapping[str, Any]) -> str:
    """Canonical text of a config (sorted field names)."""
    return repr(sorted((str(k), repr(v)) for k, v in config.items()))


def step_seed(base: int, step: int) -> int:
    return int(hashlib.sha256(f"{int(base)}:{int(step)}".encode()).hexdigest()[:8], 16)


class Episode:
    """One search of one table at a budget of ``budget_full_runs`` full-run equivalents.

    ``feedback_seed`` turns on the feedback-permutation probe: each observation shows the history's observed
    values permuted among its lookups (a fresh permutation per step); the oracle and the pick still use the real
    values. ``first`` is a registered common first configuration (in the table's own labels): it is looked up and
    charged before the policy's first step, so every arm starts from the same point (caveat C100). ``public_id``
    replaces the table id in observations (the core's opaque code).
    """

    def __init__(self, table: Table, budget_full_runs: float, search_seed: int, view: View | None = None,
                 feedback_seed: int | None = None, idle_limit: int = 50, first: Mapping[str, Any] | None = None,
                 public_id: str | None = None):
        self.table = table
        self.public_id = public_id or table.table_id
        self.view = view or identity_view(table.space)
        if self.view.real_fields != table.space.fields:
            raise ValueError("the view was made for another space")
        self.search_seed = int(search_seed)
        self.budget = table.budget_epochs(budget_full_runs)
        self._oracle = Oracle(table, self.budget, self.search_seed, table.noise_sd)
        self.feedback_seed = feedback_seed
        self.idle_limit = idle_limit
        self.records: list[StepRecord] = []
        self.done = False
        self._history: list[tuple[str, float, int, int | None]] = []
        self._idle = 0
        configs = [self.view.to_view(table.space.choices[c]) for c in table.space.ids]
        self._configs = tuple(sorted(configs, key=self.view.index_tuple))
        self.first = None
        if first is not None:
            cid = table.space.to_id(first)
            if cid is None:
                raise ValueError("the first configuration is not in the table; repair it with Space.nearest first")
            try:
                value = self._oracle.full(cid)
            except BudgetExhausted as error:
                raise ValueError("the first configuration does not fit the budget") from error
            self.first = cid
            self._history.append((cid, float(value), self._oracle.spent, None))

    @property
    def spent(self) -> int:
        return self._oracle.spent

    @property
    def charges(self) -> list[tuple[str, int, int, str, int]]:
        """replay.Oracle's charge log: (config, seed index, epochs, kind, epoch read)."""
        return list(self._oracle.charges)

    @property
    def trace(self) -> list[tuple[int, str]]:
        """(epochs spent, incumbent) after every full lookup, as replay.Oracle records it."""
        return list(self._oracle.trace)

    def fully_evaluated(self) -> frozenset[str]:
        return frozenset(self._oracle.full_values)

    def incumbent(self) -> str | None:
        return self._oracle.trace[-1][1] if self._oracle.trace else None

    def pick(self, full_runs: float) -> str | None:
        """The incumbent once ``full_runs`` full-run equivalents were spent (replay.regret_from_trace's rule)."""
        budget = self.table.budget_epochs(full_runs)
        incumbent = None
        for spent, cid in self._oracle.trace:
            if spent > budget:
                break
            incumbent = cid
        return incumbent

    def observation(self) -> TableObservation:
        history = []
        values = [v for _, v, _, _ in self._history]
        if self.feedback_seed is not None and len(values) > 1:
            rng = np.random.default_rng(step_seed(self.feedback_seed, len(self.records)))
            values = [values[int(j)] for j in rng.permutation(len(values))]
        for (cid, _, epochs, partial), shown in zip(self._history, values):
            config = self.view.to_view(self.table.space.choices[cid])
            if partial is not None:
                config[PARTIAL_KEY] = partial
            history.append((config, float(shown), float(epochs)))
        full = float(self.table.full_run_epochs)
        return TableObservation(
            table_id=self.public_id, fields=self.view.fields(), history=tuple(history),
            budget_used=self.spent / full, budget_total=self.budget / full, anonymised=self.view.anonymised,
            configs=self._configs, full_run_epochs=self.table.full_run_epochs, partial_allowed=self.table.has_curves,
            step_index=len(self.records))

    def _resolve(self, proposal: Config) -> tuple[str | None, int | None, bool]:
        """(table config id, partial epoch, valid) of a proposal in view labels."""
        if not isinstance(proposal, Mapping):
            return None, None, False
        partial = proposal.get(PARTIAL_KEY)
        real = self.view.to_real({k: v for k, v in proposal.items() if k != PARTIAL_KEY})
        cid = self.table.space.to_id(real) if real is not None else None
        if cid is None:
            return None, None, False
        if partial is not None:
            if not self.table.has_curves or isinstance(partial, bool) or not isinstance(partial, (int, np.integer)) or partial < 1:
                return cid, None, False
            return cid, int(partial), True
        return cid, None, True

    def step(self, proposals: Sequence[Config]) -> StepResult:
        """Look up the proposals in order; see the module docstring for what is charged and what is returned."""
        if self.done:
            raise RuntimeError("the search is over")
        before = self.incumbent()
        anchor = self.fully_evaluated()
        statuses, values, epochs, cids, charged = [], [], [], [], []
        stopped = False
        for proposal in proposals:
            cid, partial, valid = self._resolve(proposal)
            cids.append(cid)
            status, value, cost = "invalid", None, 0
            if stopped:
                status = "not_run"
            elif valid and cid in self._oracle.full_values:
                status, value = "repeat", self._oracle.full_values[cid]
            elif valid:
                spent = self._oracle.spent
                try:
                    value = self._oracle.full(cid) if partial is None else self._oracle.partial(cid, partial)
                except BudgetExhausted:
                    status, stopped, value = "over_budget", True, None
                else:
                    cost = self._oracle.spent - spent
                    if cost == 0:
                        status = "repeat"
                    else:
                        status = "charged" if cid in self._oracle.full_values else "partial"
                        charged.append(cid)
                        self._history.append((cid, float(value), cost, partial if status == "partial" else None))
            statuses.append(status)
            values.append(None if value is None else float(value))
            epochs.append(cost)
        if stopped or len(self._oracle.full_values) == len(self.table.space):
            self.done = True
        self._idle = 0 if charged else self._idle + 1
        if self._idle >= self.idle_limit:
            self.done = True
        self.records.append(StepRecord(len(self.records), cids, statuses, charged, anchor, before, self.incumbent(),
                                       self.spent))
        return StepResult(statuses, values, epochs, self.done)


def run_search(policy: SearchPolicy, episode: Episode, k: int, rng_seed: int, max_steps: int = 100_000) -> Trajectory:
    """Run ``policy`` until the episode ends; only the first ``k`` proposals of a step are looked up.

    terminal_reward is nan and step_rewards empty until rewards.score_trajectory fills them.
    """
    steps: list[tuple[Observation, StepOutput]] = []
    while not episode.done and len(steps) < max_steps:
        obs = episode.observation()
        out = policy.step(obs, k, step_seed(rng_seed, len(steps)))
        episode.step(list(out.proposals)[:k])
        steps.append((obs, out))
    return Trajectory(episode.table.table_id, steps, float("nan"), [], float(episode.spent))
