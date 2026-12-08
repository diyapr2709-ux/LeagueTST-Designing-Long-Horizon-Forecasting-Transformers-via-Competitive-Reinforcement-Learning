"""Contracts between the RL core (tables, env, rewards, objective) and the LLM layer (policy, generation, trainer)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

Config = Mapping[str, Any]
"""One design-grid config: field name to value (names and values may be anonymised codes)."""


@dataclass(frozen=True)
class Observation:
    """What a search policy sees before one step, in full-run units of budget."""

    table_id: str
    fields: Mapping[str, Sequence[Any]]
    history: Sequence[tuple[Config, float, float]]
    """Chronological (config, observed validation score, epochs charged) for every lookup so far."""
    budget_used: float
    budget_total: float
    anonymised: bool


@dataclass
class StepOutput:
    """A policy's proposals for one step and what the trainer needs to score them."""

    proposals: list[Config]
    text: str = ""
    """The raw completion; empty for a non-LLM policy."""
    token_ids: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    """Log-probabilities of the generated tokens under the sampling policy."""


class SearchPolicy(Protocol):
    """Anything that searches a table: classical baselines, a prompted LLM, a trained adapter, a Claude model."""

    name: str

    def step(self, obs: Observation, k: int, rng_seed: int) -> StepOutput:
        """Propose up to k configs for the next step."""
        ...


@dataclass
class Trajectory:
    """One complete search on one table."""

    table_id: str
    steps: list[tuple[Observation, StepOutput]]
    terminal_reward: float
    step_rewards: list[float]
    epochs_charged: float
