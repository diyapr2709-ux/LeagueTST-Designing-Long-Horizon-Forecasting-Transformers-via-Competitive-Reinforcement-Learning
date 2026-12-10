"""Groups of complete searches for one table, with or without a league (the owner's league arm, 5 Dec).

``play_group`` runs the group of one table: ``group_size`` searches by the current policy with one search seed
(common random numbers: every search sees the same seed draw for the same config) and, in league mode,
``rivals_per_group`` rival searches with the same seed, each by a member of the league: an earlier checkpoint of
the policy or a classical baseline. Every search, own or rival, goes through its own Episode, so each is charged by
replay.Oracle exactly as any search is; only charged lookups reach a pick, and the reward reads training truth only
for picks and incumbents. Rivals carry no gradient.

What is kept from E4b's league2 (leaguetst/architect/league2.py; docs/E4b_diagnosis.md):
* rivals sit inside the reward, never only in the baseline (D5 showed a baseline-only league cannot change the
  update): with the "group_rank" transform each own search is scored by its share of the rest of the pool (own
  searches plus rivals) it beats, ties half, times (pool - 1) / (group - 1), centred over the own searches and
  times sqrt(12) (league2.group_advantages);
* rivals are drawn without replacement with weight strength**2, strength being the share of the members each
  member beats or ties (league2.strength, STRENGTH_POWER 2), or uniformly (the A5 control);
* up to four rivals per group.
What changed: a rival is a whole search on the same table and seed by a league member (an earlier checkpoint or a
classical baseline), not a config from the episode's own history; it is scored by its terminal return, as the own
searches are; a member's strength is its mean win rate against the current policy's searches; relabelling and
anonymisation come from the table generators, not from the league; a checkpoint joins the pool every
``checkpoint_every`` updates and the pool keeps the latest ``max_checkpoints`` and every listed baseline.

The arms differ in one field: MAIN_V4 (league None), MAIN_V4_LEAGUE (strength rivals), MAIN_V4_UNIFORM (uniform
rivals).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np

from leaguetst.rl4.anonymize import View
from leaguetst.rl4.baselines import make_baseline
from leaguetst.rl4.env import Episode, run_search, step_seed
from leaguetst.rl4.interfaces import SearchPolicy, Trajectory
from leaguetst.rl4.rewards import Group, RewardSpec, Scorer, fill_trajectory, score_search
from leaguetst.rl4.tables import Table

RIVAL_MODES = ("strength", "uniform")
STRENGTH_POWER = 2.0


@dataclass(frozen=True)
class LeagueSpec:
    """The league's composition; registered with the arm. Each group gets ``snapshot_rivals`` searches by earlier
    checkpoints of the policy (the start checkpoint included) and ``classical_rivals`` by classical baselines."""

    snapshot_rivals: int
    classical_rivals: int
    rival_mode: str
    checkpoint_every: int
    max_checkpoints: int
    baselines: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.rival_mode not in RIVAL_MODES or self.checkpoint_every < 1 or self.max_checkpoints < 1:
            raise ValueError("bad LeagueSpec")
        if self.snapshot_rivals < 0 or self.classical_rivals < 0 or self.rivals_per_group < 1:
            raise ValueError("a league group needs at least one rival")
        if self.classical_rivals > len(self.baselines):
            raise ValueError("more classical rivals than listed baselines")

    @property
    def rivals_per_group(self) -> int:
        return self.snapshot_rivals + self.classical_rivals


LEAGUE_V4 = LeagueSpec(snapshot_rivals=3, classical_rivals=1, rival_mode="strength", checkpoint_every=10,
                       max_checkpoints=8, baselines=("random", "tpe", "re"))
"""Four rivals per group (league2's four): three earlier checkpoints (the start included; the latest 8 kept, one
every 10 updates) and one classical baseline (random search, TPE or regularised evolution), strength-weighted.
With leaguetst/rl4/llm/trainer.py: league_rivals = 3, snapshot_every = 10, pool_size = 8; the core runs the
classical rival itself."""


def weighted_draw(names: Sequence[str], k: int, weights: np.ndarray | None, rng: np.random.Generator) -> list[str]:
    """``k`` names without replacement when there are enough, with replacement otherwise."""
    if k <= 0 or not names:
        return []
    p = None if weights is None else weights / weights.sum()
    picks = rng.choice(len(names), size=k, replace=len(names) < k, p=p)
    return [names[int(i)] for i in picks]


def strength(values: Sequence[float]) -> np.ndarray:
    """Share of the values each value beats or ties (league2.strength): 1 for the best, 1/n for a unique worst."""
    r = np.asarray(list(values), dtype=float)
    return np.array([(r <= x).sum() / len(r) for x in r]) if len(r) else np.zeros(0)


class League:
    """The pool of rival members and their records."""

    def __init__(self, spec: LeagueSpec, baselines: Mapping[str, SearchPolicy] | None = None):
        self.spec = spec
        self.members: dict[str, SearchPolicy] = {}
        self.kinds: dict[str, str] = {}
        given = dict(baselines or {})
        for name in spec.baselines:
            self.members[name] = given.get(name) or make_baseline(name)
            self.kinds[name] = "baseline"
        self.wins: dict[str, list[float]] = {}

    def checkpoints(self) -> list[str]:
        return [n for n, kind in self.kinds.items() if kind == "checkpoint"]

    def add_checkpoint(self, name: str, policy: SearchPolicy) -> None:
        """A frozen copy of the policy joins the pool; the oldest checkpoint beyond ``max_checkpoints`` leaves."""
        if name in self.members:
            raise ValueError(f"member {name} exists")
        self.members[name], self.kinds[name] = policy, "checkpoint"
        while len(self.checkpoints()) > self.spec.max_checkpoints:
            old = self.checkpoints()[0]
            del self.members[old], self.kinds[old]
            self.wins.pop(old, None)

    def maybe_snapshot(self, update: int, freeze: Callable[[], SearchPolicy]) -> str | None:
        """Add ``freeze()`` as checkpoint "ckpt-<update>" when ``update`` is a multiple of ``checkpoint_every``."""
        if update % self.spec.checkpoint_every:
            return None
        name = f"ckpt-{update}"
        self.add_checkpoint(name, freeze())
        return name

    def weights(self, names: Sequence[str]) -> np.ndarray | None:
        """league2's strength**2 over the members' mean win rates (a member never played counts as the strongest),
        or None for uniform draws."""
        if self.spec.rival_mode == "uniform":
            return None
        everyone = list(self.members)
        means = [float(np.mean(self.wins[n])) if self.wins.get(n) else 1.0 for n in everyone]
        s = dict(zip(everyone, strength(means) ** STRENGTH_POWER))
        return np.array([s.get(n, 1.0) for n in names], dtype=float)

    def draw(self, rng: np.random.Generator) -> list[str]:
        """One group's rivals: ``snapshot_rivals`` checkpoints, then ``classical_rivals`` baselines, each kind
        without replacement when it has enough members; refuses a pool with no checkpoint (add the start
        checkpoint, ckpt-0, first)."""
        checkpoints = self.checkpoints()
        if self.spec.snapshot_rivals and not checkpoints:
            raise ValueError("the pool holds no checkpoint; add the start checkpoint before the first group")
        baselines = [n for n, kind in self.kinds.items() if kind == "baseline"]
        return (weighted_draw(checkpoints, self.spec.snapshot_rivals, self.weights(checkpoints), rng)
                + weighted_draw(baselines, self.spec.classical_rivals, self.weights(baselines), rng))

    def record(self, name: str, rival_return: float, own_returns: Sequence[float]) -> None:
        """The rival's win rate against the group's own searches, ties half."""
        own = np.asarray(own_returns, dtype=float)
        self.wins.setdefault(name, []).append(float(((rival_return > own).sum() + 0.5 * (rival_return == own).sum()) / len(own)))


@dataclass
class PlayedGroup:
    group: Group
    own: list[Trajectory]
    own_episodes: list[Episode]
    rival_names: list[str]
    rival_episodes: list[Episode]

    @property
    def epochs(self) -> dict[str, float]:
        """Epochs charged by the own and the rival searches."""
        return {"own": float(sum(e.spent for e in self.own_episodes)),
                "rivals": float(sum(e.spent for e in self.rival_episodes))}


def play_group(policy: SearchPolicy, table: Table, search_seed: int, spec: RewardSpec, k: int, rng_seed: int,
               guard, league: League | None = None, view: View | None = None, scorer: Scorer | None = None) -> PlayedGroup:
    """One table's group: ``spec.group_size`` own searches and, with a league, its rivals; refuses a table the
    guard refuses."""
    guard.check([table])
    scorer = scorer or Scorer(table, spec.score, spec.regret_clip)
    budget = spec.search_budget
    own, episodes, scores = [], [], []
    for i in range(spec.group_size):
        episode = Episode(table, budget, search_seed, view)
        trajectory = run_search(policy, episode, k, step_seed(rng_seed, i))
        score = score_search(episode, spec, scorer)
        own.append(fill_trajectory(trajectory, score))
        episodes.append(episode)
        scores.append(score)
    names, rival_episodes, rival_returns = [], [], []
    if league is not None:
        rng = np.random.default_rng(step_seed(rng_seed, 10_000))
        names = league.draw(rng)
        for j, name in enumerate(names):
            episode = Episode(table, budget, search_seed, view)
            run_search(league.members[name], episode, k, step_seed(rng_seed, 20_000 + j))
            rival_returns.append(score_search(episode, spec, scorer).terminal)
            rival_episodes.append(episode)
        for name, r in zip(names, rival_returns):
            league.record(name, r, [s.terminal for s in scores])
    group = Group(table.table_id, scores, rival_returns, table.params.get("pair"))
    return PlayedGroup(group, own, episodes, names, rival_episodes)
