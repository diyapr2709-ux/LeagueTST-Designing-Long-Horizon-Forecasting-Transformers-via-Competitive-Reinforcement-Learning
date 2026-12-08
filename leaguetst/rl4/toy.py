"""A CPU stand-in for the LLM policy and a minimal trainer, for the RL core's tests only; never deployed, never
evidence about the LLM (critic 3.3).

ToyPolicy samples k proposals (with replacement) from the configs not yet fully evaluated, with probability
proportional to exp(sum over fields f of theta[f][v] + w[f] * e[f][v]), v the config's value position in field f.
theta is a fixed preference; e[f][v] is the mean centred rank (+1 best, -1 worst) of the observed values of the
evaluated configs holding v; w is how far the policy follows that evidence (0 when ``reads_history`` is off).
Each proposal's log-probability is one "token" of the step's sequence, so the trainer below runs the same
objective (objective.token_weights), advantages (rewards.batch_advantages) and groups (league.play_group) the LLM
trainer uses.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from leaguetst.rl4 import objective as obj
from leaguetst.rl4.baselines import _Indexed
from leaguetst.rl4.env import TableObservation
from leaguetst.rl4.interfaces import StepOutput
from leaguetst.rl4.league import League, play_group
from leaguetst.rl4.rewards import batch_advantages, shuffle_rewards
from leaguetst.rl4.tables import Table


class ToyPolicy:
    name = "toy"

    def __init__(self, sizes: Sequence[int], reads_history: bool = True, w: float = 0.0):
        self.sizes = tuple(sizes)
        self.reads_history = reads_history
        self.theta = [np.zeros(m) for m in self.sizes]
        self.w = np.full(len(self.sizes), float(w) if reads_history else 0.0)
        self._cache: dict = {}

    def frozen(self) -> "ToyPolicy":
        out = copy.deepcopy(self)
        out._cache = {}
        return out

    def _context(self, obs: TableObservation) -> tuple[_Indexed, np.ndarray, list[np.ndarray]]:
        ix = _Indexed(obs, self._cache)
        allowed = np.array(ix.unseen())
        ev = [np.zeros(m) for m in self.sizes]
        if self.reads_history and len(ix.full) >= 2:
            ordered = sorted(ix.full, key=ix.full.get)
            scores = 1.0 - 2.0 * np.arange(len(ordered)) / (len(ordered) - 1)
            rows = np.array(ordered)
            for f, m in enumerate(self.sizes):
                counts = np.bincount(rows[:, f], minlength=m)
                sums = np.bincount(rows[:, f], weights=scores, minlength=m)
                ev[f] = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)
        return ix, allowed, ev

    def _probs(self, allowed: np.ndarray, ev: list[np.ndarray]) -> np.ndarray:
        logits = np.zeros(len(allowed))
        for f in range(len(self.sizes)):
            logits += self.theta[f][allowed[:, f]] + self.w[f] * ev[f][allowed[:, f]]
        p = np.exp(logits - logits.max())
        return p / p.sum()

    def step(self, obs: TableObservation, k: int, rng_seed: int) -> StepOutput:
        ix, allowed, ev = self._context(obs)
        if not len(allowed):
            return StepOutput([])
        p = self._probs(allowed, ev)
        picks = np.random.default_rng(rng_seed).choice(len(p), size=k, replace=True, p=p)
        return StepOutput([ix.config(tuple(allowed[i])) for i in picks], logprobs=[float(np.log(p[i])) for i in picks])

    def logp(self, obs: TableObservation, proposals: Sequence[dict]) -> np.ndarray:
        ix, allowed, ev = self._context(obs)
        p = self._probs(allowed, ev)
        where = {tuple(a): i for i, a in enumerate(allowed)}
        return np.array([np.log(p[where[ix.index(c)]]) for c in proposals])

    def ascend(self, items: Sequence[tuple[TableObservation, Sequence[dict], np.ndarray]], lr: float) -> None:
        """theta += lr * sum(weight * grad log p) over every (observation, proposals, per-proposal weights)."""
        g_theta = [np.zeros(m) for m in self.sizes]
        g_w = np.zeros(len(self.sizes))
        for obs, proposals, weights in items:
            ix, allowed, ev = self._context(obs)
            p = self._probs(allowed, ev)
            for c, weight in zip(proposals, weights):
                if weight == 0:
                    continue
                t = ix.index(c)
                for f, m in enumerate(self.sizes):
                    g_theta[f] -= weight * np.bincount(allowed[:, f], weights=p, minlength=m)
                    g_theta[f][t[f]] += weight
                    g_w[f] += weight * (ev[f][t[f]] - float(p @ ev[f][allowed[:, f]]))
        for f in range(len(self.sizes)):
            self.theta[f] += lr * g_theta[f]
        if self.reads_history:
            self.w += lr * g_w


@dataclass
class ToyLog:
    update: int
    mean_return: float
    kept: int
    diagnostics: dict[str, float]


def train_toy(policy: ToyPolicy, make_tables: Callable[[int], Sequence[Table]], preset: obj.Preset, updates: int,
              guard, seed: int = 0, k: int = 4, league: League | None = None) -> list[ToyLog]:
    """Train ``policy`` for ``updates`` updates on the tables ``make_tables(update)`` returns."""
    rng = np.random.default_rng(seed)
    reference = policy.frozen()
    algo = preset.algo
    logs = []
    for update in range(updates):
        if league is not None:
            league.maybe_snapshot(update, policy.frozen)
        played = [play_group(policy, t, int(rng.integers(2**31)), preset.reward, k, int(rng.integers(2**31)), guard,
                             league) for t in make_tables(update)]
        groups = [p.group for p in played]
        if preset.shuffle_rewards:
            groups = shuffle_rewards(groups, int(rng.integers(2**31)))
        adv = batch_advantages(groups, preset.reward)
        sequences = []
        for g, p, a, kept in zip(groups, played, adv.advantages, adv.kept):
            flat = obj.is_flat([s.terminal for s in g.own], preset.algo.flat_threshold)
            if not kept or (preset.algo.dynamic_sampling and flat and not any(x for s in g.own for x in s.steps)):
                continue
            for trajectory, steps in zip(p.own, a):
                for (obs, out), advantage in zip(trajectory.steps, steps):
                    if out.proposals:
                        sequences.append((obs, list(out.proposals), np.array(out.logprobs), advantage))
        lr = algo.lr * obj.lr_at(update, updates, algo.warmup, algo.lr_floor, algo.schedule)
        for part in obj.minibatch_indices(preset.algo, len(sequences), int(rng.integers(2**31))):
            items = []
            width = max(len(sequences[i][1]) for i in part)
            new = np.zeros((len(part), width))
            old = np.zeros((len(part), width))
            ref = np.zeros((len(part), width))
            mask = np.zeros((len(part), width))
            for r, i in enumerate(part):
                obs, proposals, logps, _ = sequences[i]
                n = len(proposals)
                new[r, :n] = policy.logp(obs, proposals)
                old[r, :n] = logps
                if algo.kl > 0:
                    ref[r, :n] = reference.logp(obs, proposals)
                mask[r, :n] = 1.0
            advs = np.array([sequences[i][3] for i in part])
            weights, _ = obj.token_weights(new, old, advs, mask, algo, ref=ref if algo.kl > 0 else None)
            for r, i in enumerate(part):
                obs, proposals, _, _ = sequences[i]
                items.append((obs, proposals, weights[r, :len(proposals)]))
            policy.ascend(items, lr)
        logs.append(ToyLog(update, float(np.mean([s.terminal for g in groups for s in g.own])), int(sum(adv.kept)),
                           adv.diagnostics))
    return logs
