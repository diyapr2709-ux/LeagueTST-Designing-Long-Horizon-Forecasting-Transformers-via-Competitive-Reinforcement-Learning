"""E4b league GRPO, version 2: the parts that run without a model.

docs/E4b_diagnosis.md found that E4's policies learned the source table's
fixed preferences (instance norm and architecture), which run against the
target table, that a quarter of deployed proposals repeated evaluated
configs, that the floor reward of a wasted proposal squeezed the advantages
of the valid ones, and that rivals entered only the group baseline, where
they cannot change the expected update. Version 2 (docs/prereg_E4b.md)
changes four things and nothing else:

* relabelling: each training episode sees the source table under a fresh
  random relabelling (a permutation of the 74 architectures and of the values
  of n_heads, dropout and instance_norm). Every architecture holds every
  combination of those three fields, so the map is a bijection of the
  feasible set. No fixed preference earns reward across episodes; only what
  the policy reads from the evaluated configs in its prompt does.
* unseen decoding: the token trie holds only configs not evaluated yet in the
  episode, so no proposal is wasted on a repeat and no floor reward is needed.
* rivals in the reward: each proposal is scored by its rank among the group
  and up to four rivals, configs evaluated earlier in the episode (each one
  proposed by an earlier version of the policy), drawn with weights that
  grow with their strength. Beating strong earlier configs is what pays.
* advantages: the centred rank score times a constant (sqrt(12), the inverse
  SD of a uniform score), with no per-group standard deviation (Dr. GRPO).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import numpy as np

from leaguetst.architect.constrained import canonical_text
from leaguetst.architect.prompt import build_messages
from leaguetst.search.replay import MUTABLE_FIELDS, BudgetExhausted, Oracle, Space, Table

ARCH_FIELDS = ("patch_len", "stride", "n_layers", "d_model", "ff_ratio")
FREE_FIELDS = ("n_heads", "dropout", "instance_norm")
RANK_SCALE = math.sqrt(12.0)
STRENGTH_POWER = 2.0
RIVAL_MODES = ("strength", "uniform", "none")


def architecture_groups(space: Space) -> dict[tuple, dict[tuple, str]]:
    """Architecture -> (n_heads, dropout, instance_norm) -> config id; refuses a set that is not a full product."""
    assert tuple(f for f in MUTABLE_FIELDS if f not in FREE_FIELDS) == ARCH_FIELDS
    groups: dict[tuple, dict[tuple, str]] = {}
    for cid in space.ids:
        choice = space.choices[cid]
        arch = tuple(choice[f] for f in ARCH_FIELDS)
        groups.setdefault(arch, {})[tuple(choice[f] for f in FREE_FIELDS)] = cid
    full = math.prod(len(space.domains[f]) for f in FREE_FIELDS)
    short = [arch for arch, members in groups.items() if len(members) != full]
    if short:
        raise ValueError(f"{len(short)} architectures lack some free-field combinations; relabelling needs a full product")
    return groups


def relabelling(space: Space, rng: np.random.Generator, swap_instance_norm: bool | None = None) -> dict[str, str]:
    """A random bijection of the feasible set: config c shows the observations of config mapping[c].

    ``swap_instance_norm`` fixes the instance-norm map (True: on shows off's observations and the reverse;
    False: unchanged); training alternates it across episodes (prereg_E4b.md addendum 1, N2). None draws it.
    """
    groups = architecture_groups(space)
    archs = sorted(groups)
    arch_map = {arch: archs[j] for arch, j in zip(archs, rng.permutation(len(archs)))}
    value_maps = {}
    for f in FREE_FIELDS:
        domain = space.domains[f]
        value_maps[f] = {v: domain[j] for v, j in zip(domain, rng.permutation(len(domain)))}
    if swap_instance_norm is not None:
        value_maps["instance_norm"] = {False: bool(swap_instance_norm), True: not swap_instance_norm}
    mapping = {}
    for arch, members in groups.items():
        target = groups[arch_map[arch]]
        for free, cid in members.items():
            mapping[cid] = target[tuple(value_maps[f][v] for f, v in zip(FREE_FIELDS, free))]
    return mapping


def describe_relabelling(mapping: dict[str, str], space: Space) -> dict[str, Any]:
    """The free-field value maps and the number of architectures that stay in place, for the training log."""
    out: dict[str, Any] = {}
    for f in FREE_FIELDS:
        pairs = {}
        for cid, image in mapping.items():
            pairs[str(space.choices[cid][f])] = str(space.choices[image][f])
        out[f] = dict(sorted(pairs.items()))
    out["fixed_architectures"] = len({space.architecture(c) for c, image in mapping.items()
                                      if space.architecture(c) == space.architecture(image)})
    return out


def relabel_table(table: Table, mapping: dict[str, str]) -> Table:
    """The table in which config c holds the seeds, curves and epochs of config mapping[c]."""
    if set(mapping) != set(table.ids) or set(mapping.values()) != set(table.ids):
        raise ValueError("the relabelling must be a bijection of the table's configs")
    out = Table.__new__(Table)
    out.penalty, out.n_diverged = table.penalty, table.n_diverged
    out.obs = {c: table.obs[mapping[c]] for c in table.ids}
    out.model_configs = dict(table.model_configs)
    out.ids = list(table.ids)
    out._true = {c: table.true_value(mapping[c]) for c in table.ids}
    most = table.reference_seeds
    reference = {c: v for c, v in out._true.items() if len(out.obs[c]) == most}
    out.best_id = min(reference, key=reference.get)
    out.best_true = reference[out.best_id]
    out.reference_seeds = most
    return out


class TokenCache:
    """Token ids of every config's canonical text followed by the end-of-turn token, computed once."""

    def __init__(self, encode: Callable[[str], Iterable[int]], space: Space, end_id: int, anonymous: bool = False):
        self.end_id = int(end_id)
        self.tokens = {cid: tuple(int(t) for t in encode(canonical_text(space.choices[cid], anonymous))) + (self.end_id,)
                       for cid in space.ids}
        self.max_len = max(len(t) for t in self.tokens.values())


class UnseenTrie:
    """Allowed next tokens after any prefix, over the configs not in ``exclude``.

    Same ``allowed`` interface as leaguetst.architect.constrained.ConfigTrie,
    so a sampled completion is always one config that the episode has not
    evaluated yet; ``config_of`` maps a sampled token sequence back to it.
    """

    def __init__(self, cache: TokenCache, exclude: Iterable[str] = ()):
        excluded = set(exclude)
        self.end_id = cache.end_id
        self.ids = [c for c in sorted(cache.tokens) if c not in excluded]
        if not self.ids:
            raise BudgetExhausted
        self.root: dict[int, dict] = {}
        for cid in self.ids:
            node = self.root
            for token in cache.tokens[cid]:
                node = node.setdefault(token, {})
        self._by_tokens = {cache.tokens[c]: c for c in self.ids}

    def allowed(self, prefix: list[int]) -> list[int]:
        node = self.root
        for token in prefix:
            if token == self.end_id:
                return [self.end_id]
            node = node.get(int(token))
            if node is None:
                return [self.end_id]
        return list(node) if node else [self.end_id]

    def config_of(self, tokens: Iterable[int]) -> str | None:
        """The config whose canonical tokens (through the end token) start ``tokens``, or None."""
        sequence = []
        for token in tokens:
            sequence.append(int(token))
            if int(token) == self.end_id:
                break
        return self._by_tokens.get(tuple(sequence))


def strength(rewards: Iterable[float]) -> np.ndarray:
    """Share of the history each config beats or ties: 1 for the best, 1/n for a unique worst."""
    r = np.asarray(list(rewards), dtype=float)
    return np.array([(r <= x).sum() / len(r) for x in r]) if len(r) else np.zeros(0)


def draw_rivals(history: list[tuple[str, float]], k: int, mode: str, rng: np.random.Generator) -> list[tuple[str, float]]:
    """Up to ``k`` rivals (config id, reward) from configs evaluated before this step, without replacement.

    "strength": weight strength**2, so strong earlier configs are drawn most;
    "uniform": equal weights; "none": no rivals.
    """
    if mode not in RIVAL_MODES:
        raise ValueError(f"unknown rival mode {mode}")
    if mode == "none" or not history or k <= 0:
        return []
    weights = None
    if mode == "strength":
        w = strength([reward for _, reward in history]) ** STRENGTH_POWER
        weights = w / w.sum()
    picks = rng.choice(len(history), size=min(k, len(history)), replace=False, p=weights)
    return [history[int(i)] for i in picks]


def pooled_rank_scores(own: list[float | None], rivals: list[float]) -> np.ndarray:
    """Each own proposal's share of the rest of the pool (group plus rivals) that it beats, ties counting half.

    Higher reward is better. A proposal without a reward (outside the allowed
    set, which unseen decoding rules out) loses to every reward and ties with
    the others that have none.
    """
    pool = [(-math.inf if r is None else float(r)) for r in own] + [float(r) for r in rivals]
    n = len(pool)
    if n < 2:
        return np.zeros(len(own))
    scores = []
    for i in range(len(own)):
        x = pool[i]
        wins = sum(1.0 if x > y else 0.5 if x == y else 0.0 for j, y in enumerate(pool) if j != i)
        scores.append(wins / (n - 1))
    return np.array(scores)


def rank_advantages(scores: np.ndarray) -> np.ndarray:
    """Centred scores times a constant (no per-group standard deviation)."""
    scores = np.asarray(scores, dtype=float)
    return (scores - scores.mean()) * RANK_SCALE if len(scores) else scores


def group_advantages(own_rewards: list[float | None], rivals: list[float]) -> dict[str, Any]:
    """Advantages of one group, and what the rivals did to them (logged for the analysis of E4b).

    Scores count wins over the rest of the pool divided by (group size - 1), not by (pool size - 1), so the
    group-against-group part has the same scale with or without rivals and league2 and none2 differ only in
    the rivals' wins (prereg_E4b.md addendum 1). Inside one group the rivals can never reorder the proposals
    (a better proposal beats everything a worse one beats); they change only the spacing. ``rivals_corr`` is
    the correlation of the advantages with and without rivals, and ``rivals_changed`` says the spacing
    changed beyond a uniform rescaling.
    """
    group = len(own_rewards)
    if group < 2:
        zero = np.zeros(group)
        return {"advantages": zero, "zero_variance": True, "rivals_changed": False, "rivals_corr": None}
    pool = group + len(rivals)
    with_rivals = rank_advantages(pooled_rank_scores(own_rewards, rivals) * (pool - 1) / (group - 1))
    alone = rank_advantages(pooled_rank_scores(own_rewards, []))
    corr = None
    if rivals and with_rivals.std() > 0 and alone.std() > 0:
        corr = float(np.corrcoef(with_rivals, alone)[0, 1])
    changed = bool(rivals) and (corr is None and not np.allclose(with_rivals, alone) or (corr is not None and corr < 1 - 1e-9))
    return {"advantages": with_rivals, "zero_variance": bool(np.allclose(with_rivals, 0.0)), "rivals_changed": changed,
            "rivals_corr": corr}


@dataclass
class SearchLog:
    steps: int = 0
    proposals: int = 0
    duplicates: int = 0
    invalid: int = 0
    reasons: dict[str, int] = field(default_factory=dict)
    groups: list[list] = field(default_factory=list)  # the proposed config ids of every step, in order


def score_proposals(oracle: Oracle, cids: list[str | None], history: dict[str, float], log: SearchLog) -> list[float | None]:
    """Rewards (-log val MSE) of one group; every distinct new config is charged once by the oracle.

    A config proposed twice in the same group is looked up once and both
    copies get its reward. A proposal outside the unseen set (None or already
    evaluated) is counted as invalid and gets no reward.
    """
    rewards: list[float | None] = []
    in_group: set[str] = set()
    for cid in cids:
        log.proposals += 1
        if cid is None or cid in history:
            log.invalid += 1
            log.reasons["outside the unseen set"] = log.reasons.get("outside the unseen set", 0) + 1
            rewards.append(None)
            continue
        if cid in in_group:
            log.duplicates += 1
        in_group.add(cid)
        rewards.append(-math.log(oracle.full(cid)))
    return rewards


Proposer = Callable[[list[dict[str, str]], int, set[str]], list["str | None"]]


def run_search(oracle: Oracle, space: Space, dataset: str, horizon: int, propose: Proposer, group: int = 8,
               anonymous: bool = False, max_idle_steps: int = 20) -> SearchLog:
    """A deployment: the prompt of E4 (leaguetst.architect.prompt), proposals drawn from the unseen configs only.

    ``propose(messages, n, seen)`` returns n config ids (None for a completion
    that is not a config). Stops when the budget is spent, when every config
    is evaluated, or after ``max_idle_steps`` steps that add nothing.
    """
    log = SearchLog()
    history: dict[str, float] = {}
    idle = 0
    try:
        while idle < max_idle_steps and len(history) < len(space.ids):
            messages = build_messages(dataset, horizon, space, list(history.items()), anonymous)
            cids = propose(messages, group, set(history))
            log.groups.append(list(cids))
            before = len(history)
            rewards = score_proposals(oracle, cids, history, log)
            for reward, cid in zip(rewards, cids):
                if reward is not None and cid is not None:
                    history[cid] = math.exp(-reward)
            log.steps += 1
            idle = idle + 1 if len(history) == before else 0
    except BudgetExhausted:
        pass
    return log
