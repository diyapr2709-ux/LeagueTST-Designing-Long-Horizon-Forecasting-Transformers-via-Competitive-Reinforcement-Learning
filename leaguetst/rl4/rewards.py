"""What a search is paid, and the advantages of one update's batch.

Scores put the pick of any table on one scale, higher better. With r the rank of a value among the table's N true
values (the share at or below it, times N, at least 1):

* "percentile": (N - r) / (N - 1), linear in rank;
* "tail": log(N / r) / log(N), which spreads the top (ranks 1, 36 and 200 of 2,368 score 1.0, 0.54 and 0.32);
* "regret": minus the pick's regret in pooled seed SDs (the endpoint's unit), clipped at ``regret_clip``.

Terminal reward: the mean over the pick budgets (25 and 50 full-run equivalents) of the score of the config the pick
rule (observed best) chooses at that budget, valued by training-only truth (Truth): the surrogate's latent value or
the mean of the seeds the search did not see, so chasing a lucky draw is paid negatively. Step reward: the change in
the pick's true score over one step; over a search they add up to the final pick's score minus the table's mean score.

``batch_advantages`` turns one update's groups (G complete searches of one table with one search seed, plus league
rivals) into one advantage per own step:

1. groups whose own returns have SD below ``min_return_sd`` are dropped, and of the rest only the top
   ``keep_fraction`` of the batch by SD is kept (variance filtering; antithetic pairs are kept or dropped together);
2. the search advantage is the return (or, with "group_rank", league2's centred share of the rest of the pool the
   search beats, times sqrt(12)) minus the group baseline (mean or median); league rivals join the pool;
3. step credit (optional): steps of different searches whose evaluated sets have Jaccard similarity at least
   ``similarity`` (GiGPO's 0.9) form a group; a step's credit is its reward minus its group's baseline (0 alone).
   The credits are rescaled so their SD is ``step_weight`` times the SD of the batch's search advantages (a
   scale-free weight: the score and the transform cannot change the balance), capped per step at ``step_cap``
   times that SD, and scaled down wherever their SD (per step index, then overall) would exceed
   ``max_step_ratio`` (< 1) times it, so the search-level advantage always dominates (the verifier measured
   unweighted credit at 3.5 times the search advantage overall and 10 times at step 1 in v3). The ratios before
   and after are logged, with the anchor hit rate (overall and after the first step).

``immediate`` gives E4b's reward for the ablation preset: each step is paid the centred rank, among the group's
steps at the same index, of the mean true score of the configs it charged; no terminal term.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Sequence

import numpy as np

from leaguetst.rl4.env import Episode
from leaguetst.rl4.interfaces import Trajectory
from leaguetst.rl4.tables import Table
from leaguetst.search.replay import drawn_seed, noise_offset

SCORES = ("percentile", "tail", "regret")
TRANSFORMS = ("none", "group_rank")
BASELINES = ("mean", "median")
STEP_CREDITS = ("none", "similarity")
RANK_SCALE = math.sqrt(12.0)


@dataclass(frozen=True)
class RewardSpec:
    """Every switch of the reward and the advantage; presets set all of them (objective.MAIN_V4)."""

    score: str
    pick_budgets: tuple[float, ...]
    return_transform: str
    group_size: int
    baseline: str
    min_return_sd: float
    keep_fraction: float
    step_credit: str
    similarity: float
    step_weight: float
    step_cap: float
    max_step_ratio: float
    denoise: bool
    regret_clip: float
    immediate: bool

    def __post_init__(self) -> None:
        checks = [(self.score in SCORES, f"score {self.score}"), (self.return_transform in TRANSFORMS, "return_transform"),
                  (self.baseline in BASELINES, "baseline"), (self.step_credit in STEP_CREDITS, "step_credit"),
                  (bool(self.pick_budgets) and min(self.pick_budgets) > 0, "pick_budgets"),
                  (self.group_size >= 2, "group_size"), (0.0 < self.keep_fraction <= 1.0, "keep_fraction"),
                  (0.0 < self.similarity <= 1.0, "similarity"), (self.step_weight >= 0, "step_weight"),
                  (self.step_cap >= 0, "step_cap"), (self.min_return_sd >= 0, "min_return_sd"),
                  (0.0 <= self.max_step_ratio < 1.0, "max_step_ratio must lie in [0, 1): step credit stays below the "
                                                      "search-level advantage"),
                  (self.regret_clip > 0, "regret_clip")]
        for ok, what in checks:
            if not ok:
                raise ValueError(f"bad RewardSpec: {what}")

    @property
    def search_budget(self) -> float:
        return max(self.pick_budgets)


class Scorer:
    """Scores of values on one table, ranked among the table's true values."""

    def __init__(self, table: Table, kind: str, clip: float = 10.0):
        if kind not in SCORES:
            raise ValueError(f"unknown score {kind}")
        self.table, self.kind, self.clip = table, kind, clip
        self.n = len(table.space)
        sd = table.seed_sd()
        self.unit = sd if math.isfinite(sd) and sd > 0 else 1.0
        self.mean = float(np.mean([self.score(v) for v in table.true_array()]))

    def score(self, value: float) -> float:
        if self.kind == "regret":
            return -min((value - self.table.best_true) / self.unit, self.clip)
        if self.n == 1:
            return 1.0
        rank = max(self.table.share_at_or_below(value) * self.n, 1.0)
        if self.kind == "tail":
            return math.log(self.n / rank) / math.log(self.n)
        return (self.n - rank) / (self.n - 1)


class Truth:
    """Training-only values of one search's configs; never on a deployment path.

    With ``denoise`` the value of a config is the surrogate's latent value, or the mean of the seeds this search
    did not see (replay.Table.heldout_value's rule), or its one seed without the search's offset. Without it, the
    value the search observed. ``reads`` records every config read, so tests can check that only charged configs
    were.
    """

    def __init__(self, table: Table, search_seed: int, denoise: bool = True):
        self.table, self.search_seed, self.denoise = table, int(search_seed), denoise
        self.reads: set[str] = set()

    def value(self, cid: str) -> float:
        self.reads.add(cid)
        seeds = self.table.obs[cid]
        shown = drawn_seed(sorted(seeds), self.search_seed, cid)
        if not self.denoise:
            value = seeds[shown].best
            if len(seeds) == 1 and self.table.noise_sd > 0:
                value = max(value + noise_offset(self.search_seed, cid, self.table.noise_sd), 1e-9)
            return float(value)
        if self.table.latent is not None:
            return float(self.table.latent[cid])
        others = [o.best for s, o in seeds.items() if s != shown]
        return float(np.mean(others)) if others else float(seeds[shown].best)


@dataclass
class SearchScore:
    """What one complete search earned: terminal return, per-step rewards, E4b's immediate rewards, and the
    evaluated set before each step (GiGPO's anchor)."""

    terminal: float
    steps: list[float]
    immediate: list[float]
    anchors: list[frozenset[str]]
    truth_reads: frozenset[str] = frozenset()


@dataclass
class Group:
    """One table's group: its own searches (same search seed), league rivals' returns, and an antithetic pair id."""

    table_id: str
    own: list[SearchScore]
    rivals: list[float] = field(default_factory=list)
    pair: str | None = None


def score_search(episode: Episode, spec: RewardSpec, scorer: Scorer | None = None) -> SearchScore:
    """Terminal, step and immediate rewards of a finished search, from its picks and steps only."""
    table = episode.table
    scorer = scorer or Scorer(table, spec.score, spec.regret_clip)
    truth = Truth(table, episode.search_seed, spec.denoise)

    def score_of(cid: str | None) -> float:
        return scorer.score(truth.value(cid)) if cid is not None else scorer.mean

    terminal = float(np.mean([score_of(episode.pick(b)) for b in spec.pick_budgets]))
    steps, immediate, anchors = [], [], []
    for record in episode.records:
        steps.append(score_of(record.incumbent_after) - score_of(record.incumbent_before))
        full = [c for c, s in zip(record.cids, record.statuses) if s == "charged"]
        immediate.append(float(np.mean([score_of(c) for c in full])) if full else float("-inf"))
        anchors.append(record.anchor)
    return SearchScore(terminal, steps, immediate, anchors, frozenset(truth.reads))


def fill_trajectory(trajectory: Trajectory, score: SearchScore) -> Trajectory:
    """The trajectory with its terminal reward and step rewards set."""
    trajectory.terminal_reward = score.terminal
    trajectory.step_rewards = list(score.steps)
    return trajectory


def pooled_rank_scores(own: Sequence[float], rivals: Sequence[float]) -> np.ndarray:
    """Each own value's share of the rest of the pool (own plus rivals) that it beats, ties counting half
    (league2.pooled_rank_scores); -inf loses to everything."""
    pool = [float(r) for r in own] + [float(r) for r in rivals]
    n = len(pool)
    if n < 2:
        return np.zeros(len(own))
    x = np.asarray(pool)
    out = []
    for i in range(len(own)):
        others = np.delete(x, i)
        out.append(((x[i] > others).sum() + 0.5 * (x[i] == others).sum()) / (n - 1))
    return np.asarray(out, dtype=float)


def _centre(x: np.ndarray, baseline: str) -> np.ndarray:
    return x - (np.median(x) if baseline == "median" else x.mean())


def search_advantages(group: Group, spec: RewardSpec) -> np.ndarray:
    """One advantage per own search."""
    own = np.array([s.terminal for s in group.own], dtype=float)
    if spec.return_transform == "group_rank":
        g, pool = len(own), len(own) + len(group.rivals)
        scores = pooled_rank_scores(own, group.rivals) * (pool - 1) / max(g - 1, 1)
        return _centre(scores, spec.baseline) * RANK_SCALE
    pool = np.concatenate([own, np.asarray(group.rivals, dtype=float)])
    base = np.median(pool) if spec.baseline == "median" else pool.mean()
    return own - base


def _jaccard(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def step_groups(group: Group, threshold: float) -> list[list[tuple[int, int]]]:
    """GiGPO-style anchor groups of one table's own steps: greedy, Jaccard similarity of the evaluated sets at
    least ``threshold`` to the group's first member, at most one step per search in a group."""
    clusters: list[tuple[frozenset, list[tuple[int, int]], set[int]]] = []
    for i, search in enumerate(group.own):
        for t, anchor in enumerate(search.anchors):
            for rep, members, searches in clusters:
                if i not in searches and _jaccard(rep, anchor) >= threshold:
                    members.append((i, t))
                    searches.add(i)
                    break
            else:
                clusters.append((anchor, [(i, t)], {i}))
    return [members for _, members, _ in clusters]


@dataclass
class BatchAdvantages:
    advantages: list[list[list[float]]]
    """Per group, per own search, per step (empty for a dropped group)."""
    kept: list[bool]
    diagnostics: dict[str, float]


def _keep(groups: Sequence[Group], spec: RewardSpec) -> tuple[list[bool], list[float]]:
    sds = [float(np.std([s.terminal for s in g.own])) for g in groups]
    units: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        units.setdefault(g.pair if g.pair is not None else f"#{i}", []).append(i)
    unit_sd = {u: float(np.mean([sds[i] for i in members])) for u, members in units.items()}
    eligible = [u for u in units if unit_sd[u] >= spec.min_return_sd]
    n_keep = math.ceil(spec.keep_fraction * len(units))
    chosen = sorted(eligible, key=lambda u: -unit_sd[u])[:n_keep]
    kept = [False] * len(groups)
    for u in chosen:
        for i in units[u]:
            kept[i] = True
    return kept, sds


def batch_advantages(groups: Sequence[Group], spec: RewardSpec) -> BatchAdvantages:
    """Advantages of one update; see the module docstring."""
    for g in groups:
        if len(g.own) != spec.group_size:
            raise ValueError(f"group {g.table_id} has {len(g.own)} own searches, the spec registers {spec.group_size}")
    kept, sds = _keep(groups, spec) if not spec.immediate else ([True] * len(groups), [0.0] * len(groups))
    out: list[list[list[float]]] = [[] for _ in groups]
    diag: dict[str, float] = {"groups": len(groups), "kept": int(sum(kept)), "return_sd_mean": float(np.mean(sds)) if sds else 0.0}
    if spec.immediate:
        for gi, g in enumerate(groups):
            depth = max(len(s.immediate) for s in g.own)
            adv = [np.zeros(len(s.immediate)) for s in g.own]
            for t in range(depth):
                present = [i for i, s in enumerate(g.own) if t < len(s.immediate)]
                if len(present) < 2:
                    continue
                ranks = pooled_rank_scores([g.own[i].immediate[t] for i in present], [])
                for i, a in zip(present, _centre(ranks, spec.baseline) * RANK_SCALE):
                    adv[i][t] = a
            out[gi] = [a.tolist() for a in adv]
        diag.update({"ratio_final": float("nan"), "anchor_hit_rate": float("nan")})
        return BatchAdvantages(out, kept, diag)

    search_adv = {gi: search_advantages(g, spec) for gi, g in enumerate(groups) if kept[gi]}
    all_adv = np.concatenate(list(search_adv.values())) if search_adv else np.zeros(0)
    sd_a = float(all_adv.std()) if len(all_adv) else 0.0
    credit: dict[tuple[int, int, int], float] = {}
    hits = steps_total = hits_later = later_total = 0
    if spec.step_credit == "similarity":
        for gi, g in enumerate(groups):
            if not kept[gi]:
                continue
            for members in step_groups(g, spec.similarity):
                rewards = np.array([g.own[i].steps[t] for i, t in members], dtype=float)
                centred = _centre(rewards, spec.baseline) if len(members) > 1 else np.zeros(1)
                for (i, t), c in zip(members, centred):
                    credit[(gi, i, t)] = float(c)
                    steps_total += 1
                    hits += len(members) > 1
                    if t > 0:
                        later_total += 1
                        hits_later += len(members) > 1
    keys = list(credit)
    raw = np.array([credit[k] for k in keys], dtype=float)
    first = np.array([k[2] == 0 for k in keys], dtype=bool)

    def ratio(values: np.ndarray, mask: np.ndarray | None = None) -> float:
        part = values if mask is None else values[mask]
        return float(part.std() / sd_a) if len(part) and sd_a > 0 else 0.0

    sd_c = float(raw.std()) if len(raw) else 0.0
    diag.update({"search_adv_sd": sd_a, "step_reward_credit_sd": sd_c, "ratio_unscaled": ratio(raw),
                 "ratio_unscaled_first": ratio(raw, first),
                 "anchor_hit_rate": hits / steps_total if steps_total else 0.0,
                 "anchor_hit_rate_later": hits_later / later_total if later_total else 0.0})
    final = raw.copy()
    if len(final):
        if sd_a <= 0 or sd_c <= 0:
            final[:] = 0.0
        else:
            final = spec.step_weight * sd_a * raw / sd_c
            diag.update({"ratio_weighted": ratio(final), "ratio_weighted_first": ratio(final, first)})
            limit = spec.step_cap * sd_a
            final = np.clip(final, -limit, limit)
            target = spec.max_step_ratio * sd_a
            index = np.array([k[2] for k in keys])
            for t in np.unique(index):
                mask = index == t
                s = final[mask].std()
                if s > target:
                    final[mask] *= target / s
            s = final.std()
            if s > target:
                final *= target / s
    diag.update({"ratio_final": ratio(final), "ratio_final_first": ratio(final, first)})
    final_map = dict(zip(keys, final.tolist()))
    for gi, g in enumerate(groups):
        if not kept[gi]:
            continue
        out[gi] = [[float(search_adv[gi][i] + final_map.get((gi, i, t), 0.0)) for t in range(len(s.steps))]
                   for i, s in enumerate(g.own)]
    return BatchAdvantages(out, kept, diag)


def shuffle_rewards(groups: Sequence[Group], seed: int) -> list[Group]:
    """The shuffled-reward control: terminal returns permuted across every search of the batch (own and rival,
    across tables), step and immediate rewards permuted across every step. Anchors stay, so only the pairing of
    reward and behaviour is broken."""
    rng = np.random.default_rng(int(seed))
    terminals = [s.terminal for g in groups for s in g.own] + [r for g in groups for r in g.rivals]
    steps = [x for g in groups for s in g.own for x in s.steps]
    immediate = [x for g in groups for s in g.own for x in s.immediate]
    terminals = [terminals[int(j)] for j in rng.permutation(len(terminals))]
    steps = [steps[int(j)] for j in rng.permutation(len(steps))]
    immediate = [immediate[int(j)] for j in rng.permutation(len(immediate))]
    out, a, b, c = [], 0, 0, 0
    for g in groups:
        own = []
        for s in g.own:
            n = len(s.steps)
            own.append(replace(s, terminal=terminals[a], steps=steps[b:b + n], immediate=immediate[c:c + n]))
            a, b, c = a + 1, b + n, c + n
        out.append(replace(g, own=own))
    for g in out:
        g.rivals = terminals[a:a + len(g.rivals)]
        a += len(g.rivals)
    return out
