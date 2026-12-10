"""Classical comparators and the same-information controls, each a SearchPolicy run through the same Episode
(replay.Oracle) as the LLM arms.

* RandomSearch, OptunaTPE (replay.tpe: Optuna's multivariate TPE, an infeasible or repeated proposal replaced by the
  nearest unseen config), CategoricalTPE (a fast numpy TPE with one categorical density per field),
  RegularizedEvolution (replay.regularized_evolution: aging population 20, tournament 5, one-field mutation) and
  ASHA (replay.asha: rungs 1, 3, 9 and a full run, eta 3, partial lookups).
* Same-information controls (A13 analogue): ``portfolio_from_tables`` orders configs by their mean normalised rank
  over the training tables (or greedily); Portfolio evaluates that list in order, then random; ``warm_tpe`` is TPE
  that first evaluates the portfolio's top configs (charged, as in E4's tpe_warm).

Every method is stateless between steps: it rebuilds what it needs from the Observation's history. Every method
reads configs as value positions in the shown domains, never their labels, and draws random choices over a list
sorted by those positions, so on an order-preserving anonymised copy (field names hidden, codes kept in order) its
run is identical to its run on the named table. ASHA proposes one lookup per step (it promotes asynchronously,
one job at a time); the others propose up to k.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Mapping, Sequence

import numpy as np

from leaguetst.rl4.env import PARTIAL_KEY, TableObservation
from leaguetst.rl4.interfaces import Config, StepOutput
from leaguetst.rl4.tables import Table

Index = tuple[int, ...]


class _Indexed:
    """An observation as value positions: valid configs, fully evaluated ones (in order) and partial lookups."""

    def __init__(self, obs: TableObservation, cache: dict):
        self.names = list(obs.fields)
        self.domains = [list(obs.fields[n]) for n in self.names]
        self.sizes = [len(d) for d in self.domains]
        self._lookup = [{_key(v): i for i, v in enumerate(d)} for d in self.domains]
        if cache.get("configs") is not obs.configs:
            cache["configs"] = obs.configs
            cache["index"] = [self.index(c) for c in obs.configs]
        self.configs: list[Index] = cache["index"]
        self.valid = set(self.configs)
        self.full: dict[Index, float] = {}
        self.partial: list[tuple[Index, int, float]] = []
        for config, value, _ in obs.history:
            t = self.index(config)
            if PARTIAL_KEY in config:
                self.partial.append((t, int(config[PARTIAL_KEY]), float(value)))
            else:
                self.full[t] = float(value)
        self.touched = set(self.full) | {t for t, _, _ in self.partial}

    def index(self, config: Mapping[str, Any]) -> Index | None:
        try:
            return tuple(lookup[_key(config[n])] for n, lookup in zip(self.names, self._lookup))
        except KeyError:
            return None

    def config(self, t: Index, partial: int | None = None) -> dict[str, Any]:
        out = {n: d[i] for n, d, i in zip(self.names, self.domains, t)}
        if partial is not None:
            out[PARTIAL_KEY] = int(partial)
        return out

    def unseen(self, exclude: set[Index] = frozenset()) -> list[Index]:
        return [c for c in self.configs if c not in self.full and c not in exclude]

    def nearest_unseen(self, target: Sequence[int], rng: np.random.Generator, exclude: set[Index]) -> Index | None:
        """The unseen valid config closest to ``target`` in fields changed, ties at random (replay.nearest_unseen)."""
        best, best_distance = [], None
        for c in self.configs:
            if c in self.full or c in exclude:
                continue
            distance = sum(a != b for a, b in zip(c, target))
            if best_distance is None or distance < best_distance:
                best, best_distance = [c], distance
            elif distance == best_distance:
                best.append(c)
        return best[int(rng.integers(len(best)))] if best else None


def _key(value: Any) -> tuple[str, Any]:
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return ("num", float(value))
    return (type(value).__name__, value)


class _Base:
    name = "base"

    def __init__(self):
        self._cache: dict = {}

    def indexed(self, obs: TableObservation) -> _Indexed:
        return _Indexed(obs, self._cache)


class RandomSearch(_Base):
    name = "random"

    def step(self, obs: TableObservation, k: int, rng_seed: int) -> StepOutput:
        ix = self.indexed(obs)
        rng = np.random.default_rng(rng_seed)
        unseen = ix.unseen()
        picks = rng.choice(len(unseen), size=min(k, len(unseen)), replace=False) if unseen else []
        return StepOutput([ix.config(unseen[int(i)]) for i in picks])


class Portfolio(_Base):
    """A fixed list of configs (in the observation's labels) evaluated in order, then random search."""

    def __init__(self, order: Sequence[Config], name: str = "portfolio"):
        super().__init__()
        self.order, self.name = list(order), name

    def step(self, obs: TableObservation, k: int, rng_seed: int) -> StepOutput:
        ix = self.indexed(obs)
        chosen: list[Index] = []
        for config in self.order:
            t = ix.index(config)
            if t is not None and t in ix.valid and t not in ix.full and t not in chosen:
                chosen.append(t)
            if len(chosen) == k:
                break
        rng = np.random.default_rng(rng_seed)
        rest = ix.unseen(set(chosen))
        if len(chosen) < k and rest:
            chosen += [rest[int(i)] for i in rng.choice(len(rest), size=min(k - len(chosen), len(rest)), replace=False)]
        return StepOutput([ix.config(t) for t in chosen])


class RegularizedEvolution(_Base):
    """Aging evolution (Real et al., 2019) with one-field mutations, as replay.regularized_evolution."""

    name = "re"

    def __init__(self, population: int = 20, sample: int = 5, tries: int = 200):
        super().__init__()
        self.population, self.sample, self.tries = population, sample, tries

    def step(self, obs: TableObservation, k: int, rng_seed: int) -> StepOutput:
        ix = self.indexed(obs)
        rng = np.random.default_rng(rng_seed)
        evaluated = list(ix.full.items())
        chosen: list[Index] = []
        for _ in range(k):
            if len(evaluated) + len(chosen) < self.population:
                rest = ix.unseen(set(chosen))
                if not rest:
                    break
                chosen.append(rest[int(rng.integers(len(rest)))])
                continue
            pool = evaluated[-self.population:]
            picks = rng.choice(len(pool), size=min(self.sample, len(pool)), replace=False)
            parent = min((pool[int(i)] for i in picks), key=lambda item: item[1])[0]
            child = self._mutate(parent, ix, rng, set(chosen))
            if child is None:
                break
            chosen.append(child)
        return StepOutput([ix.config(t) for t in chosen])

    def _mutate(self, parent: Index, ix: _Indexed, rng: np.random.Generator, exclude: set[Index]) -> Index | None:
        for _ in range(self.tries):
            f = int(rng.integers(len(parent)))
            options = [v for v in range(ix.sizes[f]) if v != parent[f]]
            if not options:
                continue
            child = parent[:f] + (options[int(rng.integers(len(options)))],) + parent[f + 1:]
            if child in ix.valid and child not in ix.full and child not in exclude:
                return child
        return ix.nearest_unseen(parent, rng, exclude)


class OptunaTPE(_Base):
    """Optuna's multivariate TPE over value positions (params named p0, p1, ...), refitted from the history each
    step; ``warm_start`` configs (in the observation's labels) are evaluated first."""

    def __init__(self, n_startup: int = 10, warm_start: Sequence[Config] = (), name: str = "tpe"):
        super().__init__()
        self.n_startup, self.warm_start, self.name = n_startup, list(warm_start), name

    def step(self, obs: TableObservation, k: int, rng_seed: int) -> StepOutput:
        import optuna

        ix = self.indexed(obs)
        rng = np.random.default_rng(rng_seed)
        chosen: list[Index] = []
        for config in self.warm_start:
            t = ix.index(config)
            if t is not None and t in ix.valid and t not in ix.full and t not in chosen:
                chosen.append(t)
            if len(chosen) == k:
                return StepOutput([ix.config(t) for t in chosen])
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        dists = {f"p{i}": optuna.distributions.CategoricalDistribution(list(range(m))) for i, m in enumerate(ix.sizes)}
        values = list(ix.full.values())
        use_log = all(v > 0 for v in values)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sampler = optuna.samplers.TPESampler(seed=int(rng_seed) % (2**31), n_startup_trials=self.n_startup,
                                                 multivariate=True)
            study = optuna.create_study(direction="minimize", sampler=sampler)
            for t, v in ix.full.items():
                study.add_trial(optuna.trial.create_trial(params={f"p{i}": x for i, x in enumerate(t)},
                                                          distributions=dists, value=math.log(v) if use_log else v))
            while len(chosen) < k:
                trial = study.ask(dists)
                t = tuple(int(trial.params[f"p{i}"]) for i in range(len(ix.sizes)))
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
                if t not in ix.valid or t in ix.full or t in chosen:
                    t = ix.nearest_unseen(t, rng, set(chosen))
                    if t is None:
                        break
                chosen.append(t)
        return StepOutput([ix.config(t) for t in chosen])


class CategoricalTPE(_Base):
    """TPE with one smoothed categorical density per field: split the history at the ``gamma`` quantile, draw
    ``candidates`` unseen configs from the good density, propose the best l/g ratio (numpy, fast)."""

    name = "tpe_cat"

    def __init__(self, gamma: float = 0.25, startup: int = 10, candidates: int = 24, prior: float = 1.0):
        super().__init__()
        self.gamma, self.startup, self.candidates, self.prior = gamma, startup, candidates, prior

    def step(self, obs: TableObservation, k: int, rng_seed: int) -> StepOutput:
        ix = self.indexed(obs)
        rng = np.random.default_rng(rng_seed)
        unseen = ix.unseen()
        if not unseen:
            return StepOutput([])
        if len(ix.full) < self.startup:
            picks = rng.choice(len(unseen), size=min(k, len(unseen)), replace=False)
            return StepOutput([ix.config(unseen[int(i)]) for i in picks])
        ordered = sorted(ix.full, key=ix.full.get)
        cut = max(1, math.ceil(self.gamma * len(ordered)))
        arr = np.array(unseen)

        def log_density(rows: list[Index]) -> list[np.ndarray]:
            data = np.array(rows)
            out = []
            for f, m in enumerate(ix.sizes):
                counts = np.bincount(data[:, f], minlength=m) + self.prior
                out.append(np.log(counts / counts.sum()))
            return out

        good, bad = log_density(ordered[:cut]), log_density(ordered[cut:] or ordered[:cut])
        log_l = sum(good[f][arr[:, f]] for f in range(len(ix.sizes)))
        log_g = sum(bad[f][arr[:, f]] for f in range(len(ix.sizes)))
        chosen: list[int] = []
        for _ in range(min(k, len(unseen))):
            free = np.array([i for i in range(len(unseen)) if i not in chosen])
            p = np.exp(log_l[free] - log_l[free].max())
            draw = rng.choice(free, size=min(self.candidates, len(free)), replace=False, p=p / p.sum())
            chosen.append(int(draw[np.argmax(log_l[draw] - log_g[draw])]))
        return StepOutput([ix.config(unseen[i]) for i in chosen])


class ASHA(_Base):
    """Successive halving with asynchronous promotion, one job per step (replay.asha), rebuilt from the history.

    Rungs default to 1, 3, 9 and the full run. A config whose run ended early counts at every rung above the one
    it was charged at, so it is never promoted again (a promotion would cost nothing and change nothing).
    """

    name = "asha"

    def __init__(self, rungs: Sequence[int] | None = None, eta: int = 3):
        super().__init__()
        self.rungs, self.eta = (tuple(rungs) if rungs else None), eta

    def step(self, obs: TableObservation, k: int, rng_seed: int) -> StepOutput:
        if not obs.partial_allowed:
            raise ValueError("ASHA needs a table with curves (partial lookups)")
        ix = self.indexed(obs)
        rungs = self.rungs or tuple(sorted({r for r in (1, 3, 9) if r < obs.full_run_epochs} | {obs.full_run_epochs}))
        members: list[dict[Index, float]] = [dict() for _ in rungs]
        level_of = {r: i for i, r in enumerate(rungs)}
        for t, epoch, value in ix.partial:
            if epoch in level_of:
                members[level_of[epoch]][t] = value
        for t, value in ix.full.items():
            start = max([lv for lv in range(len(rungs)) if t in members[lv]], default=-1) + 1
            for lv in range(start, len(rungs)):
                members[lv][t] = value
        for level in reversed(range(len(rungs) - 1)):
            ranked = sorted(members[level], key=members[level].get)[: len(members[level]) // self.eta]
            candidates = [c for c in ranked if c not in members[level + 1]]
            if candidates:
                return StepOutput([ix.config(candidates[0], rungs[level + 1])])
        rng = np.random.default_rng(rng_seed)
        fresh = [c for c in ix.configs if c not in ix.touched]
        if not fresh:
            return StepOutput([])
        return StepOutput([ix.config(fresh[int(rng.integers(len(fresh)))], rungs[0])])


def _rank01(values: np.ndarray) -> np.ndarray:
    order = np.argsort(np.argsort(values, kind="stable"), kind="stable")
    return order / max(len(values) - 1, 1)


def portfolio_from_tables(tables: Sequence[Table], rule: str = "mean_rank", n: int | None = None,
                          guard=None) -> list[dict[str, Any]]:
    """Configs ordered by the training tables (the same named fields as the first table; others are skipped).

    "mean_rank": by mean normalised rank of the true value over the tables that hold the config (0 best), ties
    by how many tables hold it. "greedy": each next config minimises the mean over tables of the best normalised
    rank among those chosen so far, then the rest by mean rank. Never reads a target table: the tables must be
    training-side ones, and with ``guard`` they are checked first (the guard refuses the targets and their copies).
    """
    if not tables:
        raise ValueError("no tables")
    if any(t.provenance.tier == "target" for t in tables):
        raise ValueError("a same-information control is built from training-side tables only")
    if guard is not None:
        guard.check(tables)
    fields = tables[0].space.fields
    same = [t for t in tables if t.space.fields == fields]
    ranks: dict[tuple, dict[int, float]] = {}
    for j, t in enumerate(same):
        r = _rank01(t.true_array())
        for cid, x in zip(t.space.ids, r):
            ranks.setdefault(tuple(t.space.choices[cid][f] for f in fields), {})[j] = float(x)
    keys = sorted(ranks, key=lambda key: (np.mean(list(ranks[key].values())), -len(ranks[key]), repr(key)))
    if rule == "greedy":
        chosen: list[tuple] = []
        best = np.ones(len(same))
        limit = n or len(keys)
        candidates = keys[: min(len(keys), 512)]
        while len(chosen) < limit and len(chosen) < len(candidates):
            scores = []
            for key in candidates:
                if key in chosen:
                    scores.append(np.inf)
                    continue
                row = np.array([ranks[key].get(j, 1.0) for j in range(len(same))])
                scores.append(float(np.minimum(best, row).mean()))
            pick = candidates[int(np.argmin(scores))]
            chosen.append(pick)
            best = np.minimum(best, np.array([ranks[pick].get(j, 1.0) for j in range(len(same))]))
        keys = chosen + [key for key in keys if key not in chosen]
    elif rule != "mean_rank":
        raise ValueError(f"unknown rule {rule}")
    keys = keys[:n] if n else keys
    return [dict(zip(fields, key)) for key in keys]


def warm_tpe(tables: Sequence[Table], n_warm: int = 10, rule: str = "mean_rank", guard=None) -> OptunaTPE:
    """TPE warm-started with the training tables' top ``n_warm`` configs (E4's tpe_warm, A13)."""
    return OptunaTPE(warm_start=portfolio_from_tables(tables, rule, n_warm, guard), name="tpe_warm")


def make_baseline(name: str) -> Any:
    """A cold classical comparator by name: random, tpe, tpe_cat, re or asha."""
    factories = {"random": RandomSearch, "tpe": OptunaTPE, "tpe_cat": CategoricalTPE, "re": RegularizedEvolution,
                 "asha": ASHA}
    if name not in factories:
        raise ValueError(f"unknown baseline {name}")
    return factories[name]()
