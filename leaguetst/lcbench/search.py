"""Regularised evolution and TPE on a sampled LCBench table (A41, "Sets per task").

Both run through leaguetst.search.replay's Oracle and run_method, so seeding and charging are replay's: the
Oracle's seed is the search seed, the method's generator is numpy.random.default_rng(seed + 1_000_003), each
distinct config is charged its 50 epochs once, and the run stops when the next charge would exceed the budget
(100 lookups, 5,000 epochs). The search sees lw's epoch-50 validation cross-entropy with no added noise.

Proposals live in the task's unit cube and are snapped to the nearest eligible config not yet looked up
(leaguetst.lcbench.table.CubeSpace.snap: Euclidean, exact ties to the smaller id).

* RE (replay.regularized_evolution's loop): the initial population is the first 20 of the generator's
  permutation of the eligible ids; then a tournament of 5 drawn without replacement, the best value as parent; the
  child is the parent's cube point with one coordinate (drawn uniformly) redrawn uniformly in [0, 1], snapped; the
  population holds snapped configs and their values, oldest removed.
* TPE (replay.tpe's tell): optuna's TPESampler (multivariate, 10 start-up trials, seed drawn from the run's
  generator first) over one FloatDistribution(0, 1) per coordinate; each asked point is snapped, the asked trial is
  told FAIL, and the snapped config is added as a completed trial with its own cube coordinates and the log of its
  value, so the model learns only from configs that were charged.
"""

from __future__ import annotations

import math
import warnings
from collections import deque
from typing import Callable

import numpy as np

from leaguetst.lcbench.table import CubeSpace, OracleTable
from leaguetst.search.replay import Oracle, run_method

EPOCHS_PER_LOOKUP = 50


def regularized_evolution(population_size: int = 20, sample_size: int = 5) -> Callable:
    def run(oracle: Oracle, space: CubeSpace, rng: np.random.Generator) -> None:
        population: deque[tuple[int, float]] = deque()
        seen: set[int] = set()
        for index in rng.permutation(len(space.ids))[:population_size]:
            cid = space.ids[index]
            population.append((cid, oracle.full(cid)))
            seen.add(cid)
        while True:
            picks = rng.choice(len(population), size=min(sample_size, len(population)), replace=False)
            parent = min((population[i] for i in picks), key=lambda item: item[1])[0]
            point = space.point(parent).copy()
            j = int(rng.integers(len(point)))  # the coordinate first, then its new value (A41's order)
            point[j] = rng.random()
            child = space.snap(point, seen)
            population.append((child, oracle.full(child)))
            seen.add(child)
            population.popleft()

    return run


def tpe(n_startup: int = 10, multivariate: bool = True, max_trials: int = 5_000) -> Callable:
    def run(oracle: Oracle, space: CubeSpace, rng: np.random.Generator) -> None:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        distributions = {name: optuna.distributions.FloatDistribution(0.0, 1.0) for name in space.names}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
            sampler = optuna.samplers.TPESampler(seed=int(rng.integers(2**31)), n_startup_trials=n_startup,
                                                 multivariate=multivariate)
        study = optuna.create_study(direction="minimize", sampler=sampler)
        seen: set[int] = set()

        def evaluate(cid: int) -> None:
            value = oracle.full(cid)
            seen.add(cid)
            study.add_trial(optuna.trial.create_trial(
                params={n: float(x) for n, x in zip(space.names, space.point(cid))}, distributions=distributions,
                value=math.log(value)))

        for _ in range(max_trials):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
                trial = study.ask(distributions)
            cid = space.snap([trial.params[n] for n in space.names], seen)
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            evaluate(cid)

    return run


def method_for(name: str, cfg: dict) -> Callable:
    s = cfg["search"]
    if name == "regularized_evolution":
        re_cfg = s["regularized_evolution"]
        return regularized_evolution(re_cfg["population_size"], re_cfg["sample_size"])
    if name == "tpe":
        t = s["tpe"]
        return tpe(t["n_startup_trials"], t["multivariate"])
    raise ValueError(f"unknown method {name!r}")


def run_search(method: Callable, space: CubeSpace, values: dict[int, float], budget_lookups: int, seed: int) -> list[int]:
    """One search run; returns the distinct looked-up config ids in lookup order."""
    table = OracleTable(space.ids, [values[c] for c in space.ids], EPOCHS_PER_LOOKUP)
    oracle = run_method(method, table, space, budget_lookups * EPOCHS_PER_LOOKUP, seed, noise_sd=0.0)
    looked: list[int] = []
    for cid, *_ in oracle.charges:
        if cid not in looked:
            looked.append(cid)
    return looked
