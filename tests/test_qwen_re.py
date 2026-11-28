"""K4 fallback (A33): RE with a model as the mutation step, tested without a model."""

from __future__ import annotations

import numpy as np
import pytest

from leaguetst.architect.qwen_re import MutationLog, neighbours, parent_line, regularized_evolution_llm
from leaguetst.search import configs_by_id
from leaguetst.search.replay import MUTABLE_FIELDS, METHODS, Space, Table, run_method


@pytest.fixture(scope="module")
def table() -> Table:
    rng = np.random.default_rng(0)
    rows = []
    for cid, config in configs_by_id().items():
        quality = 0.4 + 0.05 * (config.d_model == 16) + 0.02 * config.n_layers + rng.normal(0, 0.01)
        for seed in (1, 2, 3):
            n = int(rng.integers(8, 31))
            curve = list(quality * (1 + np.exp(-np.arange(1, n + 1) / 3)) + rng.normal(0, 0.005, n))
            rows.append({"config_id": cid, "seed": seed, "val_curve": curve, "train_curve": [v * 0.8 for v in curve],
                         "best_val_mse": min(curve), "epochs_run": n, "model_config": config.to_dict()})
    return Table(rows)


def test_declining_mutator_reproduces_re_exactly(table):
    space = Space(table.ids)
    log = MutationLog()
    a = run_method(regularized_evolution_llm(lambda parent, population, seen: None, log), table, space, 1500, seed=3)
    b = run_method(METHODS["re"](), table, space, 1500, seed=3)
    assert a.trace == b.trace and a.charges == b.charges
    assert log.model_children == 0 and log.fallbacks == log.calls > 0


def test_neighbours_differ_in_one_field_and_are_unseen(table):
    space = Space(table.ids)
    parent = space.ids[0]
    seen = {parent}
    options = neighbours(parent, space, seen)
    assert options and parent not in options
    for child in options:
        diff = sum(space.choices[child][f] != space.choices[parent][f] for f in MUTABLE_FIELDS)
        assert diff == 1
    assert not set(neighbours(parent, space, seen | set(options)))


def test_model_children_are_used_and_counted(table):
    space = Space(table.ids)
    log = MutationLog()

    def first_neighbour(parent, population, seen):
        options = neighbours(parent, space, seen)
        return options[0] if options else None

    oracle = run_method(regularized_evolution_llm(first_neighbour, log), table, space, 1500, seed=3)
    assert log.model_children > 0 and log.model_children + log.fallbacks == log.calls
    full = [c[0] for c in oracle.charges if c[3] == "full"]
    assert len(full) == len(set(full)) == len(oracle.charged)
    assert "exactly one field" in parent_line(space.ids[0], space)


def test_a_seen_child_is_not_used_and_counts_as_fallback(table):
    space = Space(table.ids)
    log = MutationLog()
    a = run_method(regularized_evolution_llm(lambda parent, population, seen: parent, log), table, space, 1500, seed=3)
    b = run_method(METHODS["re"](), table, space, 1500, seed=3)
    assert a.trace == b.trace and log.fallbacks == log.calls and log.model_children == 0
