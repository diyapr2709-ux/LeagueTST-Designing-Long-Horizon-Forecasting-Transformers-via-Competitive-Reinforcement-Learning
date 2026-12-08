"""Classical comparators and the same-information controls through the same Episode (replay.Oracle)."""

from __future__ import annotations

import inspect

import numpy as np
import pytest
from rl4_fixtures import fixture_guard, heldout_like, make_table, surrogate

from leaguetst.rl4 import baselines as B
from leaguetst.rl4 import tables as T
from leaguetst.rl4.env import PARTIAL_KEY, Episode, run_search
from leaguetst.rl4.interfaces import SearchPolicy


@pytest.mark.parametrize("name", ["random", "tpe", "tpe_cat", "re", "asha"])
def test_every_baseline_is_a_search_policy_and_respects_the_budget(name):
    policy = B.make_baseline(name)
    assert isinstance(policy.name, str)
    assert list(inspect.signature(policy.step).parameters) == list(inspect.signature(SearchPolicy.step).parameters)[1:]
    table = surrogate(31)
    episode = Episode(table, 6.0, 4)
    trajectory = run_search(policy, episode, 1 if name == "asha" else 2, 9)
    assert episode.spent <= episode.budget and trajectory.steps
    assert all(s != "invalid" for r in episode.records for s in r.statuses)
    assert episode.pick(6.0) is not None


def test_asha_charges_rungs_incrementally():
    table = surrogate(32)
    episode = Episode(table, 20.0, 2)
    run_search(B.ASHA(), episode, 1, 3)
    kinds = [kind for _, _, _, kind, _ in episode.charges]
    assert "partial" in kinds
    rungs = {epoch for *_, epoch in episode.charges}
    assert rungs <= {1, 3, 9, 30}
    per_config: dict[str, int] = {}
    for cid, _, epochs, _, _ in episode.charges:
        per_config[cid] = per_config.get(cid, 0) + epochs
    assert all(per_config[c] <= max(o.epochs_run for o in table.obs[c].values()) for c in per_config)
    promoted = [c for c in per_config if sum(1 for x in episode.charges if x[0] == c) > 1]
    assert promoted


def test_regularized_evolution_mutates_one_field_after_its_population():
    table = surrogate(33)
    episode = Episode(table, 1000.0, 1)
    run_search(B.RegularizedEvolution(population=5, sample=2), episode, 1, 5)
    charged = [c for c, *_ in episode.charges][:40]
    distances = [min(sum(table.space.choices[c][f] != table.space.choices[o][f] for f in table.space.fields)
                     for o in charged[:i]) for i, c in enumerate(charged) if i >= 5]
    assert np.mean(np.array(distances) == 1) > 0.8


def test_warm_start_and_portfolio_evaluate_their_list_first():
    tables = [surrogate(40 + i) for i in range(3)]
    order = B.portfolio_from_tables(tables, n=5)
    assert len(order) == 5
    episode = Episode(surrogate(50), 30.0, 1)
    run_search(B.Portfolio(order), episode, 1, 2)
    assert [episode.table.space.choices[c] for c, *_ in episode.charges[:5]] == order
    warm = B.warm_tpe(tables, n_warm=3)
    episode = Episode(surrogate(51), 30.0, 1)
    run_search(warm, episode, 1, 2)
    assert [episode.table.space.choices[c] for c, *_ in episode.charges[:3]] == order[:3]


def test_portfolio_rules_by_hand():
    space = T.Space.product({"a": [0, 1, 2]})
    t1 = make_table(space, {"[0]": [1.0], "[1]": [2.0], "[2]": [3.0]}, table_id="t1")
    t2 = make_table(space, {"[0]": [3.0], "[1]": [2.0], "[2]": [1.0]}, table_id="t2")
    t3 = make_table(space, {"[0]": [1.0], "[1]": [2.5], "[2]": [3.0]}, table_id="t3")
    assert B.portfolio_from_tables([t1, t2, t3]) == [{"a": 0}, {"a": 1}, {"a": 2}]
    assert B.portfolio_from_tables([t1, t2, t3], rule="greedy")[:2] == [{"a": 0}, {"a": 2}]


def test_same_information_controls_never_read_a_target():
    with pytest.raises(ValueError):
        B.portfolio_from_tables([heldout_like()])
    with pytest.raises(Exception):
        B.warm_tpe([T.surrogate_table(T.patchtst_space(), 3, "s", T.SurrogatePrior(curves=False)), heldout_like()],
                   guard=fixture_guard())


def test_tpe_learns_from_charged_lookups_only():
    table = surrogate(34)
    episode = Episode(table, 1000.0, 3)
    policy = B.OptunaTPE(n_startup=3)
    for _ in range(6):
        obs = episode.observation()
        out = policy.step(obs, 1, len(obs.history))
        assert all(PARTIAL_KEY not in c for c in out.proposals)
        episode.step(out.proposals)
    assert len(episode.observation().history) == 6
