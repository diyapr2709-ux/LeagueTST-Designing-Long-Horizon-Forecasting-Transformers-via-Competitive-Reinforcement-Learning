"""Episodes charge exactly as replay.Oracle does, and nothing uncharged reaches a policy (verifier check 2)."""

from __future__ import annotations

import numpy as np
import pytest
from rl4_fixtures import make_table, surrogate

from leaguetst.rl4 import tables as T
from leaguetst.rl4.anonymize import anonymised_view
from leaguetst.rl4.baselines import make_baseline
from leaguetst.rl4.env import PARTIAL_KEY, Episode, TableObservation, run_search
from leaguetst.rl4.interfaces import Observation, StepOutput
from leaguetst.rl4.toy import ToyPolicy
from leaguetst.search.replay import BudgetExhausted, Oracle


def test_accounting_matches_replay_oracle_lookup_by_lookup():
    table = surrogate(11)
    rng = np.random.default_rng(0)
    oracle = Oracle(table, table.budget_epochs(6.0), 42, table.noise_sd)
    episode = Episode(table, 6.0, 42)
    for _ in range(60):
        cid = table.space.ids[int(rng.integers(len(table.space)))]
        epoch = int(rng.choice([1, 3, 9, 30])) if rng.random() < 0.5 else None
        try:
            expected = oracle.full(cid) if epoch is None else oracle.partial(cid, epoch)
            refused = False
        except BudgetExhausted:
            refused = True
        proposal = dict(table.space.choices[cid])
        if epoch is not None:
            proposal[PARTIAL_KEY] = epoch
        result = episode.step([proposal])
        if refused:
            assert result.statuses == ["over_budget"] and result.values == [None] and episode.done
            break
        assert result.values[0] == pytest.approx(expected)
    assert episode.spent == oracle.spent and episode.charges == oracle.charges and episode.trace == oracle.trace


def test_only_charged_values_are_returned_and_observed():
    table = surrogate(12)
    episode = Episode(table, 2.0, 7)
    ids = list(table.space.ids)
    proposals = [table.space.choices[c] for c in ids[:6]] + [{"a": 9, "b": 0, "c": 0, "d": 0}]
    result = episode.step(proposals)
    charged = [i for i, s in enumerate(result.statuses) if s == "charged"]
    refused = [i for i, s in enumerate(result.statuses) if s in ("over_budget", "not_run", "invalid")]
    assert refused and charged
    assert all(result.values[i] is None for i in refused)
    assert sum(result.epochs) == episode.spent <= episode.budget
    obs = episode.observation()
    assert isinstance(obs, Observation) and isinstance(obs, TableObservation)
    assert [h[0] for h in obs.history] == [proposals[i] for i in charged]
    for name in ("observe", "denoised", "truth", "true_value"):
        assert not hasattr(episode, name)
    assert episode.done
    with pytest.raises(RuntimeError):
        episode.step(proposals[:1])


def test_repeats_and_in_list_duplicates_are_charged_once():
    table = surrogate(13)
    episode = Episode(table, 50.0, 1)
    c = table.space.choices[table.space.ids[0]]
    result = episode.step([c, c])
    assert result.statuses == ["charged", "repeat"] and result.epochs[1] == 0 and result.values[0] == result.values[1]
    again = episode.step([c])
    assert again.statuses == ["repeat"] and again.values == result.values[:1]
    assert episode.spent == result.epochs[0] and episode.spent in table.epochs(table.space.ids[0])


def test_equal_budgets_give_every_method_the_same_epoch_cap():
    table = surrogate(14)
    budget = 8.0
    for policy in [make_baseline(n) for n in ("random", "tpe_cat", "re", "asha")] + [ToyPolicy((4, 4, 4, 4), w=1.0)]:
        episode = Episode(table, budget, 3)
        run_search(policy, episode, 1 if policy.name == "asha" else 2, 5)
        assert episode.budget == table.budget_epochs(budget) == 240
        assert sum(e for _, _, e, _, _ in episode.charges) == episode.spent <= episode.budget
        last = episode.records[-1]
        assert "over_budget" in last.statuses or len(episode.fully_evaluated()) == len(table.space)
        per_config: dict[str, int] = {}
        for cid, seed, epochs, _, _ in episode.charges:
            per_config[cid] = per_config.get(cid, 0) + epochs
        for cid, total in per_config.items():
            assert total <= max(o.epochs_run for o in table.obs[cid].values())


def test_partial_lookups_need_curves_and_tables_without_them_refuse():
    flat = make_table(T.Space.product({"a": [0, 1, 2]}), {"[0]": [1.0], "[1]": [2.0], "[2]": [3.0]})
    episode = Episode(flat, 10.0, 0)
    assert episode.step([{"a": 0, PARTIAL_KEY: 3}]).statuses == ["invalid"]
    assert not episode.observation().partial_allowed


def test_common_first_configuration_is_charged_before_the_policy_acts():
    table = surrogate(15)
    first = table.space.choices[table.space.ids[17]]
    episode = Episode(table, 8.0, 2, first=first)
    obs = episode.observation()
    assert episode.first == table.space.ids[17] and len(obs.history) == 1 and obs.history[0][0] == first
    assert episode.spent == obs.history[0][2] and obs.step_index == 0
    with pytest.raises(ValueError):
        Episode(table, 8.0, 2, first={"a": 7, "b": 0, "c": 0, "d": 0})


def test_feedback_permutation_changes_what_the_policy_sees_only():
    table = surrogate(16)
    plain, probed = Episode(table, 20.0, 4), Episode(table, 20.0, 4, feedback_seed=9)
    proposals = [table.space.choices[c] for c in table.space.ids[:6]]
    plain.step(proposals)
    probed.step(proposals)
    a, b = plain.observation().history, probed.observation().history
    assert sorted(v for _, v, _ in a) == sorted(v for _, v, _ in b)
    assert [v for _, v, _ in a] != [v for _, v, _ in b]
    assert plain.pick(20.0) == probed.pick(20.0) and plain.trace == probed.trace


def test_anonymised_view_round_trips():
    table = surrogate(17)
    view = anonymised_view(table.space, "shuffle", 3)
    episode = Episode(table, 5.0, 1, view)
    obs = episode.observation()
    assert list(obs.fields) == ["x1", "x2", "x3", "x4"] and obs.anonymised
    proposal = obs.configs[5]
    result = episode.step([proposal])
    assert result.statuses == ["charged"]
    assert episode.observation().history[0][0] == proposal
    assert episode.step([{"a": 0, "b": 0, "c": 0, "d": 0}]).statuses == ["invalid"]


def test_run_search_truncates_to_k_and_returns_a_trajectory():
    class Greedy:
        name = "greedy"

        def step(self, obs, k, rng_seed):
            return StepOutput(list(obs.configs[:5]))

    table = surrogate(18)
    trajectory = run_search(Greedy(), Episode(table, 3.0, 1), 2, 0)
    first_obs, first_out = trajectory.steps[0]
    assert len(first_out.proposals) == 5 and trajectory.epochs_charged <= 90
    assert trajectory.table_id == table.table_id and np.isnan(trajectory.terminal_reward)
