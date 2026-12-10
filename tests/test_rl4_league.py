"""The league arm: registered group composition, rivals inside the reward, and no uncharged value in the reward."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
from rl4_fixtures import fixture_guard, fresh_copy, heldout_like, surrogate

from leaguetst.rl4 import guard as G
from leaguetst.rl4 import rewards as R
from leaguetst.rl4.league import LEAGUE_V4, League, LeagueSpec, play_group
from leaguetst.rl4.objective import MAIN_V4, MAIN_V4_LEAGUE, MAIN_V4_UNIFORM
from leaguetst.rl4.toy import ToyPolicy

SPEC = replace(MAIN_V4.reward, group_size=4, pick_budgets=(2.0, 4.0))


@pytest.fixture(scope="module")
def guard():
    return G.HeldOutGuard.default(G.ProvenanceAllowlist())


def _league(spec: LeagueSpec = LEAGUE_V4) -> League:
    league = League(spec)
    league.add_checkpoint("ckpt-0", ToyPolicy((4, 4, 4, 4)))
    return league


def test_pool_composition_and_checkpoint_eviction():
    league = League(LEAGUE_V4)
    assert sorted(league.members) == ["random", "re", "tpe"]
    with pytest.raises(ValueError):
        league.draw(np.random.default_rng(0))
    for u in range(0, 120, 10):
        league.maybe_snapshot(u, lambda: ToyPolicy((4, 4, 4, 4)))
    assert league.maybe_snapshot(15, lambda: ToyPolicy((4, 4, 4, 4))) is None
    assert league.checkpoints() == [f"ckpt-{u}" for u in range(40, 120, 10)]
    names = league.draw(np.random.default_rng(1))
    assert len(names) == 4 == len(set(names)) and set(names) <= set(league.members)
    assert [league.kinds[n] for n in names] == ["checkpoint"] * 3 + ["baseline"]


def test_a_league_group_has_the_registered_composition(guard):
    league = _league()
    played = play_group(ToyPolicy((4, 4, 4, 4), w=1.0), surrogate(81), 5, SPEC, 2, 7, guard, league)
    assert len(played.group.own) == SPEC.group_size and len(played.own) == SPEC.group_size
    assert len(played.group.rivals) == LEAGUE_V4.rivals_per_group == len(played.rival_names) == len(played.rival_episodes)
    assert [league.kinds[n] for n in played.rival_names] == ["checkpoint"] * 3 + ["baseline"]
    assert played.epochs["rivals"] > 0
    budget = surrogate(81).budget_epochs(SPEC.search_budget)
    assert all(e.spent <= budget for e in played.own_episodes + played.rival_episodes)
    assert all(e.search_seed == 5 for e in played.own_episodes + played.rival_episodes)
    plain = play_group(ToyPolicy((4, 4, 4, 4), w=1.0), surrogate(81), 5, SPEC, 2, 7, guard)
    assert plain.group.rivals == [] and plain.epochs["rivals"] == 0


def test_the_league_reward_reads_only_charged_configs(guard):
    league = _league()
    played = play_group(ToyPolicy((4, 4, 4, 4), w=1.0), surrogate(82), 6, SPEC, 2, 8, guard, league)
    for score, episode in zip(played.group.own, played.own_episodes):
        assert score.truth_reads <= {c for c, *_ in episode.charges}
    scorer = R.Scorer(played.own_episodes[0].table, SPEC.score)
    for value, episode in zip(played.group.rivals, played.rival_episodes):
        rescored = R.score_search(episode, SPEC, scorer)
        assert rescored.terminal == value and rescored.truth_reads <= {c for c, *_ in episode.charges}


def test_rivals_sit_inside_the_reward_and_change_spacing_not_order(guard):
    league = _league()
    played = play_group(ToyPolicy((4, 4, 4, 4), w=1.0), surrogate(83), 7, SPEC, 2, 9, guard, league)
    with_rivals = R.search_advantages(played.group, SPEC)
    without = R.search_advantages(replace(played.group, rivals=[]), SPEC)
    own = np.array([s.terminal for s in played.group.own])
    if len(set(own)) == len(own):
        assert np.argsort(with_rivals).tolist() == np.argsort(without).tolist()
    synthetic = R.Group("t", [R.SearchScore(x, [0.0], [0.0], [frozenset()]) for x in (0.1, 0.2, 0.3, 0.4)], [0.25, 0.35])
    assert not np.allclose(R.search_advantages(synthetic, SPEC), R.search_advantages(replace(synthetic, rivals=[]), SPEC))


def test_strength_draws_favour_strong_members_and_uniform_does_not():
    spec = replace(LEAGUE_V4, snapshot_rivals=0, classical_rivals=1)
    counts = {}
    for mode in ("strength", "uniform"):
        league = _league(replace(spec, rival_mode=mode))
        league.record("tpe", 0.9, [0.1, 0.2])
        league.record("random", 0.0, [0.1, 0.2])
        league.record("re", 0.0, [0.1, 0.2])
        league.record("ckpt-0", 0.0, [0.1, 0.2])
        rng = np.random.default_rng(0)
        counts[mode] = Counter(league.draw(rng)[0] for _ in range(2000))
    # strength over the 4 members' means: tpe beats or ties all 4 (1.0), the others tie 3 of 4 (0.75); squared,
    # then drawn among the 3 baselines.
    assert counts["strength"]["tpe"] / 2000 == pytest.approx(1 / (1 + 2 * 0.75**2), abs=0.03)
    assert counts["uniform"]["tpe"] / 2000 == pytest.approx(1 / 3, abs=0.03)


def test_the_same_guard_refuses_a_held_out_table_in_league_mode(guard):
    with pytest.raises(G.HeldOutTableError):
        play_group(ToyPolicy((6,)), heldout_like(), 1, SPEC, 1, 1, guard, _league())
    with pytest.raises(G.HeldOutTableError):
        play_group(ToyPolicy((6,)), fresh_copy(heldout_like()), 1, SPEC, 1, 1, fixture_guard(), None)


def test_the_arms_differ_only_in_the_league():
    assert MAIN_V4_LEAGUE.league.rival_mode == "strength" and MAIN_V4_UNIFORM.league.rival_mode == "uniform"
    assert MAIN_V4.league is None and MAIN_V4_LEAGUE.reward == MAIN_V4.reward and MAIN_V4_LEAGUE.algo == MAIN_V4.algo
