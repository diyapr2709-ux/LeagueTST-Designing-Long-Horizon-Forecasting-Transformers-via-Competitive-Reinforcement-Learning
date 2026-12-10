"""Rewards, variance filtering, league2-style pooled ranks and step credit that never dominates (verifier check 1)."""

from __future__ import annotations

import math
from dataclasses import fields, replace

import numpy as np
import pytest
from rl4_fixtures import make_table, surrogate

from leaguetst.architect import league2
from leaguetst.rl4 import rewards as R
from leaguetst.rl4 import tables as T
from leaguetst.rl4.env import Episode, run_search
from leaguetst.rl4.objective import MAIN_V4
from leaguetst.rl4.toy import ToyPolicy
from leaguetst.search.replay import drawn_seed

SPEC = replace(MAIN_V4.reward, group_size=2, pick_budgets=(2.0, 4.0))


def _score(terminal: float, steps=(0.0,), anchors=None) -> R.SearchScore:
    anchors = anchors if anchors is not None else [frozenset()] * len(steps)
    return R.SearchScore(terminal, list(steps), list(steps), list(anchors))


def test_scores_by_hand():
    table = make_table(T.Space.product({"a": [0, 1, 2, 3, 4]}), {f"[{i}]": [float(i + 1)] for i in range(5)})
    assert R.Scorer(table, "percentile").score(2.0) == pytest.approx(0.75)
    assert R.Scorer(table, "tail").score(2.0) == pytest.approx(math.log(5 / 2) / math.log(5))
    assert R.Scorer(table, "regret").score(2.0) == pytest.approx(-1.0)
    assert R.Scorer(table, "percentile").mean == pytest.approx(0.5)
    assert R.Scorer(table, "regret", clip=0.5).score(5.0) == pytest.approx(-0.5)


def test_truth_uses_unseen_seeds_or_the_observed_draw():
    table = make_table(T.Space.product({"a": [0, 1]}), {"[0]": [1.0, 2.0, 3.0], "[1]": [5.0, 5.0, 5.0]})
    shown = drawn_seed([0, 1, 2], 9, "[0]")
    others = [v for i, v in enumerate([1.0, 2.0, 3.0]) if i != shown]
    assert R.Truth(table, 9).value("[0]") == pytest.approx(np.mean(others))
    assert R.Truth(table, 9, denoise=False).value("[0]") == pytest.approx([1.0, 2.0, 3.0][shown])
    assert surrogate(2).latent[surrogate(2).space.ids[0]] == R.Truth(surrogate(2), 1).value(surrogate(2).space.ids[0])


def test_step_rewards_telescope_and_terminal_averages_the_picks():
    table = surrogate(21)
    episode = Episode(table, 4.0, 3)
    run_search(ToyPolicy((4, 4, 4, 4), w=1.0), episode, 2, 1)
    scorer = R.Scorer(table, "tail")
    score = R.score_search(episode, SPEC, scorer)
    truth = R.Truth(table, 3)
    final = scorer.score(truth.value(episode.incumbent()))
    assert sum(score.steps) == pytest.approx(final - scorer.mean)
    expected = np.mean([scorer.score(truth.value(episode.pick(b))) if episode.pick(b) else scorer.mean for b in (2.0, 4.0)])
    assert score.terminal == pytest.approx(expected)
    charged = {c for c, *_ in episode.charges}
    assert score.truth_reads <= charged


def test_pooled_rank_scores_match_league2():
    own, rivals = [0.3, 0.1, 0.5, 0.3], [0.4, 0.2]
    assert R.pooled_rank_scores([1, 2, 3], [2.5]).tolist() == pytest.approx([0.0, 1 / 3, 1.0])
    assert R.pooled_rank_scores(own, rivals).tolist() == pytest.approx(league2.pooled_rank_scores(own, rivals).tolist())
    group = R.Group("t", [_score(x) for x in own], rivals)
    spec = replace(SPEC, group_size=4, return_transform="group_rank")
    assert R.search_advantages(group, spec).tolist() == pytest.approx(league2.group_advantages(own, rivals)["advantages"].tolist())
    plain = R.search_advantages(R.Group("t", group.own), spec)
    assert not np.allclose(plain, R.search_advantages(group, spec))
    raw = replace(spec, return_transform="none")
    assert R.search_advantages(group, raw).tolist() == pytest.approx((np.array(own) - np.mean(own + rivals)).tolist())


def test_variance_filtering_and_pairs():
    spec = replace(SPEC, keep_fraction=0.75, step_credit="none")
    groups = [R.Group(f"g{i}", [_score(0.5 - sd), _score(0.5 + sd)]) for i, sd in enumerate((0.0, 0.1, 0.2, 0.3))]
    assert R.batch_advantages(groups, spec).kept == [False, True, True, True]
    assert R.batch_advantages(groups, replace(spec, keep_fraction=0.5)).kept == [False, False, True, True]
    paired = [replace(g, pair="p") if i in (0, 3) else g for i, g in enumerate(groups)]
    kept = R.batch_advantages(paired, replace(spec, keep_fraction=0.5)).kept
    assert kept[0] == kept[3]
    with pytest.raises(ValueError):
        R.batch_advantages([R.Group("x", [_score(0.1)] * 3)], spec)


def test_similarity_groups_and_anchor_hit_rate():
    e, a, ab, ac = frozenset(), frozenset("a"), frozenset("ab"), frozenset("ac")
    g = R.Group("t", [_score(0.2, [0.1, 0.2, 0.3], [e, a, ab]), _score(0.6, [0.4, 0.0, 0.1], [e, a, ac])])
    clusters = R.step_groups(g, 0.9)
    assert sorted(map(sorted, clusters)) == [[(0, 0), (1, 0)], [(0, 1), (1, 1)], [(0, 2)], [(1, 2)]]
    assert sorted(map(sorted, R.step_groups(g, 0.3))) == [[(0, 0), (1, 0)], [(0, 1), (1, 1)], [(0, 2), (1, 2)]]
    diag = R.batch_advantages([g], replace(SPEC, keep_fraction=1.0)).diagnostics
    assert diag["anchor_hit_rate"] == pytest.approx(4 / 6) and diag["anchor_hit_rate_later"] == pytest.approx(2 / 4)


def test_step_credit_can_never_dominate_the_search_advantage():
    """Fails if any step credit's SD, overall or at any step index, exceeds max_step_ratio (< 1) times the search
    advantage's SD, however large the step rewards are."""
    rng = np.random.default_rng(0)
    spec = replace(MAIN_V4.reward, group_size=8)
    for trial in range(40):
        groups = []
        for g in range(6):
            own = []
            for i in range(8):
                n = int(rng.integers(1, 6))
                steps = (rng.normal(size=n) * 10 ** rng.uniform(-2, 3)).tolist()
                anchors = [frozenset() if t == 0 else frozenset({f"c{rng.integers(3)}", f"c{t}"}) for t in range(n)]
                own.append(R.SearchScore(float(rng.normal() * 10 ** rng.uniform(-4, 0)), steps, steps, anchors))
            groups.append(R.Group(f"g{g}", own))
        out = R.batch_advantages(groups, spec)
        d = out.diagnostics
        assert d["ratio_final"] <= spec.max_step_ratio + 1e-9 and d["ratio_final_first"] <= spec.max_step_ratio + 1e-9
        search = {gi: R.search_advantages(g, spec) for gi, g in enumerate(groups) if out.kept[gi]}
        sd_a = np.concatenate(list(search.values())).std()
        credit = np.concatenate([np.array(adv) - search[gi][i] for gi in search for i, adv in enumerate(out.advantages[gi])])
        assert credit.std() <= spec.max_step_ratio * sd_a + 1e-9
        assert np.abs(credit).max() <= spec.step_cap * sd_a + 1e-9
    with pytest.raises(ValueError):
        replace(spec, max_step_ratio=1.0)


def test_main_v4_credit_balance_on_surrogate_searches():
    """The verifier's credit check (check_credit.py) at small scale: 8 searches of a mildly evidence-following
    policy per table; the step credit's SD stays at most half the search advantage's, at step 1 too."""
    spec = replace(MAIN_V4.reward, group_size=8, pick_budgets=(3.0, 6.0))
    policy = ToyPolicy((4, 4, 4, 4), w=1.0)
    groups = []
    for t in range(6):
        table = surrogate(300 + t)
        scorer = R.Scorer(table, spec.score)
        own = []
        for i in range(8):
            episode = Episode(table, spec.search_budget, 77 + t)
            run_search(policy, episode, 4, 1000 * t + i)
            own.append(R.score_search(episode, spec, scorer))
        groups.append(R.Group(table.table_id, own))
    d = R.batch_advantages(groups, spec).diagnostics
    assert d["ratio_final"] <= 0.5 + 1e-9 and d["ratio_final_first"] <= 0.5 + 1e-9
    assert d["ratio_weighted"] == pytest.approx(spec.step_weight, rel=1e-6)


def test_shuffled_rewards_keep_the_multisets_and_anchors():
    groups = [R.Group("a", [_score(0.1, [1.0, 2.0], [frozenset(), frozenset("x")]), _score(0.2, [3.0])], [0.9]),
              R.Group("b", [_score(0.3, [4.0]), _score(0.4, [5.0, 6.0], [frozenset(), frozenset("y")])], [0.8])]
    out = R.shuffle_rewards(groups, 3)
    terminals = sorted([s.terminal for g in out for s in g.own] + [r for g in out for r in g.rivals])
    assert terminals == sorted([0.1, 0.2, 0.3, 0.4, 0.9, 0.8])
    assert sorted(x for g in out for s in g.own for x in s.steps) == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert [[s.anchors for s in g.own] for g in out] == [[s.anchors for s in g.own] for g in groups]


def test_immediate_mode_is_e4b_rank_per_step():
    spec = replace(SPEC, immediate=True, group_size=3, step_credit="none")
    g = R.Group("t", [R.SearchScore(0.0, [0, 0], [0.1, 0.9], [frozenset()] * 2),
                      R.SearchScore(0.0, [0, 0], [0.5, 0.2], [frozenset()] * 2),
                      R.SearchScore(0.0, [0], [0.9], [frozenset()])])
    out = R.batch_advantages([g], spec).advantages[0]
    step0 = (np.array([0.0, 0.5, 1.0]) - 0.5) * math.sqrt(12)
    assert [out[0][0], out[1][0], out[2][0]] == pytest.approx(step0.tolist())
    assert [out[0][1], out[1][1]] == pytest.approx([math.sqrt(12) / 2, -math.sqrt(12) / 2])


def _searches(spec: R.RewardSpec):
    policy = ToyPolicy((4, 4, 4, 4), w=1.0)
    prior = T.SurrogatePrior(seeds=(3, 3), epochs=(10, 30))
    out = []
    for t in range(4):
        table = T.surrogate_table(T.Space.product({"a": [0, 1, 2, 3], "b": [0, 1, 2, 3], "c": [0, 1], "d": [0, 1]}),
                                  700 + t, f"s{t}", prior)
        out.append([(table, i) for i in range(4)])
    return out, policy


def test_every_reward_switch_is_live():
    base = replace(MAIN_V4.reward, group_size=4, pick_budgets=(2.0, 4.0), keep_fraction=1.0)
    plan, policy = _searches(base)
    episodes = []
    for g, items in enumerate(plan):
        row = []
        for table, i in items:
            episode = Episode(table, 4.0, 5 + g)
            run_search(policy, episode, 2, 100 * g + i)
            row.append(episode)
        episodes.append(row)

    def outcome(spec: R.RewardSpec):
        groups = []
        for row in episodes:
            groups.append(R.Group(row[0].table.table_id, [R.score_search(e, spec) for e in row]))
        out = R.batch_advantages(groups, spec)
        return [s.terminal for g in groups for s in g.own], out.advantages, out.kept

    alternatives = {"score": "percentile", "pick_budgets": (1.0, 4.0), "return_transform": "none", "baseline": "median",
                    "min_return_sd": 0.5, "keep_fraction": 0.5, "step_credit": "none", "similarity": 0.05,
                    "step_weight": 0.1, "step_cap": 0.01, "max_step_ratio": 0.05, "denoise": False, "immediate": True}
    reference = outcome(base)
    for f in fields(R.RewardSpec):
        if f.name in ("group_size", "regret_clip"):
            continue
        assert outcome(replace(base, **{f.name: alternatives[f.name]})) != reference, f.name
    with pytest.raises(ValueError):
        outcome(replace(base, group_size=8))
    regret = replace(base, score="regret")
    assert outcome(replace(regret, regret_clip=0.01)) != outcome(regret)
