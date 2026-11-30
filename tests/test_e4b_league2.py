"""E4b version 2 without a model: relabelling, unseen decoding, rivals in the reward, advantages, deployment."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pytest

from leaguetst.architect import league2
from leaguetst.architect.constrained import canonical_text
from leaguetst.search import configs_by_id
from leaguetst.search.replay import MUTABLE_FIELDS, BudgetExhausted, Oracle, Space, Table


@pytest.fixture(scope="module")
def table() -> Table:
    rng = np.random.default_rng(0)
    rows = []
    for cid, config in configs_by_id().items():
        quality = 0.4 + 0.05 * (config.d_model == 16) + 0.02 * config.n_layers + 0.03 * config.instance_norm + rng.normal(0, 0.01)
        for seed in (1, 2, 3):
            n = int(rng.integers(8, 31))
            curve = list(quality * (1 + np.exp(-np.arange(1, n + 1) / 3)) + rng.normal(0, 0.005, n))
            rows.append({"config_id": cid, "seed": seed, "val_curve": curve, "train_curve": [v * 0.8 for v in curve],
                         "best_val_mse": min(curve), "epochs_run": n, "model_config": config.to_dict()})
    return Table(rows)


@pytest.fixture(scope="module")
def space(table) -> Space:
    return Space(table.ids)


def fake_encode(text: str) -> list[int]:
    """A character-level tokenizer: enough to exercise the trie."""
    return [ord(ch) for ch in text]


END = 10_000


def test_feasible_set_is_a_full_product_over_the_free_fields(space):
    groups = league2.architecture_groups(space)
    assert len(groups) == 74 and all(len(m) == 32 for m in groups.values())


def test_relabelling_is_a_structure_preserving_bijection(space):
    mapping = league2.relabelling(space, np.random.default_rng(1))
    assert sorted(mapping) == sorted(mapping.values()) == space.ids
    arch_image = {}
    free_image = {f: {} for f in league2.FREE_FIELDS}
    for cid, image in mapping.items():
        a, b = space.choices[cid], space.choices[image]
        # One architecture goes to one architecture, and each free field's values are permuted consistently.
        assert arch_image.setdefault(space.architecture(cid), space.architecture(image)) == space.architecture(image)
        for f in league2.FREE_FIELDS:
            assert free_image[f].setdefault(a[f], b[f]) == b[f]
    assert len(set(arch_image.values())) == 74
    assert all(sorted(map(str, m.values())) == sorted(map(str, m)) for m in free_image.values())


def test_relabellings_differ_between_draws_and_repeat_for_a_seed(space):
    one = league2.relabelling(space, np.random.default_rng(5))
    assert one == league2.relabelling(space, np.random.default_rng(5))
    assert one != league2.relabelling(space, np.random.default_rng(6))


def test_relabelled_table_moves_observations_and_keeps_their_multiset(table, space):
    mapping = league2.relabelling(space, np.random.default_rng(2))
    moved = league2.relabel_table(table, mapping)
    assert moved.ids == table.ids
    for cid in table.ids[:50]:
        assert moved.obs[cid] is table.obs[mapping[cid]]
        assert moved.true_value(cid) == table.true_value(mapping[cid])
    assert sorted(moved._true.values()) == sorted(table._true.values())
    assert moved.true_value(moved.best_id) == table.best_true
    oracle = Oracle(moved, 300, seed=4)
    cid = table.ids[7]
    assert oracle.full(cid) in {o.best for o in table.obs[mapping[cid]].values()}
    with pytest.raises(ValueError):
        league2.relabel_table(table, {c: c for c in table.ids[:-1]})


def test_relabelling_breaks_a_fixed_preference_on_average(table, space):
    # Across draws, the instance-norm value that wins on the relabelled table is the real loser half the time.
    rng = np.random.default_rng(3)
    flips = 0
    for _ in range(200):
        moved = league2.relabel_table(table, league2.relabelling(space, rng))
        on = np.mean([moved.true_value(c) for c in table.ids if space.choices[c]["instance_norm"]])
        off = np.mean([moved.true_value(c) for c in table.ids if not space.choices[c]["instance_norm"]])
        flips += on < off
    assert 70 < flips < 130


def test_unseen_trie_only_yields_unseen_configs(space):
    cache = league2.TokenCache(fake_encode, space, END)
    seen = set(space.ids[::3])
    trie = league2.UnseenTrie(cache, seen)
    rng = np.random.default_rng(0)
    drawn = Counter()
    for _ in range(300):
        prefix: list[int] = []
        while True:
            options = trie.allowed(prefix)
            token = int(options[rng.integers(len(options))])
            prefix.append(token)
            if token == END:
                break
        cid = trie.config_of(prefix)
        assert cid is not None and cid not in seen
        drawn[cid] += 1
    assert len(drawn) > 100
    assert trie.config_of(list(cache.tokens[space.ids[0]])) is None  # a seen config is not decodable
    assert set(trie.ids) == set(space.ids) - seen


def test_unseen_trie_matches_canonical_texts_and_ends(space):
    cache = league2.TokenCache(fake_encode, space, END)
    trie = league2.UnseenTrie(cache)
    cid = space.ids[11]
    tokens = list(cache.tokens[cid])
    assert tokens[:-1] == fake_encode(canonical_text(space.choices[cid])) and tokens[-1] == END
    assert trie.config_of(tokens + [0, 0]) == cid
    assert trie.allowed(tokens) == [END] and trie.allowed([12345]) == [END]
    with pytest.raises(BudgetExhausted):
        league2.UnseenTrie(cache, space.ids)


def test_strength_and_rival_draws():
    assert list(league2.strength([3.0, 1.0, 2.0])) == [1.0, 1 / 3, 2 / 3]
    history = [(f"c{i}", float(i)) for i in range(20)]
    rng = np.random.default_rng(0)
    counts = Counter()
    for _ in range(2000):
        rivals = league2.draw_rivals(history, 4, "strength", rng)
        assert len(rivals) == len({c for c, _ in rivals}) == 4
        counts.update(c for c, _ in rivals)
    # Strong (high-reward) configs are drawn far more often than weak ones.
    assert counts["c19"] > 3 * counts["c2"]
    assert league2.draw_rivals(history, 4, "none", rng) == []
    assert league2.draw_rivals([], 4, "strength", rng) == []
    assert len(league2.draw_rivals(history[:2], 4, "uniform", rng)) == 2
    with pytest.raises(ValueError):
        league2.draw_rivals(history, 4, "snapshot", rng)


def test_pooled_rank_scores_and_advantages():
    scores = league2.pooled_rank_scores([3.0, 1.0, 2.0], [])
    assert list(scores) == [1.0, 0.0, 0.5]
    adv = league2.rank_advantages(scores)
    assert np.isclose(adv.sum(), 0.0) and np.isclose(adv[0], 0.5 * math.sqrt(12))
    # Rivals enter the reward: beating a strong rival changes the advantages, not only their offset.
    info = league2.group_advantages([3.0, 1.0, 2.0], [2.5, 2.6])
    assert info["rivals_changed"] and not info["zero_variance"]
    assert info["advantages"][0] > info["advantages"][2] > info["advantages"][1]
    # Ties count half; a proposal without reward loses to everything.
    tied = league2.pooled_rank_scores([1.0, 1.0, None], [0.5])
    assert list(tied) == [2.5 / 3, 2.5 / 3, 0.0]
    same = league2.group_advantages([1.0, 1.0], [])
    assert same["zero_variance"] and not same["rivals_changed"]
    # The scale is fixed: shrinking every reward gap does not change the advantages.
    assert np.allclose(league2.group_advantages([3.0, 1.0, 2.0], [])["advantages"],
                       league2.group_advantages([0.003, 0.001, 0.002], [])["advantages"])


def test_score_proposals_charges_each_config_once(table, space):
    oracle = Oracle(table, 10_000, seed=1)
    log = league2.SearchLog()
    a, b = space.ids[3], space.ids[4]
    rewards = league2.score_proposals(oracle, [a, a, b, None], {}, log)
    assert rewards[0] == rewards[1] and rewards[3] is None
    assert log.duplicates == 1 and log.invalid == 1 and log.proposals == 4
    assert [c[0] for c in oracle.charges] == [a, b]
    rewards = league2.score_proposals(oracle, [a], {a: 0.4}, log)
    assert rewards == [None] and log.invalid == 2


def test_deployment_never_wastes_a_proposal_and_stays_in_budget(table, space):
    cache = league2.TokenCache(fake_encode, space, END)
    rng = np.random.default_rng(0)

    def propose(messages, n, seen):
        trie = league2.UnseenTrie(cache, seen)
        assert "Configurations already evaluated" in messages[1]["content"] or not seen
        return [trie.ids[int(rng.integers(len(trie.ids)))] for _ in range(n)]

    oracle = Oracle(table, 1500, seed=2)
    log = league2.run_search(oracle, space, "ILI", 24, propose)
    full = [c[0] for c in oracle.charges if c[3] == "full"]
    assert log.invalid == 0 and len(full) == len(set(full)) == len(oracle.charged)
    assert oracle.spent <= 1500 and sum(c[2] for c in oracle.charges) == oracle.spent
    assert log.proposals >= len(full) + log.duplicates


def test_rivals_add_wins_without_rescaling_the_group_part():
    """league2 and none2 share the scale of the group-against-group part (verifier's note)."""
    own = [3.0, 1.0, 2.0, 0.5]
    alone = league2.group_advantages(own, [])
    weak = league2.group_advantages(own, [-10.0, -11.0])  # every proposal beats both: same advantages as alone
    assert np.allclose(weak["advantages"], alone["advantages"]) and not weak["rivals_changed"]
    assert np.isclose(weak["rivals_corr"], 1.0)
    split = league2.group_advantages(own, [1.5])  # one rival between proposals: spacing changes, order does not
    assert split["rivals_changed"] and split["rivals_corr"] < 1.0
    assert list(np.argsort(split["advantages"])) == list(np.argsort(alone["advantages"]))


def test_the_instance_norm_swap_can_be_fixed(space):
    rng = np.random.default_rng(0)
    for swap in (True, False):
        mapping = league2.relabelling(space, rng, swap_instance_norm=swap)
        for cid, image in list(mapping.items())[:50]:
            assert (space.choices[image]["instance_norm"] != space.choices[cid]["instance_norm"]) == swap


def test_deployments_log_every_group(table, space):
    cache = league2.TokenCache(fake_encode, space, END)
    rng = np.random.default_rng(1)

    def propose(messages, n, seen):
        trie = league2.UnseenTrie(cache, seen)
        return [trie.ids[int(rng.integers(len(trie.ids)))] for _ in range(n)]

    log = league2.run_search(Oracle(table, 900, seed=3), space, "ILI", 24, propose)
    assert len(log.groups) >= log.steps and all(len(g) == 8 for g in log.groups)
