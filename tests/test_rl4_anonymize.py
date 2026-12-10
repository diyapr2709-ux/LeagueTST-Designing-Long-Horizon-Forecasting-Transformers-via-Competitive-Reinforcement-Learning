"""Anonymised views and relabelling; classical baselines are label-blind (the primary family's co-condition)."""

from __future__ import annotations

import numpy as np
import pytest
from rl4_fixtures import surrogate

from leaguetst.rl4 import tables as T
from leaguetst.rl4.anonymize import anonymised_view, block_relabelling, identity_view, make_view, relabel
from leaguetst.rl4.arena import Arm, run_arena
from leaguetst.rl4.baselines import ASHA, CategoricalTPE, OptunaTPE, RandomSearch, RegularizedEvolution
from leaguetst.rl4.env import Episode, run_search
from leaguetst.rl4.rewards import Scorer


def test_views_rename_fields_and_code_values():
    space = T.Space.product({"patch_len": [8, 16, 24], "instance_norm": [False, True], "stride": ["full", "half"]})
    keep = anonymised_view(space, "keep")
    assert keep.names == ("x1", "x2", "x3") and keep.fields() == {"x1": (0, 1, 2), "x2": (0, 1), "x3": (0, 1)}
    assert keep.to_view({"patch_len": 24, "instance_norm": True, "stride": "full"}) == {"x1": 2, "x2": 1, "x3": 0}
    reverse = anonymised_view(space, "reverse")
    assert reverse.to_view({"patch_len": 24, "instance_norm": True, "stride": "full"}) == {"x1": 0, "x2": 0, "x3": 1}
    shuffle = anonymised_view(space, "shuffle", seed=4)
    for cid in space.ids:
        assert shuffle.to_real(shuffle.to_view(space.choices[cid])) == space.choices[cid]
    assert keep.to_real({"x1": True, "x2": 1, "x3": 0}) is None
    assert identity_view(space).to_real({"patch_len": 8, "instance_norm": 1, "stride": "full"}) is None
    with pytest.raises(ValueError):
        make_view("anon_sideways", space)


@pytest.mark.parametrize("policy", [RandomSearch(), OptunaTPE(), CategoricalTPE(), RegularizedEvolution(), ASHA()],
                         ids=lambda p: p.name)
def test_classical_runs_are_identical_on_the_order_preserving_copy(policy):
    table = surrogate(61)
    named = Arm("named", [policy])
    result = run_arena([named], [table], [1, 2, 3], (3.0, 6.0))
    anon = run_arena([Arm("named", [policy], view="anon_keep")], [table], [1, 2, 3], (3.0, 6.0))
    assert [r.digest for r in result.runs] == [r.digest for r in anon.runs]
    assert [r.charged for r in result.runs] == [r.charged for r in anon.runs]


def test_relabelling_is_a_bijection_and_leaves_random_search_unchanged_in_distribution():
    table = surrogate(62)
    rng = np.random.default_rng(0)
    mapping = block_relabelling(table.space, rng, ("a", "b"))
    assert sorted(mapping.values()) == sorted(mapping)
    moved = relabel(table, 5)
    assert sorted(moved.latent.values()) == sorted(table.latent.values())
    assert moved.provenance.builder == "generator.relabel" and moved.provenance.lineage[0] == table.table_id

    def pick_scores(t):
        scorer = Scorer(t, "percentile")
        out = []
        for seed in range(150):
            episode = Episode(t, 3.0, seed)
            run_search(RandomSearch(), episode, 1, seed)
            out.append(scorer.score(t.true_value(episode.pick(3.0))))
        return np.array(out)

    a, b = pick_scores(table), pick_scores(moved)
    se = np.sqrt(a.var() / len(a) + b.var() / len(b))
    assert abs(a.mean() - b.mean()) < 3 * se
