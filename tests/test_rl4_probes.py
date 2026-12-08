"""Feedback-permutation gate, first-proposal prior and the diversity gate."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from rl4_fixtures import SPACE4, heldout_like

from leaguetst.rl4 import tables as T
from leaguetst.rl4.baselines import RandomSearch, _Indexed
from leaguetst.rl4.env import Episode, run_search
from leaguetst.rl4.interfaces import StepOutput
from leaguetst.rl4.objective import MAIN_V4
from leaguetst.rl4.probes import diversity_gate, diversity_report, feedback_permutation_gate, first_proposal_prior
from leaguetst.rl4.toy import ToyPolicy

SPEC = replace(MAIN_V4.reward, pick_budgets=(4.0, 8.0), group_size=4)
PRIOR = T.SurrogatePrior(main_share=(0.8, 0.9), interaction_share=(0.0, 0.05), noise_to_signal=(0.02, 0.05),
                         seeds=(1, 1), epochs=(10, 30))


@pytest.fixture(scope="module")
def tables():
    return [T.surrogate_table(SPACE4, 2000 + i, f"p{i}", PRIOR) for i in range(6)]


def test_a_reader_loses_return_under_permuted_feedback_and_a_blind_policy_does_not(tables):
    reader = feedback_permutation_gate(ToyPolicy((4, 4, 4, 4), w=6.0), tables, list(range(6)), SPEC, resamples=1000)
    assert reader.passed and reader.mean > 0 and reader.low > 0
    blind = feedback_permutation_gate(ToyPolicy((4, 4, 4, 4), reads_history=False), tables, list(range(6)), SPEC,
                                      resamples=1000)
    assert not blind.passed and blind.mean == 0.0


class Oracular:
    """A policy that knows the table (a contaminated prior): proposes the true best unseen config."""

    name = "oracular"

    def __init__(self, table):
        self.table = table
        self.cache = {}

    def step(self, obs, k, rng_seed):
        ix = _Indexed(obs, self.cache)
        best = sorted(self.table.space.ids, key=self.table.true_value)[:k]
        return StepOutput([self.table.space.choices[c] for c in best])


class Collapsed:
    name = "collapsed"

    def step(self, obs, k, rng_seed):
        rng = np.random.default_rng(rng_seed)
        seen = {tuple(sorted(c.items())) for c, _, _ in obs.history}
        options = [c for c in obs.configs if c["a"] == 0 and c["b"] == 0 and tuple(sorted(c.items())) not in seen]
        return StepOutput([options[int(rng.integers(len(options)))]] if options else [])


def test_first_proposal_prior_sees_a_contaminated_policy(tables):
    table = tables[0]
    prior = first_proposal_prior(Oracular(table), [table], list(range(5)), resamples=500)
    assert prior.mean > 0.4 and prior.passed
    plain = first_proposal_prior(RandomSearch(), tables, list(range(10)), resamples=500)
    assert abs(plain.mean) < 0.15


def test_diversity_gate_catches_a_collapse(tables):
    table = tables[1]
    reports = {}
    for policy in (RandomSearch(), Collapsed()):
        runs = []
        for seed in range(4):
            episode = Episode(table, 8.0, seed)
            run_search(policy, episode, 1, seed)
            runs.append([c for c, *_ in episode.charges])
        reports[policy.name] = diversity_report(table, runs)
    assert diversity_gate([reports["random"]]).passed
    collapsed = diversity_gate([reports["collapsed"]])
    assert not collapsed.passed and collapsed.mean > 0.5


def test_probes_refuse_a_target():
    with pytest.raises(ValueError):
        feedback_permutation_gate(RandomSearch(), [heldout_like()], [1], SPEC)
    with pytest.raises(ValueError):
        first_proposal_prior(RandomSearch(), [heldout_like()], [1])
