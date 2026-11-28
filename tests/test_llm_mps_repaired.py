"""Pure-function checks of scripts/ablations/llm_mps_repaired.py on small arrays; no model is loaded."""

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ABL = Path(__file__).resolve().parents[1] / "scripts" / "ablations"
if str(ABL) not in sys.path:
    sys.path.insert(0, str(ABL))

SPEC = importlib.util.spec_from_file_location("llm_mps_repaired", ABL / "llm_mps_repaired.py")
rep = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rep)
import llm_mps  # noqa: E402  (importable without a model: transformers and peft are lazy)
from leaguetst.architect.episode import fill_wasted  # noqa: E402

OWN = np.array([1.0, 1.2, 0.8, 1.0, 1.1, 0.9, 1.0, 1.0])
RIVALS = np.array([1.05, 0.95, 1.3, 0.7])
EVERYONE = np.concatenate([OWN, RIVALS])


def ab3_advantage(own, everyone):
    """llm_mps.py line 285, copied by hand."""
    return (own - everyone.mean()) / (everyone.std() + 1e-6)


def ab3_reverse_kl(logp, ref_logp):
    """llm_mps.py lines 298-299, copied by hand."""
    delta = (ref_logp - logp).clamp(-20, 20)
    return torch.exp(delta) - delta - 1.0


# ---------------------------------------------------------------- advantage

def test_centered_advantage_drops_std_division():
    a = rep.advantage(OWN, EVERYONE, "centered")
    assert np.allclose(a, OWN - EVERYONE.mean())
    # the std division changes the scale, not the sign or the ordering
    s = rep.advantage(OWN, EVERYONE, "std")
    assert np.allclose(np.sign(a), np.sign(s)) and np.allclose(a, s * (EVERYONE.std() + 1e-6))


def test_centered_advantage_near_tied_group_stays_small():
    own = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0001])
    everyone = np.concatenate([own, [1.0, 1.0]])
    assert np.abs(rep.advantage(own, everyone, "centered")).max() < 1e-3
    assert np.abs(rep.advantage(own, everyone, "std")).max() > 1.0  # the Dr. GRPO inflation


def test_unknown_advantage_raises():
    with pytest.raises(ValueError):
        rep.advantage(OWN, EVERYONE, "ranked")


# ----------------------------------------------------------------- tied check

def test_tied_own_with_tie_breaking_rivals_still_skips():
    own = np.full(8, 0.7)
    everyone = np.concatenate([own, [0.9, 0.3]])  # rivals break the tie, but own is what is tested
    assert rep.tied(own) is True
    assert np.ptp(everyone) > 0


def test_not_tied_when_one_reward_differs():
    assert rep.tied([0.7] * 7 + [0.70001]) is False
    assert rep.tied([]) is False


def test_tied_after_wasted_fill():
    # all eight wasted: fill gives floor -1 everywhere, so the group is tied
    assert rep.tied(fill_wasted([None] * 8)) is True
    # seven wasted and one valid are not tied
    assert rep.tied(fill_wasted([None] * 7 + [0.5])) is False


# ----------------------------------------------------------------- forward KL

def test_forward_kl_toy_two_token_distribution():
    p_ref = torch.tensor([0.75, 0.25])
    pi = torch.tensor([0.5, 0.5])
    expected = 0.75 * math.log(0.75 / 0.5) + 0.25 * math.log(0.25 / 0.5)  # 0.130812...
    kl = rep.forward_kl(pi.log().view(1, 1, 2), p_ref.log().view(1, 1, 2))
    assert kl.shape == (1, 1)
    assert float(kl[0, 0]) == pytest.approx(expected, abs=1e-6)
    assert expected == pytest.approx(0.130812, abs=1e-6)


def test_forward_kl_zero_when_equal_and_guards_disallowed_tokens():
    full = torch.tensor([[[math.log(0.6), math.log(0.4), float("-inf")]]])
    assert float(rep.forward_kl(full, full)[0, 0]) == pytest.approx(0.0, abs=1e-7)
    # a disallowed token (-inf in both) adds nothing and produces no nan
    pi = torch.tensor([[[math.log(0.5), math.log(0.5), float("-inf")]]])
    kl = rep.forward_kl(pi, full)
    assert torch.isfinite(kl).all()
    assert float(kl[0, 0]) == pytest.approx(0.6 * math.log(0.6 / 0.5) + 0.4 * math.log(0.4 / 0.5), abs=1e-6)


def test_forward_kl_is_differentiable_in_policy():
    logits = torch.tensor([[[0.2, -0.1, 0.4]]], requires_grad=True)
    pi = logits.log_softmax(-1)
    ref = torch.tensor([[[0.0, 0.0, 0.0]]]).log_softmax(-1)
    rep.forward_kl(pi, ref).sum().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


# ------------------------------------------------------------ incumbent reward

def test_incumbent_reward_calm_form():
    incumbent_mse = math.exp(-1.0)  # the incumbent's reward is 1.0
    assert rep.incumbent_reward(1.5, incumbent_mse) == pytest.approx(1.5)   # beats by 0.5: 1 + 0.5
    assert rep.incumbent_reward(0.5, incumbent_mse) == pytest.approx(-0.25)  # worse by 0.5: 0.5 * -0.5
    assert rep.incumbent_reward(1.0, incumbent_mse) == pytest.approx(0.0)    # equal: 0
    assert rep.incumbent_reward(None, incumbent_mse) is None                  # wasted stays wasted
    assert rep.incumbent_reward(0.3, None) == 0.3                             # no incumbent: raw


def test_transform_rewards_applies_to_own_and_rivals_before_fill():
    inc = math.exp(-1.0)
    own = [1.5, None, 0.5, 1.0]
    rivals = [2.0, 0.0]
    shaped, shaped_rivals = rep.transform_rewards(own, rivals, inc, "incumbent")
    assert shaped[1] is None and shaped[3] == pytest.approx(0.0)
    assert shaped[1] is None and shaped[0] == pytest.approx(1.5) and shaped[2] == pytest.approx(-0.25)
    assert shaped_rivals == pytest.approx([2.0, -0.5])
    filled = fill_wasted(shaped + shaped_rivals)
    assert filled[1] == pytest.approx(min(-0.25, 0.0, 1.5, 2.0, -0.5) - 1.0)  # min of the transformed values minus one


def test_transform_rewards_raw_is_identity():
    own, rivals = [0.4, None, 0.9], [0.1]
    assert rep.transform_rewards(own, rivals, 0.5, "raw") == (own, rivals)


# ------------------------------------------------------------- RevIN trie set

def test_revin_on_ids_on_toy_space():
    toy = SimpleNamespace(ids=["a", "b", "c", "d"],
                          choices={"a": {"instance_norm": True}, "b": {"instance_norm": False},
                                   "c": {"instance_norm": True}, "d": {"instance_norm": False}})
    assert rep.revin_on_ids(toy) == ["a", "c"]


def test_revin_on_space_on_real_ids_keeps_prompt_space_intact():
    from leaguetst.search.replay import Space

    ids = ["p24s12l2h16d16f2r0n0i", "p24s12l2h16d16f2r0n1i", "p16s8l1h4d16f1r0n0i", "p16s8l1h4d16f1r0n1i"]
    space = Space(ids)
    on = rep.revin_on_space(space)
    assert sorted(on.ids) == ["p16s8l1h4d16f1r0n1i", "p24s12l2h16d16f2r0n1i"]
    assert all(on.choices[c]["instance_norm"] is True for c in on.ids)
    assert len(space.ids) == 4  # the full space is untouched


# ---------------------------------------------------- default flags reproduce AB3

def test_default_flags_match_llm_mps_formulas():
    assert rep.DEFAULT_FLAGS == {"advantage": "std", "skip_tied": False, "kl": "reverse", "reward": "raw",
                                 "revin_on_deploy": False}
    assert np.allclose(rep.advantage(OWN, EVERYONE, rep.DEFAULT_FLAGS["advantage"]), ab3_advantage(OWN, EVERYONE))
    logp = torch.tensor([[-0.5, -1.2, 0.0], [-2.0, -0.1, -0.3]])
    ref = torch.tensor([[-0.7, -1.0, -0.2], [-1.5, -0.4, -30.0]])
    assert torch.allclose(rep.reverse_kl(logp, ref), ab3_reverse_kl(logp, ref))
    own = [0.4, None, 0.9]
    assert rep.transform_rewards(own, [0.1], 0.5, rep.DEFAULT_FLAGS["reward"]) == (own, [0.1])
    assert fill_wasted(own + [0.1]) == [0.4, 0.1 - 1.0, 0.9, 0.1]
    # the constants the update shares with AB3 come from llm_mps itself
    assert rep.ON_POLICY_LIMIT == llm_mps.ON_POLICY_LIMIT == 0.05
    assert rep.CHECKPOINTS == llm_mps.CHECKPOINTS == (30, 60, 120)
    assert rep.OUT == llm_mps.OUT and rep.generate is llm_mps.generate and rep.load is llm_mps.load


def test_method_names_never_collide_with_ab3():
    ab3 = "grpo_league_from_ETTh1_steps30_mps"
    assert rep.method_name("ETTh1", 30, rep.DEFAULT_FLAGS) == "grpo_league_from_ETTh1_steps30_ab3_mps" != ab3
    r1 = {"advantage": "centered", "skip_tied": True}
    assert rep.method_name("ETTh1", 30, r1) == "grpo_league_from_ETTh1_steps30_centered_tied_mps"
    assert rep.method_name("ETTh1", 30, {**r1, "kl": "forward"}) == "grpo_league_from_ETTh1_steps30_centered_tied_fkl_mps"
    assert rep.method_name("ETTh1", 30, {"revin_on_deploy": True}, stem="grpo_league_ab3adapters_from") == \
        "grpo_league_ab3adapters_from_ETTh1_steps30_revin_mps"
    assert rep.run_name("ETTh1", 100, {**r1, "revin_on_deploy": True}) == "grpo_league_ETTh1_seed100_centered_tied"


def test_deployment_seeds_are_distinct_across_policies_and_searches():
    seeds = [s for p in range(10) for s in rep.deployment_seeds(p, 3)]
    assert len(seeds) == 30 and len(set(seeds)) == 30
    assert rep.deployment_seeds(4, 3) == [4, 14, 24] and rep.deployment_seeds(4, 1) == [4]


def test_provenance_carries_hash_flags_and_label():
    record = rep.provenance({"git_hash": "abc123"}, rep.DEFAULT_FLAGS, policy=2)
    assert record["git_hash"] == "abc123" and record["label"] == "exploratory" and record["policy"] == 2
    assert record["flags"] == rep.DEFAULT_FLAGS and record["flags"] is not rep.DEFAULT_FLAGS
