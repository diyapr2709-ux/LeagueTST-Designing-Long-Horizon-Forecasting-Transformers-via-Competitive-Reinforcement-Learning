"""The objective by hand on tiny examples, the torch loss against it, the KL directions, and the presets."""

from __future__ import annotations

import math
from dataclasses import fields, replace

import numpy as np
import pytest
import torch

from leaguetst.rl4 import objective as O
from leaguetst.rl4.league import LEAGUE_V4
from leaguetst.rl4.rewards import RewardSpec

BASE = replace(O.MAIN_V4.algo, aggregation="token_mean", sampler_ratio_cap=None)


def _column(x):
    return np.asarray(x, dtype=float)[:, None]


def test_clipped_surrogate_by_hand():
    ratios = np.array([0.7, 0.9, 1.3, 1.25, 0.75])
    adv = np.array([-2.0, -1.0, 3.0, 3.0, 1.0])
    new, old, mask = _column(np.log(ratios)), np.zeros((5, 1)), np.ones((5, 1))
    weights, stats = O.token_weights(new, old, adv, mask, BASE)
    assert weights[:, 0].tolist() == pytest.approx((np.array([0.0, -0.9, 0.0, 3.75, 0.75]) / 5).tolist())
    assert stats["clip_fraction"] == pytest.approx(2 / 5)
    assert stats["loss"] == pytest.approx(-(-1.6 - 0.9 + 3.84 + 3.75 + 0.75) / 5)
    unclipped, _ = O.token_weights(new, old, adv, mask, replace(BASE, clip_low=None, clip_high=None))
    assert unclipped[:, 0].tolist() == pytest.approx((adv * ratios / 5).tolist())


def test_aggregation_is_applied_in_the_loss():
    new = old = np.zeros((2, 3))
    mask = np.array([[1.0, 0, 0], [1, 1, 1]])
    adv = np.array([1.0, 2.0])
    expected = {"token_sum": [[1 / 8, 0, 0], [2 / 8] * 3], "token_mean": [[0.25, 0, 0], [0.5] * 3],
                "seq_mean": [[0.5, 0, 0], [1 / 3] * 3]}
    for aggregation, want in expected.items():
        spec = replace(BASE, aggregation=aggregation, token_sum_constant=4.0)
        np.testing.assert_allclose(O.token_weights(new, old, adv, mask, spec)[0], np.array(want), rtol=1e-12)


def test_kl_terms_by_hand_and_their_directions():
    new, ref, mask = np.array([[math.log(0.5)]]), np.array([[math.log(0.25)]]), np.ones((1, 1))
    d = math.log(0.5)
    k3 = math.exp(d) - d - 1
    spec = replace(BASE, kl=0.1, kl_direction="ref_policy")
    w, stats = O.token_weights(new, new, np.zeros(1), mask, spec, ref=ref)
    assert w[0, 0] == pytest.approx(-0.1 * (1 - math.exp(d))) and stats["kl_k3"] == pytest.approx(k3)
    assert stats["loss"] == pytest.approx(0.1 * k3)
    w2, stats2 = O.token_weights(new, new, np.zeros(1), mask, replace(spec, kl_direction="policy_ref"), ref=ref)
    assert w2[0, 0] == pytest.approx(0.1 * d) and stats2["loss"] == pytest.approx(0.1 * 0.5 * d * d)
    with pytest.raises(ValueError):
        O.token_weights(new, new, np.zeros(1), mask, spec)


def _softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


@pytest.mark.parametrize("direction", ["policy_ref", "ref_policy"])
def test_expected_kl_gradient_follows_the_named_direction(direction):
    """On a 3-way softmax, the on-policy expectation of the loss gradient equals grad KL(pi || ref) for
    "policy_ref" and grad KL(ref || pi) for "ref_policy" (the verifier's check 1 item 4)."""
    theta = np.array([0.3, -0.2, 0.5])
    q = np.array([0.2, 0.5, 0.3])
    pi = _softmax(theta)
    spec = replace(BASE, kl=1.0, kl_direction=direction, aggregation="token_sum", token_sum_constant=1.0)
    expected_grad = np.zeros(3)
    for x in range(3):
        logp = np.array([[math.log(pi[x])]])
        w, _ = O.token_weights(logp, logp, np.zeros(1), np.ones((1, 1)), spec, ref=np.array([[math.log(q[x])]]))
        expected_grad += pi[x] * (-w[0, 0]) * (np.eye(3)[x] - pi)

    def kl(t):
        p = _softmax(t)
        return float(np.sum(p * np.log(p / q))) if direction == "policy_ref" else float(np.sum(q * np.log(q / p)))

    numeric = np.array([(kl(theta + 1e-6 * np.eye(3)[i]) - kl(theta - 1e-6 * np.eye(3)[i])) / 2e-6 for i in range(3)])
    assert expected_grad.tolist() == pytest.approx(numeric.tolist(), abs=1e-6)


def test_truncated_importance_weight_for_the_sampler_gap():
    new = old = np.zeros((1, 2))
    sampler = np.array([[0.0, -2.0]])
    spec = replace(BASE, sampler_ratio_cap=2.0, aggregation="token_sum", token_sum_constant=1.0)
    w, _ = O.token_weights(new, old, np.ones(1), np.ones((1, 2)), spec, sampler=sampler)
    assert w[0].tolist() == pytest.approx([1.0, 2.0])


@pytest.mark.parametrize("aggregation", O.AGGREGATIONS)
@pytest.mark.parametrize("direction", O.KL_DIRECTIONS)
@pytest.mark.parametrize("clip", [True, False])
def test_torch_loss_gradient_equals_the_numpy_weights(aggregation, direction, clip):
    rng = np.random.default_rng(0)
    b, t = 4, 5
    new = rng.normal(-1.0, 0.3, (b, t))
    old = new + rng.normal(0, 0.25, (b, t))
    ref = new + rng.normal(0, 0.3, (b, t))
    sampler = old + rng.normal(0, 0.5, (b, t))
    mask = (rng.random((b, t)) < 0.8).astype(float)
    mask[:, 0] = 1.0
    adv = rng.normal(size=b)
    spec = replace(O.MAIN_V4.algo, aggregation=aggregation, kl_direction=direction, kl=0.05,
                   clip_low=0.2 if clip else None, clip_high=0.28 if clip else None, token_sum_constant=7.0)
    w, stats = O.token_weights(new, old, adv, mask, spec, ref=ref, sampler=sampler)
    leaf = torch.tensor(new, dtype=torch.float64, requires_grad=True)
    loss, _ = O.policy_loss(leaf, torch.tensor(old), torch.tensor(adv), torch.tensor(mask), spec,
                            ref_logp=torch.tensor(ref), sampler_logp=torch.tensor(sampler))
    loss.backward()
    assert float(loss.detach()) == pytest.approx(stats["loss"], rel=1e-9, abs=1e-12)
    np.testing.assert_allclose(-leaf.grad.numpy(), w, rtol=1e-7, atol=1e-12)


def test_schedule_and_minibatches():
    spec = O.MAIN_V4.algo
    assert O.lr_at(0, 150, spec.warmup, spec.lr_floor) == pytest.approx(0.1) and O.lr_at(9, 150, 10, 0.1) == pytest.approx(1.0)
    assert O.lr_at(10, 150, 10, 0.1) == pytest.approx(1.0) and O.lr_at(150, 150, 10, 0.1) == pytest.approx(0.1)
    assert O.lr_at(100, 150, 10, 0.1, "constant") == pytest.approx(1.0)
    parts = O.minibatch_indices(spec, 10, 0)
    assert len(parts) == 8
    for epoch in (parts[:4], parts[4:]):
        assert sorted(np.concatenate(epoch).tolist()) == list(range(10))


def test_main_v4_is_explicit_and_arms_differ_in_one_field():
    assert O.MAIN_V4.reward == RewardSpec(
        score="tail", pick_budgets=(25.0, 50.0), return_transform="group_rank", group_size=16, baseline="mean",
        min_return_sd=1e-6, keep_fraction=0.75, step_credit="similarity", similarity=0.9, step_weight=0.25,
        step_cap=1.0, max_step_ratio=0.5, denoise=True, regret_clip=10.0, immediate=False)
    assert O.MAIN_V4.algo == O.AlgoSpec(
        estimator="grpo", clip_low=0.2, clip_high=0.28, inner_epochs=2, minibatches=4, std_norm=False,
        dynamic_sampling=True, flat_threshold=1e-9, aggregation="token_sum", token_sum_constant=296.0, kl=0.0,
        kl_direction="policy_ref", sampler_ratio_cap=2.0, lr=2e-5, warmup=10, lr_floor=0.1, schedule="cosine")
    assert O.MAIN is O.MAIN_V4.algo
    assert O.MAIN_V4.trainer.lora_rank == 32 and O.MAIN_V4.trainer.policies_per_arm == 5
    assert {"group_size", "baseline"} <= set(O.MAIN_V4.reasons)

    def differing(a, b):
        return [f.name for f in fields(O.Preset) if getattr(a, f.name) != getattr(b, f.name)]

    assert differing(O.MAIN_V4, O.MAIN_V4_LEAGUE) == ["name", "league"] and O.MAIN_V4_LEAGUE.league == LEAGUE_V4
    assert differing(O.MAIN_V4, O.MAIN_V4_SHUFFLED) == ["name", "shuffle_rewards"]
    assert differing(O.MAIN_V4_LEAGUE, O.MAIN_V4_UNIFORM) == ["name", "league"]
    assert [f.name for f in fields(LEAGUE_V4) if getattr(LEAGUE_V4, f.name) != getattr(O.MAIN_V4_UNIFORM.league, f.name)] == ["rival_mode"]
    e4b = O.E4B_LIKE
    assert e4b.algo.clip_low is None and e4b.algo.inner_epochs == 1 and e4b.algo.kl == 0.04
    assert e4b.algo.kl_direction == "ref_policy" and e4b.reward.immediate and e4b.trainer.lora_rank == 16
    with pytest.raises(TypeError):
        O.AlgoSpec()
    with pytest.raises(TypeError):
        RewardSpec()
    trainer = O.MAIN_V4.trainer
    assert (trainer.llm_proposals_per_step, trainer.classical_proposals_per_step) == (8, 1)
    assert trainer.max_new_tokens == O.MAIN_V4.algo.token_sum_constant == 296
    assert {"proposals_per_step", "completion_cap"} <= set(O.MAIN_V4.reasons)
    assert O.MAIN_V4.max_steps == 2 * 25 + 8 and O.E4B_LIKE.max_steps == 58
    assert replace(O.MAIN_V4, trainer=replace(trainer, llm_proposals_per_step=1)).max_steps == 2 * 200 + 8


A42_6 = {
    "updates": 150, "tables_per_update": 32, "tables_drawn": 40, "draw_rounds": 1, "group_size": 16, "k": 8,
    "max_steps": 58, "train_fraction": 1.0, "peak_lr": 2e-5, "max_grad_norm": 1.0, "is_cap": 2.0,
}
"""A42.6's registered training values (critic E5), as TrainConfig fields."""
A42_6_LEAGUE = {"league_rivals": 3, "snapshot_every": 10, "pool_size": 8}


@pytest.mark.parametrize("arm", ["grpo_v3", "league_v3", "uniform_v3", "shuffled_v3"])
def test_each_arm_trains_with_a42_6_values(arm):
    from leaguetst.rl4.llm import artifacts
    from leaguetst.rl4.llm.generate import DecodeSpec
    from leaguetst.rl4.llm.trainer import TrainConfig

    preset = getattr(O, artifacts.ARM_PRESETS[arm])
    cfg = TrainConfig.from_preset(preset, arm)
    for name, value in {**A42_6, **(A42_6_LEAGUE if arm in artifacts.LEAGUE_ARMS else {})}.items():
        assert getattr(cfg, name) == value, name
    assert cfg.league == (arm in artifacts.LEAGUE_ARMS)
    t = preset.trainer
    assert (t.llm_proposals_per_step, t.classical_proposals_per_step, t.idle_limit, t.classical_idle_limit) == (8, 1, 8, 50)
    assert t.max_new_tokens == preset.algo.token_sum_constant == 296 and preset.max_steps == 58
    assert (t.lora_rank, t.lora_alpha, t.policies_per_arm, t.oversample_tables) == (32, 64, 5, 8)
    assert preset.algo == O.MAIN_V4.algo and preset.reward == O.MAIN_V4.reward
    if preset.league is not None:
        assert (preset.league.snapshot_rivals, preset.league.classical_rivals) == (3, 1)
    decode = DecodeSpec.capped(t.max_new_tokens, 96, t.temperature)
    assert (decode.reasoning_tokens, decode.answer_tokens, decode.max_tokens) == (96, 192, 296)


def test_every_algo_switch_is_live():
    rng = np.random.default_rng(1)
    new = rng.normal(-1, 0.3, (3, 4))
    ratios = np.array([[1.1, 1.3, 1.0, 1.0], [0.9, 0.7, 1.1, 0.92], [1.25, 0.6, 1.02, 1.0]])
    old = new - np.log(ratios)
    ref = new + rng.normal(0, 0.3, (3, 4))
    sampler = old + rng.normal(0, 1.0, (3, 4))
    mask = np.array([[1.0, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0]])
    adv = np.array([1.0, -0.5, 2.0])
    base = replace(O.MAIN_V4.algo, kl=0.05)

    returns = [0.3, 0.3 + 1e-10, 0.7]

    def outcome(spec):
        w, _ = O.token_weights(new, old, adv, mask, spec, ref=ref, sampler=sampler)
        flat = O.is_flat(returns[:2], spec.flat_threshold) if spec.dynamic_sampling else None
        return (w.round(12).tolist(), [round(spec.lr * O.lr_at(u, 30, spec.warmup, spec.lr_floor, spec.schedule), 15)
                                       for u in range(30)],
                [p.tolist() for p in O.minibatch_indices(spec, 12, 0)], flat,
                O.group_advantages(returns, spec.estimator, std_norm=spec.std_norm).round(12).tolist())

    alternatives = {"clip_low": 0.05, "clip_high": 0.01, "inner_epochs": 1, "minibatches": 2, "aggregation": "seq_mean",
                    "token_sum_constant": 64.0, "kl": 0.5, "kl_direction": "ref_policy", "sampler_ratio_cap": 1.1,
                    "lr": 1e-4, "warmup": 3, "lr_floor": 0.5, "schedule": "constant", "std_norm": True,
                    "dynamic_sampling": False, "flat_threshold": 1e-12}
    reference = outcome(base)
    for f in fields(O.AlgoSpec):
        if f.name == "estimator":
            with pytest.raises(ValueError):
                replace(base, estimator="rloo")
            continue
        assert outcome(replace(base, **{f.name: alternatives[f.name]})) != reference, f.name


def test_the_trainer_facing_terms_compose_token_weights():
    """B's per-term calls (clipped_weights, kl_weights, token_scale) give token_weights' weights on-policy (ratio 1
    in the KL term, as the trainer applies kl_weights without a ratio)."""
    rng = np.random.default_rng(3)
    lengths = [2, 4, 3]
    new = [rng.normal(-1, 0.2, n) for n in lengths]
    ref = [x + rng.normal(0, 0.2, len(x)) for x in new]
    adv = np.array([1.0, -0.5, 0.3])
    width = max(lengths)

    def pad(xs):
        return np.array([np.pad(x, (0, width - len(x))) for x in xs])

    mask = pad([np.ones(n) for n in lengths])
    for aggregation in O.AGGREGATIONS:
        for direction in O.KL_DIRECTIONS:
            spec = replace(O.MAIN_V4.algo, aggregation=aggregation, kl=0.05, kl_direction=direction,
                           sampler_ratio_cap=None, token_sum_constant=16.0)
            scale = O.token_scale(lengths, aggregation, spec.token_sum_constant * len(lengths))
            pieces = []
            for i in range(3):
                w, diag = O.clipped_weights(new[i], new[i], np.full(lengths[i], adv[i]), spec.clip_low, spec.clip_high)
                k, _ = O.kl_weights(new[i], ref[i], spec.kl, direction)
                pieces.append((w + k) * scale[i])
                assert diag["clip_fraction"] == 0.0 and diag["ratio_max"] == pytest.approx(1.0)
            full, _ = O.token_weights(pad(new), pad(new), adv, mask, spec, ref=pad(ref))
            np.testing.assert_allclose(pad(pieces), full, rtol=1e-12, atol=1e-15)
    assert O.group_advantages([1.0, 2.0, 3.0, 6.0], "grpo").tolist() == [-2.0, -1.0, 0.0, 3.0]
    assert O.is_flat([0.5, 0.5], 1e-9) and not O.is_flat([0.5, 0.6], 1e-9)
    with pytest.raises(ValueError):
        O.group_advantages([1.0, 2.0], "rloo")
