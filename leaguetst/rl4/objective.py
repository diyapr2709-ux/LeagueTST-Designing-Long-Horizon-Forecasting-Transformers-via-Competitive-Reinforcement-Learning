"""The policy-gradient objective, the trainer-facing loss, and the registered presets.

Loss per token t of sequence b, with ratio r = exp(new - old) against the policy that sampled (old log-probs
recomputed by the trainer before the first minibatch, so r starts at 1) and A_b the sequence's advantage:

    l_bt = -min(r A, clip(r, 1 - clip_low, 1 + clip_high) A) * w_bt + kl * sg(r) * k_bt

* clip: PPO's clipped surrogate with DAPO's clip-higher (0.2 low, 0.28 high); None turns it off.
* w_bt: truncated importance weight min(exp(old - sampler), sampler_ratio_cap), detached, for the gap between the
  sampling engine (vLLM) and the trainer's kernels; None turns it off.
* k_bt, by ``kl_direction`` (the reference is the SFT start or the base, TrainerSpec.kl_reference):
  - "policy_ref", KL(pi || ref): k2 = (new - ref)^2 / 2. Its gradient, (new - ref) grad(new), has expectation
    grad KL(pi || ref) under on-policy samples.
  - "ref_policy", KL(ref || pi): k3 = exp(d) - d - 1 with d = ref - new (E4 and E4b's term). Its gradient,
    (1 - exp(d)) grad(new), has expectation grad KL(ref || pi), not grad KL(pi || ref), although its value
    estimates KL(pi || ref).
  sg(r) reweights samples from the old policy in later inner epochs. kl 0 drops the term (and the reference
  pass).
* Aggregation over the batch (``aggregation``): "token_sum" divides the sum of all token terms by
  B * token_sum_constant (Dr. GRPO; the constant is the completion length cap), "token_mean" by the number of
  tokens (DAPO), "seq_mean" averages each sequence over its own length first (GRPO's length normalisation).

``token_weights`` returns, in numpy, the weights g_bt such that loss = -sum(g_bt * new_bt) with g held fixed has
the same gradient as the loss above; ``policy_loss`` computes the loss itself in torch. Both apply the aggregation.
leaguetst/rl4/llm/trainer.py (developer B) composes the same loss from the per-term functions group_advantages,
is_flat, clipped_weights, kl_weights, token_scale and lr_at (its signatures) and reads ``MAIN`` (MAIN_V4.algo);
a test checks that the composition equals token_weights.

Presets: MAIN_V4 (every value explicit), MAIN_V4_LEAGUE (MAIN_V4 with the league on, nothing else changed),
MAIN_V4_UNIFORM (the league with uniform rivals, A5's control), MAIN_V4_SHUFFLED (MAIN_V4 with rewards shuffled
across tables, the attribution arm) and E4B_LIKE (E4b's update: one on-policy pass, no clip, k3 to the base at
0.04, immediate per-step ranks, LoRA r16).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any, Sequence

import numpy as np

from leaguetst.rl4.league import LEAGUE_V4, LeagueSpec
from leaguetst.rl4.rewards import RewardSpec

AGGREGATIONS = ("token_sum", "token_mean", "seq_mean")
KL_DIRECTIONS = ("policy_ref", "ref_policy")
SCHEDULES = ("cosine", "constant")
KL_CLAMP = 20.0
LOOKUP_FLOOR = 0.25
IDLE_STEPS = 8
"""Steps without a charge that end an LLM search (TrainerSpec.idle_limit in every preset)."""
CLASSICAL_IDLE_STEPS = 50
"""Steps without a charge that end a classical search (env.Episode's default)."""


@dataclass(frozen=True)
class AlgoSpec:
    """The update rule. Field names follow what leaguetst/rl4/llm/trainer.py reads (developer B); every field is read
    by token_weights/policy_loss, group_advantages, is_flat, minibatch_indices or lr_at."""

    estimator: str
    """Fixed to "grpo" (group mean); the RLOO and REINFORCE controls were dropped (critic 3.3)."""
    clip_low: float | None
    clip_high: float | None
    inner_epochs: int
    minibatches: int
    std_norm: bool
    dynamic_sampling: bool
    flat_threshold: float
    aggregation: str
    token_sum_constant: float
    kl: float
    kl_direction: str
    sampler_ratio_cap: float | None
    lr: float
    warmup: int
    lr_floor: float
    schedule: str

    def __post_init__(self) -> None:
        if self.estimator != "grpo":
            raise ValueError("only the GRPO group-mean estimator is registered (RLOO and REINFORCE were dropped)")
        if (self.clip_low is None) != (self.clip_high is None):
            raise ValueError("set both clip ends or neither")
        if self.aggregation not in AGGREGATIONS or self.kl_direction not in KL_DIRECTIONS or self.schedule not in SCHEDULES:
            raise ValueError("unknown aggregation, KL direction or schedule")
        if self.inner_epochs < 1 or self.minibatches < 1 or self.token_sum_constant <= 0 or self.kl < 0:
            raise ValueError("bad AlgoSpec values")


@dataclass(frozen=True)
class TrainerSpec:
    """Settings the LLM trainer reads (the second developer's code); listed here so a preset is complete."""

    lora_rank: int
    lora_alpha: int
    lora_dropout: float
    grad_clip: float
    kl_reference: str
    temperature: float
    max_new_tokens: int
    """The completion cap: reasoning span, forced closing tag and answer (DecodeSpec.capped); AlgoSpec's
    token_sum_constant is the same number."""
    updates: int
    tables_per_update: int
    oversample_tables: int
    llm_proposals_per_step: int
    """Configs an LLM policy proposes per step (the trained arms, their snapshots, the SFT students, teacher
    episodes written for them); the trainer's TrainConfig.k."""
    classical_proposals_per_step: int
    """Configs a classical method (random, TPE, RE, ASHA) proposes per step, as a league rival or an arm."""
    policies_per_arm: int
    draw_rounds: int
    """Draws of tables + oversample_tables per update (1: one draw of 40)."""
    train_fraction: float
    """Share of a kept search's steps that carry gradient (1: every step)."""
    idle_limit: int
    """Steps without a charge that end an LLM search, in training and deployment."""
    classical_idle_limit: int
    """Steps without a charge that end a classical search."""

    def __post_init__(self) -> None:
        if self.idle_limit != IDLE_STEPS or self.classical_idle_limit != CLASSICAL_IDLE_STEPS:
            raise ValueError(f"the idle limits are registered at {IDLE_STEPS} (LLM) and {CLASSICAL_IDLE_STEPS} (classical)")
        if self.draw_rounds < 1 or not 0 < self.train_fraction <= 1:
            raise ValueError("bad draw_rounds or train_fraction")


@dataclass(frozen=True)
class Preset:
    """One arm's whole configuration. Arms that the registration compares differ in one field."""

    name: str
    reward: RewardSpec
    algo: AlgoSpec
    trainer: TrainerSpec
    league: LeagueSpec | None
    shuffle_rewards: bool
    reasons: dict[str, str]
    """Why the registered values were chosen (group size and baseline at least; caveat C46)."""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def max_steps(self) -> int:
        """The step cap of an LLM search (the trainer's max_steps and the core's teacher runs): twice the steps that
        lookups down to LOOKUP_FLOOR of a full run need at ``llm_proposals_per_step`` per step (room for a failed
        answer every other step), plus the core's 8 idle steps; on the registered tables (Tier B lookups cost at
        least 11/30 of a full run) the budget ends a search first."""
        lookups = self.reward.search_budget / LOOKUP_FLOOR
        return 2 * math.ceil(lookups / max(1, self.trainer.llm_proposals_per_step)) + self.trainer.idle_limit


def _aggregation_scale(mask: np.ndarray, spec: AlgoSpec) -> np.ndarray:
    b = mask.shape[0]
    if spec.aggregation == "token_sum":
        return np.full_like(mask, 1.0 / (b * spec.token_sum_constant), dtype=float)
    if spec.aggregation == "token_mean":
        return np.full_like(mask, 1.0 / max(mask.sum(), 1.0), dtype=float)
    lengths = np.maximum(mask.sum(axis=1, keepdims=True), 1.0)
    return np.broadcast_to(1.0 / (b * lengths), mask.shape).astype(float)


def token_weights(new: np.ndarray, old: np.ndarray, advantages: np.ndarray, mask: np.ndarray, spec: AlgoSpec,
                  ref: np.ndarray | None = None, sampler: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, float]]:
    """Per-token weights g with grad(loss) = -sum(g * grad(new)), and the loss value and diagnostics.

    Arrays are (B, T); ``advantages`` is (B,); ``mask`` is 1 on completion tokens.
    """
    new, old, mask = (np.asarray(x, dtype=float) for x in (new, old, mask))
    adv = np.asarray(advantages, dtype=float)[:, None]
    ratio = np.exp(new - old)
    if spec.clip_low is None:
        active = np.ones_like(ratio, dtype=bool)
        surrogate = ratio * adv
    else:
        clipped = np.clip(ratio, 1.0 - spec.clip_low, 1.0 + spec.clip_high)
        surrogate = np.minimum(ratio * adv, clipped * adv)
        active = ((adv >= 0) & (ratio <= 1.0 + spec.clip_high)) | ((adv < 0) & (ratio >= 1.0 - spec.clip_low))
    tis = np.ones_like(ratio)
    if spec.sampler_ratio_cap is not None and sampler is not None:
        tis = np.minimum(np.exp(old - np.asarray(sampler, dtype=float)), spec.sampler_ratio_cap)
    grad = np.where(active, adv * ratio, 0.0) * tis
    per_token = -surrogate * tis
    kl_value = 0.0
    if spec.kl > 0:
        if ref is None:
            raise ValueError("kl > 0 needs reference log-probabilities")
        ref = np.asarray(ref, dtype=float)
        raw = ref - new
        d = np.clip(raw, -KL_CLAMP, KL_CLAMP)
        inside = np.abs(raw) < KL_CLAMP
        k3 = np.exp(d) - d - 1.0
        if spec.kl_direction == "ref_policy":
            k, dk = k3, np.where(inside, 1.0 - np.exp(d), 0.0)
        else:
            k, dk = 0.5 * (new - ref) ** 2, new - ref
        grad = grad - spec.kl * ratio * dk
        per_token = per_token + spec.kl * ratio * k
        kl_value = float((k3 * mask).sum() / max(mask.sum(), 1.0))
    scale = _aggregation_scale(mask, spec) * mask
    tokens = max(mask.sum(), 1.0)
    stats = {"loss": float((per_token * scale).sum()), "clip_fraction": float(((~active) * mask).sum() / tokens),
             "ratio_mean": float((ratio * mask).sum() / tokens), "ratio_max": float(np.max(np.where(mask > 0, ratio, -np.inf), initial=1.0)),
             "kl_k3": kl_value, "tis_mean": float((tis * mask).sum() / tokens)}
    return grad * scale, stats


def policy_loss(new_logp, old_logp, advantages, mask, spec: AlgoSpec, ref_logp=None, sampler_logp=None):
    """The loss above in torch, for the trainer: (scalar loss, diagnostics). Tensors are (B, T); advantages (B,)."""
    import torch

    ratio = torch.exp(new_logp - old_logp)
    adv = advantages.unsqueeze(1)
    surr1 = ratio * adv
    if spec.clip_low is None:
        per_token = -surr1
        active = torch.ones_like(ratio, dtype=torch.bool)
    else:
        surr2 = torch.clamp(ratio, 1.0 - spec.clip_low, 1.0 + spec.clip_high) * adv
        per_token = -torch.minimum(surr1, surr2)
        active = ((adv >= 0) & (ratio <= 1.0 + spec.clip_high)) | ((adv < 0) & (ratio >= 1.0 - spec.clip_low))
    if spec.sampler_ratio_cap is not None and sampler_logp is not None:
        per_token = per_token * torch.clamp(torch.exp(old_logp - sampler_logp), max=spec.sampler_ratio_cap).detach()
    if spec.kl > 0:
        if ref_logp is None:
            raise ValueError("kl > 0 needs reference log-probabilities")
        if spec.kl_direction == "ref_policy":
            d = torch.clamp(ref_logp - new_logp, -KL_CLAMP, KL_CLAMP)
            k = torch.exp(d) - d - 1.0
        else:
            k = 0.5 * (new_logp - ref_logp) ** 2
        per_token = per_token + spec.kl * ratio.detach() * k
    mask = mask.to(per_token.dtype)
    b = mask.shape[0]
    if spec.aggregation == "token_sum":
        loss = (per_token * mask).sum() / (b * spec.token_sum_constant)
    elif spec.aggregation == "token_mean":
        loss = (per_token * mask).sum() / mask.sum().clamp(min=1.0)
    else:
        loss = ((per_token * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)).sum() / b
    tokens = mask.sum().clamp(min=1.0)
    stats = {"clip_fraction": float(((~active).to(mask.dtype) * mask).sum() / tokens),
             "ratio_mean": float((ratio.detach() * mask).sum() / tokens)}
    return loss, stats


def minibatch_indices(spec: AlgoSpec, n: int, seed: int) -> list[np.ndarray]:
    """Index sets of the minibatch steps of one update: ``inner_epochs`` passes of ``minibatches`` parts each."""
    rng = np.random.default_rng(int(seed))
    out = []
    for _ in range(spec.inner_epochs):
        out += [part for part in np.array_split(rng.permutation(n), spec.minibatches) if len(part)]
    return out


def lr_at(update: int, total: int, warmup: int, floor: float, schedule: str = "cosine") -> float:
    """Learning-rate multiplier of the peak: linear warmup over ``warmup`` updates, then cosine to ``floor`` (or
    constant). The trainer multiplies AlgoSpec.lr by it."""
    if update < warmup:
        return (update + 1) / warmup
    if schedule == "constant":
        return 1.0
    progress = (update - warmup) / max(1, total - warmup)
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


# The per-term functions leaguetst/rl4/llm/trainer.py calls (developer B's signatures); token_weights and
# policy_loss above compose the same terms.

def is_flat(returns: Sequence[float], threshold: float) -> bool:
    """A group whose returns span at most ``threshold`` (exactly flat at 1e-9): it carries no terminal signal."""
    r = np.asarray(returns, dtype=float)
    return len(r) < 2 or float(r.max() - r.min()) <= threshold


def group_advantages(returns: Sequence[float], estimator: str = "grpo", std_norm: bool = False,
                     baseline: float | None = None, eps: float = 1e-8) -> np.ndarray:
    """GRPO's group-mean-centred returns; ``std_norm`` divides by the group SD (off in every preset, Dr. GRPO).
    ``baseline`` is accepted for the trainer's signature and unused: only "grpo" is registered."""
    if estimator != "grpo":
        raise ValueError("only the GRPO group-mean estimator is registered (RLOO and REINFORCE were dropped)")
    r = np.asarray(returns, dtype=float)
    adv = r - r.mean() if len(r) else r
    if std_norm and len(r) > 1:
        adv = adv / (r.std() + eps)
    return adv


def clipped_weights(new_logp, old_logp, advantages, clip_low: float | None,
                    clip_high: float | None) -> tuple[np.ndarray, dict[str, float]]:
    """Per-token weights on new log-probs of min(r A, clip(r) A) (no aggregation), and the clip fraction and largest
    ratio. A token whose ratio left the range in the direction its advantage pushes gets weight 0."""
    adv = np.asarray(advantages, dtype=float)
    ratio = np.exp(np.asarray(new_logp, dtype=float) - np.asarray(old_logp, dtype=float))
    if clip_low is None:
        active = np.ones_like(ratio, dtype=bool)
    else:
        active = ((adv >= 0) & (ratio <= 1.0 + clip_high)) | ((adv < 0) & (ratio >= 1.0 - clip_low))
    weights = np.where(active, adv * ratio, 0.0)
    return weights, {"clip_fraction": float(1.0 - active.mean()) if adv.size else 0.0,
                     "ratio_max": float(ratio.max()) if adv.size else 1.0}


def kl_weights(new_logp, ref_logp, beta: float, direction: str | None = None) -> tuple[np.ndarray, float]:
    """Per-token weights on new log-probs of -beta * k (on-policy, ratio 1), and the mean k3 (an estimate of
    KL(pi || ref)'s value). ``direction`` defaults to MAIN's: "policy_ref" uses k2, whose gradient follows
    KL(pi || ref); "ref_policy" uses k3, whose gradient follows KL(ref || pi)."""
    direction = direction or MAIN.kl_direction
    new, ref = np.asarray(new_logp, dtype=float), np.asarray(ref_logp, dtype=float)
    raw = ref - new
    d = np.clip(raw, -KL_CLAMP, KL_CLAMP)
    k3 = np.exp(d) - d - 1.0
    if direction == "ref_policy":
        weights = -beta * np.where(np.abs(raw) < KL_CLAMP, 1.0 - np.exp(d), 0.0)
    elif direction == "policy_ref":
        weights = beta * raw
    else:
        raise ValueError(f"unknown KL direction {direction}")
    return weights, float(k3.mean()) if k3.size else 0.0


def token_scale(lengths: Sequence[int], aggregation: str, constant: float) -> np.ndarray:
    """Per-sequence factor of each token term: "token_sum" 1 / constant (the trainer passes the completion cap times
    the sequences in the minibatch), "token_mean" 1 / total tokens, "seq_mean" 1 / (own length x sequences)."""
    n = np.asarray(lengths, dtype=float)
    if aggregation == "token_sum":
        return np.full_like(n, 1.0 / constant)
    if aggregation == "token_mean":
        return np.full_like(n, 1.0 / max(n.sum(), 1.0))
    if aggregation == "seq_mean":
        return 1.0 / (np.maximum(n, 1.0) * len(n))
    raise ValueError(f"unknown aggregation {aggregation}")


MAIN_V4 = Preset(
    name="main_v4",
    reward=RewardSpec(
        score="tail", pick_budgets=(25.0, 50.0), return_transform="group_rank", group_size=16, baseline="mean",
        min_return_sd=1e-6, keep_fraction=0.75, step_credit="similarity", similarity=0.9, step_weight=0.25,
        step_cap=1.0, max_step_ratio=0.5, denoise=True, regret_clip=10.0, immediate=False),
    algo=AlgoSpec(
        estimator="grpo", clip_low=0.2, clip_high=0.28, inner_epochs=2, minibatches=4, std_norm=False,
        dynamic_sampling=True, flat_threshold=1e-9, aggregation="token_sum", token_sum_constant=296.0, kl=0.0,
        kl_direction="policy_ref", sampler_ratio_cap=2.0, lr=2e-5, warmup=10, lr_floor=0.1, schedule="cosine"),
    trainer=TrainerSpec(
        lora_rank=32, lora_alpha=64, lora_dropout=0.0, grad_clip=1.0, kl_reference="sft", temperature=1.0,
        max_new_tokens=296, updates=150, tables_per_update=32, oversample_tables=8, llm_proposals_per_step=8,
        classical_proposals_per_step=1, policies_per_arm=5, draw_rounds=1, train_fraction=1.0, idle_limit=IDLE_STEPS,
        classical_idle_limit=CLASSICAL_IDLE_STEPS),
    league=None,
    shuffle_rewards=False,
    reasons={
        "group_size": "16 searches per table follows the lit-scout's G = 16 for noisy lookups (S49); one draw of 40 "
                      "tables, at most 32 groups kept; smaller sizes only through A42.14's cut ladder",
        "baseline": "the median baseline is not adopted: on Tier B surrogates the return reads the latent value, and on "
                    "one-seed Tier A and Tier C tables the return is the table's single value, which is also what the "
                    "search observed, so lookup noise of the kind S49 addresses is not in the return on any tier; the "
                    "policy meets seed noise only on Tier B surrogates (1 to 3 seeds, noise-to-signal 0.02 to 0.3), and "
                    "only there is chasing a lucky draw paid negatively",
        "updates": "150 updates follows v3",
        "score": "the tail score and the within-group rank give spread near the top that a linear percentile lacks "
                 "(S52, S53; critic 3.1.6(a)); the smoke logs the return SD and the anchor hit rate, which change "
                 "nothing",
        "step_credit": "similarity-grouped step credit with a quarter of the search-level advantage's SD, never more "
                       "than half (verifier check 1; critic 6b); the anchor hit rate is logged",
        "kl": "0 (DAPO; AB-G found 0, 0.04 and 0.1 indistinguishable); direction named for any run that turns it on",
        "filtering": "keep the 75% of groups with the largest return SD (RAGEN, S47); exact-equality filtering "
                     "rarely fires on continuous returns",
        "proposals_per_step": "8 configs per LLM step (the LLM layer's prompt and decoder, about 10 steps per "
                              "budget-50 search); classical methods propose 1 per step, as the earlier arms did",
        "completion_cap": "296 tokens: a 96-token reasoning span, the 8-token forced close and 192 answer tokens for "
                          "8 configs; the Dr. GRPO token_sum_constant is the same cap",
    },
)
"""The main configuration. Reasons: the tail score and the within-group rank transform give the within-group spread
a linear percentile lacks near the top (S52, S53); groups of 16 searches with a mean baseline, at most 32 groups
kept of one draw of 40 tables; the streaming variance filter on antithetic pairs (S47); step credit at a quarter of the search-level advantage's SD, never above half (verifier check 1); KL 0
(DAPO; AB-G found 0, 0.04 and 0.1 indistinguishable) with its direction named for any run that turns it on;
truncated importance weight 2 for the sampler gap (verifier 13); 8 configs per LLM step and 1 per classical step,
completions capped at 296 tokens. The values per field are in ``reasons``."""

MAIN = MAIN_V4.algo
"""The update rule leaguetst/rl4/llm/trainer.py reads by default (objective.MAIN)."""

MAIN_V4_LEAGUE = replace(MAIN_V4, name="main_v4_league", league=LEAGUE_V4)
"""The league arm: MAIN_V4 plus rival searches from earlier checkpoints and classical baselines in every group,
scored inside the reward (league2), strength-weighted."""

MAIN_V4_UNIFORM = replace(MAIN_V4, name="main_v4_uniform_rivals", league=replace(LEAGUE_V4, rival_mode="uniform"))
"""The league's control (A5): the same pool and group, rivals drawn uniformly instead of by strength."""

MAIN_V4_SHUFFLED = replace(MAIN_V4, name="main_v4_shuffled", shuffle_rewards=True)
"""The attribution arm: rewards permuted across the batch's tables before the advantages (core.batch_advantages)."""

E4B_LIKE = Preset(
    name="e4b_like",
    reward=RewardSpec(
        score="percentile", pick_budgets=(25.0, 50.0), return_transform="group_rank", group_size=8, baseline="mean",
        min_return_sd=0.0, keep_fraction=1.0, step_credit="none", similarity=0.9, step_weight=0.0, step_cap=0.0,
        max_step_ratio=0.0, denoise=False, regret_clip=10.0, immediate=True),
    algo=AlgoSpec(
        estimator="grpo", clip_low=None, clip_high=None, inner_epochs=1, minibatches=1, std_norm=False,
        dynamic_sampling=False, flat_threshold=1e-9, aggregation="token_sum", token_sum_constant=296.0, kl=0.04,
        kl_direction="ref_policy", sampler_ratio_cap=None, lr=1e-4, warmup=0, lr_floor=1.0, schedule="constant"),
    trainer=TrainerSpec(
        lora_rank=16, lora_alpha=32, lora_dropout=0.0, grad_clip=1.0, kl_reference="base", temperature=1.0,
        max_new_tokens=296, updates=150, tables_per_update=32, oversample_tables=8, llm_proposals_per_step=8,
        classical_proposals_per_step=1, policies_per_arm=5, draw_rounds=1, train_fraction=1.0, idle_limit=IDLE_STEPS,
        classical_idle_limit=CLASSICAL_IDLE_STEPS),
    league=None,
    shuffle_rewards=False,
    reasons={"group_size": "E4b's group of 8", "baseline": "E4b's centred rank (league2.rank_advantages)",
             "score": "E4b's immediate per-step rank on observed values", "step_credit": "none in E4b",
             "kl": "E4b's k3 to the base at 0.04", "filtering": "none in E4b",
             "proposals_per_step": "MAIN_V4's, so the ablation changes the update only",
             "completion_cap": "MAIN_V4's"},
)
"""E4b's update for the ablation: one on-policy pass (ratio 1), no clip, k3 to the base at 0.04 (its gradient follows
KL(ref || pi)), E4b's immediate rank reward on observed values, no filtering, LoRA r16 alpha 32, lr 1e-4."""
