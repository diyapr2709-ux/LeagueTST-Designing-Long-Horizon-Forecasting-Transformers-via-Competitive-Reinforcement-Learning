"""Test-only stand-ins for the RL core's objective (developer A owns leaguetst.rl4.objective).

The functions mirror the prototype's objective.py (scratch design, section
13) with the signatures leaguetst.rl4.llm.trainer calls; the trainer tests
pass this module explicitly, so they never depend on whether the real module
exists yet.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class AlgoSpec:
    estimator: str = "grpo"
    clip_low: float | None = 0.2
    clip_high: float | None = 0.28
    inner_epochs: int = 1
    minibatches: int = 2
    std_norm: bool = False
    dynamic_sampling: bool = True
    flat_threshold: float = 1e-9
    aggregation: str = "token_sum"
    kl: float = 0.0
    baseline_decay: float = 0.9
    warmup: int = 0
    lr_floor: float = 0.1


def is_flat(returns: Sequence[float], threshold: float) -> bool:
    r = np.asarray(returns, dtype=float)
    return len(r) < 2 or float(r.max() - r.min()) <= threshold


def group_advantages(returns, estimator, std_norm=False, baseline=None, eps=1e-8):
    r = np.asarray(returns, dtype=float)
    if estimator == "grpo":
        adv = r - r.mean()
    elif estimator == "rloo":
        adv = (r - r.mean()) * len(r) / (len(r) - 1)
    else:
        adv = r - (r.mean() if baseline is None else baseline)
    if std_norm and len(r) > 1:
        adv = adv / (r.std() + eps)
    return adv


def clipped_weights(new_logp, old_logp, advantages, clip_low, clip_high):
    adv = np.asarray(advantages, dtype=float)
    ratio = np.exp(np.asarray(new_logp, dtype=float) - np.asarray(old_logp, dtype=float))
    if clip_low is None:
        active = np.ones_like(ratio, dtype=bool)
    else:
        active = ((adv >= 0) & (ratio <= 1.0 + clip_high)) | ((adv < 0) & (ratio >= 1.0 - clip_low))
    weights = np.where(active, adv * ratio, 0.0)
    return weights, {"clip_fraction": float(1.0 - active.mean()) if len(adv) else 0.0,
                     "ratio_max": float(ratio.max()) if len(adv) else 1.0}


def kl_weights(new_logp, ref_logp, beta):
    d = np.clip(np.asarray(ref_logp, dtype=float) - np.asarray(new_logp, dtype=float), -20, 20)
    k3 = np.exp(d) - d - 1.0
    return -beta * (1.0 - np.exp(d)), float(k3.mean()) if len(d) else 0.0


def token_scale(lengths, aggregation, constant):
    n = np.asarray(lengths, dtype=float)
    if aggregation == "token_sum":
        return np.full_like(n, 1.0 / constant)
    if aggregation == "token_mean":
        return np.full_like(n, 1.0 / max(n.sum(), 1.0))
    return 1.0 / (np.maximum(n, 1.0) * len(n))


def lr_at(update, total, warmup, floor):
    if update < warmup:
        return (update + 1) / warmup
    progress = (update - warmup) / max(1, total - warmup)
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
