"""Probes of what a policy does with its feedback, on training-side or validation tables only (never a target).

* ``feedback_permutation_gate`` (lit-scout change 1, S18): each (table, search seed) is searched twice by the same
  policy with the same sampling seeds, once with its real history and once with the observed values permuted among
  the lookups in its history (a fresh permutation per step; the oracle and the pick use the real values). A policy
  that reads its feedback loses return under permutation. The gate passes when the hierarchical 95% interval
  (tables, then seeds) of real minus permuted return lies above ``delta``.
* ``first_proposal_prior``: the mean percentile of the policy's first proposals (empty history, or only the common
  first configuration) minus the table's uniform mean: a prior the policy brings from elsewhere (contamination).
* ``diversity_report`` (caveat C11): per field, the share of an arm's lookups holding each value against the
  table's own share of that value, and the entropy ratio; a policy that collapses onto one field value (which K3
  cannot detect) fails ``diversity_gate``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from leaguetst.eval.paired import paired_permutation_test
from leaguetst.rl4.analysis import hierarchical_bootstrap
from leaguetst.rl4.anonymize import make_view
from leaguetst.rl4.env import Episode, run_search, step_seed
from leaguetst.rl4.interfaces import SearchPolicy
from leaguetst.rl4.rewards import RewardSpec, Scorer, score_search
from leaguetst.rl4.tables import Table


@dataclass
class GateResult:
    name: str
    passed: bool
    mean: float
    low: float
    high: float
    p: float
    n: int
    detail: dict[str, Any] = field(default_factory=dict)


def _refuse_targets(tables: Sequence[Table]) -> None:
    for t in tables:
        if t.provenance.tier == "target":
            raise ValueError(f"{t.table_id} is a deployment target; probes run on training-side tables only")


def feedback_permutation_gate(policy: SearchPolicy, tables: Sequence[Table], search_seeds: Sequence[int],
                              spec: RewardSpec, k: int = 1, delta: float = 0.0, view: str = "named",
                              first: Mapping[str, Mapping[str, Any]] | None = None, resamples: int = 4000,
                              kind: str = "classical", preset: Any = None) -> GateResult:
    """Real minus permuted-feedback terminal return, paired by (table, search seed); searches run under
    arena.step_rules(kind, preset)."""
    from leaguetst.rl4.arena import step_rules

    _refuse_targets(tables)
    rules = step_rules(kind, preset)
    cap = {"max_steps": rules["max_steps"]} if rules["max_steps"] else {}
    k = rules["k"] if rules["k"] is not None else k
    real, permuted, blocks = [], [], []
    for t in tables:
        scorer = Scorer(t, spec.score, spec.regret_clip)
        drops = []
        for seed in search_seeds:
            out = []
            for feedback in (None, step_seed(seed, 777)):
                episode = Episode(t, spec.search_budget, seed, make_view(view, t.space), feedback_seed=feedback,
                                  first=(first or {}).get(t.table_id), idle_limit=rules["idle_limit"])
                run_search(policy, episode, k, step_seed(seed, 1), **cap)
                out.append(score_search(episode, spec, scorer).terminal)
            real.append(out[0])
            permuted.append(out[1])
            drops.append(out[0] - out[1])
        blocks.append(np.array(drops))
    d = np.array(real) - np.array(permuted)
    low, high = hierarchical_bootstrap(blocks, resamples)
    p = paired_permutation_test(real, permuted)["p"] if len(d) >= 2 and np.any(d != 0) else 1.0
    return GateResult("feedback_permutation", bool(low > delta), float(d.mean()), low, high, float(p), len(d),
                      {"real_mean": float(np.mean(real)), "permuted_mean": float(np.mean(permuted)), "delta": delta})


def first_proposal_prior(policy: SearchPolicy, tables: Sequence[Table], search_seeds: Sequence[int], k: int = 1,
                         view: str = "named", first: Mapping[str, Mapping[str, Any]] | None = None,
                         resamples: int = 4000) -> GateResult:
    """Mean percentile of the first step's proposals minus the table's uniform mean (descriptive; passed is
    whether the interval excludes 0, i.e. whether a prior is visible)."""
    _refuse_targets(tables)
    blocks = []
    for t in tables:
        scorer = Scorer(t, "percentile")
        excess = []
        for seed in search_seeds:
            episode = Episode(t, 1e9, seed, make_view(view, t.space), first=(first or {}).get(t.table_id))
            obs = episode.observation()
            out = policy.step(obs, k, step_seed(seed, 0))
            scores = []
            for proposal in list(out.proposals)[:k]:
                real = episode.view.to_real(proposal)
                cid = t.space.to_id(real) if real is not None else None
                if cid is not None:
                    scores.append(scorer.score(t.true_value(cid)))
            if scores:
                excess.append(float(np.mean(scores)) - scorer.mean)
        if excess:
            blocks.append(np.array(excess))
    if not blocks:
        raise ValueError("no valid first proposal")
    allv = np.concatenate(blocks)
    low, high = hierarchical_bootstrap(blocks, resamples)
    return GateResult("first_proposal_prior", bool(low > 0 or high < 0), float(allv.mean()), low, high, float("nan"),
                      len(allv))


def _entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def diversity_report(table: Table, lookups: Sequence[Sequence[str]]) -> dict[str, Any]:
    """Per field: the lookups' share of each value minus the table's share, and their entropy over the table's.

    ``lookups`` holds, per search, the config ids it charged. ``distinct_share`` is distinct configs over lookups
    across the searches (low when every search charges the same configs).
    """
    all_cids = [c for run in lookups for c in run]
    if not all_cids:
        raise ValueError("no lookups")
    out: dict[str, Any] = {"lookups": len(all_cids), "distinct_share": len(set(all_cids)) / len(all_cids), "fields": {}}
    worst_excess, worst_ratio = 0.0, math.inf
    for f in table.space.fields:
        size = len(table.space.domains[f])
        if size < 2:
            continue
        base = np.bincount(table.space.index[f], minlength=size) / len(table.space)
        idx = np.array([table.space.index[f][table.space.position[c]] for c in all_cids])
        share = np.bincount(idx, minlength=size) / len(idx)
        excess = float(np.max(share - base))
        ratio = _entropy(share) / _entropy(base) if _entropy(base) > 0 else 1.0
        out["fields"][f] = {"share": share.tolist(), "table_share": base.tolist(), "excess": excess, "entropy_ratio": ratio}
        worst_excess, worst_ratio = max(worst_excess, excess), min(worst_ratio, ratio)
    out["max_excess"], out["min_entropy_ratio"] = worst_excess, worst_ratio
    return out


def diversity_gate(reports: Sequence[Mapping[str, Any]], max_excess: float = 0.35, min_entropy_ratio: float = 0.5,
                   min_distinct: float = 0.2) -> GateResult:
    """Fails when, averaged over tables, some field's lookups sit on one value far above the table's share, the
    entropy collapses, or the searches charge the same few configs."""
    excess = float(np.mean([r["max_excess"] for r in reports]))
    ratio = float(np.mean([r["min_entropy_ratio"] for r in reports]))
    distinct = float(np.mean([r["distinct_share"] for r in reports]))
    passed = excess < max_excess and ratio > min_entropy_ratio and distinct > min_distinct
    return GateResult("diversity", passed, excess, float("nan"), float("nan"), float("nan"), len(reports),
                      {"entropy_ratio": ratio, "distinct_share": distinct, "max_excess_limit": max_excess,
                       "min_entropy_ratio": min_entropy_ratio, "min_distinct": min_distinct})
