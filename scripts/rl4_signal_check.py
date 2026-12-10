"""Descriptive CPU diagnostics of the RL signal: MAIN_V4 against E4B_LIKE on the same tables and searches.

Synthetic and surrogate tables only (Tier B generators, fixed seeds); no ledger, no data/, no GPU. This is evidence
for the registration's design choice, not a claim about the LLM or the targets.

For each preset, on the same searches (an evidence-following toy policy, 16 searches per table sharing the oracle's
seed draws), it reports:

* return_spread: the median within-group SD of the quantity the advantage is built from (MAIN_V4: the terminal
  return; E4B_LIKE: the immediate reward of the steps at one step index);
* signal_share: the share of groups (MAIN_V4) or step groups (E4B_LIKE) whose advantages are not all zero after
  the preset's filtering;
* advantage_snr: on 64-config tables searched again and again, for each first-step action (the first config
  proposed), |mean advantage| over the SD of its advantage across the rollouts that took it (SD floored at 1e-3 of
  the advantages' overall SD), the median over actions seen at least 4 times, and advantage_constant_share, the
  share of those actions whose advantage never varies: whether the same action gets the same update;
* step_credit_share: mean |step credit| over mean |total advantage| per step (E4B_LIKE: all of it is per-step);
* advantage_quality_corr: the Spearman correlation, within groups, between a search's mean advantage over its
  steps and minus its true terminal regret (the pick's regret at the largest budget, by the table's true values);
* trained_minus_untrained and trained_minus_shuffled: toy policies trained under each preset (and under it with
  rewards shuffled across tables), evaluated on 60 common tables and search seeds; the mean paired difference of
  the tail score of the pick, with a 95% bootstrap interval over tables. Toy learning rate 1.0 for both presets
  (the presets' learning rates are for LoRA), everything else as registered.

Usage: python scripts/rl4_signal_check.py [--out PATH] [--quick]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from leaguetst.eval.paired import paired_bootstrap  # noqa: E402
from leaguetst.rl4 import guard as G  # noqa: E402
from leaguetst.rl4 import tables as T  # noqa: E402
from leaguetst.rl4.arena import Arm, run_arena  # noqa: E402
from leaguetst.rl4.env import Episode, run_search  # noqa: E402
from leaguetst.rl4.objective import E4B_LIKE, MAIN_V4, Preset  # noqa: E402
from leaguetst.rl4.rewards import Group, Scorer, batch_advantages, score_search, search_advantages  # noqa: E402
from leaguetst.rl4.toy import ToyPolicy, train_toy  # noqa: E402

DEFAULT_OUT = Path("/private/tmp/claude-501/s/446197880188/scratchpad/rl4_signal_check.json")
SPACE = T.Space.product({f: [0, 1, 2, 3] for f in "abcde"})
SMALL = T.Space.product({f: [0, 1, 2, 3] for f in "abc"})
PRIOR = T.SurrogatePrior(noise_to_signal=(0.02, 0.3), epochs=(10, 30), seeds=(1, 3))
BUDGETS = (4.0, 8.0)
GROUP = 16


def _spec(preset: Preset):
    return replace(preset.reward, pick_budgets=BUDGETS, group_size=GROUP)


def _spearman(a, b) -> float:
    def ranks(x):
        order = np.argsort(np.argsort(x, kind="stable"), kind="stable")
        return order.astype(float)
    ra, rb = ranks(np.asarray(a)), ranks(np.asarray(b))
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def _groups(tables, policy, seed):
    """Per table: the episodes of GROUP searches with one oracle seed."""
    out = []
    for t, table in enumerate(tables):
        episodes = []
        for j in range(GROUP):
            episode = Episode(table, max(BUDGETS), seed + t)
            run_search(policy, episode, 4, 10_000 * seed + 100 * t + j)
            episodes.append(episode)
        out.append(episodes)
    return out


def _per_preset(preset: Preset, groups) -> dict:
    spec = _spec(preset)
    scored = [Group(eps[0].table.table_id, [score_search(e, spec, Scorer(e.table, spec.score, spec.regret_clip))
                                            for e in eps]) for eps in groups]
    out = batch_advantages(scored, spec)
    spreads, carrying, credit_abs, total_abs, corrs = [], [], [], [], []
    for g, eps, adv, kept in zip(scored, groups, out.advantages, out.kept):
        if spec.immediate:
            depth = max(len(s.immediate) for s in g.own)
            for t in range(depth):
                vals = [s.immediate[t] for s in g.own if t < len(s.immediate) and np.isfinite(s.immediate[t])]
                if len(vals) >= 2:
                    spreads.append(float(np.std(vals)))
                col = [a[t] for a in adv if t < len(a)]
                carrying.append(bool(np.any(np.abs(col) > 0)))
            credit_abs += [abs(x) for a in adv for x in a]
            total_abs += [abs(x) for a in adv for x in a]
        else:
            spreads.append(float(np.std([s.terminal for s in g.own])))
            carrying.append(bool(kept and any(abs(x) > 0 for a in adv for x in a)))
            if kept:
                search = search_advantages(g, spec)
                for i, a in enumerate(adv):
                    credit_abs += [abs(x - search[i]) for x in a]
                    total_abs += [abs(x) for x in a]
        if kept and adv and all(adv):
            means = [float(np.mean(a)) for a in adv]
            table = eps[0].table
            regret = [table.true_value(e.pick(max(BUDGETS))) - table.best_true if e.pick(max(BUDGETS)) else np.inf
                      for e in eps]
            corrs.append(_spearman(means, [-r for r in regret]))
    corrs = [c for c in corrs if np.isfinite(c)]
    return {"return_spread_median_sd": float(np.median(spreads)) if spreads else 0.0,
            "signal_share": float(np.mean(carrying)) if carrying else 0.0,
            "step_credit_share": float(np.mean(credit_abs) / np.mean(total_abs)) if total_abs and np.mean(total_abs) > 0 else 0.0,
            "advantage_quality_corr_mean": float(np.mean(corrs)) if corrs else float("nan"),
            "advantage_quality_corr_groups": len(corrs), "diagnostics": out.diagnostics}


def _snr(preset: Preset, tables, rollouts: int) -> tuple[float, float]:
    """(median over first-step actions seen 4+ times of |mean advantage| over its SD across rollouts, the share of
    those actions whose advantage never varies); SDs are floored at 1e-3 of the advantages' overall SD."""
    spec = _spec(preset)
    stats, every = [], []
    policy = ToyPolicy((4, 4, 4), w=1.0)
    for t, table in enumerate(tables):
        by_action: dict[str, list[float]] = {}
        scorer = Scorer(table, spec.score, spec.regret_clip)
        for r in range(rollouts):
            episodes = []
            for j in range(GROUP):
                episode = Episode(table, max(BUDGETS), 500 + t)
                run_search(policy, episode, 1, 7_000_000 + 10_000 * t + 100 * r + j)
                episodes.append(episode)
            group = Group(table.table_id, [score_search(e, spec, scorer) for e in episodes])
            adv = batch_advantages([group], replace(spec, keep_fraction=1.0, min_return_sd=0.0)).advantages[0]
            for e, a in zip(episodes, adv):
                first = e.records[0].cids[0] if e.records and e.records[0].cids else None
                if first is not None and a:
                    by_action.setdefault(first, []).append(a[0])
        for values in by_action.values():
            every += values
            if len(values) >= 4:
                stats.append((abs(float(np.mean(values))), float(np.std(values))))
    if not stats:
        return float("nan"), float("nan")
    floor = 1e-3 * float(np.std(every))
    ratios = [m / max(sd, floor) for m, sd in stats]
    return float(np.median(ratios)), float(np.mean([sd < floor for _, sd in stats]))


def _toy_gaps(preset: Preset, guard, updates: int, train_tables: int, evals) -> dict:
    toy = replace(preset, reward=replace(preset.reward, pick_budgets=BUDGETS),
                  algo=replace(preset.algo, lr=1.0, token_sum_constant=4.0, warmup=0, schedule="constant"))

    def make(u):
        return [T.surrogate_table(SPACE, 20_000 + 32 * u + i, f"tr{u}-{i}", PRIOR) for i in range(train_tables)]

    trained, shuffled = ToyPolicy((4,) * 5), ToyPolicy((4,) * 5)
    train_toy(trained, make, toy, updates, guard, seed=1, k=4)
    train_toy(shuffled, make, replace(toy, shuffle_rewards=True), updates, guard, seed=1, k=4)
    res = run_arena([Arm("trained", [trained], k=4, kind="harness"), Arm("shuffled", [shuffled], k=4, kind="harness"),
                     Arm("untrained", [ToyPolicy((4,) * 5)], k=4, kind="harness")], evals, [1], BUDGETS)
    by_id = {t.table_id: t for t in evals}
    values: dict[str, list[float]] = {}
    for run in res.runs:
        table = by_id[run.table_id]
        scorer = Scorer(table, "tail")
        values.setdefault(run.arm, []).append(float(np.mean([scorer.score(table.true_value(c)) if c else scorer.mean
                                                             for c in run.picks.values()])))
    out = {}
    for name, other in (("trained_minus_untrained", "untrained"), ("trained_minus_shuffled", "shuffled")):
        boot = paired_bootstrap(values["trained"], values[other])
        out[name] = {"mean": boot["mean_diff"], "low": boot["low"], "high": boot["high"], "n": boot["n"]}
    out["evidence_weight_w"] = trained.w.tolist()
    return out


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--quick", action="store_true", help="fewer tables and updates (a smoke run of the script)")
    args = parser.parse_args(argv)
    start = time.time()
    n_tables, rollouts, updates, train_tables, n_evals = (4, 4, 2, 3, 12) if args.quick else (12, 12, 10, 6, 60)
    guard = G.HeldOutGuard.default(G.ProvenanceAllowlist())
    tables = [T.surrogate_table(SPACE, 1_000 + i, f"sig{i}", PRIOR) for i in range(n_tables)]
    small = [T.surrogate_table(SMALL, 2_000 + i, f"snr{i}", PRIOR) for i in range(max(2, n_tables // 2))]
    evals = [T.surrogate_table(SPACE, 90_000 + i, f"ev{i}", PRIOR) for i in range(n_evals)]
    guard.check(tables + small + evals)
    groups = _groups(tables, ToyPolicy((4,) * 5, w=1.0), seed=3)
    notes = ("advantage_snr measures how consistently one first-step action is paid across rollouts; an immediate "
             "per-step reward (E4B_LIKE) maximises it by construction because it pays the action, not the search, "
             "which is E4b's failure mode; advantage_quality_corr is the measure of whether the update follows the "
             "search's true outcome.")
    report = {"label": "descriptive (CPU diagnostics on surrogate tables; not a claim)", "notes": notes, "group_size": GROUP,
              "budgets": BUDGETS, "tables": n_tables, "snr_tables": len(small), "snr_rollouts": rollouts,
              "toy_updates": updates, "eval_tables": n_evals, "presets": {}}
    for preset in (MAIN_V4, E4B_LIKE):
        row = _per_preset(preset, groups)
        row["advantage_snr"], row["advantage_constant_share"] = _snr(preset, small, rollouts)
        row.update(_toy_gaps(preset, guard, updates, train_tables, evals))
        report["presets"][preset.name] = row
    report["seconds"] = time.time() - start
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, sort_keys=True, default=float) + "\n")
    keys = ("return_spread_median_sd", "signal_share", "advantage_snr", "advantage_constant_share", "step_credit_share",
            "advantage_quality_corr_mean")
    print(f"{'metric':<34}" + "".join(f"{name:>18}" for name in report["presets"]))
    for key in keys:
        print(f"{key:<34}" + "".join(f"{row[key]:>18.4f}" for row in report["presets"].values()))
    for key in ("trained_minus_untrained", "trained_minus_shuffled"):
        cells = [f"{r[key]['mean']:+.3f} [{r[key]['low']:+.3f}, {r[key]['high']:+.3f}]" for r in report["presets"].values()]
        print(f"{key:<34}" + "".join(f"{c:>26}" for c in cells))
    print(f"written {args.out} ({report['seconds']:.0f} s); descriptive, not a claim")
    return report


if __name__ == "__main__":
    main()
