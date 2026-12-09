"""Attempt-4 gates on V (A42.13 rows 5 to 8 with the critic's E12), computed in their own process on saved adapters.

* G-RL: grpo_v3 p0's update-40 checkpoint minus its SFT start s0, terminal return paired by (table, seed), and p0's
  real-minus-permuted-feedback return: each hierarchical 95% interval (tables, then seeds) above 0.
* G-ID: per trained arm, the arm minus sft_v3 (policy i paired with student i) and the arm minus base_v3, each
  hierarchical 95% interval (policies, then tables, then seeds) above 0.
* G-FP: per LLM arm, every policy, real minus permuted feedback, the same three-level interval above 0 (tables and
  seeds for base_v3, one policy).
* G-DIV: probes.diversity_gate over the arm's searches.

Searches run under the LLM step rules (arena.step_rules) on V's Tier B surrogates (core.V_SEEDS), never on a target,
held-out or A43 table; thresholds are delta 0. ``load_policy`` turns an adapter folder into a policy (hf_policy in a
real job); the tests pass stub policies of known effect.

    python scripts/rl4_gates.py g-rl --root $ROOT --model qwen3-8b --tables <|V|> --out $ROOT/gates
    python scripts/rl4_gates.py g-id --root $ROOT --model qwen3-8b --tables <|V|> --arm grpo_v3 --out $ROOT/gates
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaguetst.rl4.analysis import hierarchical_bootstrap  # noqa: E402
from leaguetst.rl4.anonymize import identity_view  # noqa: E402
from leaguetst.rl4.arena import step_rules  # noqa: E402
from leaguetst.rl4.core import V_SEEDS  # noqa: E402
from leaguetst.rl4.env import Episode, run_search, step_seed  # noqa: E402
from leaguetst.rl4.interfaces import SearchPolicy  # noqa: E402
from leaguetst.rl4.objective import MAIN_V4, Preset  # noqa: E402
from leaguetst.rl4.probes import diversity_gate, diversity_report  # noqa: E402
from leaguetst.rl4.rewards import Scorer, score_search  # noqa: E402
from leaguetst.rl4.tables import SurrogatePrior, Table, patchtst_space, surrogate_table  # noqa: E402

Returns = dict[tuple[str, int], float]


def v_tables(n: int, space=None, prior: SurrogatePrior = SurrogatePrior()) -> list[Table]:
    """V: Tier B surrogates at the registered V seeds (2e9 onward), never drawn for training."""
    if not 0 < n <= len(V_SEEDS):
        raise ValueError(f"|V| must lie in 1..{len(V_SEEDS)}")
    grid = space if space is not None else patchtst_space()
    return [surrogate_table(grid, V_SEEDS[i], f"v-{i}", prior) for i in range(n)]


def search_returns(policy: SearchPolicy, tables: Sequence[Table], seeds: Sequence[int], preset: Preset = MAIN_V4,
                   feedback: bool = False, lookups: list | None = None) -> Returns:
    """Terminal return of one LLM search per (table, seed), real or with permuted feedback (probes' permutation)."""
    rules = step_rules("llm", preset)
    out: Returns = {}
    for table in tables:
        scorer = Scorer(table, preset.reward.score, preset.reward.regret_clip)
        for seed in seeds:
            episode = Episode(table, preset.reward.search_budget, seed, identity_view(table.space),
                              feedback_seed=step_seed(seed, 777) if feedback else None, idle_limit=rules["idle_limit"])
            run_search(policy, episode, rules["k"], step_seed(seed, 1), max_steps=rules["max_steps"])
            out[(table.table_id, int(seed))] = score_search(episode, preset.reward, scorer).terminal
            if lookups is not None:
                lookups.append((table, [c for c, *_ in episode.charges]))
    return out


def _by_table(diffs: Mapping[tuple[str, int], float]) -> dict[str, np.ndarray]:
    groups: dict[str, list[float]] = {}
    for (table, _), d in sorted(diffs.items()):
        groups.setdefault(table, []).append(d)
    return {t: np.array(v) for t, v in groups.items()}


def paired(a: Returns, b: Returns) -> dict[tuple[str, int], float]:
    keys = sorted(set(a) & set(b))
    if len(keys) != len(a) or len(keys) != len(b):
        raise ValueError("the two sets of searches are not paired by (table, seed)")
    return {k: a[k] - b[k] for k in keys}


def three_level(nested: Mapping[int, Mapping[str, np.ndarray]], resamples: int = 4000, level: float = 0.95,
                seed: int = 0) -> tuple[float, float]:
    """Percentile interval of the mean difference: resample policies, then tables within each, then seeds within each."""
    rng = np.random.default_rng(seed)
    policies = [[np.asarray(v, dtype=float) for _, v in sorted(t.items())] for _, t in sorted(nested.items())]
    stats = np.empty(resamples)
    for b in range(resamples):
        means = []
        for j in rng.integers(len(policies), size=len(policies)):
            tables = policies[j]
            means.append(np.mean([tables[i][rng.integers(len(tables[i]), size=len(tables[i]))].mean()
                                  for i in rng.integers(len(tables), size=len(tables))]))
        stats[b] = np.mean(means)
    tail = (1 - level) / 2
    low, high = np.quantile(stats, [tail, 1 - tail])
    return float(low), float(high)


def _two_level(diffs: Mapping[tuple[str, int], float], resamples: int) -> dict[str, Any]:
    low, high = hierarchical_bootstrap(list(_by_table(diffs).values()), resamples)
    return {"mean": float(np.mean(list(diffs.values()))), "interval": [low, high], "passed": low > 0}


def _nested(diffs_by_policy: Mapping[int, Mapping[tuple[str, int], float]]) -> dict[int, dict[str, np.ndarray]]:
    return {i: _by_table(d) for i, d in diffs_by_policy.items()}


def _three(diffs_by_policy: Mapping[int, Mapping[tuple[str, int], float]], resamples: int) -> dict[str, Any]:
    low, high = three_level(_nested(diffs_by_policy), resamples)
    every = [x for d in diffs_by_policy.values() for x in d.values()]
    return {"mean": float(np.mean(every)), "interval": [low, high], "passed": low > 0,
            "policy_means": {i: float(np.mean(list(d.values()))) for i, d in sorted(diffs_by_policy.items())}}


def gate_rl(p0: Returns, p0_permuted: Returns, s0: Returns, resamples: int = 4000) -> dict[str, Any]:
    """G-RL: p0 minus s0 and p0 real minus permuted, each two-level interval above 0."""
    rl, fp = _two_level(paired(p0, s0), resamples), _two_level(paired(p0, p0_permuted), resamples)
    return {"gate": "G-RL", "p0_minus_s0": rl, "real_minus_permuted": fp, "passed": rl["passed"] and fp["passed"]}


def gate_id(arm: Mapping[int, Returns], sft: Mapping[int, Returns], base: Returns, name: str,
            resamples: int = 4000) -> dict[str, Any]:
    """G-ID for one trained arm: arm minus sft_v3 (policy i with student i) and arm minus base_v3, three-level."""
    if set(arm) != set(sft):
        raise ValueError("policy i of the arm must be paired with SFT student i")
    vs_sft = _three({i: paired(arm[i], sft[i]) for i in arm}, resamples)
    vs_base = _three({i: paired(arm[i], base) for i in arm}, resamples)
    return {"gate": "G-ID", "arm": name, "minus_sft": vs_sft, "minus_base": vs_base,
            "passed": vs_sft["passed"] and vs_base["passed"]}


def gate_fp(real: Mapping[int, Returns], permuted: Mapping[int, Returns], name: str,
            resamples: int = 4000) -> dict[str, Any]:
    """G-FP for one LLM arm: every policy's real minus permuted feedback, three-level (two-level for one policy)."""
    diffs = {i: paired(real[i], permuted[i]) for i in real}
    out = _three(diffs, resamples) if len(diffs) > 1 else _two_level(next(iter(diffs.values())), resamples)
    return {"gate": "G-FP", "arm": name, **out}


def gate_div(lookups: Sequence[tuple[Table, Sequence[str]]], name: str) -> dict[str, Any]:
    """G-DIV for one LLM arm over its searches' charged configs (probes.diversity_gate)."""
    by_table: dict[str, tuple[Table, list]] = {}
    for table, charged in lookups:
        by_table.setdefault(table.table_id, (table, []))[1].append(list(charged))
    reports = [diversity_report(table, runs) for table, runs in by_table.values()]
    return {"gate": "G-DIV", "arm": name, **dict(diversity_gate(reports).__dict__)}


def policies_of(root: Path, arm: str, load_policy: Callable[[Path], SearchPolicy], update: int | None = None
                ) -> dict[int, SearchPolicy]:
    """Saved adapters of an arm (artifacts layout): the final checkpoint, or the one at ``update``."""
    from leaguetst.rl4.llm import artifacts

    out = {}
    for i in range(artifacts.N_POLICIES):
        folder = artifacts.policy_dir(root, arm, i)
        if arm == artifacts.SFT_ARM:
            chosen = folder
        else:
            checkpoints = sorted((folder / "checkpoints").glob("update_*"))
            if not checkpoints:
                continue
            chosen = folder / "checkpoints" / f"update_{update:04d}" if update is not None else checkpoints[-1]
        if not artifacts.verify_checkpoint(chosen):
            raise ValueError(f"{chosen}: adapter sha256 differs from its checkpoint record")
        out[i] = load_policy(chosen / "adapter")
    return out


def main(argv=None) -> dict[str, Any]:
    from leaguetst.rl4.llm import artifacts
    from leaguetst.rl4.llm.policy import hf_policy

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("gate", choices=("g-rl", "g-id"))
    p.add_argument("--root", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--tables", type=int, required=True, help="|V|")
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--arm", default="grpo_v3")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    root, seeds, tables = Path(args.root), list(range(args.seeds)), v_tables(args.tables)

    def load(path):
        return hf_policy(args.model, device=args.device, adapter_path=path)

    if args.gate == "g-rl":
        p0 = policies_of(root, "grpo_v3", load, update=40)[0]
        s0 = policies_of(root, artifacts.SFT_ARM, load)[0]
        result = gate_rl(search_returns(p0, tables, seeds), search_returns(p0, tables, seeds, feedback=True),
                         search_returns(s0, tables, seeds))
    else:
        arm, sft = policies_of(root, args.arm, load), policies_of(root, artifacts.SFT_ARM, load)
        base = hf_policy(args.model, device=args.device)
        real, perm, looked = {}, {}, []
        for i, policy in arm.items():
            real[i] = search_returns(policy, tables, seeds, lookups=looked)
            perm[i] = search_returns(policy, tables, seeds, feedback=True)
        result = {"g_id": gate_id(real, {i: search_returns(sft[i], tables, seeds) for i in arm},
                                  search_returns(base, tables, seeds), args.arm),
                  "g_fp": gate_fp(real, perm, args.arm), "g_div": gate_div(looked, args.arm)}
    result.update({"git_hash": artifacts.git_hash(), "venue": artifacts.venue(), "tables": args.tables,
                   "seeds": args.seeds})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.gate}_{args.arm}.json").write_text(json.dumps(result, indent=1, default=str))
    return result


if __name__ == "__main__":
    main()
