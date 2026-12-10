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
    python scripts/rl4_gates.py g-id --root $ROOT --model qwen3-8b --tables <|V|> --arm sft_v3 --out $ROOT/gates

V's search seeds are 900 to 903. Each policy's real and permuted searches run once (search_store) and every gate reads
them: G-RL (p0 at update 40, its permuted run, s0), and per LLM arm G-FP and G-DIV, plus G-ID for the trained arms
against the same sft_v3 and base_v3 searches; that is A42.14's 3 + 2 x 24 search sets per V table and seed. A policy
is gated only on its final checkpoint after DONE.json; failed or unfinished policies are recorded, not gated. One
base model is loaded per job and every adapter is switched in by name (load_policies).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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


def v_set(n: int, bundle: str | Path | None = None, manifest: str | Path | None = None) -> list[Table]:
    """A42.5's V: every HPO-B v3 meta-validation table in the training bundle's v.json (checked against the committed
    bundle manifest and run through the venue's BundleGuard, as training tables are) and ``n`` Tier B surrogates over
    the PatchTST space at V's seeds."""
    tier_a: list[Table] = []
    if bundle:
        from leaguetst.rl4.core import bundle_guard
        from leaguetst.rl4.tablefile import bundle_v

        tier_a, _ = bundle_v(bundle, manifest)
        bundle_guard(str(bundle), str(manifest) if manifest else None).check(tier_a)
    return tier_a + v_tables(n)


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


V_SEARCH_SEEDS = (900, 901, 902, 903)
"""V's registered search seeds (A42.5)."""
GATE_ARMS = ("grpo_v3", "league_v3", "uniform_v3", "shuffled_v3", "sft_v3", "base_v3")
"""Every LLM arm G-FP and G-DIV read (A42.13 rows 7 and 8); base_v3 is the untrained base, one policy."""


def adapter_paths(root: Path, arm: str, update: int | None = None,
                  log: Path | None = None) -> tuple[dict[int, Path], dict[int, str]]:
    """(verified adapter folders, status per policy index) of an arm. A trained policy is gated on its final checkpoint
    only once DONE.json exists (the update count from its summary); a FAILED.json policy, one not finished, or one
    whose job chain has a line in the firewall log (``log``, default root/firewall.log, the jobs' LEAGUETST_FIREWALL_LOG;
    a breach in its last link may not have failed it) is left out and its status recorded, for the registered rule to
    treat. ``update`` (G-RL) takes that checkpoint of a policy that has not failed."""
    from leaguetst.rl4.llm import artifacts
    from leaguetst.rl4.llm.firewall import breaches_of

    log = Path(log) if log is not None else Path(root) / "firewall.log"
    paths, status = {}, {}
    for i in range(artifacts.N_POLICIES):
        folder = artifacts.policy_dir(root, arm, i)
        tag = f"attempt4-sft-s{i}" if arm == artifacts.SFT_ARM else f"attempt4-{arm}-p{i}"
        if breaches_of(log, tag):
            status[i] = "firewall breach"
            continue
        if arm == artifacts.SFT_ARM:
            chosen = folder
            if not (folder / "checkpoint.json").exists():
                status[i] = "missing"
                continue
        else:
            if not folder.exists():
                status[i] = "missing"
                continue
            if (folder / "FAILED.json").exists():
                status[i] = "failed"
                continue
            if update is None:
                if not (folder / "DONE.json").exists():
                    status[i] = "not finished"
                    continue
                final = json.loads((folder / "summary.json").read_text())["updates"]
                chosen = folder / "checkpoints" / f"update_{final:04d}"
            else:
                chosen = folder / "checkpoints" / f"update_{update:04d}"
            if not (chosen / "checkpoint.json").exists():
                status[i] = "missing checkpoint"
                continue
        if not artifacts.verify_checkpoint(chosen):
            raise ValueError(f"{chosen}: adapter sha256 differs from its checkpoint record")
        paths[i], status[i] = chosen / "adapter", "gated"
    return paths, status


def store_key(name: str, adapter: str, tables: Sequence[Table], seeds: Sequence[int], preset: Preset) -> str:
    """What a stored search set is a function of: the policy, its adapter's sha256 (or the base model), the V tables'
    content digests, the search seeds and the preset."""
    body = {"policy": name, "adapter": adapter, "tables": [t.content_digest() for t in tables],
            "seeds": [int(s) for s in seeds], "preset": repr(preset)}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def publish(path: Path, text: str) -> str:
    """Write ``text`` to ``path`` atomically and only if no other job has (a hard link of a finished temporary file;
    the first writer wins); returns what ``path`` holds."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    try:
        os.link(tmp, path)
    except FileExistsError:
        pass
    finally:
        tmp.unlink()
    return path.read_text()


def search_store(policies: Mapping[str, SearchPolicy], tables: Sequence[Table], seeds: Sequence[int], folder: Path,
                 preset: Preset = MAIN_V4, adapters: Mapping[str, str] | None = None) -> dict[str, dict[str, Any]]:
    """Each policy's real and permuted-feedback searches, run once per (policy, adapter, tables, seeds, preset) and
    saved under ``folder`` by store_key; G-RL, G-ID, G-FP and G-DIV all read these same searches (A42.14). A set is
    published atomically with the first writer winning, so two gate jobs never leave two different sets."""
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, policy in policies.items():
        key = store_key(name, (adapters or {}).get(name, name), tables, seeds, preset)
        path = folder / f"{name.replace('/', '_')}-{key[:16]}.json"
        if not path.exists():
            looked: list = []
            real = search_returns(policy, tables, seeds, preset, lookups=looked)
            permuted = search_returns(policy, tables, seeds, preset, feedback=True)
            publish(path, json.dumps({"key": key, "real": {f"{t}|{k}": v for (t, k), v in real.items()},
                                      "permuted": {f"{t}|{k}": v for (t, k), v in permuted.items()},
                                      "lookups": [[t.table_id, list(c)] for t, c in looked]}))
        body = json.loads(path.read_text())
        if body.get("key") != key:
            raise ValueError(f"{path}: the stored searches were run for another policy, adapter, tables or seeds")
        out[name] = {kind: {(k.split("|")[0], int(k.split("|")[1])): v for k, v in body[kind].items()}
                     for kind in ("real", "permuted")}
        out[name]["lookups"] = body["lookups"]
    return out


def adapter_keys(adapters: Mapping[str, Path | None], model_key: str) -> dict[str, str]:
    """Each policy's adapter sha256 from its checkpoint record, or the base model's key."""
    return {name: (json.loads((Path(path).parent / "checkpoint.json").read_text())["adapter_sha256"]
                   if path is not None else f"base:{model_key}") for name, path in adapters.items()}


def load_policies(model_key: str, adapters: Mapping[str, Path | None], backend: str = "vllm", device: str = "cuda",
                  reasoning: int = 96, loaded=None) -> dict[str, SearchPolicy]:
    """One base model with every adapter loaded by name and switched per request (None: the base itself), never one
    8B copy per adapter; the registered prompt and decoder."""
    from leaguetst.rl4.llm import models
    from leaguetst.rl4.llm.generate import DecodeSpec, Generator, HFBackend
    from leaguetst.rl4.llm.policy import LLMPolicy, attach_adapter, vllm_policies
    from leaguetst.rl4.llm.prompt import PromptSpec

    spec = models.get(model_key)
    prompt = PromptSpec(reasoning_tokens=reasoning)
    decode = DecodeSpec.capped(MAIN_V4.trainer.max_new_tokens, reasoning, MAIN_V4.trainer.temperature)
    if backend == "vllm":
        return vllm_policies(model_key, dict(adapters), prompt_spec=prompt, decode=decode,
                             max_loras=max(1, sum(v is not None for v in adapters.values())))
    tok, model = loaded or models.load_hf(model_key, device=device)
    named = [(n, path) for n, path in adapters.items() if path is not None]
    for j, (name, path) in enumerate(named):
        if j == 0:
            model = attach_adapter(model, spec, name, path, trainable=False)
        else:
            model.load_adapter(str(path), adapter_name=name, is_trainable=False)
    generator = Generator(HFBackend(tok, model, device=device, end_tokens=(spec.end_token,)), decode, label=model_key)
    return {name: LLMPolicy(name, generator, prompt, spec.chat_kwargs, name if path is not None else None)
            for name, path in adapters.items()}


def main(argv=None) -> dict[str, Any]:
    from leaguetst.rl4.llm import artifacts

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("gate", choices=("g-rl", "g-id"))
    p.add_argument("--root", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--tables", type=int, required=True, help="|V|")
    p.add_argument("--arm", default="grpo_v3", choices=GATE_ARMS)
    p.add_argument("--backend", default="vllm", choices=("vllm", "hf"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    p.add_argument("--bundle", default=None, help="the training bundle: V's HPO-B meta-validation tables (v.json)")
    p.add_argument("--bundle-manifest", default=None)
    args = p.parse_args(argv)
    root, seeds, out = Path(args.root), list(V_SEARCH_SEEDS), Path(args.out)
    tables = v_set(args.tables, args.bundle, args.bundle_manifest)
    by_id = {t.table_id: t for t in tables}
    if args.gate == "g-rl":
        p0, status = adapter_paths(root, "grpo_v3", update=40)
        s0, _ = adapter_paths(root, artifacts.SFT_ARM)
        if 0 not in p0 or 0 not in s0:
            raise SystemExit(f"G-RL fails: grpo_v3 p0 at update 40 or s0 is not available ({status.get(0)})")
        pol = load_policies(args.model, {"grpo_v3/p0@40": p0[0], "sft_v3/s0": s0[0]}, args.backend, args.device)
        store = search_store(pol, tables, seeds, out / "searches",
                             adapters=adapter_keys({"grpo_v3/p0@40": p0[0], "sft_v3/s0": s0[0]}, args.model))
        result = gate_rl(store["grpo_v3/p0@40"]["real"], store["grpo_v3/p0@40"]["permuted"], store["sft_v3/s0"]["real"])
    else:
        if args.arm == "base_v3":
            names, status = {"base_v3/0": None}, {0: "gated"}
        else:
            found, status = adapter_paths(root, args.arm)
            names = {f"{args.arm}/{i}": q for i, q in found.items()}
        sft, _ = adapter_paths(root, artifacts.SFT_ARM)
        extra = {f"sft_v3/{i}": q for i, q in sft.items()} if args.arm not in ("sft_v3", "base_v3") else {}
        pol = load_policies(args.model, {**names, **extra, "base_v3/0": None}, args.backend, args.device)
        store = search_store(pol, tables, seeds, out / "searches",
                             adapters=adapter_keys({**names, **extra, "base_v3/0": None}, args.model))
        index = {int(n.split("/")[1]): n for n in names}
        real = {i: store[n]["real"] for i, n in index.items()}
        permuted = {i: store[n]["permuted"] for i, n in index.items()}
        looked = [(by_id[t], c) for n in names for t, c in store[n]["lookups"]]
        result = {"policies": status, "g_fp": gate_fp(real, permuted, args.arm), "g_div": gate_div(looked, args.arm)}
        if args.arm not in ("sft_v3", "base_v3"):
            result["g_id"] = gate_id(real, {i: store[f"sft_v3/{i}"]["real"] for i in index},
                                     store["base_v3/0"]["real"], args.arm)
    result.update({"git_hash": artifacts.git_hash(), "venue": artifacts.venue(), "tables": args.tables,
                   "search_seeds": seeds})
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.gate}_{args.arm}.json").write_text(json.dumps(result, indent=1, default=str))
    return result


if __name__ == "__main__":
    main()
