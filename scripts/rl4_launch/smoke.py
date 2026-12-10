"""G-S, the smoke of A42.13 row 2 (with W2, W3, W9): one job per card type, in bfloat16, writing every [MEASURE] input.

On the RL core's Tier B surrogates at the registered sizes per table (16 searches, k 8, budget 50, reasoning 96,
answer 192) on 2 tables instead of the 40 drawn, it runs: one update's rollout and its full update pass as grpo_v3;
the same as league_v3 with its rival pool seeded with three distinct adapters (the start adapter and two copies with
fresh LoRA initialisations); 8 deployment searches through the deployment harness (t_D); 8 searches on V-type
surrogates through scripts/rl4_gates.py (t_V); 2 searches of 105 lookups on Tier B surrogates (t_H); and one SFT
epoch over 1,000 rows of TPE episodes on Tier B surrogates (t_F). It records the runtime's bfloat16 support (a card
without it is refused, before any part and, in zaratan_8b.py, before submission), the billed SU per GPU-hour from
sacct, peak device memory (vLLM's pool included: total minus free, sampled after every part, and torch's own peak)
against 0.95 of the card, decode tokens per second, the storage sizes, and descriptively the base's parse-failure and
forced-close rates, the return SD and the anchor hit rate. It passes when (a) every part completes, (b) the mean
sampler/trainer gap is at most 0.05 per token in every update and (c) peak memory stays below 0.95 of the card.
A gap above 0.05 (the trainer's MismatchStop) or a device out-of-memory error in any part stops the smoke there and is
written to measure.json as (b) or (c) failed, so the card is not eligible; any other error is a software error and
writes no measure.json (no gate result). measure.json holds it all, with its sha256 in measure.json.sha256.

--group, --budget, --cap, --sft-rows, --deploy-searches, --v-searches, --h-searches and --h-lookups shrink the run
for the tiny CPU check only; a registered base refuses them.

    python scripts/rl4_launch/smoke.py --model qwen3-8b --backend vllm --out $ROOT/smoke/qwen3-8b_a100
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from leaguetst.rl4.llm import artifacts, models  # noqa: E402
from leaguetst.rl4.llm.generate import DecodeSpec  # noqa: E402
from leaguetst.rl4.llm.prompt import PromptSpec  # noqa: E402
from leaguetst.rl4.llm.stack import build  # noqa: E402
from leaguetst.rl4.llm.trainer import GRPOTrainer, MismatchStop, TrainConfig  # noqa: E402

MEMORY_SHARE = 0.95
GAP_LIMIT = 0.05
SMOKE_ARMS = ("grpo_v3", "league_v3")
SHRINK = ("group", "budget", "cap", "sft_rows", "deploy_searches", "v_searches", "h_searches", "h_lookups")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default=models.MAIN, choices=models.REGISTERED + ("tiny",),
                   help="a registered base, or the tiny random model for the CPU check")
    p.add_argument("--backend", default="vllm", choices=("vllm", "hf"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--card", default=os.environ.get("ZRUN_DEVICE_LABEL"), help="the card's zrun label")
    p.add_argument("--reasoning", type=int, default=96)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.45)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--core-kwargs", default="{}")
    p.add_argument("--out", required=True)
    p.add_argument("--group", type=int, default=None)
    p.add_argument("--budget", type=float, default=None)
    p.add_argument("--cap", type=int, default=None)
    p.add_argument("--sft-rows", type=int, default=1000)
    p.add_argument("--deploy-searches", type=int, default=8)
    p.add_argument("--v-searches", type=int, default=8)
    p.add_argument("--h-searches", type=int, default=2)
    p.add_argument("--h-lookups", type=int, default=105)
    args = p.parse_args(argv)
    defaults = {"sft_rows": 1000, "deploy_searches": 8, "v_searches": 8, "h_searches": 2, "h_lookups": 105,
                "reasoning": 96}
    shrunk = [k for k in SHRINK + ("reasoning",) if getattr(args, k) not in (None, defaults.get(k))]
    if shrunk and args.model != "tiny":
        p.error(f"{shrunk} shrink the smoke for the tiny CPU check only")
    return args


def bf16_supported(device: str) -> bool | None:
    """The runtime's bfloat16 support on the job's card (None on the CPU)."""
    import torch

    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return None
    return bool(torch.cuda.is_bf16_supported())


def billed_rate(job_id: str | None = None) -> float | None:
    """SU per GPU-hour Slurm bills this job (sacct AllocTRES billing), None outside Slurm."""
    job_id = job_id or os.environ.get("SLURM_JOB_ID")
    if not job_id:
        return None
    out = subprocess.run(["sacct", "-j", str(job_id), "-X", "-n", "-P", "-o", "AllocTRES"], capture_output=True,
                         text=True).stdout
    found = re.search(r"billing=(\d+(?:\.\d+)?)", out)
    return float(found.group(1)) if found else None


class Memory:
    """Peak device memory in GiB: torch's own peak and total minus free (vLLM's pool included), sampled per part."""

    def __init__(self, device: str):
        import torch

        self.torch = torch
        self.cuda = str(device).startswith("cuda") and torch.cuda.is_available()
        self.samples: list[float] = []
        self.total = torch.cuda.get_device_properties(0).total_memory / 2**30 if self.cuda else None

    def sample(self) -> None:
        if self.cuda:
            free, total = self.torch.cuda.mem_get_info()
            self.samples += [(total - free) / 2**30, self.torch.cuda.max_memory_allocated() / 2**30]

    def check(self) -> dict[str, Any]:
        peak = max(self.samples) if self.samples else None
        return {"peak_gb": peak, "card_gb": self.total,
                "peak_within_card": None if peak is None else peak <= MEMORY_SHARE * self.total}


def timed(fn, *a, **k) -> tuple[Any, float]:
    start = time.perf_counter()
    out = fn(*a, **k)
    return out, time.perf_counter() - start


def seed_pool(trainer: GRPOTrainer, spec) -> list[str]:
    """W2: the start adapter and two copies with fresh LoRA initialisations, as three distinct rival adapters."""
    from leaguetst.rl4.llm.policy import LLMPolicy, lora_config

    names = [trainer.snapshot(0)]
    for j in (1, 2):
        name = f"fresh{j}"
        trainer.model.add_adapter(name, lora_config(spec))
        path = artifacts.save_adapter(trainer.model, name, trainer.out / "league" / name)
        trainer.model.delete_adapter(name)
        trainer.backend.add_adapter(name, path)
        trainer.pool[name] = LLMPolicy(name, trainer.policy.generator, trainer.policy.prompt_spec,
                                       trainer.policy.chat_kwargs, name, trainer.policy.feasible)
        trainer.pool_paths[name] = path
        names.append(name)
    return names


def storage(paths: dict[str, str | None]) -> dict[str, int | None]:
    """Bytes of each A42.4 storage item: the weights, the packed environment, one adapter and one resume state."""
    def size(p):
        if not p or not Path(p).exists():
            return None
        if Path(p).is_file():
            return Path(p).stat().st_size
        return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())
    return {k: size(v) for k, v in paths.items()}


def criteria(rows: dict[str, dict], parts: dict[str, float], memory: dict[str, Any],
             failure: dict[str, Any] | None = None) -> dict[str, bool | None]:
    """A42.13 row 2: (a) every part completed, each arm with an update pass (a kept group, a measured gap) and every
    timing above 0; (b) the measured mean sampler/trainer gap at most 0.05 in every update (False on a gap above it or
    a MismatchStop, None while an arm's gap is unmeasured); (c) peak memory below 0.95 of the card and no device
    out-of-memory error (peak None on the CPU)."""
    failed = (failure or {}).get("criterion")
    updated = all(not r.get("no_update") and r.get("groups_kept", 0) >= 1 and "mismatch" in r for r in rows.values())
    timings = all(parts.get(k, 0) > 0 for k in ("t_G_rollout2", "t_G_group", "t_L_rollout2", "t_L_group", "t_D", "t_V",
                                                "t_H", "t_F"))
    gaps = [r["mismatch"]["mean"] for r in rows.values() if (r.get("mismatch") or {}).get("mean") is not None]
    measured = len(gaps) == len(rows) and set(rows) >= set(SMOKE_ARMS)
    b_gap = False if failed == "b" or any(g > GAP_LIMIT for g in gaps) else (True if measured else None)
    return {"a_every_part": failure is None and bool(rows) and updated and timings,
            "b_gap": b_gap,
            "c_memory": failed != "c" and memory.get("peak_within_card") is not False}


def out_of_memory(error: BaseException) -> bool:
    """A device out-of-memory error (torch's, CUDA's or vLLM's cache-block refusal): criterion (c), not a software
    error."""
    import torch

    kinds = tuple(k for k in (getattr(torch, "OutOfMemoryError", None), getattr(torch.cuda, "OutOfMemoryError", None))
                  if isinstance(k, type))
    if kinds and isinstance(error, kinds):
        return True
    text = str(error).lower()
    return isinstance(error, (RuntimeError, ValueError)) and ("out of memory" in text
                                                              or "no available memory for the cache blocks" in text)


def main(argv=None) -> dict:
    import importlib

    import numpy as np

    from leaguetst.rl4 import objective
    from leaguetst.rl4.arena import Arm, run_arena, step_rules
    from leaguetst.rl4.baselines import CategoricalTPE
    from leaguetst.rl4.core import make_core
    from leaguetst.rl4.env import Episode, run_search, step_seed
    from leaguetst.rl4.llm import sft
    import rl4_gates

    args = parse(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bf16 = bf16_supported(args.device)
    if bf16 is False:
        raise SystemExit("refused: this card has no native bfloat16 (A42.4, W3); it is not eligible")
    core_kwargs = json.loads(args.core_kwargs)
    presets = {}
    for arm in ("grpo_v3", "league_v3"):
        preset = getattr(objective, artifacts.ARM_PRESETS[arm])
        reward, t, algo = preset.reward, preset.trainer, preset.algo
        if args.group is not None:
            reward = replace(reward, group_size=args.group)
        if args.budget is not None:
            reward = replace(reward, pick_budgets=(args.budget / 2, args.budget))
        if args.cap is not None:
            t, algo = replace(t, max_new_tokens=args.cap), replace(algo, token_sum_constant=float(args.cap))
        t = replace(t, updates=1, tables_per_update=2, oversample_tables=0)
        presets[arm] = replace(preset, reward=reward, trainer=t, algo=algo)
    cap = presets["grpo_v3"].trainer.max_new_tokens
    prompt = PromptSpec(reasoning_tokens=args.reasoning)
    decode = DecodeSpec.capped(cap, args.reasoning, presets["grpo_v3"].trainer.temperature)
    memory = Memory(args.device)
    cores = {arm: make_core(presets[arm], validation=2, **core_kwargs) for arm in presets}
    parts, rows, report = {}, {}, {"model": args.model, "card": args.card, "dtype": "bfloat16", "bf16_supported": bf16}
    failure, part, trainer, policy, dropped = None, "load", None, None, None
    try:
        tok, model, policy = build(args.model, args.backend, args.device, prompt, decode,
                                   speed_log=out / "speed.jsonl",
                                   vllm_kwargs={"gpu_memory_utilization": args.gpu_memory_utilization,
                                                "max_model_len": args.max_model_len},
                                   feasible=cores["grpo_v3"].feasible, dtype="bfloat16")
        memory.sample()
        for arm in SMOKE_ARMS:
            part = f"update {arm}"
            cfg = TrainConfig.from_preset(presets[arm], arm, min_tables=2, smoke=True, micro_batch=args.micro_batch)
            trainer = GRPOTrainer(model, tok, policy, cores[arm], cfg, out, models.get(args.model),
                                  algo=presets[arm].algo, objective=importlib.import_module("leaguetst.rl4.objective"),
                                  device=args.device, extra_config={"smoke": True})
            trainer._sync(0)
            if cfg.league:
                report["league_pool"] = seed_pool(trainer, models.get(args.model))
            try:
                row = trainer.update(0)
            except MismatchStop as stop:
                rows[arm] = {"mismatch": {"mean": stop.gap}, "stopped": str(stop)}
                raise
            rows[arm] = row
            memory.sample()
            kind = "G" if arm == "grpo_v3" else "L"
            parts[f"t_{kind}_rollout2"] = row["seconds_rollout"]
            parts[f"t_{kind}_group"] = row["seconds_train"] / max(row["groups_kept"], 1)
        part = "t_D"
        preset = presets["grpo_v3"]
        tables = cores["grpo_v3"].validation_tables()
        per_table = max(1, args.deploy_searches // len(tables))
        _, seconds = timed(run_arena, [Arm("smoke", [policy], kind="llm")], tables, list(range(per_table)),
                           preset.reward.pick_budgets, preset=preset)
        parts["t_D"] = seconds / (per_table * len(tables))
        memory.sample()
        part = "t_V"
        space = core_kwargs.get("space")
        from leaguetst.rl4.tables import Space, SurrogatePrior, patchtst_space, surrogate_table

        grid = patchtst_space() if space in (None, "patchtst") else Space.product(dict(space))
        prior = SurrogatePrior(**{k: tuple(x) if isinstance(x, list) else x
                                  for k, x in core_kwargs.get("prior", {}).items()})
        v = [surrogate_table(grid, 900_000_000 + j, f"vtype-{j}", prior) for j in range(2)]
        seeds = list(rl4_gates.V_SEARCH_SEEDS)[:max(1, args.v_searches // len(v))]
        _, seconds = timed(rl4_gates.search_returns, policy, v, seeds, preset)
        parts["t_V"] = seconds / (len(v) * len(seeds))
        part = "t_H"
        rules = step_rules("llm", preset)
        start = time.perf_counter()
        for j in range(args.h_searches):
            episode = Episode(tables[j % len(tables)], 1e6, 300 + j, idle_limit=rules["idle_limit"])
            run_search(policy, episode, rules["k"], step_seed(300 + j, 1),
                       max_steps=math.ceil(args.h_lookups / rules["k"]))
        parts["t_H"] = (time.perf_counter() - start) / max(args.h_searches, 1)
        memory.sample()
        part = "t_F"
        rows_sft, j = [], 0
        core = cores["grpo_v3"]
        while len(rows_sft) < args.sft_rows:
            table = core.training_tables(1, 1000 + j, np.random.default_rng(j))[0]
            rows_sft += sft.episode_rows(core.teacher_episode(table, CategoricalTPE(), 4000 + j), "tpe", f"e{j}")
            j += 1
        examples, dropped = sft.build_examples(rows_sft[:args.sft_rows], tok, prompt,
                                               models.get(args.model).chat_kwargs)
        _, seconds = timed(sft.train_sft, model, tok, examples, sft.SFTConfig(epochs=1), out, models.get(args.model),
                           prompt, device=args.device)
        parts["t_F"] = seconds * 1000 / max(len(examples), 1)
        memory.sample()
    except MismatchStop as stop:
        failure = {"criterion": "b", "part": part, "error": str(stop), "gap": stop.gap}
    except Exception as error:
        if not out_of_memory(error):
            raise
        failure = {"criterion": "c", "part": part, "error": f"{type(error).__name__}: {error}"[:2000]}
    memory.sample()
    mem = memory.check()
    steps = sum(r.get("steps", 0) for r in rows.values())
    passed = criteria(rows, parts, mem, failure)
    adapter = out / "league_v3" / "p0" / "league" / "snapshot_0000"
    state = None
    if trainer is not None and failure is None:
        trainer.save_state(1, {}, None)
        state = trainer.out / "state" / "state.pt"
    report.update({
        **parts, "r": billed_rate(),
        "decode_tokens_per_s": policy.generator.totals.tokens_per_second if policy is not None else None,
        "memory": mem, "passed_parts": passed, "passed": all(v is True for v in passed.values()), "failure": failure,
        "stopped_at_limit": False,
        "storage": storage({"weights": os.environ.get("HF_HUB_CACHE"), "env_pack": os.environ.get("LEAGUETST_ENV_PACK"),
                            "adapter": str(adapter), "resume_state": str(state) if state else None}),
        "descriptive": {"parse_failure_rate": sum(r.get("answer_errors", 0) for r in rows.values()) / max(steps, 1),
                        "forced_close_rate": sum(r.get("forced_close", 0) for r in rows.values()) / max(steps, 1),
                        "return_sd": {a: r.get("return_sd") for a, r in rows.items()},
                        "anchor_hit_rate": {a: (r.get("core") or {}).get("anchor_hit_rate_mean")
                                            for a, r in rows.items()}},
        "sft_dropped": dropped, "git_hash": artifacts.git_hash(), "venue": artifacts.venue(),
        "sizes": {"tables": 2, "group": presets["grpo_v3"].reward.group_size,
                  "k": presets["grpo_v3"].trainer.llm_proposals_per_step,
                  "budget": presets["grpo_v3"].reward.search_budget, "reasoning": decode.reasoning_tokens,
                  "answer": decode.answer_tokens},
        "note": "timings on the RL core's Tier B surrogates; not a result"})
    report["measure_sha256"] = write_measure(out, report)
    return report


def write_measure(out: Path, report: dict) -> str:
    text = json.dumps({"kind": "MEASURE", **report}, indent=1, sort_keys=True, default=str) + "\n"
    (out / "measure.json").write_text(text)
    digest = hashlib.sha256(text.encode()).hexdigest()
    (out / "measure.json.sha256").write_text(f"{digest}  measure.json\n")
    return digest


if __name__ == "__main__":
    main()
