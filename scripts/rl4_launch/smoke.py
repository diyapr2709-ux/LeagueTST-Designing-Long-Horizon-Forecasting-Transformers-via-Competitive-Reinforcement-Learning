"""Smoke run of the LLM layer: seconds per update and decode tokens per second, before any cost is registered.

It runs a few full-size GRPO updates of an arm's registered preset (MAIN_V4:
40 tables drawn (32 + 8) x 16 searches, 8 proposals per LLM step,
completions capped at 296 tokens) on the RL core (leaguetst.rl4.core:make_core, Tier B surrogates over
the PatchTST space), or on the synthetic timing core
(leaguetst.rl4.llm.synthetic:make_core, timing jitter on, so groups are never
flat), and writes smoke.json:
seconds per update (rollout, train, total), decode tokens per second, peak GPU
memory against the card's own memory (read from the device: an A6000's 48 GB,
an A5000's 24 GB), and the K-V3-1 checks (answers that parse, reasoning spans that close
on their own, sampler and trainer log-probabilities within 0.05 per token).
These are timings, not results; nothing here enters docs/ or the ledger.

--group, --k, --budget and --cap replace the preset's group size, LLM
proposals per step, search budget (pick budgets at half and all of it) and
completion cap (with the token_sum_constant) in a copy that both the core and
the trainer use: timings only, never a registered size. --out must be
an attempt4 folder (artifacts.check_root). Examples (Nexus, one A6000;
nexus_smoke.sbatch calls these):
    python scripts/rl4_launch/smoke.py --model qwen3-8b --backend vllm --out $SCRATCH/rl4/attempt4/smoke/qwen3-8b
    python scripts/rl4_launch/smoke.py --model qwen2.5-7b --backend vllm --out $SCRATCH/rl4/attempt4/smoke/q7
CPU check of the plumbing (tiny random model, seconds):
    python scripts/rl4_launch/smoke.py --model tiny --backend hf --device cpu --tables 2 --drawn 2 --group 2 \
        --budget 4 --reasoning 6 --updates 1 --core-kwargs '{"space": {"a": [0, 1, 2], "b": [0, 1, 2]},
        "validation": 1}' --out /tmp/attempt4/smoke_tiny
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from leaguetst.rl4.llm import artifacts, models  # noqa: E402
from leaguetst.rl4.llm.generate import DecodeSpec  # noqa: E402
from leaguetst.rl4.llm.prompt import PromptSpec  # noqa: E402
from leaguetst.rl4.llm.stack import build, load_object  # noqa: E402
from leaguetst.rl4.llm.trainer import MIN_TABLES, GRPOTrainer, TrainConfig  # noqa: E402


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default=models.MAIN, choices=models.REGISTERED + ("tiny",),
                   help="a registered base, or the tiny random model for the CPU check")
    p.add_argument("--backend", default="vllm", choices=("vllm", "hf"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--arm", default="grpo_v3", choices=artifacts.TRAINED_ARMS)
    p.add_argument("--updates", type=int, default=3)
    p.add_argument("--tables", type=int, default=None, help="default: the preset's")
    p.add_argument("--drawn", type=int, default=None, help="default: tables plus the preset's oversample")
    p.add_argument("--group", type=int, default=None, help="default: the preset's")
    p.add_argument("--k", type=int, default=None, help="default: the preset's")
    p.add_argument("--budget", type=float, default=None, help="default: the preset's search budget")
    p.add_argument("--cap", type=int, default=None, help="default: the preset's completion cap")
    p.add_argument("--reasoning", type=int, default=96)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--core", default="leaguetst.rl4.core:make_core")
    p.add_argument("--core-kwargs", default="{}")
    p.add_argument("--objective", default="leaguetst.rl4.objective")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.45)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


MEMORY_SHARE = 0.95
"""The share of the card's memory a smoke's peak may reach."""


def card_memory(device: str) -> tuple[str | None, float | None]:
    """The card a run is on and its memory in GiB, read from the device (None, None on the CPU)."""
    import torch

    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return None, None
    props = torch.cuda.get_device_properties(torch.device(device))
    return props.name, props.total_memory / 2**30


def memory_check(peak_gb: float, device: str) -> dict:
    """Peak memory against the card it ran on: within MEMORY_SHARE of the card's memory (None on the CPU)."""
    name, total = card_memory(device)
    return {"card": name, "card_gb": total, "peak_gb": peak_gb,
            "peak_within_card": None if total is None else peak_gb <= MEMORY_SHARE * total}


def main(argv=None) -> dict:
    import importlib

    args = parse(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    objective = importlib.import_module(args.objective)
    preset = getattr(objective, artifacts.ARM_PRESETS[args.arm])
    reward, trainer_spec = preset.reward, preset.trainer
    if args.group is not None:
        reward = replace(reward, group_size=args.group)
    if args.budget is not None:
        reward = replace(reward, pick_budgets=(args.budget / 2, args.budget))
    if args.k is not None:
        trainer_spec = replace(trainer_spec, llm_proposals_per_step=args.k)
    algo = preset.algo
    if args.cap is not None:
        trainer_spec = replace(trainer_spec, max_new_tokens=args.cap)
        algo = replace(algo, token_sum_constant=float(args.cap))
    tables = args.tables if args.tables is not None else trainer_spec.tables_per_update
    drawn = max(args.drawn if args.drawn is not None else tables + trainer_spec.oversample_tables, tables)
    trainer_spec = replace(trainer_spec, updates=args.updates, tables_per_update=tables, oversample_tables=drawn - tables)
    preset = replace(preset, reward=reward, trainer=trainer_spec, algo=algo)
    prompt = PromptSpec(reasoning_tokens=args.reasoning)
    decode = DecodeSpec.capped(trainer_spec.max_new_tokens, args.reasoning, trainer_spec.temperature)
    factory = load_object(args.core)
    synthetic = args.core.startswith("leaguetst.rl4.llm.synthetic")
    core_kwargs = json.loads(args.core_kwargs)
    if synthetic:
        core = factory(budget=reward.search_budget, timing_jitter=0.02, **core_kwargs)
    else:
        core = factory(preset=preset, **core_kwargs)
    vllm_kwargs = {"gpu_memory_utilization": args.gpu_memory_utilization, "max_model_len": args.max_model_len}
    tok, model, policy = build(args.model, args.backend, args.device, prompt, decode,
                               speed_log=out / "speed.jsonl", vllm_kwargs=vllm_kwargs,
                               feasible=None if synthetic else getattr(core, "feasible", None))
    loaded = time.perf_counter() - start
    cfg = TrainConfig.from_preset(preset, args.arm, min_tables=min(MIN_TABLES, tables), smoke=tables < MIN_TABLES,
                                  micro_batch=args.micro_batch, eval_every=args.updates, eval_searches=1,
                                  checkpoint_every=args.updates)
    trainer = GRPOTrainer(model, tok, policy, core, cfg, out, models.get(args.model), algo=preset.algo,
                          objective=objective, device=args.device,
                          extra_config={"smoke": True, "core": args.core, "core_kwargs": core_kwargs,
                                        "preset": artifacts.plain_config(preset)})
    summary = trainer.run()
    rows = [json.loads(line) for line in (trainer.out / "updates.jsonl").read_text().splitlines()]
    steps = sum(r["steps"] for r in rows)
    totals = policy.generator.totals
    report = {
        "model": models.get(args.model).record(), "backend": args.backend, "arm": args.arm, "core": args.core,
        "load_seconds": loaded, "seconds_per_update": [r["seconds_update"] for r in rows],
        "seconds_rollout": [r["seconds_rollout"] for r in rows], "seconds_train": [r["seconds_train"] for r in rows],
        "decode_tokens_per_s": totals.tokens_per_second, "decode_tokens": totals.new_tokens,
        "prompt_tokens": totals.prompt_tokens, "peak_gb": max((r.get("peak_gb") or 0) for r in rows),
        "answer_error_rate": sum(r["answer_errors"] for r in rows) / max(steps, 1),
        "forced_close_rate": sum(r["forced_close"] for r in rows) / max(steps, 1),
        "mismatch_max": max((r.get("mismatch") or {}).get("max", 0.0) for r in rows),
        "mismatch_mean": max((r.get("mismatch") or {}).get("mean", 0.0) for r in rows),
        "sizes": {"tables": tables, "drawn": drawn, "group": reward.group_size, "k": trainer_spec.llm_proposals_per_step,
                  "budget": reward.search_budget, "reasoning": decode.reasoning_tokens, "answer": decode.answer_tokens,
                  "max_steps": cfg.max_steps},
        "trainer_summary": summary, "wall_seconds": time.perf_counter() - start,
        "note": "timings on the smoke core; not a result",
    }
    report["k_v3_1"] = {"mismatch_within_0.05": report["mismatch_mean"] <= 0.05,
                        "answers_parse": report["answer_error_rate"] == 0.0,
                        "spans_close": report["forced_close_rate"] == 0.0,
                        "peak_within_card": None}
    report["memory"] = memory_check(report["peak_gb"], args.device)
    report["k_v3_1"]["peak_within_card"] = report["memory"]["peak_within_card"]
    (out / "smoke.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: report[k] for k in ("seconds_per_update", "decode_tokens_per_s", "peak_gb", "k_v3_1")},
                     default=str))
    return report


if __name__ == "__main__":
    main()
