"""Smoke run of the LLM layer: seconds per update and decode tokens per second, before any cost is registered.

It runs a few full-size GRPO updates (32 tables x 8 searches by default) on
the synthetic timing core (leaguetst.rl4.llm.synthetic, timing jitter on, so
groups are never flat) or on any core given by --core, and writes smoke.json:
seconds per update (rollout, train, total), decode tokens per second, peak GPU
memory, and the K-V3-1 checks (answers that parse, reasoning spans that close
on their own, sampler and trainer log-probabilities within 0.05 per token).
These are timings, not results; nothing here enters docs/ or the ledger.

--out must be an attempt4 folder (artifacts.check_root). Examples (Nexus, one
A6000; nexus_smoke.sbatch calls these):
    python scripts/rl4_launch/smoke.py --model qwen3-8b --backend vllm --out $SCRATCH/rl4/attempt4/smoke/qwen3-8b
    python scripts/rl4_launch/smoke.py --model qwen2.5-1.5b --backend vllm --out $SCRATCH/rl4/attempt4/smoke/q15
CPU check of the plumbing (tiny random model, seconds):
    python scripts/rl4_launch/smoke.py --model tiny --backend hf --device cpu --tables 2 --drawn 2 --group 2 \
        --k 2 --budget 4 --reasoning 8 --answer 24 --updates 1 --out /tmp/attempt4/smoke_tiny
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from leaguetst.rl4.llm import models  # noqa: E402
from leaguetst.rl4.llm.generate import DecodeSpec  # noqa: E402
from leaguetst.rl4.llm.prompt import PromptSpec  # noqa: E402
from leaguetst.rl4.llm.stack import build, load_object  # noqa: E402
from leaguetst.rl4.llm.trainer import MIN_TABLES, GRPOTrainer, TrainConfig  # noqa: E402


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="qwen3-8b", choices=sorted(models.MODELS))
    p.add_argument("--backend", default="vllm", choices=("vllm", "hf"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--arm", default="grpo_v3", choices=("grpo_v3", "league_v3"))
    p.add_argument("--updates", type=int, default=3)
    p.add_argument("--tables", type=int, default=MIN_TABLES)
    p.add_argument("--drawn", type=int, default=40)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--budget", type=float, default=50)
    p.add_argument("--reasoning", type=int, default=96)
    p.add_argument("--answer", type=int, default=192)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--core", default="leaguetst.rl4.llm.synthetic:make_core")
    p.add_argument("--objective", default="leaguetst.rl4.objective")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.45)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    import importlib

    args = parse(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    prompt = PromptSpec(reasoning_tokens=args.reasoning)
    decode = DecodeSpec(reasoning_tokens=args.reasoning, answer_tokens=args.answer)
    vllm_kwargs = {"gpu_memory_utilization": args.gpu_memory_utilization, "max_model_len": args.max_model_len}
    tok, model, policy = build(args.model, args.backend, args.device, prompt, decode,
                               speed_log=out / "speed.jsonl", vllm_kwargs=vllm_kwargs)
    loaded = time.perf_counter() - start
    factory = load_object(args.core)
    synthetic = args.core.startswith("leaguetst.rl4.llm.synthetic")
    core = factory(budget=args.budget, timing_jitter=0.02) if synthetic else factory()
    objective = importlib.import_module(args.objective)
    cfg = TrainConfig(arm=args.arm, league=args.arm == "league_v3", updates=args.updates,
                      tables_per_update=args.tables, tables_drawn=max(args.drawn, args.tables),
                      min_tables=min(MIN_TABLES, args.tables), smoke=args.tables < MIN_TABLES,
                      group_size=args.group, k=args.k, micro_batch=args.micro_batch, eval_every=args.updates,
                      eval_searches=1, checkpoint_every=args.updates, snapshot_every=1, league_rivals=2)
    trainer = GRPOTrainer(model, tok, policy, core, cfg, out, models.get(args.model), objective=objective,
                          device=args.device, extra_config={"smoke": True, "core": args.core})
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
        "sizes": {"tables": args.tables, "group": args.group, "k": args.k, "budget": args.budget,
                  "reasoning": args.reasoning, "answer": args.answer},
        "trainer_summary": summary, "wall_seconds": time.perf_counter() - start,
        "note": "timings on the smoke core; not a result",
    }
    report["k_v3_1"] = {"mismatch_within_0.05": report["mismatch_mean"] <= 0.05,
                        "answers_parse": report["answer_error_rate"] == 0.0,
                        "spans_close": report["forced_close_rate"] == 0.0,
                        "peak_under_76gb": report["peak_gb"] < 76}
    (out / "smoke.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: report[k] for k in ("seconds_per_update", "decode_tokens_per_s", "peak_gb", "k_v3_1")},
                     default=str))
    return report


if __name__ == "__main__":
    main()
