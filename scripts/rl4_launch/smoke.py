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

In a league arm the copy snapshots the policy every update (so checkpoint
rivals run from the second update on). After training, t_D, the seconds per
deployment search, is measured through the deployment harness
(leaguetst.rl4.arena.run_arena, an LLM arm under the LLM step rules) on
--deploy-tables meta-validation tables x --deploy-seeds seeds. The measured
inputs of A42.14 go to measure.json with its sha256 in measure.json.sha256.

--group, --k, --budget and --cap replace the preset's group size, LLM
proposals per step, search budget (pick budgets at half and all of it) and
completion cap (with the token_sum_constant) in a copy that both the core and
the trainer use: timings only, never a registered size. --out must be
an attempt4 folder (artifacts.check_root). On Zaratan, scripts/rl4_launch/zaratan_8b.py smoke builds the
job per card (SMOKE_SPEC); by hand inside a job:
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
import os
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
    p.add_argument("--deploy-tables", type=int, default=2)
    p.add_argument("--deploy-seeds", type=int, default=2)
    p.add_argument("--core", default="leaguetst.rl4.core:make_core")
    p.add_argument("--core-kwargs", default="{}")
    p.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16"),
                   help="float16 only on a card without bf16 (V100); the mismatch stop applies as always")
    p.add_argument("--card", default=os.environ.get("ZRUN_DEVICE_LABEL"),
                   help="the card's zrun label (a100, h100, mig-1g.5gb), for SU per update")
    p.add_argument("--objective", default="leaguetst.rl4.objective")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.45)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def deployment_seconds(policy, core, preset, n_tables: int, n_seeds: int) -> dict:
    """Seconds per deployment search through arena.run_arena (an LLM arm, LLM step rules) on the core's
    meta-validation tables; None when the core has no Table objects (the synthetic timing core)."""
    from leaguetst.rl4.arena import Arm, run_arena, step_rules
    from leaguetst.rl4.tables import Table

    tables = [t for t in list(core.validation_tables())[:n_tables] if isinstance(t, Table)]
    if not tables or n_seeds < 1:
        return {"seconds_per_search": None, "searches": 0}
    k = step_rules("llm", preset)["k"]
    mark = time.perf_counter()
    result = run_arena([Arm("smoke", [policy], k=k, kind="llm")], tables, list(range(n_seeds)),
                       preset.reward.pick_budgets, preset=preset)
    seconds = time.perf_counter() - mark
    return {"seconds_per_search": seconds / len(result.runs), "searches": len(result.runs),
            "steps_mean": sum(r.steps for r in result.runs) / len(result.runs)}


def write_measure(out: Path, report: dict, preset, args) -> str:
    """measure.json: the measured inputs of the compute formulas, with the run's identity; returns its sha256 (also
    written to measure.json.sha256)."""
    import hashlib

    body = {"kind": "MEASURE", "preset": preset.name, "arm": args.arm, "model": report["model"]["key"],
            "backend": report["backend"], "git_hash": artifacts.git_hash(), "venue": artifacts.venue(),
            "seconds_per_update": report["seconds_per_update"], "seconds_rollout": report["seconds_rollout"],
            "seconds_train": report["seconds_train"], "decode_tokens_per_s": report["decode_tokens_per_s"],
            "t_D": report["t_D"], "peak_gb": report["peak_gb"], "memory": report["memory"], "sizes": report["sizes"],
            "card": report["card"], "dtype": report["dtype"], "su_per_update": report["su_per_update"],
            "k_v3_1": report["k_v3_1"], "note": report["note"]}
    text = json.dumps(body, indent=1, sort_keys=True, default=str) + "\n"
    (out / "measure.json").write_text(text)
    digest = hashlib.sha256(text.encode()).hexdigest()
    (out / "measure.json.sha256").write_text(f"{digest}  measure.json\n")
    return digest


SU_PER_GPU_HOUR = {"a100": 48.0, "h100": 144.0, "v100": 12.0, "mig-1g.5gb": 7.0}
"""Zaratan msai635-class billing per GPU-hour (zrun README; V100 per the owner's decision of 8 Dec)."""


def su_per_update(rows, card: str | None) -> list[float] | None:
    """Zaratan SU of each update at the card's rate; None when the card is unknown (a CPU run)."""
    rate = SU_PER_GPU_HOUR.get(str(card)) if card else None
    return None if rate is None else [r["seconds_update"] * rate / 3600 for r in rows]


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
    league = replace(preset.league, checkpoint_every=1) if preset.league is not None else None
    preset = replace(preset, reward=reward, trainer=trainer_spec, algo=algo, league=league)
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
                               feasible=None if synthetic else getattr(core, "feasible", None), dtype=args.dtype)
    loaded = time.perf_counter() - start
    cfg = TrainConfig.from_preset(preset, args.arm, min_tables=min(MIN_TABLES, tables), smoke=tables < MIN_TABLES,
                                  micro_batch=args.micro_batch, eval_every=args.updates, eval_searches=1,
                                  checkpoint_every=args.updates)
    trainer = GRPOTrainer(model, tok, policy, core, cfg, out, models.get(args.model), algo=preset.algo,
                          objective=objective, device=args.device,
                          extra_config={"smoke": True, "core": args.core, "core_kwargs": core_kwargs,
                                        "preset": artifacts.plain_config(preset)})
    summary = trainer.run()
    t_d = deployment_seconds(policy, core, preset, args.deploy_tables, args.deploy_seeds)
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
        "trainer_summary": summary, "t_D": t_d, "wall_seconds": time.perf_counter() - start,
        "card": args.card, "dtype": args.dtype, "su_per_update": su_per_update(rows, args.card),
        "note": "timings on the smoke core; not a result",
    }
    report["k_v3_1"] = {"mismatch_within_0.05": report["mismatch_mean"] <= 0.05,
                        "answers_parse": report["answer_error_rate"] == 0.0,
                        "spans_close": report["forced_close_rate"] == 0.0,
                        "peak_within_card": None}
    report["memory"] = memory_check(report["peak_gb"], args.device)
    report["k_v3_1"]["peak_within_card"] = report["memory"]["peak_within_card"]
    (out / "smoke.json").write_text(json.dumps(report, indent=1, default=str))
    report["measure_sha256"] = write_measure(out, report, preset, args)
    print(json.dumps({k: report[k] for k in ("seconds_per_update", "decode_tokens_per_s", "peak_gb", "k_v3_1")},
                     default=str))
    return report


if __name__ == "__main__":
    main()
