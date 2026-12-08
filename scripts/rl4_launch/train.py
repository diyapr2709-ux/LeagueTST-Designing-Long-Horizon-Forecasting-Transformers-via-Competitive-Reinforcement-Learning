"""Attempt-4 training jobs: one SFT student, one trained policy, or a same-seed rerun comparison.

Five SFT students (s0..s4) are trained first; policy i of each trained arm
(grpo_v3, league_v3) starts from student i, so the two arms are paired by
policy seed. Outputs go under --root, an attempt4 folder on the venue's
scratch that mirrors results/attempt4/ (never results/search/); the training
checkout itself holds no results/ or data/ (preflight.py).

    python scripts/rl4_launch/train.py sft --student 0 --model qwen3-8b --rows $TEACHER/rows.jsonl --root $ROOT
    python scripts/rl4_launch/train.py grpo --arm grpo_v3 --policy-index 0 --model qwen3-8b --backend vllm \
        --core leaguetst.rl4.env:make_core --root $ROOT
    python scripts/rl4_launch/train.py grpo ... --rerun-tag rerun1     # same seed again (nondeterminism check)
    python scripts/rl4_launch/train.py compare --root $ROOT --arm grpo_v3 --policy-index 0 --tag rerun1

The core is any module:factory returning a trainer.RLCore (the RL core's
when merged; the synthetic timing core only for smoke runs). The objective
is leaguetst.rl4.objective, its MAIN preset if it defines one.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from leaguetst.rl4.llm import artifacts, models  # noqa: E402
from leaguetst.rl4.llm.generate import DecodeSpec  # noqa: E402
from leaguetst.rl4.llm.prompt import PromptSpec  # noqa: E402


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("sft", "grpo"):
        s = sub.add_parser(name)
        s.add_argument("--model", default=models.MAIN, choices=sorted(models.MODELS))
        s.add_argument("--root", required=True)
        s.add_argument("--device", default="cuda")
        s.add_argument("--reasoning", type=int, default=96)
        s.add_argument("--encoding", default="values", choices=("values", "index"))
        s.add_argument("--seed", type=int, default=0)
    s = sub.choices["sft"]
    s.add_argument("--student", type=int, required=True)
    s.add_argument("--rows", required=True, help="teacher rows JSONL (sft.episode_rows)")
    s.add_argument("--keep-fraction", type=float, default=0.5)
    s.add_argument("--epochs", type=int, default=2)
    s.add_argument("--lr", type=float, default=1e-4)
    g = sub.choices["grpo"]
    g.add_argument("--arm", required=True, choices=artifacts.ARMS)
    g.add_argument("--policy-index", type=int, required=True)
    g.add_argument("--backend", default="vllm", choices=("vllm", "hf"))
    g.add_argument("--core", required=True, help="module:factory returning a trainer.RLCore")
    g.add_argument("--core-kwargs", default="{}")
    g.add_argument("--objective", default="leaguetst.rl4.objective")
    g.add_argument("--updates", type=int, default=150)
    g.add_argument("--tables", type=int, default=32)
    g.add_argument("--drawn", type=int, default=40)
    g.add_argument("--group", type=int, default=8)
    g.add_argument("--k", type=int, default=8)
    g.add_argument("--answer", type=int, default=192)
    g.add_argument("--micro-batch", type=int, default=4)
    g.add_argument("--eval-every", type=int, default=10)
    g.add_argument("--checkpoint-every", type=int, default=10)
    g.add_argument("--patience", type=int, default=None)
    g.add_argument("--gpu-memory-utilization", type=float, default=0.45)
    g.add_argument("--rerun-tag", default=None)
    c = sub.add_parser("compare")
    c.add_argument("--root", required=True)
    c.add_argument("--arm", required=True, choices=artifacts.ARMS)
    c.add_argument("--policy-index", type=int, required=True)
    c.add_argument("--tag", required=True)
    return p.parse_args(argv)


def run_sft(args) -> dict:
    from leaguetst.rl4.llm import sft
    from leaguetst.rl4.llm.policy import attach_adapter

    spec = models.get(args.model)
    prompt = PromptSpec(reasoning_tokens=args.reasoning, encoding=args.encoding)
    tok, base = models.load_hf(args.model, device=args.device)
    model = attach_adapter(base, spec, "policy")
    rows = sft.select_episodes(sft.load_rows(args.rows), args.keep_fraction)
    examples, dropped = sft.build_examples(rows, tok, prompt, spec.chat_kwargs, spec.end_token)
    cfg = sft.SFTConfig(student=args.student, epochs=args.epochs, lr=args.lr, keep_fraction=args.keep_fraction,
                        seed=args.seed)
    record = sft.train_sft(model, tok, examples, cfg, args.root, spec, prompt, device=args.device,
                           extra_config={"rows": args.rows, "rows_sha256": artifacts.sha256_file(args.rows),
                                         "dropped": dropped})
    out = artifacts.sft_dir(args.root, args.student)
    (out / "job.json").write_text(json.dumps(artifacts.plain_config(
        {"git_hash": record["git_hash"], "venue": record["venue"], "adapter_sha256": record["adapter_sha256"],
         "config": record["config"]}), indent=1, sort_keys=True))
    return record


def run_grpo(args) -> dict:
    from leaguetst.rl4.llm.stack import build, load_object
    from leaguetst.rl4.llm.trainer import GRPOTrainer, TrainConfig

    spec = models.get(args.model)
    objective = importlib.import_module(args.objective)
    algo = getattr(objective, "MAIN", None) or objective.AlgoSpec()
    student = artifacts.sft_dir(args.root, args.policy_index)
    if not artifacts.verify_checkpoint(student):
        raise SystemExit(f"SFT student {student} fails its sha256 check")
    init = student / "adapter"
    ref = init if float(getattr(algo, "kl", 0.0)) > 0 else None
    prompt = PromptSpec(reasoning_tokens=args.reasoning, encoding=args.encoding)
    decode = DecodeSpec(reasoning_tokens=args.reasoning, answer_tokens=args.answer)
    out_dir = artifacts.policy_dir(args.root, args.arm, args.policy_index, args.rerun_tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok, model, policy = build(args.model, args.backend, args.device, prompt, decode, init_adapter=init,
                               ref_adapter=ref, speed_log=out_dir / "speed.jsonl",
                               vllm_kwargs={"gpu_memory_utilization": args.gpu_memory_utilization})
    core = load_object(args.core)(**json.loads(args.core_kwargs))
    cfg = TrainConfig(arm=args.arm, policy_index=args.policy_index, league=args.arm == "league_v3",
                      updates=args.updates, tables_per_update=args.tables, tables_drawn=args.drawn,
                      group_size=args.group, k=args.k, micro_batch=args.micro_batch, eval_every=args.eval_every,
                      checkpoint_every=args.checkpoint_every, patience=args.patience, seed=args.seed,
                      rerun_tag=args.rerun_tag)
    trainer = GRPOTrainer(model, tok, policy, core, cfg, args.root, spec, algo=algo, objective=objective,
                          ref_adapter="ref" if ref is not None else None, device=args.device,
                          extra_config={"core": args.core, "core_kwargs": json.loads(args.core_kwargs),
                                        "sft_student": str(student),
                                        "sft_adapter_sha256": json.loads((student / "checkpoint.json").read_text())
                                        ["adapter_sha256"]})
    return trainer.run()


def compare(args) -> dict:
    """Spread between a policy and its same-seed rerun: validation returns, update returns, adapter digests."""
    first = artifacts.policy_dir(args.root, args.arm, args.policy_index)
    second = artifacts.policy_dir(args.root, args.arm, args.policy_index, args.tag)

    def rows(folder: Path, name: str) -> dict[int, dict]:
        path = folder / name
        lines = path.read_text().splitlines() if path.exists() else []
        return {json.loads(line)["update"]: json.loads(line) for line in lines if line.strip()}

    eval_a, eval_b = rows(first, "eval.jsonl"), rows(second, "eval.jsonl")
    upd_a, upd_b = rows(first, "updates.jsonl"), rows(second, "updates.jsonl")
    shared_eval = sorted(set(eval_a) & set(eval_b))
    shared_upd = sorted(u for u in set(upd_a) & set(upd_b)
                        if upd_a[u].get("return_mean") is not None and upd_b[u].get("return_mean") is not None)
    digests = {}
    for folder in sorted((first / "checkpoints").glob("update_*")):
        other = second / "checkpoints" / folder.name / "checkpoint.json"
        if other.exists():
            digests[folder.name] = (json.loads((folder / "checkpoint.json").read_text())["adapter_sha256"]
                                    == json.loads(other.read_text())["adapter_sha256"])
    gaps = [abs(eval_a[u]["validation_return"] - eval_b[u]["validation_return"]) for u in shared_eval]
    report = {"policy": str(first), "rerun": str(second), "evals_compared": len(shared_eval),
              "validation_gap": dict(zip(shared_eval, gaps)), "validation_gap_max": max(gaps) if gaps else None,
              "update_return_gap_max": max((abs(upd_a[u]["return_mean"] - upd_b[u]["return_mean"])
                                            for u in shared_upd), default=None),
              "identical_adapters": digests}
    (first / f"compare_{args.tag}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))
    return report


def main(argv=None):
    args = parse(argv)
    if args.command == "sft":
        return run_sft(args)
    if args.command == "grpo":
        return run_grpo(args)
    return compare(args)


if __name__ == "__main__":
    main()
