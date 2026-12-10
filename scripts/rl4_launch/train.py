"""Attempt-4 training jobs: one SFT student, one trained policy, or a same-seed rerun comparison.

Five SFT students (s0..s4) are trained first; policy i of each trained arm
(artifacts.TRAINED_ARMS: grpo_v3, league_v3, uniform_v3, shuffled_v3)
starts from student i, so the arms are paired by policy seed. Outputs go under --root, an attempt4 folder on the venue's
scratch that mirrors results/attempt4/ (never results/search/); the training
checkout itself holds no results/ or data/ (preflight.py).

    python scripts/rl4_launch/train.py sft --student 0 --seed 0 --model qwen3-8b --rows $TEACHER/rows.jsonl --root $ROOT
    python scripts/rl4_launch/train.py grpo --arm grpo_v3 --policy-index 0 --model qwen3-8b --backend vllm \
        --root $ROOT --bundle $BUNDLE
    python scripts/rl4_launch/train.py grpo ... --rerun-tag rerun1     # same seed again (nondeterminism check)
    python scripts/rl4_launch/train.py compare --root $ROOT --arm grpo_v3 --policy-index 0 --tag rerun1

Each arm runs its registered preset (artifacts.ARM_PRESETS, from
leaguetst.rl4.objective): the AlgoSpec, TrainConfig.from_preset (group size,
proposals per step, step cap, learning rate, importance-weight cap, league
sizes) and the decoder capped at the preset's max_new_tokens (the reasoning
span, then the answer). The core is leaguetst.rl4.core.make_core at its
registered settings (the PatchTST space, 16 validation surrogates, seed =
policy index) with the training bundle's checked guard record (--bundle;
A42.7, A42.23 CG29); no other core, objective module or core setting is
offered. The policy's feasibility test is the core's. The KL reference, if
the preset's kl is above 0, is the SFT start or the base, as the preset
says.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from dataclasses import replace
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
        s.add_argument("--model", default=models.MAIN, choices=models.REGISTERED)
        s.add_argument("--root", required=True)
        s.add_argument("--device", default="cuda")
        s.add_argument("--reasoning", type=int, default=96,
                       help="reasoning span; the answer gets the rest of the preset's completion cap")
        s.add_argument("--encoding", default="values", choices=("values", "index"))
        s.add_argument("--seed", type=int, default=0)
    s = sub.choices["sft"]
    s.add_argument("--student", type=int, required=True)
    s.add_argument("--rows", required=True, help="teacher rows JSONL (sft.episode_rows)")
    s.add_argument("--keep-fraction", type=float, default=0.5)
    s.add_argument("--epochs", type=int, default=2)
    s.add_argument("--lr", type=float, default=1e-4)
    g = sub.choices["grpo"]
    g.add_argument("--arm", required=True, choices=artifacts.TRAINED_ARMS)
    g.add_argument("--policy-index", type=int, required=True)
    g.add_argument("--backend", default="vllm", choices=("vllm", "hf"))
    g.add_argument("--bundle", default=None, help="the training bundle's folder on the venue (required)")
    g.add_argument("--updates", type=int, default=None, help="default: the preset's; fewer only by the cut ladder")
    g.add_argument("--micro-batch", type=int, default=4)
    g.add_argument("--eval-every", type=int, default=10)
    g.add_argument("--checkpoint-every", type=int, default=10)
    g.add_argument("--patience", type=int, default=None)
    g.add_argument("--gpu-memory-utilization", type=float, default=0.45)
    g.add_argument("--rerun-tag", default=None)
    g.add_argument("--resume", action="store_true",
                   help="continue from the policy's saved state (a chained job); a finished policy exits at once")
    c = sub.add_parser("compare")
    c.add_argument("--root", required=True)
    c.add_argument("--arm", required=True, choices=artifacts.TRAINED_ARMS)
    c.add_argument("--policy-index", type=int, required=True)
    c.add_argument("--tag", required=True)
    return p.parse_args(argv)


SFT_REGISTERED = {"epochs": 2, "lr": 1e-4, "keep_fraction": 0.5, "reasoning": 96, "encoding": "values"}
"""A42.6's SFT values: 2 epochs, learning rate 1e-4, the best half of each table's episodes, the registered prompt."""


def run_sft(args) -> dict:
    from leaguetst.rl4.llm import sft
    from leaguetst.rl4.llm.policy import attach_adapter

    spec = models.get(args.model)
    wrong = {k: getattr(args, k) for k, v in SFT_REGISTERED.items() if getattr(args, k) != v}
    if wrong:
        raise SystemExit(f"refused: SFT settings {wrong} are not A42.6's {SFT_REGISTERED}")
    if args.seed != args.student:
        raise SystemExit(f"refused: student s{args.student} trains at seed {args.student}, not {args.seed}")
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


def preset_for(objective, arm: str):
    """The registered preset of a trained arm."""
    return getattr(objective, artifacts.ARM_PRESETS[arm])


def run_grpo(args) -> dict:
    from leaguetst.rl4.core import make_core
    from leaguetst.rl4.llm.stack import build
    from leaguetst.rl4.llm.trainer import GRPOTrainer, TrainConfig

    if not args.bundle:
        raise SystemExit("refused: a registered run guards with the training bundle's guard record (--bundle; "
                         "A42.23 CG29)")
    spec = models.get(args.model)
    objective = importlib.import_module("leaguetst.rl4.objective")
    preset = preset_for(objective, args.arm)
    if args.updates is not None:
        preset = replace(preset, trainer=replace(preset.trainer, updates=args.updates))
    algo = preset.algo
    student = artifacts.sft_dir(args.root, args.policy_index)
    if not artifacts.verify_checkpoint(student):
        raise SystemExit(f"SFT student {student} fails its sha256 check")
    init = student / "adapter"
    reference = preset.trainer.kl_reference
    if reference not in ("sft", "base"):
        raise SystemExit(f"unknown KL reference {reference}")
    ref = init if float(algo.kl) > 0 and reference == "sft" else None
    prompt = PromptSpec(reasoning_tokens=args.reasoning, encoding=args.encoding)
    decode = DecodeSpec.capped(preset.trainer.max_new_tokens, args.reasoning, preset.trainer.temperature)
    out_dir = artifacts.policy_dir(args.root, args.arm, args.policy_index, args.rerun_tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    core = make_core(preset, seed=args.policy_index, bundle=args.bundle)
    tok, model, policy = build(args.model, args.backend, args.device, prompt, decode, init_adapter=init,
                               ref_adapter=ref, speed_log=out_dir / "speed.jsonl",
                               vllm_kwargs={"gpu_memory_utilization": args.gpu_memory_utilization},
                               feasible=getattr(core, "feasible", None))
    cfg = TrainConfig.from_preset(preset, args.arm, policy_index=args.policy_index, micro_batch=args.micro_batch,
                                  eval_every=args.eval_every, checkpoint_every=args.checkpoint_every,
                                  patience=args.patience, seed=args.seed, rerun_tag=args.rerun_tag)
    trainer = GRPOTrainer(model, tok, policy, core, cfg, args.root, spec, algo=algo, objective=objective,
                          ref_adapter="ref" if ref is not None else None, device=args.device,
                          extra_config={"core": "leaguetst.rl4.core:make_core",
                                        "bundle_record_sha256": core.guard.record_sha256,
                                        "preset": artifacts.plain_config(preset), "sft_student": str(student.relative_to(Path(args.root))),
                                        "sft_adapter_sha256": json.loads((student / "checkpoint.json").read_text())
                                        ["adapter_sha256"]})
    from leaguetst.rl4.llm.trainer import PolicyFailed

    try:
        return trainer.run(resume=args.resume)
    except PolicyFailed as failed:
        print(f"policy marked failed, not relaunched: {failed}")
        return {"failed": str(failed)}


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
