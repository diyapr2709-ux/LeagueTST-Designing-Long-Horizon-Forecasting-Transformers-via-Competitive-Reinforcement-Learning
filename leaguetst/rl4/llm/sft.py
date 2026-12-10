"""Supervised warm start from teacher searches (TPE or Claude episodes in JSONL), in the policy's own prompt.

Each JSONL row is one step of one teacher search (episode_rows writes them
from a Trajectory):

    {"teacher": "tpe", "episode_id": "...", "table_id": "...", "step": 3, "terminal_return": 0.83, "k": 8,
     "observation": {"table_id", "fields", "history": [[config, score, epochs], ...], "budget_used",
                     "budget_total", "anonymised"},
     "proposals": [config, ...]}

Targets are actions only (critic, item 3): the prompt is rendered from the
observation exactly as the policy renders it, and the target is an empty
reasoning span, the proposals as one compact JSON list, and the end-of-turn
token. Teacher text never enters a target, so no teacher reasoning (and no
name it might contain) is distilled. Rejection sampling keeps the best
fraction of each table's episodes by terminal return (ReST-EM). Rows on
held-out tables are refused; rows whose proposals the strict parser would
reject are dropped and counted. The student is a LoRA adapter saved with
sha256 and its config under artifacts.sft_dir(root, i), one per policy seed.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from leaguetst.rl4.interfaces import Observation, Trajectory
from leaguetst.rl4.llm import artifacts
from leaguetst.rl4.llm.generate import derive_seed, use_adapter
from leaguetst.rl4.llm.policy import prompt_token_ids
from leaguetst.rl4.llm.prompt import PromptSpec, parse_completion, plain, target_text
from leaguetst.rl4.llm.screens import refuse_held_out


@dataclass(frozen=True)
class SFTConfig:
    student: int = 0
    epochs: int = 2
    lr: float = 1e-4
    batch_size: int = 16
    micro_batch: int = 4
    max_grad_norm: float = 1.0
    keep_fraction: float = 0.5
    seed: int = 0


@dataclass
class Example:
    prompt: list[int]
    target: list[int]
    table_id: str
    episode_id: str


def observation_to_dict(obs: Observation) -> dict[str, Any]:
    return {"table_id": obs.table_id, "fields": {f: [plain(v) for v in vs] for f, vs in obs.fields.items()},
            "history": [[{f: plain(v) for f, v in c.items()}, float(s), float(e)] for c, s, e in obs.history],
            "budget_used": float(obs.budget_used), "budget_total": float(obs.budget_total),
            "anonymised": bool(obs.anonymised)}


def observation_from_dict(row: Mapping[str, Any]) -> Observation:
    return Observation(row["table_id"], {f: list(vs) for f, vs in row["fields"].items()},
                       [(dict(c), float(s), float(e)) for c, s, e in row["history"]], float(row["budget_used"]),
                       float(row["budget_total"]), bool(row["anonymised"]))


def episode_rows(trajectory: Trajectory, teacher: str, episode_id: str) -> list[dict[str, Any]]:
    """One JSONL row per step of a teacher search."""
    rows = []
    for step, (obs, out) in enumerate(trajectory.steps):
        rows.append({"teacher": teacher, "episode_id": episode_id, "table_id": trajectory.table_id, "step": step,
                     "terminal_return": float(trajectory.terminal_reward),
                     "k": int(getattr(out, "k", 0) or max(len(out.proposals), 1)),
                     "observation": observation_to_dict(obs),
                     "proposals": [{f: plain(v) for f, v in c.items()} for c in out.proposals]})
    return rows


def write_rows(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    for row in rows:
        artifacts.append_jsonl(path, row)


def load_rows(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def select_episodes(rows: Sequence[Mapping[str, Any]], keep_fraction: float = 0.5) -> list[Mapping[str, Any]]:
    """Rows of the best ceil(fraction x n) episodes of each table by terminal return (ties by episode id)."""
    if not 0 < keep_fraction <= 1:
        raise ValueError("keep_fraction must be in (0, 1]")
    returns: dict[str, dict[str, float]] = {}
    for row in rows:
        returns.setdefault(row["table_id"], {})[row["episode_id"]] = float(row["terminal_return"])
    keep = set()
    for table, episodes in returns.items():
        ranked = sorted(episodes, key=lambda e: (-episodes[e], e))
        keep |= {(table, e) for e in ranked[:math.ceil(keep_fraction * len(ranked))]}
    return [row for row in rows if (row["table_id"], row["episode_id"]) in keep]


def build_examples(rows: Sequence[Mapping[str, Any]], tokenizer, prompt_spec: PromptSpec,
                   chat_kwargs: Mapping[str, Any] | None = None, end_token: str = "<|im_end|>"
                   ) -> tuple[list[Example], dict[str, int]]:
    """(prompt ids, action-only target ids) per usable row, and counts of what was dropped and why."""
    refuse_held_out({row["table_id"] for row in rows} | {row["observation"]["table_id"] for row in rows})
    end_id = tokenizer.convert_tokens_to_ids(end_token)
    examples, dropped = [], {"no_proposals": 0, "rejected_by_parser": 0}
    for row in rows:
        obs = observation_from_dict(row["observation"])
        proposals = [dict(p) for p in row["proposals"]]
        if not proposals:
            dropped["no_proposals"] += 1
            continue
        k = max(int(row.get("k", len(proposals))), len(proposals))
        text = target_text(proposals, obs, prompt_spec)
        parsed = parse_completion(text, obs, k, prompt_spec)
        if parsed.error or parsed.rejected or len(parsed.configs) != len(proposals):
            dropped["rejected_by_parser"] += 1
            continue
        prompt = prompt_token_ids(tokenizer, obs, k, prompt_spec, chat_kwargs)
        target = list(tokenizer.encode(text, add_special_tokens=False)) + [end_id]
        examples.append(Example(prompt, target, row["table_id"], str(row["episode_id"])))
    return examples, dropped


def train_sft(model, tokenizer, examples: Sequence[Example], cfg: SFTConfig, root: str | Path, model_spec,
              prompt_spec: PromptSpec, adapter: str = "policy", device: str = "cpu",
              extra_config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Token-mean cross-entropy on the targets; saves the student with sha256 and config."""
    import torch

    from leaguetst.rl4.llm.trainer import sequence_logprobs

    if not examples:
        raise ValueError("no SFT examples")
    out = artifacts.sft_dir(root, cfg.student)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(derive_seed(cfg.seed, cfg.student, 21))
    rng = np.random.default_rng(derive_seed(cfg.seed, cfg.student, 22))
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("the model has no trainable parameters; attach a trainable LoRA adapter first")
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    losses, start = [], time.perf_counter()
    model.train()
    with use_adapter(model, adapter):
        for epoch in range(cfg.epochs):
            order = rng.permutation(len(examples))
            for first in range(0, len(order), cfg.batch_size):
                batch = order[first:first + cfg.batch_size]
                tokens = sum(len(examples[i].target) for i in batch)
                optimizer.zero_grad(set_to_none=True)
                total = 0.0
                for m in range(0, len(batch), cfg.micro_batch):
                    micro = batch[m:m + cfg.micro_batch]
                    logp = sequence_logprobs(model, [examples[i].prompt for i in micro],
                                             [examples[i].target for i in micro], 1.0, device, pad, with_grad=True)
                    loss = -torch.stack([row.sum() for row in logp]).sum() / tokens
                    loss.backward()
                    total += float(loss.detach())
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                optimizer.step()
                losses.append({"epoch": epoch, "loss": total, "tokens": tokens})
    model.eval()
    for row in losses:
        artifacts.append_jsonl(out / "sft_log.jsonl", row)
    config = {"sft": cfg, "prompt": prompt_spec, "model": model_spec.record(), "adapter": adapter,
              "examples": len(examples), "tables": len({e.table_id for e in examples}),
              "episodes": len({(e.table_id, e.episode_id) for e in examples}), "targets": "actions_only",
              **dict(extra_config or {})}
    record = artifacts.save_checkpoint(model, adapter, out, config,
                                       {"student": cfg.student, "seconds": time.perf_counter() - start,
                                        "first_loss": losses[0]["loss"], "last_loss": losses[-1]["loss"]})
    return record
