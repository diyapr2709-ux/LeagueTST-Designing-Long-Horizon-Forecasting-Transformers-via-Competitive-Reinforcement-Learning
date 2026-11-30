"""GPU side of E4b version 2 (docs/prereg_E4b.md): training and deployment.

leaguetst/architect/llm.py holds E4's code and stays frozen (its digest is in
docs/e4_rerun.sha256); E4b re-runs E4's league arm with it, through
``run_job`` below with job["code"] == "e4". Version 2 keeps E4's model,
LoRA, optimiser, KL weight and estimator, group size, step count, sampler and
prompt, and changes what docs/E4b_diagnosis.md supports
(leaguetst.architect.league2): relabelled training episodes, decoding over
unseen configs only, rivals in the reward through pooled ranks, and
constant-scale advantages. The loss sums over tokens and divides by a
constant (the longest canonical config in tokens), as Dr. GRPO does.

The device is a job field ("cuda" by default), so a tiny model can run the
whole loop on the CPU in the tests. transformers and peft are imported lazily.
"""

from __future__ import annotations

import json
import math
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

from leaguetst.architect.league2 import (
    SearchLog, TokenCache, UnseenTrie, describe_relabelling, draw_rivals, group_advantages, relabel_table, relabelling,
    run_search, score_proposals,
)
from leaguetst.architect.llm import END_TOKEN, PACKAGES, sampling_config
from leaguetst.architect.prompt import build_messages
from leaguetst.search.replay import BudgetExhausted, Oracle, Space, Table

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
ON_POLICY_LIMIT = 0.05


def load(model_name: str, revision: str | None, device: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, revision=revision)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision, dtype=torch.bfloat16).to(device)
    return tok, model


def token_cache(tok, space: Space, anonymous: bool = False) -> TokenCache:
    return TokenCache(lambda text: tok.encode(text, add_special_tokens=False), space, tok.convert_tokens_to_ids(END_TOKEN),
                      anonymous)


def generate(tok, model, messages, n: int, temperature: float, trie: UnseenTrie, device: str, max_new_tokens: int = 112):
    """n completions under the unseen trie, their config ids, and the log-probabilities the sampler drew them with."""
    import torch

    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt")["input_ids"][0].to(device)
    length = ids.shape[0]
    with torch.no_grad():
        out = model.generate(input_ids=ids.unsqueeze(0).repeat(n, 1),
                             attention_mask=torch.ones(n, length, device=device, dtype=torch.long),
                             generation_config=sampling_config(tok, temperature, max_new_tokens),
                             prefix_allowed_tokens_fn=lambda _b, sent: trie.allowed(sent[length:].tolist()),
                             output_scores=True, return_dict_in_generate=True)
    completions = out.sequences[:, length:]
    steps = torch.stack(out.scores, dim=1).float().log_softmax(dim=-1)
    sampled = steps.gather(-1, completions[:, : steps.shape[1]].unsqueeze(-1)).squeeze(-1)
    cids = [trie.config_of(row) for row in completions.tolist()]
    return ids, completions, cids, sampled


def sequence_logp(net, ids, completions, trie: UnseenTrie, pad_id: int, device: str, with_grad: bool):
    """Per-token log-probabilities under the masked sampling distribution, the mask, and the mean entropy at
    decision positions (positions where the trie allows more than one token)."""
    import torch

    group, length = completions.shape[0], ids.shape[0]
    full = torch.cat([ids.unsqueeze(0).repeat(group, 1), completions], dim=1)
    mask = (completions != pad_id).float()
    attention = torch.cat([torch.ones(group, length, device=device), mask], dim=1)
    context = torch.enable_grad() if with_grad else torch.no_grad()
    with context:
        logits = net(input_ids=full, attention_mask=attention, logits_to_keep=completions.shape[1] + 1).logits[:, :-1].float()
        allowed = torch.zeros_like(logits, dtype=torch.bool)
        decision = torch.zeros(completions.shape, dtype=torch.bool, device=device)
        for i, row in enumerate(completions.tolist()):
            for t in range(len(row)):
                options = trie.allowed(row[:t])
                allowed[i, t, options] = True
                decision[i, t] = len(options) > 1
        logits = logits.masked_fill(~allowed, float("-inf"))
        logprobs = torch.log_softmax(logits, dim=-1)
        chosen = logprobs.gather(-1, completions.unsqueeze(-1)).squeeze(-1)
        logp = torch.where(mask > 0, chosen, torch.zeros_like(chosen))
    with torch.no_grad():
        detached = logprobs.detach()
        plogp = torch.where(allowed, detached.exp() * detached, torch.zeros_like(detached))
        entropy = -plogp.sum(dim=-1)
        chosen_positions = decision & (mask > 0)
        mean_entropy = float(entropy[chosen_positions].mean()) if bool(chosen_positions.any()) else 0.0
    return logp, mask, mean_entropy, int(chosen_positions.sum())


def device_name(device: str) -> str:
    import torch

    return torch.cuda.get_device_name(0) if device.startswith("cuda") else device


def train(job: dict[str, Any], loaded=None) -> dict[str, Any]:
    """Version-2 GRPO with LoRA on relabelled episodes of the source table."""
    import torch
    from peft import LoraConfig, get_peft_model

    seed = int(job["seed"])
    device = job.get("device", "cuda")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tok, base = loaded or load(job["model"], job.get("revision"), device)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    base.config.use_cache = False
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM", target_modules=LORA_TARGETS)
    model = get_peft_model(base, lora)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=float(job.get("lr", 1e-4)))
    table = Table(job["rows"])
    space = Space(table.ids)
    cache = token_cache(tok, space)
    dataset, horizon = job["dataset"], int(job["horizon"])
    group, beta = int(job.get("group", 8)), float(job.get("beta", 0.04))
    n_rivals, mode = int(job.get("n_rivals", 4)), job.get("rivals", "strength")
    noise, relabel = float(job.get("noise_sd", 0.0)), bool(job.get("relabel", True))
    temperature = float(job.get("temperature", 1.0))
    norm = float(cache.max_len)

    episode, mapping_info, oracle, history = 0, {}, None, {}
    # Balanced relabelling (prereg_E4b.md addendum 1, N2): the instance-norm map alternates between kept and
    # swapped from a random start, so no policy sees one side favoured in most episodes.
    swap_start = int(rng.integers(2)) if relabel else 0

    def start_episode():
        nonlocal episode, mapping_info, oracle, history
        episode += 1
        swap = (episode + swap_start) % 2 == 0
        mapping = relabelling(space, rng, swap_instance_norm=swap) if relabel else {c: c for c in space.ids}
        mapping_info = describe_relabelling(mapping, space)
        oracle = Oracle(relabel_table(table, mapping), int(job["episode_budget"]), seed * 1000 + episode, noise)
        history = {}

    start_episode()
    rows, training_epochs = [], 0
    for step in range(1, int(job["steps"]) + 1):
        start = time.time()
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        messages = build_messages(dataset, horizon, space, list(history.items()))
        trie = UnseenTrie(cache, history)
        model.eval()
        ids, completions, cids, sampled_logp = generate(tok, model, messages, group, temperature, trie, device)
        log = SearchLog()
        spent_before = oracle.spent
        try:
            rewards = score_proposals(oracle, cids, history, log)
        except BudgetExhausted:
            # As in E4: the step's partial lookups count as training epochs, no update, a new episode starts.
            training_epochs += oracle.spent - spent_before
            start_episode()
            continue
        training_epochs += oracle.spent - spent_before
        rivals = draw_rivals([(c, -math.log(v)) for c, v in history.items()], n_rivals, mode, rng)
        info = group_advantages(rewards, [r for _, r in rivals])
        for reward, cid in zip(rewards, cids):
            if reward is not None and cid is not None:
                history[cid] = math.exp(-reward)
        advantages = torch.tensor(info["advantages"], dtype=torch.float32, device=device)

        model.train()
        logp, mask, entropy, decisions = sequence_logp(model, ids, completions, trie, tok.pad_token_id, device, True)
        width = min(sampled_logp.shape[1], logp.shape[1])
        diff = (logp[:, :width].detach() - sampled_logp[:, :width]).abs()
        diff = torch.where(mask[:, :width] > 0, diff, torch.zeros_like(diff))
        onpolicy_gap = float(diff.max())
        onpolicy_mean = float(diff.sum() / mask[:, :width].sum().clamp(min=1))
        if onpolicy_mean > ON_POLICY_LIMIT:
            raise RuntimeError(f"sampled and scored log-probabilities differ by {onpolicy_mean:.3f} per token on average")
        with model.disable_adapter():
            ref_logp, _, _, _ = sequence_logp(model, ids, completions, trie, tok.pad_token_id, device, False)
        delta = (ref_logp - logp).clamp(-20, 20)
        kl = torch.exp(delta) - delta - 1.0
        per_token = -(advantages.unsqueeze(1) * logp) + beta * kl
        loss = ((per_token * mask).sum(dim=1) / norm).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        optimizer.step()

        valid = [r for r in rewards if r is not None]
        rows.append({
            "step": step, "episode": episode, "relabelling": mapping_info, "loss": float(loss.detach()),
            "kl": float((kl.detach() * mask).sum() / mask.sum()), "kl_per_decision": float((kl.detach() * mask).sum() / max(decisions, 1)),
            "entropy": entropy, "grad_norm": grad_norm,
            "reward_mean": float(np.mean(valid)) if valid else None, "reward_sd": float(np.std(valid)) if valid else None,
            "invalid": log.invalid, "duplicates": log.duplicates, "distinct": len({c for c in cids if c}),
            "rivals": len(rivals), "rival_reward_mean": float(np.mean([r for _, r in rivals])) if rivals else None,
            "rivals_changed": info["rivals_changed"], "rivals_corr": info["rivals_corr"], "zero_variance": info["zero_variance"],
            "advantages": [round(float(a), 6) for a in info["advantages"]], "advantage_sd": float(np.std(info["advantages"])),
            "proposals": [[c, (round(math.exp(-r), 8) if r is not None else None)] for c, r in zip(cids, rewards)],
            "rival_ids": [[c, round(math.exp(-r), 8)] for c, r in rivals],
            "best_in_history": min(history.values()) if history else None, "unseen": len(trie.ids),
            "onpolicy_gap": onpolicy_gap, "onpolicy_mean": onpolicy_mean, "seconds": time.time() - start,
            "peak_gb": (torch.cuda.max_memory_allocated() / 2**30) if device.startswith("cuda") else None,
            "training_epochs": training_epochs,
        })
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()
               if k not in ("proposals", "rival_ids", "advantages", "relabelling")}, flush=True)
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir / "adapter"))
    return {"adapter": str(out_dir / "adapter"), "log": rows, "training_epochs": training_epochs, "episodes": episode,
            "seconds": float(sum(r["seconds"] for r in rows)), "gpu": device_name(device), "code": "v2",
            "job": {k: v for k, v in job.items() if k != "rows"}}


def search(job: dict[str, Any], loaded=None) -> list[dict[str, Any]]:
    """Deployments (a saved version-2 adapter) or prompted searches (no adapter) under unseen decoding, one per seed."""
    import torch

    device = job.get("device", "cuda")
    tok, model = loaded or load(job["model"], job.get("revision"), device)
    if job.get("adapter"):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, job["adapter"])
    model.eval()
    table = Table(job["rows"])
    space = Space(table.ids)
    cache = token_cache(tok, space)
    temperature = float(job.get("temperature", 1.0))
    results = []
    for seed in job["seeds"]:
        torch.manual_seed(seed)
        oracle = Oracle(table, int(job["budget"]), int(seed), float(job.get("noise_sd", 0.0)))
        start = time.time()
        log = run_search(oracle, space, job["dataset"], int(job["horizon"]),
                         lambda messages, n, seen: generate(tok, model, messages, n, temperature, UnseenTrie(cache, seen),
                                                            device)[2],
                         group=int(job.get("group", 8)))
        results.append({"method": job["method"], "seed": seed, "spent": oracle.spent, "lookups": len(oracle.charged),
                        "trace": oracle.trace, "charges": [list(c) for c in oracle.charges], "steps": log.steps,
                        "proposals": log.proposals, "invalid": log.invalid, "duplicates": log.duplicates,
                        "reasons": log.reasons, "groups": log.groups, "seconds": time.time() - start, "gpu": device_name(device),
                        "noise_sd": float(job.get("noise_sd", 0.0)), "code": "v2"})
    return results


def environment(job: dict[str, Any]) -> dict[str, Any]:
    """Code, packages, model snapshot, device and host behind a record (CLAUDE.md rule 7)."""
    from importlib.metadata import version

    import torch

    device = job.get("device", "cuda")
    cuda = device.startswith("cuda")
    return {"git_hash": job.get("git_hash"), "model_revision": job.get("revision"), "per_gpu": job.get("per_gpu"),
            "backend": job.get("backend"), "device": device, "gpu_name": device_name(device),
            "compute_capability": list(torch.cuda.get_device_capability(0)) if cuda else None,
            "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if cuda else None,
            **host_stamp(), "versions": {name: version(name) for name in PACKAGES}}


def host_stamp() -> dict[str, Any]:
    return {"host": platform.node(), "slurm_job_id": os.environ.get("SLURM_JOB_ID")}


def log_start(kind: str, job: dict[str, Any]) -> None:
    """One line per job start in job["starts_log"], so a policy trained twice (a relaunch after a lost job, which
    leaves no errors.jsonl row) is visible as retried (A29; prereg_E4b.md addendum 1, D7)."""
    if not job.get("starts_log"):
        return
    name = job.get("run_name") or f"{job['method']}:{job['seeds'][0]}"
    with open(job["starts_log"], "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"kind": kind, "run_name": name, "time": time.time(), **host_stamp()}) + "\n")


def run_job(kind: str, job: dict[str, Any]) -> Any:
    """Entry point for one worker process: E4's frozen code for job["code"] == "e4", version 2 otherwise.

    E4's records get the host and Slurm job id here, since leaguetst/architect/llm.py is frozen (D4).
    """
    log_start(kind, job)
    if job.get("code") == "e4":
        from leaguetst.architect.llm import run_job as run_e4

        result = run_e4(kind, job)
        records = [result] if isinstance(result, dict) else result
        for record in records:
            record.setdefault("env", {}).update(host_stamp())
        return result
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    try:
        result = train(job) if kind == "train" else search(job)
        env = environment(job)
        for record in [result] if isinstance(result, dict) else result:
            record["env"] = env
        if kind == "train":
            from leaguetst.architect.runner import provenance

            Path(job["out_dir"], "provenance.json").write_text(json.dumps(provenance(job)))
    except Exception as error:  # reported back to the driver, which logs it
        return {"error": repr(error), "kind": kind, "job": {k: v for k, v in job.items() if k != "rows"}, "env": host_stamp()}
    return result
