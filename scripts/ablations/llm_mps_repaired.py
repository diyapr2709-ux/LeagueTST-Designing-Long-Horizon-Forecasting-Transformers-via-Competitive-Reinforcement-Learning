"""Repaired GRPO on the Mac (torch MPS): exploratory arms beside AB3 (AB3 addendum 5, 2026-11-28; no registered test).

AB3's policies, trained on ETTh1 with scripts/ablations/llm_mps.py, collapse onto
RevIN-off (96 to 100 percent of their ILI lookups) and are worse than the
untrained model on ILI. docs/strategy_scout_2026-11-27.md (section 2, row S6)
names the ingredients the GRPO literature diagnoses: within-group std
normalisation of a near-tied reward (Dr. GRPO, 2503.20783), updates on
all-tied groups (DAPO, 2503.14476), the mode-seeking reverse KL (DPH-RL,
2509.07430; EvoTune, 2504.05108) and an absolute rather than
incumbent-relative reward (CALM, 2505.12285).

This file imports the model work, the search episode and the frozen rules from
llm_mps.py and carries its own copy of train() with one flag per repair. Every
flag defaults to the AB3 behaviour, so with no flags the update is llm_mps.py's
exactly (and the method name carries the tag ``ab3`` so it never collides with
AB3's own names):

* ``--advantage {std,centered}``: std is AB3's ``(own - everyone.mean()) /
  (everyone.std() + 1e-6)``; centered is ``own - everyone.mean()`` (Dr. GRPO).
* ``--skip-tied``: skip the update when the eight own rewards are all equal
  (``np.ptp(own) == 0``, tested on the own rewards, not on the rivals), and log
  the skip (DAPO dynamic sampling, without resampling).
* ``--kl {reverse,forward}``: reverse is AB3's k3 estimator on the sampled
  token; forward is the exact token-level KL(p_ref || pi) over the allowed
  tokens, ``sum_a p_ref(a) (log p_ref(a) - log pi(a))`` (EvoTune, DPH-RL).
* ``--reward {raw,incumbent}``: raw is -log val MSE (the frozen score_group);
  incumbent is the CALM form relative to the incumbent ``min(history.values())``
  taken before the history update. With ``r`` the raw reward, ``r_inc = -log
  incumbent`` and ``delta = r - r_inc`` (the signed improvement in reward units),
  the transformed reward is ``1 + delta`` if ``delta > 0`` (the proposal beats the
  incumbent) and ``0.5 * delta`` otherwise (worse, or equal: 0). The transform
  is applied to the own rewards and the rival rewards before the wasted-proposal
  fill, so a wasted proposal still scores the group minimum minus one; with an
  empty history there is no incumbent and the reward is raw.
* ``--revin-on-deploy``: at deployment only, the trie is built from the configs
  with instance_norm on, so the policy can only write a RevIN-on config. The
  prompt still shows the full space and the Oracle still charges the full
  table: a decoding constraint, not a prompt change.

Outputs follow llm_mps.py's layout (results/ablations/mps/<item>/<target>_T<h>/
<method>_runs.jsonl and training.jsonl) so llm_tests.runs_of can read them.
Every record carries the git hash, the flag set and the label "exploratory".
Deployment seeds are p, p + 10, p + 20, ... for ``--searches`` searches of
policy p, since runs are de-duplicated on (method, seed).

    .venv-llm/bin/python scripts/ablations/llm_mps_repaired.py steps --source ETTh1 --target ILI \\
        --policies 10 --steps 30 --searches 3 --advantage centered --skip-tied --item ABL_G_repair_mps
    .venv-llm/bin/python scripts/ablations/llm_mps_repaired.py steps --source ETTh1 --target ILI \\
        --policies 10 --steps 30 --searches 3 --advantage centered --skip-tied --kl forward --item ABL_G_repair_mps
    .venv-llm/bin/python scripts/ablations/llm_mps_repaired.py deploy-only --level 30 --searches 3 \\
        --revin-on-deploy --item ABL_G_repair_mps

``deploy-only`` loads the LoRA adapters that the AB3 steps run saved under
results/runs/ABL_G_steps_mps/adapters/ (gitignored, present on the Mac that
trained them) and deploys them on the target with the given deployment flags,
so a decoding repair can be tested without retraining.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import llm_mps  # noqa: E402
from llm_mps import (  # noqa: E402
    CHECKPOINTS, DEVICE, ON_POLICY_LIMIT, OUT, ROOT, _parts, append, base_job, environment, generate, load,
)
from leaguetst.architect import runner  # noqa: E402
from leaguetst.architect.constrained import ConfigTrie, canonical_text  # noqa: E402
from leaguetst.architect.episode import EpisodeLog, fill_wasted, run_episode, score_group  # noqa: E402
from leaguetst.architect.llm import END_TOKEN, RIVAL_POOL, make_trie  # noqa: E402
from leaguetst.architect.prompt import build_messages  # noqa: E402
from leaguetst.search.replay import BudgetExhausted, Oracle, Space, Table  # noqa: E402

LABEL = "exploratory"
DEFAULT_ITEM = "ABL_G_repair_mps"
AB3_ADAPTERS = ROOT / "results" / "runs" / "ABL_G_steps_mps" / "adapters"

DEFAULT_FLAGS: dict[str, Any] = {"advantage": "std", "skip_tied": False, "kl": "reverse", "reward": "raw",
                                 "revin_on_deploy": False}


# ------------------------------------------------------------ pure functions

def advantage(own: np.ndarray, everyone: np.ndarray, mode: str = "std") -> np.ndarray:
    """Group advantages of the own rewards against the group plus rivals.

    ``std`` is llm_mps.py's formula; ``centered`` drops the std division (Dr. GRPO).
    """
    own, everyone = np.asarray(own, dtype=float), np.asarray(everyone, dtype=float)
    if mode == "std":
        return (own - everyone.mean()) / (everyone.std() + 1e-6)
    if mode == "centered":
        return own - everyone.mean()
    raise ValueError(f"unknown advantage {mode!r}")


def tied(own) -> bool:
    """True when the own rewards (after the wasted fill) are all equal; rivals do not enter."""
    own = np.asarray(own, dtype=float)
    return own.size > 0 and float(np.ptp(own)) == 0.0


def incumbent_reward(reward: float | None, incumbent_mse: float | None) -> float | None:
    """CALM-form reward relative to the incumbent (see the module docstring for the formula)."""
    if reward is None or incumbent_mse is None:
        return reward
    delta = reward - (-math.log(incumbent_mse))
    return 1.0 + delta if delta > 0 else 0.5 * delta


def transform_rewards(rewards: list[float | None], rival_rewards: list[float], incumbent_mse: float | None,
                      mode: str = "raw") -> tuple[list[float | None], list[float]]:
    """Apply the reward transform to own and rival rewards before the wasted-proposal fill."""
    if mode == "raw":
        return list(rewards), list(rival_rewards)
    if mode == "incumbent":
        return ([incumbent_reward(r, incumbent_mse) for r in rewards],
                [incumbent_reward(r, incumbent_mse) for r in rival_rewards])
    raise ValueError(f"unknown reward {mode!r}")


def reverse_kl(logp, ref_logp):
    """llm_mps.py's k3 estimator on the sampled token: exp(d) - d - 1 with d = log p_ref - log pi, clamped."""
    import torch

    delta = (ref_logp - logp).clamp(-20, 20)
    return torch.exp(delta) - delta - 1.0


def forward_kl(full_logp, full_ref_logp):
    """Token-level KL(p_ref || pi) = sum over allowed tokens of p_ref (log p_ref - log pi).

    ``full_*`` are masked log-softmaxes of shape (group, width, tokens) with -inf at
    disallowed tokens; both come from the same trie so they share the mask. A token
    with p_ref = 0 contributes nothing; the log-ratio is clamped like the reverse estimator.
    """
    import torch

    valid = torch.isfinite(full_ref_logp) & torch.isfinite(full_logp)
    ref = torch.where(valid, full_ref_logp, torch.zeros_like(full_ref_logp))
    pi = torch.where(valid, full_logp, torch.zeros_like(full_logp))
    terms = torch.exp(ref) * (ref - pi).clamp(-20, 20)
    return torch.where(valid, terms, torch.zeros_like(terms)).sum(dim=-1)


def revin_on_ids(space) -> list[str]:
    """Config ids of ``space`` with instance_norm on (the RevIN-on half of the table)."""
    return [c for c in space.ids if space.choices[c]["instance_norm"]]


def revin_on_space(space: Space) -> Space:
    return Space(revin_on_ids(space))


def flag_tags(flags: dict[str, Any]) -> list[str]:
    tags = []
    if flags.get("advantage", "std") == "centered":
        tags.append("centered")
    if flags.get("skip_tied", False):
        tags.append("tied")
    if flags.get("kl", "reverse") == "forward":
        tags.append("fkl")
    if flags.get("reward", "raw") == "incumbent":
        tags.append("inc")
    if flags.get("revin_on_deploy", False):
        tags.append("revin")
    return tags


def method_name(source: str, step: int, flags: dict[str, Any], stem: str = "grpo_league_from") -> str:
    """``grpo_league_from_ETTh1_steps30_centered_tied_fkl_mps``; the tag ``ab3`` marks the default flag set."""
    tags = flag_tags(flags) or ["ab3"]
    return f"{stem}_{source}_steps{step}_{'_'.join(tags)}_mps"


def run_name(source: str, seed: int, flags: dict[str, Any]) -> str:
    tags = [t for t in flag_tags(flags) if t != "revin"] or ["ab3"]
    return f"grpo_league_{source}_seed{seed}_{'_'.join(tags)}"


def deployment_seeds(policy: int, searches: int) -> list[int]:
    """Seeds p, p + 10, p + 20, ...: distinct across the ten policies and across searches."""
    return [policy + 10 * k for k in range(searches)]


def flags_of(args) -> dict[str, Any]:
    return {"advantage": getattr(args, "advantage", "std"), "skip_tied": bool(getattr(args, "skip_tied", False)),
            "kl": getattr(args, "kl", "reverse"), "reward": getattr(args, "reward", "raw"),
            "revin_on_deploy": bool(getattr(args, "revin_on_deploy", False))}


def provenance(job: dict[str, Any], flags: dict[str, Any], **extra) -> dict[str, Any]:
    return {"git_hash": job["git_hash"], "flags": dict(flags), "label": LABEL, "script": "llm_mps_repaired.py", **extra}


# ---------------------------------------------------------------- model work

def sequence_logp_full(net, tok, ids, completions, trie: ConfigTrie | None, with_grad: bool):
    """llm_mps.sequence_logp plus the masked log-softmax over the allowed tokens.

    Returns (logp, mask, full_logp, tokens): ``logp`` and ``mask`` as llm_mps.sequence_logp,
    ``full_logp`` of shape (group, width, len(tokens)) with -inf at disallowed tokens, and the
    sorted token list that indexes its last axis (the same for policy and reference under one trie).
    """
    import torch

    group, width = completions.shape
    mask = (completions != tok.pad_token_id).float()
    decoder, head = _parts(net)
    with torch.enable_grad() if with_grad else torch.no_grad():
        out = decoder(input_ids=ids.unsqueeze(0), use_cache=True)
        cache = out.past_key_values
        cache.batch_repeat_interleave(group)
        hidden = out.last_hidden_state[:, -1:].expand(group, 1, -1)
        if width > 1:
            rest = decoder(input_ids=completions[:, :-1], past_key_values=cache, use_cache=True).last_hidden_state
            hidden = torch.cat([hidden, rest], dim=1)
        if trie is None:
            logits, target, tokens = head(hidden).float(), completions, None
        else:
            options = [[trie.allowed(row[:t]) for t in range(width)] for row in completions.tolist()]
            tokens = sorted({a for row in options for allowed in row for a in allowed} | set(completions.flatten().tolist()))
            column = {t: i for i, t in enumerate(tokens)}
            logits = (hidden @ head.weight[torch.tensor(tokens, device=DEVICE)].T).float()
            allowed_mask = torch.zeros(logits.shape, dtype=torch.bool)
            for i, row in enumerate(options):
                for t, allowed in enumerate(row):
                    allowed_mask[i, t, [column[a] for a in allowed]] = True
            logits = logits.masked_fill(~allowed_mask.to(DEVICE), float("-inf"))
            target = torch.tensor([[column[t] for t in row] for row in completions.tolist()], device=DEVICE)
        full_logp = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
        logp = full_logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
        logp = torch.where(mask > 0, logp, torch.zeros_like(logp))
    return logp, mask, full_logp, tokens


# ------------------------------------------------------------ search and GRPO

def search(job: dict[str, Any], tok=None, model=None, revin_on_deploy: bool = False) -> dict[str, Any]:
    """llm_mps.search with an optional RevIN-on decoding trie; prompt, Oracle and scoring see the full space."""
    import torch

    model.eval()
    table = Table(job["rows"])
    space = Space(table.ids)
    anonymous = bool(job.get("anonymous", False))
    decode_space = revin_on_space(space) if revin_on_deploy else space
    trie = make_trie(tok, decode_space, anonymous) if job.get("constrained", True) else None
    seed = int(job["seed"])
    generator = torch.Generator().manual_seed(seed)
    oracle = Oracle(table, int(job["budget"]), seed, float(job["noise_sd"]))
    start = time.time()
    marks: list[int] = []

    def propose(messages, n):
        marks.append(len(oracle.charges))
        return generate(tok, model, messages, n, trie, generator)[2]

    log = run_episode(oracle, space, job["dataset"], int(job["horizon"]), propose, group=8, anonymous=anonymous)
    return {"method": job["method"], "seed": seed, "spent": oracle.spent, "lookups": len(oracle.charged),
            "trace": oracle.trace, "charges": [list(c) for c in oracle.charges], "steps": log.steps,
            "proposals": log.proposals, "invalid": log.invalid, "repaired": log.repaired, "repeats": log.repeats,
            "reasons": log.reasons, "step_marks": marks, "seconds": time.time() - start, "noise_sd": float(job["noise_sd"]),
            "decode_configs": len(decode_space.ids), "space_configs": len(space.ids)}


def train(job: dict[str, Any], save, flags: dict[str, Any] | None = None) -> dict[str, Any]:
    """llm_mps.train with the repair flags; with the default flags it is the same update.

    ``save(model, step)`` is called at every checkpoint in ``job["checkpoints"]`` (default CHECKPOINTS).
    """
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict

    flags = {**DEFAULT_FLAGS, **(flags or {})}
    checkpoints = tuple(job.get("checkpoints", CHECKPOINTS))
    seed = int(job["seed"])
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    tok, base = load(job["model"], job["revision"])
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(base, lora)
    rivals = job.get("rivals", "none")
    if rivals == "league":
        model.add_adapter("rival", lora)
        model.set_adapter("default")
    params = [p for n, p in model.named_parameters() if p.requires_grad and ".rival." not in n]
    optimizer = torch.optim.AdamW(params, lr=float(job.get("lr", 1e-4)))
    table = Table(job["rows"])
    space = Space(table.ids)
    trie = make_trie(tok, space, False)
    dataset, horizon = job["dataset"], int(job["horizon"])
    group, n_rivals, beta = 8, 4, float(job.get("beta", 0.04))
    noise = float(job["noise_sd"])
    episodes = 1
    oracle = Oracle(table, int(job["episode_budget"]), seed * 1000 + episodes, noise)
    history: dict[str, float] = {}

    def snapshot():
        return {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model, adapter_name="default").items()}

    snapshots = [snapshot()]
    rows, training_epochs, skipped = [], 0, 0
    for step in range(1, int(job["steps"]) + 1):
        start = time.time()
        messages = build_messages(dataset, horizon, space, list(history.items()), False)
        model.eval()
        ids, completions, texts, sampled_logp = generate(tok, model, messages, group, trie, generator)
        log = EpisodeLog()
        spent_before = oracle.spent
        exhausted = False
        try:
            rewards, cids = score_group(oracle, space, texts, history, False, log, rng)
        except BudgetExhausted:
            exhausted = True
        training_epochs += oracle.spent - spent_before
        if exhausted:
            episodes += 1
            oracle = Oracle(table, int(job["episode_budget"]), seed * 1000 + episodes, noise)
            history = {}
        else:
            rival_rewards: list[float] = []
            pool = list(history)[-RIVAL_POOL:]
            if rivals in ("league", "uniform") and pool:
                if rivals == "league":
                    set_peft_model_state_dict(model, snapshots[int(rng.integers(len(snapshots)))], adapter_name="rival")
                    model.set_adapter("rival")
                    try:
                        encoded = [tok.encode(canonical_text(space.choices[c], False), add_special_tokens=False)
                                   + [tok.convert_tokens_to_ids(END_TOKEN)] for c in pool]
                        width = max(len(e) for e in encoded)
                        padded = torch.tensor([e + [tok.pad_token_id] * (width - len(e)) for e in encoded], device=DEVICE)
                        rival_logp, rival_mask = llm_mps.sequence_logp(model, tok, ids, padded, trie, with_grad=False)
                        scores = (rival_logp * rival_mask).sum(dim=1).tolist()
                    finally:
                        model.set_adapter("default")
                    weights = np.exp(np.array(scores) - max(scores))
                    weights = (weights + 1e-12) / (weights + 1e-12).sum()
                else:
                    weights = None
                picks = rng.choice(len(pool), size=min(n_rivals, len(pool)), replace=False, p=weights)
                rival_rewards = [-math.log(history[pool[i]]) for i in picks]
            incumbent = min(history.values()) if history else None  # before the history update
            for reward, cid in zip(rewards, cids):
                if reward is not None and cid is not None:
                    history[cid] = math.exp(-reward)
            shaped, shaped_rivals = transform_rewards(rewards, rival_rewards, incumbent, flags["reward"])
            filled = fill_wasted(shaped + shaped_rivals)
            own, everyone = np.array(filled[:group]), np.array(filled)
            valid = [r for r in rewards if r is not None]
            common = {"step": step, "episode": episodes,
                      "reward_mean": float(np.mean(valid)) if valid else None, "invalid_rate": log.invalid / group,
                      "repaired_rate": log.repaired / group, "repeat_rate": log.repeats / group,
                      "unique_rate": len({c for c in cids if c}) / group, "rivals": len(rival_rewards),
                      "best_in_history": min(history.values()) if history else None,
                      "training_epochs": training_epochs}
            if flags["skip_tied"] and tied(own):
                skipped += 1
                rows.append({**common, "skipped": "tied", "loss": None, "kl": None, "onpolicy_gap": None,
                             "onpolicy_mean": None, "own_reward": float(own[0]), "seconds": time.time() - start,
                             "driver_gb": torch.mps.driver_allocated_memory() / 2**30})
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            else:
                advantages = torch.tensor(advantage(own, everyone, flags["advantage"]), dtype=torch.float32, device=DEVICE)

                model.train()
                logp, mask, full_logp, _ = sequence_logp_full(model, tok, ids, completions, trie, with_grad=True)
                diff = (logp.detach().cpu() - sampled_logp).abs()
                mask_cpu = mask.cpu()
                diff = torch.where(mask_cpu > 0, diff, torch.zeros_like(diff))
                onpolicy_gap = float(diff.max())
                onpolicy_mean = float(diff.sum() / mask_cpu.sum().clamp(min=1))
                if onpolicy_mean > ON_POLICY_LIMIT:
                    raise RuntimeError(f"sampled and scored {runner.ON_POLICY_STOP} by {onpolicy_mean:.3f} per token on average")
                with model.disable_adapter():
                    ref_logp, _, full_ref_logp, _ = sequence_logp_full(model, tok, ids, completions, trie, with_grad=False)
                if flags["kl"] == "forward":
                    kl = forward_kl(full_logp, full_ref_logp)
                else:
                    kl = reverse_kl(logp, ref_logp)
                per_token = -(advantages.unsqueeze(1) * logp) + beta * kl
                loss = ((per_token * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()

                rows.append({**common, "loss": float(loss.detach()),
                             "kl": float((kl * mask).sum().detach() / mask.sum()),
                             "advantage_abs_mean": float(advantages.abs().mean()),
                             "onpolicy_gap": onpolicy_gap, "onpolicy_mean": onpolicy_mean,
                             "seconds": time.time() - start,
                             "driver_gb": torch.mps.driver_allocated_memory() / 2**30})
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            if step % 5 == 0:
                snapshots.append(snapshot())
        if step in checkpoints:
            save(model, step)
        torch.mps.empty_cache()
    return {"log": rows, "training_epochs": training_epochs, "episodes": episodes, "skipped_tied": skipped,
            "seconds": float(sum(r["seconds"] for r in rows)), "job": {k: v for k, v in job.items() if k != "rows"},
            **provenance(job, flags)}


# -------------------------------------------------------------- plans, records

def deploy(target: dict[str, Any], out: Path, adapter: Path, method: str, seeds: list[int], budget: int,
           flags: dict[str, Any], env_job: dict[str, Any], extra: dict[str, Any] | None = None) -> None:
    """Deploy one saved adapter on the target for every seed not yet in ``out`` (de-duplicated on (method, seed))."""
    from peft import PeftModel

    done = runner.deployed(out)
    todo = [s for s in seeds if (method, s) not in done]
    if not todo or not (adapter / "adapter_config.json").exists():
        return
    tok, base = load(env_job["model"], env_job["revision"])
    model = PeftModel.from_pretrained(base, str(adapter))
    for s in todo:
        record = {**search({**target, "budget": budget, "method": method, "seed": s}, tok, model,
                           revin_on_deploy=flags["revin_on_deploy"]),
                  "env": environment(env_job), **provenance(env_job, flags, adapter=str(adapter), **(extra or {}))}
        append(out / f"{method}_runs.jsonl", record)
        print(f"{method} seed {s}: {record['steps']} steps, {record['lookups']} lookups, {record['seconds']:.0f}s",
              flush=True)
    del model, base


def steps(args) -> None:
    """Train each policy once to ``--steps`` steps, save the adapter at each checkpoint, deploy on the target."""
    flags = flags_of(args)
    source, target = base_job(args.source), base_job(args.target)
    out = OUT / args.item / f"{args.target}_T{target['horizon']}"
    adapters = ROOT / "results" / "runs" / args.item / "adapters"
    checkpoints = tuple(c for c in CHECKPOINTS if c <= args.steps) or (args.steps,)
    stopped = runner.stopped_runs(out)
    finished = {r["job"]["run_name"] for r in runner._read(out / "training.jsonl")}
    for p in range(args.policies):
        name = run_name(args.source, 100 + p, flags)
        job = {**source, "seed": 100 + p, "steps": args.steps, "checkpoints": list(checkpoints),
               "episode_budget": args.budget_eq * 30, "rivals": "league", "lr": 1e-4, "beta": 0.04, "run_name": name}
        if name not in finished and name not in stopped:
            def save(model, step, name=name):
                model.save_pretrained(str(adapters / f"{name}_steps{step}"), selected_adapters=["default"])

            try:
                record = {**train(job, save, flags), "env": environment(job)}
            except Exception as error:
                append(out / "errors.jsonl", {"phase": "train", "error": repr(error), "run_names": [name],
                                              **provenance(job, flags)})
                print(f"{name}: {error!r}", flush=True)
                continue
            append(out / "training.jsonl", record)
        for step in checkpoints:
            deploy(target, out, adapters / f"{name}_steps{step}", method_name(args.source, step, flags),
                   deployment_seeds(p, args.searches), args.budget_eq * 30, flags, job, {"policy": p, "run_name": name})


def deploy_only(args) -> None:
    """Deploy the AB3 adapters (results/runs/ABL_G_steps_mps/adapters) on the target with the deployment flags."""
    flags = {**DEFAULT_FLAGS, "revin_on_deploy": bool(args.revin_on_deploy)}
    source, target = base_job(args.source), base_job(args.target)
    out = OUT / args.item / f"{args.target}_T{target['horizon']}"
    adapters = Path(args.adapters)
    missing = [p for p in range(args.policies)
               if not (adapters / f"grpo_league_{args.source}_seed{100 + p}_steps{args.level}" / "adapter_config.json").exists()]
    if missing:
        raise SystemExit(f"no AB3 adapter for policies {missing} at level {args.level} under {adapters}")
    method = method_name(args.source, args.level, flags, stem="grpo_league_ab3adapters_from")
    for p in range(args.policies):
        adapter = adapters / f"grpo_league_{args.source}_seed{100 + p}_steps{args.level}"
        digest = hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
        deploy(target, out, adapter, method, deployment_seeds(p, args.searches), args.budget_eq * 30, flags,
               {**source, "seed": 100 + p}, {"policy": p, "adapter_sha256": digest, "trained_by": "llm_mps.py (AB3)"})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("steps", help="train repaired policies on the source and deploy on the target")
    b.add_argument("--source", default="ETTh1")
    b.add_argument("--target", default="ILI")
    b.add_argument("--policies", type=int, default=10)
    b.add_argument("--steps", type=int, default=max(CHECKPOINTS), help="training steps; checkpoints at 30, 60, 120 up to here")
    b.add_argument("--searches", type=int, default=1, help="deployments per policy, seeds p, p+10, p+20, ...")
    b.add_argument("--item", default=DEFAULT_ITEM)
    b.add_argument("--budget-eq", type=int, default=100)
    b.add_argument("--advantage", choices=("std", "centered"), default="std")
    b.add_argument("--skip-tied", action="store_true")
    b.add_argument("--kl", choices=("reverse", "forward"), default="reverse")
    b.add_argument("--reward", choices=("raw", "incumbent"), default="raw")
    b.add_argument("--revin-on-deploy", action="store_true")
    d = sub.add_parser("deploy-only", help="deploy the saved AB3 adapters on the target without retraining")
    d.add_argument("--source", default="ETTh1")
    d.add_argument("--target", default="ILI")
    d.add_argument("--policies", type=int, default=10)
    d.add_argument("--level", type=int, default=30, choices=CHECKPOINTS, help="AB3 checkpoint to deploy")
    d.add_argument("--searches", type=int, default=1)
    d.add_argument("--adapters", default=str(AB3_ADAPTERS))
    d.add_argument("--item", default=DEFAULT_ITEM)
    d.add_argument("--budget-eq", type=int, default=100)
    d.add_argument("--revin-on-deploy", action="store_true")
    args = parser.parse_args()
    if not args.item.endswith("_mps"):
        parser.error("items run on this backend end in _mps (AB3)")
    if args.item.startswith("ABL_G_steps"):
        parser.error("ABL_G_steps_mps is AB3's item; repaired arms write to their own item")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    steps(args) if args.command == "steps" else deploy_only(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
