"""Builders shared by the launch scripts: the core from an import path, and the model, sampler and policy.

Two layouts: "hf" samples with transformers from the very model being
trained; "vllm" starts one vLLM engine on the same GPU (sleeping while the
trainer runs) and serves the trained adapter by path, re-registered after
every update.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from leaguetst.rl4.llm import models
from leaguetst.rl4.llm.generate import DecodeSpec, Generator, HFBackend, VLLMBackend
from leaguetst.rl4.llm.policy import LLMPolicy, attach_adapter
from leaguetst.rl4.llm.prompt import PromptSpec


def load_object(path: str) -> Any:
    """``package.module:attribute`` to the attribute."""
    module, _, attribute = path.partition(":")
    if not module or not attribute:
        raise ValueError(f"expected module:attribute, got {path!r}")
    return getattr(importlib.import_module(module), attribute)


def build(model_key: str, backend: str, device: str, prompt_spec: PromptSpec, decode: DecodeSpec,
          init_adapter: str | Path | None = None, ref_adapter: str | Path | None = None,
          speed_log: str | Path | None = None, gradient_checkpointing: bool = True,
          vllm_kwargs: dict[str, Any] | None = None, feasible=None, dtype: str = "bfloat16"):
    """(tokenizer, PEFT model with a trainable "policy" adapter and an optional frozen "ref", policy).
    ``feasible`` is the core's feasibility test (leaguetst.rl4.core.Core.feasible); ``dtype`` is bfloat16 for every
    registered 8B job (A42.4, W3: a card without native bfloat16 is not eligible), for the trainer and the sampler."""
    spec = models.get(model_key)
    tok, base = models.load_hf(model_key, device=device, dtype=dtype)
    if gradient_checkpointing and model_key != "tiny":
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        base.config.use_cache = False
    model = attach_adapter(base, spec, "policy", init_adapter, trainable=True)
    if ref_adapter is not None:
        model.load_adapter(str(ref_adapter), adapter_name="ref", is_trainable=False)
        model.set_adapter("policy")
        for name, param in model.named_parameters():
            param.requires_grad_(".policy." in name and "lora_" in name)
    if backend == "hf":
        sampler = HFBackend(tok, model, device=device, end_tokens=(spec.end_token,))
    elif backend == "vllm":
        sampler = VLLMBackend(spec.hf_id, spec.revision, end_tokens=(spec.end_token,), dtype=dtype,
                              **(vllm_kwargs or {}))
    else:
        raise ValueError(f"unknown backend {backend}")
    generator = Generator(sampler, decode, speed_log, label=model_key)
    policy = LLMPolicy(f"{model_key}:policy", generator, prompt_spec, spec.chat_kwargs, "policy", feasible)
    return tok, model, policy
