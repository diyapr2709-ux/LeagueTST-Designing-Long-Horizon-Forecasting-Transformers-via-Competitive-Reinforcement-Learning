"""The LLM search policy (interfaces.SearchPolicy) over a generation backend.

One step is one completion: a short reasoning span, then up to k configs in
one compact JSON list (prompt.py). The step returns the accepted configs, the
completion's token ids and sampling log-probabilities, and, in LLMStepOutput,
what the trainer needs to recompute them (prompt ids, loss mask) and why any
proposal was rejected. Policies that share a Generator share one engine:
step_many batches the steps of many searches, and of many adapters, into one
generate call.

Builders: hf_policy loads a pinned model (or the tiny test model) with an
optional LoRA adapter on transformers; vllm_policies starts one vLLM engine
and returns one policy per adapter (None is the untrained base).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from leaguetst.rl4.interfaces import Observation, StepOutput
from leaguetst.rl4.llm import models
from leaguetst.rl4.llm.generate import DecodeSpec, Generator, GenRequest, HFBackend, VLLMBackend
from leaguetst.rl4.llm.prompt import PromptSpec, parse_completion, render


@dataclass
class LLMStepOutput(StepOutput):
    """StepOutput plus what the trainer and the logs need from an LLM step."""

    prompt_ids: list[int] = field(default_factory=list)
    loss_mask: list[int] = field(default_factory=list)
    k: int = 0
    finish: str = ""
    reasoning_tokens: int = 0
    forced_close: bool = False
    adapter: str | None = None
    policy: str = ""
    rejected: list[tuple[int, str]] = field(default_factory=list)
    error: str | None = None


def prompt_token_ids(tokenizer, obs: Observation, k: int, spec: PromptSpec,
                     chat_kwargs: Mapping[str, Any] | None = None) -> list[int]:
    """Token ids of a step's prompt: chat template, generation prompt, then the reasoning opener."""
    prompt = render(obs, k, spec)
    text = tokenizer.apply_chat_template(prompt.messages(), tokenize=False, add_generation_prompt=True,
                                         **dict(chat_kwargs or {}))
    return list(tokenizer.encode(text + prompt.assistant_prefix, add_special_tokens=False))


class LLMPolicy:
    """A prompted LLM, with or without a LoRA adapter, as a search policy."""

    def __init__(self, name: str, generator: Generator, prompt_spec: PromptSpec = PromptSpec(),
                 chat_kwargs: Mapping[str, Any] | None = None, adapter: str | None = None,
                 feasible: Callable[[Observation, dict[str, Any]], bool] | None = None):
        if generator.spec.reasoning_tokens != prompt_spec.reasoning_tokens:
            raise ValueError("the decoder's reasoning span and the prompt's must be the same length")
        self.name, self.generator, self.prompt_spec = name, generator, prompt_spec
        self.chat_kwargs = dict(chat_kwargs or {})
        self.adapter, self.feasible = adapter, feasible

    @property
    def tokenizer(self):
        return self.generator.backend.tokenizer

    def prompt_ids(self, obs: Observation, k: int) -> list[int]:
        return prompt_token_ids(self.tokenizer, obs, k, self.prompt_spec, self.chat_kwargs)

    def step(self, obs: Observation, k: int, rng_seed: int) -> LLMStepOutput:
        return step_many([(self, obs, k, rng_seed)])[0]

    def step_batch(self, observations: Sequence[Observation], ks: Sequence[int],
                   seeds: Sequence[int]) -> list[LLMStepOutput]:
        return step_many([(self, o, k, s) for o, k, s in zip(observations, ks, seeds)])

    def finish_step(self, obs: Observation, k: int, prompt_ids: list[int], completion) -> LLMStepOutput:
        feasible = (lambda c: self.feasible(obs, c)) if self.feasible else None
        parsed = parse_completion(completion.text, obs, k, self.prompt_spec, feasible)
        return LLMStepOutput(proposals=parsed.configs, text=completion.text, token_ids=list(completion.token_ids),
                             logprobs=list(completion.logprobs), prompt_ids=prompt_ids,
                             loss_mask=list(completion.loss_mask), k=k, finish=completion.finish,
                             reasoning_tokens=completion.reasoning_tokens, forced_close=completion.forced_close,
                             adapter=self.adapter, policy=self.name, rejected=parsed.rejected, error=parsed.error)


def step_many(items: Sequence[tuple[LLMPolicy, Observation, int, int]]) -> list[LLMStepOutput]:
    """One step for each (policy, observation, k, seed), one generate call per shared generator."""
    out: list[LLMStepOutput | None] = [None] * len(items)
    by_generator: dict[int, list[int]] = {}
    for i, (policy, _, _, _) in enumerate(items):
        by_generator.setdefault(id(policy.generator), []).append(i)
    for idx in by_generator.values():
        generator = items[idx[0]][0].generator
        prompts = [items[i][0].prompt_ids(items[i][1], items[i][2]) for i in idx]
        requests = [GenRequest(p, int(items[i][3]), items[i][0].adapter) for p, i in zip(prompts, idx)]
        for i, prompt, completion in zip(idx, prompts, generator.generate(requests)):
            policy, obs, k, _ = items[i]
            out[i] = policy.finish_step(obs, k, prompt, completion)
    return out  # type: ignore[return-value]


def lora_config(spec: models.ModelSpec, r: int = models.LORA["r"], alpha: int = models.LORA["alpha"]):
    from peft import LoraConfig

    return LoraConfig(r=r, lora_alpha=alpha, lora_dropout=models.LORA["dropout"], task_type="CAUSAL_LM",
                      target_modules=list(spec.lora_targets))


def attach_adapter(model, spec: models.ModelSpec, name: str = "policy", init: str | Path | None = None,
                   trainable: bool = True, r: int = models.LORA["r"], alpha: int = models.LORA["alpha"]):
    """A PEFT model with adapter ``name``: fresh LoRA (B = 0, so the base's outputs) or loaded from ``init``."""
    from peft import PeftModel, get_peft_model

    if init is not None:
        return PeftModel.from_pretrained(model, str(init), adapter_name=name, is_trainable=trainable)
    return get_peft_model(model, lora_config(spec, r, alpha), adapter_name=name)


def hf_policy(model_key: str, *, device: str = "cuda", adapter_path: str | Path | None = None,
              prompt_spec: PromptSpec = PromptSpec(), decode: DecodeSpec = DecodeSpec(), name: str | None = None,
              speed_log: str | Path | None = None, batch_size: int = 32, loaded=None) -> LLMPolicy:
    """A policy on transformers: the pinned base, optionally with a saved LoRA adapter (frozen)."""
    spec = models.get(model_key)
    tok, model = loaded or models.load_hf(model_key, device=device)
    adapter = None
    if adapter_path is not None:
        model = attach_adapter(model, spec, "policy", adapter_path, trainable=False)
        adapter = "policy"
    backend = HFBackend(tok, model.to(device), device=device, batch_size=batch_size, end_tokens=(spec.end_token,))
    generator = Generator(backend, decode, speed_log, label=model_key)
    return LLMPolicy(name or f"{model_key}{':' + str(adapter_path) if adapter_path else ''}", generator, prompt_spec,
                     spec.chat_kwargs, adapter)


def vllm_policies(model_key: str, adapters: Mapping[str, str | Path | None], *,
                  prompt_spec: PromptSpec = PromptSpec(), decode: DecodeSpec = DecodeSpec(),
                  speed_log: str | Path | None = None, **engine_kwargs: Any) -> dict[str, LLMPolicy]:
    """One vLLM engine; one policy per name, each with its LoRA adapter (None: the untrained base)."""
    spec = models.get(model_key)
    backend = VLLMBackend(spec.hf_id, spec.revision, end_tokens=(spec.end_token,), **engine_kwargs)
    generator = Generator(backend, decode, speed_log, label=model_key)
    out = {}
    for name, path in adapters.items():
        if path is not None:
            backend.add_adapter(name, path)
        out[name] = LLMPolicy(name, generator, prompt_spec, spec.chat_kwargs, name if path is not None else None)
    return out
