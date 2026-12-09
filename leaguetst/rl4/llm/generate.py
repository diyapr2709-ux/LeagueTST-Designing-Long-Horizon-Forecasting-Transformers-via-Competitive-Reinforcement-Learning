"""Generation backends and the two-phase decoder, with a measured tokens-per-second log.

A completion is one bounded reasoning span and one answer. Both backends
expose one primitive, ``sample``: continue each prompt (token ids) with plain
ancestral sampling (temperature only: no top-k, top-p or penalties, so the
sampled log-probabilities are the policy's own), up to a token limit or a
stop string or an end-of-turn token, and return the tokens with their
sampling log-probabilities. The Generator runs two phases on top of it:

1. the reasoning span (the prompt ends with the opening tag) until the
   closing tag or ``reasoning_tokens``; if the span runs out, the tokens of
   the closing tag are appended as forced tokens (log-probability 0 under the
   sampler that forced them, loss mask 0, so they never enter a gradient);
2. the answer, from the prompt plus the span, until end-of-turn or
   ``answer_tokens``.

A span that emits end-of-turn ends the completion (no answer). Both phases
work on token ids, so the trainer sees exactly what was sampled.

HFBackend (transformers, optionally a PEFT model with named adapters) is for
tests and small runs. VLLMBackend serves the base model once with every
policy's LoRA adapter (multi-LoRA), prefix caching and sleep mode, so a
trainer on the same GPU can take the memory back between rollouts. vllm is
imported only when a VLLMBackend is built.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from leaguetst.rl4.llm.prompt import REASONING_CLOSE


@dataclass(frozen=True)
class DecodeSpec:
    """Decoding for every LLM arm; the same for untrained, SFT and trained policies."""

    temperature: float = 1.0
    reasoning_tokens: int = 96
    answer_tokens: int = 192
    close_tag: str = REASONING_CLOSE
    close_text: str = REASONING_CLOSE + "\n"

    def __post_init__(self) -> None:
        if self.temperature <= 0:
            raise ValueError("temperature must be positive (sampling, not greedy)")
        if self.answer_tokens < 1 or self.reasoning_tokens < 0:
            raise ValueError("answer_tokens must be at least 1 and reasoning_tokens at least 0")

    @property
    def max_tokens(self) -> int:
        """The longest completion, forced closing tag included."""
        return self.reasoning_tokens + self.answer_tokens + (8 if self.reasoning_tokens else 0)

    @classmethod
    def capped(cls, total: int, reasoning_tokens: int, temperature: float = 1.0) -> "DecodeSpec":
        """The decoder whose longest completion is ``total`` tokens (a preset's max_new_tokens): the reasoning
        span, the forced closing tag's 8, and the rest for the answer."""
        answer = int(total) - int(reasoning_tokens) - (8 if reasoning_tokens else 0)
        if answer < 1:
            raise ValueError(f"a {reasoning_tokens}-token reasoning span leaves no answer within {total} tokens")
        return cls(temperature=temperature, reasoning_tokens=int(reasoning_tokens), answer_tokens=answer)


@dataclass
class GenRequest:
    prompt_ids: list[int]
    seed: int
    adapter: str | None = None


@dataclass
class Sample:
    """One continuation from a backend: finish is "stop" (stop string), "eos" or "length"."""

    token_ids: list[int]
    logprobs: list[float]
    finish: str


@dataclass
class Completion:
    """A full completion: sampled and forced tokens, their log-probabilities and loss mask."""

    token_ids: list[int]
    logprobs: list[float]
    loss_mask: list[int]
    text: str
    finish: str
    reasoning_tokens: int = 0
    forced_close: bool = False


class Backend(Protocol):
    tokenizer: Any
    eos_ids: list[int]
    shares_model: bool

    def sample(self, prompts: Sequence[list[int]], seeds: Sequence[int], adapters: Sequence[str | None],
               max_tokens: int, stop: str | None, temperature: float) -> list[Sample]: ...

    def add_adapter(self, name: str, path: str | Path) -> None: ...

    def sleep(self) -> None: ...

    def wake(self) -> None: ...


def derive_seed(*parts: int) -> int:
    """A 31-bit seed from integers, stable across runs and platforms."""
    return int(np.random.SeedSequence([int(p) & 0xFFFFFFFF for p in parts]).generate_state(1)[0] & 0x7FFFFFFF)


def eos_ids_of(tokenizer, end_tokens: Sequence[str]) -> list[int]:
    ids = {tokenizer.convert_tokens_to_ids(t) for t in end_tokens}
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return sorted(i for i in ids if i is not None and i >= 0)


@contextmanager
def use_adapter(model, name: str | None):
    """Run a block under one PEFT adapter (None: the base, adapters disabled), restoring the active
    adapter and every requires_grad flag afterwards (PEFT's set_adapter changes them)."""
    if not hasattr(model, "peft_config"):
        if name is not None:
            raise ValueError(f"adapter {name} asked of a model without adapters")
        yield
        return
    if name is None:
        with model.disable_adapter():
            yield
        return
    flags = {n: p.requires_grad for n, p in model.named_parameters()}
    previous = model.active_adapter
    model.set_adapter(name)
    try:
        yield
    finally:
        model.set_adapter(previous)
        for n, p in model.named_parameters():
            p.requires_grad_(flags.get(n, False))


class HFBackend:
    """transformers generate on one device; adapters are PEFT adapters of the same model."""

    shares_model = True

    def __init__(self, tokenizer, model, device: str = "cpu", batch_size: int = 32,
                 end_tokens: Sequence[str] = ("<|im_end|>",)):
        self.tokenizer, self.model, self.device, self.batch_size = tokenizer, model, device, batch_size
        self.eos_ids = eos_ids_of(tokenizer, end_tokens)
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else self.eos_ids[0]

    def add_adapter(self, name: str, path: str | Path) -> None:
        if not hasattr(self.model, "peft_config"):
            raise ValueError("adapters need a PEFT model")
        if name in self.model.peft_config:
            self.model.delete_adapter(name)
        self.model.load_adapter(str(path), adapter_name=name, is_trainable=False)

    def sleep(self) -> None:
        return None

    def wake(self) -> None:
        return None

    def sample(self, prompts, seeds, adapters, max_tokens, stop, temperature) -> list[Sample]:
        out: list[Sample | None] = [None] * len(prompts)
        groups: dict[str | None, list[int]] = defaultdict(list)
        for i, name in enumerate(adapters):
            groups[name].append(i)
        for name, idx in groups.items():
            with use_adapter(self.model, name):
                for start in range(0, len(idx), self.batch_size):
                    chunk = idx[start:start + self.batch_size]
                    rows = self._batch([prompts[i] for i in chunk], [seeds[i] for i in chunk], max_tokens, stop,
                                       temperature)
                    for i, row in zip(chunk, rows):
                        out[i] = row
        return out  # type: ignore[return-value]

    def _batch(self, prompts, seeds, max_tokens, stop, temperature) -> list[Sample]:
        import torch
        from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

        width = max(len(p) for p in prompts)
        ids = torch.full((len(prompts), width), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(prompts), width), dtype=torch.long)
        for i, p in enumerate(prompts):
            ids[i, width - len(p):] = torch.tensor(p, dtype=torch.long)
            mask[i, width - len(p):] = 1
        tok = self.tokenizer
        stopped_at = [-1] * len(prompts)

        class StopText(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
                for row in range(input_ids.shape[0]):
                    if stopped_at[row] >= 0:
                        done[row] = True
                    elif stop in tok.decode(input_ids[row, width:].tolist()):
                        stopped_at[row] = input_ids.shape[1] - width - 1
                        done[row] = True
                return done

        config = GenerationConfig(do_sample=True, temperature=float(temperature), top_k=0, top_p=1.0,
                                  repetition_penalty=1.0, max_new_tokens=int(max_tokens), eos_token_id=self.eos_ids,
                                  pad_token_id=self.pad_id, output_scores=True, return_dict_in_generate=True)
        torch.manual_seed(derive_seed(*seeds))
        training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                result = self.model.generate(input_ids=ids.to(self.device), attention_mask=mask.to(self.device),
                                             generation_config=config,
                                             stopping_criteria=StoppingCriteriaList([StopText()]) if stop else None)
        finally:
            self.model.train(training)
        new = result.sequences[:, width:]
        steps = [s.float().log_softmax(-1).gather(-1, new[:, t:t + 1].to(s.device)).squeeze(-1)
                 for t, s in enumerate(result.scores)]
        logp = torch.stack(steps, dim=1).cpu() if steps else torch.zeros((len(prompts), 0))
        new = new.cpu()
        samples = []
        for row in range(len(prompts)):
            tokens, lps, finish = [], [], "length"
            for t in range(min(new.shape[1], logp.shape[1])):
                token = int(new[row, t])
                tokens.append(token)
                lps.append(float(logp[row, t]))
                if token in self.eos_ids:
                    finish = "eos"
                    break
                if stopped_at[row] == t:
                    finish = "stop"
                    break
            samples.append(Sample(tokens, lps, finish))
        return samples


class VLLMBackend:
    """One vLLM engine for the base model, serving any number of LoRA adapters by name."""

    shares_model = False

    def __init__(self, model_id: str, revision: str, *, max_lora_rank: int = 32, max_loras: int = 8,
                 gpu_memory_utilization: float = 0.45, max_model_len: int = 8192, seed: int = 0,
                 sleep_mode: bool = True, end_tokens: Sequence[str] = ("<|im_end|>",), dtype: str = "bfloat16",
                 **engine_kwargs: Any):
        import vllm

        self._vllm = vllm
        self.llm = vllm.LLM(model=model_id, revision=revision, tokenizer_revision=revision, dtype=dtype,
                            enable_lora=True, max_lora_rank=max_lora_rank, max_loras=max_loras,
                            enable_prefix_caching=True, enable_sleep_mode=sleep_mode,
                            gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len, seed=seed,
                            generation_config="vllm", logprobs_mode="processed_logprobs", **engine_kwargs)
        self.tokenizer = self.llm.get_tokenizer()
        self.eos_ids = eos_ids_of(self.tokenizer, end_tokens)
        self.sleep_mode = sleep_mode
        self.asleep = False
        self.adapters: dict[str, Any] = {}
        self._next_id = 1

    def add_adapter(self, name: str, path: str | Path) -> None:
        """Register (or replace) an adapter; a fresh integer id makes vLLM load the new weights."""
        from vllm.lora.request import LoRARequest

        self.adapters[name] = LoRARequest(f"{name}#{self._next_id}", self._next_id, str(path))
        self._next_id += 1

    def sleep(self) -> None:
        if self.sleep_mode and not self.asleep:
            self.llm.sleep(level=1)
            self.asleep = True

    def wake(self) -> None:
        if self.asleep:
            self.llm.wake_up()
            self.asleep = False

    def sample(self, prompts, seeds, adapters, max_tokens, stop, temperature) -> list[Sample]:
        if self.asleep:
            raise RuntimeError("the engine is asleep; call wake() before sampling")
        params = [self._vllm.SamplingParams(n=1, temperature=float(temperature), top_p=1.0, top_k=-1, min_p=0.0,
                                            repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0,
                                            max_tokens=int(max_tokens), seed=int(s), logprobs=0,
                                            stop=[stop] if stop else None, include_stop_str_in_output=True,
                                            stop_token_ids=list(self.eos_ids), skip_special_tokens=False)
                  for s in seeds]
        loras = []
        for name in adapters:
            if name is not None and name not in self.adapters:
                raise KeyError(f"adapter {name} is not registered")
            loras.append(self.adapters[name] if name is not None else None)
        outputs = self.llm.generate([{"prompt_token_ids": list(p)} for p in prompts], params, lora_request=loras,
                                    use_tqdm=False)
        samples = []
        for out in outputs:
            done = out.outputs[0]
            tokens = list(done.token_ids)
            lps = [float(step[token].logprob) for step, token in zip(done.logprobs, tokens)]
            if done.finish_reason == "length":
                finish = "length"
            elif isinstance(done.stop_reason, str):
                finish = "stop"
            else:
                finish = "eos"
            samples.append(Sample(tokens, lps, finish))
        return samples


@dataclass
class SpeedTotals:
    calls: int = 0
    requests: int = 0
    prompt_tokens: int = 0
    new_tokens: int = 0
    seconds: float = 0.0

    @property
    def tokens_per_second(self) -> float:
        return self.new_tokens / self.seconds if self.seconds > 0 else 0.0


class Generator:
    """The two-phase decoder over any backend; every call appends one line to the speed log."""

    def __init__(self, backend: Backend, spec: DecodeSpec = DecodeSpec(), speed_log: str | Path | None = None,
                 label: str = ""):
        self.backend, self.spec, self.label = backend, spec, label
        self.speed_log = Path(speed_log) if speed_log else None
        self.close_ids = list(backend.tokenizer.encode(spec.close_text, add_special_tokens=False))
        self.totals = SpeedTotals()

    def generate(self, requests: Sequence[GenRequest]) -> list[Completion]:
        if not requests:
            return []
        spec, n = self.spec, len(requests)
        start = time.perf_counter()
        tokens: list[list[int]] = [[] for _ in range(n)]
        logps: list[list[float]] = [[] for _ in range(n)]
        masks: list[list[int]] = [[] for _ in range(n)]
        finish, span, forced = [""] * n, [0] * n, [False] * n
        live = list(range(n))
        prompt_tokens = sum(len(r.prompt_ids) for r in requests)
        phase_seconds = []
        if spec.reasoning_tokens > 0:
            first = self.backend.sample([requests[i].prompt_ids for i in live],
                                        [derive_seed(requests[i].seed, 1) for i in live],
                                        [requests[i].adapter for i in live], spec.reasoning_tokens, spec.close_tag,
                                        spec.temperature)
            phase_seconds.append(time.perf_counter() - start)
            survivors = []
            for i, s in zip(live, first):
                tokens[i] += s.token_ids
                logps[i] += s.logprobs
                masks[i] += [1] * len(s.token_ids)
                span[i] = len(s.token_ids)
                if s.finish == "eos":
                    finish[i] = "eos_in_reasoning"
                    continue
                if s.finish != "stop":
                    tokens[i] += self.close_ids
                    logps[i] += [0.0] * len(self.close_ids)
                    masks[i] += [0] * len(self.close_ids)
                    forced[i] = True
                survivors.append(i)
            live = survivors
            prompt_tokens += sum(len(requests[i].prompt_ids) + len(tokens[i]) for i in live)
        if live:
            mark = time.perf_counter()
            second = self.backend.sample([requests[i].prompt_ids + tokens[i] for i in live],
                                         [derive_seed(requests[i].seed, 2) for i in live],
                                         [requests[i].adapter for i in live], spec.answer_tokens, None,
                                         spec.temperature)
            phase_seconds.append(time.perf_counter() - mark)
            for i, s in zip(live, second):
                tokens[i] += s.token_ids
                logps[i] += s.logprobs
                masks[i] += [1] * len(s.token_ids)
                finish[i] = s.finish
        seconds = time.perf_counter() - start
        tok = self.backend.tokenizer
        out = [Completion(tokens[i], logps[i], masks[i], tok.decode(tokens[i], skip_special_tokens=True), finish[i],
                          span[i], forced[i]) for i in range(n)]
        new_tokens = sum(len(t) for t in tokens)
        self.totals.calls += 1
        self.totals.requests += n
        self.totals.prompt_tokens += prompt_tokens
        self.totals.new_tokens += new_tokens
        self.totals.seconds += seconds
        if self.speed_log is not None:
            row = {"time": time.time(), "label": self.label, "backend": type(self.backend).__name__, "requests": n,
                   "prompt_tokens": prompt_tokens, "new_tokens": new_tokens,
                   "sampled_tokens": int(sum(sum(m) for m in masks)), "seconds": seconds,
                   "phase_seconds": phase_seconds, "new_tokens_per_s": new_tokens / seconds if seconds > 0 else None,
                   "forced_close": int(sum(forced)), "spec": asdict(spec)}
            self.speed_log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.speed_log, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
        return out
