"""Generation backends and the two-phase decoder on a tiny random Qwen3 (CPU), and the vLLM backend on a fake vllm."""

from __future__ import annotations

import json
import sys
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from leaguetst.rl4.llm import models  # noqa: E402
from leaguetst.rl4.llm.generate import (  # noqa: E402
    DecodeSpec, Generator, GenRequest, HFBackend, Sample, VLLMBackend, derive_seed,
)
from leaguetst.rl4.llm.trainer import sequence_logprobs  # noqa: E402


@pytest.fixture(scope="module")
def tiny():
    return models.tiny()


def prompt_ids(tok, text="hello there", opener="<reasoning>"):
    chat = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    return tok.encode(chat + opener, add_special_tokens=False)


def test_vllm_is_not_imported_by_the_package():
    assert "vllm" not in sys.modules


def test_forced_close_is_masked_and_logprobs_match_the_trainer(tiny, tmp_path):
    tok, model = tiny
    gen = Generator(HFBackend(tok, model), DecodeSpec(reasoning_tokens=5, answer_tokens=7), tmp_path / "speed.jsonl")
    p = prompt_ids(tok)
    requests = [GenRequest(p, 1), GenRequest(prompt_ids(tok, "a much longer prompt for padding"), 2)]
    out = gen.generate(requests)
    close = tok.encode("</reasoning>\n", add_special_tokens=False)
    for c in out:
        assert len(c.token_ids) == len(c.logprobs) == len(c.loss_mask)
        if c.forced_close:
            span = c.reasoning_tokens
            assert c.token_ids[span:span + len(close)] == close
            assert c.loss_mask[span:span + len(close)] == [0] * len(close)
            assert c.logprobs[span:span + len(close)] == [0.0] * len(close)
            assert "</reasoning>" in c.text
    recomputed = sequence_logprobs(model, [r.prompt_ids for r in requests], [c.token_ids for c in out], 1.0, "cpu",
                                   tok.pad_token_id, with_grad=False)
    for c, row in zip(out, recomputed):
        mask = torch.tensor(c.loss_mask, dtype=torch.bool)
        gap = (row[mask] - torch.tensor(c.logprobs)[mask]).abs().max()
        assert float(gap) < 1e-4
    row = json.loads((tmp_path / "speed.jsonl").read_text().splitlines()[0])
    assert row["requests"] == 2 and row["new_tokens"] == sum(len(c.token_ids) for c in out)
    assert row["new_tokens_per_s"] > 0 and gen.totals.tokens_per_second > 0


def test_temperature_enters_the_sampling_logprobs(tiny):
    tok, model = tiny
    gen = Generator(HFBackend(tok, model), DecodeSpec(temperature=0.7, reasoning_tokens=0, answer_tokens=6))
    p = prompt_ids(tok, opener="")
    c = gen.generate([GenRequest(p, 5)])[0]
    row = sequence_logprobs(model, [p], [c.token_ids], 0.7, "cpu", tok.pad_token_id, with_grad=False)[0]
    assert float((row - torch.tensor(c.logprobs)).abs().max()) < 1e-4


def test_stop_string_ends_a_row_at_the_token_that_completes_it(tiny):
    tok, model = tiny
    backend = HFBackend(tok, model)
    p = prompt_ids(tok)
    samples = backend.sample([p, p, p], [3, 4, 5], [None, None, None], 40, "e", 1.0)
    for s in samples:
        text = tok.decode(s.token_ids)
        if s.finish == "stop":
            assert "e" in text and "e" not in tok.decode(s.token_ids[:-1])
        else:
            assert s.finish in ("eos", "length")


class ScriptedBackend:
    """Returns fixed continuations per phase; records what it was asked."""

    shares_model = True

    def __init__(self, tok, first, second):
        self.tokenizer, self.first, self.second, self.calls = tok, first, second, []
        self.eos_ids = [tok.convert_tokens_to_ids("<|im_end|>")]

    def sample(self, prompts, seeds, adapters, max_tokens, stop, temperature):
        self.calls.append({"n": len(prompts), "stop": stop, "max_tokens": max_tokens, "adapters": list(adapters),
                           "seeds": list(seeds)})
        source = self.first if stop else self.second
        return [Sample(list(ids), [-0.5] * len(ids), finish) for ids, finish in source[:len(prompts)]]

    def add_adapter(self, name, path):
        return None

    def sleep(self):
        return None

    def wake(self):
        return None


def test_a_span_that_ends_the_turn_gets_no_answer_phase(tiny):
    tok, _ = tiny
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    note = tok.encode("short note</reasoning>", add_special_tokens=False)
    answer = tok.encode('[[1]]', add_special_tokens=False) + [eos]
    backend = ScriptedBackend(tok, [(note, "stop"), (note[:2] + [eos], "eos")], [(answer, "eos")])
    out = Generator(backend, DecodeSpec(reasoning_tokens=16)).generate([GenRequest([1, 2], 7, "a"),
                                                                        GenRequest([1, 2], 8, "b")])
    assert out[0].finish == "eos" and out[0].text.endswith("[[1]]") and not out[0].forced_close
    assert out[1].finish == "eos_in_reasoning" and len(out[1].token_ids) == 3
    assert [c["n"] for c in backend.calls] == [2, 1]
    assert backend.calls[0]["stop"] == "</reasoning>" and backend.calls[1]["stop"] is None
    assert backend.calls[1]["adapters"] == ["a"]
    assert backend.calls[0]["seeds"][0] == derive_seed(7, 1) and backend.calls[1]["seeds"][0] == derive_seed(7, 2)


def test_adapters_are_switched_per_request_and_flags_restored():
    from leaguetst.rl4.llm.policy import attach_adapter

    tok, base = models.tiny()
    model = attach_adapter(base, models.get("tiny"), "policy", r=2, alpha=4)
    flags = {n: p.requires_grad for n, p in model.named_parameters()}
    backend = HFBackend(tok, model)
    p = prompt_ids(tok, opener="")
    samples = backend.sample([p, p], [1, 2], ["policy", None], 4, None, 1.0)
    assert len(samples) == 2
    assert flags == {n: p.requires_grad for n, p in model.named_parameters()}
    with pytest.raises(ValueError):
        HFBackend(tok, models.tiny()[1]).sample([p], [1], ["policy"], 2, None, 1.0)


@pytest.fixture
def fake_vllm(monkeypatch, tiny):
    tok, _ = tiny
    module = types.ModuleType("vllm")
    lora = types.ModuleType("vllm.lora")
    request = types.ModuleType("vllm.lora.request")
    state = {"engine": None}

    class SamplingParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class LoRARequest:
        def __init__(self, name, int_id, path):
            self.name, self.int_id, self.path = name, int_id, path

    class Step:
        def __init__(self, logprob):
            self.logprob = logprob

    class LLM:
        def __init__(self, **kwargs):
            self.kwargs, self.calls, self.slept, self.woken = kwargs, [], [], 0
            state["engine"] = self

        def get_tokenizer(self):
            return tok

        def sleep(self, level):
            self.slept.append(level)

        def wake_up(self):
            self.woken += 1

        def generate(self, prompts, params, lora_request=None, use_tqdm=True):
            self.calls.append({"prompts": prompts, "params": params, "lora": lora_request})
            outs = []
            for i, _ in enumerate(prompts):
                ids = [5, 6, 7]
                reason = "length" if i == 0 else "stop"
                stop_reason = "</reasoning>" if i == 1 else None
                done = types.SimpleNamespace(token_ids=ids, logprobs=[{t: Step(-0.1 * t)} for t in ids],
                                             finish_reason=reason, stop_reason=stop_reason)
                outs.append(types.SimpleNamespace(outputs=[done]))
            return outs

    module.LLM, module.SamplingParams = LLM, SamplingParams
    request.LoRARequest = LoRARequest
    monkeypatch.setitem(sys.modules, "vllm", module)
    monkeypatch.setitem(sys.modules, "vllm.lora", lora)
    monkeypatch.setitem(sys.modules, "vllm.lora.request", request)
    return state


def test_vllm_backend_requests_plain_sampling_multi_lora_and_sleep(fake_vllm):
    spec = models.get("qwen3-8b")
    backend = VLLMBackend(spec.hf_id, spec.revision, gpu_memory_utilization=0.4)
    engine = fake_vllm["engine"]
    assert engine.kwargs["revision"] == spec.revision and engine.kwargs["enable_lora"]
    assert engine.kwargs["enable_prefix_caching"] and engine.kwargs["enable_sleep_mode"]
    assert engine.kwargs["generation_config"] == "vllm" and engine.kwargs["logprobs_mode"] == "processed_logprobs"
    backend.add_adapter("p0", "/a/0")
    backend.add_adapter("p1", "/a/1")
    backend.add_adapter("p0", "/a/0b")
    assert backend.adapters["p0"].int_id == 3 and backend.adapters["p0"].path == "/a/0b"
    samples = backend.sample([[1, 2], [3], [4]], [11, 12, 13], ["p0", None, "p1"], 9, "</reasoning>", 0.8)
    call = engine.calls[0]
    assert [x.int_id if x else None for x in call["lora"]] == [3, None, 2]
    assert call["prompts"][0] == {"prompt_token_ids": [1, 2]}
    params = call["params"][0].kwargs
    assert params["temperature"] == 0.8 and params["top_p"] == 1.0 and params["top_k"] == -1
    assert params["repetition_penalty"] == 1.0 and params["logprobs"] == 0 and params["seed"] == 11
    assert params["stop"] == ["</reasoning>"] and params["include_stop_str_in_output"]
    assert [s.finish for s in samples] == ["length", "stop", "eos"]
    assert samples[0].logprobs == pytest.approx([-0.5, -0.6, -0.7])
    with pytest.raises(KeyError):
        backend.sample([[1]], [1], ["missing"], 2, None, 1.0)
    backend.sleep()
    backend.sleep()
    with pytest.raises(RuntimeError):
        backend.sample([[1]], [1], [None], 2, None, 1.0)
    backend.wake()
    assert engine.slept == [1] and engine.woken == 1
