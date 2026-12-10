"""The LLM search policy: prompt ids, parsing of a scripted completion, batching across policies on one engine."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from leaguetst.rl4.interfaces import Observation, StepOutput  # noqa: E402
from leaguetst.rl4.llm import models  # noqa: E402
from leaguetst.rl4.llm.generate import DecodeSpec, Generator, Sample  # noqa: E402
from leaguetst.rl4.llm.policy import LLMPolicy, LLMStepOutput, hf_policy, step_many  # noqa: E402
from leaguetst.rl4.llm.prompt import PromptSpec  # noqa: E402

FIELDS = {"a": [1, 2, 3], "b": ["x", "y"]}


@pytest.fixture(scope="module")
def tok():
    return models.tiny_tokenizer()


class Scripted:
    """A backend whose answer phase returns a fixed text; reasoning closes on its own."""

    shares_model = True

    def __init__(self, tok, answer):
        self.tokenizer, self.answer, self.calls = tok, answer, []
        self.eos_ids = [tok.convert_tokens_to_ids("<|im_end|>")]

    def sample(self, prompts, seeds, adapters, max_tokens, stop, temperature):
        self.calls.append({"prompts": [list(p) for p in prompts], "adapters": list(adapters), "stop": stop})
        text = "think</reasoning>\n" if stop else self.answer
        ids = self.tokenizer.encode(text, add_special_tokens=False) + ([] if stop else self.eos_ids)
        return [Sample(list(ids), [-0.25] * len(ids), "stop" if stop else "eos") for _ in prompts]

    def add_adapter(self, name, path):
        return None

    def sleep(self):
        return None

    def wake(self):
        return None


def obs(history=()):
    return Observation("table_b", FIELDS, list(history), float(len(history)), 6.0, True)


def test_step_returns_parsed_proposals_tokens_and_trainer_fields(tok):
    backend = Scripted(tok, '[[2,"x"],[1,"y"],[9,"x"]]')
    policy = LLMPolicy("p", Generator(backend, DecodeSpec(reasoning_tokens=12)), PromptSpec(reasoning_tokens=12),
                       {"enable_thinking": False}, adapter="policy")
    out = policy.step(obs([({"a": 1, "b": "y"}, 0.5, 1.0)]), 3, rng_seed=4)
    assert isinstance(out, StepOutput) and isinstance(out, LLMStepOutput)
    assert out.proposals == [{"a": 2, "b": "x"}]
    assert out.rejected == [(1, "already_evaluated"), (2, "value_not_allowed:a")]
    assert len(out.token_ids) == len(out.logprobs) == len(out.loss_mask) and all(out.loss_mask)
    assert tok.decode(out.prompt_ids).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n<reasoning>")
    assert out.k == 3 and out.adapter == "policy" and out.policy == "p" and out.finish == "eos"
    assert backend.calls[0]["adapters"] == ["policy"]


def test_reasoning_lengths_must_agree(tok):
    with pytest.raises(ValueError):
        LLMPolicy("p", Generator(Scripted(tok, "[]"), DecodeSpec(reasoning_tokens=8)), PromptSpec(reasoning_tokens=96))


def test_step_many_batches_policies_on_one_engine_and_keeps_order(tok):
    backend = Scripted(tok, '[[3,"y"]]')
    gen = Generator(backend, DecodeSpec(reasoning_tokens=12))
    a = LLMPolicy("a", gen, PromptSpec(reasoning_tokens=12), adapter="a")
    b = LLMPolicy("b", gen, PromptSpec(reasoning_tokens=12), adapter=None)
    other = LLMPolicy("c", Generator(Scripted(tok, '[[1,"x"]]'), DecodeSpec(reasoning_tokens=12)),
                      PromptSpec(reasoning_tokens=12))
    outs = step_many([(a, obs(), 1, 1), (other, obs(), 1, 2), (b, obs(), 1, 3)])
    assert [o.policy for o in outs] == ["a", "c", "b"]
    assert outs[1].proposals == [{"a": 1, "b": "x"}] and outs[0].proposals == [{"a": 3, "b": "y"}]
    assert backend.calls[0]["adapters"] == ["a", None] and len(backend.calls) == 2


def test_feasibility_callback_sees_the_observation(tok):
    seen = []

    def feasible(o, c):
        seen.append(o.table_id)
        return c["a"] != 2

    policy = LLMPolicy("p", Generator(Scripted(tok, '[[2,"x"],[3,"x"]]'), DecodeSpec(reasoning_tokens=12)),
                       PromptSpec(reasoning_tokens=12), feasible=feasible)
    out = policy.step(obs(), 2, 0)
    assert out.proposals == [{"a": 3, "b": "x"}] and out.rejected == [(0, "infeasible")] and "table_b" in seen


def test_hf_policy_runs_the_tiny_model_end_to_end():
    policy = hf_policy("tiny", device="cpu", prompt_spec=PromptSpec(reasoning_tokens=4),
                       decode=DecodeSpec(reasoning_tokens=4, answer_tokens=6), loaded=models.tiny())
    out = policy.step(obs(), 2, 9)
    assert len(out.token_ids) <= 4 + 6 + 8 and out.text
    assert out.error is not None or out.proposals == [] or all(c["a"] in FIELDS["a"] for c in out.proposals)


def test_model_registry_pins_revisions_and_the_main_arm():
    assert models.MAIN == "qwen3-8b" and models.get("qwen3-8b").role == "main"
    for key in (models.MAIN, models.FALLBACK, models.CONTINUITY):
        spec = models.get(key)
        assert len(spec.revision) == 40 and spec.licence == "apache-2.0" and spec.revision in spec.card
    assert models.get("qwen3-8b").chat_kwargs == {"enable_thinking": False}
    assert models.get("qwen3-8b").architecture == "Qwen3ForCausalLM" and models.get("qwen3-8b").kv_heads == 8
    assert models.get("qwen2.5-1.5b").revision == "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    with pytest.raises(KeyError):
        models.get("qwen2.5-3b")
