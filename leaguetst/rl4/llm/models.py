"""Base models, pinned by Hugging Face id and commit, and a tiny random model for tests.

This is the one place model ids and revisions live. Qwen3-8B is the main
arm, fixed now: there is no base pilot that could switch it after seeing
results. Qwen2.5-7B-Instruct is the registered fallback (used only if the
8B smoke run fails its checks twice, before any result exists) and
Qwen2.5-1.5B-Instruct only a continuity arm with E4b and IS1.

Revisions are the commits the Hugging Face API reported on 5 Dec 2026 (the
1.5B one is the snapshot E4b and IS1 used). Licence and architecture were
read on that day from https://huggingface.co/api/models/<id>/revision/<sha>
and https://huggingface.co/<id>/raw/<sha>/config.json (metadata only, no
weights) and are recorded below. A run loads only these revisions, from a
local cache (local_files_only), so nothing is downloaded inside a job. Qwen3
runs in non-thinking mode (enable_thinking False); the prompt's own short
reasoning span replaces its native thinking.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
END_TOKEN = "<|im_end|>"


@dataclass(frozen=True)
class ModelSpec:
    """One base model: where it comes from and how it is prompted."""

    key: str
    hf_id: str
    revision: str
    role: str
    licence: str
    chat_kwargs: Mapping[str, Any] = field(default_factory=dict)
    end_token: str = END_TOKEN
    lora_targets: tuple[str, ...] = LORA_TARGETS
    architecture: str = ""
    layers: int = 0
    kv_heads: int = 0
    head_dim: int = 0
    vocab: int = 0
    card: str = ""

    def record(self) -> dict[str, Any]:
        """The spec as plain JSON for run records and checkpoints."""
        out = asdict(self)
        out["chat_kwargs"] = dict(self.chat_kwargs)
        out["lora_targets"] = list(self.lora_targets)
        return out


MODELS: dict[str, ModelSpec] = {
    "qwen3-8b": ModelSpec("qwen3-8b", "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", "main",
                          "apache-2.0", {"enable_thinking": False}, architecture="Qwen3ForCausalLM", layers=36,
                          kv_heads=8, head_dim=128, vocab=151936,
                          card="https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218"),
    "qwen2.5-7b": ModelSpec("qwen2.5-7b", "Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28",
                            "fallback", "apache-2.0", architecture="Qwen2ForCausalLM", layers=28, kv_heads=4,
                            head_dim=128, vocab=152064,
                            card="https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/"
                                 "a09a35458c702b33eeacc393d103063234e8bc28"),
    "qwen2.5-1.5b": ModelSpec("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
                              "continuity", "apache-2.0", architecture="Qwen2ForCausalLM", layers=28, kv_heads=2,
                              head_dim=128, vocab=151936,
                              card="https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/"
                                   "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    "tiny": ModelSpec("tiny", "tiny-random-qwen3", "none", "test", "none", {"enable_thinking": False},
                      architecture="Qwen3ForCausalLM", layers=2, kv_heads=2, head_dim=8),
}
MAIN, FALLBACK, CONTINUITY = "qwen3-8b", "qwen2.5-7b", "qwen2.5-1.5b"
REGISTERED = (MAIN, FALLBACK)
"""The bases a registered launch may select (scripts/rl4_launch); the continuity entry is not one of them."""

LORA = {"r": 32, "alpha": 64, "dropout": 0.0}


def get(key: str) -> ModelSpec:
    if key not in MODELS:
        raise KeyError(f"unknown model {key}; known: {sorted(MODELS)}")
    return MODELS[key]


def load_hf(key: str, device: str = "cuda", dtype: str = "bfloat16", local_files_only: bool = True):
    """Tokenizer and model at the pinned revision; the tiny model is built in memory instead."""
    if key == "tiny":
        return tiny()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = get(key)
    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.revision, local_files_only=local_files_only)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(spec.hf_id, revision=spec.revision, dtype=getattr(torch, dtype),
                                                 local_files_only=local_files_only).to(device)
    return tok, model


TINY_CORPUS = (
    "<reasoning>try the smaller patch and keep the best width</reasoning>\n",
    '[[16,128,"gelu",true],[8,64,"relu",false],[32,256,"gelu",true]]',
    "Each configuration sets one value per field. Its score is a validation error from one training run.",
    "Fields, in order, with their allowed values:", "Evaluated configurations, oldest first",
    "Per field value: evaluated count, best and mean score:", "Best so far:", "Budget: used 3 of 12 full runs",
    "Propose 4 new configurations, the most promising first.", "0.4123 0.3981 1.2e+03 failed",
)

TINY_CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% endif %}"
)


def tiny_tokenizer(vocab_size: int = 512):
    """A byte-level BPE tokenizer trained in memory on prompt-like text, with ChatML special tokens."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    specials = ["<|endoftext|>", "<|im_start|>", END_TOKEN]
    core = Tokenizer(models.BPE(unk_token=None))
    core.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    core.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=specials, show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    core.train_from_iterator(list(TINY_CORPUS) * 8, trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object=core, eos_token=END_TOKEN, pad_token="<|endoftext|>")
    tok.chat_template = TINY_CHAT_TEMPLATE
    tok.padding_side = "left"
    return tok


def tiny(seed: int = 0, arch: str = "qwen3"):
    """A randomly initialised two-layer Qwen3 (or Qwen2) on the CPU in float32, and its tokenizer."""
    import torch
    import transformers

    tok = tiny_tokenizer()
    common = dict(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192,
                  tie_word_embeddings=True, eos_token_id=tok.convert_tokens_to_ids(END_TOKEN),
                  pad_token_id=tok.pad_token_id)
    torch.manual_seed(seed)
    if arch == "qwen3":
        model = transformers.Qwen3ForCausalLM(transformers.Qwen3Config(head_dim=8, **common))
    elif arch == "qwen2":
        model = transformers.Qwen2ForCausalLM(transformers.Qwen2Config(**common))
    else:
        raise ValueError(f"unknown tiny architecture {arch}")
    return tok, model.float().eval()
