"""Regularized evolution with Qwen as the mutation step (K4 fallback, amendment A33).

The search is RE of leaguetst.search.replay (aging evolution, population 20,
tournament 5, the same random number streams), with one change: the child of
the tournament winner is chosen by the base model instead of by a random
one-field mutation. The model sees the prompt of the prompted-Qwen baseline
(leaguetst.architect.prompt) built from the current population, plus the
parent, and writes the child under constrained decoding: the only texts it
can produce are the feasible configs that differ from the parent in exactly
one field and are not evaluated yet. When no such config exists, RE's own
mutation (nearest unseen config) is used and counted.

The model and decoding are those of the prompted baseline: Qwen2.5-1.5B-Instruct
at the pinned revision, bf16, plain ancestral sampling at temperature 1
(leaguetst.architect.llm.sampling_config). The device is a parameter, so the
search runs on Apple MPS as well as CUDA; leaguetst/architect/llm.py is not
changed (its digest is pinned in docs/e4_rerun.sha256).
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from leaguetst.architect.constrained import ConfigTrie, canonical_text
from leaguetst.architect.prompt import build_messages
from leaguetst.search.replay import MUTABLE_FIELDS, Oracle, Space, mutate

# (parent id, population as (id, value) pairs, ids already seen) -> chosen child id or None
Mutator = Callable[[str, list[tuple[str, float]], set[str]], "str | None"]


@dataclass
class MutationLog:
    calls: int = 0
    model_children: int = 0
    fallbacks: int = 0
    reasons: dict[str, int] = field(default_factory=dict)


def neighbours(parent: str, space: Space, seen: set[str]) -> list[str]:
    """Feasible configs that differ from ``parent`` in exactly one field and are not in ``seen``."""
    base = space.choices[parent]
    out = []
    for name in MUTABLE_FIELDS:
        for value in space.domains[name]:
            if value == base[name]:
                continue
            child = space.to_id({**base, name: value})
            if child is not None and child not in seen:
                out.append(child)
    return sorted(set(out))


def regularized_evolution_llm(mutator: Mutator, log: MutationLog, population_size: int = 20, sample_size: int = 5):
    """RE (replay.regularized_evolution) with the child drawn by ``mutator``."""

    def run(oracle: Oracle, space: Space, rng: np.random.Generator) -> None:
        population: deque[tuple[str, float]] = deque()
        seen: set[str] = set()
        for index in rng.permutation(len(space.ids))[:population_size]:
            cid = space.ids[index]
            population.append((cid, oracle.full(cid)))
            seen.add(cid)
        while True:
            picks = rng.choice(len(population), size=min(sample_size, len(population)), replace=False)
            parent = min((population[i] for i in picks), key=lambda item: item[1])[0]
            log.calls += 1
            child = mutator(parent, list(population), seen)
            if child is not None and (child in seen or child not in space.id_set):
                child = None  # never a duplicate or an unknown config, whatever the mutator returns
            reason = getattr(mutator, "last_reason", None) or ("model child" if child is not None else "declined")
            log.reasons[reason] = log.reasons.get(reason, 0) + 1
            if child is None:
                log.fallbacks += 1
                child = mutate(parent, space, rng, seen)
            else:
                log.model_children += 1
            population.append((child, oracle.full(child)))
            seen.add(child)
            population.popleft()

    return run


class _Subspace:
    """The slice of a Space a ConfigTrie needs, restricted to some ids."""

    def __init__(self, space: Space, ids: list[str]):
        self.ids = ids
        self.choices = space.choices


def parent_line(parent: str, space: Space) -> str:
    return (f"Parent configuration: {canonical_text(space.choices[parent])}. "
            "Propose a child that changes exactly one field of the parent, that you expect to score lower.")


class QwenMutator:
    """The base model as RE's mutation step, on any torch device."""

    def __init__(self, model_name: str, revision: str | None, device: str, dataset: str, horizon: int, space: Space,
                 temperature: float = 1.0):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from leaguetst.architect.llm import END_TOKEN

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name, revision=revision)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision,
                                                          dtype=torch.bfloat16).to(device).eval()
        self.device = device
        self.end_id = self.tok.convert_tokens_to_ids(END_TOKEN)
        self.dataset, self.horizon, self.space, self.temperature = dataset, horizon, space, temperature

    def messages(self, parent: str, population: list[tuple[str, float]]) -> list[dict[str, str]]:
        messages = build_messages(self.dataset, self.horizon, self.space, population)
        user = messages[1]["content"].splitlines()
        # The baseline's closing request is replaced by the parent and the one-field rule; the answer format stays.
        user = [line for line in user if not line.startswith("Propose one new configuration")]
        user.insert(len(user) - 1, parent_line(parent, self.space))
        return [messages[0], {"role": "user", "content": "\n".join(user)}]

    def __call__(self, parent: str, population: list[tuple[str, float]], seen: set[str]) -> str | None:
        from leaguetst.architect.llm import sampling_config

        options = neighbours(parent, self.space, seen)
        self.last_options = len(options)
        if not options:
            self.last_reason = "no unseen one-field child"
            return None
        trie = ConfigTrie(lambda text: self.tok.encode(text, add_special_tokens=False), _Subspace(self.space, options),
                          self.end_id)
        text = self.tok.apply_chat_template(self.messages(parent, population), tokenize=False, add_generation_prompt=True)
        ids = self.tok(text, return_tensors="pt")["input_ids"].to(self.device)
        length = ids.shape[1]
        with self.torch.no_grad():
            out = self.model.generate(input_ids=ids, attention_mask=self.torch.ones_like(ids),
                                      generation_config=sampling_config(self.tok, self.temperature, 112),
                                      prefix_allowed_tokens_fn=lambda _b, sent: trie.allowed(sent[length:].tolist()))
        completion = self.tok.decode(out[0, length:], skip_special_tokens=True).strip()
        by_text = {t: cid for cid, t in trie.texts.items()}
        if completion in by_text:
            self.last_reason = "model child"
            return by_text[completion]
        # Only an allowed child is used: a parsed config outside the options (seen, or more than one field
        # away) goes to RE's own mutation and is counted as a fallback (A33).
        try:
            cid = self.space.to_id(json.loads(completion))
        except (json.JSONDecodeError, TypeError, AttributeError):
            cid = None
        self.last_reason = "model child" if cid in options else "answer not an allowed child"
        return cid if cid in options else None
