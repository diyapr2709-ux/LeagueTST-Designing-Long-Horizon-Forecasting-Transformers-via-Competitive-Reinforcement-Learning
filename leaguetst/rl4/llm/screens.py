"""Name screens the LLM layer applies on its own, beside the RL core's guard.

refuse_held_out stops training, SFT and teacher runs from touching a table
whose id names a held-out target (ETTh1 T=336, ILI T=24) or a series close to
one. It is a second line only: the RL core's guard (ids, lineage, value
hashes) is the main check. prompt_hits lists dataset names, model-family
names, arm names and repository text found in a rendered prompt; every LLM
prompt must have none (critic 5.2 item 2), so no prompt can hand a model its
pretraining memory of these benchmarks by name.
"""

from __future__ import annotations

import re
from typing import Iterable

HELD_OUT_SUBSTRINGS = ("etth", "ettm", "illness", "ilinet", "ilitotal", "fluview", "flunet", "covid", "sarscov",
                       "transformeroil", "influenza")
HELD_OUT_TOKENS = ("ili", "ett", "flu")

PROMPT_DENY = (
    r"ett[hm]?\d?", r"ili", r"illness", r"influenza", r"flu", r"fluview", r"ilinet", r"covid\w*",
    r"transformer[ _-]?oil", r"electricity[ _-]?transformer", r"patch[ _-]?tst", r"league[ _-]?tst", r"dlinear",
    r"informer", r"autoformer", r"fedformer", r"timesnet", r"league\d*", r"norelabel\d*", r"grpo\w*",
    r"qwen\w*", r"claude", r"anthropic", r"prereg\w*", r"ledger", r"trainval", r"msml\d*", r"msai\d*",
    r"zaratan", r"nexus", r"leaguetst",
)
PROMPT_DENY_PATHS = (r"docs/", r"results/", r"data/", r"scripts/", r"configs/")
_PROMPT_RE = re.compile(r"(?<![a-z0-9])(?:(" + "|".join(PROMPT_DENY) + r")(?![a-z0-9])|(" + "|".join(PROMPT_DENY_PATHS)
                        + r"))", re.IGNORECASE)


class HeldOutRefused(ValueError):
    """A table id names a held-out target or a series close to one."""


def held_out_reason(table_id: str) -> str | None:
    """Why a table id is refused, or None."""
    text = str(table_id).lower()
    compact = re.sub(r"[^a-z0-9]", "", text)
    for marker in HELD_OUT_SUBSTRINGS:
        if marker in compact:
            return f"names {marker!r}"
    tokens = [t for t in re.split(r"[^a-z0-9]+", text) if t]
    for token in tokens:
        stem = re.sub(r"\d+$", "", token)
        if stem in HELD_OUT_TOKENS or token in HELD_OUT_TOKENS:
            return f"has the token {token!r}"
    return None


def refuse_held_out(table_ids: Iterable[str]) -> None:
    """Raise HeldOutRefused on the first id that names a held-out target."""
    for table_id in table_ids:
        reason = held_out_reason(table_id)
        if reason is not None:
            raise HeldOutRefused(f"table {table_id!r} {reason}; held-out targets never enter training, SFT or teachers")


def prompt_hits(text: str) -> list[str]:
    """Every denied name or repository string in a prompt, in order of appearance."""
    return [m.group(0) for m in _PROMPT_RE.finditer(text)]


def check_prompt(text: str) -> None:
    hits = prompt_hits(text)
    if hits:
        raise ValueError(f"prompt contains denied names {sorted(set(hits))}")
