"""The Claude Messages API client for teacher and comparator searches (anthropic Python SDK, 2.x).

Request shape for every model (Haiku 5.5, Sonnet 5.5, Opus 5.5, Fable 5.2):
adaptive thinking, output_config.effort fixed by the phase, no temperature,
top_p, top_k or budget_tokens (these models reject them), no server-side
fallbacks (the plain messages endpoint, so the served model never changes
mid-search), the prompt's cacheable prefix (header and history) as its own
text block with an ephemeral cache breakpoint and the per-step tail after it.
The SDK's own retries are off (max_retries 0): a retry is a new call through
the guard, so its cost is reserved like any other.

The API key is read from ~/.config/leaguetst/anthropic.env at the moment of
each call, passed to the SDK client and dropped; it is never printed, logged,
stored on this object or written to a transcript. Tests pass a fake
``sdk_factory`` and never import the SDK.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable, Sequence

from leaguetst.rl4.claude.budget import EFFORTS, PRICES, Reservation

KEY_FILE = Path("~/.config/leaguetst/anthropic.env")
KEY_NAME = "ANTHROPIC_API_KEY"
TOKEN_OVERHEAD = 256


def load_api_key(path: str | Path = KEY_FILE) -> str:
    """The key from a KEY=value file; the error never contains file content."""
    for line in Path(path).expanduser().read_text().splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if line.startswith(KEY_NAME) and "=" in line:
            name, value = line.split("=", 1)
            value = value.strip().strip('"').strip("'")
            if name.strip() == KEY_NAME and value:
                return value
    raise KeyError(f"{KEY_NAME} is not set in the key file")


def record_created_at(clients: Sequence["ClaudeClient"], path: str | Path, first_public_push: str) -> dict[str, Any]:
    """Write each model's created_at and whether it may teach (created on or before the repository's first public
    push, an owner-recorded date) to ``path`` as JSON with its sha256; returns the record (A42.15)."""
    push = date.fromisoformat(first_public_push)
    models = {}
    for client in clients:
        created = client.created_at()
        models[client.model] = {"created_at": created,
                                "teacher_allowed": date.fromisoformat(created[:10]) <= push}
    body = {"first_public_push": first_public_push, "models": models}
    text = json.dumps(body, indent=1, sort_keys=True) + "\n"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text)
    return {**body, "sha256": hashlib.sha256(text.encode()).hexdigest()}


def token_bound(*texts: str) -> int:
    """An upper bound on input tokens: UTF-8 bytes (a byte-level tokenizer never emits more tokens than bytes)
    plus a margin for role and formatting tokens."""
    return sum(len(t.encode("utf-8")) for t in texts) + TOKEN_OVERHEAD


@dataclass
class ClaudeReply:
    text: str
    stop_reason: str | None
    model: str
    usage: dict[str, int]
    request_id: str | None
    request: dict[str, Any]
    response: dict[str, Any] = field(default_factory=dict)

    @property
    def refused(self) -> bool:
        return self.stop_reason == "refusal"


def _usage_dict(usage: Any) -> dict[str, int]:
    names = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")
    if isinstance(usage, dict):
        return {n: int(usage.get(n) or 0) for n in names}
    return {n: int(getattr(usage, n, 0) or 0) for n in names}


def _response_dict(response: Any) -> dict[str, Any]:
    to_dict = getattr(response, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    blocks = []
    for block in getattr(response, "content", []) or []:
        kind = getattr(block, "type", None)
        blocks.append({"type": kind, "text": getattr(block, "text", None)} if kind == "text" else {"type": kind})
    return {"model": getattr(response, "model", None), "stop_reason": getattr(response, "stop_reason", None),
            "content": blocks, "usage": _usage_dict(getattr(response, "usage", {}))}


class ClaudeClient:
    """One model at one effort; every call is charged to a search's reservation."""

    def __init__(self, model: str, effort: str, max_tokens: int, key_file: str | Path = KEY_FILE,
                 sdk_factory: Callable[[str], Any] | None = None, timeout: float = 300.0):
        if model not in PRICES:
            raise ValueError(f"unknown model {model}")
        if effort not in EFFORTS:
            raise ValueError(f"unknown effort {effort}")
        self.model, self.effort, self.max_tokens = model, effort, int(max_tokens)
        self.key_file, self.timeout = Path(key_file), float(timeout)
        self._factory = sdk_factory

    def __repr__(self) -> str:
        return f"ClaudeClient(model={self.model!r}, effort={self.effort!r}, max_tokens={self.max_tokens})"

    def _sdk(self):
        key = load_api_key(self.key_file)
        if self._factory is not None:
            return self._factory(key)
        import anthropic

        return anthropic.Anthropic(api_key=key, max_retries=0, timeout=self.timeout)

    def request(self, system: str, prefix: str, tail: str) -> dict[str, Any]:
        """The request body (no credential), as sent and as saved in transcripts."""
        return {"model": self.model, "max_tokens": self.max_tokens, "system": system,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": prefix, "cache_control": {"type": "ephemeral"}},
                    {"type": "text", "text": tail}]}],
                "thinking": {"type": "adaptive"}, "output_config": {"effort": self.effort}}

    def created_at(self) -> str:
        """The model's created_at from the Models API (GET /v1/models/{id}; not billed), as ISO text."""
        value = self._sdk().models.retrieve(self.model).created_at
        return value.isoformat() if hasattr(value, "isoformat") else str(value)

    def complete(self, system: str, prefix: str, tail: str, reservation: Reservation, **meta: Any) -> ClaudeReply:
        """One guarded call; raises what the SDK raises after the guard has recorded it."""
        body = self.request(system, prefix, tail)
        response = reservation.call(lambda: self._sdk().messages.create(**body), token_bound(system, prefix, tail),
                                    self.max_tokens, **meta)
        text = "".join(getattr(b, "text", "") for b in (getattr(response, "content", None) or [])
                       if getattr(b, "type", None) == "text")
        return ClaudeReply(text, getattr(response, "stop_reason", None), getattr(response, "model", None) or "unknown",
                           _usage_dict(getattr(response, "usage", {})), getattr(response, "_request_id", None), body,
                           _response_dict(response))
