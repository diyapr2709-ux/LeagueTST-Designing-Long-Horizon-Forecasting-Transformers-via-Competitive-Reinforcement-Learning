"""The architect's prompt and the strict parser of its answer.

Layout, chosen for prefix caching (the sampler's and a paid teacher's): a
system line and a header that depends only on the table come first, then
every evaluated configuration in the order it was evaluated, oldest first,
so each step's prompt extends the previous step's; what changes every step
(per-value summary, best so far, budget, how many to propose) comes last.
A configuration is written compactly as a JSON list of its values in field
order (encoding "values") or of value positions (encoding "index"). The
answer is a short reasoning span inside <reasoning></reasoning>, whose
opening tag ends the prompt, then one JSON list of up to k configurations.
Field names and values are the observation's own, so an anonymised table
gives an anonymised prompt; the table id never appears, and a rendered
prompt must pass screens.check_prompt.

parse_completion is strict: a malformed answer is rejected whole, and each
listed configuration is accepted or rejected with a reason (wrong length, a
value outside its field, infeasible, already evaluated, repeated in the
answer, beyond k).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from leaguetst.rl4.interfaces import Observation
from leaguetst.rl4.llm.screens import check_prompt

REASONING_OPEN = "<reasoning>"
REASONING_CLOSE = "</reasoning>"
SYSTEM = "You tune a machine-learning model by choosing which configurations to look up in a table of results."
ENCODINGS = ("values", "index")
ORDERS = ("chronological", "best_first")


@dataclass(frozen=True)
class PromptSpec:
    """How the prompt is written; every field is one switch for an ablation."""

    reasoning_tokens: int = 96
    summary: bool = True
    encoding: str = "values"
    order: str = "chronological"
    digits: int = 4

    def __post_init__(self) -> None:
        if self.encoding not in ENCODINGS:
            raise ValueError(f"unknown encoding {self.encoding}")
        if self.order not in ORDERS:
            raise ValueError(f"unknown order {self.order}")
        if self.reasoning_tokens < 0 or self.digits < 1:
            raise ValueError("reasoning_tokens must be at least 0 and digits at least 1")


def plain(value: Any) -> Any:
    """A JSON-ready copy of a numpy or Python scalar."""
    if isinstance(value, (str, bytes, bool, int, float)) or value is None:
        return value
    item = getattr(value, "item", None)
    return item() if callable(item) else value


def value_text(value: Any) -> str:
    return json.dumps(plain(value), separators=(",", ":"))


def config_key(config: Mapping[str, Any], fields: Sequence[str]) -> tuple[str, ...]:
    """A hashable, type-exact key of a config over the given fields."""
    return tuple(value_text(config[f]) for f in fields)


def _position(values: Sequence[Any], value: Any) -> int:
    text = value_text(value)
    for i, v in enumerate(values):
        if value_text(v) == text:
            return i
    raise ValueError(f"value {text} is not in its field")


def encode_config(config: Mapping[str, Any], fields: Mapping[str, Sequence[Any]], encoding: str = "values") -> str:
    """The compact JSON text of one config."""
    if encoding == "values":
        items = [value_text(config[f]) for f in fields]
    else:
        items = [str(_position(values, config[f])) for f, values in fields.items()]
    return "[" + ",".join(items) + "]"


def encode_answer(configs: Sequence[Mapping[str, Any]], fields: Mapping[str, Sequence[Any]],
                  encoding: str = "values") -> str:
    return "[" + ",".join(encode_config(c, fields, encoding) for c in configs) + "]"


def score_text(value: float, digits: int) -> str:
    return f"{value:.{digits}g}" if math.isfinite(value) else "failed"


def _number(value: float) -> str:
    return f"{value:.6g}"


@dataclass(frozen=True)
class Prompt:
    """A rendered prompt: the cacheable prefix (header and history) and the per-step tail."""

    system: str
    prefix: str
    tail: str
    assistant_prefix: str

    @property
    def user(self) -> str:
        return self.prefix + self.tail

    def messages(self) -> list[dict[str, str]]:
        return [{"role": "system", "content": self.system}, {"role": "user", "content": self.user}]


def _field_line(name: str, values: Sequence[Any], encoding: str) -> str:
    if encoding == "values":
        return f"{name}: [" + ", ".join(value_text(v) for v in values) + "]"
    return f"{name}: " + ", ".join(f"{i}={value_text(v)}" for i, v in enumerate(values))


def header(obs: Observation, spec: PromptSpec) -> str:
    """The part of the prompt fixed by the table alone."""
    names = list(obs.fields)
    lines = ["Each configuration sets one value per field. Its score is a validation error from one training run: "
             "lower is better."]
    if obs.anonymised:
        lines.append("Field names and values are codes; what they stand for is hidden.")
    lines.append("Fields, in order, with their allowed values:")
    lines += [_field_line(f, obs.fields[f], spec.encoding) for f in names]
    placeholder = "[" + ", ".join(f"<{f}>" for f in names) + "]"
    if spec.encoding == "values":
        lines.append(f"Write a configuration as a JSON list of its values in this field order: {placeholder}.")
    else:
        lines.append("Write a configuration as a JSON list of value positions, counting from 0, in this field order: "
                     f"{placeholder}.")
    lines.append("Propose only configurations that have not been evaluated, each one once.")
    if spec.reasoning_tokens:
        words = max(1, int(spec.reasoning_tokens * 0.75))
        lines.append(f"Answer with a short note of at most {words} words inside {REASONING_OPEN}{REASONING_CLOSE}, "
                     "then one JSON list of configurations and nothing after it.")
    else:
        lines.append("Answer with one JSON list of configurations and nothing else.")
    order = "oldest first" if spec.order == "chronological" else "best first"
    lines.append(f"Evaluated configurations, {order} (configuration, then score):")
    return "\n".join(lines) + "\n"


def _ordered(history: Sequence[tuple[Mapping[str, Any], float, float]], order: str):
    if order == "chronological":
        return list(history)
    return sorted(history, key=lambda h: (not math.isfinite(h[1]), h[1] if math.isfinite(h[1]) else 0.0))


def value_summary(obs: Observation) -> dict[str, list[tuple[Any, int, float | None, float | None]]]:
    """Per field and value: (value, evaluated configs with it, best and mean of their finite scores)."""
    out: dict[str, list[tuple[Any, int, float | None, float | None]]] = {}
    for f, values in obs.fields.items():
        rows = []
        for v in values:
            key = value_text(v)
            seen = [s for c, s, _ in obs.history if value_text(c[f]) == key]
            good = [s for s in seen if math.isfinite(s)]
            rows.append((v, len(seen), min(good) if good else None, sum(good) / len(good) if good else None))
        out[f] = rows
    return out


def tail(obs: Observation, k: int, spec: PromptSpec) -> str:
    """The part of the prompt that changes every step."""
    lines = [""]
    if not obs.history:
        lines.append("No configuration has been evaluated yet.")
    elif spec.summary:
        lines.append("Per field value: evaluated count, best and mean score:")
        for f, rows in value_summary(obs).items():
            parts = []
            for i, (v, n, best, mean) in enumerate(rows):
                label = value_text(v) if spec.encoding == "values" else str(i)
                if best is None:
                    parts.append(f"{label} {n}" + (" failed" if n else ""))
                else:
                    parts.append(f"{label} {n} {score_text(best, spec.digits)} {score_text(mean, spec.digits)}")
            lines.append(f"{f}: " + "; ".join(parts))
    finite = [h for h in obs.history if math.isfinite(h[1])]
    if finite:
        best = min(finite, key=lambda h: h[1])
        lines.append(f"Best so far: {encode_config(best[0], obs.fields, spec.encoding)} "
                     f"{score_text(best[1], spec.digits)}")
    left = max(obs.budget_total - obs.budget_used, 0.0)
    lines.append(f"Budget: {_number(obs.budget_used)} of {_number(obs.budget_total)} full training runs used, "
                 f"{_number(left)} left.")
    lines.append(f"Propose {k} new configuration{'s' if k != 1 else ''}, the most promising first.")
    return "\n".join(lines)


def render(obs: Observation, k: int, spec: PromptSpec = PromptSpec()) -> Prompt:
    """The prompt for one step; raises if it would contain a denied name."""
    if k < 1:
        raise ValueError("k must be at least 1")
    history = [f"{encode_config(c, obs.fields, spec.encoding)} {score_text(s, spec.digits)}"
               for c, s, _ in _ordered(obs.history, spec.order)]
    prefix = header(obs, spec) + "".join(line + "\n" for line in history)
    prompt = Prompt(SYSTEM, prefix, tail(obs, k, spec), REASONING_OPEN if spec.reasoning_tokens else "")
    check_prompt(prompt.system + "\n" + prompt.user)
    return prompt


@dataclass
class ParseResult:
    """What a completion proposed: the accepted configs, each rejection with its reason, or a whole-answer error."""

    configs: list[dict[str, Any]] = field(default_factory=list)
    rejected: list[tuple[int, str]] = field(default_factory=list)
    error: str | None = None
    reasoning: str = ""
    answer: str = ""

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.configs)

    def record(self) -> dict[str, Any]:
        return {"accepted": len(self.configs), "rejected": [list(r) for r in self.rejected], "error": self.error}


def _split_reasoning(text: str, required: bool) -> tuple[str, str, str | None]:
    """(reasoning, answer, error): the span before the closing tag and the text after it."""
    index = text.find(REASONING_CLOSE)
    if index < 0:
        return ("", text, "reasoning_not_closed") if required else ("", text, None)
    reasoning = text[:index]
    if reasoning.lstrip().startswith(REASONING_OPEN):
        reasoning = reasoning.lstrip()[len(REASONING_OPEN):]
    return reasoning.strip(), text[index + len(REASONING_CLOSE):], None


def _strip_fence(answer: str) -> str:
    body = answer.strip()
    if body.startswith("```") and body.endswith("```") and len(body) >= 6:
        body = body[3:-3]
        if body.startswith("json"):
            body = body[4:]
    return body.strip()


def _lookup(values: Sequence[Any]) -> tuple[dict[str, Any], dict[float, list[Any]]]:
    exact = {value_text(v): v for v in values}
    numeric: dict[float, list[Any]] = {}
    for v in values:
        p = plain(v)
        if isinstance(p, (int, float)) and not isinstance(p, bool):
            numeric.setdefault(float(p), []).append(v)
    return exact, numeric


def _match(raw: Any, values: Sequence[Any], encoding: str, tables) -> tuple[bool, Any]:
    if encoding == "index":
        if isinstance(raw, int) and not isinstance(raw, bool) and 0 <= raw < len(values):
            return True, values[raw]
        return False, None
    exact, numeric = tables
    key = value_text(raw)
    if key in exact:
        return True, exact[key]
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw):
        options = numeric.get(float(raw), [])
        if len(options) == 1:
            return True, options[0]
    return False, None


def parse_completion(text: str, obs: Observation, k: int, spec: PromptSpec = PromptSpec(),
                     feasible: Callable[[dict[str, Any]], bool] | None = None) -> ParseResult:
    """Accepted configs of a completion, with the reason for each rejection.

    ``text`` is the completion after the prompt (special tokens removed); with
    a reasoning span it must contain the closing tag. A leading opening tag
    (a teacher that wrote it itself) and one surrounding code fence are
    tolerated; anything after the JSON list is not.
    """
    reasoning, answer, error = _split_reasoning(text, spec.reasoning_tokens > 0)
    result = ParseResult(reasoning=reasoning, answer=answer.strip())
    if error:
        result.error = error
        return result
    body = _strip_fence(answer)
    if not body:
        result.error = "no_answer"
        return result
    try:
        value, end = json.JSONDecoder().raw_decode(body)
    except json.JSONDecodeError as exc:
        result.error = f"malformed_json: {exc.msg}"
        return result
    if body[end:].strip():
        result.error = "text_after_answer"
        return result
    names = list(obs.fields)
    if not isinstance(value, list) or not value:
        result.error = "not_a_list" if not isinstance(value, list) else "empty_list"
        return result
    if not all(isinstance(item, list) for item in value):
        result.error = "not_a_list_of_configs"
        return result
    tables = {f: _lookup(obs.fields[f]) for f in names}
    seen = {config_key(c, names) for c, _, _ in obs.history}
    taken: set[tuple[str, ...]] = set()
    for i, item in enumerate(value):
        if i >= k:
            result.rejected.append((i, "beyond_k"))
            continue
        if len(item) != len(names):
            result.rejected.append((i, "wrong_length"))
            continue
        config, bad = {}, None
        for f, raw in zip(names, item):
            ok, matched = _match(raw, obs.fields[f], spec.encoding, tables[f])
            if not ok:
                bad = f"value_not_allowed:{f}"
                break
            config[f] = matched
        if bad:
            result.rejected.append((i, bad))
            continue
        key = config_key(config, names)
        if key in seen:
            result.rejected.append((i, "already_evaluated"))
        elif key in taken:
            result.rejected.append((i, "duplicate_in_answer"))
        elif feasible is not None and not feasible(config):
            result.rejected.append((i, "infeasible"))
        else:
            taken.add(key)
            result.configs.append(config)
    return result


def target_text(configs: Sequence[Mapping[str, Any]], obs: Observation, spec: PromptSpec) -> str:
    """An action-only completion for supervised targets: an empty reasoning span, then the JSON list."""
    answer = encode_answer(configs, obs.fields, spec.encoding)
    return f"{REASONING_CLOSE}\n{answer}" if spec.reasoning_tokens else answer
