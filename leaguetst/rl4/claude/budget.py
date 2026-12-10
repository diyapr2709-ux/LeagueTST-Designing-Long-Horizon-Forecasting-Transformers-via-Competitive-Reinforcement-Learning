"""The Claude spend guard: a hard $200 cap, fixed phase caps, whole-search reservations, a locked JSONL ledger.

Before a search starts, its worst case is reserved: calls x (the whole
input bound billed as a cache write, plus max_tokens of output, thinking
included). The reservation is refused if it would take the committed total
past $200 or its phase past the phase cap, so no search is cut mid-way by the
cap. Each call inside a search must fit what is left of its reservation;
after the call, response.usage is priced (input, cache write at 1.25x or 2x
for a one-hour write, cache read, output) at the rate of the model that
served it (response.model, logged on every row; an unknown model at the
dearest rate in the table) and a row is appended. A call that fails keeps its
worst case unless the error shows the request was refused before any work
(400, 401, 403, 404, 413, 422, 429). Releasing a reservation frees what it did
not spend. Every check and the row that records it are written under one
exclusive file lock (a reservation's check and its "reserve" row; a call's
check against its reservation and its "call_start" row), so parallel
processes cannot overspend.

Committed = billed calls + the unspent part of every open reservation.

Phases (owner's split, 5 Dec 2026): pilot $35, teacher $90, comparator $45,
reserve $25, and Fable 5.2 at most min($45, $90 minus the teacher spend),
open only once the teacher phase is closed; a closed teacher phase then keeps
only what it spent. The effective caps therefore never sum past $195, and a
reservation is refused if they would sum past $200. Fable 5.2 is never a teacher; it is
an optional, anonymised-only, descriptive reference. The reserve backs retries
of an existing phase and never funds a new arm. Effort is fixed per phase and
recorded on every row. Server-side fallbacks are never requested, so every
call bills at a known rate.

Prices per 1M tokens (claude-api skill reference, cached 2026-11-03): Haiku 5.5
$0.10 in, $0.50 out, cache read 0.05x input, and $0.50 / $2.50 for prompts over
100K tokens; Sonnet 5.5 $2 / $10, cache read $0.10; Opus 5.5 $4 / $20, cache read
$0.20; Fable 5.2 $8 / $40, cache read $0.20; cache writes 1.25x input.
"""

from __future__ import annotations

import fcntl
import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

TOTAL_CAP = 200.0
MAX_TOKENS = 8192
"""max_tokens of every registered call: adaptive thinking and the answer together (A42.15)."""
CACHE_WRITE = 1.25
CACHE_WRITE_1H = 2.0
NOT_BILLED_STATUS = frozenset({400, 401, 403, 404, 413, 422, 429})
EFFORTS = ("low", "medium", "high", "xhigh", "max")

HAIKU, SONNET, OPUS, FABLE = "claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2"


@dataclass(frozen=True)
class Price:
    """Dollars per 1M tokens; the long tier applies when the prompt is over long_threshold tokens."""

    input: float
    output: float
    cache_read: float
    long_threshold: int | None = None
    long_input: float | None = None
    long_output: float | None = None
    long_cache_read: float | None = None

    def at(self, prompt_tokens: int) -> tuple[float, float, float]:
        if self.long_threshold is not None and prompt_tokens > self.long_threshold:
            return float(self.long_input), float(self.long_output), float(self.long_cache_read)
        return self.input, self.output, self.cache_read


PRICES: dict[str, Price] = {
    HAIKU: Price(0.10, 0.50, 0.005, 100_000, 0.50, 2.50, 0.025),
    SONNET: Price(2.00, 10.00, 0.10),
    OPUS: Price(4.00, 20.00, 0.20),
    FABLE: Price(8.00, 40.00, 0.20),
}
DEAREST = Price(max(max(p.input, p.long_input or 0) for p in PRICES.values()),
                max(max(p.output, p.long_output or 0) for p in PRICES.values()),
                max(max(p.cache_read, p.long_cache_read or 0) for p in PRICES.values()))


@dataclass(frozen=True)
class Phase:
    """One spending phase: its cap, effort, models and the controls it enforces."""

    name: str
    cap: float
    effort: str
    max_tokens: int
    models: tuple[str, ...]
    anonymised_only: bool = True
    held_out_allowed: bool = False
    needs_freeze: bool = False
    funded_from: str | None = None


PHASES: dict[str, Phase] = {
    "pilot": Phase("pilot", 35.0, "medium", MAX_TOKENS, (HAIKU, SONNET, OPUS)),
    "teacher": Phase("teacher", 90.0, "medium", MAX_TOKENS, (HAIKU, SONNET, OPUS)),
    "comparator": Phase("comparator", 45.0, "medium", MAX_TOKENS, (HAIKU, SONNET, OPUS), held_out_allowed=True,
                        needs_freeze=True),
    "fable": Phase("fable", 45.0, "medium", MAX_TOKENS, (FABLE,), held_out_allowed=True, needs_freeze=True,
                   funded_from="teacher"),
    "reserve": Phase("reserve", 25.0, "medium", MAX_TOKENS, (HAIKU, SONNET, OPUS)),
}
assert sum(p.cap for p in PHASES.values() if p.funded_from is None) <= TOTAL_CAP


class BudgetExceeded(RuntimeError):
    """A reservation or call would take the spend past a cap, or a phase rule forbids it."""


def _get(usage: Any, name: str) -> int:
    value = usage.get(name) if isinstance(usage, Mapping) else getattr(usage, name, None)
    return int(value or 0)


def _one_hour_writes(usage: Any) -> int:
    detail = usage.get("cache_creation") if isinstance(usage, Mapping) else getattr(usage, "cache_creation", None)
    if detail is None:
        return 0
    return _get(detail, "ephemeral_1h_input_tokens")


def price_of(model: str) -> Price:
    """The model's price; an unknown model is billed at the dearest rate in the table."""
    return PRICES.get(model, DEAREST)


def call_cost(model: str, usage: Any) -> float:
    """Dollars for one response's usage at the served model's rate."""
    fresh, write = _get(usage, "input_tokens"), _get(usage, "cache_creation_input_tokens")
    read, out = _get(usage, "cache_read_input_tokens"), _get(usage, "output_tokens")
    write_1h = min(_one_hour_writes(usage), write)
    rate_in, rate_out, rate_read = price_of(model).at(fresh + write + read)
    dollars = (fresh * rate_in + (write - write_1h) * CACHE_WRITE * rate_in + write_1h * CACHE_WRITE_1H * rate_in
               + read * rate_read + out * rate_out)
    return dollars / 1e6


def worst_case_call(model: str, input_tokens: int, max_tokens: int) -> float:
    """Dollars if the whole input were a cache write and the output ran to max_tokens."""
    if model not in PRICES:
        raise BudgetExceeded(f"no price for {model}; add it to the table before calling it")
    rate_in, rate_out, _ = PRICES[model].at(int(input_tokens))
    return (CACHE_WRITE * input_tokens * rate_in + max_tokens * rate_out) / 1e6


def billed_on_error(error: BaseException) -> bool:
    """False only when the status shows the API refused the request before any work."""
    status = getattr(error, "status_code", None)
    return not (isinstance(status, int) and status in NOT_BILLED_STATUS)


class Reservation:
    """The worst case of one search, held in the ledger until released."""

    def __init__(self, guard: "BudgetGuard", rid: str, phase: Phase, model: str, amount: float, calls: int):
        self.guard, self.id, self.phase, self.model, self.amount, self.calls = guard, rid, phase, model, amount, calls
        self.spent, self.calls_made, self.open = 0.0, 0, True

    def __enter__(self) -> "Reservation":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.release()

    def call(self, send: Callable[[], Any], input_tokens: int, max_tokens: int, **meta: Any) -> Any:
        """Check the call fits the reservation, send it, price and record it."""
        worst = worst_case_call(self.model, input_tokens, max_tokens)
        with self.guard._lock():
            rows = self.guard.rows()
            if not self.open or any(r["kind"] == "release" and r["id"] == self.id for r in rows):
                raise BudgetExceeded(f"reservation {self.id} is released")
            calls = [r for r in rows if r["kind"] in ("call", "call_start") and r.get("reservation") == self.id]
            spent = sum(float(r.get("cost", 0.0)) for r in calls if r["kind"] == "call")
            started = sum(1 for r in calls if r["kind"] == "call_start")
            if started >= self.calls or worst > self.amount - spent + 1e-12:
                raise BudgetExceeded(f"reservation {self.id}: call {started + 1} with worst case ${worst:.4f} does "
                                     f"not fit what is left (${self.amount - spent:.4f} for {self.calls - started} "
                                     "calls)")
            self.guard._write({"kind": "call_start", "reservation": self.id, "worst_case": worst})
        self.calls_made += 1
        base = {"kind": "call", "reservation": self.id, "phase": self.phase.name, "requested": self.model,
                "effort": self.phase.effort, "worst_case": worst, "max_tokens": max_tokens, **meta}
        try:
            response = send()
        except BaseException as error:
            cost = worst if billed_on_error(error) else 0.0
            self.spent += cost
            self.guard.append({**base, "status": "error", "error": type(error).__name__,
                               "status_code": getattr(error, "status_code", None), "served": None, "cost": cost})
            raise
        served = getattr(response, "model", None) or "unknown"
        usage = getattr(response, "usage", None) or {}
        cost = call_cost(served, usage)
        self.spent += cost
        self.guard.append({**base, "status": "ok", "served": served, "cost": cost,
                           "stop_reason": getattr(response, "stop_reason", None),
                           "request_id": getattr(response, "_request_id", None),
                           **{k: _get(usage, k) for k in ("input_tokens", "cache_creation_input_tokens",
                                                          "cache_read_input_tokens", "output_tokens")},
                           "cache_write_1h": _one_hour_writes(usage)})
        return response

    def release(self) -> None:
        if self.open:
            self.open = False
            self.guard.append({"kind": "release", "id": self.id, "spent": self.spent})


class BudgetGuard:
    """The spend ledger and its caps; a guard can lower the total cap, never raise it."""

    def __init__(self, ledger: str | Path, cap: float = TOTAL_CAP, phases: Mapping[str, Phase] = PHASES):
        if cap > TOTAL_CAP:
            raise ValueError(f"the project cap is ${TOTAL_CAP:.0f}; a guard may lower it, never raise it")
        for name, phase in phases.items():
            if name in PHASES and phase.cap > PHASES[name].cap:
                raise ValueError(f"phase {name}: a guard may lower a phase cap, never raise it")
        self.ledger, self.cap, self.phases = Path(ledger), float(cap), dict(phases)

    @contextmanager
    def _lock(self):
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with open(self.ledger.with_suffix(self.ledger.suffix + ".lock"), "w") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def append(self, row: Mapping[str, Any]) -> None:
        with self._lock():
            self._write(row)

    def _write(self, row: Mapping[str, Any]) -> None:
        with open(self.ledger, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"time": time.time(), **row}, sort_keys=True, default=str) + "\n")

    def rows(self) -> list[dict[str, Any]]:
        if not self.ledger.exists():
            return []
        return [json.loads(line) for line in self.ledger.read_text().splitlines() if line.strip()]

    def committed(self, phase: str | None = None, rows: list[dict[str, Any]] | None = None) -> float:
        """Billed calls plus the unspent part of every open reservation, overall or for one phase."""
        rows = self.rows() if rows is None else rows
        reservations = {r["id"]: r for r in rows if r["kind"] == "reserve"}
        released = {r["id"] for r in rows if r["kind"] == "release"}
        spent: dict[str, float] = {}
        total = 0.0
        for r in rows:
            if r["kind"] == "call" and (phase is None or r["phase"] == phase):
                total += float(r["cost"])
                spent[r["reservation"]] = spent.get(r["reservation"], 0.0) + float(r["cost"])
        for rid, r in reservations.items():
            if rid not in released and (phase is None or r["phase"] == phase):
                total += max(0.0, float(r["amount"]) - spent.get(rid, 0.0))
        return total

    def closed(self, phase: str, rows: list[dict[str, Any]] | None = None) -> bool:
        rows = self.rows() if rows is None else rows
        return any(r["kind"] == "close_phase" and r["phase"] == phase for r in rows)

    def phase_cap(self, phase: str, rows: list[dict[str, Any]] | None = None) -> float:
        """The phase's effective cap.

        A phase funded from another (Fable from teacher) gets min(its cap,
        the source's cap minus the source's spend), and only once the source
        is closed; a closed source that funds another phase keeps only what it
        spent. So the effective caps never sum to more than the static caps
        of the self-funded phases.
        """
        rows = self.rows() if rows is None else rows
        spec = self.phases[phase]
        if spec.funded_from is not None:
            source = self.phases[spec.funded_from]
            if not self.closed(source.name, rows):
                return 0.0
            return max(0.0, min(spec.cap, source.cap - self.committed(source.name, rows)))
        funds_other = any(p.funded_from == phase for p in self.phases.values())
        if funds_other and self.closed(phase, rows):
            return self.committed(phase, rows)
        return spec.cap

    def cap_plan(self, rows: list[dict[str, Any]] | None = None) -> dict[str, float]:
        """Every phase's effective cap now."""
        rows = self.rows() if rows is None else rows
        return {name: self.phase_cap(name, rows) for name in self.phases}

    def close_phase(self, phase: str) -> None:
        """No new reservation in this phase; its unspent money can then fund a phase funded from it."""
        with self._lock():
            rows = self.rows()
            open_ids = {r["id"] for r in rows if r["kind"] == "reserve" and r["phase"] == phase}
            open_ids -= {r["id"] for r in rows if r["kind"] == "release"}
            if open_ids:
                raise BudgetExceeded(f"phase {phase} still has open reservations {sorted(open_ids)}")
            self._write({"kind": "close_phase", "phase": phase})

    def reserve(self, phase: str, model: str, calls: int, input_tokens: int, max_tokens: int, search_id: str,
                covers: str | None = None) -> Reservation:
        """Reserve a whole search's worst case, or refuse."""
        if phase not in self.phases:
            raise BudgetExceeded(f"unknown phase {phase}")
        spec = self.phases[phase]
        if model not in spec.models:
            raise BudgetExceeded(f"phase {phase} does not use {model}")
        if calls < 1:
            raise ValueError("a search makes at least one call")
        amount = calls * worst_case_call(model, input_tokens, max_tokens)
        with self._lock():
            rows = self.rows()
            if self.closed(phase, rows):
                raise BudgetExceeded(f"phase {phase} is closed")
            if phase == "reserve":
                if covers not in self.phases or covers in ("reserve", "fable"):
                    raise BudgetExceeded("the reserve backs an existing phase (covers=pilot, teacher or comparator)")
                if not any(r["kind"] == "reserve" and r["phase"] == covers for r in rows):
                    raise BudgetExceeded("the reserve never funds a new arm: the covered phase has not started")
            plan = self.cap_plan(rows)
            if sum(plan.values()) > TOTAL_CAP + 1e-9:
                raise BudgetExceeded(f"the phase caps {plan} sum to ${sum(plan.values()):.2f}, over ${TOTAL_CAP:.0f}")
            total = self.committed(None, rows)
            if total + amount > self.cap + 1e-12:
                raise BudgetExceeded(f"committed ${total:.4f} + worst case ${amount:.4f} would pass the cap "
                                     f"${self.cap:.2f}")
            in_phase, cap = self.committed(phase, rows), self.phase_cap(phase, rows)
            if in_phase + amount > cap + 1e-12:
                raise BudgetExceeded(f"phase {phase}: committed ${in_phase:.4f} + worst case ${amount:.4f} would pass "
                                     f"${cap:.2f}")
            rid = uuid.uuid4().hex[:12]
            self._write({"kind": "reserve", "id": rid, "phase": phase, "model": model, "amount": amount,
                         "calls": calls, "input_tokens": input_tokens, "max_tokens": max_tokens,
                         "effort": spec.effort, "search_id": search_id, "covers": covers})
        return Reservation(self, rid, spec, model, amount, calls)
