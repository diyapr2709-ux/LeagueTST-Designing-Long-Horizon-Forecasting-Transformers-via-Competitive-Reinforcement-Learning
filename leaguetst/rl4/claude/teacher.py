"""Claude as a search policy, and the guarded runner for one complete Claude search.

ClaudePolicy implements interfaces.SearchPolicy with the policy's own prompt
and strict parser (leaguetst.rl4.llm.prompt), so a teacher episode and a
student step see the same text. Controls (critic, section 5.2):

* every phase is anonymised-only: a named observation is refused;
* pilot, teacher and reserve phases refuse held-out table names; the
  comparator and Fable phases run only after the adapters are frozen (a
  freeze record file, hashed into every transcript) and are secondary,
  never in RQ1's test sequence;
* a refusal (stop_reason "refusal") or a served model other than the one
  requested ends the search as failed; it is never retried;
* the rng seed cannot reach the API (no seed or temperature on these
  models): it fixes only the oracle's draws, and is recorded.

run_search reserves the whole search's worst case before the first call
(budget.BudgetGuard.reserve), steps the env, releases what was not spent,
and writes the full transcript (requests, responses, parse results) as JSONL
with its sha256. Registered limits (A42.15): max_tokens 8,192 per call, the
LLM step rules (Preset.max_steps steps, idle_limit steps without a charge),
and a reply that stops at max_tokens or has no parsable answer is a
malformed answer (no proposal, nothing charged, an idle step), never a
failed search. Comparator searches take seeds in comparator_seeds' order, one
per policy block in turn.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from leaguetst.rl4.claude.budget import MAX_TOKENS, BudgetGuard, Phase, Reservation
from leaguetst.rl4.claude.client import ClaudeClient, token_bound
from leaguetst.rl4.interfaces import Observation, StepOutput
from leaguetst.rl4.llm.artifacts import sha256_file
from leaguetst.rl4.llm.prompt import PromptSpec, encode_config, parse_completion, render, value_text
from leaguetst.rl4.llm.screens import refuse_held_out
from leaguetst.rl4.objective import MAIN_V4

STEP_CAP = MAIN_V4.max_steps
IDLE_LIMIT = MAIN_V4.trainer.idle_limit


def comparator_seeds(n: int, seeds: int = 100, policies: int = 5) -> list[int]:
    """The first ``n`` of the order 0, 20, 40, 60, 80, 1, 21, ... over ``seeds`` search seeds in ``policies``
    contiguous blocks: one seed per policy block in turn (A42.15; Fable's five are comparator_seeds(5))."""
    block = seeds // policies
    order = [b * block + j for j in range(block) for b in range(policies)]
    if not 0 <= n <= len(order):
        raise ValueError(f"n must lie in 0..{len(order)}")
    return order[:n]


class SearchFailed(RuntimeError):
    """The search ends here and counts as failed (E4b's worst-case rule)."""


@dataclass
class ClaudeStepOutput(StepOutput):
    k: int = 0
    rejected: list[tuple[int, str]] = field(default_factory=list)
    error: str | None = None
    cost: float = 0.0
    served: str = ""


def search_input_bound(obs: Observation, k: int, spec: PromptSpec, max_lookups: int) -> int:
    """Input tokens of the longest prompt a search can reach: the first prompt plus a full history and summary."""
    prompt = render(obs, k, spec)
    longest = {f: [max(values, key=lambda v: len(value_text(v)))] for f, values in obs.fields.items()}
    line = len(encode_config({f: v[0] for f, v in longest.items()}, longest, "values").encode()) + 24
    summary = sum(len(value_text(v).encode()) + 40 for values in obs.fields.values() for v in values) + 200
    return token_bound(prompt.system, prompt.user) + max_lookups * line + summary


class ClaudePolicy:
    """A Claude model searching a table through the shared prompt; every call charged to a reservation."""

    def __init__(self, client: ClaudeClient, phase: Phase, prompt_spec: PromptSpec = PromptSpec(reasoning_tokens=0),
                 freeze_record: str | Path | None = None,
                 feasible: Callable[[Observation, dict[str, Any]], bool] | None = None):
        if client.model not in phase.models:
            raise ValueError(f"phase {phase.name} does not use {client.model}")
        if client.effort != phase.effort:
            raise ValueError(f"phase {phase.name} fixes effort {phase.effort}, not {client.effort}")
        self.freeze_sha256 = None
        if phase.needs_freeze:
            if freeze_record is None or not Path(freeze_record).is_file() or Path(freeze_record).stat().st_size == 0:
                raise ValueError(f"phase {phase.name} runs only after the adapters are frozen; give the freeze record")
            self.freeze_sha256 = sha256_file(freeze_record)
        self.client, self.phase, self.prompt_spec, self.feasible = client, phase, prompt_spec, feasible
        self.name = f"{client.model}:{phase.name}:{client.effort}"
        self.reservation: Reservation | None = None
        self.transcript: list[dict[str, Any]] = []

    def check(self, obs: Observation) -> None:
        if self.phase.anonymised_only and not obs.anonymised:
            raise ValueError(f"phase {self.phase.name} runs only on anonymised tables")
        if not self.phase.held_out_allowed:
            refuse_held_out([obs.table_id])

    def step(self, obs: Observation, k: int, rng_seed: int) -> ClaudeStepOutput:
        self.check(obs)
        if self.reservation is None:
            raise RuntimeError("a Claude search runs inside run_search, which reserves its worst case first")
        prompt = render(obs, k, self.prompt_spec)
        before = self.reservation.spent
        reply = self.client.complete(prompt.system, prompt.prefix, prompt.tail, self.reservation,
                                     table_id=obs.table_id, step=len(self.transcript), k=k, rng_seed=rng_seed)
        entry = {"step": len(self.transcript), "rng_seed": rng_seed, "k": k, "request": reply.request,
                 "response": reply.response, "served": reply.model, "stop_reason": reply.stop_reason,
                 "request_id": reply.request_id, "cost": self.reservation.spent - before}
        self.transcript.append(entry)
        if reply.refused:
            entry["failed"] = "refusal"
            raise SearchFailed("refusal")
        if reply.model != self.client.model:
            entry["failed"] = "served_model_mismatch"
            raise SearchFailed(f"served {reply.model}, requested {self.client.model}")
        if reply.stop_reason == "max_tokens":
            entry["parse"] = {"accepted": 0, "rejected": [], "error": "max_tokens"}
            return ClaudeStepOutput(proposals=[], text=reply.text, k=k, error="max_tokens", cost=entry["cost"],
                                    served=reply.model)
        feasible = (lambda c: self.feasible(obs, c)) if self.feasible else None
        parsed = parse_completion(reply.text, obs, k, self.prompt_spec, feasible)
        entry["parse"] = parsed.record()
        return ClaudeStepOutput(proposals=parsed.configs, text=reply.text, k=k, rejected=parsed.rejected,
                                error=parsed.error, cost=entry["cost"], served=reply.model)


def run_search(policy: ClaudePolicy, guard: BudgetGuard, env, search_id: str, k: int, max_steps: int = STEP_CAP,
               transcript_dir: str | Path = ".", rng_seed: int = 0, idle_limit: int = IDLE_LIMIT) -> dict[str, Any]:
    """One complete Claude search on a trainer.SearchEnv, inside one whole-search reservation; it ends with the env,
    at ``max_steps`` steps, or after ``idle_limit`` steps in a row that charged nothing."""
    if policy.client.max_tokens != MAX_TOKENS:
        raise ValueError(f"registered Claude calls use max_tokens {MAX_TOKENS}, not {policy.client.max_tokens}")
    first = env.observation()
    policy.check(first)
    lookups = math.ceil(first.budget_total - first.budget_used) + k
    bound = search_input_bound(first, k, policy.prompt_spec, lookups)
    reservation = guard.reserve(policy.phase.name, policy.client.model, max_steps, bound, policy.client.max_tokens,
                                search_id)
    policy.reservation, policy.transcript = reservation, []
    status, error, steps, idle = "complete", None, 0, 0
    try:
        while not env.done:
            if steps >= max_steps:
                status = "step_cap"
                break
            if idle >= idle_limit:
                status = "idle_limit"
                break
            obs = env.observation()
            want = max(1, min(k, math.ceil(obs.budget_total - obs.budget_used)))
            env.submit(policy.step(obs, want, rng_seed))
            steps += 1
            idle = 0 if env.observation().budget_used > obs.budget_used else idle + 1
    except SearchFailed as failure:
        status, error = "failed", str(failure)
    finally:
        reservation.release()
        policy.reservation = None
        folder = Path(transcript_dir)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{search_id}.jsonl"
        header = {"search_id": search_id, "policy": policy.name, "phase": policy.phase.name,
                  "model": policy.client.model, "effort": policy.client.effort, "table_id": first.table_id,
                  "rng_seed": rng_seed, "freeze_sha256": policy.freeze_sha256, "reservation": reservation.id,
                  "reserved": reservation.amount, "prompt_spec": asdict(policy.prompt_spec)}
        with open(path, "w", encoding="utf-8") as handle:
            for row in [header, *policy.transcript]:
                handle.write(json.dumps(row, sort_keys=True, default=str) + "\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"search_id": search_id, "status": status, "error": error, "steps": steps, "cost": reservation.spent,
            "reserved": reservation.amount, "transcript": str(path), "transcript_sha256": digest,
            "phase": policy.phase.name, "model": policy.client.model, "effort": policy.client.effort}
