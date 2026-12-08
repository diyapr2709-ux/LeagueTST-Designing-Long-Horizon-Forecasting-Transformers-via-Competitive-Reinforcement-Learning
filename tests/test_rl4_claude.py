"""Claude spend guard, API client and teacher runner, with fake SDK clients only (no API call, no SDK needed)."""

from __future__ import annotations

import hashlib
import itertools
import json
import sys
import threading
import types

import pytest

from leaguetst.rl4.claude import budget
from leaguetst.rl4.claude.budget import FABLE, HAIKU, OPUS, SONNET, BudgetExceeded, BudgetGuard
from leaguetst.rl4.claude.client import ClaudeClient, load_api_key, token_bound
from leaguetst.rl4.claude.teacher import ClaudePolicy, run_search
from leaguetst.rl4.interfaces import Observation
from leaguetst.rl4.llm.prompt import PromptSpec, config_key, encode_answer
from leaguetst.rl4.llm.screens import HeldOutRefused, prompt_hits
from leaguetst.rl4.llm.synthetic import SyntheticEnv, make_table

KEY = "sk-ant-test-0123456789abcdef"


def usage(fresh=0, write=0, read=0, out=0, write_1h=0):
    return {"input_tokens": fresh, "cache_creation_input_tokens": write, "cache_read_input_tokens": read,
            "output_tokens": out, "cache_creation": {"ephemeral_1h_input_tokens": write_1h}}


def test_prices_follow_the_table():
    m = 1_000_000
    assert budget.call_cost(HAIKU, usage(fresh=50_000, out=m)) == pytest.approx(0.005 + 0.50)
    assert budget.call_cost(HAIKU, usage(read=100_000)) == pytest.approx(0.0005)
    assert budget.call_cost(SONNET, usage(fresh=m, write=m, read=m, out=m)) == pytest.approx(2 + 2.5 + 0.10 + 10)
    assert budget.call_cost(OPUS, usage(read=m, out=m)) == pytest.approx(0.20 + 20)
    assert budget.call_cost(FABLE, usage(fresh=m, read=m, out=m)) == pytest.approx(8 + 0.20 + 40)
    assert budget.call_cost(SONNET, usage(write=m, write_1h=m)) == pytest.approx(4.0)


def test_haiku_long_prompt_tier():
    assert budget.call_cost(HAIKU, usage(fresh=100_000, out=1000)) == pytest.approx((100_000 * 0.10 + 1000 * 0.5) / 1e6)
    assert budget.call_cost(HAIKU, usage(fresh=60_000, read=50_000, out=1000)) == pytest.approx(
        (60_000 * 0.50 + 50_000 * 0.025 + 1000 * 2.50) / 1e6)
    assert budget.worst_case_call(HAIKU, 150_000, 1000) == pytest.approx((1.25 * 150_000 * 0.5 + 1000 * 2.5) / 1e6)


def test_unknown_models_bill_at_the_dearest_rate_and_cannot_be_requested():
    m = 1_000_000
    assert budget.call_cost("claude-new-9", usage(fresh=m, out=m, read=m)) == pytest.approx(8 + 40 + 0.20)
    assert budget.call_cost("claude-new-9", usage(fresh=m)) >= budget.call_cost(FABLE, usage(fresh=m))
    with pytest.raises(BudgetExceeded):
        budget.worst_case_call("claude-new-9", 10, 10)
    assert budget.worst_case_call(OPUS, 1000, 500) == pytest.approx((1.25 * 1000 * 4 + 500 * 20) / 1e6)


def test_phase_caps_are_the_owners_split_and_never_sum_past_200(tmp_path):
    caps = {name: p.cap for name, p in budget.PHASES.items()}
    assert caps == {"pilot": 35, "teacher": 90, "comparator": 45, "fable": 45, "reserve": 25}
    assert sum(p.cap for p in budget.PHASES.values() if p.funded_from is None) == 195
    assert budget.PHASES["fable"].funded_from == "teacher" and FABLE not in budget.PHASES["teacher"].models
    assert all(budget.PHASES[n].anonymised_only for n in budget.PHASES)
    guard = BudgetGuard(tmp_path / "spend.jsonl")
    assert guard.cap_plan() == {"pilot": 35, "teacher": 90, "comparator": 45, "fable": 0.0, "reserve": 25}
    for spent in (0.0, 12.5, 44.0, 90.0):
        rows = [{"kind": "call", "phase": "teacher", "reservation": "r", "cost": spent},
                {"kind": "close_phase", "phase": "teacher"}]
        plan = guard.cap_plan(rows)
        assert plan["teacher"] == pytest.approx(spent) and plan["fable"] == pytest.approx(min(45, 90 - spent))
        assert sum(plan.values()) <= 200


def test_a_guard_can_lower_caps_never_raise_them(tmp_path):
    with pytest.raises(ValueError):
        BudgetGuard(tmp_path / "s.jsonl", cap=250)
    raised = dict(budget.PHASES, pilot=budget.Phase("pilot", 60.0, "medium", 4000, (HAIKU,)))
    with pytest.raises(ValueError):
        BudgetGuard(tmp_path / "s.jsonl", phases=raised)


def test_reservations_hold_the_worst_case_and_release_the_rest(tmp_path):
    guard = BudgetGuard(tmp_path / "spend.jsonl")
    worst = budget.worst_case_call(SONNET, 10_000, 4000)
    r = guard.reserve("pilot", SONNET, 20, 10_000, 4000, "s1")
    assert r.amount == pytest.approx(20 * worst) and guard.committed() == pytest.approx(20 * worst)
    response = types.SimpleNamespace(model=SONNET, usage=usage(fresh=1000, out=300), stop_reason="end_turn",
                                     _request_id="req_9")
    assert r.call(lambda: response, 10_000, 4000, step=0) is response
    cost = budget.call_cost(SONNET, usage(fresh=1000, out=300))
    assert guard.committed("pilot") == pytest.approx(20 * worst)
    r.release()
    assert guard.committed() == pytest.approx(cost)
    row = [x for x in guard.rows() if x["kind"] == "call"][0]
    assert row["served"] == SONNET and row["request_id"] == "req_9" and row["effort"] == "medium"
    assert row["phase"] == "pilot" and row["step"] == 0
    with pytest.raises(BudgetExceeded):
        r.call(lambda: response, 10, 10)


def test_reservations_refuse_past_phase_and_total_caps_and_wrong_models(tmp_path):
    guard = BudgetGuard(tmp_path / "spend.jsonl")
    calls = int(35 / budget.worst_case_call(OPUS, 10_000, 4000))
    guard.reserve("pilot", OPUS, calls, 10_000, 4000, "a")
    with pytest.raises(BudgetExceeded, match="phase pilot"):
        guard.reserve("pilot", OPUS, 1, 10_000, 4000, "b")
    with pytest.raises(BudgetExceeded):
        guard.reserve("teacher", FABLE, 1, 100, 100, "c")
    with pytest.raises(BudgetExceeded):
        guard.reserve("fable", FABLE, 1, 100, 100, "d")
    low = BudgetGuard(tmp_path / "low.jsonl", cap=1.0)
    with pytest.raises(BudgetExceeded, match="the cap"):
        low.reserve("teacher", OPUS, 100, 10_000, 4000, "e")


def test_fable_opens_only_on_unspent_teacher_money(tmp_path):
    guard = BudgetGuard(tmp_path / "spend.jsonl")
    r = guard.reserve("teacher", SONNET, 1, 1000, 1000, "t")
    with pytest.raises(BudgetExceeded, match="open reservations"):
        guard.close_phase("teacher")
    r.call(lambda: types.SimpleNamespace(model=SONNET, usage=usage(fresh=1000, out=1000)), 1000, 1000)
    r.release()
    guard.close_phase("teacher")
    with pytest.raises(BudgetExceeded, match="closed"):
        guard.reserve("teacher", SONNET, 1, 10, 10, "t2")
    spent = guard.committed("teacher")
    assert guard.phase_cap("fable") == pytest.approx(min(45, 90 - spent))
    f = guard.reserve("fable", FABLE, 5, 1000, 1000, "f")
    assert f.amount < 45 and sum(guard.cap_plan().values()) <= 200


def test_the_reserve_backs_an_existing_phase_only(tmp_path):
    guard = BudgetGuard(tmp_path / "spend.jsonl")
    with pytest.raises(BudgetExceeded):
        guard.reserve("reserve", HAIKU, 1, 10, 10, "x")
    with pytest.raises(BudgetExceeded, match="new arm"):
        guard.reserve("reserve", HAIKU, 1, 10, 10, "x", covers="comparator")
    guard.reserve("comparator", HAIKU, 1, 10, 10, "c").release()
    guard.reserve("reserve", HAIKU, 1, 10, 10, "x", covers="comparator").release()


def test_calls_must_fit_their_reservation(tmp_path):
    guard = BudgetGuard(tmp_path / "spend.jsonl")
    r = guard.reserve("pilot", HAIKU, 2, 1000, 1000, "s")
    with pytest.raises(BudgetExceeded):
        r.call(lambda: None, 50_000, 1000)
    ok =types.SimpleNamespace(model=HAIKU, usage=usage(fresh=10, out=10))
    r.call(lambda: ok, 1000, 1000)
    r.call(lambda: ok, 1000, 1000)
    with pytest.raises(BudgetExceeded):
        r.call(lambda: ok, 1000, 1000)


class StatusError(Exception):
    def __init__(self, status_code):
        super().__init__(f"status {status_code}")
        self.status_code = status_code


def test_failed_calls_keep_their_worst_case_unless_refused_before_work(tmp_path):
    guard = BudgetGuard(tmp_path / "spend.jsonl")
    r = guard.reserve("pilot", SONNET, 3, 1000, 1000, "s")
    worst = budget.worst_case_call(SONNET, 1000, 1000)
    for error in (StatusError(429), StatusError(500), TimeoutError("read timed out")):
        with pytest.raises(type(error)):
            r.call(lambda e=error: (_ for _ in ()).throw(e), 1000, 1000)
    r.release()
    costs = [row["cost"] for row in guard.rows() if row["kind"] == "call"]
    assert costs == [0.0, pytest.approx(worst), pytest.approx(worst)]
    assert guard.committed() == pytest.approx(2 * worst)


def test_parallel_reservations_cannot_overspend(tmp_path):
    guard = BudgetGuard(tmp_path / "spend.jsonl", cap=1.0)
    per = budget.worst_case_call(SONNET, 10_000, 4000)
    calls = max(1, int(0.3 / per))
    results = []

    def job(i):
        try:
            BudgetGuard(tmp_path / "spend.jsonl", cap=1.0).reserve("pilot", SONNET, calls, 10_000, 4000, f"s{i}")
            results.append(True)
        except BudgetExceeded:
            results.append(False)

    threads = [threading.Thread(target=job, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert guard.committed() <= 1.0 + 1e-9 and results.count(True) == int(1.0 // (calls * per))


def test_key_file_parsing(tmp_path):
    path = tmp_path / "anthropic.env"
    path.write_text(f'# key\nexport ANTHROPIC_API_KEY="{KEY}"\n')
    assert load_api_key(path) == KEY
    path.write_text("OTHER=1\n")
    with pytest.raises(KeyError) as info:
        load_api_key(path)
    assert "OTHER" not in str(info.value)


def all_keys(value):
    if isinstance(value, dict):
        for k, v in value.items():
            yield k
            yield from all_keys(v)
    elif isinstance(value, list):
        for v in value:
            yield from all_keys(v)


def test_request_shape_has_no_sampling_parameters():
    body = ClaudeClient(OPUS, "high", 4000).request("sys", "prefix", "tail")
    keys = set(all_keys(body))
    assert not keys & {"temperature", "top_p", "top_k", "budget_tokens", "fallbacks", "betas"}
    assert body["thinking"] == {"type": "adaptive"} and body["output_config"] == {"effort": "high"}
    content = body["messages"][0]["content"]
    assert content[0]["cache_control"] == {"type": "ephemeral"} and "cache_control" not in content[1]
    with pytest.raises(ValueError):
        ClaudeClient("claude-3-opus", "high", 10)
    with pytest.raises(ValueError):
        ClaudeClient(OPUS, "extreme", 10)


def test_default_client_uses_the_sdk_without_retries(tmp_path, monkeypatch):
    seen = {}
    fake = types.ModuleType("anthropic")

    class Anthropic:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    fake.Anthropic = Anthropic
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    key_file = tmp_path / "anthropic.env"
    key_file.write_text(f"ANTHROPIC_API_KEY={KEY}\n")
    ClaudeClient(SONNET, "medium", 100, key_file=key_file)._sdk()
    assert seen["api_key"] == KEY and seen["max_retries"] == 0


class FakeSDK:
    """messages.create answers with the first two unseen configs of the env's table, or a scripted reply."""

    def __init__(self, env, keys, served=None, stop_reason="end_turn"):
        self.env, self.keys, self.served, self.stop_reason, self.bodies = env, keys, served, stop_reason, []
        self.messages = self

    def __call__(self, key):
        self.keys.append(key)
        return self

    def create(self, **body):
        self.bodies.append(body)
        names = list(self.env.table.fields)
        seen = {config_key(c, names) for c, _, _ in self.env.history}
        fresh = [dict(zip(names, combo)) for combo in itertools.product(*self.env.table.fields.values())
                 if config_key(dict(zip(names, combo)), names) not in seen][:2]
        text = encode_answer(fresh, self.env.table.fields)
        return types.SimpleNamespace(
            content=[types.SimpleNamespace(type="thinking", thinking=""), types.SimpleNamespace(type="text", text=text)],
            stop_reason=self.stop_reason, model=self.served or body["model"], _request_id=f"req_{len(self.bodies)}",
            usage=types.SimpleNamespace(input_tokens=900, cache_creation_input_tokens=0, cache_read_input_tokens=0,
                                        output_tokens=150))


def setup(tmp_path, phase="teacher", model=SONNET, served=None, stop_reason="end_turn", anonymised=True):
    key_file = tmp_path / "anthropic.env"
    key_file.write_text(f"ANTHROPIC_API_KEY={KEY}\n")
    env = SyntheticEnv(make_table(5, anonymised=anonymised, n_fields=3), budget=4, search_seed=1)
    keys = []
    sdk = FakeSDK(env, keys, served, stop_reason)
    spec = budget.PHASES[phase]
    client = ClaudeClient(model, spec.effort, spec.max_tokens, key_file=key_file, sdk_factory=sdk)
    return env, sdk, keys, client, BudgetGuard(tmp_path / "spend.jsonl")


def test_a_teacher_search_is_reserved_whole_transcribed_and_released(tmp_path):
    env, sdk, keys, client, guard = setup(tmp_path)
    policy = ClaudePolicy(client, budget.PHASES["teacher"])
    result = run_search(policy, guard, env, "t1_s0", k=2, max_steps=6, transcript_dir=tmp_path / "tx", rng_seed=3)
    assert result["status"] == "complete" and result["steps"] == 2 and env.used == 4
    rows = guard.rows()
    assert [r["kind"] for r in rows][:2] == ["reserve", "call_start"]
    assert rows[-1]["kind"] == "release" and guard.committed() == pytest.approx(result["cost"])
    assert result["reserved"] >= result["cost"] > 0
    lines = (tmp_path / "tx" / "t1_s0.jsonl").read_text().splitlines()
    assert hashlib.sha256((tmp_path / "tx" / "t1_s0.jsonl").read_bytes()).hexdigest() == result["transcript_sha256"]
    header, entries = json.loads(lines[0]), [json.loads(x) for x in lines[1:]]
    assert header["effort"] == "medium" and header["phase"] == "teacher" and header["rng_seed"] == 3
    assert all(e["served"] == SONNET and e["parse"]["accepted"] == 2 for e in entries)
    assert keys == [KEY, KEY]
    everything = (tmp_path / "spend.jsonl").read_text() + "\n".join(lines) + repr(client) + repr(policy.__dict__)
    assert KEY not in everything
    for body in sdk.bodies:
        text = body["system"] + "".join(block["text"] for block in body["messages"][0]["content"])
        assert prompt_hits(text) == []


def test_a_refusal_fails_the_search_without_a_retry(tmp_path):
    env, sdk, _, client, guard = setup(tmp_path, stop_reason="refusal")
    result = run_search(ClaudePolicy(client, budget.PHASES["teacher"]), guard, env, "r1", 2, 6, tmp_path / "tx")
    assert result["status"] == "failed" and result["error"] == "refusal" and len(sdk.bodies) == 1
    assert guard.rows()[-1]["kind"] == "release"
    entry = json.loads((tmp_path / "tx" / "r1.jsonl").read_text().splitlines()[1])
    assert entry["failed"] == "refusal"


def test_a_served_model_mismatch_fails_the_search(tmp_path):
    env, sdk, _, client, guard = setup(tmp_path, served="claude-sonnet-5")
    result = run_search(ClaudePolicy(client, budget.PHASES["teacher"]), guard, env, "m1", 2, 6, tmp_path / "tx")
    assert result["status"] == "failed" and "claude-sonnet-5" in result["error"] and len(sdk.bodies) == 1
    call = [r for r in guard.rows() if r["kind"] == "call"][0]
    assert call["served"] == "claude-sonnet-5" and call["cost"] == pytest.approx(
        budget.call_cost("claude-sonnet-5", {"input_tokens": 900, "output_tokens": 150}))


def test_phase_controls_of_the_claude_policy(tmp_path):
    env, _, _, client, guard = setup(tmp_path, anonymised=False)
    policy = ClaudePolicy(client, budget.PHASES["teacher"])
    with pytest.raises(ValueError, match="anonymised"):
        run_search(policy, guard, env, "n1", 2, 6, tmp_path / "tx")
    assert guard.rows() == []
    with pytest.raises(RuntimeError):
        ClaudePolicy(client, budget.PHASES["teacher"]).step(
            Observation("tab", {"x1": ["v0", "v1"]}, [], 0.0, 4.0, True), 1, 0)
    with pytest.raises(HeldOutRefused):
        policy.check(Observation("ETTh1_T336", {"x1": ["v0", "v1"]}, [], 0.0, 4.0, True))
    with pytest.raises(ValueError, match="frozen"):
        ClaudePolicy(client, budget.PHASES["comparator"])
    freeze = tmp_path / "freeze.json"
    freeze.write_text('{"adapters": ["abc"]}')
    comparator = ClaudePolicy(client, budget.PHASES["comparator"], freeze_record=freeze)
    comparator.check(Observation("ETTh1_T336_anon", {"x1": ["v0", "v1"]}, [], 0.0, 4.0, True))
    assert comparator.freeze_sha256 == hashlib.sha256(freeze.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        ClaudePolicy(ClaudeClient(FABLE, "medium", 4000), budget.PHASES["teacher"])
    with pytest.raises(ValueError, match="effort"):
        ClaudePolicy(ClaudeClient(SONNET, "high", 4000), budget.PHASES["teacher"])


def test_search_input_bound_covers_the_last_prompt(tmp_path):
    from leaguetst.rl4.claude.teacher import search_input_bound
    from leaguetst.rl4.llm.prompt import render

    env, *_ = setup(tmp_path)
    first = env.observation()
    bound = search_input_bound(first, 2, PromptSpec(reasoning_tokens=0), 6)
    names = list(env.table.fields)
    combos = [dict(zip(names, c)) for c in itertools.product(*env.table.fields.values())][:6]
    full = Observation(first.table_id, first.fields, [(c, 0.123456789, 1.0) for c in combos], 6.0, 6.0, True)
    last = render(full, 2, PromptSpec(reasoning_tokens=0))
    assert token_bound(last.system, last.user) <= bound


def test_registered_request_limits_max_tokens_step_cap_and_idle(tmp_path):
    import inspect

    from leaguetst.rl4.claude.teacher import IDLE_LIMIT, STEP_CAP
    from leaguetst.rl4.objective import MAIN_V4

    assert budget.MAX_TOKENS == 8192 and all(p.max_tokens == 8192 for p in budget.PHASES.values())
    params = inspect.signature(run_search).parameters
    assert params["max_steps"].default == STEP_CAP == MAIN_V4.max_steps == 58
    assert params["idle_limit"].default == IDLE_LIMIT == MAIN_V4.trainer.idle_limit == 8
    env, sdk, _, client, guard = setup(tmp_path)
    small = ClaudeClient(SONNET, "medium", 4000, key_file=tmp_path / "anthropic.env", sdk_factory=sdk)
    with pytest.raises(ValueError, match="8192"):
        run_search(ClaudePolicy(small, budget.PHASES["teacher"]), guard, env, "x", 2, transcript_dir=tmp_path / "tx")
    assert guard.rows() == [] and sdk.bodies == []
    assert all(body["max_tokens"] == 8192 for body in sdk.bodies)


def test_a_reply_at_max_tokens_is_a_malformed_answer_and_counts_toward_the_idle_limit(tmp_path):
    env, sdk, keys, client, guard = setup(tmp_path)
    env = SyntheticEnv(make_table(5, anonymised=True, n_fields=3), budget=4, search_seed=1, max_wasted=100)
    sdk.env, sdk.stop_reason = env, "max_tokens"
    result = run_search(ClaudePolicy(client, budget.PHASES["teacher"]), guard, env, "mt", 2,
                        transcript_dir=tmp_path / "tx")
    assert result["status"] == "idle_limit" and result["steps"] == 8 and result["error"] is None
    assert env.used == 0 and len(sdk.bodies) == 8 and all(b["max_tokens"] == 8192 for b in sdk.bodies)
    entries = [json.loads(x) for x in (tmp_path / "tx" / "mt.jsonl").read_text().splitlines()[1:]]
    assert all(e["parse"] == {"accepted": 0, "rejected": [], "error": "max_tokens"} for e in entries)
    env2 = SyntheticEnv(make_table(6, anonymised=True, n_fields=3), budget=40, search_seed=1, max_wasted=100)
    sdk.env, sdk.stop_reason = env2, "end_turn"
    capped = run_search(ClaudePolicy(client, budget.PHASES["teacher"]), guard, env2, "cap", 1, max_steps=3,
                        transcript_dir=tmp_path / "tx")
    assert capped["status"] == "step_cap" and capped["steps"] == 3


def test_comparator_seeds_take_one_seed_per_policy_block_in_turn():
    from leaguetst.rl4.claude.teacher import comparator_seeds

    assert comparator_seeds(10) == [0, 20, 40, 60, 80, 1, 21, 41, 61, 81]
    assert comparator_seeds(5) == [0, 20, 40, 60, 80]
    assert sorted(comparator_seeds(100)) == list(range(100))
    with pytest.raises(ValueError):
        comparator_seeds(101)


def test_created_at_is_recorded_from_the_models_api_and_bars_late_models(tmp_path):
    from datetime import datetime, timezone

    from leaguetst.rl4.claude.client import record_created_at

    created = {SONNET: datetime(2026, 9, 30, tzinfo=timezone.utc), OPUS: datetime(2026, 11, 2, tzinfo=timezone.utc)}
    calls = []

    def factory(key):
        def retrieve(model):
            calls.append(model)
            return types.SimpleNamespace(created_at=created[model])
        return types.SimpleNamespace(models=types.SimpleNamespace(retrieve=retrieve))

    key_file = tmp_path / "anthropic.env"
    key_file.write_text(f"ANTHROPIC_API_KEY={KEY}\n")
    clients = [ClaudeClient(m, "medium", budget.MAX_TOKENS, key_file=key_file, sdk_factory=factory) for m in created]
    record = record_created_at(clients, tmp_path / "dates.json", "2026-10-29")
    assert calls == [SONNET, OPUS]
    assert record["models"][SONNET]["teacher_allowed"] and not record["models"][OPUS]["teacher_allowed"]
    assert hashlib.sha256((tmp_path / "dates.json").read_bytes()).hexdigest() == record["sha256"]
    assert KEY not in (tmp_path / "dates.json").read_text()
