"""SFT warm start: teacher rows, rejection selection, action-only targets, and a tiny CPU training run."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from leaguetst.rl4.interfaces import Observation, StepOutput, Trajectory  # noqa: E402
from leaguetst.rl4.llm import artifacts, models  # noqa: E402
from leaguetst.rl4.llm.policy import LLMPolicy, attach_adapter, prompt_token_ids  # noqa: E402
from leaguetst.rl4.llm.generate import DecodeSpec, Generator, HFBackend  # noqa: E402
from leaguetst.rl4.llm.prompt import PromptSpec  # noqa: E402
from leaguetst.rl4.llm.screens import HeldOutRefused  # noqa: E402
from leaguetst.rl4.llm import sft  # noqa: E402

FIELDS = {"a": [1, 2, 3], "b": ["x", "y"]}
SPEC = PromptSpec(reasoning_tokens=8)


def trajectory(table_id, terminal, steps=2):
    history, pairs = [], []
    configs = [{"a": a, "b": b} for a in FIELDS["a"] for b in FIELDS["b"]]
    for s in range(steps):
        obs = Observation(table_id, FIELDS, list(history), float(len(history)), 6.0, True)
        out = StepOutput(proposals=[configs[2 * s], configs[2 * s + 1]], text="teacher says ETTh1 is easy")
        pairs.append((obs, out))
        history += [(c, 0.5 - 0.01 * s, 1.0) for c in out.proposals]
    return Trajectory(table_id, pairs, terminal, [0.0] * steps, float(len(history)))


def rows_for(tables=("tab_a", "tab_b"), episodes=4):
    rows = []
    for t in tables:
        for e in range(episodes):
            rows += sft.episode_rows(trajectory(t, 0.1 * e), "claude-sonnet-5-5", f"e{e}")
    return rows


def test_rows_round_trip_and_select_the_best_half_per_table(tmp_path):
    rows = rows_for()
    sft.write_rows(tmp_path / "rows.jsonl", rows)
    loaded = sft.load_rows(tmp_path / "rows.jsonl")
    assert loaded == json.loads(json.dumps(rows)) and len(loaded) == 16
    obs = sft.observation_from_dict(loaded[1]["observation"])
    assert obs.history[0][0] == {"a": 1, "b": "x"} and obs.anonymised and obs.budget_total == 6.0
    kept = sft.select_episodes(loaded, 0.5)
    assert {(r["table_id"], r["episode_id"]) for r in kept} == {(t, e) for t in ("tab_a", "tab_b") for e in ("e3", "e2")}
    with pytest.raises(ValueError):
        sft.select_episodes(loaded, 0.0)


def test_targets_are_actions_only_in_the_policys_prompt():
    tok = models.tiny_tokenizer()
    rows = rows_for(tables=("tab_a",), episodes=1)
    examples, dropped = sft.build_examples(rows, tok, SPEC, {"enable_thinking": False})
    assert dropped == {"no_proposals": 0, "rejected_by_parser": 0} and len(examples) == 2
    end = tok.convert_tokens_to_ids("<|im_end|>")
    first = examples[0]
    assert first.target[-1] == end
    assert tok.decode(first.target[:-1]) == '</reasoning>\n[[1,"x"],[1,"y"]]'
    assert "ETTh1" not in tok.decode(first.target)
    obs = sft.observation_from_dict(rows[0]["observation"])
    assert first.prompt == prompt_token_ids(tok, obs, 2, SPEC, {"enable_thinking": False})


def test_invalid_rows_are_dropped_and_held_out_rows_refused():
    tok = models.tiny_tokenizer()
    rows = rows_for(tables=("tab_a",), episodes=1)
    rows[1]["proposals"] = [rows[1]["observation"]["history"][0][0]]
    rows.append({**rows[0], "proposals": []})
    examples, dropped = sft.build_examples(rows, tok, SPEC)
    assert len(examples) == 1 and dropped == {"no_proposals": 1, "rejected_by_parser": 1}
    with pytest.raises(HeldOutRefused):
        sft.build_examples(rows_for(tables=("ILI_T24",), episodes=1), tok, SPEC)


def test_sft_lowers_the_loss_and_saves_a_verified_student(tmp_path):
    tok, base = models.tiny()
    model = attach_adapter(base, models.get("tiny"), "policy", r=4, alpha=8)
    examples, _ = sft.build_examples(rows_for(episodes=2), tok, SPEC, {"enable_thinking": False})
    cfg = sft.SFTConfig(student=3, epochs=6, lr=5e-3, batch_size=8, micro_batch=4)
    record = sft.train_sft(model, tok, examples, cfg, tmp_path / "attempt4", models.get("tiny"), SPEC)
    out = tmp_path / "attempt4" / "sft" / "s3"
    assert artifacts.verify_checkpoint(out)
    assert record["last_loss"] < record["first_loss"]
    assert record["config"]["targets"] == "actions_only" and record["config"]["examples"] == len(examples)
    assert record["student"] == 3 and (out / "sft_log.jsonl").exists()

    tok2, base2 = models.tiny()
    student = attach_adapter(base2, models.get("tiny"), "policy", out / "adapter", trainable=True)
    policy = LLMPolicy("s3", Generator(HFBackend(tok2, student), DecodeSpec(reasoning_tokens=8, answer_tokens=12)),
                       SPEC, {"enable_thinking": False}, "policy")
    assert policy.step(sft.observation_from_dict(rows_for(episodes=1)[0]["observation"]), 2, 0).token_ids
