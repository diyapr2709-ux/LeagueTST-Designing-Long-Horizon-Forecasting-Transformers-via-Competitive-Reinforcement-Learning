"""Prompt layout, the strict parser and the name screens of the attempt-4 LLM layer (no model needed)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from leaguetst.rl4.interfaces import Observation
from leaguetst.rl4.llm.prompt import (
    REASONING_CLOSE, REASONING_OPEN, PromptSpec, encode_config, parse_completion, render, target_text,
)
from leaguetst.rl4.llm.screens import HeldOutRefused, held_out_reason, prompt_hits, refuse_held_out
from leaguetst.rl4.llm.synthetic import make_table

FIELDS = {"patch": [8, 16, 32], "width": [64, 128], "act": ["gelu", "relu"], "norm": [True, False],
          "rate": [0.0001, 0.001]}


def config(patch=8, width=64, act="gelu", norm=True, rate=0.001):
    return {"patch": patch, "width": width, "act": act, "norm": norm, "rate": rate}


def obs(history=(), anonymised=False, used=None, fields=FIELDS):
    history = list(history)
    return Observation("table_a", fields, history, float(len(history) if used is None else used), 12.0, anonymised)


def test_interfaces_file_is_the_shared_copy():
    path = Path(__file__).resolve().parents[1] / "leaguetst" / "rl4" / "interfaces.py"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == "35c03cf7af2d31e46447977a51299cf194c500bd029287163f065fded74bdc7b"


def test_prefix_extends_step_to_step_and_tail_comes_last():
    h1 = [(config(), 0.41234, 1.0)]
    h2 = h1 + [(config(patch=16, width=128), 0.39, 1.0)]
    first, second = render(obs(h1), 4), render(obs(h2), 4)
    assert second.prefix.startswith(first.prefix)
    assert second.prefix[len(first.prefix):] == '[16,128,"gelu",true,0.001] 0.39\n'
    assert "Budget: 2 of 12 full training runs used, 10 left." in second.tail
    assert second.tail.rstrip().endswith("Propose 4 new configurations, the most promising first.")
    assert first.assistant_prefix == REASONING_OPEN
    assert "table_a" not in first.system + first.user
    empty = render(obs(), 1)
    assert "No configuration has been evaluated yet." in empty.tail
    assert render(obs(h1), 1).prefix.startswith(empty.prefix)


def test_history_line_is_compact_and_failed_runs_are_marked():
    line = encode_config(config(), FIELDS)
    assert line == '[8,64,"gelu",true,0.001]'
    assert len(line) < 40
    p = render(obs([(config(), float("nan"), 1.0)]), 2)
    assert '[8,64,"gelu",true,0.001] failed' in p.prefix
    assert "patch: 8 1 failed" in p.tail


def test_numpy_values_render_as_plain_json():
    fields = {"a": [np.int64(1), np.int64(2)], "b": [np.bool_(True), np.bool_(False)], "c": [np.float64(0.5)]}
    o = Observation("t", fields, [({"a": np.int64(2), "b": np.bool_(False), "c": np.float64(0.5)}, 1.0, 1.0)], 1.0,
                    4.0, False)
    assert "[2,false,0.5] 1" in render(o, 1).prefix


def test_anonymised_and_index_encodings():
    anon = render(obs(anonymised=True), 2)
    assert "codes; what they stand for is hidden" in anon.prefix
    idx = render(obs([(config(patch=32), 0.5, 1.0)]), 2, PromptSpec(encoding="index", reasoning_tokens=0))
    assert "patch: 0=8, 1=16, 2=32" in idx.prefix
    assert "[2,0,0,0,1] 0.5" in idx.prefix
    assert idx.assistant_prefix == ""
    parsed = parse_completion("[[1,1,1,1,0]]", obs([(config(patch=32), 0.5, 1.0)]), 2,
                              PromptSpec(encoding="index", reasoning_tokens=0))
    assert parsed.configs == [config(patch=16, width=128, act="relu", norm=False, rate=0.0001)]


def test_best_first_order_is_the_ablation():
    h = [(config(), 0.5, 1.0), (config(patch=16), 0.3, 1.0)]
    p = render(obs(h), 2, PromptSpec(order="best_first"))
    assert p.prefix.index("\n[16,64") < p.prefix.index("\n[8,64")
    assert "best first" in p.prefix


def test_parser_accepts_and_rejects_with_reasons():
    o = obs([(config(), 0.4, 1.0)])
    text = ("note</reasoning>\n" '[[32,64,"gelu",true,1e-4],[8,64,"gelu",true,0.001],[32,64,"gelu",true,0.0001],'
            '[16,128,"tanh",true,0.001],[16,128,"gelu",1,0.001],[16,128],[16,128,"relu",false,0.001]]')
    r = parse_completion(text, o, 7)
    assert r.error is None and r.reasoning == "note"
    assert r.configs == [config(patch=32, rate=0.0001), config(patch=16, width=128, act="relu", norm=False)]
    assert r.rejected == [(1, "already_evaluated"), (2, "duplicate_in_answer"), (3, "value_not_allowed:act"),
                          (4, "value_not_allowed:norm"), (5, "wrong_length")]
    over = parse_completion("x</reasoning>[[32,64,\"gelu\",true,0.001],[16,64,\"gelu\",true,0.001]]", o, 1)
    assert len(over.configs) == 1 and over.rejected == [(1, "beyond_k")]


def test_numeric_spelling_is_tolerated_but_types_are_not():
    o = obs()
    r = parse_completion('</reasoning>[[8.0,64,"gelu",true,0.0010]]', o, 1)
    assert r.configs == [config()] and isinstance(r.configs[0]["patch"], int)
    assert parse_completion('</reasoning>[["8",64,"gelu",true,0.001]]', o, 1).rejected == [
        (0, "value_not_allowed:patch")]


@pytest.mark.parametrize("text, error", [
    ('[[8,64,"gelu",true,0.001]]', "reasoning_not_closed"),
    ("note</reasoning>\n", "no_answer"),
    ("note</reasoning>\n[[8,64,", "malformed_json: Expecting value"),
    ('note</reasoning>\n[[16,64,"gelu",true,0.001]] done', "text_after_answer"),
    ('note</reasoning>\n{"a": 1}', "not_a_list"),
    ("note</reasoning>\n[]", "empty_list"),
    ('note</reasoning>\n[16,64,"gelu",true,0.001]', "not_a_list_of_configs"),
])
def test_parser_rejects_malformed_answers_whole(text, error):
    r = parse_completion(text, obs(), 4)
    assert r.error == error and r.configs == [] and not r.ok


def test_parser_tolerates_a_teacher_opening_tag_and_a_fence_and_checks_feasibility():
    r = parse_completion('<reasoning>try</reasoning>\n```json\n[[16,64,"gelu",true,0.001]]\n```', obs(), 2,
                         feasible=lambda c: c["patch"] != 16)
    assert r.reasoning == "try" and r.rejected == [(0, "infeasible")]
    plain = parse_completion('[[16,64,"gelu",true,0.001]]', obs(), 2, PromptSpec(reasoning_tokens=0))
    assert plain.ok


def test_target_text_is_action_only_and_round_trips():
    o = obs([(config(), 0.4, 1.0)])
    proposals = [config(patch=16), config(patch=32)]
    text = target_text(proposals, o, PromptSpec())
    assert text == REASONING_CLOSE + '\n[[16,64,"gelu",true,0.001],[32,64,"gelu",true,0.001]]'
    assert parse_completion(text, o, 2).configs == proposals


def test_render_refuses_denied_names_and_every_synthetic_prompt_is_clean():
    for name in ("ETTh1_ot", "ili", "PatchTST", "LeagueTST", "illness", "flu", "national_illness", "Qwen",
                 "results/ledger.jsonl"):
        with pytest.raises(ValueError):
            render(obs(fields={name: [1, 2], "b": [3, 4]}), 1)
    for seed in range(6):
        for anonymised in (False, True):
            table = make_table(seed, anonymised=anonymised)
            first = dict(zip(table.fields, [v[0] for v in table.fields.values()]))
            o = Observation(table.table_id, table.fields, [(first, 0.5, 1.0)], 1.0, 50.0, anonymised)
            p = render(o, 8)
            assert prompt_hits(p.system + p.user) == []


def test_prompt_hits_finds_names_but_not_ordinary_words():
    assert prompt_hits("tuning on ETTh1 and ILI with PatchTST") == ["ETTh1", "ILI", "PatchTST"]
    assert prompt_hits("utility flush filigree patch width illustration") == []
    assert prompt_hits("see data/trainval and docs/STATE.md") == ["data/", "trainval", "docs/"]


@pytest.mark.parametrize("table_id", ["ETTh1_T336", "ILI_T24", "ili", "etth2_copy", "national_illness_relabel",
                                      "fluview_regional", "ett_m1", "anon_ETTm1_x"])
def test_held_out_names_are_refused(table_id):
    assert held_out_reason(table_id) is not None
    with pytest.raises(HeldOutRefused):
        refuse_held_out(["lcbench_3945", table_id])


@pytest.mark.parametrize("table_id", ["lcbench_3945", "synthetic_12", "hpob_5971_utility", "nb201_cifar10", "tierA_x"])
def test_training_names_pass(table_id):
    assert held_out_reason(table_id) is None
