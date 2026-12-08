"""The template digest script: deterministic, sensitive to the prompt, decoder and request, and matching its committed output."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import rl4_template_digests as digests  # noqa: E402


def test_digests_are_deterministic_and_cover_the_registered_templates(tmp_path):
    first = digests.main(["--out", str(tmp_path / "a.json")])
    second = digests.digests()
    assert first == second and json.loads((tmp_path / "a.json").read_text()) == first
    assert first["decode"]["answer_tokens"] == 192 and first["claude_max_tokens"] == 8192
    assert set(first["bases"]) == {"qwen3-8b", "qwen2.5-7b"} and len(first["claude_request"]) == 3
    assert {"named_empty", "named_history", "anonymised_empty", "anonymised_history"} == set(first["qwen_prompt"])


def test_digests_change_when_the_prompt_changes(monkeypatch):
    before = digests.digests()
    monkeypatch.setattr(digests, "REASONING", 64)
    assert digests.digests()["digest"] != before["digest"]


def test_the_committed_digest_file_is_current():
    committed = json.loads((REPO / "results" / "attempt4" / "template_digests.json").read_text())
    assert committed == digests.digests()
