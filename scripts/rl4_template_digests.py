"""sha256 digests of the attempt-4 prompt and request templates, for the registration to cite (A42.4, A42.15).

Covered, all from the repository alone: the Qwen arms' prompt (system line, header and tail rendered by
leaguetst.rl4.llm.prompt for fixed fixture observations, named and anonymised, empty and with history), the
PromptSpec, the decoder (DecodeSpec.capped at the preset's 296-token cap with a 96-token reasoning span), the
registered bases' ids, revisions and chat arguments, and the Claude request body (ClaudeClient.request) per teacher
model at the registered effort and max_tokens. Not covered: Qwen's own chat template, which lives in the model's
tokenizer files; chat_template_digest() computes it where the pinned tokenizer is cached (the Zaratan Hugging Face
cache staged by scripts/rl4_launch/zaratan_stage.sh), never by downloading here.

    python scripts/rl4_template_digests.py --out results/attempt4/template_digests.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leaguetst.rl4.claude import budget  # noqa: E402
from leaguetst.rl4.claude.client import ClaudeClient  # noqa: E402
from leaguetst.rl4.interfaces import Observation  # noqa: E402
from leaguetst.rl4.llm import models  # noqa: E402
from leaguetst.rl4.llm.generate import DecodeSpec  # noqa: E402
from leaguetst.rl4.llm.prompt import PromptSpec, render  # noqa: E402
from leaguetst.rl4.objective import MAIN_V4  # noqa: E402

REASONING = 96


def sha(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def fixtures() -> dict[str, Observation]:
    """Fixed observations: a named and an anonymised table, each empty and after two lookups."""
    named = {"patch_len": [8, 16], "stride": ["full", "half"], "dropout": [0.0, 0.1], "instance_norm": [False, True]}
    codes = {f"x{i + 1}": [0, 1, 2] for i in range(4)}
    out = {}
    for label, fields, anonymised in (("named", named, False), ("anonymised", codes, True)):
        names = list(fields)
        first = {f: fields[f][0] for f in names}
        second = {f: fields[f][-1] for f in names}
        out[f"{label}_empty"] = Observation("tab000000000000", fields, [], 0.0, 50.0, anonymised)
        out[f"{label}_history"] = Observation("tab000000000000", fields, [(first, 0.4321, 30.0), (second, 0.3987, 18.0)],
                                              1.6, 50.0, anonymised)
    return out


def chat_template_digest(tokenizer) -> str:
    """sha256 of a cached tokenizer's chat template (Qwen's own template; run where the pinned files are cached)."""
    return sha(str(tokenizer.chat_template))


def digests() -> dict[str, Any]:
    spec = PromptSpec(reasoning_tokens=REASONING)
    decode = DecodeSpec.capped(MAIN_V4.trainer.max_new_tokens, REASONING, MAIN_V4.trainer.temperature)
    k = MAIN_V4.trainer.llm_proposals_per_step
    prompts = {}
    for name, obs in fixtures().items():
        p = render(obs, k, spec)
        prompts[name] = {"system": sha(p.system), "prefix": sha(p.prefix), "tail": sha(p.tail),
                         "assistant_prefix": sha(p.assistant_prefix), "all": sha([p.system, p.prefix, p.tail])}
    bases = {key: {"hf_id": models.get(key).hf_id, "revision": models.get(key).revision,
                   "chat_kwargs": dict(models.get(key).chat_kwargs)} for key in models.REGISTERED}
    teacher = budget.PHASES["teacher"]
    claude_spec = PromptSpec(reasoning_tokens=0)
    claude = {}
    for model in teacher.models:
        client = ClaudeClient(model, teacher.effort, budget.MAX_TOKENS)
        p = render(fixtures()["anonymised_history"], k, claude_spec)
        claude[model] = sha(client.request(p.system, p.prefix, p.tail))
    body = {"qwen_prompt": prompts, "prompt_spec": sha(asdict(spec)), "decode": asdict(decode),
            "decode_sha256": sha(asdict(decode)), "bases": bases, "bases_sha256": sha(bases),
            "claude_request": claude, "claude_effort": teacher.effort, "claude_max_tokens": budget.MAX_TOKENS,
            "not_covered": "Qwen's own chat template (tokenizer files); see chat_template_digest"}
    body["digest"] = sha(body)
    return body


def main(argv=None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=str(ROOT / "results" / "attempt4" / "template_digests.json"))
    args = p.parse_args(argv)
    body = digests()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n")
    print(body["digest"])
    return body


if __name__ == "__main__":
    main()
