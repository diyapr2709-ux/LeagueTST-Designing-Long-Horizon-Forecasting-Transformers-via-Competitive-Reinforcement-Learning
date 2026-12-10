"""End to end on the CPU: developer B's GRPO trainer driving developer A's Core on Tier B surrogate tables, with the
tiny randomly initialised Qwen3 (built in memory, no download) and each arm's registered update rule.

Two updates per arm (plain, league, uniform-rival league, shuffled rewards) at smoke sizes: groups of 4 searches,
budgets of 2 and 4 full runs, 3 tables per update (one antithetic pair and one single), a snapshot every update; every other preset value is the
registered one (8 proposals per LLM step, 1 per classical rival, the registered batch filter in the core). Checks: finite losses and gradient norms, sampled and recomputed log-probabilities within the
trainer's mismatch stop, the core's step-credit ratio within max_step_ratio, and checkpoints carrying the commit,
the adapter's sha256, the config and the venue. Also the teacher path: core.teacher_episode to sft.episode_rows
(through JSON) to sft.build_examples with nothing dropped.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from leaguetst.rl4 import objective  # noqa: E402
from leaguetst.rl4.baselines import CategoricalTPE  # noqa: E402
from leaguetst.rl4.core import Core, make_core  # noqa: E402
from leaguetst.rl4.llm import artifacts, models, sft  # noqa: E402
from leaguetst.rl4.llm.generate import DecodeSpec, Generator, HFBackend  # noqa: E402
from leaguetst.rl4.llm.policy import LLMPolicy, attach_adapter  # noqa: E402
from leaguetst.rl4.llm.prompt import PromptSpec  # noqa: E402
from leaguetst.rl4.llm.trainer import GRPOTrainer, TrainConfig  # noqa: E402

SPACE = {"a": [0, 1, 2, 3], "b": [0, 1, 2], "c": [0, 1, 2], "d": [0, 1]}
PRIOR = {"seeds": (1, 2), "epochs": (10, 30)}


def small(preset: objective.Preset) -> objective.Preset:
    """The arm's preset at smoke sizes; the update rule and the reward's transform, filter and credit unchanged."""
    league = replace(preset.league, checkpoint_every=1) if preset.league is not None else None
    return replace(preset, reward=replace(preset.reward, group_size=4, pick_budgets=(2.0, 4.0)),
                   trainer=replace(preset.trainer, updates=2, tables_per_update=2, oversample_tables=1),
                   league=league)


class FallbackPolicy(LLMPolicy):
    """The LLM policy, except that a step whose completion parses to nothing proposes k feasible, unevaluated
    configs chosen by a hash of the completion's tokens. A random model almost never writes a valid answer, so
    without this every group would be flat and no update would run; the completions, their log-probabilities and
    everything the trainer computes from them stay the model's own."""

    def finish_step(self, obs, k, prompt_ids, completion):
        out = super().finish_step(obs, k, prompt_ids, completion)
        if not out.proposals:
            seen = {repr(sorted(c.items())) for c, _, _ in obs.history}
            options = [c for c in obs.configs if repr(sorted(c.items())) not in seen]
            if options:
                digest = hashlib.sha256(repr(out.token_ids).encode()).digest()
                rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
                picks = rng.choice(len(options), size=min(k, len(options)), replace=False)
                out.proposals = [dict(options[int(i)]) for i in picks]
        return out


def make_trainer(tmp_path, arm: str, updates: int = 2) -> tuple[GRPOTrainer, Core, objective.Preset]:
    preset = small(getattr(objective, artifacts.ARM_PRESETS[arm]))
    preset = replace(preset, trainer=replace(preset.trainer, updates=updates))
    core = make_core(preset, validation=2, space=SPACE, prior=PRIOR, seed=3)
    tok, base = models.tiny()
    model = attach_adapter(base, models.get("tiny"), "policy", r=4, alpha=8)
    generator = Generator(HFBackend(tok, model), DecodeSpec(reasoning_tokens=6, answer_tokens=16),
                          tmp_path / "speed.jsonl")
    policy = FallbackPolicy("tiny", generator, PromptSpec(reasoning_tokens=6), {"enable_thinking": False}, "policy",
                            core.feasible)
    cfg = TrainConfig.from_preset(preset, arm, smoke=True, min_tables=2, eval_every=1, eval_searches=2,
                                  checkpoint_every=1, micro_batch=8)
    trainer = GRPOTrainer(model, tok, policy, core, cfg, tmp_path / "attempt4", models.get("tiny"), algo=preset.algo)
    return trainer, core, preset


def run_arm(tmp_path, arm: str) -> tuple[GRPOTrainer, Core, dict, objective.Preset]:
    trainer, core, preset = make_trainer(tmp_path, arm)
    return trainer, core, trainer.run(), preset


TIMING = ("seconds_rollout", "seconds_train", "seconds_update", "decode_tokens_per_s", "seconds", "peak_gb")


def stable(path):
    return [{k: v for k, v in r.items() if k not in TIMING} for r in rows(path)]


@pytest.mark.parametrize("arm", ["grpo_v3", "league_v3"])
def test_a_resumed_run_equals_an_uninterrupted_one(tmp_path, arm):
    whole, _, _ = make_trainer(tmp_path / "whole", arm, updates=3)
    whole.run()
    cut, _, _ = make_trainer(tmp_path / "cut", arm, updates=3)
    real_update = cut.update

    def interrupted(update):
        if update == 2:
            raise RuntimeError("node failure")
        return real_update(update)

    cut.update = interrupted
    with pytest.raises(RuntimeError, match="node failure"):
        cut.run()
    assert not (cut.out / "FAILED.json").exists() and not (cut.out / "DONE.json").exists()
    again, _, _ = make_trainer(tmp_path / "cut", arm, updates=3)
    summary = again.run(resume=True)
    assert summary["updates"] == 3 and (again.out / "DONE.json").exists()
    for name in ("updates.jsonl", "eval.jsonl") + (("league.jsonl",) if arm == "league_v3" else ()):
        a, b = stable(whole.out / name), stable(again.out / name)
        if name == "league.jsonl":
            a, b = [r["snapshot"] for r in a], [r["snapshot"] for r in b]
        assert a == b, name
    for u in (1, 2, 3):
        left = json.loads((whole.out / "checkpoints" / f"update_{u:04d}" / "checkpoint.json").read_text())
        right = json.loads((again.out / "checkpoints" / f"update_{u:04d}" / "checkpoint.json").read_text())
        assert left["adapter_sha256"] == right["adapter_sha256"], u
    for (n, x), (_, y) in zip(whole.model.named_parameters(), again.model.named_parameters()):
        assert torch.equal(x, y), n
    assert again.run(resume=True) == json.loads((again.out / "summary.json").read_text())


def test_failures_and_repeated_interruptions_mark_the_policy_failed(tmp_path, monkeypatch):
    from leaguetst.rl4.llm.trainer import MAX_STARTS, NonFiniteLoss, PolicyFailed

    nan, _, _ = make_trainer(tmp_path / "nan", "grpo_v3", updates=1)
    monkeypatch.setattr(nan, "token_weights", lambda *a, **k: (np.full(len(a[0]), np.nan), {
        "clip_fraction": 0.0, "ratio_max": 1.0}))
    with pytest.raises(NonFiniteLoss):
        nan.run()
    assert json.loads((nan.out / "FAILED.json").read_text())["reason"].startswith("NonFiniteLoss")
    with pytest.raises(PolicyFailed):
        make_trainer(tmp_path / "nan", "grpo_v3", updates=1)[0].run(resume=True)
    for attempt in range(MAX_STARTS):
        trainer = make_trainer(tmp_path / "flaky", "grpo_v3", updates=1)[0]
        trainer.update = lambda update: (_ for _ in ()).throw(RuntimeError("time limit"))
        with pytest.raises(RuntimeError, match="time limit"):
            trainer.run(resume=True)
        assert not (trainer.out / "FAILED.json").exists()
    with pytest.raises(PolicyFailed, match="interrupted"):
        make_trainer(tmp_path / "flaky", "grpo_v3", updates=1)[0].run(resume=True)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@pytest.mark.parametrize("arm", ["grpo_v3", "league_v3", "uniform_v3", "shuffled_v3"])
def test_the_trainer_drives_the_core_end_to_end(tmp_path, monkeypatch, arm):
    monkeypatch.delenv("LEAGUETST_GIT_HASH", raising=False)
    start = time.perf_counter()
    trainer, core, summary, preset = run_arm(tmp_path, arm)
    assert time.perf_counter() - start < 120
    out = tmp_path / "attempt4" / arm / "p0"
    assert trainer.out == out and summary["updates"] == 2 and set(summary["checkpoints"]) == {1, 2}
    updates = rows(out / "updates.jsonl")
    ratios = []
    assert trainer.cfg.k == 8 and trainer.cfg.tables_drawn == 3
    for row in updates:
        assert row["groups_kept"] >= 1 and row["items"] > 0 and row["optimizer_steps"] > 0
        assert row["groups_kept"] == row["core"]["kept"] and row["core"]["groups"] == row["tables_drawn"] == 3
        assert row["groups_kept"] + row["flat_dropped"] + row["filtered"] == 3
        assert math.isfinite(row["loss_sum"]) and math.isfinite(row["grad_norm_mean"])
        assert row["mismatch"]["max"] < trainer.cfg.mismatch_limit and row["mismatch"]["mean"] < 1e-4
        assert row["is_weight_mean"] == pytest.approx(1.0, abs=1e-3)
        assert row["steps_capped"] == 0
        if row["core"]["ratio_final_max"] is not None:
            ratios.append(row["core"]["ratio_final_max"])
    assert ratios and max(ratios) <= preset.reward.max_step_ratio + 1e-9
    assert len(rows(out / "eval.jsonl")) == 2
    for name in ("update_0001", "update_0002"):
        folder = out / "checkpoints" / name
        assert artifacts.verify_checkpoint(folder)
        record = json.loads((folder / "checkpoint.json").read_text())
        assert re.fullmatch(r"[0-9a-f]{40}", record["git_hash"] or "")
        assert re.fullmatch(r"[0-9a-f]{64}", record["adapter_sha256"]) and record["files"]
        assert "host" not in record["venue"] and record["arm"] == arm and record["adapter_dir"] == "adapter"
        assert record["config"]["algo"] == artifacts.plain_config(preset.algo)
        assert record["config"]["train"]["group_size"] == 4 and record["config"]["train"]["k"] == 8
        assert record["config"]["train"]["is_cap"] == 2.0 and record["config"]["train"]["peak_lr"] == 2e-5
    if preset.league is not None:
        league = rows(out / "league.jsonl")
        assert [r["snapshot"] for r in league] == ["snap0000", "snap0001", "snap0002"]
        assert core.league.spec.rival_mode == preset.league.rival_mode
        played = [r for r in core.league_log if "rival_returns" in r]
        assert played and all(len(r["rivals"]) == 3 + preset.league.classical_rivals for r in played)
        assert all(set(r["rivals"][:3]) <= {"snap0000", "snap0001"} for r in played)
        assert all(r["rivals"][3] in preset.league.baselines for r in played)
    else:
        assert not (out / "league.jsonl").exists()
    assert all(1 <= r["accepted_per_step"] <= 8 for r in updates)


@pytest.mark.parametrize("share", [0.0, 1.0])
def test_teacher_episodes_become_sft_examples_without_drops(share):
    core = make_core("MAIN_V4", validation=1, space=SPACE, prior=PRIOR, anonymise_share=share)
    tok = models.tiny_tokenizer()
    tables = core.training_tables(2, 0, np.random.default_rng(1))
    lines = []
    for i, table in enumerate(tables):
        trajectory = core.teacher_episode(table, CategoricalTPE(startup=3), 40 + i)
        assert trajectory.table_id.startswith("tab") and len(trajectory.step_rewards) == len(trajectory.steps)
        lines += [json.dumps(r) for r in sft.episode_rows(trajectory, "tpe", f"e{i}")]
    loaded = [json.loads(line) for line in lines]
    assert all(r["observation"]["anonymised"] == bool(share) for r in loaded)
    if share:
        assert all(list(r["observation"]["fields"]) == ["x1", "x2", "x3", "x4"] for r in loaded)
    examples, dropped = sft.build_examples(loaded, tok, PromptSpec(reasoning_tokens=6), {"enable_thinking": False})
    assert dropped == {"no_proposals": 0, "rejected_by_parser": 0} and len(examples) == len(loaded)


def test_a_policy_with_a_logged_firewall_breach_is_failed_by_its_next_link(tmp_path, monkeypatch):
    from leaguetst.rl4.llm.trainer import PolicyFailed

    log = tmp_path / "firewall.log"
    log.write_text("attempt4-grpo_v3-p0\topen\t/x/data/rows.csv\tpid 1\tjob 7\n")
    monkeypatch.setenv("LEAGUETST_FIREWALL_LOG", str(log))
    trainer, _, _ = make_trainer(tmp_path / "run", "grpo_v3", updates=1)
    with pytest.raises(PolicyFailed, match="data/rows.csv"):
        trainer.run(resume=True)
    assert "firewall" in json.loads((trainer.out / "FAILED.json").read_text())["reason"]
