"""GRPO trainer on a tiny random Qwen3 (CPU) and the synthetic core, with the real objective (leaguetst.rl4.objective).

The RL core itself drives the trainer in tests/test_rl4_integration.py."""

from __future__ import annotations

import json
import re
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from leaguetst.rl4 import objective  # noqa: E402
from leaguetst.rl4.llm import artifacts, models  # noqa: E402
from leaguetst.rl4.llm.generate import DecodeSpec, Generator, HFBackend, Sample  # noqa: E402
from leaguetst.rl4.llm.policy import LLMPolicy, attach_adapter  # noqa: E402
from leaguetst.rl4.llm.prompt import PromptSpec  # noqa: E402
from leaguetst.rl4.llm.screens import HeldOutRefused  # noqa: E402
from leaguetst.rl4.llm.synthetic import SyntheticCore, make_table  # noqa: E402
from leaguetst.rl4.llm.trainer import (  # noqa: E402
    GRPOTrainer, MismatchStop, TrainConfig, _Item, sequence_logprobs,
)

REPO = Path(__file__).resolve().parents[1]


class Wrapped:
    """A backend around HFBackend that can shift sampled log-probabilities or act as a separate sampler."""

    def __init__(self, inner, shift=0.0, shares_model=True):
        self.inner, self.shift, self.shares_model = inner, shift, shares_model
        self.tokenizer, self.eos_ids = inner.tokenizer, inner.eos_ids
        self.added, self.sleeps, self.wakes = [], 0, 0

    def sample(self, *args):
        return [Sample(s.token_ids, [x + self.shift for x in s.logprobs], s.finish) for s in self.inner.sample(*args)]

    def add_adapter(self, name, path):
        self.added.append((name, Path(path)))
        if self.shares_model:
            self.inner.add_adapter(name, path)

    def sleep(self):
        self.sleeps += 1

    def wake(self):
        self.wakes += 1


def build(tmp_path, arm="grpo_v3", core=None, wrap=None, algo=None, **overrides):
    tok, base = models.tiny()
    model = attach_adapter(base, models.get("tiny"), "policy", r=4, alpha=8)
    backend = HFBackend(tok, model)
    if wrap is not None:
        backend = wrap(backend)
    gen = Generator(backend, DecodeSpec(reasoning_tokens=6, answer_tokens=16), tmp_path / "speed.jsonl")
    policy = LLMPolicy("tiny", gen, PromptSpec(reasoning_tokens=6), {"enable_thinking": False}, "policy")
    core = core or SyntheticCore(budget=4, validation=2, timing_jitter=0.05, n_fields=4)
    cfg = dict(arm=arm, league=arm in artifacts.LEAGUE_ARMS, updates=2, tables_per_update=2, tables_drawn=2,
               min_tables=2, smoke=True, group_size=2, k=2, max_steps=3, eval_every=1, eval_searches=1,
               checkpoint_every=1, peak_lr=1e-3, is_cap=None, league_rivals=1, snapshot_every=1)
    cfg.update(overrides)
    algo = algo or small_algo(cfg["peak_lr"], cfg["is_cap"])
    trainer = GRPOTrainer(model, tok, policy, core, TrainConfig(**cfg), tmp_path / "attempt4", models.get("tiny"),
                          algo=algo)
    return trainer, backend


def small_algo(lr, cap, **changes):
    """MAIN's update rule with one pass of two minibatches, no warmup, and the run's lr and importance cap."""
    values = dict(inner_epochs=1, minibatches=2, warmup=0, lr=lr, sampler_ratio_cap=cap)
    values.update(changes)
    return replace(objective.MAIN, **values)


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def test_cpu_smoke_end_to_end_under_a_minute(tmp_path):
    start = time.perf_counter()
    trainer, _ = build(tmp_path)
    summary = trainer.run()
    assert time.perf_counter() - start < 60
    out = tmp_path / "attempt4" / "grpo_v3" / "p0"
    assert trainer.out == out and summary["updates"] == 2 and set(summary["checkpoints"]) == {1, 2}
    updates = rows(out / "updates.jsonl")
    assert [r["update"] for r in updates] == [0, 1]
    for r in updates:
        assert r["groups_kept"] == 2 and r["items"] > 0 and r["optimizer_steps"] == 2
        assert r["mismatch"]["mean"] < 1e-4 and r["decode_tokens_per_s"] > 0 and r["seconds_update"] > 0
    assert len(rows(out / "eval.jsonl")) == 2
    for name in ("update_0001", "update_0002"):
        assert artifacts.verify_checkpoint(out / "checkpoints" / name)
        record = json.loads((out / "checkpoints" / name / "checkpoint.json").read_text())
        assert record["config"]["model"]["key"] == "tiny" and record["config"]["prompt"]["reasoning_tokens"] == 6
        assert record["config"]["decode"]["answer_tokens"] == 16 and record["config"]["algo"]["clip_high"] == 0.28
        assert record["config"]["lora"]["r"] == 4 and record["config"]["train"]["tables_per_update"] == 2
        assert "venue" in record and "git_hash" in record and record["arm"] == "grpo_v3"
    job = json.loads((out / "job.json").read_text())
    assert set(job["adapter_sha256"]) == {"1", "2"} and "host" not in job["venue"]
    import platform

    for path in out.rglob("*.json*"):
        text = path.read_text()
        assert platform.node() not in text and str(tmp_path) not in text, path.name
    run = json.loads((out / "run.json").read_text())
    assert run["config"]["objective_module"] == "leaguetst.rl4.objective"
    assert run["config"]["algo"]["token_sum_constant"] == objective.MAIN.token_sum_constant == 296.0


def test_league_arm_runs_rivals_from_a_snapshot_pool(tmp_path):
    calls = []

    class Core(SyntheticCore):
        def finish_league_group(self, learners, rivals, names):
            calls.append((len(learners), len(rivals), list(names)))
            return super().finish_league_group(learners, rivals, names)

    trainer, _ = build(tmp_path, arm="league_v3", core=Core(budget=4, validation=1, timing_jitter=0.05, n_fields=4))
    trainer.run()
    assert calls and all(n == 2 and r == 1 for n, r, _ in calls)
    assert {name for *_, names in calls for name in names} <= {"snap0000", "snap0001"}
    league = rows(trainer.out / "league.jsonl")
    assert [r["snapshot"] for r in league] == ["snap0000", "snap0001", "snap0002"]
    assert (trainer.out / "league" / "snapshot_0002" / "adapter_config.json").exists()


def test_league_mode_needs_the_core_hook(tmp_path):
    class Plain(SyntheticCore):
        finish_league_group = None

    trainer, _ = build(tmp_path, arm="league_v3", core=Plain(budget=4, validation=1, timing_jitter=0.05, n_fields=4))
    with pytest.raises(AttributeError):
        trainer.run()


def test_update_moves_logprobs_with_the_advantage(tmp_path):
    algo = small_algo(0.05, None, clip_low=None, clip_high=None, minibatches=1)
    trainer, _ = build(tmp_path, algo=algo, peak_lr=0.05)
    tok = trainer.tokenizer
    prompt = tok.encode("<|im_start|>user\nchoose<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
    good = tok.encode("[[8,64]]", add_special_tokens=False)
    bad = tok.encode("failed", add_special_tokens=False)

    def logp():
        out = sequence_logprobs(trainer.model, [prompt, prompt], [good, bad], 1.0, "cpu", tok.pad_token_id, False)
        return [r.numpy().astype(float) for r in out]

    before = logp()
    items = [_Item(prompt, good, np.ones(len(good), bool), before[0], 1.0),
             _Item(prompt, bad, np.ones(len(bad), bool), before[1], -1.0)]
    metrics = trainer.train_on(items, 0)
    after = logp()
    assert metrics["mismatch"]["max"] < 1e-5 and metrics["optimizer_steps"] == 1
    assert after[0].sum() > before[0].sum() and after[1].sum() < before[1].sum()


def test_held_out_tables_are_refused_before_any_step(tmp_path):
    class Core(SyntheticCore):
        def training_tables(self, n, update, rng):
            tables = super().training_tables(n, update, rng)
            tables[-1].table_id = "ETTh1_T336"
            return tables

    trainer, backend = build(tmp_path, core=Core(budget=4, validation=1, n_fields=4), wrap=Wrapped)
    backend.sample = lambda *a: pytest.fail("a step was sampled")
    with pytest.raises(HeldOutRefused):
        trainer.collect(0)


def test_flat_groups_are_dropped_and_no_update_is_made(tmp_path):
    trainer, _ = build(tmp_path, core=SyntheticCore(budget=4, validation=1, timing_jitter=0.0, n_fields=4),
                       draw_rounds=2)
    row = trainer.update(0)
    assert row["no_update"] and row["groups_kept"] == 0 and row["flat_dropped"] == row["tables_drawn"] == 4


def test_sampler_trainer_gap_stops_the_run(tmp_path):
    trainer, _ = build(tmp_path, wrap=lambda b: Wrapped(b, shift=0.2))
    with pytest.raises(MismatchStop):
        trainer.update(0)
    assert "stopped" in rows(trainer.out / "updates.jsonl")[-1]


def test_truncated_importance_weight_corrects_a_small_sampler_gap(tmp_path):
    trainer, _ = build(tmp_path, wrap=lambda b: Wrapped(b, shift=0.01), is_cap=2.0)
    row = trainer.update(0)
    assert row["mismatch"]["mean"] == pytest.approx(0.01, abs=1e-4)
    assert row["is_weight_mean"] == pytest.approx(np.exp(-0.01), abs=1e-4)
    plain, _ = build(tmp_path / "plain")
    assert plain.update(0)["is_weight_mean"] is None


def test_separate_sampler_gets_every_new_adapter_and_sleeps_during_training(tmp_path):
    trainer, backend = build(tmp_path, wrap=lambda b: Wrapped(b, shares_model=False), updates=3, eval_every=3,
                             checkpoint_every=3)
    trainer.run()
    assert [p.name for _, p in backend.added] == ["update_0000", "update_0001", "update_0002", "update_0003"]
    assert all(name == "policy" for name, _ in backend.added)
    assert sorted(p.name for p in (trainer.out / "live").iterdir()) == ["update_0002", "update_0003"]
    assert (trainer.out / "live" / "update_0003" / "adapter_config.json").exists()
    assert backend.sleeps == backend.wakes == 3


def test_config_rules():
    with pytest.raises(ValueError):
        TrainConfig(min_tables=8, tables_per_update=8, tables_drawn=8)
    with pytest.raises(ValueError):
        TrainConfig(tables_per_update=16)
    with pytest.raises(ValueError):
        TrainConfig(arm="grpo_v3", league=True)
    with pytest.raises(ValueError):
        TrainConfig(arm="league_v3", league=False)
    assert TrainConfig().tables_per_update >= 32 and TrainConfig(arm="league_v3", league=True).league
    assert TrainConfig(arm="uniform_v3", league=True).league and not TrainConfig(arm="shuffled_v3").league
    for bad in (dict(arm="shuffled_v3", league=True), dict(arm="sft_v3")):
        with pytest.raises(ValueError):
            TrainConfig(**bad)


def test_layout_holds_five_policies_per_arm_and_reruns(tmp_path):
    root = tmp_path / "attempt4"
    assert artifacts.ARMS == ("grpo_v3", "league_v3", "uniform_v3", "shuffled_v3", "sft_v3")
    dirs = {artifacts.policy_dir(root, arm, i) for arm in artifacts.ARMS for i in range(5)}
    assert {artifacts.policy_dir(root, "sft_v3", i) for i in range(5)} == {artifacts.sft_dir(root, i) for i in range(5)}
    assert len(dirs) == 5 * len(artifacts.ARMS)
    assert artifacts.policy_dir(root, "grpo_v3", 2, "rerun1") == root / "grpo_v3" / "p2_rerun1"
    for bad in (lambda: artifacts.policy_dir(root, "grpo_v3", 5), lambda: artifacts.sft_dir(root, -1),
                lambda: artifacts.policy_dir(tmp_path / "results" / "search" / "attempt4", "grpo_v3", 0),
                lambda: artifacts.policy_dir(tmp_path / "runs", "grpo_v3", 0),
                lambda: artifacts.policy_dir(root, "grpo_v3", 0, "../x"), lambda: artifacts.policy_dir(root, "e4", 0),
                lambda: artifacts.policy_dir(root, "sft_v3", 0, "rerun1")):
        with pytest.raises(ValueError):
            bad()


def test_synthetic_tables_are_full_size_and_scored_by_percentile():
    table = make_table(3)
    assert len(table.true) == 2304 and len(table.fields) == 8
    best, worst = table.sorted_true[0], table.sorted_true[-1]
    assert table.percentile(best) == 1.0 and table.percentile(worst) == 0.0


def test_llm_layer_never_reads_the_ledger_data_or_results():
    pattern = re.compile(r"^\s*(from|import)\s+leaguetst\.(ledger|data|eval|search)\b|from leaguetst import "
                         r"(ledger|data)\b|results/(ledger|search|final|revalidation)", re.MULTILINE)
    files = list((REPO / "leaguetst" / "rl4" / "llm").glob("*.py")) + list((REPO / "leaguetst" / "rl4" / "claude")
                                                                            .glob("*.py"))
    assert files
    offenders = [f.name for f in files if pattern.search(f.read_text()) and f.name != "artifacts.py"]
    assert offenders == []
    text = (REPO / "leaguetst" / "rl4" / "llm" / "artifacts.py").read_text()
    assert "import leaguetst.ledger" not in text and "from leaguetst.ledger" not in text


def test_the_real_objective_offers_what_the_trainer_calls():
    for name in ("group_advantages", "is_flat", "clipped_weights", "kl_weights", "token_scale", "lr_at"):
        assert callable(getattr(objective, name)), name
    spec = objective.MAIN
    for field in ("estimator", "clip_low", "clip_high", "inner_epochs", "minibatches", "aggregation", "kl",
                  "kl_direction", "std_norm", "dynamic_sampling", "flat_threshold", "token_sum_constant",
                  "sampler_ratio_cap", "lr", "warmup", "lr_floor", "schedule"):
        assert hasattr(spec, field), field
    weights, diag = objective.clipped_weights(np.zeros(3), np.zeros(3), np.ones(3), 0.2, 0.28)
    assert np.allclose(weights, 1.0) and "clip_fraction" in diag
    assert objective.lr_at(0, 150, spec.warmup, spec.lr_floor, spec.schedule) == pytest.approx(0.1)
    with pytest.raises(TypeError):
        objective.AlgoSpec()
    with pytest.raises(ValueError):
        objective.group_advantages([0.1, 0.2], "rloo")


def test_train_config_defaults_are_the_main_preset_and_each_arm_has_its_preset():
    assert TrainConfig.from_preset(objective.MAIN_V4, "grpo_v3") == TrainConfig()
    cfg = TrainConfig()
    assert (cfg.group_size, cfg.k, cfg.is_cap, cfg.peak_lr, cfg.tables_per_update, cfg.tables_drawn) == (
        16, 8, 2.0, 2e-5, 32, 40)
    assert cfg.k == objective.MAIN_V4.trainer.llm_proposals_per_step and cfg.draw_rounds == 1
    assert cfg.max_steps == objective.MAIN_V4.max_steps == 58
    other = replace(objective.MAIN_V4, trainer=replace(objective.MAIN_V4.trainer, llm_proposals_per_step=4),
                    reward=replace(objective.MAIN_V4.reward, group_size=12))
    assert (TrainConfig.from_preset(other, "grpo_v3").k, TrainConfig.from_preset(other, "grpo_v3").group_size) == (4, 12)
    assert set(artifacts.ARM_PRESETS) == set(artifacts.TRAINED_ARMS)
    for arm, name in artifacts.ARM_PRESETS.items():
        preset = getattr(objective, name)
        made = TrainConfig.from_preset(preset, arm)
        assert made.league == (preset.league is not None) == (arm in artifacts.LEAGUE_ARMS)
        assert made.group_size == preset.reward.group_size and made.k == preset.trainer.llm_proposals_per_step
        if preset.league is not None:
            assert (made.league_rivals, made.snapshot_every, made.pool_size) == (3, 10, 8)
    assert objective.MAIN_V4_SHUFFLED.shuffle_rewards and not objective.MAIN_V4.shuffle_rewards
    assert objective.MAIN_V4_UNIFORM.league.rival_mode == "uniform"


class BatchCore(SyntheticCore):
    """A core with the registered batch hook that keeps the groups ``keep`` names, whatever their order."""

    def __init__(self, keep, **kwargs):
        super().__init__(**kwargs)
        self.keep, self.batches = keep, []

    def batch_advantages(self, groups, algo):
        self.batches.append(len(groups))
        self.ids = [g[0].table_id for g in groups]
        return [[[1.0 - 2.0 * (i % 2)] * len(t.steps) for i, t in enumerate(g)] if j in self.keep else None
                for j, g in enumerate(groups)]


@pytest.mark.parametrize("keep", [{0, 2}, {0, 1, 2}, {1}])
def test_the_trainer_keeps_exactly_the_groups_the_core_keeps(tmp_path, keep):
    core = BatchCore(keep, budget=4, validation=1, timing_jitter=0.05, n_fields=4)
    trainer, _ = build(tmp_path, core=core, tables_drawn=3)
    kept, stats = trainer.collect(0)
    assert core.batches == [3] and stats["groups_kept"] == len(keep) == len(kept)
    assert stats["flat_dropped"] + stats["filtered"] == 3 - len(keep)
    assert [code for code, *_ in kept] == [core.ids[j] for j in sorted(keep)]
    for _, _, runs, advantages in kept:
        assert advantages == [[1.0 - 2.0 * (i % 2)] * len(r.steps) for i, r in enumerate(runs)]


def test_a_registered_run_refuses_every_unregistered_setting():
    from types import SimpleNamespace

    from leaguetst.rl4.llm.trainer import run_contract_problems

    good_policy = SimpleNamespace(prompt_spec=PromptSpec(), generator=SimpleNamespace(spec=DecodeSpec()))
    from leaguetst.rl4.llm.models import LORA_TARGETS

    lora = {"r": 32, "lora_alpha": 64, "lora_dropout": 0.0, "target_modules": sorted(LORA_TARGETS)}
    cfg = TrainConfig()
    assert run_contract_problems(cfg, good_policy, lora, objective.MAIN_V4) == []
    assert run_contract_problems(replace(cfg, updates=100), good_policy, lora, objective.MAIN_V4) == []
    bad = [(replace(cfg, patience=5), good_policy, lora), (replace(cfg, updates=120), good_policy, lora),
           (cfg, SimpleNamespace(prompt_spec=PromptSpec(reasoning_tokens=64),
                                 generator=SimpleNamespace(spec=DecodeSpec.capped(296, 64))), lora),
           (cfg, SimpleNamespace(prompt_spec=PromptSpec(encoding="index"), generator=good_policy.generator), lora),
           (cfg, SimpleNamespace(prompt_spec=PromptSpec(), generator=SimpleNamespace(
               spec=DecodeSpec(temperature=0.7))), lora),
           (cfg, SimpleNamespace(prompt_spec=PromptSpec(), generator=SimpleNamespace(
               spec=DecodeSpec(answer_tokens=100))), lora),
           (cfg, good_policy, {**lora, "r": 16}), (cfg, good_policy, {**lora, "target_modules": ["q_proj", "v_proj"]}),
           (cfg, good_policy, {k: v for k, v in lora.items() if k != "target_modules"})]
    for c, policy, l in bad:
        assert run_contract_problems(c, policy, l, objective.MAIN_V4), (c, policy, l)


def test_the_trainer_refuses_a_config_that_disagrees_with_the_update_rule(tmp_path):
    with pytest.raises(ValueError, match="peak_lr"):
        build(tmp_path / "a", algo=small_algo(2e-5, None))
    with pytest.raises(ValueError, match="is_cap"):
        build(tmp_path / "b", algo=small_algo(1e-3, 2.0))
    with pytest.raises(ValueError, match="token_sum_constant"):
        build(tmp_path / "c", algo=small_algo(1e-3, None, token_sum_constant=16.0))


@pytest.mark.parametrize("direction", objective.KL_DIRECTIONS)
@pytest.mark.parametrize("aggregation", objective.AGGREGATIONS)
@pytest.mark.parametrize("clip", [True, False])
def test_the_trainer_weights_equal_the_objective_token_weights(tmp_path, direction, aggregation, clip):
    """Off-policy (ratio away from 1), with the truncated importance weight and a KL term: the trainer's per-term
    composition times token_scale equals objective.token_weights row by row."""
    trainer, _ = build(tmp_path, is_cap=2.0)
    algo = replace(trainer.algo, aggregation=aggregation, kl=0.05, kl_direction=direction,
                   clip_low=0.2 if clip else None, clip_high=0.28 if clip else None, sampler_ratio_cap=2.0)
    trainer.algo = algo
    rng = np.random.default_rng(5)
    lengths = [3, 5, 2, 4]
    width = max(lengths)
    new = [rng.normal(-1.0, 0.3, n) for n in lengths]
    old = [x + rng.normal(0, 0.25, len(x)) for x in new]
    ref = [x + rng.normal(0, 0.3, len(x)) for x in new]
    sampled = [x + rng.normal(0, 0.5, len(x)) for x in old]
    adv = rng.normal(size=len(lengths))
    scale = objective.token_scale(lengths, aggregation, trainer.constant * len(lengths))
    rows = [trainer.token_weights(n, o, s, a, r)[0] * c for n, o, s, a, r, c in zip(new, old, sampled, adv, ref, scale)]

    def pad(xs):
        return np.array([np.pad(x, (0, width - len(x))) for x in xs])

    mask = pad([np.ones(n) for n in lengths])
    full, _ = objective.token_weights(pad(new), pad(old), adv, mask, replace(algo, token_sum_constant=trainer.constant),
                                      ref=pad(ref), sampler=pad(sampled))
    np.testing.assert_allclose(pad(rows), full, rtol=1e-10, atol=1e-14)


def test_dropped_league_snapshots_carry_a_sha256_and_are_copied_then_deleted(tmp_path):
    """A42.4: every snapshot gets a sha256 record when saved; one dropped from the pool is copied to the owner's
    machine, checked, and only then deleted on scratch, while the pool's snapshots stay."""
    import shutil
    import subprocess
    import sys

    trainer, _ = build(tmp_path, arm="league_v3", pool_size=1)
    trainer.run()
    league = trainer.out / "league"
    rows_ = rows(trainer.out / "league.jsonl")
    assert [r["snapshot"] for r in rows_] == ["snap0000", "snap0001", "snap0002"] and rows_[-1]["pool"] == ["snap0002"]
    for r in rows_:
        folder = trainer.out / r["path"]
        assert artifacts.verify_snapshot(folder)
        assert r["adapter_sha256"] == artifacts.tree_digests(folder)[1]
    sys.path.insert(0, str(REPO / "scripts" / "rl4_launch"))
    try:
        import fetch_checkpoints as F
    finally:
        sys.path.remove(str(REPO / "scripts" / "rl4_launch"))

    def ssh(command):
        return subprocess.run(command, shell=True, capture_output=True, text=True).stdout

    def copy(src, dst):
        shutil.copytree(src, dst)

    remote_root = str(trainer.out.parent.parent)
    (league / "snapshot_0001" / "adapter_config.json").write_text("{}")
    with pytest.raises(SystemExit, match="nothing deleted"):
        F.fetch("league_v3", 0, tmp_path / "mac0", ssh, copy, delete=True, remote_root=remote_root, job_active=False)
    assert (league / "snapshot_0000").exists() and (league / "snapshot_0001").exists()
    shutil.rmtree(league / "snapshot_0001")
    (league / "snapshot_0001.sha256.json").unlink()
    out = F.fetch("league_v3", 0, tmp_path / "mac", ssh, copy, delete=True, remote_root=remote_root, job_active=False)
    assert "league/snapshot_0000" in out["copied"] and out["deleted"] == out["copied"]
    assert sorted(p.name for p in league.iterdir()) == ["snapshot_0002", "snapshot_0002.sha256.json"]
    assert artifacts.verify_snapshot(tmp_path / "mac" / "league_v3" / "p0" / "league" / "snapshot_0000")
    assert "snapshot_0002" in out["kept_on_scratch"]
