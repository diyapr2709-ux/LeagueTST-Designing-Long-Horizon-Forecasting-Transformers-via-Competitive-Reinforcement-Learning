"""GRPO trainer on a tiny random Qwen3 (CPU), the synthetic core and the test-only objective stub."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

import rl4_llm_stubs as stub  # noqa: E402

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
    cfg = dict(arm=arm, league=arm == "league_v3", updates=2, tables_per_update=2, tables_drawn=2, min_tables=2,
               smoke=True, group_size=2, k=2, max_steps=3, eval_every=1, eval_searches=1, checkpoint_every=1,
               peak_lr=1e-3, league_rivals=1, snapshot_every=1)
    cfg.update(overrides)
    trainer = GRPOTrainer(model, tok, policy, core, TrainConfig(**cfg), tmp_path / "attempt4", models.get("tiny"),
                          algo=algo or stub.AlgoSpec(), objective=stub)
    return trainer, backend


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
    assert set(job["adapter_sha256"]) == {"1", "2"} and job["venue"]["host"]
    run = json.loads((out / "run.json").read_text())
    assert run["config"]["objective_module"] == "rl4_llm_stubs"


def test_league_arm_runs_rivals_from_a_snapshot_pool(tmp_path):
    calls = []

    class Core(SyntheticCore):
        def finish_league_group(self, learners, rivals, names):
            calls.append((len(learners), len(rivals), list(names)))
            return super().finish_league_group(learners, rivals, names)

    trainer, _ = build(tmp_path, arm="league_v3", core=Core(budget=4, validation=1, timing_jitter=0.05, n_fields=4))
    trainer.run()
    assert calls and all(n == 2 and r == 1 for n, r, _ in calls)
    assert {name for *_, names in calls for name in names} <= {"base", "snap0000", "snap0001"}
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
    algo = stub.AlgoSpec(clip_low=None, clip_high=None, inner_epochs=1, minibatches=1)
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
    trainer, _ = build(tmp_path, core=SyntheticCore(budget=4, validation=1, timing_jitter=0.0, n_fields=4))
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


def test_layout_holds_five_policies_per_arm_and_reruns(tmp_path):
    root = tmp_path / "attempt4"
    dirs = {artifacts.policy_dir(root, arm, i) for arm in artifacts.ARMS for i in range(5)}
    dirs |= {artifacts.sft_dir(root, i) for i in range(5)}
    assert len(dirs) == 15
    assert artifacts.policy_dir(root, "grpo_v3", 2, "rerun1") == root / "grpo_v3" / "p2_rerun1"
    for bad in (lambda: artifacts.policy_dir(root, "grpo_v3", 5), lambda: artifacts.sft_dir(root, -1),
                lambda: artifacts.policy_dir(tmp_path / "results" / "search" / "attempt4", "grpo_v3", 0),
                lambda: artifacts.policy_dir(tmp_path / "runs", "grpo_v3", 0),
                lambda: artifacts.policy_dir(root, "grpo_v3", 0, "../x"), lambda: artifacts.policy_dir(root, "e4", 0)):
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
    objective = pytest.importorskip("leaguetst.rl4.objective")
    for name in ("group_advantages", "is_flat", "clipped_weights", "kl_weights", "token_scale", "lr_at"):
        assert callable(getattr(objective, name)), name
    spec = getattr(objective, "MAIN", None) or objective.AlgoSpec()
    for field in ("estimator", "clip_low", "clip_high", "inner_epochs", "minibatches", "aggregation", "kl"):
        assert hasattr(spec, field), field
    weights, diag = objective.clipped_weights(np.zeros(3), np.zeros(3), np.ones(3), 0.2, 0.28)
    assert np.allclose(weights, 1.0) and "clip_fraction" in diag
