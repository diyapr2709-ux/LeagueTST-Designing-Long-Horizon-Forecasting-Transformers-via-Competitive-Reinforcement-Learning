"""The paired arena: shared seeds, policy blocks, a common first configuration, the deployment manifest, records."""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace

import numpy as np
import pytest
from rl4_fixtures import SPACE4, heldout_like, surrogate

from leaguetst.eval.paired import paired_bootstrap
from leaguetst.rl4 import guard as G
from leaguetst.rl4 import objective as O
from leaguetst.rl4 import tables as T
from leaguetst.rl4.arena import (Arm, arm_values, assign_policy, deployment_manifest, leave_one_family_out, lofo_rows,
                                 run_arena, score_runs, write_records)
from leaguetst.rl4.baselines import CategoricalTPE, Portfolio, RandomSearch, portfolio_from_tables
from leaguetst.rl4.rewards import Scorer
from leaguetst.rl4.toy import ToyPolicy, train_toy


def test_arms_share_seeds_and_policies_take_blocks():
    tables = [surrogate(91), surrogate(92)]
    seeds = list(range(10))
    res = run_arena([Arm("a", [RandomSearch()]), Arm("b", [RandomSearch()]),
                     Arm("five", [ToyPolicy((4, 4, 4, 4)) for _ in range(5)])], tables, seeds, (3.0, 6.0))
    a = [r for r in res.runs if r.arm == "a"]
    b = [r for r in res.runs if r.arm == "b"]
    assert [r.digest for r in a] == [r.digest for r in b]
    assert [r.policy for r in res.runs if r.arm == "five" and r.table_id == "sur91"] == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    assert [assign_policy(i, 100, 5) for i in (0, 19, 20, 99)] == [0, 0, 1, 4]
    assert len({r.batch_id for r in res.runs}) == 1


def test_every_arm_starts_from_the_common_first_configuration():
    table = surrogate(93)
    first = table.space.choices[table.space.ids[40]]
    res = run_arena([Arm("r", [RandomSearch()]), Arm("t", [CategoricalTPE()])], [table], [1, 2], (3.0, 6.0),
                    first={table.table_id: first})
    assert all(r.charged[0] == table.space.ids[40] and r.first == table.space.ids[40] for r in res.runs)


def test_records_carry_raw_mse_seed_sd_and_robust_sd():
    table = T.surrogate_table(SPACE4, 94, "s94", T.SurrogatePrior(seeds=(3, 3)))
    res = run_arena([Arm("r", [RandomSearch()])], [table], [1, 2, 3], (3.0, 6.0))
    records = score_runs(res, [table])
    assert len(records) == 6
    for r in records:
        assert r["regret_mse"] == pytest.approx(r["pick_val_mse"] - table.best_true)
        assert r["regret_seed_sd"] * r["seed_sd"] == pytest.approx(r["regret_mse"])
        assert r["regret_robust_sd"] * r["robust_seed_sd"] == pytest.approx(r["regret_mse"])
    values = arm_values(records, "s94")["r"]
    assert sorted(values.values) == [1, 2, 3]


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_target_deployment_needs_a_committed_manifest_of_every_arm(tmp_path):
    repo = tmp_path / "repo"
    (repo / "adapters" / "grpo_0").mkdir(parents=True)
    (repo / "adapters" / "grpo_0" / "w.bin").write_bytes(b"weights")
    (repo / "deploy.py").write_text("print('deploy')\n")
    (repo / "analyse.py").write_text("print('analyse')\n")
    _git(repo, "init", "-q")
    arms = [Arm("grpo", [RandomSearch()], adapters=["adapters/grpo_0"]), Arm("random", [RandomSearch()])]
    manifest = deployment_manifest({"grpo": [repo / "adapters" / "grpo_0"], "random": []},
                                   [repo / "deploy.py", repo / "analyse.py"], repo)
    path = repo / "manifest.json"
    path.write_text(json.dumps(manifest))
    target = heldout_like()
    with pytest.raises(ValueError, match="committed"):
        run_arena(arms, [target], [1], (1.0, 2.0), manifest_path=path, repo=repo)
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "manifest")
    res = run_arena(arms, [target], [1], (1.0, 2.0), manifest_path=path, repo=repo)
    assert res.manifest_digest == manifest["digest"]
    with pytest.raises(ValueError, match="one batch"):
        run_arena(arms[:1], [target], [1], (1.0, 2.0), manifest_path=path, repo=repo)
    (repo / "adapters" / "grpo_0" / "w.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="sha256"):
        run_arena(arms, [target], [1], (1.0, 2.0), manifest_path=path, repo=repo)
    with pytest.raises(ValueError):
        run_arena(arms, [target], [1], (1.0, 2.0))


def test_records_are_written_under_attempt4_only(tmp_path):
    table = surrogate(96)
    res = run_arena([Arm("r", [RandomSearch()])], [table], [1], (2.0, 4.0))
    path = write_records(res, score_runs(res, [table]), "unit", "abc123", {"budget": 4.0}, root=tmp_path / "results" / "attempt4")
    body = json.loads(path.read_text())
    assert body["git_hash"] == "abc123" and body["records"] and path.parent.name == "attempt4"
    with pytest.raises(ValueError):
        write_records(res, [], "unit", "abc", {}, root="results/search")


def test_leave_one_family_out_row():
    tables = [T.surrogate_table(SPACE4, 95 + i, f"s{i}", T.SurrogatePrior(seeds=(2, 2)), dataset=f"fam{i % 2}")
              for i in range(4)]
    splits = leave_one_family_out(tables)
    assert [(n, len(tr), len(te)) for n, tr, te in splits] == [("fam0", 2, 2), ("fam1", 2, 2)]
    assert all(t.dataset != n for n, tr, _ in splits for t in tr)
    rows = lofo_rows(tables, lambda train: [Arm("portfolio", [Portfolio(portfolio_from_tables(train))]),
                                            Arm("random", [RandomSearch()])], [1, 2], (2.0, 4.0))
    assert {(r["family"], r["arm"]) for r in rows} == {(f, a) for f in ("fam0", "fam1") for a in ("portfolio", "random")}


def test_the_verifiers_paired_toy_rerun_through_the_harness():
    """A harness test, not evidence (critic 3.3): toy policies trained with real and with shuffled rewards and
    TPE, evaluated on the same tables and search seeds; it reproduces the verifier's pattern on surrogates
    (TPE above the trained toy policy; trained minus shuffled small) on its 1,024-config space (five fields of
    four values), budgets 4 and 8 full runs, 4 proposals per step."""
    guard = G.HeldOutGuard.default(G.ProvenanceAllowlist())
    space = T.Space.product({f: [0, 1, 2, 3] for f in "abcde"})
    prior = T.SurrogatePrior(noise_to_signal=(0.02, 0.1), epochs=(10, 30), interaction_share=(0.0, 0.1), seeds=(1, 1))
    preset = replace(O.MAIN_V4, reward=replace(O.MAIN_V4.reward, pick_budgets=(4.0, 8.0), group_size=4),
                     algo=replace(O.MAIN_V4.algo, token_sum_constant=1.0, lr=1.0, warmup=0, schedule="constant"))

    def make(u):
        return [T.surrogate_table(space, 10_000 + 16 * u + i, f"tr{u}-{i}", prior) for i in range(6)]

    trained, shuffled = ToyPolicy((4,) * 5), ToyPolicy((4,) * 5)
    train_toy(trained, make, preset, 6, guard, seed=1, k=4)
    train_toy(shuffled, make, replace(preset, shuffle_rewards=True), 6, guard, seed=1, k=4)
    evals = [T.surrogate_table(space, 90_000 + i, f"ev{i}", prior) for i in range(60)]
    res = run_arena([Arm("trained", [trained], k=4, kind="harness"), Arm("shuffled", [shuffled], k=4, kind="harness"),
                     Arm("tpe", [CategoricalTPE(startup=4)], k=4, kind="harness")], evals, [1], (4.0, 8.0))
    by_id = {t.table_id: t for t in evals}
    values: dict[str, list[float]] = {}
    for r in res.runs:
        t = by_id[r.table_id]
        scorer = Scorer(t, "tail")
        values.setdefault(r.arm, []).append(float(np.mean([scorer.score(t.true_value(c)) for c in r.picks.values()])))
    assert paired_bootstrap(values["tpe"], values["trained"])["mean_diff"] > 0
    assert abs(paired_bootstrap(values["trained"], values["shuffled"])["mean_diff"]) < 0.1


class _Sparse:
    """Proposes one unseen config every ``every`` steps and nothing otherwise."""

    name = "sparse"

    def __init__(self, every: int):
        self.every, self.calls = every, 0

    def step(self, obs, k, rng_seed):
        from leaguetst.rl4.interfaces import StepOutput

        self.calls += 1
        if self.every == 0 or self.calls % self.every:
            return StepOutput([])
        seen = {repr(sorted(c.items())) for c, _, _ in obs.history}
        return StepOutput([next(c for c in obs.configs if repr(sorted(c.items())) not in seen)])


def test_deployment_step_rules_follow_the_policy_kind():
    from leaguetst.rl4.arena import step_rules
    from leaguetst.rl4.probes import feedback_permutation_gate

    assert step_rules("llm") == {"idle_limit": 8, "max_steps": O.MAIN_V4.max_steps, "k": 8}
    assert step_rules("classical") == {"idle_limit": 50, "max_steps": None, "k": 1}
    with pytest.raises(ValueError):
        step_rules("claude")
    table = surrogate(95)
    res = run_arena([Arm("llm_idle", [_Sparse(0)], kind="llm"), Arm("classical_idle", [_Sparse(0)]),
                     Arm("llm_capped", [_Sparse(7)], kind="llm")], [table], [1], (50.0, 100.0))
    steps = {r.arm: r.steps for r in res.runs}
    assert steps == {"llm_idle": 8, "classical_idle": 50, "llm_capped": 58}
    for bad in (Arm("llm_k1", [_Sparse(0)], k=1, kind="llm"), Arm("classical_k8", [_Sparse(0)], k=8),
                Arm("harness_no_k", [_Sparse(0)], kind="harness")):
        with pytest.raises(ValueError, match="registered"):
            run_arena([bad], [table], [1], (50.0, 100.0))
    spec = replace(O.MAIN_V4.reward, pick_budgets=(50.0, 100.0))
    probe = _Sparse(0)
    feedback_permutation_gate(probe, [table], [1], spec, kind="llm", resamples=10)
    assert probe.calls == 2 * 8


class _Recorder:
    """Records the k it is asked for and proposes that many unseen configs."""

    name = "recorder"

    def __init__(self):
        self.ks = []

    def step(self, obs, k, rng_seed):
        from leaguetst.rl4.interfaces import StepOutput

        self.ks.append(k)
        seen = {repr(sorted(c.items())) for c, _, _ in obs.history}
        return StepOutput([c for c in obs.configs if repr(sorted(c.items())) not in seen][:k])


def test_llm_searches_propose_8_at_every_step_in_training_teacher_arena_gates_and_probes():
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from leaguetst.rl4.core import make_core
    from leaguetst.rl4.interfaces import Observation
    from leaguetst.rl4.llm.trainer import GRPOTrainer
    from leaguetst.rl4.probes import feedback_permutation_gate

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import rl4_gates

    preset = replace(O.MAIN_V4, reward=replace(O.MAIN_V4.reward, pick_budgets=(3.0, 6.0)))
    table = surrogate(96)
    recorders = [_Recorder() for _ in range(4)]
    run_arena([Arm("llm", [recorders[0]], kind="llm")], [table], [1], (3.0, 6.0), preset=preset)
    feedback_permutation_gate(recorders[1], [table], [1], preset.reward, kind="llm", preset=preset, resamples=10)
    rl4_gates.search_returns(recorders[2], [table], [1], preset)
    core = make_core(preset, validation=1, space={"a": [0, 1, 2, 3], "b": [0, 1, 2, 3], "c": [0, 1, 2]})
    core.teacher_episode(core.training_tables(1, 0, np.random.default_rng(0))[0], recorders[3], 5)
    assert all(r.ks and set(r.ks) == {8} for r in recorders)
    late = Observation("tab", {"a": [0, 1]}, [], 5.6, 6.0, False)
    assert core.proposals_per_step(late, 8) == 8
    assert GRPOTrainer._k_for(SimpleNamespace(core=core, cfg=SimpleNamespace(k=8)), late) == 8
