"""The ablation scripts on small synthetic tables: definitions of AB3, statistics, and the Mac runner's sampler."""

from __future__ import annotations

import inspect
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "ablations"))

import common  # noqa: E402
import controller  # noqa: E402
import external_hpo  # noqa: E402
import learning_null  # noqa: E402
import llm_rtx  # noqa: E402
import llm_tests  # noqa: E402
import one_seed_bias  # noqa: E402
import plateau  # noqa: E402
import power  # noqa: E402
import referee  # noqa: E402
import robust  # noqa: E402
import rq3  # noqa: E402

from leaguetst.search import configs_by_id  # noqa: E402
from leaguetst.search.replay import METHODS, Space, Table, drawn_seed, factorized_controller, run_method  # noqa: E402


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    rng = np.random.default_rng(0)
    out = []
    for cid, config in configs_by_id().items():
        quality = 0.4 + 0.05 * (config.d_model == 16) + 0.02 * config.n_layers + 0.03 * (not config.instance_norm)
        for seed in (2021, 2022, 2023):
            n = int(rng.integers(12, 31))
            curve = list(quality * (1 + np.exp(-np.arange(1, n + 1) / 3)) + rng.normal(0, 0.005, n))
            out.append({"config_id": cid, "seed": seed, "val_curve": curve, "train_curve": [v * 0.8 for v in curve],
                        "best_val_mse": min(curve), "epochs_run": n, "model_config": config.to_dict()})
    return out


@pytest.fixture(scope="module")
def table(rows) -> Table:
    return Table(rows)


@pytest.fixture(scope="module")
def space(table) -> Space:
    return Space(table.ids)


# statistics

def test_holm_keeps_the_registered_family_size():
    tests = {"a": {"p": 0.02}, "b": {"p": 0.9}}
    assert common.apply_holm({k: dict(v) for k, v in tests.items()}, 2)["a"]["reject"]
    assert not common.apply_holm({k: dict(v) for k, v in tests.items()}, 3)["a"]["reject"]
    assert common.apply_holm({"a": {"p": 0.01}}, 3)["a"]["p_holm"] == pytest.approx(0.03)


def test_detectable_difference_matches_the_textbook_value():
    # 30 against 30, SD 1, alpha 0.05, 80% power: (1.95996 + 0.84162) * sqrt(2/30).
    assert common.detectable(1.0, 30, 1.0, 30, 1) == pytest.approx((1.959964 + 0.841621) * math.sqrt(2 / 30), rel=1e-5)
    assert common.detectable(1.0, 30, 1.0, 30, 3) > common.detectable(1.0, 30, 1.0, 30, 1)


def test_compare_reports_the_difference_of_means():
    result = common.compare([1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 2.0, 3.0], 3)
    assert result["diff"] == pytest.approx(1.0) and result["low"] < 1.0 < result["high"]


def test_spearman_trend_finds_a_trend_and_no_trend():
    rng = np.random.default_rng(1)
    up = {level: list(rng.normal(i, 0.5, 10)) for i, level in enumerate((0, 30, 60, 120))}
    flat = {level: list(rng.normal(0, 0.5, 10)) for level in (0, 30, 60, 120)}
    assert llm_tests.spearman_trend(up, 2000)["rho"] > 0.7 and llm_tests.spearman_trend(up, 2000)["p"] < 0.01
    assert llm_tests.spearman_trend(flat, 2000)["p"] > 0.01


def test_detectable_rho_shrinks_with_n():
    assert power.detectable_rho(30, 2) == pytest.approx(math.tanh((2.241403 + 0.841621) / math.sqrt(27)), rel=1e-5)
    assert power.detectable_rho(60, 2) < power.detectable_rho(30, 2)


# AB-C

def test_controller_reference_is_the_library_default():
    defaults = {k: p.default for k, p in inspect.signature(factorized_controller).parameters.items()}
    assert controller.ARMS["ref"] == {} and defaults["n_rivals"] == 4 and defaults["snapshot_every"] == 2
    assert {k: v for k, v in controller.ARMS.items() if k != "ref"} == {
        "rivals_1": {"n_rivals": 1}, "rivals_8": {"n_rivals": 8}, "snapshot_1": {"snapshot_every": 1}}
    assert controller.SEEDS == 100 and controller.FAMILY == 3


# AB-Q

def test_noise_free_table_holds_the_seed_means(rows, table):
    free = Table(plateau.noise_free_rows(rows))
    assert free.ids == table.ids and free.best_id == table.best_id
    cid = table.ids[7]
    assert free.true_value(cid) == pytest.approx(table.true_value(cid))
    epochs = [o.epochs_run for o in table.obs[cid].values()]
    assert free.obs[cid][0].epochs_run == math.floor(np.mean(epochs) + 0.5)
    assert free.obs[cid][0].val_curve[0] == pytest.approx(np.mean([o.val_curve[0] for o in table.obs[cid].values()]))
    assert len(free.obs[cid][0].val_curve) == free.obs[cid][0].epochs_run


def test_noise_free_regret_is_zero_for_the_best_config(rows):
    free = Table(plateau.noise_free_rows(rows))
    run = {"trace": [(30, free.best_id)]}
    assert plateau.curve(run, free, 1.0) == pytest.approx(np.zeros(100))


# AB-N

def test_cut_tables(rows, table):
    strict = Table(one_seed_bias.cut_rows(rows, "strict"))
    like = Table(one_seed_bias.cut_rows(rows, "etth1_like"))
    assert all(list(s) == [2021] for s in strict.obs.values())
    multi = [c for c, s in like.obs.items() if len(s) == 3]
    assert len(multi) == 100
    worst_kept = max(like.obs[c][2021].best for c in multi)
    assert sum(o[2021].best <= worst_kept for o in like.obs.values()) == 100
    assert math.isnan(strict.seed_sd())
    assert one_seed_bias.noise_for(strict, table, "strict") == pytest.approx(table.seed_sd())
    assert 0 < one_seed_bias.noise_for(like, table, "etth1_like") < 1


def test_heldout_value_leaves_out_the_seed_the_run_saw(rows, table):
    strict = Table(one_seed_bias.cut_rows(rows, "strict"))
    cid = table.ids[3]
    expected = np.mean([table.obs[cid][s].best for s in (2022, 2023)])
    assert one_seed_bias.heldout_on_full(cid, 5, strict, table) == pytest.approx(expected)
    seen = drawn_seed([2021, 2022, 2023], 5, cid)
    others = np.mean([o.best for s, o in table.obs[cid].items() if s != seen])
    assert one_seed_bias.heldout_on_full(cid, 5, table, table) == pytest.approx(others)


# AB-X

def test_rungs_are_whole_epochs():
    assert [external_hpo.rung(b) for b in (30 / 27, 30 / 9, 10.0, 30.0)] == [1, 3, 10, 30]


def test_forbidden_clauses_leave_exactly_the_feasible_set(space):
    pytest.importorskip("ConfigSpace")
    cs = external_hpo.configspace(space, True)
    cs.seed(0)
    assert all(space.to_id(external_hpo.choice_of(space, c)) is not None for c in cs.sample_configuration(300))
    assert len(list(cs.forbidden_clauses)) == 192 - 74


@pytest.mark.parametrize("name", external_hpo.NAMES)
def test_external_methods_respect_the_budget(name, table, space):
    pytest.importorskip("smac")
    pytest.importorskip("dehb")
    oracle = run_method(external_hpo.FACTORIES[name](), table, space, 450, seed=1)
    again = run_method(external_hpo.FACTORIES[name](), table, space, 450, seed=1)
    assert 0 < oracle.spent <= 450 and oracle.trace == again.trace and oracle.trace
    assert len({c[0] for c in oracle.charges}) == len(oracle.charged)


# AB-R, ST, RQ3

def test_referee_features_partition(table, space):
    cid = table.ids[0]
    both = referee.features(table, space, cid, 2, "both")
    assert referee.features(table, space, cid, 2, "config") + referee.features(table, space, cid, 2, "curves") == both
    assert len(referee.features(table, space, cid, 2, "curves")) == 4


def test_referee_draw_is_e2s(table):
    evaluate, train = referee.draw(table)
    assert len(evaluate) == 150 and len(train) == 1000 and not set(evaluate) & set(train)


def test_mad_sd_recovers_the_seed_sd(rows):
    rng = np.random.default_rng(3)
    noisy = []
    for r in rows:
        noisy.append({**r, "best_val_mse": 0.5 + rng.normal(0, 0.02)})
    assert robust.mad_sd(Table(noisy)) == pytest.approx(0.02, rel=0.08)


def test_probability_of_improvement_counts_ties_as_half():
    x, base = np.zeros((4, 1)), np.zeros((4, 1))
    assert robust.prob_better(x, base)[0] == 0.5
    assert robust.prob_better(x - 1, base)[0] == 1.0


def test_rq3_additive_table_has_no_interactions(table, space):
    class Flat(Table):
        pass

    flat = Flat.__new__(Flat)
    flat.ids = table.ids
    flat.obs = {c: {2021: None} for c in table.ids}
    flat._true = {c: space.choices[c]["n_layers"] + 2.0 * space.choices[c]["instance_norm"] for c in table.ids}
    result = rq3.interactions(flat, space)
    assert result["additive_r2"] == pytest.approx(1.0)
    assert max(result["interaction_increment"].values()) == pytest.approx(0.0, abs=1e-9)
    assert len(result["interaction_increment"]) == 28
    assert result["seed_noise_share_of_config_means"] is None and result["interaction_increment_by_seed"] is None


# AB-L calibration

def test_null_chain_skips_one_step_between_episodes():
    out = learning_null.chain([[1.0, 2.0, 3.0]], np.random.default_rng(0))
    steps = [s for s, _, _ in out]
    assert steps[:6] == [1, 2, 3, 5, 6, 7] and max(steps) <= 60
    assert [p for _, p, _ in out][:6] == [0, 1, 2, 0, 1, 2]


def test_sign_flip_p_is_exact():
    import itertools

    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=3)))
    assert learning_null.sign_flip_p(np.array([1.0, 1.0, 1.0]), signs) == pytest.approx(2 / 8)


def test_step_rewards_recover_marked_steps(rows, table, space):
    oracle = run_method(METHODS["random"](), table, space, 600, seed=2)
    run = {"seed": 2, "noise_sd": 0.0, "charges": [list(c) for c in oracle.charges], "steps": 2, "step_marks": [0, 4, 9]}
    rewards = learning_null.step_rewards(run, table)
    first = [-math.log(oracle.full_values[c[0]]) for c in oracle.charges[:4]]
    assert len(rewards) == 2 and rewards[0] == pytest.approx(np.mean(first))


# the Mac runner

def test_mac_sampler_draws_from_the_masked_softmax():
    torch = pytest.importorskip("torch")
    import llm_mps

    logits = torch.tensor([0.0, 1.0, 2.0, 50.0])
    generator = torch.Generator().manual_seed(0)
    draws = [llm_mps._draw(logits, [0, 2], generator) for _ in range(4000)]
    assert {t for t, _ in draws} == {0, 2}
    p2 = math.exp(2) / (1 + math.exp(2))
    assert np.mean([t == 2 for t, _ in draws]) == pytest.approx(p2, abs=0.03)
    assert next(lp for t, lp in draws if t == 2) == pytest.approx(math.log(p2), abs=1e-5)


def test_mac_runner_refuses_registered_item_names(monkeypatch):
    import llm_mps

    monkeypatch.setattr(sys, "argv", ["llm_mps.py", "prompted", "--dataset", "ILI", "--item", "ABL_P_ref"])
    with pytest.raises(SystemExit):
        llm_mps.main()


def test_mac_outputs_stay_out_of_the_e4_search_folder():
    import llm_mps

    assert "results/search" not in str(llm_mps.OUT) and llm_mps.CHECKPOINTS == (30, 60, 120)


def test_holdout_build_uses_two_seeds_and_scores_the_third(rows, table):
    search = Table(plateau.noise_free_rows([r for r in rows if int(r["seed"]) != 2021]))
    cid = table.ids[11]
    assert search.true_value(cid) == pytest.approx(np.mean([table.obs[cid][s].best for s in (2022, 2023)]))
    run = {"trace": [(30, search.best_id)], "seed": 0}
    curve = plateau.holdout_curve(run, search, table, 2021)
    assert curve[0] == pytest.approx(table.obs[search.best_id][2021].best - min(o[2021].best for o in table.obs.values()))
    assert len(curve) == 100


def test_heldout_share_is_one_for_three_seed_tables(table):
    assert common.heldout_share([{"trace": [(30, table.best_id)], "seed": 1}], table, 10) == 1.0


def test_incumbent_value_optimism_is_zero_without_bias(rows, table):
    strict = Table(one_seed_bias.cut_rows(rows, "strict"))
    run = {"trace": [(30, strict.best_id)], "seed": 2}
    reported, heldout, gap = one_seed_bias.score(run, strict, table, table.seed_sd())
    assert len(reported) == len(heldout) == len(gap) == 100
    assert heldout[0] == pytest.approx(gap[0] + reported[0] - (table.best_true - strict.best_true) / table.seed_sd())


def test_revin_parse_matches_every_config():
    for cid, config in configs_by_id().items():
        assert llm_tests.revin_off(cid) == (not config.instance_norm)


def test_policy_level_uses_policies_as_units():
    levels = {0: [1.0, 2.0] * 15}
    for step, shift in ((30, 1.0), (60, 1.1), (120, 1.2)):  # every policy the same shift, rising with steps
        levels[step] = [1.5 + shift + 0.01 * p for p in range(10)]
    out = llm_tests.policy_level(levels)
    assert out["trained_vs_untrained"]["n"] == [10, 30]
    assert out["trained_vs_untrained"]["mean"][0] == pytest.approx(1.5 + 1.1 + 0.045)
    assert out["dose"]["mean_rho"] == pytest.approx(1.0)
    assert out["dose"]["p_sign_flip"] == pytest.approx(2 / 1024)


def test_paired_gap_matches_the_same_seed():
    levels = {0: [1.0] * 30, 30: [2.0] * 10, 60: [2.0] * 10, 120: [2.0] * 10}
    out = llm_tests.paired(levels)
    assert out["policies"] == 10 and out["worse"] == 10
    assert out["gap"]["mean"] == pytest.approx(1.0)


def _levels(n, base, step=0.0):
    return [base + step * i for i in range(n)]


def test_registered_families_full_and_holm_sizes():
    prompted = {"ref": _levels(30, 1.0, 0.01), "anon": _levels(30, 1.2, 0.01), "repair": _levels(30, 0.9, 0.01),
                "0.5B": _levels(30, 1.5, 0.01), "3B": _levels(30, 0.8, 0.01)}
    transfer = {k: _levels(10, 2.0 + j, 0.01) for j, k in enumerate(("steps30", "ref", "steps120", "beta0", "beta01"))}
    out = llm_rtx.registered_families(prompted, transfer, aligned=True)
    assert set(out["AB-P"]["tests"]) == {"anon vs ref_local", "repair vs ref_local", "scale trend"} and not out["AB-P"]["missing"]
    assert set(out["AB-G"]["tests"]) == {"steps trend", "KL trend"} and not out["AB-G"]["missing"]
    scale = out["AB-P"]["tests"]["scale trend"]
    assert list(scale["levels"]) == ["0.5", "1.5", "3.0"] and scale["rho"] < 0  # 0.5B worst, 3B best in this fixture
    assert out["AB-G"]["tests"]["KL trend"]["levels"]["0.04"]["mean"] == pytest.approx(np.mean(transfer["ref"]))
    assert "exploratory_policy_level" in out["AB-G"]


def test_registered_families_missing_arms_keep_family_size():
    prompted = {"ref": _levels(30, 1.0, 0.01), "anon": None, "repair": None, "0.5B": _levels(30, 1.5, 0.01), "3B": _levels(30, 0.8, 0.01)}
    transfer = {"steps30": None, "ref": _levels(10, 2.0, 0.01), "steps120": None, "beta0": _levels(10, 1.0, 0.01), "beta01": _levels(10, 3.0, 0.01)}
    out = llm_rtx.registered_families(prompted, transfer, aligned=False)
    assert out["AB-P"]["missing"] == ["anon vs ref_local", "repair vs ref_local"]
    assert out["AB-G"]["missing"] == ["steps trend"] and "exploratory_policy_level" not in out["AB-G"]
    p = out["AB-P"]["tests"]["scale trend"]["p"]
    assert out["AB-P"]["tests"]["scale trend"]["p_holm"] == pytest.approx(min(1.0, 3 * p))  # alone, it is the smallest of 3
    k = out["AB-G"]["tests"]["KL trend"]
    assert k["p_holm"] == pytest.approx(min(1.0, 2 * k["p"]))


def test_completeness_rules():
    runs = [{"method": "m", "seed": s} for s in range(30)]
    assert llm_rtx.prompted_complete(runs, "m") and not llm_rtx.prompted_complete(runs[:29], "m")
    assert not llm_rtx.prompted_complete(runs, "other")
    from leaguetst.architect.runner import ON_POLICY_STOP
    errors = [{"error": f"x {ON_POLICY_STOP} y", "run_names": ["grpo_league_ETTh1_seed107"]}, {"error": "out of memory", "run_names": ["grpo_league_ETTh1_seed101"]}]
    assert llm_rtx.stopped_seeds(errors) == {7}
    deployed = [{"method": llm_rtx.TRANSFER_METHOD, "seed": s} for s in range(10) if s != 7]
    assert llm_rtx.transfer_complete(deployed, {7}) and not llm_rtx.transfer_complete(deployed, set())
    assert not llm_rtx.transfer_complete(deployed + [{"method": llm_rtx.TRANSFER_METHOD, "seed": 7}], {7})


def test_rtx_source_prefers_the_working_tree(tmp_path, monkeypatch):
    folder = tmp_path / "results/ablations/rtx/ABL_P_ref_local/ILI_T24"
    folder.mkdir(parents=True)
    (folder / "qwen_prompted_1.5b_local_runs.jsonl").write_text('{"method": "m", "seed": 0}\n')
    monkeypatch.setattr(llm_rtx, "ROOT", tmp_path)
    src = llm_rtx.RtxSource(ref="no-such-ref")
    assert src.commit is None
    assert src.runs("ABL_P_ref_local", "ILI_T24") == [{"method": "m", "seed": 0}]
    assert src.files[0]["source"] == "working tree" and len(src.files[0]["sha256"]) == 64
    assert src.runs("ABL_P_3b_local", "ILI_T24") == []


def test_registered_functions_are_unchanged_since_ab4():
    """AB4 registers spearman_trend (with aucs, policy_level, N_PERM) as committed at 5abbd20; the file may grow around them."""
    import subprocess

    try:
        old = subprocess.run(["git", "show", "5abbd20:scripts/ablations/llm_tests.py"], cwd=ROOT, capture_output=True, check=True, text=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("commit 5abbd20 not available")
    import ast

    old_defs = {n.name: ast.get_source_segment(old, n) for n in ast.parse(old).body if isinstance(n, ast.FunctionDef)}
    for name in ("spearman_trend", "aucs", "policy_level"):
        assert inspect.getsource(getattr(llm_tests, name)).rstrip() == old_defs[name].rstrip(), name
    assert "N_PERM = 100_000" in old and llm_tests.N_PERM == 100_000


class _FakeSource:
    """Stands in for RtxSource: every run commit descends from the registration and has the registered launcher."""

    def __init__(self, ok=True):
        self.ok, self.files, self.commit, self.ref = ok, [], None, "fake"

    def descends(self, run_hash, registered):
        return self.ok

    def launcher_sha256(self, run_hash):
        return llm_rtx.LAUNCHER_SHA256 if self.ok else "0" * 64

    def frozen_ok(self, run_hash):
        return self.ok

    def run_path_ok(self, run_hash):
        return self.ok

    def _read(self, rel):
        return None


def _env(revision=None, git="a" * 40, backend="local"):
    return {"git_hash": git, "model_revision": revision or llm_rtx.REVISIONS["1.5B"], "backend": backend, "per_gpu": 1, "gpu_name": "RTX"}


def _run(method, seed, revision=None, git="a" * 40, backend="local"):
    return {"method": method, "seed": seed, "env": _env(revision, git, backend)}


def test_check_runs_flags_revision_order_launcher_and_duplicates():
    rev = llm_rtx.REVISIONS["1.5B"]
    check = lambda src, runs, item="ABL_P_ref_local", revision=rev, method="m", frozen=False: llm_rtx.check_runs(src, item, runs, revision, method, frozen)
    runs = [_run("m", s) for s in range(30)]
    assert check(_FakeSource(), runs) == []
    assert any("revisions" in p for p in check(_FakeSource(), runs, "ABL_P_3b_local", llm_rtx.REVISIONS["3B"]))
    assert any("does not descend" in p for p in check(_FakeSource(ok=False), runs))
    assert any("duplicate" in p for p in check(_FakeSource(), runs + runs[:1]))
    assert not llm_rtx.prompted_complete(runs + runs[:1], "m")
    assert any("dirty" in p for p in check(_FakeSource(), [_run("m", s, git="a" * 40 + "-dirty") for s in range(30)]))
    assert any("methods" in p for p in check(_FakeSource(), runs + [_run("wrong", 0)]))
    assert any("backend" in p for p in check(_FakeSource(), [_run("m", s, backend="modal") for s in range(30)]))


def test_check_training_matches_the_item_settings():
    def rec(seed, steps=60, beta=0.04):
        return {"job": {"seed": seed, "steps": steps, "beta": beta, "lr": 1e-4, "rivals": "league", "dataset": "ETTh1",
                        "revision": llm_rtx.REVISIONS["1.5B"], "run_name": f"grpo_league_ETTh1_seed{seed}"}}

    good = [rec(100 + s) for s in range(10)]
    assert llm_rtx.check_training(good, 60, 0.04, set()) == []
    assert llm_rtx.check_training(good, 30, 0.04, set())  # wrong steps for steps30
    assert llm_rtx.check_training(good, 60, 0.1, set())  # wrong beta for beta01
    assert llm_rtx.check_training(good[:9], 60, 0.04, {9}) == []  # a stopped policy has no record
    assert llm_rtx.check_training(good[:9], 60, 0.04, set())


def test_finished_in_time_uses_queue_done_then_commit_time():
    from datetime import datetime

    deadline = datetime.fromisoformat(llm_rtx.DEADLINE)
    assert llm_rtx.finished_in_time("x", [], {"x": "2026-11-28T20:00:00-05:00"}, deadline) is True
    assert llm_rtx.finished_in_time("x", [], {"x": "2026-11-29T00:30:00-05:00"}, deadline) is False
    assert llm_rtx.finished_in_time("x", [{"last_commit_time": "2026-11-27T10:00:00-05:00"}], {}, deadline) is True
    assert llm_rtx.finished_in_time("x", [{"last_commit_time": None}], {}, deadline) is None


def _fake_llm(final: bool) -> dict:
    trend = {"rho": 0.1, "p": 0.4, "n": 90, "p_holm": 1.0, "reject": False,
             "levels": {k: {"mean": 1.0, "low": 0.9, "high": 1.1, "n": 30, "sd": 0.1, "median": 1.0} for k in ("0.5", "1.5", "3.0")}}
    test = {"n": [30, 30], "mean": [1.1, 1.0], "diff": 0.1, "low": -0.1, "high": 0.3, "p": 0.3, "p_holm": 0.9, "reject": False, "detectable_80": 0.5}
    p_tests = {"scale trend": trend, **({"anon vs ref_local": test, "repair vs ref_local": test} if final else {})}
    g_tests = {"KL trend": {**trend, "n": 30}, **({"steps trend": {**trend, "n": 60}} if final else {})}
    status = {"prompted": {"ref": {"item": "ABL_P_ref_local", "searches": 30, "gpu": ["RTX"], "complete": True, "problems": []}},
              "transfer": {"ref": {"item": "ABL_G_ref_local", "deployed": 10, "stopped": [], "gpu": ["RTX"], "complete": True, "problems": [],
                                   "training": {"policies": 10, "onpolicy_mean_max": 0.004, "errors": []}}}}
    reasons = {"anon vs ref_local": "ABL_P_anon_local: pending (AB4 running)", "repair vs ref_local": "ABL_P_repair_local: pending (AB4 running)",
               "steps trend": "ABL_G_steps30_local: pending (AB4 running)"}
    return {"provenance": {"script": "scripts/ablations/llm_rtx.py", "git_hash": "a" * 40, "script_sha256": "b" * 64},
            "registered": {"deadline": "2026-11-28T23:59:00-05:00", "computed_at": "2026-11-27T09:00:00-05:00",
                           "source": {"ref": "origin/x", "commit": "c" * 40, "tip": "c" * 40, "tip_time": "t", "fetch_time": "2026-11-26T19:40:01-05:00",
                                      "pinned_is_tip": True, "files": [], "ab2_manifest_matches": {"a": True}},
                           "final": final, "provisional_reasons": [] if final else ["some arms are still running (AB4)"], "status": status, "descriptive": {},
                           "families": {"AB-P": {"tests": p_tests, "missing": [] if final else ["anon vs ref_local", "repair vs ref_local"],
                                                 "missing_reasons": reasons},
                                        "AB-G": {"tests": g_tests, "missing": [] if final else ["steps trend"], "missing_reasons": reasons}}},
            "mps": {"AB-P": {"tests": {}}, "AB-G": {"tests": {}}}}


@pytest.mark.parametrize("final", [False, True])
def test_report_renders_registered_section(monkeypatch, final):
    import importlib.util

    spec = importlib.util.spec_from_file_location("ablations_report", ROOT / "scripts" / "ablations" / "report.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)  # by path: scripts/report.py is also importable as "report"
    monkeypatch.setattr(report, "load", lambda name: _fake_llm(final) if name == "LLM-rtx" else None)
    text = "\n".join(report.registered_llm())
    assert ("Status: complete" in text) == final and ("Status: provisional" in text) != final and ("provisional" in text) != final
    assert "scale trend" in text and "KL trend" in text and "positive rho means a higher (worse) AUC" in text
    assert ("pending" in text) != final
    assert "Training (RTX transfer items): ABL_G_ref_local 10 policies" in text
    assert "Not the result of record" in text and "LLM-registered.json" in text
    # review B1 to B11 and results review R15: named amendments, both deadlines, the scope sentences, no "final" label, not verified at a fake pin
    assert "Soumitra's AB4 (15db163" in text and "Diya's AB4 (2ab2996" in text and "28 Nov 23:59 ET" in text
    assert report.RULE6 in text and report.SCOPE_SHORT in text and report.SCOPE not in text and "Status: final" not in text  # the full scope sentence is in the header only
    assert "Not verified" in text and "Welch t 95%, unadjusted" in text
    assert "Source: scripts/ablations/llm_rtx.py" in text


def test_by_level_sorts_numerically():
    import importlib.util

    spec = importlib.util.spec_from_file_location("ablations_report", ROOT / "scripts" / "ablations" / "report.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    test = {"levels": {"0": {"mean": 1.0}, "120": {"mean": 4.0}, "30": {"mean": 2.0}, "60": {"mean": 3.0}}}
    assert [k for k, _ in report.by_level(test)] == ["0", "30", "60", "120"]


def test_step_reading_follows_ab4_rule():
    import importlib.util

    spec = importlib.util.spec_from_file_location("ablations_report", ROOT / "scripts" / "ablations" / "report.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    up, flat = {"rho": 0.3}, {"p": 0.5}
    assert "read as a dose-response" in report.step_reading(up, flat, {"mean_rho": 0.4, "p_sign_flip": 0.01})
    assert "neither" in report.step_reading(up, flat, {"mean_rho": -0.4, "p_sign_flip": 0.01})  # wrong sign
    worse = report.step_reading(up, {"p": 0.01, "diff": 1.5, "low": 1.2, "high": 1.9}, {"mean_rho": 0.4, "p_sign_flip": 0.2})
    assert "differ from the untrained" in worse and "worse by +1.50 SD [+1.20, +1.90]" in worse
    assert "neither" in report.step_reading(None, flat, {"mean_rho": 0.4, "p_sign_flip": 0.01})  # no registered trend



def test_rtx_source_reads_git_and_stops_on_a_differing_copy(tmp_path, monkeypatch):
    import subprocess

    rel = "results/ablations/rtx/ABL_P_ref_local/ILI_T24/qwen_prompted_1.5b_local_runs.jsonl"
    (tmp_path / rel).parent.mkdir(parents=True)
    (tmp_path / rel).write_text('{"method": "m", "seed": 1}\n')
    git = lambda *a: subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True, text=True).stdout.strip()
    git("init", "-q")
    git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "x")
    commit = git("rev-parse", "HEAD")
    (tmp_path / rel).unlink()
    monkeypatch.setattr(llm_rtx, "ROOT", tmp_path)
    src = llm_rtx.RtxSource(ref=commit)
    assert src.commit == commit and src.runs("ABL_P_ref_local", "ILI_T24") == [{"method": "m", "seed": 1}]
    assert src.files[0]["source"] == "git" and src.files[0]["commit"] == commit and src.files[0]["last_commit_time"]
    (tmp_path / rel).write_text('{"method": "m", "seed": 2}\n')
    with pytest.raises(SystemExit):
        llm_rtx.RtxSource(ref=commit).runs("ABL_P_ref_local", "ILI_T24")


class _FakeRtx:
    """A whole RTX branch in memory: AB2 arms complete, AB4 arms absent unless given."""

    def __init__(self, with_ab4=False, manifest_ok=True, bad_method_item=None, tip_ok=True, done_lines=True,
                 commit_time="2026-11-25T03:00:00-05:00", fetch_time="2026-11-29T08:00:00-05:00"):
        import hashlib

        self.files, self.commit, self.ref = [], "c" * 40, "fake"
        self.tip = self.commit if tip_ok else "d" * 40
        self.tip_time, self.fetch_time, self.commit_time = "2026-11-26T01:38:00-05:00", fetch_time, commit_time
        self.arm_runs, self.table_rows, self.data, done = {}, {}, {}, []
        for arm, (item, method) in llm_rtx.PROMPTED.items():
            if llm_rtx.ITEM_AMENDMENT[item] == "AB4" and not with_ab4:
                continue
            m = "wrong" if item == bad_method_item else method
            self.arm_runs[(item, "ILI_T24")] = [{"method": m, "seed": s, "env": _env(llm_rtx.REVISIONS[llm_rtx.PROMPTED_MODEL[arm]])} for s in range(30)]
            done.append(f"2026-11-25T01:00:00-05:00 DONE {item.lower()}_ILI rc=0")
        for arm, item in llm_rtx.TRANSFER.items():
            if llm_rtx.ITEM_AMENDMENT[item] == "AB4" and not with_ab4:
                continue
            steps, beta = llm_rtx.TRANSFER_JOB[arm]
            self.arm_runs[(item, "ILI_T24")] = [{"method": llm_rtx.TRANSFER_METHOD, "seed": s, "env": _env()} for s in range(10)]
            # as on the real branch: AB2 left training logs in results/runs/, AB4's queue copies them to results/ablations/rtx/
            where = llm_rtx.RTX_DIR if llm_rtx.ITEM_AMENDMENT[item] == "AB4" else "results/runs"
            self.table_rows[f"{where}/{item}/ILI_T24/training.jsonl"] = [
                {"job": {"seed": 100 + s, "steps": steps, "beta": beta, "lr": 1e-4, "rivals": "league", "dataset": "ETTh1",
                         "revision": llm_rtx.REVISIONS["1.5B"], "run_name": f"grpo_league_ETTh1_seed{100 + s}"},
                 "env": _env(), "log": [{"onpolicy_mean": 0.001, "unique_rate": 1.0}], "seconds": 60.0} for s in range(10)]
            done.append(f"2026-11-25T02:00:00-05:00 DONE {item.lower()} rc=0")
        self.data["results/logs/l4_queue_status.txt"] = "\n".join(done if done_lines else []).encode()
        paths = [f"results/ablations/rtx/X{i}/f.jsonl" for i in range(9)]
        for path in paths:
            self.data[path] = path.encode()
        lines = [f"{hashlib.sha256(p.encode()).hexdigest() if manifest_ok or i else '0' * 64}  {p}" for i, p in enumerate(paths)]
        self.data[f"{llm_rtx.RTX_DIR}/AB2_move.sha256"] = "\n".join(lines).encode()

    def _read(self, rel):
        return self.data.get(rel)

    def runs(self, item, setting_dir):
        runs = self.arm_runs.get((item, setting_dir), [])
        if runs:
            self.files.append({"path": f"{llm_rtx.RTX_DIR}/{item}/{setting_dir}/x_runs.jsonl", "last_commit_time": self.commit_time})
        return runs

    def rows(self, rel):
        rows = self.table_rows.get(rel, [])
        if rows:
            self.files.append({"path": rel, "last_commit_time": self.commit_time})
        return rows

    def descends(self, run_hash, registered):
        return True

    def launcher_sha256(self, run_hash):
        return llm_rtx.LAUNCHER_SHA256

    def frozen_ok(self, run_hash):
        return True

    def run_path_ok(self, run_hash):
        return True


def test_item_rows_reads_either_layout_and_stops_on_differing_copies():
    item = "ABL_G_steps30_local"
    rtx, runs = f"{llm_rtx.RTX_DIR}/{item}/ILI_T24/training.jsonl", f"results/runs/{item}/ILI_T24/training.jsonl"

    class Src:
        def __init__(self, table):
            self.table = table

        def rows(self, rel):
            return self.table.get(rel, [])

    assert llm_rtx.item_rows(Src({rtx: [{"a": 1}]}), item, "training.jsonl") == [{"a": 1}]
    assert llm_rtx.item_rows(Src({runs: [{"a": 2}]}), item, "training.jsonl") == [{"a": 2}]
    assert llm_rtx.item_rows(Src({rtx: [{"a": 1}], runs: [{"a": 1}]}), item, "training.jsonl") == [{"a": 1}]
    assert llm_rtx.item_rows(Src({}), item, "training.jsonl") == []
    with pytest.raises(SystemExit):
        llm_rtx.item_rows(Src({rtx: [{"a": 1}], runs: [{"a": 2}]}), item, "training.jsonl")


@pytest.fixture
def quiet_registered(monkeypatch):
    monkeypatch.setattr(llm_rtx, "aucs", lambda runs, table, method: [0.01 * int(r["seed"]) + len(method) * 0.1 for r in sorted(runs, key=lambda r: r["seed"])])
    monkeypatch.setattr(llm_rtx, "diagnostics", lambda runs: {})
    monkeypatch.setattr(llm_rtx, "rtx_descriptive", lambda *a: {})
    monkeypatch.setattr(llm_tests, "N_PERM", 200)


def _at(stamp):
    from datetime import datetime

    return datetime.fromisoformat(stamp)


def test_registered_source_before_deadline_is_provisional(quiet_registered):
    out = llm_rtx.registered_source(None, None, now=_at("2026-11-26T12:00:00-05:00"), src=_FakeRtx())
    fam = out["families"]
    assert set(fam["AB-P"]["tests"]) == {"scale trend"} and set(fam["AB-G"]["tests"]) == {"KL trend"}
    assert "pending" in fam["AB-P"]["missing_reasons"]["anon vs ref_local"] and "pending" in fam["AB-G"]["missing_reasons"]["steps trend"]
    assert out["final"] is False and out["queue_done_times"]["abl_g_ref_local"].startswith("2026-11-25")


def test_registered_source_after_deadline_marks_missing_as_not_run(quiet_registered):
    out = llm_rtx.registered_source(None, None, now=_at("2026-11-29T09:00:00-05:00"), src=_FakeRtx())
    assert out["final"] is True
    assert "not run" in out["families"]["AB-P"]["missing_reasons"]["repair vs ref_local"]
    stale = llm_rtx.registered_source(None, None, now=_at("2026-11-29T09:00:00-05:00"), src=_FakeRtx(tip_ok=False))
    assert stale["final"] is False and any("not the local tip" in r for r in stale["provisional_reasons"])
    unfetched = llm_rtx.registered_source(None, None, now=_at("2026-11-29T09:00:00-05:00"), src=_FakeRtx(fetch_time="2026-11-28T10:00:00-05:00"))
    assert unfetched["final"] is False and any("not fetched" in r for r in unfetched["provisional_reasons"])


def test_fetch_time_counts_only_a_fetch_of_the_teammate_branch(tmp_path):
    head = tmp_path / "FETCH_HEAD"
    tip = "a" * 40
    head.write_text(f"{'b' * 40}\tnot-for-merge\tbranch 'main' of https://example.invalid/repo\n")
    assert llm_rtx.fetch_time_of(head, tip) is None  # only main was fetched
    head.write_text(f"{'b' * 40}\tnot-for-merge\tbranch 'main' of https://example.invalid/repo\n"
                    f"{tip}\tnot-for-merge\tbranch 'soumitra-leg2' of https://example.invalid/repo\n")
    assert llm_rtx.fetch_time_of(head, tip) is not None
    assert llm_rtx.fetch_time_of(head, "c" * 40) is None  # listed, but not at the local tip


def test_finished_in_time_falls_back_to_commit_times_by_path(quiet_registered):
    late = _at("2026-11-29T09:00:00-05:00")
    early = llm_rtx.registered_source(None, None, now=late, src=_FakeRtx(done_lines=False))
    assert "scale trend" in early["families"]["AB-P"]["tests"]  # AB2 arms committed on 25 Nov count as finished
    after = llm_rtx.registered_source(None, None, now=late, src=_FakeRtx(done_lines=False, commit_time="2026-11-29T01:00:00-05:00"))
    assert "scale trend" in after["families"]["AB-P"]["missing"]
    assert "not shown to have finished" in after["families"]["AB-P"]["missing_reasons"]["scale trend"]


def test_frozen_check_uses_the_fixed_manifest(tmp_path, monkeypatch):
    import hashlib
    import subprocess

    git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a], cwd=tmp_path,
                                    check=True, capture_output=True, text=True).stdout.strip()
    git("init", "-q")
    names = [f"f{i}.py" for i in range(10)]
    for n in names:
        (tmp_path / n).write_text(n)
    write_manifest = lambda: (tmp_path / "docs").mkdir(exist_ok=True) or (tmp_path / "docs/e4_rerun.sha256").write_text(
        "".join(f"{hashlib.sha256((tmp_path / n).read_bytes()).hexdigest()}  {n}\n" for n in names))
    write_manifest()
    git("add", ".")
    git("commit", "-q", "-m", "registered")
    first = git("rev-parse", "HEAD")
    (tmp_path / "f3.py").write_text("changed")
    write_manifest()  # the run commit edits a frozen file and its digest line together
    git("commit", "-q", "-am", "edit")
    second = git("rev-parse", "HEAD")
    monkeypatch.setattr(llm_rtx, "ROOT", tmp_path)
    monkeypatch.setattr(llm_rtx, "E4_MANIFEST_COMMIT", first)
    src = llm_rtx.RtxSource(ref=first)
    assert src.frozen_ok(first) and not src.frozen_ok(second)


def test_registered_source_complete_and_with_a_failing_arm(quiet_registered):
    out = llm_rtx.registered_source(None, None, now=_at("2026-11-27T09:00:00-05:00"), src=_FakeRtx(with_ab4=True))
    assert out["final"] is True and not out["families"]["AB-P"]["missing"] and not out["families"]["AB-G"]["missing"]
    assert "exploratory_policy_level" in out["families"]["AB-G"]
    bad = llm_rtx.registered_source(None, None, now=_at("2026-11-26T12:00:00-05:00"), src=_FakeRtx(bad_method_item="ABL_P_3b_local"))
    assert "scale trend" in bad["families"]["AB-P"]["missing"]
    assert "failed checks" in bad["families"]["AB-P"]["missing_reasons"]["scale trend"]


def test_registered_source_stops_on_a_manifest_mismatch(quiet_registered):
    with pytest.raises(SystemExit):
        llm_rtx.registered_source(None, None, now=_at("2026-11-26T12:00:00-05:00"), src=_FakeRtx(manifest_ok=False))


def test_llm_rtx_is_a_verbatim_move_and_llm_tests_matches_main():
    """26 Nov: the RTX code moved from llm_tests.py (523ae42) to llm_rtx.py unchanged, and llm_tests.py is the
    version Diya's AB4 on main pins for llm_registered.py."""
    import ast
    import hashlib
    import subprocess

    assert hashlib.sha256((ROOT / "scripts/ablations/llm_tests.py").read_bytes()).hexdigest() == \
        "08c72a4c46dded669ebff913a45887ffe215caed24d10005fd27f808b34e9239"
    try:
        old = subprocess.run(["git", "show", "523ae42:scripts/ablations/llm_tests.py"], cwd=ROOT, capture_output=True, check=True, text=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("523ae42 not in this clone")

    def defs(src):
        out = {}
        for n in ast.parse(src).body:
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                out[n.name] = ast.dump(n)
            elif isinstance(n, ast.Assign) and all(isinstance(x, ast.Name) for x in n.targets):
                out[",".join(x.id for x in n.targets)] = ast.dump(n)
        return out

    # llm_rtx.py as committed in the move (943d893): later commits add to it (26 Nov, review B1, B6, B19), so the
    # working tree is not the moved file; the move itself is what this test proves verbatim.
    try:
        moved_file = subprocess.run(["git", "show", "943d893:scripts/ablations/llm_rtx.py"], cwd=ROOT, capture_output=True, check=True, text=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("943d893 not in this clone")
    before, after = defs(old), defs(moved_file)
    moved = [name for name in after if name != "main"]
    assert len(moved) > 30
    assert all(after[name] == before[name] for name in moved), [name for name in moved if after[name] != before.get(name)]


def test_llm_vs_baselines_lists_the_required_baselines_and_orders_seeds():
    import llm_vs_baselines

    assert list(llm_vs_baselines.BASELINES)[:4] == ["random", "regularized evolution", "TPE", "ASHA"]  # RQ1
    assert {"warm-started TPE from ETTh1 (E4)", "portfolio from ETTh1 (E4)"} <= set(llm_vs_baselines.BASELINES)  # E4 controls
    runs = [{"method": "m", "seed": s} for s in (2, 0, 1)]
    original = llm_vs_baselines.by_seed
    try:
        llm_vs_baselines.by_seed = lambda rs, method, table: {int(r["seed"]): float(r["seed"]) for r in rs if r["method"] == method}
        assert llm_vs_baselines.values(runs, "m", None) == [0.0, 1.0, 2.0]
    finally:
        llm_vs_baselines.by_seed = original


# Added 26 Nov, after the AB2 and AB4 results were seen (area-chair review B1, B7, B19): checks and descriptive blocks

def test_run_path_check_compares_with_ab2(tmp_path, monkeypatch):
    import subprocess

    git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a], cwd=tmp_path,
                                    check=True, capture_output=True, text=True).stdout.strip()
    git("init", "-q")
    (tmp_path / "leaguetst").mkdir()
    (tmp_path / "scripts").mkdir()
    (tmp_path / "leaguetst/a.py").write_text("a")
    (tmp_path / "scripts/llm_local.py").write_text("b")
    (tmp_path / "requirements-llm.txt").write_text("c")
    (tmp_path / "notes.md").write_text("x")
    git("add", ".")
    git("commit", "-q", "-m", "ab2")
    first = git("rev-parse", "HEAD")
    (tmp_path / "notes.md").write_text("y")
    git("commit", "-q", "-am", "docs only")
    docs_only = git("rev-parse", "HEAD")
    (tmp_path / "leaguetst/a.py").write_text("changed")
    git("commit", "-q", "-am", "code")
    code = git("rev-parse", "HEAD")
    monkeypatch.setattr(llm_rtx, "ROOT", tmp_path)
    monkeypatch.setitem(llm_rtx.REGISTERED_AT, "AB2", first)
    src = llm_rtx.RtxSource(ref=first)
    assert src.run_path_ok(first) and src.run_path_ok(docs_only) and not src.run_path_ok(code)
    assert not src.run_path_ok("0" * 40)  # unknown commit


def test_check_runs_flags_a_differing_run_path():
    class NoRunPath(_FakeSource):
        def run_path_ok(self, run_hash):
            return False

    runs = [_run("m", s) for s in range(30)]
    problems = llm_rtx.check_runs(NoRunPath(), "ABL_P_ref_local", runs, llm_rtx.REVISIONS["1.5B"], "m", False)
    assert any("run-path" in p and "c2dda8d" in p for p in problems)
    assert llm_rtx.check_runs(_FakeSource(), "ABL_P_ref_local", runs, llm_rtx.REVISIONS["1.5B"], "m", False) == []


def test_queue_events_keep_every_line_but_start():
    lines = ["2026-11-26T01:32:52-05:00 QUEUE_START git abc", "2026-11-26T01:32:52-05:00 START x log=y",
             "2026-11-26T02:09:35-05:00 DONE abl_p_anon_local_ILI rc=0",
             "2026-11-26T05:21:14-05:00 INTERRUPTED abl_p_anon_local_ETTh1: laptop shut down", "2026-11-26T18:25:15-05:00 QUEUE_END"]

    class Src:
        def _read(self, rel):
            return "\n".join(lines).encode() if rel.endswith("ab4_queue_status.txt") else None

    events = llm_rtx.queue_events(Src())
    assert [e["event"] for e in events] == ["QUEUE_START", "DONE", "INTERRUPTED", "QUEUE_END"]
    assert events[0]["detail"] == "git abc" and events[1]["name"] == "abl_p_anon_local_ILI" and events[1]["detail"] == "rc=0"
    assert events[2]["name"] == "abl_p_anon_local_ETTh1" and events[2]["detail"] == "laptop shut down"


def test_disclosure_is_quoted_verbatim():
    text = 'x\n* Report disclosure, fixed now: "The RTX arms were registered\n  on 26 Nov (AB4), after one author\n  had analysed runs."\n* next'
    assert llm_rtx.disclosure(text) == "The RTX arms were registered on 26 Nov (AB4), after one author had analysed runs."
    assert llm_rtx.disclosure("no such sentence") is None and llm_rtx.disclosure(None) is None
    import subprocess

    try:
        real = subprocess.run(["git", "show", f"{llm_rtx.MAIN_AB4}:docs/prereg_ablations.md"], cwd=ROOT, capture_output=True, check=True, text=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("Diya's AB4 commit not in this clone")
    quoted = llm_rtx.disclosure(real)
    assert quoted.startswith("The RTX AB-P and AB-G arms were registered on 26 Nov (AB4), after one author had analysed")
    assert quoted.endswith("The Mac runs are exploratory and never pooled.")


def test_registered_source_records_done_times_and_commits(quiet_registered):
    out = llm_rtx.registered_source(None, None, now=_at("2026-11-27T09:00:00-05:00"), src=_FakeRtx(with_ab4=True))
    ref = out["status"]["prompted"]["ref"]
    assert ref["done_time"] == "2026-11-25T01:00:00-05:00" and ref["amendment"] == "AB2" and ref["commits"] == ["a" * 40]
    st = out["status"]["transfer"]["steps30"]
    assert st["done_time"] == "2026-11-25T02:00:00-05:00" and st["amendment"] == "AB4" and st["training_commits"] == ["a" * 40]


def test_t_based_detectable_is_larger_than_the_registered_normal_one():
    from scipy.stats import t as student_t

    normal = common.detectable(1.0, 10, 1.0, 10, 6)
    t_based = power.detectable_t(1.0, 10, 1.0, 10, 6)
    assert t_based == pytest.approx((student_t.ppf(1 - 0.05 / 12, 18) + student_t.ppf(0.8, 18)) * math.sqrt(0.2), rel=1e-9)
    assert t_based > normal
    r = power.row("x", [0.0, 1.0, 2.0, 3.0, 4.0] * 2, [1.0, 2.0, 3.0] * 10, 6, "u")
    assert r["detectable_80"] == pytest.approx(common.detectable(np.std([0.0, 1.0, 2.0, 3.0, 4.0] * 2, ddof=1), 10, np.std([1.0, 2.0, 3.0] * 10, ddof=1), 30, 6))
    assert r["t_ratio"] == pytest.approx(r["detectable_80_t"] / r["detectable_80"]) and r["t_ratio"] > 1
    assert power.detectable_t(0.0, 10, 0.0, 10, 1) is None


def test_compute_sums_records_and_queue_wall_clock():
    import compute

    runs = [{"method": "m", "spent": 3000, "seconds": 10.0, "env": {"gpu_name": "A"}}, {"method": "m", "spent": 2990, "seconds": 20.0, "gpu": "B"},
            {"method": "cpu", "spent": 3000}]
    rows = compute.search_rows("E3 x", runs, None, "ILI_T24")
    m = next(r for r in rows if r["arm"] == "E3 x: m")
    assert m["machine"] == "Modal" and m["target_epochs"] == 5990 and m["seconds"] == 30.0 and m["cards"] == {"A": 1, "B": 1}
    cpu = next(r for r in rows if r["arm"] == "E3 x: cpu")
    assert cpu["machine"] == "CPU replay" and cpu["seconds"] is None and cpu["cards"] == {compute.NOT_RECORDED: 1}
    training = compute.group([{"training_epochs": 100, "seconds": 5.0, "gpu": "A"}], "training")
    assert training["source_epochs"] == 100 and "target_epochs" not in training
    assert compute.totals(rows + [{"machine": "Modal", "kind": "training", **training}]) == [
        {"machine": "Modal", "card": "A", "kind": "search", "seconds": 10.0, "hours": 10.0 / 3600},
        {"machine": "Modal", "card": "A", "kind": "training", "seconds": 5.0, "hours": 5.0 / 3600},
        {"machine": "Modal", "card": "B", "kind": "search", "seconds": 20.0, "hours": 20.0 / 3600}]
    lines = ["2026-11-26T04:01:31-05:00 START a log=x", "2026-11-26T05:21:14-05:00 INTERRUPTED a: shut down",
             "2026-11-26T05:21:14-05:00 START a log=y", "2026-11-26T05:36:50-05:00 DONE a rc=0"]
    q = compute.queue_wall_clock(lines)
    assert [x["outcome"] for x in q] == ["INTERRUPTED", "DONE rc=0"] and q[0]["seconds"] == 4783.0 and q[1]["seconds"] == 936.0


def test_programme_holm_uses_the_registered_sizes_and_keeps_family_decisions():
    import programme_holm

    t = lambda p, ph, r: {"p": p, "p_holm": ph, "reject": r}
    families = {"AB-C": {"a": t(0.3, 0.9, False)}, "AB-X": {}, "AB-P": {"anon vs ref_local": t(0.0073, 0.0145, True), "scale trend": t(3e-5, 9e-5, True)},
                "AB-G": {"steps trend": t(1e-5, 2e-5, True)}, "AB-L": {"x": t(0.0156, 0.031, True)}}
    out = programme_holm.programme(families)
    assert out["size"] == 13 and out["tests_with_p"] == 5
    row = {r["test"]: r for r in out["rows"]}
    assert row["steps trend"]["programme_p_holm"] == pytest.approx(13e-5) and row["steps trend"]["programme_reject"]
    assert row["scale trend"]["programme_p_holm"] == pytest.approx(12 * 3e-5)
    assert row["anon vs ref_local"]["programme_p_holm"] == pytest.approx(11 * 0.0073) and not row["anon vs ref_local"]["programme_reject"]
    assert row["anon vs ref_local"]["family_reject"]  # the registered decision is kept beside it
    assert out["tests_sharing_ABL_P_ref_local"] == ["AB-G: steps trend", "AB-P: anon vs ref_local", "AB-P: scale trend"]


def _report():
    import importlib.util

    spec = importlib.util.spec_from_file_location("ablations_report", ROOT / "scripts" / "ablations" / "report.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    return report


def test_report_times_and_verification_guard():
    report = _report()
    assert report.et("2026-11-26T17:21:57-05:00") == "26 Nov 17:21 ET" and report.et(None) == "not recorded"
    fams = {"AB-P": {"tests": {}, "missing": []}}
    g = {"source": {"commit": report.VERIFIED_PIN}, "families": fams}
    assert not report.verified(g)  # same pin, other families
    assert "Not verified" in report.verification_text(g)


def test_report_rerun_note_and_ab5_correction(monkeypatch):
    report = _report()
    t = lambda p, ph, r: {"p": p, "p_holm": ph, "reject": r}
    first = {"provenance": {"git_hash": "a692f0e" + "0" * 33},
             "registered": {"families": {"AB-P": {"tests": {"anon vs ref_local": t(0.007, 0.014, True)}, "missing": []},
                                         "AB-G": {"tests": {"KL trend": t(0.37, 0.75, False)}, "missing": ["steps trend"], "missing_reasons": {"steps trend": "failed checks"}}}}}
    now = {"registered": {"families": {"AB-P": {"tests": {"anon vs ref_local": t(0.007, 0.014, True)}, "missing": []},
                                       "AB-G": {"tests": {"KL trend": t(0.37, 0.37, False), "steps trend": t(1e-5, 2e-5, True)}, "missing": []}},
                          "timeline": {"commits": [{"commit": "510633d" + "0" * 33, "time": "2026-11-26T17:12:11-05:00", "label": "AB5"}],
                                       "queue": [{"time": "2026-11-26T02:09:35-05:00", "event": "DONE", "name": "abl_p_anon_local_ILI", "detail": "rc=0",
                                                  "file": "results/logs/ab4_queue_status.txt"},
                                                 {"time": "2026-11-26T18:25:15-05:00", "event": "DONE", "name": "abl_g_steps120_local", "detail": "rc=0",
                                                  "file": "results/logs/ab4_queue_status.txt"}]}}}
    monkeypatch.setattr(report, "load", lambda name: {"LLM-first-AB4-run": first, "LLM-rtx": now}.get(name))
    note = report.rerun_note()
    assert "Both outputs are kept" in note and "a692f0e" in note and "Holm p 0.7500 then and 0.3700 now" in note
    assert "steps trend (counted missing then: failed checks; rejected now)" in note and "No decision of a test computed both times changed" in note
    fix = report.ab5_correction()
    assert "abl_p_anon_local_ILI (26 Nov 02:09 ET)" in fix and "steps120" not in fix and "AB5 itself is not edited" in fix


def test_report_hardware_table_never_pairs_across_cards():
    report = _report()
    m = lambda x, sd: {"mean": x, "low": x - 0.1, "high": x + 0.1, "sd": sd, "n": 10}
    g = {"descriptive": {"hardware_G_ref_local_vs_J2": {"seeds": 10, "a": m(3.26, 0.5), "b": m(3.14, 0.9), "diff": {"mean": 0.12, "low": -0.7, "high": 0.93}}}}
    text = "\n".join(report.hardware_table(g))
    w = report.welch(g["descriptive"]["hardware_G_ref_local_vs_J2"]["a"], g["descriptive"]["hardware_G_ref_local_vs_J2"]["b"])
    assert f"+0.12 [{w['low']:+.2f}, {w['high']:+.2f}]" in text and "-0.70" not in text and "not paired across cards" in text


def test_report_welch_matches_common_compare():
    report = _report()
    a, b = [1.0, 2.0, 4.0, 3.5, 2.2], [0.5, 1.0, 1.2, 0.7, 2.0, 1.1, 0.4]
    expected = common.compare(a, b, 1)
    got = report.welch(common.mean_ci(a), common.mean_ci(b))
    assert got["diff"] == pytest.approx(expected["diff"]) and got["low"] == pytest.approx(expected["low"]) and got["high"] == pytest.approx(expected["high"])


def test_report_baseline_reading_counts_holm_losses_by_arm_kind():
    report = _report()
    row = lambda arm, base, beats_interval=False, beats_holm=False, worse=False: {"arm": arm, "baseline": base, "beats_interval": beats_interval,
                                                                                 "beats_holm": beats_holm, "worse_holm": worse}
    d = {"baseline_order": ["random", "PG controller", "portfolio"],
         "rows": [row("prompted 0.5B", "PG controller", beats_interval=True), row("prompted 0.5B", "portfolio", True, True),
                  row("GRPO x", "random", worse=True), row("prompted 3B", "random", worse=True), row("GRPO x", "PG controller", worse=True)]}
    x = report.baseline_reading(d)
    assert x["never"] == ["random"] and x["below"]["PG controller"] == ["prompted 0.5B"] and x["held"] == {"portfolio": ["prompted 0.5B"]}
    assert (x["worse"], x["worse_grpo"], x["worse_prompted"]) == (3, 2, 1)
    text = report.baseline_sentences(d)
    assert "prompted 0.5B below PG controller; none of these survives Holm" in text and "Holm-rejected in the baseline's favour: 2 with a GRPO arm and 1 with a prompted arm" in text


def test_report_load_period_and_llm_tests_edits():
    report = _report()
    g = {"timeline": {"commits": [{"commit": "2ab2996" + "0" * 33, "time": "2026-11-26T17:21:57-05:00", "label": "x"}],
                      "queue": [{"time": "2026-11-26T05:21:14-05:00", "event": "INTERRUPTED", "name": "a", "detail": "laptop shut down (boot 2026-11-26 05:18:33; x)",
                                 "file": "f"}]},
         "main_AB4_fetched": "2026-11-26T19:04:32-05:00",
         "llm_tests_history": [{"commit": "510633d" + "0" * 33, "time": "2026-11-26T17:12:11-05:00"}, {"commit": "a692f0e" + "0" * 33, "time": "2026-11-26T19:32:39-05:00"},
                               {"commit": "943d893" + "0" * 33, "time": "2026-11-26T19:44:15-05:00"}]}
    period = report.load_period(g)
    assert period["start"] == "2026-11-26T05:18:33-05:00" and report.ran_after(["2026-11-26T11:29:12-05:00"], period)
    assert not report.ran_after(["2026-11-26T04:01:31-05:00"], period) and not report.ran_after(["x"], None)
    text = report.llm_tests_edits(g)
    assert "510633d (26 Nov 17:12 ET) before docs/LEG3_soumitra.md existed" in text and "a692f0e (26 Nov 19:32 ET) after this clone fetched it (26 Nov 19:04 ET), against its request" in text
    assert "943d893 (26 Nov 19:44 ET) restored it" in text


def test_anytime_curve_averages_to_the_auc_and_writes_svg():
    import anytime

    class T:
        pass

    runs = [{"method": "m", "seed": s} for s in range(3)]
    original = anytime.by_seed
    try:
        anytime.by_seed = lambda rs, method, table, b: {int(r["seed"]): float(r["seed"] + 100 - b) for r in rs if r["method"] == method}
        c = anytime.curve(runs, "m", T())
    finally:
        anytime.by_seed = original
    assert c["n"] == 3 and len(c["mean"]) == 100 and c["mean"][0] == pytest.approx(100.0) and c["mean"][-1] == pytest.approx(1.0)
    assert c["low"][0] < c["mean"][0] < c["high"][0]
    one = lambda label, slot: {"label": label, "name": label, "n": 3, "slot": slot, **c}
    data = {"reference": one("random", None), "panels": [{"title": "a", "series": [one("x", 0)]}, {"title": "b", "series": [one("y", 1)]}]}
    svg = anytime.svg(data)
    # per panel: one band, the dashed reference and one line; each series keeps its own slot in every panel
    assert svg.startswith("<svg") and svg.count("<path") == 6 and svg.count('class="ref"') == 4 and "prefers-color-scheme: dark" in svg
    slots = [spec[5] for _, arms in anytime.PANELS for spec in arms]
    assert len(set(slots)) == len(slots) == len(anytime.LIGHT["series"]) == len(anytime.DARK["series"])


def test_compute_labels_superseded_training_and_reads_the_spend_line():
    import compute

    assert compute.SUPERSEDED == {"train_ETTh1", "train_ILI"} and "superseded (A25)" in compute.SUPERSEDED_LABEL
    rows = [{"machine": "Modal", "kind": "training, " + compute.SUPERSEDED_LABEL, "seconds_by_card": {"A": 3600.0}},
            {"machine": "Modal", "kind": "training", "seconds_by_card": {"A": 7200.0}}]
    kinds = {t["kind"]: t["hours"] for t in compute.totals(rows)}
    assert kinds == {"training": 2.0, "training, " + compute.SUPERSEDED_LABEL: 1.0}  # superseded compute is never pooled with the rest
    import llm_rtx

    spend = compute.e4_spend(llm_rtx.RtxSource(ref="no-such-ref"))
    if spend is None:
        pytest.skip("22111da not in this clone")
    assert spend["line"].startswith("Spend for J1 and J2 together: metered $") and spend["metered"] > 0


def test_first_fetch_holding_takes_the_earliest_reflog_entry_that_contains_the_commit():
    class Src:
        def _run(self, *args):
            return ("aaa origin/main@{2026-11-26T19:04:32-05:00}\nbbb origin/main@{2026-11-26T16:44:08-05:00}\nccc origin/main@{2026-11-26T00:30:42-05:00}\n").encode()

        def descends(self, head, commit):
            return head in ("aaa", "bbb")

    assert llm_rtx.first_fetch_holding(Src(), "x") == "2026-11-26T16:44:08-05:00"


def test_baseline_sentences_lists_unadjusted_arms_per_arm():
    import importlib.util

    spec = importlib.util.spec_from_file_location("ablations_report", ROOT / "scripts" / "ablations" / "report.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    report.baseline_reading = lambda d: {"below": {"portfolio": ["prompted A", "GRPO B"]}, "held": {"portfolio": ["prompted A"]}, "never": ["random"],
                                         "n": 4, "worse": 1, "worse_grpo": 1, "worse_prompted": 0}
    text = report.baseline_sentences({})
    assert "On unadjusted intervals only: GRPO B below portfolio" in text and "portfolio (by prompted A)" in text


def _fake_record(llm: dict) -> dict:
    """A result of record (LLM-registered.json, AB6) whose families carry the same values as _fake_llm's, under the record's test names."""
    import copy

    fams = llm["registered"]["families"]
    rename = {"anon vs ref_local": "anon vs ref", "repair vs ref_local": "repair vs ref", "steps trend": "step trend"}
    rec_f = {fam: {"tests": {rename.get(k, k): copy.deepcopy(v) for k, v in fams[fam]["tests"].items()}} for fam in ("AB-P", "AB-G")}
    return {"provenance": {"git_hash": "e" * 40}, "computed_at_utc": "2026-11-27T21:56:16+00:00", "final_mode": False,
            "arms": {f"arm{i}": {} for i in range(15)}, "incomplete_arms": [], "families": {**rec_f, "not_run": [], "secondary_no_holm": {}}}


def _fake_comparison() -> dict:
    rows = [{"source": s, "test": "scale trend", "field": "rho", "kind": "exact", "ok": True, "record": 0.1, "rescore": 0.1} for s in ("llm_rtx", "verifier", "rtx_tests")]
    rows.append({"source": "rtx_tests", "test": "anon vs ref", "status": "absent in re-score"})
    return {"record": "results/ablations/LLM-registered.json", "fields_compared": 3, "disagreements": [], "p_tolerance_monte_carlo": 0.005, "rows": rows}


def test_report_names_the_record_when_llm_registered_exists(monkeypatch):
    """AB6 B1: with LLM-registered.json committed, the RTX section and the summary name it as the record and drop 'not yet computed'."""
    report = _report()
    llm = _fake_llm(True)
    files = {"LLM-rtx": llm, "LLM-registered": _fake_record(llm), "LLM-registered_comparison": _fake_comparison()}
    monkeypatch.setattr(report, "load", lambda name: files.get(name))
    text = "\n".join(report.registered_llm())
    assert "## AB-P and AB-G on Soumitra's RTX (AB2 and AB4): the result of record (LLM-registered.json, AB6)" in text
    assert "Result of record: results/ablations/LLM-registered.json, written once by scripts/ablations/llm_registered.py" in text
    assert "values quoted in this section are the record's" in text and "equal to the result of record" in text
    assert "3 fields of the record against LLM-rtx.json (this computation), 1 fields" in text and "0 disagreements" in text
    assert "not compared: anon vs ref (rtx_tests: absent in re-score)" in text and "AB6 (docs/prereg_ablations.md, 27 Nov" in text
    for stale in ("not yet computed", "Not the result of record", "not of record", "pending", "for Diya to settle", "hers to correct"):
        assert stale not in text, stale
    glance = "\n".join(report.rtx_glance(llm["registered"]))
    assert "equal to the result of record, LLM-registered.json" in glance and "3 fields against LLM-rtx.json" in glance and "0 disagreements" in glance
    assert "not yet computed" not in glance and "not of record" not in glance
    assert report.record_mismatches(llm["registered"], files["LLM-registered"]) == []


def test_report_reports_a_record_discrepancy_instead_of_changing_a_value(monkeypatch):
    report = _report()
    llm = _fake_llm(True)
    rec = _fake_record(llm)
    rec["families"]["AB-P"]["tests"]["anon vs ref"]["diff"] = 0.2  # the fake computation says 0.1
    files = {"LLM-rtx": llm, "LLM-registered": rec}
    monkeypatch.setattr(report, "load", lambda name: files.get(name))
    assert report.record_mismatches(llm["registered"], rec) == ["AB-P anon vs ref_local diff: 0.1 here, 0.2 in the record"]
    text = "\n".join(report.registered_llm())
    assert "differ from the record in 1 field: AB-P anon vs ref_local diff: 0.1 here, 0.2 in the record" in text and "the record stands" in text
    assert "which differs from the result of record" in text and "No results/ablations/LLM-registered_comparison.json is committed" in text
    assert "differs from the result of record, LLM-registered.json, in 1 field (RTX section" in "\n".join(report.rtx_glance(llm["registered"]))
    rec["families"]["AB-P"]["tests"]["anon vs ref"]["diff"] = 0.1
    rec["families"]["AB-P"]["tests"]["anon vs ref"]["p"] = 0.3 + 0.004  # Monte Carlo p within tolerance is not a mismatch
    assert report.record_mismatches(llm["registered"], rec) == []
    rec["families"]["AB-P"]["tests"]["anon vs ref"]["p"] = 0.31
    assert report.record_mismatches(llm["registered"], rec) == ["AB-P anon vs ref_local p: 0.3 here, 0.31 in the record"]
    del rec["families"]["AB-G"]["tests"]["step trend"]
    assert "AB-G steps trend: absent from the record" in report.record_mismatches(llm["registered"], rec)


def test_step_paragraph_labels_the_threshold_as_unregistered(monkeypatch):
    """AB6 N1: the p <= 0.05 reading of 'shows a difference' stays Anirudh's and is marked as absent from the amendment's text."""
    report = _report()
    monkeypatch.setattr(report, "load", lambda name: None)
    g = _fake_llm(True)["registered"]
    g["families"]["AB-G"]["exploratory_policy_level"] = {"dose": {"mean_rho": 0.05, "p_sign_flip": 1.0, "policies": 10},
                                                         "trained_vs_untrained": {"diff": 1.5, "low": 1.2, "high": 1.9, "p": 1e-5, "detectable_80": 0.4}}
    text = "\n".join(report.step_paragraph(g))
    assert "Anirudh's operationalisation, not the amendment's" in text and "names no threshold for (i)" in text and "docs/verdicts/AB6.md N1" in text
    assert "AB6 addendum 1" not in text  # no record file: the fallback wording
    assert "trained policies differ from the untrained model: worse by +1.50 SD [+1.20, +1.90]" in text
    monkeypatch.setattr(report, "load", lambda name: {"families": {}} if name == "LLM-registered" else None)
    assert "AB6 addendum 1 (27 Nov) records that 2ab2996 was committed after five of the six AB4 runs" in "\n".join(report.step_paragraph(g))


def test_power_record_label_follows_the_record_file(monkeypatch, tmp_path):
    monkeypatch.setattr(power, "OUT", tmp_path)
    assert power.record_label() == "not of record"
    (tmp_path / "LLM-registered.json").write_text("{}")
    assert power.record_label() == "of record: LLM-registered.json, AB6"


# AB7 addendum 1 (critic's AB7 review, 28 Nov): the report's disclosure and reading helpers, on synthetic inputs only

def _tost_row(comparison: str, group: str, diff: float, half: float, margin: float, holm: bool, n=(30, 30), **extra) -> dict:
    needed = abs(diff) + half
    return {"comparison": comparison, "group": group, "n": list(n), "diff": diff, "low": diff - half, "high": diff + half, "margin": margin,
            "margin_sd": 1.0, "margin_needed": needed, "margin_ratio": needed / margin, "equivalent": needed < margin, "equivalent_holm": holm,
            "p": 0.01, "p_holm": 0.03, **extra}


def test_step_reading_states_the_threshold_range():
    report = _report()
    tiny = report.step_reading({"rho": 0.3}, {"p": 1e-5, "diff": 1.5, "low": 1.2, "high": 1.9}, {"mean_rho": 0.0, "p_sign_flip": 1.0})
    assert "same for any threshold of 0.0001 or more, since (i) has permutation p < 0.0001" in tiny
    some = report.step_reading({"rho": 0.3}, {"p": 0.01234, "diff": 1.5, "low": 1.2, "high": 1.9}, {"mean_rho": 0.0, "p_sign_flip": 1.0})
    assert "any threshold of 0.0124 or more" in some  # rounded up, so (i)'s p is at or below the stated threshold


def test_welch_level_and_welch90_match_tost():
    import tost

    report = _report()
    a, b = [0.20, 0.22, 0.25, 0.21, 0.19, 0.24], [0.23, 0.26, 0.22, 0.27, 0.25, 0.28, 0.24]
    w, t = report.welch90(a, b), tost.tost(a, b, margin=1.0)
    assert w["low"] == pytest.approx(t["low"]) and w["high"] == pytest.approx(t["high"]) and w["needed"] == pytest.approx(t["margin_needed"])
    s = lambda x: {"n": len(x), "mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1))}
    assert report.welch(s(a), s(b))["high"] - report.welch(s(a), s(b))["diff"] > w["high"] - w["diff"]  # 95% is wider than 90%


def test_tost_parts_margin_needed_and_counts():
    report = _report()
    rows = [_tost_row("ILI picks: tpe vs random @25", "a", -0.004, 0.003, 0.01, False, dataset="ILI", method="tpe", budget=25),
            _tost_row("ILI picks: portfolio_x vs random @25", "a", 0.03, 0.002, 0.01, False),
            _tost_row("ETTh1 picks: qwen_prompted vs random @100", "a", 0.001, 0.008, 0.01, False, n=(10, 30)),
            _tost_row("ETTh1 picks: re vs random @100", "a", 0.0, 0.004, 0.01, True),
            _tost_row("E4 ILI AUC: league vs none", "b", -0.1, 0.6, 1.0, True)]
    assert report.tost_parts(rows[0]) == ("ILI", "tpe", 25) and report.tost_parts(rows[2]) == ("ETTh1", "qwen_prompted", 100)
    lead = report.margin_needed_text(rows)
    assert "fresh-seed picks 0.40 to 3.20 (0.40 to 0.90 without the 1 cross-table portfolio rows)" in lead and "ILI held-out AUC 0.70 to 0.70" in lead
    counts = report.tost_counts_text(rows, 0.05)
    assert "Unadjusted, 3 of 4 pick rows are bounded" in counts and "After Holm over the 4 rows of the group, 1 are bounded" in counts
    assert "ILI @25 1 / 0 of 2; ETTh1 @100 2 / 1 of 2" in counts
    assert "No prompted-Qwen pick row is bounded after Holm (1 of 1 unadjusted; 10 prompted searches against 30 random ones)" in counts
    assert "ILI AUC (Holm over its 1 rows): 1 bounded unadjusted, 1 after Holm" in counts


def test_tost_gain_text_lists_bounded_rows_that_exclude_zero():
    report = _report()
    rows = [_tost_row("ILI picks: a vs random @25", "a", -0.004, 0.003, 0.01, False), _tost_row("ILI picks: b vs random @25", "a", -0.001, 0.003, 0.01, True),
            _tost_row("ILI picks: c vs random @50", "a", 0.005, 0.003, 0.01, True), _tost_row("ILI picks: d vs random @50", "a", -0.02, 0.003, 0.01, False)]
    text = report.tost_gain_text(rows)
    assert text.startswith("Bounded does not mean no gain. 1 bounded rows")
    assert "ILI picks: a vs random @25 -0.0040 [-0.0070, -0.0010] (bounded after Holm: no)" in text and "b vs random" not in text
    assert "d vs random" not in text  # excludes zero but is not bounded
    assert "1 bounded rows exclude zero against the method: ILI picks: c vs random @50" in text
    assert "No bounded row's 90% interval excludes zero" in report.tost_gain_text(rows[1:2])


def test_distinct_picks_reads_incumbents_and_checks_n():
    report = _report()
    trace = lambda *cids: [[30 * (i + 1), c] for i, c in enumerate(cids)]
    runs = ([{"method": "tpe", "trace": trace("x", "y")}, {"method": "tpe", "trace": trace("x", "z")}, {"method": "tpe", "trace": trace("w")}]
            + [{"method": "random", "trace": trace(c)} for c in ("r1", "r2", "r1")])
    assert report.incumbent_at(trace("x", "y"), 30) == "x" and report.incumbent_at(trace("x", "y"), 60) == "y" and report.incumbent_at(trace("x"), 10) is None
    rows = [_tost_row("ILI picks: tpe vs random @1", "a", 0.0, 0.001, 0.01, True, n=(3, 3), dataset="ILI", method="tpe", budget=1, baseline="random"),
            _tost_row("ILI picks: tpe vs random @2", "a", 0.0, 0.001, 0.01, True, n=(3, 3), dataset="ILI", method="tpe", budget=2, baseline="random"),
            _tost_row("ILI picks: tpe vs random @9", "a", 0.0, 0.001, 0.01, True, n=(4, 3), dataset="ILI", method="tpe", budget=9, baseline="random"),
            _tost_row("ILI picks: re vs random @1", "a", 0.0, 0.001, 0.01, True, n=(3, 3))]  # no dataset field: not counted
    out = report.distinct_picks(rows, runs_of=lambda ds: runs)
    assert out["ILI picks: tpe vs random @1"] == (2, 2) and out["ILI picks: tpe vs random @2"] == (3, 2)
    assert out["ILI picks: tpe vs random @9"] is None and "ILI picks: re vs random @1" not in out
    text = report.repeated_picks_text(rows, out)
    assert "Repeated picks share one value" in text and "the Welch standard error is too small" in text
    assert "67% to 100% of the picks on the method side" in text and "fewest: ILI tpe @1, 2 of 3" in text and "67% to 67% for random" in text
    assert "not shown" in report.repeated_picks_text(rows, {})


def test_tost_width_text_uses_the_spread_the_e3_win_and_random_pick_regret(tmp_path):
    report = _report()
    rng = np.random.default_rng(3)
    claims = {"claims": [{"name": "ILI T24 tpe vs random @50", "claims_win": True, "a_values": list(1.0 + 0.3 * rng.standard_normal(30)),
                          "b_values": list(1.5 + 0.3 * rng.standard_normal(30)), "source": {"method": "tpe", "baseline": "random"}},
                         {"name": "other", "claims_win": False, "a_values": [1.0], "b_values": [1.0]}]}
    (tmp_path / "E3.json").write_text(__import__("json").dumps(claims))
    wins = report.claims_wins(tmp_path / "E3.json")
    assert [c["name"] for c in wins] == ["ILI T24 tpe vs random @50"] and report.claims_wins(tmp_path / "absent.json") == []
    robust = {"tables": {"ILI_T24": {"summary": {"tpe": {"auc": {"mean": 1.1}, "100": {"mean": 1.0}}, "random": {"auc": {"mean": 1.5}, "100": {"mean": 1.25}},
                                                 "qwen_prompted": {"auc": {"mean": 1.8}, "100": {"mean": 1.4}}}}}}
    rows = [_tost_row("ILI picks: tpe vs random @25", "a", 0.0, 0.004, 0.01, True), _tost_row("E3 ILI AUC: q vs random", "b", 0.3, 0.3, 1.0, True)]
    text = report.tost_width_text(rows, robust, wins)
    assert text.startswith("The margin is wide. The 1.0 SD AUC margin is wider than the whole spread of E3's 3 ILI methods' held-out AUC (1.10, tpe, to 1.80, qwen_prompted: 0.70 SD")
    assert "the one E3 comparison that claims a win after Holm" in text and "would itself count as bounded" in text and "tpe's AUC gap over random is -0.40 SD" in text
    assert "is 80% of random search's own held-out pick regret at budget 100 on ILI (1.25 SD in E3)" in text
    assert report.tost_width_text(rows, None, wins) is None


def test_tost_order_text_and_scout_quote(tmp_path):
    report = _report()
    answers = {("log", "--format=%H", "-S## Amendment AB7, part 1", "--", "docs/prereg_ablations.md"): "a" * 40,
               ("log", "--diff-filter=A", "--format=%H", "--", "results/ablations/TOST.json"): "b" * 40,
               ("show", "-s", "--format=%cI", "a" * 40): "2026-11-28T12:24:11-05:00", ("show", "-s", "--format=%cI", "b" * 40): "2026-11-28T12:24:34-05:00"}
    text = report.tost_order_text({"provenance": {"git_hash": "a" * 40}}, git=lambda *args: answers.get(args))
    assert "is the commit that added the AB7 part 1 amendment" in text and "follows it by 23 s of commit time" in text
    assert "rests on the author's attestation and that guard" in text
    other = report.tost_order_text({"provenance": {"git_hash": "c" * 40}}, git=lambda *args: answers.get(args) or ("2026-11-28T12:20:00-05:00" if args[0] == "show" else None))
    assert "is not the commit that added the AB7 part 1 amendment (aaaaaaa)" in other
    bare = report.tost_order_text({"provenance": {"git_hash": "c" * 40}}, git=lambda *args: None)
    assert bare.startswith("Order of events. tost.py refuses") and "attestation" in bare
    (tmp_path / "scout.md").write_text("| S0 | x |\n| S1 | TOST: turns it into a bound, reachable given detectable effects of 0.1 to 0.2 on ILI; what X requires | AB7 |\n")
    assert report.scout_quote(path=tmp_path / "scout.md") == "reachable given detectable effects of 0.1 to 0.2 on ILI"
    assert report.scout_quote(path=tmp_path / "absent.md") is None


def test_open_questions_follow_the_ab7_files():
    report = _report()
    before, after = report.open_questions(False, False), report.open_questions(True, True)
    assert "no equivalence test exists yet" in before and "common first configuration;" in before and "one-epoch-then-top-K baselines" in before
    assert "no equivalence test exists yet" not in after and "the TOST section bounds" in after and "AB7 part 2's unadjusted controls on the ILI replay table only" in after


def _ab7_file() -> dict:
    rng = np.random.default_rng(5)
    base = list(1.5 + 0.5 * rng.standard_normal(30))
    arms = {}
    for name, shift, noise in (("random", 0.0, 0.0), ("tpe", -0.3, 0.3), ("reseed", -0.1, 0.4), ("prior_tpe", 0.2, 0.5), ("first_random", -0.05, 0.02)):
        auc = [v + shift + noise * e for v, e in zip(base, rng.standard_normal(30))]
        arms[name] = {"auc": {"mean": float(np.mean(auc)), "low": 0.0, "high": 2.0}, "pick_100": {"mean": 1.2, "low": 1.0, "high": 1.4},
                      "auc_by_seed": auc, "pick_100_by_seed": list(1.2 + 0.4 * rng.standard_normal(30)),
                      "reseeds": {"mean": 12.0 if name == "reseed" else 0.0}}
    t = lambda diff, reject: {"n": [30, 30], "diff": diff, "low": diff - 0.3, "high": diff + 0.3, "p": 0.5, "p_holm": 0.0004 if reject else 1.0,
                              "reject": reject, "detectable_80": 0.5}
    return {"arms": arms, "budget_epochs": 3000, "seeds": 30, "dataset": "ILI_T24", "holm_family": 3,
            "parameters": {"beta": 10.0, "first_config": "p16x", "k_reseed": 40, "reseed_epochs": 30},
            "prior": {"method": "qwen_prompted", "runs": 10, "configs_counted": 100, "configs_outside_space": 0, "file": "toy.jsonl", "sha256": "0" * 64},
            "definitions": {a: ("S3a: prior = untrained Qwen's ETTh1 field marginals" if a == "prior_random" else f"def {a}") for a in arms},
            "tests": {"registered": {"reseed vs random AUC": t(-0.1, False), "reseed vs random pick @100": t(-0.02, False), "prior_tpe vs tpe AUC": t(0.46, True)},
                      "controls": {"first_random vs random AUC": t(-0.06, False)}},
            "summary": {"reseed": {"auc": {"mean": 0.1}}},
            "provenance": {"script": "scripts/ablations/ab7_arms.py", "git_hash": "a" * 40, "script_sha256": "b" * 64}}


def test_ab7_helpers_on_synthetic_values(tmp_path):
    report = _report()
    assert report.ab7_comparison("reseed vs random pick @100") == ("reseed", "random", "pick_100_by_seed")
    assert report.ab7_comparison("prior_tpe vs tpe AUC") == ("prior_tpe", "tpe", "auc_by_seed")
    a, b = [1.0, 2.0, 3.0, 4.0], [0.9, 2.1, 2.8, 3.7]
    pt = report.paired_t(a, b)
    d = np.subtract(a, b)
    from scipy.stats import t as student_t
    assert pt["mean"] == pytest.approx(d.mean()) and pt["high"] - pt["mean"] == pytest.approx(student_t.ppf(0.975, 3) * d.std(ddof=1) / 2)
    assert pt["r"] == pytest.approx(np.corrcoef(a, b)[0, 1]) and report.paired_t(a, b[:3]) is None
    f = _ab7_file()
    seeds = {arm: list(range(30)) for arm in f["arms"]}
    assert report.seeds_align(f, seeds) and not report.seeds_align(f, {**seeds, "tpe": list(range(1, 31))}) and not report.seeds_align(f, None)
    assert not report.seeds_align(f, {k: v for k, v in seeds.items() if k != "tpe"})
    (tmp_path / "runs.jsonl").write_text("\n".join(__import__("json").dumps({"method": m, "seed": s}) for s in (2, 0, 1) for m in ("x", "y")) + "\n")
    assert report.ab7_run_seeds(tmp_path / "runs.jsonl") == {"x": [0, 1, 2], "y": [0, 1, 2]} and report.ab7_run_seeds(tmp_path / "none.jsonl") is None
    null = report.ab7_reading("reseed vs random pick @100", {"diff": -0.02, "low": -0.42, "high": 0.37, "detectable_80": 0.67, "p_holm": 1.0, "reject": False})
    assert null == ("reseed does not detectably change the pick at budget 100 against random (-0.02 SD [-0.42, +0.37]; detectable 0.67; Holm p 1.0000, not rejected), "
                    "which leaves a gain of up to about 0.4 SD and a loss of up to about 0.4 SD open.")
    rej = report.ab7_reading("prior_tpe vs tpe AUC", {"diff": 0.455, "low": 0.237, "high": 0.674, "detectable_80": 0.37, "p_holm": 0.0004, "reject": True})
    assert rej.startswith("prior_tpe is worse than tpe on ILI held-out AUC by +0.46 SD [+0.24, +0.67] (Holm p 0.0004, rejected)") and "post hoc" in rej
    one_sided = report.ab7_reading("prior_random vs random AUC", {"diff": 0.25, "low": -0.02, "high": 0.52, "detectable_80": 0.47, "p_holm": 0.28, "reject": False})
    assert "a loss of up to about 0.5 SD open (and a gain of at most 0.02 SD)" in one_sided
    assert "untrained Qwen" not in report.ab7_definition("prior_random", f) and "10 prompted-Qwen searches (qwen_prompted)" in report.ab7_definition("prior_random", f)
    assert report.ab7_definition("tpe", f) == "def tpe"


def test_prior_revin_counts_the_charges_of_the_recorded_file(tmp_path, monkeypatch):
    import hashlib
    import json as _json

    report = _report()
    monkeypatch.setattr(report, "ROOT", tmp_path)
    runs = [{"method": "qwen_prompted", "charges": [["p16s8n0i", 1, 30, "full", 30], ["p16s8n1i", 1, 30, "full", 30], ["p8s8n0i", 1, 30, "full", 30]]},
            {"method": "other", "charges": [["p16s8n1i", 1, 30, "full", 30]]}]
    data = "\n".join(_json.dumps(r) for r in runs) + "\n"
    (tmp_path / "prior.jsonl").write_text(data)
    prior = {"file": "prior.jsonl", "method": "qwen_prompted", "configs_counted": 3, "configs_outside_space": 0, "sha256": hashlib.sha256(data.encode()).hexdigest(), "runs": 1}
    src = report.prior_revin(prior)
    assert src == {"lookups": 3, "off": 2, "share": pytest.approx(2 / 3)}
    assert report.prior_revin({**prior, "sha256": "0" * 64}) is None and report.prior_revin({**prior, "configs_counted": 4}) is None
    assert report.prior_revin({**prior, "file": "absent.jsonl"}) is None
    rv = {"committed_ILI": {"random (E3)": {"share_off": 0.5}, "qwen_prompted (E3)": {"share_off": 0.55}},
          "best_regret_by_revin": {"ETTh1_T336": {"revin_off": 0.0, "revin_on": 6.5}, "ILI_T24": {"revin_off": 1.03, "revin_on": 0.0}}}
    f = _ab7_file()
    text = report.prior_paragraph(f, src, rv)
    assert "had ETTh1's feedback in their context" in text and "not the untrained model's knowledge alone" in text
    assert "2 of those 3 lookups (67%) have RevIN off" in text and "against 50% of random search's lookups on ILI (uniform over the feasible set) and 55%" in text
    assert "not shown" in report.prior_paragraph(f, None, rv)
    monkeypatch.setattr(report, "picks_analysis", lambda name: {"vs_random": {"tpe vs random @25": {"significant_after_holm": False},
                                                                               "tpe vs random @100": {"significant_after_holm": False}}, "methods": {}} if name == "ILI_T24" else None)
    reading = "\n".join(report.prior_reading(f, src, rv))
    assert "Scope of the prior_tpe vs tpe AUC rejection (post hoc reading)" in reading and "significant after Holm at none of budgets 25, 100" in reading
    assert "negative transfer of that preference" in reading and "ETTh1's best config has RevIN off" in reading and "regret 1.03 SD" in reading
    assert "beta = N/10 (10) did not wash out against tpe within N = 100 configs" in reading
    f["tests"]["registered"]["prior_tpe vs tpe AUC"]["reject"] = False
    assert report.prior_reading(f, src, rv) == []


def test_portfolio_losses_reads_the_pick_analyses(monkeypatch):
    report = _report()
    files = {"ILI_T24": {"vs_random": {"portfolio_x vs random @25": {"significant_after_holm": True}, "tpe vs random @25": {"significant_after_holm": True}},
                         "methods": {"portfolio_x": {"25": {"mean": 0.3}}, "random": {"25": {"mean": 0.2}}, "tpe": {"25": {"mean": 0.1}}}},
             "ETTh1_T336": {"vs_random": {"portfolio_y vs random @50": {"significant_after_holm": False}},
                            "methods": {"portfolio_y": {"50": {"mean": 1.2}}, "random": {"50": {"mean": 1.1}}}}}
    monkeypatch.setattr(report, "picks_analysis", files.get)
    assert report.portfolio_losses() == " (Holm-rejected as worse than random on 1 of their 2 fresh-seed pick rows, results/picks/*_analysis.json)"
    monkeypatch.setattr(report, "picks_analysis", lambda name: None)
    assert report.portfolio_losses() == ""


def test_ab7_section_never_reads_the_summary_block(monkeypatch):
    """Critic's AB7 review, item 3e: the 'summary' block scores the reseed arm E3's way, so the section must not depend on it."""
    report = _report()
    f = _ab7_file()
    monkeypatch.setattr(report, "ab7_run_seeds", lambda path: {arm: list(range(30)) for arm in f["arms"]})
    monkeypatch.setattr(report, "prior_revin", lambda prior: {"lookups": 100, "off": 83, "share": 0.83})
    monkeypatch.setattr(report, "picks_analysis", lambda name: None)
    monkeypatch.setattr(report, "load", lambda name: __import__("copy").deepcopy(f) if name == "AB7-arms" else None)
    text = "\n".join(report.ab7_section())
    g = __import__("copy").deepcopy(f)
    g["summary"] = {"reseed": {"auc": {"mean": 99.0}}, "random": "garbage"}
    monkeypatch.setattr(report, "load", lambda name: g if name == "AB7-arms" else None)
    assert "\n".join(report.ab7_section()) == text
    del g["summary"]
    assert "\n".join(report.ab7_section()) == text
    assert "untrained Qwen's ETTh1 field marginals" not in text and "this report never reads that block" in text
    assert "Unpaired by registration, conservative under shared random numbers" in text and "post hoc, exploratory" in text
    pt = report.paired_t(f["arms"]["first_random"]["auc_by_seed"], f["arms"]["random"]["auc_by_seed"])
    assert f"{pt['mean']:+.3f} [{pt['low']:+.3f}, {pt['high']:+.3f}] | {pt['r']:+.2f}" in text
    assert "* prior_tpe is worse than tpe on ILI held-out AUC" in text and "* reseed does not detectably change the pick at budget 100" in text
    assert "until its first 40 configs" in text and "one held-out table seed (the third), random's on two" in text and "cost 360 epochs, 12% of the 3000-epoch budget" in text
    assert "83 of those 100 lookups (83%) have RevIN off" in text
    monkeypatch.setattr(report, "ab7_run_seeds", lambda path: None)
    assert "The paired column is not shown" in "\n".join(report.ab7_section())


def test_prior_reading_names_negative_transfer_only_when_the_prior_follows_etth1s_winner(monkeypatch):
    report = _report()
    monkeypatch.setattr(report, "picks_analysis", lambda name: None)
    f = _ab7_file()
    rv = {"best_regret_by_revin": {"ETTh1_T336": {"revin_off": 0.0, "revin_on": 6.5}, "ILI_T24": {"revin_off": 1.03, "revin_on": 0.0}}}
    assert "negative transfer" in "\n".join(report.prior_reading(f, {"share": 0.83}, rv))
    assert "negative transfer" not in "\n".join(report.prior_reading(f, {"share": 0.30}, rv))
    assert "did not wash out" in "\n".join(report.prior_reading(f, {"share": 0.30}, rv))
