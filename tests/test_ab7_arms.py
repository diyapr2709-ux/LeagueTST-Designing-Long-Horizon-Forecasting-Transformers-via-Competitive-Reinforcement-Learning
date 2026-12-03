"""AB7 part 2 (S2, S3, S4) arms on a synthetic full-size table: definitions, charging, scoring and the report section."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "ablations"))

import ab7_arms as ab7  # noqa: E402
import common  # noqa: E402

from leaguetst.search import configs_by_id  # noqa: E402
from leaguetst.search.replay import FULL_RUN_EPOCHS, MUTABLE_FIELDS, Space, Table, random_search, run_method, tpe  # noqa: E402

BUDGET = common.MAX_EPOCHS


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


@pytest.fixture(scope="module")
def prior(space) -> dict:
    """A peaked toy prior: the configs with d_model 16 and instance_norm off."""
    return ab7.field_prior(space, [c for c in space.ids if space.choices[c]["d_model"] == 16 and not space.choices[c]["instance_norm"]])


def run(method, table, space, seed=0, budget=BUDGET):
    return run_method(method, table, space, budget, seed, 0.0)


def record(name, seed, oracle):
    return common.record(name, seed, oracle, 0.0)


# definitions

def test_arms_and_registered_family(prior):
    assert set(ab7.arms(prior)) == set(ab7.ARMS)
    assert ab7.SEEDS == 30 and ab7.FAMILY == len(ab7.COMPARISONS) == 5 and ab7.BETA == pytest.approx(10.0)
    assert {a for a, _, _ in ab7.COMPARISONS} == {"reseed", "prior_random", "prior_tpe"}
    assert all(a in ab7.ARMS and r in ab7.ARMS for a, r, _ in (*ab7.COMPARISONS, *ab7.CONTROLS))
    assert (ab7.K_RESEED, ab7.M_RESEED, ab7.RESEED_EPOCHS, ab7.K_SCREEN, ab7.TOP_SCREEN, ab7.SCREEN_EPOCH) == (40, 10, 30, 100, 10, 1)


def test_first_config_is_the_repaired_median(space):
    median = {f: space.domains[f][len(space.domains[f]) // 2] for f in MUTABLE_FIELDS}
    assert space.to_id(median) is None                     # d_model 32 with these fields is infeasible on ILI
    assert ab7.first_config(space) == ab7.FIRST == "p16s8l3h8d16f2r2n1i"
    assert sum(space.choices[ab7.FIRST][f] != median[f] for f in MUTABLE_FIELDS) == 1


# S4 i: common first configuration

def test_first_config_arms_evaluate_it_first(table, space, prior):
    for name in ("first_random", "first_tpe"):
        oracle = run(ab7.arms(prior)[name](), table, space, seed=2, budget=10 * FULL_RUN_EPOCHS)
        assert oracle.charges[0][0] == ab7.FIRST and oracle.charges[0][3] == "full"
        assert len(set(c[0] for c in oracle.charges)) == len(oracle.charges)
    plain = run(random_search, table, space, seed=2, budget=10 * FULL_RUN_EPOCHS)
    assert plain.charges[0][0] != ab7.FIRST


# S4 ii: one epoch then top-K

def test_epoch1_then_top10_screens_then_trains(table, space):
    oracle = run(ab7.epoch1_top10(), table, space, seed=1, budget=20 * FULL_RUN_EPOCHS)
    screened = oracle.charges[:ab7.K_SCREEN]
    assert all(c[3] == "partial" and c[2] == 1 and c[4] == 1 for c in screened)
    promoted = [c[0] for c in oracle.charges[ab7.K_SCREEN:ab7.K_SCREEN + ab7.TOP_SCREEN]]
    assert all(c[3] == "full" for c in oracle.charges[ab7.K_SCREEN:ab7.K_SCREEN + ab7.TOP_SCREEN])
    epoch1 = {c[0]: table.obs[c[0]][c[1]].val_curve[0] for c in screened}
    assert set(promoted) == set(sorted(epoch1, key=epoch1.get)[:ab7.TOP_SCREEN])
    assert oracle.spent <= 20 * FULL_RUN_EPOCHS


# S2: reseed the incumbent

def test_reseed_buys_second_seeds_and_picks_by_the_mean(table, space):
    seed = 3
    oracle = run(ab7.reseed_search(), table, space, seed=seed)
    plain = run(random_search, table, space, seed=seed)
    assert oracle.spent <= BUDGET
    fulls = {c[0]: c[1] for c in oracle.charges if c[3] == "full"}
    reseeds = [c for c in oracle.charges if c[3] == "reseed"]
    assert len(reseeds) >= ab7.M_RESEED and len(set(c[0] for c in reseeds)) == len(reseeds)
    assert all(c[2] == ab7.RESEED_EPOCHS and c[1] != fulls[c[0]] and c[1] in table.obs[c[0]] for c in reseeds)
    # The first k configs and their incumbents are random search's (common random numbers).
    assert [c[0] for c in oracle.charges[:ab7.K_RESEED]] == [c[0] for c in plain.charges[:ab7.K_RESEED]]
    assert oracle.trace[:ab7.K_RESEED] == plain.trace[:ab7.K_RESEED]
    # The first m reseeds go to the best k by observed value.
    observed = {c[0]: table.obs[c[0]][c[1]].best for c in oracle.charges[:ab7.K_RESEED]}
    assert set(c[0] for c in reseeds[:ab7.M_RESEED]) == set(sorted(observed, key=observed.get)[:ab7.M_RESEED])
    # From the first reseed on, the incumbent is the best 2-seed mean.
    means = {c[0]: (table.obs[c[0]][fulls[c[0]]].best + table.obs[c[0]][c[1]].best) / 2 for c in reseeds}
    assert oracle.trace[-1][1] == min(means, key=means.get)
    assert oracle.spent == sum(c[2] for c in oracle.charges)
    # Every later reseed was a challenger that beat the incumbent's mean on its one seed.
    for c in reseeds[ab7.M_RESEED:]:
        assert table.obs[c[0]][fulls[c[0]]].best < min(means[x[0]] for x in reseeds if x is not c and oracle.charges.index(x) < oracle.charges.index(c))


def test_second_seed_is_fixed_by_run_seed_and_config(table, space):
    oracle = run(random_search, table, space, seed=5, budget=FULL_RUN_EPOCHS)
    cid = oracle.charges[0][0]
    first = ab7.second_seed(oracle, cid)
    assert first != oracle.obs_seed[cid] and first == ab7.second_seed(oracle, cid)


def test_reseed_scoring_leaves_out_both_seen_seeds(table, space):
    seed = 4
    oracle = run(ab7.reseed_search(), table, space, seed=seed)
    rec = record("reseed", seed, oracle)
    incumbent = oracle.trace[-1][1]
    seen = ab7.seen_seeds(rec)[incumbent]
    assert len(seen) == 2
    third = [s for s in table.obs[incumbent] if s not in seen]
    assert len(third) == 1
    expected = (table.obs[incumbent][third[0]].best - table.best_true) / table.seed_sd()
    assert ab7.metric(rec, table, ab7.BUDGET_CONFIGS) == pytest.approx(expected)
    # The standard scorer would average the second seen seed in: strictly in-sample for a reseeded pick.
    assert ab7.metric(rec, table, ab7.BUDGET_CONFIGS) != pytest.approx(common.by_seed([rec], "reseed", table, ab7.BUDGET_CONFIGS)[seed]) or len(table.obs[incumbent]) < 3


def test_metric_equals_the_common_scorer_for_single_seed_runs(table, space):
    for name, method in (("random", random_search), ("epoch1_top10", ab7.epoch1_top10())):
        rec = record(name, 7, run(method, table, space, seed=7))
        assert ab7.metric(rec, table, "auc") == pytest.approx(common.auc(rec, table))
        for b in (25, 100):
            assert ab7.metric(rec, table, b) == pytest.approx(common.by_seed([rec], name, table, b)[7])


# S3: the decaying prior

def test_field_prior_is_a_smoothed_marginal(space, prior):
    for f in MUTABLE_FIELDS:
        assert sum(prior[f].values()) == pytest.approx(1.0) and all(p > 0 for p in prior[f].values())
    assert prior["d_model"][16] > prior["d_model"][32] and prior["instance_norm"][False] > prior["instance_norm"][True]
    flat = ab7.field_prior(space, [])
    assert all(len(set(flat[f].values())) == 1 for f in MUTABLE_FIELDS)


def test_load_prior_reads_committed_charges(tmp_path, space):
    cids = space.ids[:5] + space.ids[:2]
    path = tmp_path / "runs.jsonl"
    path.write_text(json.dumps({"method": "qwen_prompted", "seed": 0, "charges": [[c, 2021, 30, "full", 30] for c in cids]}) + "\n"
                    + json.dumps({"method": "other", "seed": 0, "charges": [[space.ids[9], 2021, 30, "full", 30]]}) + "\n")
    got, info = ab7.load_prior(space, path)
    assert info["runs"] == 1 and info["configs_counted"] == 7 and info["configs_outside_space"] == 0 and len(info["sha256"]) == 64
    assert got == ab7.field_prior(space, cids)


def test_prior_weights_decay_to_uniform(space, prior):
    logp = ab7.log_prior_table(space, prior)
    mask = np.ones(len(space.ids), dtype=bool)
    assert ab7.prior_weights(logp, 0.0, mask) == pytest.approx(np.full(len(space.ids), 1 / len(space.ids)))
    peaked = ab7.prior_weights(logp, 1000.0, mask)
    assert all(space.choices[space.ids[i]]["d_model"] == 16 for i in np.flatnonzero(peaked > 1e-6))
    mask[0] = False
    assert ab7.prior_weights(logp, 1.0, mask)[0] == 0.0


def test_prior_random_follows_then_forgets_the_prior(table, space, prior):
    oracle = run(ab7.prior_random(prior, beta=1000.0), table, space, seed=0, budget=20 * FULL_RUN_EPOCHS)
    first = [space.choices[c[0]] for c in oracle.charges[:5]]
    assert all(ch["d_model"] == 16 and not ch["instance_norm"] for ch in first)
    assert len(set(c[0] for c in oracle.charges)) == len(oracle.charges)
    flat = run(ab7.prior_random(ab7.field_prior(space, []), beta=ab7.BETA), table, space, seed=0)
    assert flat.spent <= BUDGET and len(flat.charges) > 80


def test_prior_tpe_acquisition_adds_the_decaying_log_prior(space, prior):
    sampler = ab7._prior_tpe_sampler(space, prior, beta=ab7.BETA, seed=0, n_startup=10)

    class Flat:
        def log_pdf(self, samples):
            return np.zeros(len(next(iter(samples.values()))))

    samples = {f: np.array([0.0, float(len(space.domains[f]) - 1)]) for f in MUTABLE_FIELDS}
    sampler.n_evaluated = 19
    acq = sampler._compute_acquisition_func(samples, Flat(), Flat())
    expected = [(ab7.BETA / 20) * sum(np.log(prior[f][space.domains[f][i]]) for f in MUTABLE_FIELDS) for i in (0, -1)]
    assert acq == pytest.approx(expected)


def test_prior_tpe_runs_within_budget_with_distinct_configs(table, space, prior):
    oracle = run(ab7.prior_tpe(prior, beta=1000.0), table, space, seed=1, budget=25 * FULL_RUN_EPOCHS)
    startup = [space.choices[c[0]] for c in oracle.charges[:ab7.N_STARTUP]]
    assert all(ch["d_model"] == 16 and not ch["instance_norm"] for ch in startup)
    assert len(set(c[0] for c in oracle.charges)) == len(oracle.charges) > ab7.N_STARTUP
    assert oracle.spent <= 25 * FULL_RUN_EPOCHS and all(c[3] == "full" for c in oracle.charges)


# analysis and report

@pytest.fixture(scope="module")
def runs(table, space, prior) -> list[dict]:
    factories = ab7.arms(prior)
    return [record(name, seed, run(factories[name](), table, space, seed=seed)) for name in ab7.ARMS for seed in range(3)]


def test_analyze_writes_the_registered_family(runs, table, tmp_path):
    result = ab7.analyze(runs, table, {"file": "toy", "sha256": "0" * 64, "method": "qwen_prompted", "configs_counted": 1}, 3)
    assert set(result["arms"]) == set(ab7.ARMS) and result["holm_family"] == 5 and result["definitions"] == ab7.ARMS
    reg = result["tests"]["registered"]
    assert set(reg) == {"reseed vs random AUC", "reseed vs random pick @100", "prior_random vs random AUC", "prior_tpe vs random AUC", "prior_tpe vs tpe AUC"}
    assert all("p_holm" in t and "reject" in t and t["n"] == [3, 3] for t in reg.values())
    assert set(result["tests"]["controls"]) == {"first_random vs random AUC", "first_tpe vs tpe AUC", "epoch1_top10 vs random AUC"}
    assert all("p_holm" not in t for t in result["tests"]["controls"].values())
    assert result["arms"]["random"]["reseeds"]["mean"] == 0 and result["arms"]["reseed"]["reseeds"]["mean"] >= ab7.M_RESEED
    assert result["arms"]["random"]["auc_by_seed"] == pytest.approx(list(common.by_seed(runs, "random", table).values()))
    common.write_json(tmp_path / "AB7-arms.json", result)
    assert json.loads((tmp_path / "AB7-arms.json").read_text())["parameters"]["first_config"] == ab7.FIRST


def _report():
    spec = importlib.util.spec_from_file_location("ablations_report", ROOT / "scripts" / "ablations" / "report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_report_section_renders_or_says_not_computed(runs, table, monkeypatch):
    report = _report()
    monkeypatch.setattr(report, "load", lambda name: None)
    assert "Not computed." in "\n".join(report.ab7_section())
    result = ab7.analyze(runs, table, {"file": "toy", "sha256": "0" * 64, "method": "qwen_prompted", "configs_counted": 1}, 3)
    result["provenance"] = {"script": "scripts/ablations/ab7_arms.py", "git_hash": "a" * 40, "script_sha256": "b" * 64}
    result["e3_check"] = {"random": {"seeds_shared": 3, "max_abs_auc_difference": 0.0}, "tpe": {"seeds_shared": 0, "max_abs_auc_difference": None}}
    monkeypatch.setattr(report, "load", lambda name: json.loads(json.dumps(result, default=common._plain)) if name == "AB7-arms" else None)
    text = "\n".join(report.ab7_section())
    assert "| reseed |" in text and "reseed vs random pick @100" in text and "first_tpe vs tpe AUC" in text and ab7.FIRST in text
    assert "Holm over 5" in text and "no shared seeds" in text and "Not computed." not in text


def test_main_refuses_a_dirty_tree(monkeypatch):
    monkeypatch.setattr(ab7, "code_hash", lambda: "0123abcd-dirty")
    with pytest.raises(SystemExit):
        ab7.main()
