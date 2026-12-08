"""AB7 part (d) and the attempt-4 check (scripts/ablations/headroom_d.py), on synthetic data: the tests match E3's
permutation test and E4b's sign-flip test, the held-out search never sees the held seed, the E3 harness check, power
sanity, and the guard that no PICK_E4B ledger row and no path under results/e4b/search/, results/e4b/picks/ or a
results/zaratan pick folder is read."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "ablations"))
sys.path.insert(0, str(ROOT / "tests"))

import headroom  # noqa: E402
import headroom_d as hd  # noqa: E402
import picks  # noqa: E402

from leaguetst.eval.stats import permutation_test  # noqa: E402
from leaguetst.search.feasible import config_id, feasible_all  # noqa: E402
from leaguetst.search.replay import FULL_RUN_EPOCHS, Space, Table, random_search, run_method  # noqa: E402
from test_ab7_headroom import fake_repo, guard  # noqa: E402,F401  (fixtures)

CONFIGS = 200


@pytest.fixture(scope="module")
def ili_rows() -> list[dict]:
    """A synthetic ILI-like table: 200 real config ids, three seeds each, quality rising with the index."""
    ids = sorted({config_id(c) for c in feasible_all()})[:CONFIGS]
    rng = np.random.default_rng(5)
    rows = []
    for i, cid in enumerate(ids):
        for seed in hd.HELD_SEEDS:
            best = 0.3 + 0.0005 * i + float(rng.normal(0, 0.003))
            curve = [best + 0.05, best + 0.01, best]
            rows.append({"item": "E1", "dataset": "ILI", "horizon": 24, "seed": seed, "config_id": cid,
                         "best_val_mse": best, "val_curve": curve, "train_curve": curve, "epochs_run": 20 + i % 11,
                         "model_config": {}, "row_id": f"E1-ILI-24-{seed}-{cid}"})
    return rows


def e3_runs(rows: list[dict]) -> list[dict]:
    """E3-shaped random-search runs on the full table, to 100 full-run equivalents, as scripts/replay.py writes them."""
    table = Table(rows)
    space = Space(table.ids)
    out = []
    for seed in range(hd.E3_SEEDS):
        oracle = run_method(random_search, table, space, 100 * FULL_RUN_EPOCHS, seed, 0.0)
        out.append({"method": "random", "seed": seed, "noise_sd": 0.0, "trace": [list(t) for t in oracle.trace]})
    return out


# the tests

def loop_p(a: np.ndarray, b: np.ndarray, labels: list[np.ndarray]) -> float:
    """permutation_test's Monte Carlo rule, one relabelling at a time, on given relabellings."""
    pooled = np.concatenate([a, b])
    k, total = len(a), pooled.sum()
    observed = a.mean() - b.mean()
    tolerance = 1e-12 * max(1.0, abs(observed))
    extreme = count = 0
    for chunk in labels:
        for row in chunk:
            sum_a = pooled[row.astype(bool)].sum()
            extreme += abs(sum_a / k - (total - sum_a) / (len(pooled) - k)) >= abs(observed) - tolerance
            count += 1
    return (extreme + 1) / (count + 1)


def test_top_n_rounds_to_the_nearest_config():
    assert [hd.top_n(q) for q in hd.QS] == [24, 59, 118]


def test_permutation_p_follows_permutation_tests_rule_with_ties():
    rng = np.random.default_rng(1)
    a = rng.choice([0.1, 0.5, 0.9, 1.3], size=(6, 8))
    b = rng.choice([0.1, 0.5, 0.9, 1.3, 2.0], size=(6, 8))
    labels = hd.relabellings(8, 16, 3000, [0], chunk=700)
    assert sum(len(c) for c in labels) == 3000 and all((c.sum(axis=1) == 8).all() for c in labels)
    got = hd.permutation_p(a, b, labels)
    assert got.tolist() == [loop_p(a[i], b[i], labels) for i in range(len(a))]


def test_permutation_p_agrees_with_stats_permutation_test():
    rng = np.random.default_rng(2)
    a, b = rng.normal(0.0, 1.0, 30), rng.normal(0.6, 1.0, 30)
    got = hd.permutation_p(a[None], b[None], hd.relabellings(30, 60, 100_000, [3]))[0]
    assert abs(got - permutation_test(a, b)["p"]) < 0.003


def test_signflip_p_equals_e4b_signflip_mc():
    import e4b_analysis

    class Fixed:
        def __init__(self, signs: np.ndarray):
            self.signs = signs

        def choice(self, options, size):
            assert tuple(size) == self.signs.shape
            return self.signs

    rng = np.random.default_rng(4)
    signs = hd.sign_flips(25, 5000, [4], chunk=1200)
    for _ in range(5):
        d = rng.normal(0.3, 1.0, 25)
        assert hd.signflip_p(d[None], signs)[0] == e4b_analysis.signflip_mc(d, Fixed(np.vstack(signs)), 5000)


def test_held_out_search_never_sees_the_held_seed(ili_rows):
    for held in hd.HELD_SEEDS:
        search = hd.search_table(ili_rows, held)
        assert all(sorted(o) == sorted(set(hd.HELD_SEEDS) - {held}) for o in search.obs.values())
        oracle = run_method(random_search, search, Space(search.ids), 50 * FULL_RUN_EPOCHS, 3, 0.0)
        assert oracle.obs_seed and held not in set(oracle.obs_seed.values())
        assert len(set(oracle.obs_seed.values())) == 2
        free = hd.search_table(ili_rows, held, noise_free=True)
        cid = free.ids[0]
        want = np.mean([r["best_val_mse"] for r in ili_rows if r["config_id"] == cid and r["seed"] != held])
        assert free.true_value(cid) == pytest.approx(want)


def test_near_oracle_ranks_by_the_other_two_seeds_and_scores_at_the_held_seed(ili_rows):
    held = 2021
    rows = [dict(r) for r in ili_rows]
    worst = sorted({r["config_id"] for r in rows})[-1]
    for r in rows:
        if r["config_id"] == worst and r["seed"] == held:
            r["best_val_mse"] = 0.0
    full, search = Table(rows), hd.search_table(rows, held)
    values, _ = hd.held_values(full, held, 0.01)
    ids, vals = hd.near_oracle(search, values, 5.0)
    assert len(ids) == 10 and worst not in ids
    assert vals.tolist() == [(full.obs[c][held].best - 0.0) / 0.01 for c in ids]
    assert values[worst] == 0.0


def test_e3_harness_check_passes_and_catches_a_changed_trace(ili_rows):
    runs = e3_runs(ili_rows)
    assert hd.check_e3_harness(Table(ili_rows), runs) == 30
    runs[4]["trace"][1][1] = runs[4]["trace"][0][1] if runs[4]["trace"][1][1] != runs[4]["trace"][0][1] else "x"
    with pytest.raises(ValueError, match="seed 4"):
        hd.check_e3_harness(Table(ili_rows), runs)


def test_simulated_power_is_low_without_an_effect_and_high_with_a_large_one():
    labels = hd.relabellings(30, 60, 4000, [9])
    pool = np.random.default_rng(6).normal(0, 1, 500)
    same = hd.simulate_d(pool, pool, 30, labels, [1], draws=400)
    assert same["holm_last_step"] < 0.06 and same["holm_first_step"] < 0.02
    big = hd.simulate_d(pool - 2.0, pool, 30, labels, [2], draws=200)
    assert big["holm_first_step"] == 1.0
    worse = hd.simulate_d(pool + 2.0, pool, 30, labels, [3], draws=200)
    assert worse["holm_last_step"] == 0.0


def test_part_d_end_to_end_on_a_small_table(ili_rows, monkeypatch):
    monkeypatch.setattr(hd, "TABLE_SIZE", CONFIGS)
    out = hd.part_d(ili_rows, e3_runs(ili_rows), pool_seeds=40, n_grid=(10, 30), draws=100, relabelling_count=2000)
    assert out["top_n"] == {"1.0": 2, "2.5": 5, "5.0": 10}
    assert out["e3_harness_reproduced_seeds"] == 30
    for level in hd.LEVELS:
        for q in ("1.0", "2.5", "5.0"):
            for e in hd.ENDPOINTS:
                cell = out["power"][level][q][e]["30"]
                assert set(cell["by_held_seed"]) == {"2021", "2022", "2023"}
                assert cell["mean"] == pytest.approx(np.mean(list(cell["by_held_seed"].values())))
                assert 0.0 <= cell["min"] <= cell["mean"] <= cell["max"] <= 1.0
                sens = out["sensitivity_at_registered_n"]["e3_seeds_only"][level][q][e]
                assert set(sens) == {"2021", "2022", "2023", "mean"}
    for h in ("2021", "2022", "2023"):
        eff = out["effects"][h]
        assert len(eff["pool_values"]["25"]) == 40 and eff["fallback_picks"] == 0
        assert eff["advantage"]["1.0"]["mean_25_50"] > 0
    assert json.loads(json.dumps(out)) == out


def test_comparator_values_take_the_mean_of_both_budgets_fresh_values():
    rows = [{"config_id": f"c{i}", "seed": 2021, "best_val_mse": 0.1 * i, "val_curve": [0.1 * i], "epochs_run": 1,
             "model_config": {}} for i in range(5)]
    table = Table(rows)
    fresh = {"c1": 1.0, "c2": 2.0, "c3": 3.0}
    runs = [{"method": m, "seed": s, "trace": [[10, "c3"], [800, "c2"], [1490, "c1"]]} for m in hd.X_COMPARATORS for s in range(30)]
    out = hd.comparator_values("ETTh1", 336, runs, table, fresh)
    assert out["tpe"].tolist() == [2.0] * 30
    runs[0]["trace"] = [[10, "c4"]]
    with pytest.raises(ValueError, match="no fresh value"):
        hd.comparator_values("ETTh1", 336, runs, table, fresh)


def test_simulate_x_counts_only_wins_and_joint_needs_all_four():
    comps = {m: np.random.default_rng(i).normal(0, 1, 30) for i, m in enumerate(hd.X_COMPARATORS)}
    signs = hd.sign_flips(hd.X_N, 2000, [5])
    none = hd.simulate_x(comps, np.array([-5.0]), 0.0, signs, [1], draws=100)
    assert none["all_four"] <= min(none[m] for m in hd.X_COMPARATORS) and none["all_four"] < 0.05
    full = hd.simulate_x(comps, np.array([-5.0]), 1.0, signs, [2], draws=100)
    assert full["all_four"] == 1.0
    bad = hd.simulate_x(comps, np.array([5.0]), 1.0, signs, [3], draws=100)
    assert bad["all_four"] == 0.0


# the guard

def test_part_x_never_reads_pick_e4b_rows_or_forbidden_paths(fake_repo, guard, monkeypatch):
    headroom.write_json(fake_repo / headroom.OUTPUT, headroom.compute())
    monkeypatch.setattr(hd, "ROOT", fake_repo)
    monkeypatch.setattr(hd, "X_COMPARATORS", ("random",))
    (fake_repo / "scripts" / "ablations").mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "scripts" / "ablations" / "plateau.py", fake_repo / "scripts" / "ablations" / "plateau.py")
    monkeypatch.setattr(hd, "part_d", lambda rows, runs: {"rows": len(rows), "runs": len(runs)})
    monkeypatch.setattr(hd, "DRAWS", 20)
    monkeypatch.setattr(hd, "SIGN_FLIPS", 500)
    monkeypatch.setattr(hd, "part_x", lambda h, draws=20, flips=500, real=hd.part_x: real(h, draws, flips))
    result = hd.compute()
    assert guard.violations() == []
    assert result["part_d"] == {"rows": 300, "runs": 60}
    assert set(result["attempt4_reachability"]["tables"]) == {"ETTh1_T336", "ILI_T24"}
    assert any("upper bound" in limit for limit in result["attempt4_reachability"]["limits"])
    assert result["provenance"]["ledger"]["by_table"]["ILI_T24"]["rows"] == {"E1": 300, "PICK": 40}


def test_the_script_names_no_forbidden_input():
    text = (ROOT / "scripts" / "ablations" / "headroom_d.py").read_text().split('"""', 2)[2]
    for name in ("PICK_E4B\"", "results/e4b/search", "results/e4b/picks", "results/zaratan", "results/final",
                 "results/revalidation", "results/baselines", "data/"):
        assert name not in text
