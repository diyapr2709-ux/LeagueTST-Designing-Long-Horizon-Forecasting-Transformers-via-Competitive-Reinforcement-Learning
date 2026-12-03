"""scripts/e5_epochk.py (A24 addendum 3) on synthetic tables and hand-built entries; no repository data is read."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import kendalltau
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import e5_epochk as ek  # noqa: E402
import report  # noqa: E402
from leaguetst.search import configs_by_id  # noqa: E402
from leaguetst.search.replay import Table  # noqa: E402


def synthetic_rows(n_configs: int | None = None, seeds=(2021,), rng_seed: int = 0) -> list[dict]:
    """Ledger-shaped rows for the first n feasible configs: a smooth decaying curve per seed."""
    rng = np.random.default_rng(rng_seed)
    rows = []
    for i, (cid, config) in enumerate(configs_by_id().items()):
        if n_configs is not None and i >= n_configs:
            break
        quality = 0.4 + 0.05 * (config.d_model == 16) + 0.02 * config.n_layers + rng.normal(0, 0.01)
        for seed in seeds:
            n = int(rng.integers(4, 12))
            curve = list(quality * (1 + np.exp(-np.arange(1, n + 1) / 3)) + rng.normal(0, 0.005, n))
            rows.append({"config_id": cid, "seed": seed, "val_curve": curve, "train_curve": [v * 0.8 for v in curve],
                         "best_val_mse": min(curve), "epochs_run": n, "model_config": config.to_dict()})
    return rows


def test_epoch_k_value_is_the_best_of_the_first_k_epochs() -> None:
    rows = synthetic_rows(3)
    cid = rows[0]["config_id"]
    rows[0]["val_curve"] = [0.9, 0.5, 0.7, 0.2, 0.1]
    rows[0]["epochs_run"] = 5
    table = Table(rows)
    assert ek.epoch_k_value(table, cid, 1) == 0.9
    assert ek.epoch_k_value(table, cid, 3) == 0.5
    assert ek.epoch_k_value(table, cid, 5) == 0.1
    for k in (1, 2, 3):
        assert ek.epoch_k_value(table, cid, k) == min(table.obs[cid][2021].val_curve[:k])


def test_epoch_k_value_of_a_run_shorter_than_k_is_its_best() -> None:
    rows = synthetic_rows(2)
    cid = rows[1]["config_id"]
    rows[1].update({"val_curve": [0.6, 0.3], "train_curve": [0.5, 0.25], "best_val_mse": 0.3, "epochs_run": 2})
    table = Table(rows)
    assert ek.epoch_k_value(table, cid, 3) == 0.3 == table.obs[cid][2021].best


def entries(diffs, referee=None, epochk=None, n=12) -> list[dict]:
    referee = referee if referee is not None else [0.5 + d for d in diffs]
    epochk = epochk if epochk is not None else [0.5] * len(diffs)
    return [{"seed": i, "n": n, "referee_tau": r, "epochk_tau": e, "diff": d}
            for i, (r, e, d) in enumerate(zip(referee, epochk, diffs))]


def test_summarise_matches_scipy_t_interval_and_flags_an_interval_above_zero() -> None:
    diffs = [0.30, 0.25, 0.35, 0.28, 0.32, 0.27]
    alpha = 0.05 / 3
    s = ek.summarise(entries(diffs), alpha)
    d = np.array(diffs)
    half = student_t.ppf(1 - alpha / 2, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    assert s["runs"] == 6 and s["mean_proposals"] == 12
    assert s["diff"] == pytest.approx(d.mean())
    assert s["referee_tau"] == pytest.approx(0.5 + d.mean())
    assert s["epochk_tau"] == pytest.approx(0.5)
    assert s["low"] == pytest.approx(d.mean() - half) and s["high"] == pytest.approx(d.mean() + half)
    assert s["low"] > 0 and s["referee_above_epochk"] is True
    # The same two-sided interval scipy builds directly.
    low, high = student_t.interval(1 - alpha, len(d) - 1, loc=d.mean(), scale=d.std(ddof=1) / np.sqrt(len(d)))
    assert s["low"] == pytest.approx(low) and s["high"] == pytest.approx(high)


def test_summarise_does_not_flag_an_interval_that_covers_zero_or_a_single_run() -> None:
    s = ek.summarise(entries([0.3, -0.2, 0.1, 0.0]), 0.05)
    assert s["low"] < 0 < s["high"] and s["referee_above_epochk"] is False
    one = ek.summarise(entries([0.3]), 0.05)
    assert one["runs"] == 1 and one["diff"] == 0.3
    assert np.isnan(one["low"]) and np.isnan(one["high"]) and one["referee_above_epochk"] is False


def test_out_path_carries_the_tag_and_the_epochk_marker() -> None:
    assert ek.out_path("ETTh1_T336", "e4") == ROOT / "results" / "e5" / "ETTh1_T336_epochk_e4.json"
    assert ek.out_path("ILI_T24", "e4b") == ROOT / "results" / "e5" / "ILI_T24_epochk_e4b.json"
    assert ek.TAGS == ("e4", "e4b")


def test_build_result_uses_the_methods_in_the_file_as_the_family() -> None:
    by_method = {"a": entries([0.1, 0.2, 0.3]), "b": entries([0.0, 0.1, 0.2]), "c": entries([0.2, 0.2, 0.3])}
    result = ek.build_result("ETTh1", 336, 3, "e4", ["results/search/E4/ETTh1_T336/a_runs.jsonl"], by_method)
    assert result["interval_level"] == pytest.approx(1 - 0.05 / 3)
    assert set(result) == {"dataset", "horizon", "k", "tag", "sources", "interval_level", "methods"}
    assert list(result["methods"]) == ["a", "b", "c"]
    assert result["methods"]["a"]["summary"] == ek.summarise(by_method["a"], 0.05 / 3)
    assert result["methods"]["a"]["runs"] == by_method["a"]


def test_score_runs_skips_runs_with_fewer_than_five_pool_proposals() -> None:
    rows = synthetic_rows(30, seeds=(2021, 2022))
    table = Table(rows)
    ids = table.ids
    pool = ids[:20]
    rng = np.random.default_rng(1)
    predicted = {c: float(np.log(table.true_value(c)) + rng.normal(0, 0.01)) for c in pool}
    charge = lambda c: [c, 2021, 10, "full", 10]  # noqa: E731
    runs = [
        {"method": "big", "seed": 0, "charges": [charge(c) for c in pool[:8]] + [charge(pool[0])] * 3},
        {"method": "big", "seed": 1, "charges": [charge(c) for c in pool[5:12]]},
        # Five distinct configs, but only four are in the pool: skipped.
        {"method": "small", "seed": 0, "charges": [charge(c) for c in pool[:4]] + [charge(ids[25])]},
        # Eight charges of four distinct configs: skipped.
        {"method": "small", "seed": 1, "charges": [charge(c) for c in pool[:4]] * 2},
        # Exactly five distinct pool configs: kept.
        {"method": "edge", "seed": 0, "charges": [charge(c) for c in pool[10:15]]},
    ]
    by_method = ek.score_runs(runs, table, 3, predicted)
    assert set(by_method) == {"big", "edge"}
    assert [e["seed"] for e in by_method["big"]] == [0, 1] and [e["n"] for e in by_method["big"]] == [8, 7]
    assert by_method["edge"][0]["n"] == 5
    first = by_method["big"][0]
    proposed = sorted(pool[:8])
    true = [table.true_value(c) for c in proposed]
    assert first["referee_tau"] == pytest.approx(kendalltau([predicted[c] for c in proposed], true)[0])
    assert first["epochk_tau"] == pytest.approx(
        kendalltau([min(table.obs[c][2021].val_curve[:3]) for c in proposed], true)[0])
    assert first["diff"] == pytest.approx(first["referee_tau"] - first["epochk_tau"])


def test_fit_referee_reads_k_and_leaves_the_training_draw_out_of_the_pool(tmp_path: Path) -> None:
    (tmp_path / "ETTh1_T336.json").write_text(json.dumps({"chosen_k": 2}))
    rows = synthetic_rows(600)
    table, space, k, pool, predicted = ek.fit_referee(rows, "ETTh1", 336, fidelity_dir=tmp_path)
    assert k == 2
    ids = [c for c in table.ids if 2021 in table.obs[c]]
    order = np.random.default_rng(ek.DRAW_SEED).permutation(len(ids))
    train = {ids[i] for i in order[ek.N_EVAL:ek.N_EVAL + ek.N_TRAIN]}
    assert len(train) == 300 and len(pool) == len(ids) - 300
    assert set(pool) == set(ids) - train and set(predicted) == set(pool)
    assert all(c in space.choices for c in pool)
    # Deterministic: a second fit gives the same predictions.
    assert ek.fit_referee(rows, "ETTh1", 336, fidelity_dir=tmp_path)[4] == predicted


def test_report_renders_one_table_from_the_epochk_files(tmp_path: Path) -> None:
    assert report.e5_epochk_section(tmp_path) == []
    result = ek.build_result("ILI", 24, 1, "e4b", ["results/e4b/search/ILI_T24/s0-1/grpo_runs.jsonl"],
                             {"grpo_league2": entries([0.30, 0.25, 0.35, 0.28, 0.32, 0.27]),
                              "qwen_prompted_v2": entries([0.3, -0.2, 0.1, 0.0])})
    (tmp_path / "ILI_T24_epochk_e4b.json").write_text(json.dumps(result))
    (tmp_path / "ILI_T24_e4b.json").write_text(json.dumps({"methods": {}}))  # an E5 file: not this table's input
    text = "\n".join(report.e5_epochk_section(tmp_path))
    s = result["methods"]["grpo_league2"]["summary"]
    assert "## A24 addendum 3: the referee against epoch-k ranking on the same proposals" in text
    assert "| setting (tag) | method | search seeds | referee tau | epoch-k tau | diff [interval] | referee above epoch-k |" in text
    assert (f"| ILI T=24 (e4b, k=1) | grpo_league2 | 6 | {s['referee_tau']:.3f} | 0.500 | "
            f"{s['diff']:+.3f} [{s['low']:+.3f}, {s['high']:+.3f}] | yes |") in text
    assert "| ILI T=24 (e4b, k=1) | qwen_prompted_v2 | 4 |" in text and text.count("| no |") == 1
    assert text.count("\n## ") == 1
