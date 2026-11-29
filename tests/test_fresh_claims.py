"""A25's fresh-seed E4 comparisons, A30's not-run tests and the per-claim K7 rule (A31), on synthetic data."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from leaguetst.search import configs_by_id  # noqa: E402
from leaguetst.search.fresh import FRESH_SEEDS, fresh_claim_values, fresh_means, run_pick  # noqa: E402
from leaguetst.search.replay import METHODS, Space, Table, run_method  # noqa: E402

import replay  # noqa: E402


@pytest.fixture(scope="module")
def table() -> Table:
    rng = np.random.default_rng(0)
    rows = []
    for cid, config in configs_by_id().items():
        quality = 0.4 + 0.05 * (config.d_model == 16) + 0.02 * config.n_layers + rng.normal(0, 0.01)
        for seed in (1, 2, 3):
            n = int(rng.integers(8, 31))
            curve = list(quality * (1 + np.exp(-np.arange(1, n + 1) / 3)) + rng.normal(0, 0.005, n))
            rows.append({"config_id": cid, "seed": seed, "val_curve": curve, "train_curve": [v * 0.8 for v in curve],
                         "best_val_mse": min(curve), "epochs_run": n, "model_config": config.to_dict()})
    return Table(rows)


def write_runs(table: Table, path: Path) -> list[dict]:
    space = Space(table.ids)
    runs = []
    for method, name in (("random", "arm_a"), ("re", "arm_b")):
        for seed in (4, 2, 0, 1, 3):  # out of order on purpose
            oracle = run_method(METHODS[method](), table, space, 1800, seed)
            runs.append({"method": name, "seed": seed, "spent": oracle.spent, "trace": oracle.trace})
    path.mkdir(parents=True, exist_ok=True)
    (path / "x_runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs))
    return runs


def pick_rows(table: Table, skip: str | None = None) -> list[dict]:
    rows = []
    for i, cid in enumerate(table.ids):
        if cid == skip:
            continue
        for seed in FRESH_SEEDS:
            rows.append({"config_id": cid, "seed": seed, "best_val_mse": 0.3 + 0.001 * i + 0.01 * (seed - 4001)})
    return rows


def test_values_are_the_picks_fresh_means_in_seed_order(table, tmp_path):
    runs = write_runs(table, tmp_path)
    rows = pick_rows(table)
    fresh = fresh_means(rows)
    a, b = fresh_claim_values(table, tmp_path, rows, "arm_a", "arm_b", "fresh@25")
    expected_a = [fresh[run_pick(r, table, 25)] for r in sorted((r for r in runs if r["method"] == "arm_a"), key=lambda r: r["seed"])]
    assert a == pytest.approx(expected_a) and len(b) == 5
    cid = run_pick(runs[0], table, 25)
    assert fresh[cid] == pytest.approx(np.mean([0.3 + 0.001 * table.ids.index(cid) + 0.01 * k for k in (0, 1)]))


def test_a_pick_without_fresh_seeds_refuses(table, tmp_path):
    runs = write_runs(table, tmp_path)
    missing = run_pick(sorted((r for r in runs if r["method"] == "arm_a"), key=lambda r: r["seed"])[0], table, 25)
    with pytest.raises(ValueError):
        fresh_claim_values(table, tmp_path, pick_rows(table, skip=missing), "arm_a", "arm_b", "fresh@25")


def claim(name, family, a, b, dataset="ILI", horizon=24, metric="auc", not_run=False):
    c = {"name": name, "family": family, "a_values": a, "b_values": b, "lower_is_better": True,
         "p": 1.0 if not_run else 0.001, "source": {"dataset": dataset, "horizon": horizon, "metric": metric}}
    if not_run:
        c["not_run"] = True
    return c


def test_not_run_tests_keep_the_family_size(monkeypatch):
    monkeypatch.setattr(replay, "k7_passes", lambda dataset, horizon: True)
    # Six tests with p 0.001 at Holm over 6 all reject; one not-run test (p 1) keeps the size at 6.
    claims = [claim(f"t{i}", "f", [0.1] * 5, [0.2] * 5) for i in range(5)] + [claim("nr", "f", [], [], not_run=True)]
    replay.assign_wins(claims)
    assert [c["claims_win"] for c in claims] == [True] * 5 + [False]


def test_k7_fallback_follows_each_claims_own_table(monkeypatch):
    monkeypatch.setattr(replay, "k7_passes", lambda dataset, horizon: dataset != "ILI")
    claims = [claim("ili auc", "f", [0.1] * 5, [0.2] * 5),
              claim("ili fresh", "g", [0.1] * 5, [0.2] * 5, metric="fresh@25"),
              claim("etth1 fresh", "h", [0.1] * 5, [0.2] * 5, dataset="ETTh1", horizon=336, metric="fresh@25")]
    replay.assign_wins(claims)
    assert claims[0]["claims_win"] is False and claims[0]["k7_fallback"] is True
    assert claims[1]["claims_win"] is True and "k7_fallback" not in claims[1]
    assert claims[2]["claims_win"] is True and "k7_fallback" not in claims[2]
