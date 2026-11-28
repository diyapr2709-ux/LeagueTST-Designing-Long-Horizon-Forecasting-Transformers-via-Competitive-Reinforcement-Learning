"""scripts/ablations/revin_on_reference.py (AB3 addendum 6) on a synthetic table: restriction, runs, scoring, guards."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "ablations"))

import common  # noqa: E402
import llm_tests  # noqa: E402
import revin_on_reference as rr  # noqa: E402

from leaguetst.search import configs_by_id  # noqa: E402
from leaguetst.search.replay import FULL_RUN_EPOCHS, Space, Table, random_search, run_method  # noqa: E402


@pytest.fixture(scope="module")
def table() -> Table:
    rng = np.random.default_rng(1)
    rows = []
    for cid, config in configs_by_id().items():
        quality = 0.4 + 0.04 * (not config.instance_norm) + 0.02 * config.n_layers
        for seed in (2021, 2022, 2023):
            n = int(rng.integers(10, 31))
            curve = list(quality * (1 + np.exp(-np.arange(1, n + 1) / 3)) + rng.normal(0, 0.005, n))
            rows.append({"config_id": cid, "seed": seed, "val_curve": curve, "train_curve": [v * 0.8 for v in curve],
                         "best_val_mse": min(curve), "epochs_run": n, "model_config": config.to_dict()})
    return Table(rows)


@pytest.fixture(scope="module")
def space(table) -> Space:
    return Space(table.ids)


def test_restriction_is_the_revin_on_half(space):
    on = rr.revin_on_ids(space)
    assert 0 < len(on) < len(space.ids)
    assert all(space.choices[c]["instance_norm"] for c in on)
    assert set(on) == {c for c in space.ids if not llm_tests.revin_off(c)}  # addendum 4's id rule agrees
    assert rr.revin_on_space(space).ids == sorted(on)


def test_restriction_matches_the_decoding_trie_of_r0(space):
    """The reference restricts the search to the configs R0's trie allows (llm_mps_repaired.revin_on_ids)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("llm_mps_repaired", ROOT / "scripts" / "ablations" / "llm_mps_repaired.py")
    rep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rep)
    assert rep.revin_on_ids(space) == rr.revin_on_ids(space)


def test_constants_are_e3s():
    assert rr.SEEDS == 30 and rr.DATASET == "ILI" and rr.METHOD == "random_revin_on"
    assert common.MAX_EPOCHS == 100 * FULL_RUN_EPOCHS
    assert rr.RESULT == common.OUT / "revin-on-random.json" and rr.RUNS == common.OUT / "revin-on-random" / "ILI_T24.jsonl"


@pytest.fixture(scope="module")
def runs(table, monkeypatch_module):
    monkeypatch_module.setattr(rr, "load_table", lambda dataset: (table, Space(table.ids)))
    return common.replay(lambda: rr.build("ILI"), [rr.METHOD], 4, workers=1)


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_runs_are_e3_random_on_the_restricted_space(runs, table, space):
    on = set(rr.revin_on_ids(space))
    assert [r["seed"] for r in runs] == [0, 1, 2, 3] and {r["method"] for r in runs} == {rr.METHOD}
    for r in runs:
        assert all(c[0] in on for c in r["charges"]) and r["spent"] <= common.MAX_EPOCHS
        same = run_method(random_search, table, Space(sorted(on)), common.MAX_EPOCHS, r["seed"], 0.0)
        assert [list(c) for c in same.charges] == r["charges"]       # E3's random search, seed for seed
    assert llm_tests.revin_off_share(runs) == 0.0


def test_analyze_scores_on_the_full_table(runs, table, space):
    result = rr.analyze(runs, table, space)
    assert result["seeds"] == 4 and result["seed_list"] == [0, 1, 2, 3] and result["share_off"] == 0.0
    assert result["revin_on_configs"] == len(rr.revin_on_ids(space)) and result["space_configs"] == len(space.ids)
    expected = common.by_seed(runs, rr.METHOD, table)
    assert [result["auc_by_seed"][str(s)] for s in range(4)] == pytest.approx([expected[s] for s in range(4)])
    assert result["auc"]["mean"] == pytest.approx(np.mean(list(expected.values())))
    assert result["best_regret_by_revin"]["revin_on"] == pytest.approx(0.0)  # the toy table's best is RevIN-on
    assert "no test" in result["label"]


def test_main_refuses_a_dirty_tree(monkeypatch):
    monkeypatch.setattr(rr, "code_hash", lambda: "0123abcd-dirty")
    with pytest.raises(SystemExit, match="uncommitted"):
        rr.main()


def test_main_refuses_until_registered(monkeypatch, tmp_path):
    monkeypatch.setattr(rr, "code_hash", lambda: "0123abcd")
    prereg = tmp_path / "prereg.md"
    prereg.write_text("### AB3 addendum 6 ... sha256 <sha256>\n")
    monkeypatch.setattr(rr, "PREREG", prereg)
    with pytest.raises(SystemExit, match="not registered"):
        rr.main()
    assert not rr.registered(prereg) and not rr.registered(tmp_path / "absent.md")


def test_main_writes_runs_and_result_once_registered(monkeypatch, tmp_path, table):
    prereg = tmp_path / "prereg.md"
    prereg.write_text(f"revin_on_reference.py, sha256 {common.sha256(Path(rr.__file__))}\n")
    monkeypatch.setattr(rr, "code_hash", lambda: "0123abcd")
    monkeypatch.setattr(rr, "PREREG", prereg)
    monkeypatch.setattr(rr, "RESULT", tmp_path / "revin-on-random.json")
    monkeypatch.setattr(rr, "RUNS", tmp_path / "revin-on-random" / "ILI_T24.jsonl")
    monkeypatch.setattr(rr, "load_table", lambda dataset: (table, Space(table.ids)))
    monkeypatch.setattr(rr, "provenance", lambda script, inputs: {"script": "scripts/ablations/revin_on_reference.py", "inputs": list(inputs)})
    assert rr.registered(prereg)
    assert rr.main(seeds=2, workers=1) == 0
    result = json.loads((tmp_path / "revin-on-random.json").read_text())
    assert result["seeds"] == 2 and result["share_off"] == 0.0 and result["provenance"]["inputs"] == ["results/ledger.jsonl"]
    assert len(common.read_runs(tmp_path / "revin-on-random" / "ILI_T24.jsonl")) == 2
