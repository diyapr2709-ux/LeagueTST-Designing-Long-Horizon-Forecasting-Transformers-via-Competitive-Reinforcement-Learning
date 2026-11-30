"""E4b analysis on a synthetic repository: pick lists, the registered tests, claims that gates G4 and G5 recompute."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from leaguetst.search import configs_by_id  # noqa: E402
from leaguetst.search.replay import METHODS, Space, Table, run_method  # noqa: E402

import e4b_analysis  # noqa: E402
import gates  # noqa: E402

HORIZON = {"ILI": 24, "ETTh1": 336}


def e1_rows(dataset: str, offset: float) -> list[dict]:
    rng = np.random.default_rng(len(dataset))
    rows = []
    for cid, config in configs_by_id().items():
        quality = offset + 0.02 * config.n_layers + 0.03 * config.instance_norm + rng.normal(0, 0.01)
        for seed in (2021, 2022, 2023):
            n = int(rng.integers(8, 31))
            curve = list(quality * (1 + np.exp(-np.arange(1, n + 1) / 3)) + rng.normal(0, 0.004, n))
            rows.append({"item": "E1", "dataset": dataset, "horizon": HORIZON[dataset], "config_id": cid, "seed": seed,
                         "val_curve": curve, "train_curve": [v * 0.8 for v in curve], "best_val_mse": min(curve),
                         "epochs_run": n, "epochs_charged": n, "model_config": config.to_dict()})
    return rows


def write_runs(path: Path, table: Table, arms: dict[str, str], seeds) -> list[dict]:
    space = Space(table.ids)
    path.mkdir(parents=True, exist_ok=True)
    runs = []
    for name, method in arms.items():
        for seed in seeds:
            oracle = run_method(METHODS[method](), table, space, 3000, seed)
            runs.append({"method": name, "seed": seed, "spent": oracle.spent, "trace": oracle.trace,
                         "charges": [list(c) for c in oracle.charges], "proposals": len(oracle.charged)})
    by_method: dict[str, list] = {}
    for run in runs:
        by_method.setdefault(run["method"], []).append(run)
    for name, group in by_method.items():
        (path / f"{name}_runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in group))
    return runs


@pytest.fixture()
def repo(tmp_path, monkeypatch):
    ledger_rows = e1_rows("ILI", 0.2) + e1_rows("ETTh1", 1.0)
    tables = {d: Table([r for r in ledger_rows if r["dataset"] == d]) for d in HORIZON}
    for dataset, table in tables.items():
        src = "ETTh1" if dataset == "ILI" else "ILI"
        name = f"{dataset}_T{HORIZON[dataset]}"
        e4b = tmp_path / "results" / "e4b" / "search" / name
        write_runs(e4b / "s0-4", table, {f"grpo_league2_from_{src}": "re", f"grpo_league_e4_from_{src}": "random",
                                         "qwen_prompted_v2": "random", f"grpo_none2_from_{src}": "random"}, range(0, 5))
        write_runs(e4b / "s5-9", table, {f"grpo_league2_from_{src}": "re", f"grpo_league_e4_from_{src}": "random",
                                         "qwen_prompted_v2": "random"}, range(5, 10))
        write_runs(tmp_path / "results" / "search" / "E3" / name, table,
                   {"re": "re", "tpe": "random", "qwen_prompted": "random"}, range(0, 12))
        write_runs(tmp_path / "results" / "search" / "E4" / name, table, {f"grpo_league_from_{src}": "random"}, range(0, 10))
    (tmp_path / "results").mkdir(exist_ok=True)
    ledger = tmp_path / "results" / "ledger.jsonl"
    ledger.write_text("".join(json.dumps(r) + "\n" for r in ledger_rows))
    for module in (e4b_analysis, gates):
        monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(e4b_analysis, "OUT", tmp_path / "results" / "e4b")
    monkeypatch.setattr(e4b_analysis, "CLAIMS", tmp_path / "docs" / "claims" / "E4b.json")
    monkeypatch.setattr(gates, "LEDGER", ledger)
    monkeypatch.setattr(gates, "SEARCH_ROOTS", {"E4b": tmp_path / "results" / "e4b" / "search"})
    return tmp_path, tables


def add_pick_rows(root: Path, tables: dict[str, Table]) -> None:
    rows = []
    for dataset, table in tables.items():
        for path in sorted((root / "results" / "e4b" / "picks").glob(f"{dataset}_T*_ids_*.txt")):
            for cid in path.read_text().split():
                for seed in (4001, 4002):
                    rows.append({"item": "PICK_E4B", "dataset": dataset, "horizon": HORIZON[dataset], "config_id": cid,
                                 "seed": seed, "best_val_mse": table.true_value(cid) + 0.001 * (seed - 4001)})
    with open(root / "results" / "ledger.jsonl", "a") as handle:
        handle.write("".join(json.dumps(r) + "\n" for r in rows))


def test_collect_then_analyze_then_gates(repo):
    root, tables = repo
    with pytest.raises(ValueError):  # no fresh seeds yet: the analysis refuses rather than drop picks
        e4b_analysis.analyze(tuple(range(10)))
    for dataset in HORIZON:
        e4b_analysis.collect(dataset, tuple(range(10)))
    listed = (root / "results" / "e4b" / "picks" / "ILI_T24_ids_1.txt").read_text().split()
    assert listed and len(listed) == len(set(listed))
    e4b_analysis.collect("ILI", tuple(range(10)))  # nothing new the second time
    assert not (root / "results" / "e4b" / "picks" / "ILI_T24_ids_2.txt").exists()
    add_pick_rows(root, tables)
    assert e4b_analysis.analyze(tuple(range(10))) == 0

    claims = json.loads((root / "docs" / "claims" / "E4b.json").read_text())["claims"]
    names = [c["name"] for c in claims]
    assert len(claims) == 12 and sum(c["family"] == "E4b primary" for c in claims) == 8
    ili = {c["source"]["baseline"]: c for c in claims if c["source"]["dataset"] == "ILI"}
    assert set(ili) == {"grpo_league_e4_from_ETTh1", "qwen_prompted_v2", "re", "tpe", "qwen_prompted", "grpo_none2_from_ETTh1"}
    assert ili["re"]["seeds"] == list(range(10)) and ili["qwen_prompted"]["seeds"] == list(range(10))
    # none2 ran only seeds 0-4: the test uses those pairs, and the worst case imputes the missing 5-9 against league2.
    none2 = ili["grpo_none2_from_ETTh1"]
    assert none2["seeds"] == [0, 1, 2, 3, 4] and none2["worst_case"]["failed_or_missing"]["comparator"] == [5, 6, 7, 8, 9]
    # league2 replays RE with the same seeds as E3's re: identical runs, zero differences, p 1.
    assert np.allclose(ili["re"]["a_values"], ili["re"]["b_values"]) and ili["re"]["p"] == 1.0
    for c in claims:
        assert c["claims_win"] is False or (c["rejected_after_holm"] and c["paired_interval"]["high"] < 0)
    analysis = json.loads((root / "results" / "e4b" / "analysis.json").read_text())
    assert set(analysis["targets"]["ILI"]["mechanism"]) >= {"grpo_league2_from_ETTh1", "re", "qwen_prompted_v2"}
    assert analysis["targets"]["ILI"]["pick_backend_bridge"]["configs"] == 0

    ok, detail = gates.g4("E4b")
    assert ok, detail
    ok, detail = gates.g5("E4b")
    assert ok, detail
    # A claim edited by hand no longer recomputes.
    claims[0]["a_values"][0] += 0.01
    (root / "docs" / "claims" / "E4b.json").write_text(json.dumps({"claims": claims}))
    ok, detail = gates.g4("E4b")
    assert not ok and "differ" in detail
    assert names[0] in detail


def test_report_renders_e4b_and_skips_it_in_the_e4_style_table(repo):
    import report

    root, tables = repo
    for dataset in HORIZON:
        e4b_analysis.collect(dataset, tuple(range(10)))
    add_pick_rows(root, tables)
    e4b_analysis.analyze(tuple(range(10)))
    original = report.ROOT
    try:
        report.ROOT = root
        assert report.e4b_section()[-1].startswith("|")
        assert not any("E4b" in line for line in report.claims_section())
        (root / "results" / "e4b" / "analysis.json").unlink()
        assert report.e4b_section()[-1] == "Not run yet."
    finally:
        report.ROOT = original
