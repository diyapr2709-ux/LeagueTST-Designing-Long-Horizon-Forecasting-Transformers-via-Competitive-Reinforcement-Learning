"""E4b analysis on a synthetic repository: registration, interim-look guard, pick lists, the registered tests,
claims that gates G4 and G5 recompute, and the full registered family when a target has no runs (critic B1)."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from leaguetst.search import configs_by_id, e4b_registry  # noqa: E402
from leaguetst.search.replay import METHODS, Space, Table, run_method  # noqa: E402

import e4b_analysis  # noqa: E402
import gates  # noqa: E402

HORIZON = {"ILI": 24, "ETTh1": 336}
SOURCE = {"ILI": "ETTh1", "ETTh1": "ILI"}
AFTER_DEADLINE = datetime.fromisoformat("2026-12-02T09:00:00-05:00")
BEFORE_DEADLINE = datetime.fromisoformat("2026-12-01T09:00:00-05:00")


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


def write_runs(path: Path, table: Table, arms: dict[str, str], seeds) -> None:
    space = Space(table.ids)
    path.mkdir(parents=True, exist_ok=True)
    for name, method in arms.items():
        runs = []
        for seed in seeds:
            oracle = run_method(METHODS[method](), table, space, 3000, seed)
            runs.append({"method": name, "seed": seed, "spent": oracle.spent, "trace": oracle.trace,
                         "charges": [list(c) for c in oracle.charges], "proposals": len(oracle.charged)})
        (path / f"{name}_runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs))


def build_repo(root: Path, targets_with_e4b: tuple[str, ...]) -> dict[str, Table]:
    ledger_rows = e1_rows("ILI", 0.2) + e1_rows("ETTh1", 1.0)
    tables = {d: Table([r for r in ledger_rows if r["dataset"] == d]) for d in HORIZON}
    for dataset, table in tables.items():
        src, name = SOURCE[dataset], f"{dataset}_T{HORIZON[dataset]}"
        if dataset in targets_with_e4b:
            e4b = root / "results" / "e4b" / "search" / name
            twenty = {f"grpo_league2_from_{src}": "re", f"grpo_league_e4_from_{src}": "random", "qwen_prompted_v2": "random"}
            write_runs(e4b / "s0-9", table, {**twenty, f"grpo_none2_from_{src}": "random",
                                             f"grpo_norelabel2_from_{src}": "random"}, range(0, 10))
            write_runs(e4b / "s10-19", table, twenty, range(10, 20))
        write_runs(root / "results" / "search" / "E3" / name, table,
                   {"re": "re", "tpe": "random", "random": "random", "asha": "random", "qwen_prompted": "random"}, range(0, 21))
        write_runs(root / "results" / "search" / "E4" / name, table, {f"grpo_league_from_{src}": "random"}, range(0, 10))
    (root / "docs").mkdir(parents=True, exist_ok=True)
    (root / "docs" / "e4b_registration.json").write_text(json.dumps(e4b_registry.build(), indent=1) + "\n")
    (root / "results" / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ledger_rows))
    return tables


def point_at(root: Path, monkeypatch) -> None:
    for module in (e4b_analysis, gates):
        monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(e4b_analysis, "OUT", root / "results" / "e4b")
    monkeypatch.setattr(e4b_analysis, "CLAIMS", root / "docs" / "claims" / "E4b.json")
    monkeypatch.setattr(gates, "LEDGER", root / "results" / "ledger.jsonl")
    monkeypatch.setattr(gates, "SEARCH_ROOTS", {"E4b": root / "results" / "e4b" / "search"})


def add_pick_rows(root: Path, tables: dict[str, Table]) -> None:
    rows = []
    for dataset, table in tables.items():
        for path in sorted((root / "results" / "e4b" / "picks").glob(f"{dataset}_T*_ids_*.txt")):
            for cid in path.read_text().split():
                for seed in (4001, 4002):
                    rows.append({"item": "PICK_E4B", "dataset": dataset, "horizon": HORIZON[dataset], "config_id": cid,
                                 "seed": seed, "best_val_mse": table.true_value(cid) + 0.001 * (seed - 4001),
                                 "device": "cuda", "gpu": "NVIDIA A100"})
    with open(root / "results" / "ledger.jsonl", "a") as handle:
        handle.write("".join(json.dumps(r) + "\n" for r in rows))


def test_committed_registration_matches_its_builder():
    committed = json.loads((ROOT / "docs" / "e4b_registration.json").read_text())
    assert committed == e4b_registry.build()
    assert committed["families"] == {"E4b primary": 8, "E4b attribution": 6}
    assert len(committed["claims"]) == 14 and len({c["name"] for c in committed["claims"]}) == 14
    primary = [c for c in committed["claims"] if c["family"] == "E4b primary"]
    assert all(c["seeds"] == list(range(20)) for c in primary)


def test_collect_analyze_and_gates(tmp_path, monkeypatch):
    tables = build_repo(tmp_path, ("ILI", "ETTh1"))
    point_at(tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as stop:  # no fresh seeds yet: no analysis before the picks deadline (B2, D13)
        e4b_analysis.analyze(BEFORE_DEADLINE)
    assert "PICK_E4B" in str(stop.value)
    e4b_analysis.collect(BEFORE_DEADLINE)
    listed = (tmp_path / "results" / "e4b" / "picks" / "ILI_T24_ids_1.txt").read_text().split()
    assert listed and len(listed) == len(set(listed))
    e4b_analysis.collect(BEFORE_DEADLINE)  # nothing new the second time
    assert not (tmp_path / "results" / "e4b" / "picks" / "ILI_T24_ids_2.txt").exists()
    add_pick_rows(tmp_path, tables)
    assert e4b_analysis.analyze(BEFORE_DEADLINE) == 0

    claims = json.loads((tmp_path / "docs" / "claims" / "E4b.json").read_text())["claims"]
    assert len(claims) == 14 and not any(c.get("not_run") for c in claims)
    ili = {c["source"]["baseline"]: c for c in claims if c["source"]["dataset"] == "ILI"}
    assert ili["re"]["seeds"] == list(range(20)) and ili["qwen_prompted"]["seeds"] == list(range(10))
    # league2 replays RE with the same seeds as E3's re: identical runs, zero differences, p 1.
    assert np.allclose(ili["re"]["a_values"], ili["re"]["b_values"]) and ili["re"]["p"] == 1.0
    assert ili["re"]["random_row"]["pairs"] == 20 and "wilcoxon_p" in ili["tpe"] and "negative_pairs" in ili["tpe"]
    assert set(ili["re"]["per_budget"]) == {"25", "50"}
    for c in claims:
        assert c["claims_win"] is False or (c["rejected_after_holm"] and c["paired_interval"]["high"] < 0)
    analysis = json.loads((tmp_path / "results" / "e4b" / "analysis.json").read_text())
    assert len(analysis["descriptive"]) == 22
    mech = analysis["targets"]["ILI"]["mechanism"]
    assert {"grpo_league2_from_ETTh1", "re", "qwen_prompted_v2", "random", "asha"} <= set(mech)
    assert 0.0 <= mech["re"]["near_repeat_share"] <= 1.0
    assert analysis["targets"]["ILI"]["pick_backend_bridge"]["pick_e4b_devices"] == ["cuda NVIDIA A100"]
    assert "grpo_league2_from_ETTh1 minus qwen_prompted_v2" in analysis["targets"]["ILI"]["mechanism_predictions"]

    assert gates.g4("E4b") == (True, gates.g4("E4b")[1]), gates.g4("E4b")[1]
    ok, detail = gates.g5("E4b")
    assert ok, detail
    # A claim edited by hand no longer recomputes; a dropped claim breaks the registered set.
    edited = json.loads(json.dumps(claims))
    edited[0]["a_values"][0] += 0.01
    (tmp_path / "docs" / "claims" / "E4b.json").write_text(json.dumps({"claims": edited}))
    ok, detail = gates.g4("E4b")
    assert not ok and "differ" in detail
    (tmp_path / "docs" / "claims" / "E4b.json").write_text(json.dumps({"claims": claims[:-1]}))
    ok, detail = gates.g4("E4b")
    assert not ok and "registration" in detail


def test_a_target_without_runs_keeps_the_registered_families(tmp_path, monkeypatch):
    tables = build_repo(tmp_path, ("ILI",))
    point_at(tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as stop:  # B2: no interim look while registered runs are out
        e4b_analysis.analyze(BEFORE_DEADLINE)
    assert "refused" in str(stop.value)
    e4b_analysis.collect(AFTER_DEADLINE)
    add_pick_rows(tmp_path, tables)
    e4b_analysis.analyze(AFTER_DEADLINE)
    claims = json.loads((tmp_path / "docs" / "claims" / "E4b.json").read_text())["claims"]
    families = {f: [c for c in claims if c["family"] == f] for f in ("E4b primary", "E4b attribution")}
    assert len(families["E4b primary"]) == 8 and len(families["E4b attribution"]) == 6
    ett = [c for c in claims if c["source"]["dataset"] == "ETTh1"]
    assert len(ett) == 7 and all(c["not_run"] and c["p"] == 1.0 for c in ett)
    ok, detail = gates.g4("E4b")
    assert ok, detail
    # With p 0.01 on the four ILI primary tests, Holm over the registered eight does not reject (0.01 > 0.05/8).
    for c in families["E4b primary"]:
        if not c.get("not_run"):
            c["p"] = 0.01
    e4b_analysis.assign_wins(claims)
    assert not any(c["rejected_after_holm"] for c in families["E4b primary"])


def test_a_failed_run_counts_as_done_for_the_guard_and_as_worst_case(tmp_path, monkeypatch):
    tables = build_repo(tmp_path, ("ILI", "ETTh1"))
    point_at(tmp_path, monkeypatch)
    shard = tmp_path / "results" / "e4b" / "search" / "ILI_T24" / "s10-19"
    path = shard / "grpo_league2_from_ETTh1_runs.jsonl"
    runs = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text("".join(json.dumps(r) + "\n" for r in runs if r["seed"] != 13))
    with pytest.raises(SystemExit):
        e4b_analysis.collect(BEFORE_DEADLINE)
    (shard / "errors.jsonl").write_text(json.dumps({"phase": "train", "error": "RuntimeError('log-probabilities differ')",
                                                    "run_names": ["grpo_league2_ETTh1_seed113"]}) + "\n")
    e4b_analysis.collect(BEFORE_DEADLINE)
    add_pick_rows(tmp_path, tables)
    e4b_analysis.analyze(BEFORE_DEADLINE)
    claims = json.loads((tmp_path / "docs" / "claims" / "E4b.json").read_text())["claims"]
    tpe = [c for c in claims if c["name"] == "ILI T24 grpo_league2_from_ETTh1 vs tpe fresh@25+50"][0]
    assert 13 not in tpe["seeds"] and tpe["worst_case"]["failed_or_missing"]["test"] == [13]


def test_report_renders_e4b_and_skips_it_in_the_e4_style_table(tmp_path, monkeypatch):
    import report

    tables = build_repo(tmp_path, ("ILI", "ETTh1"))
    point_at(tmp_path, monkeypatch)
    e4b_analysis.collect(BEFORE_DEADLINE)
    add_pick_rows(tmp_path, tables)
    e4b_analysis.analyze(BEFORE_DEADLINE)
    monkeypatch.setattr(report, "ROOT", tmp_path)
    text = report.e4b_section()
    assert text[-1].startswith("|") and any("random vs same comparator" in line for line in text)
    assert not any("E4b" in line for line in report.claims_section())
    (tmp_path / "results" / "e4b" / "analysis.json").unlink()
    assert report.e4b_section()[-1] == "Not run yet."


def test_worst_case_follows_the_registered_rule(tmp_path, monkeypatch):
    """D5: real values stay where an arm has them; only missing, failed or retried seeds are imputed, with the worst
    and best over every observed value of both arms."""
    from leaguetst.eval.paired import paired_permutation_test
    from leaguetst.search.e4b_endpoint import arm_values, load_runs_tree
    from leaguetst.search.fresh import fresh_means

    tables = build_repo(tmp_path, ("ILI", "ETTh1"))
    point_at(tmp_path, monkeypatch)
    shard = tmp_path / "results" / "e4b" / "search" / "ILI_T24" / "s0-9"
    errors = [{"phase": "train", "run_names": ["grpo_league2_ETTh1_seed102"],
               "error": "RuntimeError('sampled and scored log-probabilities differ by 0.061')"}]
    errors += [{"phase": "search", "error": "lost", "run_names": [f"grpo_none2_from_ETTh1:{s}"]} for s in range(5, 10)]
    (shard / "errors.jsonl").write_text("".join(json.dumps(e) + "\n" for e in errors))
    for name, keep in (("grpo_league2_from_ETTh1", lambda s: s != 2), ("grpo_none2_from_ETTh1", lambda s: s < 5)):
        path = shard / f"{name}_runs.jsonl"
        runs = [json.loads(line) for line in path.read_text().splitlines()]
        path.write_text("".join(json.dumps(r) + "\n" for r in runs if keep(r["seed"])))
    e4b_analysis.collect(BEFORE_DEADLINE)
    add_pick_rows(tmp_path, tables)
    e4b_analysis.analyze(BEFORE_DEADLINE)
    claims = json.loads((tmp_path / "docs" / "claims" / "E4b.json").read_text())["claims"]
    rows = [json.loads(line) for line in (tmp_path / "results" / "ledger.jsonl").read_text().splitlines()]
    fresh = fresh_means([r for r in rows if r["item"] == "PICK_E4B" and r["dataset"] == "ILI"])
    e4b_runs = load_runs_tree(tmp_path / "results" / "e4b" / "search" / "ILI_T24")
    none2 = [c for c in claims if c["name"] == "ILI T24 grpo_league2_from_ETTh1 vs grpo_none2_from_ETTh1 fresh@25+50"][0]
    assert none2["seeds"] == [0, 1, 3, 4] and none2.get("not_run")  # four pairs, fewer than five (rule 6)
    tpe = [c for c in claims if c["name"] == "ILI T24 grpo_league2_from_ETTh1 vs tpe fresh@25+50"][0]
    a = arm_values(tables["ILI"], e4b_runs, fresh, "grpo_league2_from_ETTh1", range(20))
    b = arm_values(tables["ILI"], load_runs_tree(tmp_path / "results" / "search" / "E3" / "ILI_T24"), fresh, "tpe", range(20))
    seen = list(a.values()) + list(b.values())
    wa = np.array([a[s] if s in a else max(seen) for s in range(20)])
    wb = np.array([b[s] for s in range(20)])
    assert tpe["worst_case"]["failed_or_missing"] == {"test": [2], "comparator": []}
    assert np.isclose(tpe["worst_case"]["diff"], float(np.mean(wa - wb)))
    assert np.isclose(tpe["worst_case"]["p"], paired_permutation_test(wa, wb)["p"])
    # The comparator missing a seed never removes the test arm's real value there.
    norelabel = [c for c in claims if c["name"] == "ILI T24 grpo_league2_from_ETTh1 vs grpo_norelabel2_from_ETTh1 fresh@25+50"][0]
    assert norelabel["worst_case"]["failed_or_missing"] == {"test": [2], "comparator": []}


def test_retried_policies_and_onpolicy_stops_are_counted(tmp_path, monkeypatch):
    tables = build_repo(tmp_path, ("ILI", "ETTh1"))
    point_at(tmp_path, monkeypatch)
    shard = tmp_path / "results" / "e4b" / "search" / "ILI_T24" / "s10-19"
    starts = [{"kind": "train", "run_name": "grpo_league2_ETTh1_seed111", "time": t} for t in (1.0, 2.0)]
    starts.append({"kind": "train", "run_name": "grpo_league2_ETTh1_seed112", "time": 3.0})
    (shard / "starts.jsonl").write_text("".join(json.dumps(x) + "\n" for x in starts))
    stops = [{"phase": "train", "error": "RuntimeError('sampled and scored log-probabilities differ by 0.07')",
              "run_names": [f"grpo_league_e4_ETTh1_seed{100 + s}"]} for s in (10, 12, 14)]
    (shard / "errors.jsonl").write_text("".join(json.dumps(x) + "\n" for x in stops))
    e4b_analysis.collect(BEFORE_DEADLINE)
    add_pick_rows(tmp_path, tables)
    e4b_analysis.analyze(BEFORE_DEADLINE)
    analysis = json.loads((tmp_path / "results" / "e4b" / "analysis.json").read_text())
    k2 = analysis["targets"]["ILI"]["k_e4b_2_onpolicy_stops"]
    assert k2["grpo_league_e4_from_ETTh1"] == {"stops": [10, 12, 14], "passes": False}
    assert k2["grpo_league2_from_ETTh1"]["passes"]
    tpe = [c for c in analysis["claims"] if c["name"] == "ILI T24 grpo_league2_from_ETTh1 vs tpe fresh@25+50"][0]
    assert 11 in tpe["seeds"] and tpe["worst_case"]["retried"]["test"] == [11]
    assert tpe["worst_case"]["failed_or_missing"]["test"] == [11]


def test_after_the_picks_deadline_missing_picks_are_missing_seeds(tmp_path, monkeypatch):
    from leaguetst.search.e4b_endpoint import load_runs_tree, picks_of

    tables = build_repo(tmp_path, ("ILI", "ETTh1"))
    point_at(tmp_path, monkeypatch)
    e4b_analysis.collect(BEFORE_DEADLINE)
    add_pick_rows(tmp_path, tables)
    run = [r for r in load_runs_tree(tmp_path / "results" / "e4b" / "search" / "ILI_T24")
           if r["method"] == "grpo_league2_from_ETTh1" and r["seed"] == 4][0]
    dropped = set(picks_of(run, tables["ILI"]))
    rows = [json.loads(line) for line in (tmp_path / "results" / "ledger.jsonl").read_text().splitlines()]
    kept = [r for r in rows if not (r["item"] == "PICK_E4B" and r["dataset"] == "ILI" and r["config_id"] in dropped)]
    (tmp_path / "results" / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept))
    with pytest.raises(SystemExit):
        e4b_analysis.analyze(BEFORE_DEADLINE)
    e4b_analysis.analyze(datetime.fromisoformat("2026-12-02T15:00:00-05:00"))
    analysis = json.loads((tmp_path / "results" / "e4b" / "analysis.json").read_text())
    tpe = [c for c in analysis["claims"] if c["name"] == "ILI T24 grpo_league2_from_ETTh1 vs tpe fresh@25+50"][0]
    assert 4 not in tpe["seeds"] and 4 in tpe["worst_case"]["failed_or_missing"]["test"]
    assert analysis["targets"]["ILI"]["picks_without_fresh_seeds"]


def write_cuts(path: Path, cuts: list[dict]) -> Path:
    path.write_text(json.dumps({"note": "test", "cuts": cuts}))
    return path


def test_a_registered_cut_shrinks_seeds_and_keeps_the_families(tmp_path, monkeypatch):
    """B8: a cut in docs/e4b_cuts.json removes the arm's seeds from the registration, so the guard does not wait
    for runs that will never come; the families stay 8 and 6 and the cut test is not run at p 1."""
    cuts = [{"arm": "none2", "seeds_removed": list(range(10)), "date": "2026-12-01", "su": {"projected": 1350}},
            {"arm": "league_e4", "seeds_removed": list(range(10, 20)), "date": "2026-12-01", "su": {"projected": 1350}}]
    reg = e4b_registry.build(write_cuts(tmp_path / "cuts.json", cuts))
    assert reg["families"] == {"E4b primary": 8, "E4b attribution": 6} and len(reg["claims"]) == 14
    ili = {c["baseline"]: c for c in reg["claims"] if c["dataset"] == "ILI"}
    assert ili["grpo_none2_from_ETTh1"]["seeds"] == [] and ili["grpo_league_e4_from_ETTh1"]["seeds"] == list(range(10))
    assert ili["tpe"]["seeds"] == list(range(20)) and reg["cuts"] == cuts
    for bad in ({"arm": "league2", "seeds_removed": [19], "date": "x", "su": {}},
                {"arm": "none2", "seeds_removed": [12], "date": "x", "su": {}},
                {"arm": "norelabel2", "seeds_removed": [1], "su": {}}):
        with pytest.raises(ValueError):
            e4b_registry.build(write_cuts(tmp_path / "bad.json", [bad]))

    tables = build_repo(tmp_path / "repo", ("ILI", "ETTh1"))
    root = tmp_path / "repo"
    for dataset in HORIZON:  # the cut arms never ran
        for shard in ("s0-9", "s10-19"):
            folder = root / "results" / "e4b" / "search" / f"{dataset}_T{HORIZON[dataset]}" / shard
            (folder / f"grpo_none2_from_{SOURCE[dataset]}_runs.jsonl").unlink(missing_ok=True)
            if shard == "s10-19":
                (folder / f"grpo_league_e4_from_{SOURCE[dataset]}_runs.jsonl").unlink()
    (root / "docs" / "e4b_registration.json").write_text(json.dumps(reg, indent=1))
    point_at(root, monkeypatch)
    e4b_analysis.collect(BEFORE_DEADLINE)  # not blocked by the cut seeds
    add_pick_rows(root, tables)
    e4b_analysis.analyze(BEFORE_DEADLINE)
    claims = json.loads((root / "docs" / "claims" / "E4b.json").read_text())["claims"]
    by_name = {c["name"]: c for c in claims}
    assert by_name["ILI T24 grpo_league2_from_ETTh1 vs grpo_none2_from_ETTh1 fresh@25+50"]["not_run"]
    assert by_name["ILI T24 grpo_league2_from_ETTh1 vs grpo_league_e4_from_ETTh1 fresh@25+50"]["seeds"] == list(range(10))
    assert sum(c["family"] == "E4b primary" for c in claims) == 8
    assert all("detectable_sd_units" not in c for c in claims)  # no power.json in this repository
    ok, detail = gates.g4("E4b")
    assert ok, detail


def test_collect_runs_per_target_once_that_target_is_done(tmp_path, monkeypatch):
    """N19: listing one target's picks needs only that target's runs; analyze still needs both."""
    build_repo(tmp_path, ("ILI",))
    point_at(tmp_path, monkeypatch)
    e4b_analysis.collect(BEFORE_DEADLINE, dataset_only="ILI")
    assert (tmp_path / "results" / "e4b" / "picks" / "ILI_T24_ids_1.txt").exists()
    with pytest.raises(SystemExit):
        e4b_analysis.collect(BEFORE_DEADLINE, dataset_only="ETTh1")
    with pytest.raises(SystemExit):
        e4b_analysis.analyze(BEFORE_DEADLINE)


def test_report_page_is_generated_from_the_analysis(tmp_path, monkeypatch):
    import e4b_report

    tables = build_repo(tmp_path, ("ILI", "ETTh1"))
    point_at(tmp_path, monkeypatch)
    e4b_analysis.collect(BEFORE_DEADLINE)
    add_pick_rows(tmp_path, tables)
    e4b_analysis.analyze(BEFORE_DEADLINE)
    monkeypatch.setattr(e4b_report, "ROOT", tmp_path)
    monkeypatch.setattr(e4b_report, "OUT", tmp_path / "docs" / "E4b_REPORT.md")
    assert e4b_report.main() == 0
    text = (tmp_path / "docs" / "E4b_REPORT.md").read_text()
    assert "## Registered readings" in text and "On ILI (the robustness table, A11)" in text
    assert text.count("| ILI T24 grpo_league2_from_ETTh1 vs") >= 6 and "third attempt at RQ1" in text
    assert e4b_report.interval_side(0.1, 0.2, True) == "supported" and e4b_report.interval_side(-0.2, -0.1, True) == "refuted"
    assert e4b_report.interval_side(-0.1, 0.1, False) == "undecided"


def test_mechanism_skips_runs_without_full_lookups():
    """Addendum 4: real ASHA runs charge only partial rungs, so the arm has no landing to describe."""
    table = Table(e1_rows("ILI", 0.2))
    space = Space(table.ids)
    runs = {}
    for name in ("asha", "random"):
        oracle = run_method(METHODS[name](), table, space, 3000, 0)
        runs[name] = {"method": name, "seed": 0, "spent": oracle.spent, "trace": oracle.trace,
                      "charges": [list(c) for c in oracle.charges], "proposals": len(oracle.charged)}
    assert not any(c[3] == "full" for c in runs["asha"]["charges"])
    assert e4b_analysis.mechanism(table, space, [runs["asha"]]) is None
    mixed = e4b_analysis.mechanism(table, space, [runs["asha"], runs["random"]])
    alone = e4b_analysis.mechanism(table, space, [runs["random"]])
    assert mixed is not None and mixed["runs"] == 1 and mixed == alone


def test_report_sentences_read_a_rejection_against_version_2():
    """Critic's E4b re-review: a Holm rejection with league2's mean higher is the comparator's, never "no difference"."""
    import e4b_report

    def c(baseline, mean, low, high, win, rejected):
        return {"source": {"dataset": "ILI", "method": "grpo_league2_from_ETTh1", "baseline": baseline},
                "paired_interval": {"mean_diff": mean, "low": low, "high": high},
                "claims_win": win, "rejected_after_holm": rejected}

    analysis = {"claims": [c("grpo_league_e4_from_ETTh1", 0.0100, 0.0020, 0.0200, False, True),
                           c("qwen_prompted_v2", 0.0061, -0.0007, 0.0133, False, False),
                           c("re", 0.0071, 0.0018, 0.0129, False, False),
                           c("tpe", 0.0095, 0.0038, 0.0156, False, True)]}
    text = " ".join(e4b_report.sentences(analysis))
    assert ("On ILI (the robustness table, A11), league2 against TPE: +0.0095 [+0.0038, +0.0156], a Holm rejection in "
            "TPE's favour (a rejection on the robustness table).") in text
    assert "the re-run E4 league arm's picks were better than league2's after Holm (a rejection on the robustness table)" in text
    assert "league2 against RE: +0.0071 [+0.0018, +0.0129], no difference shown" in text
    assert "no difference shown" in text.split("league2 against TPE")[0]
    analysis["claims"][1] = c("qwen_prompted_v2", 0.0120, 0.0030, 0.0200, False, True)
    text = " ".join(e4b_report.sentences(analysis))
    assert "(a Holm rejection in the untrained model's favour; a rejection on the robustness table)" in text

