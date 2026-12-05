"""scripts/e5_readability.py (A24 addendum 4) on synthetic tables and run files; no repository data is read.

The end-to-end fixture writes a synthetic ledger, fidelity file and run files under a temporary root, runs
the unchanged scripts/e5_referee.py on it to produce the recorded E5 files, and then replays them.
"""

from __future__ import annotations

import itertools
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import e5_readability as er  # noqa: E402
import e5_referee as e5r  # noqa: E402
import report  # noqa: E402
from leaguetst.search import configs_by_id  # noqa: E402

DATASET, HORIZON, SETTING = "ILI", 24, "ILI_T24"
SEEDS = (2021, 2022, 2023)
HASH = "0" * 40


# Closed form against enumeration.

def brute_force_regret(values, s: float) -> float:
    pairs = list(itertools.combinations(values, 2))
    return (np.mean([min(a, b) for a, b in pairs]) - min(values)) / s


@pytest.mark.parametrize("n", [2, 3, 4, 5, 10, 37, 90])
def test_random_pair_regret_equals_enumeration_over_all_pairs(n: int) -> None:
    rng = np.random.default_rng(n)
    for trial in range(5):
        s = float(rng.uniform(0.005, 0.05))
        continuous = list(rng.normal(0.4, 0.05, n))
        tied = [float(x) for x in rng.integers(0, 4, n) * 0.01 + 0.3]  # few distinct values: many ties
        for values in (continuous, tied):
            assert er.random_pair_regret(values, s) == pytest.approx(brute_force_regret(values, s), rel=1e-12, abs=1e-12)
            # The input order does not matter.
            assert er.random_pair_regret(values[::-1], s) == pytest.approx(er.random_pair_regret(values, s), rel=1e-12)


def test_random_pair_regret_edge_cases() -> None:
    assert er.random_pair_regret([0.3, 0.3, 0.3], 0.01) == 0.0
    assert er.random_pair_regret([0.5, 0.3], 0.1) == pytest.approx(0.0)  # the pair is the whole set
    assert er.random_pair_regret([0.3, 0.4, 0.6], 0.1) == pytest.approx((0.0 + 0.0 + 0.1) / 3 / 0.1)
    with pytest.raises(ValueError):
        er.random_pair_regret([0.3], 0.1)


# Separated pairs and the near-tie share.

def test_pair_spread_on_a_hand_built_set() -> None:
    true = [0.0, 0.5, 1.0, 3.0]
    s = 1.0
    # Pairs: (0, 1) and (1, 2) differ by 0.5 < s (near ties); (0, 2) differs by exactly s and counts as separated;
    # (0, 3), (1, 3), (2, 3) are separated.
    pred = [0.0, 5.0, 3.0, 3.0]
    # (0, 2) concordant, (0, 3) concordant, (1, 3) discordant, (2, 3) a prediction tie (denominator only);
    # the near pairs, one concordant and one discordant, are left out.
    near, tau = er.pair_spread(pred, true, s)
    assert near == pytest.approx(2 / 6)
    assert tau == pytest.approx((2 - 1) / 4)


def test_pair_spread_without_separated_pairs_and_with_a_tiny_s() -> None:
    near, tau = er.pair_spread([1.0, 2.0, 3.0], [0.0, 0.1, 0.2], 1.0)
    assert near == 1.0 and math.isnan(tau)
    rng = np.random.default_rng(3)
    pred, true = rng.normal(size=12), rng.normal(size=12)
    near, tau = er.pair_spread(pred, true, 1e-12)
    # Every pair separated, no ties: the separated-pair tau is Kendall's tau.
    assert near == 0.0 and tau == pytest.approx(kendalltau(pred, true)[0])


def test_out_path_and_recorded_path_naming() -> None:
    assert er.out_path("ETTh1_T336", "e4") == ROOT / "results" / "e5" / "ETTh1_T336_readability.json"
    assert er.out_path("ILI_T24", "e4b") == ROOT / "results" / "e5" / "ILI_T24_readability_e4b.json"
    assert er.recorded_path("ETTh1_T336", "e4") == ROOT / "results" / "e5" / "ETTh1_T336.json"
    assert er.recorded_path("ILI_T24", "e4b") == ROOT / "results" / "e5" / "ILI_T24_e4b.json"
    assert er.out_path("ILI_T24", "e4b", Path("/x")) == Path("/x/results/e5/ILI_T24_readability_e4b.json")
    assert er.TAGS == ("e4", "e4b")
    with pytest.raises(ValueError):
        er.out_path("ILI_T24", "")


def test_e5_section_ignores_the_readability_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "results" / "e5").mkdir(parents=True)
    (tmp_path / "results" / "e5" / "ILI_T24_readability_e4b.json").write_text(json.dumps({"methods": {}}))
    monkeypatch.setattr(report, "ROOT", tmp_path)
    assert report.e5_section() == []


# End to end on a synthetic root.

def synthetic_rows(n_configs: int, rng_seed: int = 0) -> list[dict]:
    """E1 ledger rows for the first n feasible configs at three seeds: a smooth decaying curve per seed."""
    rng = np.random.default_rng(rng_seed)
    rows = []
    for i, (cid, config) in enumerate(configs_by_id().items()):
        if i >= n_configs:
            break
        quality = 0.4 + 0.05 * (config.d_model == 16) + 0.02 * config.n_layers + rng.normal(0, 0.01)
        for seed in SEEDS:
            n = int(rng.integers(4, 12))
            curve = list(quality * (1 + np.exp(-np.arange(1, n + 1) / 3)) + rng.normal(0, 0.005, n))
            rows.append({"item": "E1", "dataset": DATASET, "horizon": HORIZON, "config_id": cid, "seed": seed,
                         "val_curve": curve, "train_curve": [v * 0.8 for v in curve], "best_val_mse": min(curve),
                         "epochs_run": n, "model_config": config.to_dict()})
    return rows


def make_run(method: str, seed: int, ids: list[str], rng: np.random.Generator, size: int = 40) -> dict:
    picked = [str(c) for c in rng.choice(ids, size, replace=False)]
    charges = []
    for c in picked:
        seen = int(rng.choice(SEEDS))
        charges.append([c, seen, 2, "partial", 2])
        charges.append([c, seen, 8, "full", 10])  # a second charge of the same config at the same seed
    return {"method": method, "seed": seed, "charges": charges}


def write_runs(path: Path, runs: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in runs))


def run_e5(root: Path, *extra: str) -> None:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(e5r, "ROOT", root)
        mp.setattr(sys, "argv", ["e5_referee.py", "--dataset", DATASET, "--horizon", str(HORIZON), *extra])
        assert e5r.main() == 0


def replay(root: Path, tag: str) -> dict:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(e5r, "ROOT", root)
        return er.readability(DATASET, HORIZON, tag, root, HASH)


@pytest.fixture(scope="module")
def synthetic_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("root")
    rows = synthetic_rows(520)
    (root / "results").mkdir()
    (root / "results" / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (root / "results" / "fidelity").mkdir()
    (root / "results" / "fidelity" / f"{SETTING}.json").write_text(json.dumps({"chosen_k": 2}))
    ids = sorted({r["config_id"] for r in rows})
    rng = np.random.default_rng(7)
    search = root / "results" / "search"
    write_runs(search / "E3" / SETTING / "qwen_prompted_runs.jsonl", [make_run("qwen_prompted", s, ids, rng) for s in range(3)])
    write_runs(search / "E3" / SETTING / "cpu_runs.jsonl", [make_run("random", 0, ids, rng)])
    small = make_run("grpo_league_from_ETTh1", 3, ids, rng, size=3)  # under five proposals: E5 never drew for it
    write_runs(search / "E4" / SETTING / "grpo_league_from_ETTh1_runs.jsonl",
               [make_run("grpo_league_from_ETTh1", s, ids, rng) for s in range(3)] + [small])
    e4b = root / "results" / "e4b" / "search" / SETTING
    for shard, seeds in (("s0-1", (0, 1)), ("s2-3", (2, 3))):
        write_runs(e4b / shard / "grpo_league2_from_ETTh1_runs.jsonl",
                   [make_run("grpo_league2_from_ETTh1", s, ids, rng) for s in seeds])
        twin = make_run("qwen_prompted_v2", seeds[0], ids, rng)
        write_runs(e4b / shard / "qwen_prompted_v2_runs.jsonl", [twin, {**twin, "seed": seeds[1]}])  # one set twice
        write_runs(e4b / shard / "training.jsonl", [{"not": "a run"}])
    run_e5(root)
    run_e5(root, "--extra-root", "results/e4b/search", "--only-extra", "--tag", "e4b")
    # The E4-era files were written before E5 recorded its sources and tag.
    recorded = root / "results" / "e5" / f"{SETTING}.json"
    data = json.loads(recorded.read_text())
    del data["sources"], data["tag"]
    recorded.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    # A method added after E5 ran, in a folder that sorts before E3: had it drawn, the stream would shift.
    write_runs(search / "D9" / SETTING / "late_runs.jsonl", [make_run("late_method", s, ids, rng) for s in range(2)])
    return root


@pytest.fixture(scope="module")
def replayed(synthetic_root: Path) -> dict[str, dict]:
    return {tag: replay(synthetic_root, tag) for tag in er.TAGS}


def test_replay_reproduces_e5_and_skips_unlisted_methods(synthetic_root: Path, replayed: dict) -> None:
    e4 = replayed["e4"]
    recorded = json.loads((synthetic_root / "results" / "e5" / f"{SETTING}.json").read_text())
    assert e4["reproduced"] is True and e4["refusal"] == [] and e4["mismatches"] == 0
    assert e4["skipped_methods"] == {"late_method": 2}
    assert set(e4["methods"]) == set(recorded["methods"]) == {"grpo_league_from_ETTh1", "qwen_prompted"}
    assert e4["values_compared"] == 9 * sum(len(v["runs"]) for v in recorded["methods"].values())
    assert e4["interval_level"] == pytest.approx(recorded["interval_level"], abs=1e-15)
    assert e4["recorded"] == f"results/e5/{SETTING}.json" and e4["git_hash"] == HASH
    assert "results/search/D9/ILI_T24/late_runs.jsonl" in e4["sources"]
    assert not any("cpu_runs" in p for p in e4["sources"])
    # The small run was skipped as in E5; the replayed E5 values equal the recorded ones.
    assert [r["seed"] for r in e4["methods"]["grpo_league_from_ETTh1"]["runs"]] == [0, 1, 2]
    for method, block in recorded["methods"].items():
        for old, new in zip(block["runs"], e4["methods"][method]["runs"]):
            for kind in ("proposals", "matched", "plain"):
                for m in e5r.METRICS:
                    assert abs(old[kind][m] - new[kind][m]) <= 1e-12
    # E4-era files carry the random-pair regret only.
    s = e4["methods"]["qwen_prompted"]["summary"]
    assert {"random_pair_regret_sd", "excess_sd"} <= set(s) and "tau_separated" not in s and "tau_heldout_label" not in s


def test_values_per_run_follow_the_definitions(synthetic_root: Path, replayed: dict) -> None:
    e4b = replayed["e4b"]
    assert e4b["reproduced"] is True and e4b["skipped_methods"] == {}
    assert e4b["heldout_seeds"] == [2022, 2023]
    for block in e4b["methods"].values():
        for run in block["runs"]:
            for kind in ("proposals", "matched", "plain"):
                v = run[kind]
                assert v["excess_sd"] == pytest.approx(v["top2_regret_sd"] - v["random_pair_regret_sd"], abs=1e-12)
                assert 0.0 <= v["near_tie_share"] <= 1.0 and -1.0 <= v["tau_separated"] <= 1.0
                assert v["random_pair_regret_sd"] >= 0.0 and v["sd_true"] > 0.0
            assert 0 <= run["seen_seed_in_label"] <= run["n"]
    s = e4b["methods"]["grpo_league2_from_ETTh1"]["summary"]
    own = np.array([r["proposals"]["excess_sd"] for r in e4b["methods"]["grpo_league2_from_ETTh1"]["runs"]])
    other = np.array([r["matched"]["excess_sd"] for r in e4b["methods"]["grpo_league2_from_ETTh1"]["runs"]])
    alpha = 0.05 / 2
    assert e4b["interval_level"] == pytest.approx(1 - alpha)
    _, low, high = er.t_interval(own - other, alpha)
    assert s["excess_sd"]["matched"]["diff"] == pytest.approx((own - other).mean())
    assert (s["excess_sd"]["matched"]["low"], s["excess_sd"]["matched"]["high"]) == (low, high)
    assert s["excess_sd"]["proposals"] == pytest.approx(own.mean())
    assert e4b["seen_seed_in_label_share"] == pytest.approx(
        sum(v["summary"]["seen_seed_in_label"] for v in e4b["methods"].values())
        / sum(v["summary"]["proposals_scored"] for v in e4b["methods"].values()))


def test_proposal_values_recomputed_from_the_table(synthetic_root: Path, replayed: dict) -> None:
    """The first run's proposal values, rebuilt here from the referee and the table without the replay."""
    from leaguetst.ledger import read_rows

    rows = list(read_rows(synthetic_root / "results" / "ledger.jsonl"))
    table, _space, _k, _pool, predicted = er.fit_referee(rows, DATASET, HORIZON, synthetic_root / "results" / "fidelity")
    run = json.loads((synthetic_root / "results" / "e4b" / "search" / SETTING / "s0-1" /
                      "grpo_league2_from_ETTh1_runs.jsonl").read_text().splitlines()[0])
    proposed = sorted({c for c, *_ in run["charges"] if c in predicted})
    s = replayed["e4b"]["seed_sd"]
    true = [table.true_value(c) for c in proposed]
    pred = [predicted[c] for c in proposed]
    got = replayed["e4b"]["methods"]["grpo_league2_from_ETTh1"]["runs"][0]
    assert got["n"] == len(proposed)
    assert got["proposals"]["random_pair_regret_sd"] == pytest.approx(brute_force_regret(true, s), rel=1e-12)
    assert got["proposals"]["sd_true"] == pytest.approx(np.std(true, ddof=1))
    pairs = list(itertools.combinations(range(len(proposed)), 2))
    sep = [(a, b) for a, b in pairs if abs(true[a] - true[b]) >= s]
    assert got["proposals"]["near_tie_share"] == pytest.approx(1 - len(sep) / len(pairs))
    assert got["proposals"]["tau_separated"] == pytest.approx(
        sum(np.sign(pred[a] - pred[b]) * np.sign(true[a] - true[b]) for a, b in sep) / len(sep))
    label = [np.mean([table.obs[c][2022].best, table.obs[c][2023].best]) for c in proposed]
    assert got["proposals"]["tau_heldout_label"] == pytest.approx(kendalltau(pred, label)[0])
    first = {}
    for c, seed, *_ in run["charges"]:
        first.setdefault(c, seed)
    assert got["seen_seed_in_label"] == sum(1 for c in proposed if first[c] in (2022, 2023))


def perturbed_copy(synthetic_root: Path, tmp_path: Path, name: str, delta: float) -> Path:
    root = tmp_path / "root"
    shutil.copytree(synthetic_root, root)
    path = root / "results" / "e5" / name
    data = json.loads(path.read_text())
    method = sorted(data["methods"])[0]
    data["methods"][method]["runs"][1]["matched"]["tau_final"] += delta
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    return root


def test_a_recorded_value_off_by_1e_9_is_refused(synthetic_root: Path, tmp_path: Path) -> None:
    root = perturbed_copy(synthetic_root, tmp_path, f"{SETTING}_e4b.json", 1e-9)
    result = replay(root, "e4b")
    assert result["reproduced"] is False and result["methods"] == {} and result["mismatches"] == 1
    assert result["recorded"] == f"results/e5/{SETTING}_e4b.json"
    assert len(result["refusal"]) == 1 and "grpo_league2_from_ETTh1 seed 1 matched tau_final" in result["refusal"][0]


def test_a_difference_within_the_tolerance_is_not_refused(synthetic_root: Path, tmp_path: Path) -> None:
    root = perturbed_copy(synthetic_root, tmp_path, f"{SETTING}.json", 1e-13)
    assert replay(root, "e4")["reproduced"] is True


def test_main_writes_the_refusal_and_exits_nonzero(synthetic_root: Path, tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    root = perturbed_copy(synthetic_root, tmp_path, f"{SETTING}.json", 1e-9)
    monkeypatch.setattr(e5r, "ROOT", root)
    monkeypatch.setattr(er, "ROOT", root)
    monkeypatch.setattr(er, "checked_git_hash", lambda *_: HASH)
    monkeypatch.setattr(sys, "argv", ["e5_readability.py", "--dataset", DATASET, "--horizon", str(HORIZON), "--tag", "e4"])
    assert er.main() == 1
    written = json.loads((root / "results" / "e5" / f"{SETTING}_readability.json").read_text())
    assert written["reproduced"] is False and written["refusal"] and written["git_hash"] == HASH
    # The unperturbed e4b file replays and exits 0.
    monkeypatch.setattr(sys, "argv", ["e5_readability.py", "--dataset", DATASET, "--horizon", str(HORIZON), "--tag", "e4b"])
    assert er.main() == 0
    assert json.loads((root / "results" / "e5" / f"{SETTING}_readability_e4b.json").read_text())["reproduced"] is True


def test_a_run_file_added_after_e5_is_refused_when_the_file_lists_its_sources(synthetic_root: Path, tmp_path: Path) -> None:
    root = tmp_path / "root"
    shutil.copytree(synthetic_root, root)
    shard = root / "results" / "e4b" / "search" / SETTING / "s4-5"
    write_runs(shard / "late_runs.jsonl", [{"method": "late_method", "seed": 4, "charges": []}])
    result = replay(root, "e4b")
    assert result["reproduced"] is False and any(r.startswith("sources:") for r in result["refusal"])


def test_tag_e4_refuses_a_root_e5_referee_does_not_read(synthetic_root: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="e5_referee.ROOT"):
        er.readability(DATASET, HORIZON, "e4", tmp_path, HASH)


# The report.

FORBIDDEN = ("significant", "skill", "screener", "reward", "independent proposal", "holds", "picks near-best",
             "explains the drop")


def report_root(synthetic_root: Path, replayed: dict, tmp_path: Path) -> Path:
    """results/e5 with the two synthetic E5 files, an ETTh1 copy of the E4-era one, and the readability files."""
    root = tmp_path / "root"
    e5 = root / "results" / "e5"
    e5.mkdir(parents=True)
    for name in (f"{SETTING}.json", f"{SETTING}_e4b.json"):
        shutil.copy(synthetic_root / "results" / "e5" / name, e5 / name)
    etth1 = json.loads((e5 / f"{SETTING}.json").read_text())
    (e5 / "ETTh1_T336.json").write_text(json.dumps(dict(etth1, dataset="ETTh1", horizon=336)))
    for tag, result in replayed.items():
        er.out_path(SETTING, tag, root).write_text(json.dumps(result))
    refused = dict(replayed["e4"], dataset="ETTh1", horizon=336, reproduced=False, methods={}, mismatches=3,
                   refusal=["qwen_prompted seed 0 plain tau_true: recorded 0.1, replayed 0.2"],
                   recorded="results/e5/ETTh1_T336.json")
    er.out_path("ETTh1_T336", "e4", root).write_text(json.dumps(refused))
    return root


def test_etth1_plain_sentence() -> None:
    files = [{"dataset": "ETTh1", "methods": {m: {"summary": {"tau_true": {"plain": {"diff": d}}}}
                                              for m, d in (("a", -0.2), ("b", -0.1))}}]
    assert report.etth1_plain_sentence(files) == ("On ETTh1 the referee ranks every arm's proposals worse than plain "
                                                  "random configs (E5 plain column, -0.20 to -0.10 over 2 arms).")
    files[0]["methods"]["b"]["summary"]["tau_true"]["plain"]["diff"] = 0.05
    assert report.etth1_plain_sentence(files).startswith("On ETTh1 the referee ranks 1 of 2 arms' proposals worse")


def test_e5_table_has_no_extra_column_without_readability_files(synthetic_root: Path, tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "root"
    (root / "results" / "e5").mkdir(parents=True)
    shutil.copy(synthetic_root / "results" / "e5" / f"{SETTING}.json", root / "results" / "e5")
    monkeypatch.setattr(report, "ROOT", root)
    text = "\n".join(report.e5_section())
    assert "random-pair regret R" not in text and "A24 addendum 4, spread" not in text
    assert "until a random-pair baseline is shown, is not read as skill." in text


def test_report_renders_the_column_and_the_table_under_e5(synthetic_root: Path, replayed: dict, tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    root = report_root(synthetic_root, replayed, tmp_path)
    monkeypatch.setattr(report, "ROOT", root)
    lines = report.e5_section()
    text = "\n".join(lines)
    assert text.count("\n## ") == 1  # no new section heading: a column and a table under E5
    header = next(line for line in lines if line.startswith("| setting | method | runs |"))
    assert header.endswith("random-pair regret R (seed SD): proposals; top-2 minus R [interval]; that difference vs "
                           "matched [interval]; vs plain [interval] |")
    assert header.count("|") == lines[lines.index(header) + 1].count("|")
    s = replayed["e4"]["methods"]["qwen_prompted"]["summary"]
    x = s["excess_sd"]
    cell = (f"{s['random_pair_regret_sd']['proposals']:.2f}; {x['proposals']:+.2f} [{x['proposals_low']:+.2f}, "
            f"{x['proposals_high']:+.2f}]; {x['matched']['diff']:+.2f} [{x['matched']['low']:+.2f}, "
            f"{x['matched']['high']:+.2f}]; {x['plain']['diff']:+.2f} [{x['plain']['low']:+.2f}, {x['plain']['high']:+.2f}] |")
    row = next(line for line in lines if line.startswith("| ILI T=24 (E4 arms") and "| qwen_prompted (post hoc" in line)
    assert row.endswith(" " + cell) and row.count("|") == header.count("|")
    etth1_rows = [line for line in lines if line.startswith("| ETTh1 T=336 (E4 arms")]
    assert etth1_rows and all(line.endswith(" refused (E5 not reproduced) |") for line in etth1_rows)
    e4b_row = next(line for line in lines if line.startswith("| ILI T=24 (e4b arms") and "| grpo_league2_from_ETTh1 |" in line)
    b = replayed["e4b"]["methods"]["grpo_league2_from_ETTh1"]["summary"]
    x = b["excess_sd"]
    assert e4b_row.endswith(f" {b['random_pair_regret_sd']['proposals']:.2f}; {x['proposals']:+.2f} "
                            f"[{x['proposals_low']:+.2f}, {x['proposals_high']:+.2f}]; {x['matched']['diff']:+.2f} "
                            f"[{x['matched']['low']:+.2f}, {x['matched']['high']:+.2f}]; {x['plain']['diff']:+.2f} "
                            f"[{x['plain']['low']:+.2f}, {x['plain']['high']:+.2f}] |")
    # The spread table comes after the E5 table, one row per method of the reproduced E4b file.
    spread = lines.index(next(line for line in lines if line.startswith("A24 addendum 4, spread")))
    assert spread > lines.index(row)
    t, h = b["tau_separated"], b["tau_heldout_label"]
    iv = lambda d: f"{d['diff']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]"
    assert (f"| ILI T=24 ({replayed['e4b']['interval_level']:.4f}) | grpo_league2_from_ETTh1 | 4 | "
            f"{b['sd_true']['proposals']:.4f}; {b['sd_true']['matched']['mean']:.4f}; {b['sd_true']['plain']['mean']:.4f} | "
            f"{b['near_tie_share']['proposals']:.3f}; {b['near_tie_share']['matched']['mean']:.3f}; "
            f"{b['near_tie_share']['plain']['mean']:.3f} | {t['proposals']:.3f}; {iv(t['matched'])}; {iv(t['plain'])} | "
            f"{h['proposals']:.3f}; {iv(h['matched'])}; {iv(h['plain'])}; {iv(b['tau_true']['matched'])} |") in lines
    assert len(lines) - spread - 4 == len(replayed["e4b"]["methods"])
    # Captions: the required ETTh1 sentence, the caveats, the computed seen-seed share, the refusal.
    files = [json.loads(p.read_text()) for p in sorted((root / "results" / "e5").glob("*.json"))
             if "_readability" not in p.name]
    assert text.count(report.etth1_plain_sentence(files)) == 2
    assert text.count(report.E5_ETTH1_CAVEAT) == 2
    assert (f"which is in the label for {replayed['e4b']['seen_seed_in_label_share']:.0%} of the scored ILI E4b "
            "proposals") in text
    assert "Refused and left out: ETTh1_T336_readability.json, replaying results/e5/ETTh1_T336.json (3 problems" in text
    assert ("Runs of methods E5's file does not list were skipped before they touch the generator (ILI e4: 2 runs of "
            "late_method)") in text
    assert ("is read only against the expected regret of a random pair from the same set, with the sign conventions in "
            "the next paragraph (A24 addendum 4).") in text
    assert "a negative 'top-2 minus R' means" in text and "No reading beyond these differences is made." in text
    assert "Verifier re-score pending." in text
    readable = report.e5_readability_files(root / "results" / "e5")
    added = " ".join([report.random_pair_caption(readable, files)] + report.e5_spread_lines(readable, files)).lower()
    for word in FORBIDDEN:
        assert word not in added


def test_caption_and_verifier_line_follow_reproduced_files_and_the_pass_marker(synthetic_root: Path, replayed: dict,
                                                                              tmp_path: Path,
                                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    root = report_root(synthetic_root, replayed, tmp_path)
    monkeypatch.setattr(report, "ROOT", root)
    # A README alone (which may hold a FAIL) does not mark the re-score as done; the PASS marker does.
    verify = root / "results" / "verify" / "E5_readability"
    verify.mkdir(parents=True)
    (verify / "README.md").write_text("FAIL\n")
    assert "Verifier re-score pending." in "\n".join(report.e5_section())
    (verify / "readability_verified").write_text("PASS\n")
    assert "Verifier re-score: results/verify/E5_readability/." in "\n".join(report.e5_section())
    # When every readability file is refused, no R value exists, so the caption keeps the no-skill clause.
    for path in (root / "results" / "e5").glob("*_readability*.json"):
        data = json.loads(path.read_text())
        data.update(reproduced=False, methods={}, mismatches=max(1, data.get("mismatches", 0)),
                    refusal=data.get("refusal") or ["synthetic refusal"])
        path.write_text(json.dumps(data))
    text = "\n".join(report.e5_section())
    assert "until a random-pair baseline is shown, is not read as skill." in text
    assert "is read only against the expected regret of a random pair from the same set" not in text
