"""scripts/anova.py (A37): whole-table output unchanged byte for byte; the instance_norm halves on synthetic rows.

Synthetic fixtures only. The check against the committed results/anova files reads the real ledger and runs only
when LEAGUETST_REAL_FILES=1 is set (once, after the merge); it writes nothing.
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import anova  # noqa: E402
from leaguetst.ledger import read_rows  # noqa: E402
from leaguetst.search.feasible import config_id, feasible_all  # noqa: E402
from leaguetst.search.replay import MUTABLE_FIELDS, Space  # noqa: E402

REAL = os.environ.get("LEAGUETST_REAL_FILES") == "1"
COMMITTED = (("ETTh1", 336, False), ("ETTh1", 336, True), ("ILI", 24, False), ("ILI", 24, True))


def pre_a37_output(rows: list[dict], dataset: str, horizon: int, log: bool) -> str:
    """scripts/anova.py main() as committed before A37 (57413870), without argparse and the file write."""
    rows = [r for r in rows if r["item"] == "E1" and r["dataset"] == dataset and int(r["horizon"]) == horizon
            and np.isfinite(r["best_val_mse"])]
    per_config: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        per_config[row["config_id"]].append(np.log(row["best_val_mse"]) if log else row["best_val_mse"])
    space = Space(per_config)
    seeds = min(len(v) for v in per_config.values())
    values = {c: np.array(v[:seeds]) for c, v in per_config.items()}
    archs = sorted({space.architecture(c) for c in values})
    settings = sorted({tuple(space.choices[c][f] for f in anova.SETTING) for c in values}, key=str)
    cube = np.full((len(archs), len(settings), seeds), np.nan)
    a_index = {a: i for i, a in enumerate(archs)}
    s_index = {s: i for i, s in enumerate(settings)}
    for cid, vals in values.items():
        cube[a_index[space.architecture(cid)], s_index[tuple(space.choices[cid][f] for f in anova.SETTING)]] = vals
    grand = cube.mean()
    cell = cube.mean(axis=2)
    a_mean = cell.mean(axis=1)
    s_mean = cell.mean(axis=0)
    n_a, n_s, n_r = cube.shape
    ss_a = n_s * n_r * ((a_mean - grand) ** 2).sum()
    ss_s = n_a * n_r * ((s_mean - grand) ** 2).sum()
    ss_cells = n_r * ((cell - grand) ** 2).sum()
    ss_int = ss_cells - ss_a - ss_s
    ss_noise = ((cube - cell[:, :, None]) ** 2).sum()
    ss_total = ((cube - grand) ** 2).sum()
    result = {"dataset": dataset, "horizon": horizon, "log_scale": log, "configs": len(values),
              "architectures": n_a, "settings": n_s, "seeds_used": n_r,
              "share": {"architecture": ss_a / ss_total, "training_setting": ss_s / ss_total,
                        "interaction": ss_int / ss_total if n_r > 1 else None,
                        "interaction_plus_noise": (ss_int + ss_noise) / ss_total if n_r == 1 else None,
                        "seed_noise": ss_noise / ss_total if n_r > 1 else None},
              "main_effects": {}}
    for field in MUTABLE_FIELDS:
        groups: dict = defaultdict(list)
        for cid, vals in values.items():
            groups[space.choices[cid][field]].append(vals.mean())
        means = {str(k): float(np.mean(v)) for k, v in groups.items()}
        weights = {str(k): len(v) for k, v in groups.items()}
        between = sum(weights[k] * n_r * (means[k] - grand) ** 2 for k in means)
        result["main_effects"][field] = {"share": float(between / ss_total), "means": means, "counts": weights}
    result["best_architecture"] = dict(zip(anova.ARCH, archs[int(np.argmin(a_mean))]))
    result["best_setting"] = dict(zip(anova.SETTING, settings[int(np.argmin(s_mean))]))
    return json.dumps(result, indent=2, sort_keys=True, default=str) + "\n"


def synthetic_rows(n_arch: int = 3, seeds: int = 1, seed: int = 0, extra_top: int = 0) -> list[dict]:
    """All 32 settings of the first ``n_arch`` architectures, additive effects plus noise, ``seeds`` rows each.

    ``extra_top`` RevIN-off configs get two more seeds appended after the first pass (as ETTh1's top 100 did).
    """
    by_arch: dict[tuple, list] = defaultdict(list)
    for c in feasible_all():
        by_arch[(c.patch_len, c.stride, c.n_layers, c.d_model, c.ff_ratio)].append(c)
    chosen = sorted(by_arch)[:n_arch]
    rng = np.random.default_rng(seed)
    rows = []

    def row(c, i: int, s: int) -> dict:
        value = 1.0 + 0.1 * i + 0.05 * c.n_heads / 8 - 0.2 * c.dropout + 0.3 * c.instance_norm + 0.01 * rng.normal()
        return {"item": "E1", "dataset": "X", "horizon": 1, "seed": 2021 + s, "config_id": config_id(c),
                "model_config": c.to_dict(), "best_val_mse": float(value)}

    for s in range(seeds):
        for i, arch in enumerate(chosen):
            rows += [row(c, i, s) for c in by_arch[arch]]
    off = [(i, c) for i, arch in enumerate(chosen) for c in by_arch[arch] if not c.instance_norm][:extra_top]
    for s in (1, 2):
        rows += [row(c, i, s) for i, c in off]
    return rows


def write_ledger(root: Path, rows: list[dict]) -> None:
    (root / "results").mkdir(parents=True, exist_ok=True)
    (root / "results" / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def run_main(root: Path, monkeypatch: pytest.MonkeyPatch, *argv: str) -> None:
    monkeypatch.setattr(anova, "ROOT", root)
    monkeypatch.setattr(sys, "argv", ["anova.py", "--dataset", "X", "--horizon", "1", *argv])
    assert anova.main() == 0


@pytest.mark.parametrize("seeds,extra_top,log", [(1, 0, False), (1, 0, True), (1, 20, False), (3, 0, False),
                                                 (3, 0, True)])
def test_whole_table_output_is_byte_identical_to_the_pre_a37_script(tmp_path, monkeypatch, seeds, extra_top, log):
    rows = synthetic_rows(n_arch=4, seeds=seeds, extra_top=extra_top)
    # Rows the table must ignore: another item, another horizon, a non-finite value.
    rows += [{**rows[0], "item": "E6"}, {**rows[1], "horizon": 2}, {**rows[2], "best_val_mse": float("nan")}]
    write_ledger(tmp_path, rows)
    run_main(tmp_path, monkeypatch, *(["--log"] if log else []))
    written = (tmp_path / "results" / "anova" / f"X_T1{'_log' if log else ''}.json").read_bytes()
    assert written == pre_a37_output(rows, "X", 1, log).encode("utf-8")
    assert sorted(p.name for p in (tmp_path / "results" / "anova").iterdir()) == [f"X_T1{'_log' if log else ''}.json"]


@pytest.mark.skipif(not REAL, reason="reads the real ledger; run once after the merge with LEAGUETST_REAL_FILES=1")
@pytest.mark.parametrize("dataset,horizon,log", COMMITTED)
def test_committed_anova_files_are_reproduced_byte_for_byte(dataset, horizon, log) -> None:
    rows = anova.table_rows(read_rows(ROOT / "results" / "ledger.jsonl"), "E1", dataset, horizon)
    path = ROOT / "results" / "anova" / anova.output_name(dataset, horizon, log)
    assert anova.render(anova.compute(rows, dataset, horizon, log)).encode("utf-8") == path.read_bytes()


def test_output_names() -> None:
    assert anova.output_name("ETTh1", 336) == "ETTh1_T336.json"
    assert anova.output_name("ETTh1", 336, True) == "ETTh1_T336_log.json"
    assert anova.output_name("ETTh1", 336, False, True) == "ETTh1_T336_in_on.json"
    assert anova.output_name("ILI", 24, False, False) == "ILI_T24_in_off.json"


@pytest.mark.parametrize("flag", [True, False])
def test_half_is_the_unchanged_computation_on_the_kept_rows(flag: bool) -> None:
    rows = synthetic_rows(n_arch=3, extra_top=10)
    half = anova.compute(rows, "X", 1, instance_norm=flag)
    assert half["instance_norm_half"] is flag
    assert half["architectures"] == 3 and half["settings"] == 16 and half["configs"] == 48 and half["seeds_used"] == 1
    kept = [r for r in rows if r["model_config"]["instance_norm"] is flag]
    alone = anova.compute(kept, "X", 1)
    assert {k: v for k, v in half.items() if k != "instance_norm_half"} == alone
    assert half["share"]["interaction"] is None and half["share"]["seed_noise"] is None
    total = half["share"]["architecture"] + half["share"]["training_setting"] + half["share"]["interaction_plus_noise"]
    assert total == pytest.approx(1.0)
    norm = half["main_effects"]["instance_norm"]
    assert list(norm["means"]) == [str(flag)] and norm["counts"] == {str(flag): 48}
    assert abs(norm["share"]) < 1e-12  # one level: zero up to rounding
    assert half["main_effects"]["n_heads"]["share"] > 0 and half["main_effects"]["dropout"]["share"] > 0
    assert half["best_setting"]["instance_norm"] is flag


def test_half_on_the_first_row_appended_matches_the_table_e8_used() -> None:
    """With extra seeds for some RevIN-off configs, the half reads the first row of each config, as E8 does."""
    rows = synthetic_rows(n_arch=2, extra_top=12)
    off = anova.compute(rows, "X", 1, instance_norm=False)
    first = {}
    for r in rows:
        first.setdefault(r["config_id"], r)
    only_first = [r for r in first.values() if r["model_config"]["instance_norm"] is False]
    assert {k: v for k, v in off.items() if k != "instance_norm_half"} == anova.compute(only_first, "X", 1)


def test_half_with_several_seeds_separates_seed_noise() -> None:
    half = anova.compute(synthetic_rows(n_arch=2, seeds=3), "X", 1, instance_norm=False)
    share = half["share"]
    assert half["seeds_used"] == 3 and share["interaction_plus_noise"] is None
    assert share["architecture"] + share["training_setting"] + share["interaction"] + share["seed_noise"] == pytest.approx(1.0)


def test_half_refused_when_it_would_keep_other_seeds_than_the_whole_table() -> None:
    rows = synthetic_rows(n_arch=2, seeds=2)
    target = next(r["config_id"] for r in rows if r["model_config"]["instance_norm"] is False)
    rows = [r for r in rows if not (r["config_id"] == target and r["seed"] == 2022)]
    assert anova.compute(rows, "X", 1)["seeds_used"] == 1
    assert anova.compute(rows, "X", 1, instance_norm=False)["seeds_used"] == 1
    with pytest.raises(SystemExit, match="rows E8 used"):
        anova.compute(rows, "X", 1, instance_norm=True)


def test_incomplete_half_refused() -> None:
    rows = synthetic_rows(n_arch=2)
    drop = next(r["config_id"] for r in rows if r["model_config"]["instance_norm"] is True)
    rows = [r for r in rows if r["config_id"] != drop]
    with pytest.raises(SystemExit, match="full architecture x setting product"):
        anova.compute(rows, "X", 1, instance_norm=True)
    assert anova.compute(rows, "X", 1, instance_norm=False)["configs"] == 32


def test_main_writes_each_half_and_refuses_log(tmp_path, monkeypatch) -> None:
    rows = synthetic_rows(n_arch=2)
    write_ledger(tmp_path, rows)
    sha = "a" * 40
    monkeypatch.setenv("LEAGUETST_GIT_HASH", sha)
    for value, flag in (("true", True), ("false", False)):
        run_main(tmp_path, monkeypatch, "--instance-norm", value)
        path = tmp_path / "results" / "anova" / anova.output_name("X", 1, False, flag)
        expected = dict(anova.compute(rows, "X", 1, instance_norm=flag), table="E1", git_hash=sha)
        assert path.read_text() == anova.render(expected)
    monkeypatch.setattr(sys, "argv", ["anova.py", "--dataset", "X", "--horizon", "1", "--instance-norm", "true", "--log"])
    with pytest.raises(SystemExit):
        anova.main()
    assert not (tmp_path / "results" / "anova" / "X_T1_log_in_on.json").exists()


FORBIDDEN = ("fANOVA", "significant", "the architecture contributes", "does not matter", "adds little", "table_best",
             "PatchTST", "RQ3C", "test value")


def report_rows(n_arch: int = 3) -> list[dict]:
    return [{**r, "input_len": 336, "best_epoch": 30 if r["model_config"]["instance_norm"] else 12,
             "training": {"epochs": 30}} for r in synthetic_rows(n_arch=n_arch)]


def test_report_e8_table_reads_only_whole_table_files() -> None:
    import report

    assert report.is_whole_table_anova("ETTh1_T336.json") and report.is_whole_table_anova("ILI_T24_log.json")
    for name in ("ETTh1_T336_blockboot.json", "ETTh1_T336_in_on.json", "ILI_T24_in_off.json"):
        assert not report.is_whole_table_anova(name)


def test_report_e8_section_with_half_files_present(tmp_path, monkeypatch) -> None:
    import report

    rows = report_rows()
    folder = tmp_path / "results" / "anova"
    folder.mkdir(parents=True)
    (folder / anova.output_name("X", 1)).write_text(anova.render(anova.compute(rows, "X", 1)))
    for flag in (True, False):
        (folder / anova.output_name("X", 1, False, flag)).write_text(
            anova.render(anova.compute(rows, "X", 1, instance_norm=flag)))
    monkeypatch.setattr(report, "ROOT", tmp_path)
    table = [line for line in report.anova_section(rows) if line.startswith("| X T=1")]
    assert len(table) == 1 and "| raw |" in table[0]


def test_report_renders_the_halves(tmp_path) -> None:
    import report

    rows = report_rows()
    folder = tmp_path / "anova"
    assert report.anova_halves_lines(rows, folder, tmp_path / "verify") == []
    folder.mkdir()
    halves = {flag: anova.compute(rows, "X", 1, instance_norm=flag) for flag in (True, False)}
    for flag, half in halves.items():
        (folder / anova.output_name("X", 1, False, flag)).write_text(anova.render(half))
    (folder / anova.output_name("X", 1)).write_text("not json")  # the whole-table file is not read here
    withheld = "\n".join(report.anova_halves_lines(rows, folder, tmp_path / "verify"))
    assert "Within the RevIN-off half" not in withheld and "results/verify/RQ23/critic_accept" in withheld
    assert "excludes the instance_norm main effect" in withheld and "not read against each other" in withheld
    assert "pending verifier re-score" in withheld
    for marker in ("E8/halves_verified", "RQ23/critic_accept"):
        (tmp_path / "verify" / marker).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "verify" / marker).write_text("PASS\n")
    text = "\n".join(report.anova_halves_lines(rows, folder, tmp_path / "verify"))
    off = halves[False]
    varied = {f: e for f, e in off["main_effects"].items() if len(e["means"]) > 1}
    top = max(varied, key=lambda f: varied[f]["share"])
    low = min(varied[top]["means"], key=varied[top]["means"].get)
    assert (f"Within the RevIN-off half of the X T=1 table (validation, one seed, 30-epoch cap, A10 grid), the "
            f"architecture factor's share is {off['share']['architecture']:.3f} and the field with the largest main-effect "
            f"share is {top} (lowest marginal mean at {low}); per-field architecture shares are not an orthogonal split.") in text
    assert text.index("Within the RevIN-off half") < text.index("Within the RevIN-on half")
    assert (f"| X T=1 | RevIN-off | 1 | 48 (3 x 16) | {off['share']['architecture']:.3f} | "
            f"{off['share']['training_setting']:.3f} | {off['share']['interaction_plus_noise']:.3f} | n/a |") in text
    heads = off["main_effects"]["n_heads"]
    assert f"| {heads['share']:.3f} ({min(heads['means'], key=heads['means'].get)}) |" in text
    assert "| one level (False) |" in text and "| one level (True) |" in text
    assert "not an orthogonal split of the architecture share" in text and "verifier re-score in results/verify/E8/" in text
    assert "interaction (+ seed noise where seeds = 1)" in text
    assert not any(word in text for word in FORBIDDEN)
    (tmp_path / "verify" / "E8").mkdir(parents=True, exist_ok=True)
    (tmp_path / "verify" / "E8" / "halves_verified").write_text("")
    assert "verifier re-score in results/verify/E8/" in "\n".join(report.anova_halves_lines(rows, folder, tmp_path / "verify"))
