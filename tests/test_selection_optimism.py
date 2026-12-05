"""scripts/selection_optimism.py (A39) on synthetic ledger rows: the Welch interval, the seed blocks and the checks."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import selection_optimism as so  # noqa: E402

CONFIGS = {
    "table_best": {"patch_len": 12, "stride": 12, "n_layers": 4, "n_heads": 2, "d_model": 16, "ff_ratio": 4,
                   "dropout": 0.3, "instance_norm": False, "channel_mode": "independent"},
    "table_best_revin_on": {"patch_len": 12, "stride": 12, "n_layers": 4, "n_heads": 2, "d_model": 16, "ff_ratio": 4,
                            "dropout": 0.3, "instance_norm": True, "channel_mode": "independent"},
    "patchtst42": {"patch_len": 16, "stride": 8, "n_layers": 3, "n_heads": 4, "d_model": 16, "ff_ratio": 8,
                   "dropout": 0.3, "instance_norm": True, "channel_mode": "independent"},
}


def test_welch_against_a_hand_computation() -> None:
    a, b = [1.0, 2.0, 4.0], [2.0, 3.0, 5.0, 7.0, 8.0]
    # Means 7/3 and 5; sample variances 7/3 and 6.5; squared standard errors 7/9 and 1.3.
    va, vb = 7 / 9, 1.3
    df = (va + vb) ** 2 / (va ** 2 / 2 + vb ** 2 / 4)
    half = stats.t.ppf(0.975, df) * math.sqrt(va + vb)
    w = so.welch(a, b)
    assert w["diff"] == pytest.approx(5 - 7 / 3, abs=1e-12) and w["df"] == pytest.approx(df, abs=1e-12)
    assert w["low"] == pytest.approx(5 - 7 / 3 - half, abs=1e-12) and w["high"] == pytest.approx(5 - 7 / 3 + half, abs=1e-12)
    assert w["selection_mean"] == pytest.approx(7 / 3) and w["fresh_mean"] == pytest.approx(5.0)
    ci = stats.ttest_ind(b, a, equal_var=False).confidence_interval(0.95)
    assert (w["low"], w["high"]) == pytest.approx((ci.low, ci.high), abs=1e-10)


def test_welch_refuses_degenerate_blocks() -> None:
    with pytest.raises(SystemExit, match="zero variance"):
        so.welch([1.0, 1.0, 1.0], [2.0, 2.0])
    with pytest.raises(SystemExit, match="at least two"):
        so.welch([1.0], [2.0, 3.0])


def curve(level: float, seed: int, length: int = 100) -> list[float]:
    """A validation curve whose minimum over epochs 1 to 30 is ``level`` (epoch 20) and whose later minimum is lower."""
    rng = np.random.default_rng(seed)
    values = list(level + 0.05 + rng.uniform(0, 0.01, size=length))
    values[19] = level
    values[60] = level - 0.02
    return values


def e6_row(dataset: str, horizon: int, arm: str, seed: int, level: float, gpu: str = "NVIDIA A10G") -> dict:
    c = curve(level, seed)
    return {"item": "E6", "dataset": dataset, "horizon": horizon, "config_id": arm, "seed": seed,
            "model_config": CONFIGS[arm], "val_curve": c, "best_val_mse": min(c), "gpu": gpu, "row_id": f"{arm}{seed}"}


def ledger(shift: dict[str, float]) -> list[dict]:
    """E6 rows for every registered arm and seed (fresh seeds shifted by ``shift[arm]``), plus E1 and distractors."""
    rows = []
    for (dataset, horizon), arms in so.ARMS.items():
        for arm in arms:
            for seed in so.SELECTION_SEEDS + so.FRESH_SEEDS:
                level = 0.4 + 0.001 * ((seed - 2021) % 3) + (shift[arm] if seed in so.FRESH_SEEDS else 0.0)
                rows.append(e6_row(dataset, horizon, arm, seed, level))
        for seed in so.SELECTION_SEEDS:
            rows.append({"item": "E1", "dataset": dataset, "horizon": horizon, "config_id": "p12s12l4h2d16f4r3n0i",
                         "seed": seed, "best_val_mse": 0.3 + 0.01 * (seed - 2021)})
    # Rows that must not be read: other horizons, other items.
    rows.append({**e6_row("ETTh1", 96, "table_best", 2021, 9.0)})
    rows.append({**e6_row("ETTh1", 336, "table_best", 2021, 9.0), "item": "RQ3C"})
    return rows


def test_seed_blocks_and_values() -> None:
    out = so.analyse(ledger({"table_best": 0.01, "patchtst42": 0.0, "table_best_revin_on": -0.005}))
    assert set(out) == {"ETTh1_T336", "ILI_T24"}
    assert set(out["ETTh1_T336"]["arms"]) == {"table_best", "patchtst42", "table_best_revin_on"}
    assert set(out["ILI_T24"]["arms"]) == {"table_best", "patchtst42"}
    tb = out["ETTh1_T336"]["arms"]["table_best"]
    assert tb["config_id"] == "p12s12l4h2d16f4r3n0i" and tb["selected"]
    sel = [0.4 + 0.001 * ((s - 2021) % 3) for s in so.SELECTION_SEEDS]
    fresh = [0.4 + 0.001 * ((s - 2021) % 3) + 0.01 for s in so.FRESH_SEEDS]
    assert tb["best_in_epochs_1_30"]["selection_mean"] == pytest.approx(np.mean(sel), abs=1e-12)
    assert tb["best_in_epochs_1_30"]["fresh_mean"] == pytest.approx(np.mean(fresh), abs=1e-12)
    assert tb["best_in_epochs_1_30"] == so.welch(sel, fresh)
    # The final value is the run's best over all epochs (0.02 below the epoch-1-to-30 minimum here).
    assert tb["final"]["diff"] == pytest.approx(tb["best_in_epochs_1_30"]["diff"], abs=1e-12)
    assert tb["final"]["selection_mean"] == pytest.approx(np.mean(sel) - 0.02, abs=1e-12)
    assert tb["seeds"]["2025"]["best_in_epochs_1_30"] == pytest.approx(fresh[1])
    assert tb["e1_reference"]["values"] == {"2021": 0.3, "2022": pytest.approx(0.31), "2023": pytest.approx(0.32)}
    assert tb["e1_reference"]["mean"] == pytest.approx(0.31)
    assert "e1_reference" not in out["ETTh1_T336"]["arms"]["patchtst42"]
    assert out["ETTh1_T336"]["arms"]["table_best_revin_on"]["best_in_epochs_1_30"]["diff"] == pytest.approx(
        np.mean(fresh) - 0.01 - 0.005 - np.mean(sel), abs=1e-12)


def test_a_run_that_stopped_before_epoch_30_reads_its_whole_curve() -> None:
    rows = ledger({"table_best": 0.0, "patchtst42": 0.0, "table_best_revin_on": 0.0})
    short = [0.5, 0.45, 0.47]
    target = lambda r: r["item"] == "E6" and r["dataset"] == "ILI" and r["config_id"] == "patchtst42" and r["seed"] == 2022
    out = so.analyse([{**r, "val_curve": short, "best_val_mse": 0.45} if target(r) else r for r in rows])
    assert out["ILI_T24"]["arms"]["patchtst42"]["seeds"]["2022"]["best_in_epochs_1_30"] == 0.45
    assert so.best_in_cap({"val_curve": list(range(40, 0, -1)), "config_id": "x", "seed": 1}) == 11.0


def test_missing_duplicate_seed_bad_curve_and_config_change_refused() -> None:
    rows = ledger({"table_best": 0.0, "patchtst42": 0.0, "table_best_revin_on": 0.0})
    target = lambda r: r["item"] == "E6" and r["dataset"] == "ILI" and r["config_id"] == "patchtst42"
    with pytest.raises(SystemExit, match="one row per seed"):
        so.analyse([r for r in rows if not (target(r) and r["seed"] == 2027)])
    with pytest.raises(SystemExit, match="one row per seed"):
        so.analyse(rows + [r for r in rows if target(r) and r["seed"] == 2027])
    with pytest.raises(SystemExit, match="no finite validation curve"):
        so.analyse([{**r, "val_curve": []} if target(r) and r["seed"] == 2022 else r for r in rows])
    with pytest.raises(SystemExit, match="no finite validation curve"):
        so.analyse([{**r, "val_curve": [float("nan")] + r["val_curve"][1:]} if target(r) and r["seed"] == 2022 else r
                    for r in rows])
    changed = {**CONFIGS["patchtst42"], "dropout": 0.2}
    with pytest.raises(SystemExit, match="model config differs"):
        so.analyse([{**r, "model_config": changed} if target(r) and r["seed"] == 2030 else r for r in rows])


def test_e1_reference_with_a_missing_seed() -> None:
    rows = [r for r in ledger({"table_best": 0.0, "patchtst42": 0.0, "table_best_revin_on": 0.0})
            if not (r["item"] == "E1" and r["dataset"] == "ILI" and r["seed"] == 2023)]
    ref = so.analyse(rows)["ILI_T24"]["arms"]["table_best"]["e1_reference"]
    assert ref["values"]["2023"] is None and ref["rows_per_seed"]["2023"] == 0 and ref["mean"] is None


def test_report_renders_one_table_and_the_registered_sentence(tmp_path) -> None:
    import json

    import report

    path = tmp_path / "selection_seeds.json"
    assert report.selection_optimism_section(path, tmp_path / "verify") == []
    rows = ledger({"table_best": 0.01, "patchtst42": 0.0, "table_best_revin_on": -0.005})
    out = {"selection_seeds": list(so.SELECTION_SEEDS), "fresh_seeds": list(so.FRESH_SEEDS), "epochs": so.EPOCHS,
           "level": so.LEVEL, "settings": so.analyse(rows), "git_hash": "0" * 40}
    path.write_text(json.dumps(out))
    withheld = "\n".join(report.selection_optimism_section(path, tmp_path / "verify"))
    assert "At its selection horizon" not in withheld and "Sentences withheld" in withheld
    assert "final" not in withheld
    (tmp_path / "verify" / "E6").mkdir(parents=True)
    (tmp_path / "verify" / "E6" / "optimism_verified").write_text("PASS\n")
    only_verifier = "\n".join(report.selection_optimism_section(path, tmp_path / "verify"))
    assert "At its selection horizon" not in only_verifier and "critic's ACCEPT" in only_verifier
    assert "A39 registers no interval on it" in only_verifier and "epochs 1 to 30 column only" in only_verifier
    (tmp_path / "verify" / "RQ23").mkdir(parents=True)
    (tmp_path / "verify" / "RQ23" / "critic_accept").write_text("ACCEPT\n")
    text = "\n".join(report.selection_optimism_section(path, tmp_path / "verify"))
    w = out["settings"]["ETTh1_T336"]["arms"]["table_best"]["best_in_epochs_1_30"]
    c = out["settings"]["ETTh1_T336"]["arms"]
    assert (f"At its selection horizon (ETTh1 T=336), table_best's validation value on seeds 2024 to 2030 was "
            f"{abs(w['diff']):.4f} (Welch 95% interval of the difference [{w['low']:+.4f}, {w['high']:+.4f}]) above its "
            f"value on its three selection seeds; the unselected arms moved "
            f"{c['patchtst42']['best_in_epochs_1_30']['diff']:+.4f} (patchtst42) and "
            f"{c['table_best_revin_on']['best_in_epochs_1_30']['diff']:+.4f} (table_best_revin_on). Seed-level only.") in text
    assert "(ILI T=24), table_best's validation value" in text and "the unselected arm moved" in text
    assert "| ETTh1 | 336 | table_best | NVIDIA A10G x10 |" in text
    assert "ETTh1 T=336 (p12s12l4h2d16f4r3n0i): 0.3000, 0.3100, 0.3200 (mean 0.3100)" in text
    assert "small device term" in text and "not measured" in text and "other horizons are not read" in text
    for word in ("significant", "remaining gap", "is real", "fraction"):
        assert word not in text
    rows = ledger({"table_best": -0.01, "patchtst42": 0.0, "table_best_revin_on": 0.0})
    out["settings"] = so.analyse(rows)
    path.write_text(json.dumps(out))
    text = "\n".join(report.selection_optimism_section(path, tmp_path / "verify"))
    assert "below its value on its three selection seeds" in text
