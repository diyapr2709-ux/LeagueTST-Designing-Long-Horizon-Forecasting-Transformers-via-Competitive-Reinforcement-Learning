"""scripts/split_half.py (A38) on synthetic matrices and files: the split, Spearman, cross ranks and the checks."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import split_half as sh  # noqa: E402


@pytest.mark.parametrize("n", [674, 675, 676, 1000, 1001, 2209])
def test_h_formula_and_halves_share_no_window_or_hour(n) -> None:
    h = sh.half_length(n)
    assert h == (n - 672) // 2 and 2 * h <= n - 672
    first, second = sh.halves(n)
    assert list(first) == list(range(h)) and list(second) == list(range(n - h, n))
    assert not set(first) & set(second)
    # Window i spans hours i to i + L + T - 1 (input and target); no hour falls in both halves.
    hours = lambda idx: set(range(int(idx.min()), int(idx.max()) + sh.GAP))
    assert not hours(first) & hours(second)


def test_too_few_windows_refused() -> None:
    with pytest.raises(SystemExit, match="no split halves"):
        sh.half_length(673)


def test_spearman_matches_scipy_with_and_without_ties() -> None:
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=200), rng.normal(size=200)
    y = 0.6 * x + y
    assert sh.spearman(x, y) == pytest.approx(spearmanr(x, y).statistic, abs=1e-12)
    xt, yt = np.round(x, 1), np.round(y, 1)
    assert sh.spearman(xt, yt) == pytest.approx(spearmanr(xt, yt).statistic, abs=1e-12)


def test_cross_ranks() -> None:
    first = np.array([0.5, 0.1, 0.9, 0.3])
    second = np.array([0.2, 0.6, 0.4, 0.8])
    out = sh.compare(first, second, ["a", "b", "c", "d"])
    # First half's best is b; in the second half b is the third lowest. Second half's best is a; second lowest in first.
    assert out["best_in_first"] == {"config_id": "b", "rank_in_second": 3}
    assert out["best_in_second"] == {"config_id": "a", "rank_in_first": 3}
    assert out["configs"] == 4
    same = sh.compare(first, first, ["a", "b", "c", "d"])
    assert same["spearman"] == pytest.approx(1.0) and same["best_in_first"]["rank_in_second"] == 1
    with pytest.raises(SystemExit, match="tie"):
        sh.best_index(np.array([0.1, 0.1, 0.3]))


def synthetic_matrix(seed: int = 0, configs: int = 12, windows: int = 700):
    rng = np.random.default_rng(seed)
    level = rng.uniform(0.3, 1.0, size=configs)
    drift = np.linspace(0.0, 0.5, windows)
    matrix = level[:, None] + rng.normal(scale=0.05, size=(configs, windows)) + drift[None, :] * rng.uniform(0, 1, configs)[:, None]
    ids = [f"c{i:02d}" for i in range(configs)]
    norm_on = np.arange(configs) % 2 == 1
    return matrix, ids, norm_on


def test_split_half_statistics_by_hand() -> None:
    matrix, ids, norm_on = synthetic_matrix()
    out = sh.split_half(matrix, ids, norm_on)
    h = (700 - 672) // 2
    assert out["h"] == h and out["first_half"] == [0, h - 1] and out["second_half"] == [700 - h, 699]
    assert out["windows_between"] == 700 - 2 * h
    first, second = matrix[:, :h].mean(axis=1), matrix[:, -h:].mean(axis=1)
    assert out["overall"]["spearman"] == pytest.approx(spearmanr(first, second).statistic, abs=1e-12)
    for label, mask in (("off", ~norm_on), ("on", norm_on)):
        part = out["within_instance_norm"][label]
        f, s = first[mask], second[mask]
        assert part["configs"] == int(mask.sum())
        assert part["spearman"] == pytest.approx(spearmanr(f, s).statistic, abs=1e-12)
        kept = [i for i, m in zip(ids, mask) if m]
        b1 = kept[int(np.argmin(f))]
        assert part["best_in_first"]["config_id"] == b1
        # Ranks are within the half: 1 plus the half's configs strictly below.
        assert part["best_in_first"]["rank_in_second"] == 1 + int((s < s[kept.index(b1)]).sum())
        assert 1 <= part["best_in_second"]["rank_in_first"] <= mask.sum()


def write_files(folder: Path, matrix: np.ndarray, ids: list[str], norm_on: np.ndarray) -> list[dict]:
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for cid, values, on in zip(ids, matrix, norm_on):
        path = folder / f"{cid}.npy"
        np.save(path, values.astype(np.float32))
        rows.append({"config_id": cid, "input_len": 336, "perwindow_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                     "best_val_mse": float(np.load(path).astype(np.float64).mean()), "model_config": {"instance_norm": bool(on)}})
    return rows


def test_run_reads_checked_files(tmp_path) -> None:
    matrix, ids, norm_on = synthetic_matrix()
    rows = write_files(tmp_path / "perwindow", matrix, ids, norm_on)
    out = sh.run(rows, tmp_path / "perwindow", configs=len(ids))
    stored = np.stack([np.load(tmp_path / "perwindow" / f"{c}.npy").astype(np.float64) for c in ids])
    assert out == {**sh.split_half(stored, ids, norm_on), "worst_mean_gap": out["worst_mean_gap"]}
    assert out["worst_mean_gap"] <= 1e-12


def test_run_refuses_bad_digest_mean_count_and_gap(tmp_path) -> None:
    matrix, ids, norm_on = synthetic_matrix()
    rows = write_files(tmp_path / "perwindow", matrix, ids, norm_on)
    with pytest.raises(SystemExit, match="expected 13 distinct configs"):
        sh.run(rows, tmp_path / "perwindow", configs=13)
    with pytest.raises(SystemExit, match="distinct configs"):
        sh.run(rows[:-1] + [rows[0]], tmp_path / "perwindow", configs=len(ids))
    with pytest.raises(SystemExit, match="L \\+ T"):
        sh.run([{**rows[0], "input_len": 104}] + rows[1:], tmp_path / "perwindow", configs=len(ids))
    with pytest.raises(SystemExit, match="digest"):
        sh.run([{**rows[0], "perwindow_sha256": "0" * 64}] + rows[1:], tmp_path / "perwindow", configs=len(ids))
    with pytest.raises(SystemExit, match="recorded best_val_mse"):
        sh.run([{**rows[0], "best_val_mse": rows[0]["best_val_mse"] + 1e-3}] + rows[1:], tmp_path / "perwindow",
               configs=len(ids))


def test_report_renders_the_split(tmp_path) -> None:
    import json

    import report

    path = tmp_path / "splithalf.json"
    assert report.split_half_lines(path, tmp_path / "verify") == []
    matrix, ids, norm_on = synthetic_matrix()
    result = {"dataset": "ETTh1", "horizon": 336, "seed": 2021, "worst_mean_gap": 3e-8, "git_hash": "0" * 40,
              **sh.split_half(matrix, ids, norm_on)}
    path.write_text(json.dumps(result))
    withheld = "\n".join(report.split_half_lines(path, tmp_path / "verify"))
    assert "Between two halves" not in withheld and "results/verify/RQ23/critic_accept" in withheld
    assert "strictly lower half-mean" in withheld and "separation between the two instance_norm groups" in withheld
    for marker in ("E8/splithalf_verified", "RQ23/critic_accept"):
        (tmp_path / "verify" / marker).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "verify" / marker).write_text("PASS\n")
    text = "\n".join(report.split_half_lines(path, tmp_path / "verify"))
    o, w = result["overall"], result["within_instance_norm"]
    assert (f"Between two halves of the ETTh1 validation period that share no hour, the table's per-config means have "
            f"Spearman {o['spearman']:.3f} overall and {w['off']['spearman']:.3f} and {w['on']['spearman']:.3f} within the "
            "RevIN-off and RevIN-on halves (one seed, validation).") in text
    assert f"h = floor((N - (L + T)) / 2) = floor((700 - 672) / 2) = {result['h']}" in text
    assert (f"| RevIN-on (6) | {w['on']['spearman']:.3f} | {w['on']['best_in_first']['rank_in_second']} of 6 | "
            f"{w['on']['best_in_second']['rank_in_first']} of 6 |") in text
    assert "not independent of that choice" in text and "not the A7 rank check" in text
    assert "pending verifier" in withheld and "verifier re-score in results/verify/E8/" in text
    for word in ("stable", "generalis", "robust", "confirmed", "consistently", "significant", "table_best", "PatchTST", "RQ3C"):
        assert word not in text
