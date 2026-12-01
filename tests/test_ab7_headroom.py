"""AB7 part 1 (scripts/ablations/headroom.py): the class rule, the seed-0 bootstrap, and the guard that no PICK_E4B
ledger row and no path under results/e4b/search/, results/e4b/picks/ or a results/zaratan pick folder is read."""

from __future__ import annotations

import builtins
import io
import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "ablations"))

import headroom  # noqa: E402
import picks  # noqa: E402  (headroom's common puts scripts/ on the path)

from leaguetst import ledger  # noqa: E402

FORBIDDEN = re.compile(r"results/e4b/(search|picks)(/|$)|results/zaratan/[^/]*pick")
TABLES = (("ETTh1", 336), ("ILI", 24))
E6_BASE = {"ETTh1": 0.30, "ILI": 0.40}


class SealedRow:
    """Stands in for a PICK_E4B ledger row: reading anything but its item fails the test."""

    def __getitem__(self, key):
        if key != "item":
            raise AssertionError(f"a PICK_E4B row's {key!r} field was read")
        return "PICK_E4B"

    def __getattr__(self, name):
        raise AssertionError(f"a PICK_E4B row's {name!r} attribute was read")


class Guard:
    def __init__(self) -> None:
        self.touched: list[str] = []

    def violations(self) -> list[str]:
        return [p for p in self.touched if FORBIDDEN.search(p)]


@pytest.fixture
def guard(monkeypatch) -> Guard:
    """Record every path opened or listed, and seal every PICK_E4B row the ledger reader yields."""
    seen = Guard()

    def recording(real):
        def wrapper(path=".", *args, **kwargs):
            if isinstance(path, (str, bytes, os.PathLike)):
                seen.touched.append(Path(os.path.abspath(os.fsdecode(path))).as_posix())
            return real(path, *args, **kwargs)
        return wrapper

    for module, name in ((builtins, "open"), (io, "open"), (os, "open"), (os, "scandir"), (os, "listdir")):
        monkeypatch.setattr(module, name, recording(getattr(module, name)))
    real_rows = ledger.read_rows

    def sealed_rows(path=ledger.LEDGER):
        for row in real_rows(path):
            yield SealedRow() if row["item"] == "PICK_E4B" else row

    monkeypatch.setattr(ledger, "read_rows", sealed_rows)
    monkeypatch.setattr(picks, "read_rows", sealed_rows)
    return seen


def cid(i: int) -> str:
    return f"c{i:03d}"


def row(item: str, dataset: str, horizon: int, seed: int, config: str, best: float, curve=None,
        device: str = "cuda", gpu: str = "NVIDIA A10") -> dict:
    curve = list(curve) if curve is not None else [best + 0.1, best]
    return {"item": item, "dataset": dataset, "horizon": horizon, "seed": seed, "config_id": config,
            "best_val_mse": best, "val_curve": curve, "train_curve": curve, "epochs_run": len(curve),
            "model_config": {}, "device": device, "gpu": gpu, "row_id": f"{item}-{dataset}-{horizon}-{seed}-{config}"}


def e6_curve(seed: int, base: float) -> list[float]:
    """Flat at 0.9 with a dip at epoch 13; seeds 2021 to 2023 dip to 0.0001, and epoch 61 (outside 1 to 30) to 0.01."""
    curve = [0.9] * 100
    curve[12] = 0.0001 if seed <= 2023 else base + 0.001 * (seed - 2024)
    curve[60] = 0.01
    return curve


@pytest.fixture
def fake_repo(tmp_path: Path, monkeypatch) -> Path:
    """A synthetic repository with every AB7 input, PICK_E4B rows in the ledger and decoy forbidden folders."""
    rows = []
    for dataset, horizon in TABLES:
        sd = headroom.POOLED_SD[dataset]
        for i in range(100):
            for k, seed in enumerate((2021, 2022, 2023)):
                rows.append(row("E1", dataset, horizon, seed, cid(i), 0.30 + 0.001 * i + 0.0001 * (k - 1)))
        for i in range(3, 67):
            rows.append(row("E3b", dataset, horizon, 3001, cid(i), 0.305 + 0.001 * i,
                            gpu="NVIDIA A10G" if i % 2 else "NVIDIA A10"))
        rows.append(row("E3b", dataset, horizon, 3002, cid(3), 0.0))
        for seed in range(2021, 2031):
            rows.append(row("E6", dataset, horizon, seed, "table_best", 0.0, e6_curve(seed, E6_BASE[dataset]), gpu="NVIDIA A10G"))
            rows.append(row("E6", dataset, horizon, seed, "patchtst42", 0.0, [0.0001] * 100))
            rows.append(row("E6", dataset, 999, seed, "table_best", 0.0, [0.0001] * 100))
        for i in range(10, 30):
            for seed, sign in ((4001, 1), (4002, -1)):
                device, gpu = ("mps", "") if i >= 20 else ("cuda", "NVIDIA A10" if seed == 4001 else "NVIDIA A10G")
                rows.append(row("PICK", dataset, horizon, seed, cid(i), 0.35 + 0.001 * i + sign * 0.0005, device=device, gpu=gpu))
                rows.append(row("PICK_E4B", dataset, horizon, seed, cid(i), 0.0))
        runs = []
        for seed in range(30):
            pick25, pick50 = cid(20 + seed % 10), cid(10 + seed % 10)
            runs.append({"method": "random", "seed": seed, "trace": [[30, cid(90)], [720, pick25], [1440, pick50], [2400, cid(1)]]})
            runs.append({"method": "re", "seed": seed, "trace": [[30, cid(99)]]})
        folder = tmp_path / "results" / "search" / "E3" / f"{dataset}_T{horizon}"
        folder.mkdir(parents=True)
        (folder / "cpu_runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs))
    (tmp_path / "results" / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    st_rows = []
    for dataset, _ in TABLES:
        sd = headroom.POOLED_SD[dataset]
        for name, factor in (("re vs random @25", 0.8), ("tpe vs random @25", 1.2), ("re vs random @50", 0.9),
                             ("tpe vs random @50", 1.4), ("re vs random @100", 9.0), ("re vs tpe @25", 7.0)):
            st_rows.append({"comparison": f"{dataset} picks: {name}", "detectable_80": factor * sd})
    st_rows.append({"comparison": "ILI T24 re vs random @25", "detectable_80": 50.0})
    (tmp_path / "results" / "ablations").mkdir(parents=True)
    (tmp_path / "results" / "ablations" / "ST-power.json").write_text(json.dumps({"rows": st_rows}))
    power = {d: {"pairs": {f"pair {i}": {"detectable_primary_n20_sd_units": 0.5 + 0.1 * i} for i in range(6)}} for d, _ in TABLES}
    (tmp_path / "results" / "e4b").mkdir(parents=True)
    (tmp_path / "results" / "e4b" / "power.json").write_text(json.dumps(power))

    for decoy in ("results/e4b/search/ETTh1_T336/grpo_runs.jsonl", "results/e4b/picks/ETTh1_T336_ids_1.txt",
                  "results/zaratan/rl-20261201-pick-ILI/registry.json"):
        (tmp_path / decoy).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / decoy).write_text("decoy\n")
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts" / "picks.py", tmp_path / "scripts" / "picks.py")
    monkeypatch.setattr(headroom, "ROOT", tmp_path)
    monkeypatch.setattr(picks, "ROOT", tmp_path)
    return tmp_path


# the guard

def test_guard_catches_a_sealed_row_and_a_forbidden_path(fake_repo, guard):
    """Positive control: the guard below would fail if the code read a PICK_E4B value or a forbidden folder."""
    with pytest.raises(AssertionError, match="PICK_E4B"):
        [r["best_val_mse"] for r in picks.read_rows(fake_repo / "results" / "ledger.jsonl")]
    (fake_repo / "results" / "e4b" / "picks" / "ETTh1_T336_ids_1.txt").read_text()
    list((fake_repo / "results" / "zaratan" / "rl-20261201-pick-ILI").glob("*"))
    assert len(guard.violations()) == 2


def test_audit_never_reads_pick_e4b_rows_or_forbidden_paths(fake_repo, guard):
    result = headroom.compute()
    headroom.write_json(fake_repo / headroom.OUTPUT, result)
    assert guard.violations() == []
    assert (fake_repo / "results" / "ledger.jsonl").as_posix() in guard.touched
    for name in ("ETTh1_T336", "ILI_T24"):
        read = result["provenance"]["ledger"]["by_table"][name]["rows"]
        assert read == {"E1": 300, "E3b": 65, "E6": 20, "PICK": 40}
    assert json.loads((fake_repo / headroom.OUTPUT).read_text())["part_d"]["computed"] is False


@pytest.mark.skipif(not (ROOT / "results" / "ledger.jsonl").exists(), reason="needs the committed ledger")
def test_audit_on_the_repository_never_reads_pick_e4b_rows_or_forbidden_paths(guard):
    result = headroom.compute()
    assert guard.violations() == []
    assert set(result["tables"]) == {"ETTh1_T336", "ILI_T24"}


# definitions, on the synthetic repository

def test_synthetic_audit_follows_the_registration(fake_repo, guard):
    tables = headroom.compute()["tables"]
    for dataset, horizon in TABLES:
        out = tables[f"{dataset}_T{horizon}"]
        sd = headroom.POOLED_SD[dataset]
        primary = out["near_oracle"]["primary"]
        assert [c["config_id"] for c in primary["configs"]] == [cid(i) for i in range(3, 8)]
        assert primary["level"] == pytest.approx(np.mean([0.305 + 0.001 * i for i in range(3, 8)]))
        assert primary["device_counts"] == {"cuda NVIDIA A10": 2, "cuda NVIDIA A10G": 3}
        sensitivity = out["near_oracle"]["sensitivity"]
        assert [s["seed"] for s in sensitivity["seeds"]] == list(range(2024, 2031))
        assert {s["epoch"] for s in sensitivity["seeds"]} == {13}
        assert sensitivity["level"] == pytest.approx(E6_BASE[dataset] + 0.003)
        rs = out["random_search"]
        assert rs["picks"]["25"]["7"] == cid(27) and rs["picks"]["50"]["7"] == cid(17)
        mean25, mean50 = 0.35 + 0.001 * 24.5, 0.35 + 0.001 * 14.5
        assert rs["mean"]["25"] == pytest.approx(mean25) and rs["mean"]["50"] == pytest.approx(mean50)
        assert rs["mean"]["mean_25_50"] == pytest.approx((mean25 + mean50) / 2)
        assert rs["devices"]["counts"]["all"] == {"cuda NVIDIA A10": 10, "cuda NVIDIA A10G": 10, "mps": 20}
        assert rs["devices"]["counts"]["25"] == {"mps": 20}
        x = out["x"]["primary"]["25"]
        assert x["raw_mse"]["x"] == pytest.approx(mean25 - primary["level"])
        assert x["sd_units"]["x"] == pytest.approx(x["raw_mse"]["x"] / sd)
        assert x["sd_units"]["low"] <= x["sd_units"]["x"] <= x["sd_units"]["high"]
        y = out["y"]
        assert (y["25"]["low"], y["25"]["high"]) == (pytest.approx(0.8), pytest.approx(1.2))
        assert (y["50"]["low"], y["50"]["high"]) == (pytest.approx(0.9), pytest.approx(1.4))
        assert len(y["25"]["rows"]) == 2 and len(y["50"]["rows"]) == 2
        assert (y["mean_25_50"]["low"], y["mean_25_50"]["high"]) == (pytest.approx(0.5), pytest.approx(1.0))
    etth1, ili = tables["ETTh1_T336"]["class"], tables["ILI_T24"]["class"]
    for endpoint in headroom.ENDPOINTS:
        assert etth1[endpoint] == {"class": "exists", "primary": "exists", "sensitivity": "exists"}
        assert ili[endpoint] == {"class": "undetermined", "primary": "exists", "sensitivity": "absent"}
    assert tables["ETTh1_T336"]["n1_sentence"] == headroom.N1["exists"]
    assert tables["ILI_T24"]["n1_sentence"] == headroom.N1["undetermined"]


# the class rule

@pytest.mark.parametrize("low, high, expected", [
    (1.2, 3.0, "exists"),        # lower end equal to the largest Y
    (2.0, 3.0, "exists"),
    (-1.0, 0.79, "absent"),
    (-1.0, 0.8, "undetermined"),  # upper end equal to the smallest Y is not below it
    (0.9, 1.1, "undetermined"),
    (1.19, 3.0, "undetermined"),
])
def test_class_rule(low, high, expected):
    assert headroom.classify(low, high, 0.8, 1.2) == expected


def test_readings_that_disagree_are_undetermined():
    assert headroom.combine("exists", "exists") == "exists"
    assert headroom.combine("absent", "absent") == "absent"
    assert headroom.combine("exists", "absent") == "undetermined"
    assert headroom.combine("absent", "undetermined") == "undetermined"
    assert headroom.combine("undetermined", "undetermined") == "undetermined"


# the bootstrap

def test_bootstrap_is_seed_zero_and_deterministic():
    rng = np.random.default_rng(11)
    per_seed, oracle, sd = rng.normal(0.4, 0.01, (30, 2)), rng.normal(0.38, 0.005, 5), 0.0132
    first = headroom.x_intervals(per_seed, oracle, sd)
    headroom.x_intervals(rng.normal(size=(30, 2)), rng.normal(size=7), 1.0)
    assert headroom.x_intervals(per_seed, oracle, sd) == first
    draws = np.random.default_rng(0)
    seeds = draws.integers(0, 30, (4000, 30))
    configs = draws.integers(0, 5, (4000, 5))
    for name, column in (("25", per_seed[:, 0]), ("50", per_seed[:, 1]), ("mean_25_50", per_seed.mean(axis=1))):
        boots = column[seeds].mean(axis=1) - oracle[configs].mean(axis=1)
        low, high = np.quantile(boots, (0.025, 0.975))
        assert first[name]["raw_mse"] == {"x": column.mean() - oracle.mean(), "low": low, "high": high}
        assert first[name]["sd_units"]["low"] == pytest.approx(low / sd, rel=1e-12)
        assert first[name]["sd_units"]["high"] == pytest.approx(high / sd, rel=1e-12)


def test_n1_sentences_are_the_plan_text_verbatim():
    text = " ".join((ROOT / "docs" / "novelty_plan_2026-12-01.md").read_text().split())
    for sentence in headroom.N1.values():
        assert f'"{sentence}"' in text
