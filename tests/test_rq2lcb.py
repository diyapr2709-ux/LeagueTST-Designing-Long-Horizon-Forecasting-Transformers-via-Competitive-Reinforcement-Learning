"""RQ2-LCB (A41) on synthetic LCBench-shaped fixtures only; no LCBench file is opened.

The fixtures copy LCBench's layout as A41 and configs/rq2lcb.json describe it (lw: dataset -> config_id -> {config,
log, results}; 3seed: dataset -> config_id -> budget -> {config, results: {seed: record}, log}), with test fields
holding a sentinel value that must never reach a derived array, and synthetic values throughout.
"""

from __future__ import annotations

import ast
import copy
import io
import itertools
import json
import math
import re
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import kendalltau, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import e5_readability  # noqa: E402
import report  # noqa: E402
import rq2lcb  # noqa: E402
import rq2lcb_align  # noqa: E402
import rq2lcb_convert  # noqa: E402
from leaguetst.lcbench import referee, stats, stream  # noqa: E402
from leaguetst.lcbench.align import BRANCH_ALIGNED, BRANCH_NOT_ALIGNED  # noqa: E402
from leaguetst.lcbench.parse import epoch_index, read_lw, read_three_seed  # noqa: E402
from leaguetst.lcbench.schema import StopRun, hp_value, load_config, pin, sha256_file  # noqa: E402
from leaguetst.lcbench.search import regularized_evolution, run_search, tpe  # noqa: E402
from leaguetst.lcbench.table import (ARRAYS, CubeSpace, TaskData, check_arrays, cube, eligible, label,  # noqa: E402
                                     load_task, seed_sd)
from leaguetst.search import replay  # noqa: E402

HASH = "0" * 40
SENTINEL = 777.0  # every test field holds it; it must never reach a derived array
CFG = load_config()
NAMES = CFG["hyperparameters"]["names"]
STR_KEYS = {"imputation_strategy": "mean", "learning_rate_scheduler": "cosine_annealing", "loss": "cross_entropy_weighted",
            "network": "shapedmlpnet", "normalization_strategy": "standardize", "optimizer": "sgd",
            "activation": "relu", "mlp_shape": "funnel"}


# Synthetic LCBench-shaped objects.

def synth_config(rng: np.random.Generator, bool_layers: bool = True) -> dict:
    layers = int(rng.integers(1, 5))
    return {"batch_size": int(round(math.exp(rng.uniform(math.log(16), math.log(512))))), **STR_KEYS,
            "max_dropout": float(rng.uniform(0, 1)), "cosine_annealing_T_max": 50, "cosine_annealing_eta_min": 1e-8,
            "max_units": int(round(math.exp(rng.uniform(math.log(64), math.log(1024))))),
            "num_layers": True if (bool_layers and layers == 1) else layers,
            "learning_rate": float(math.exp(rng.uniform(math.log(1e-4), math.log(1e-1)))),
            "momentum": float(rng.uniform(0.1, 0.99)), "weight_decay": float(rng.uniform(1e-5, 1e-1))}


def quality(config: dict) -> float:
    lr = math.log10(config["learning_rate"])
    return 0.3 + 0.08 * (lr + 2.0) ** 2 + 0.2 * config["max_dropout"] + 0.05 * float(config["num_layers"])


def lw_object(rng: np.random.Generator, config: dict, epochs: list[int] | None = None) -> tuple[dict, float]:
    epochs = epochs if epochs is not None else list(range(52))
    q = quality(config) + rng.normal(0, 0.02)
    t = np.array(epochs, dtype=float)
    val = q + 1.5 * np.exp(-t / 6.0) + rng.normal(0, 0.005, len(t))
    train = 0.8 * q + 1.5 * np.exp(-t / 5.0) + rng.normal(0, 0.005, len(t))
    curve = lambda: [float(x) for x in rng.uniform(0, 1, len(t))]
    sentinel = [SENTINEL] * len(t)
    log = {"time": curve(), "epoch": list(epochs), "Train/loss": [float(x) for x in train],
           "Train/train_accuracy": curve(), "Train/val_accuracy": curve(),
           "Train/train_cross_entropy": [float(x) for x in train], "Train/val_cross_entropy": [float(x) for x in val],
           "Train/train_balanced_accuracy": curve(), "Train/val_balanced_accuracy": curve(),
           "Train/test_result": sentinel, "Train/test_cross_entropy": sentinel, "Train/test_balanced_accuracy": sentinel,
           "Train/lr": curve()}
    params = int(config["max_units"]) * 10 * int(config["num_layers"]) + 7
    results = {"model_parameters": params, "final_train_cross_entropy": float(train[-1]),
               "final_train_accuracy": 0.5, "final_train_balanced_accuracy": 0.5,
               "final_val_cross_entropy": float(val[-1]), "final_val_accuracy": 0.5,
               "final_val_balanced_accuracy": 0.5, "final_test_cross_entropy": SENTINEL,
               "final_test_accuracy": SENTINEL, "final_test_balanced_accuracy": SENTINEL, "OpenML_task_id": 3945,
               "test_split": SENTINEL, "budget": 50, "seed": 1, "instances": 100, "classes": 2, "features": 5}
    return {"log": log, "config": config, "results": results}, q


def seed_record(value: float, params: int) -> dict:
    return {"model_parameters": params, "final_train_cross_entropy": value * 0.8, "final_train_accuracy": 0.5,
            "final_train_balanced_accuracy": 0.5, "final_val_cross_entropy": value, "final_val_accuracy": 0.5,
            "final_val_balanced_accuracy": 0.5, "final_test_cross_entropy": SENTINEL, "final_test_accuracy": SENTINEL,
            "final_test_balanced_accuracy": SENTINEL, "OpenML_task_id": 3945, "test_split": SENTINEL, "budget": 50,
            "seed": 1, "instances": 100, "classes": 2, "features": 5}


def three_seed_object(rng: np.random.Generator, config: dict, q: float, seeds=("1", "2", "3")) -> dict:
    out = {}
    for budget in ("25", "50", "12", "6"):
        results = {s: seed_record(q + float(rng.normal(0, 0.03)), 99) for s in seeds}
        out[budget] = {"config": dict(config), "results": results,
                       "log": {s: {"epoch": list(range(int(budget) + 2)), "Train/test_cross_entropy": [SENTINEL]}
                               for s in seeds}}
    return out


def build_files(tmp: Path, tasks: dict[str, int], seed: int = 0, mismatch: dict[str, int] | None = None,
                missing_seed: dict[str, int] | None = None, zero_final: dict[str, int] | None = None) -> dict:
    """Write a synthetic lw JSON, a 3seed zip, a MANIFEST and a config pointing at them; return the config."""
    rng = np.random.default_rng(seed)
    lw, three = {}, {}
    for task, n in tasks.items():
        lw[task], three[task] = {}, {}
        ids = list(range(n))
        rng.shuffle(ids)  # file order is not id order
        for cid in ids:
            config = synth_config(rng)
            obj, q = lw_object(rng, config)
            lw[task][str(cid)] = obj
            three[task][str(cid)] = three_seed_object(rng, config, q)
        for cid in range((mismatch or {}).get(task, 0)):
            three[task][str(cid)]["50"]["config"]["momentum"] += 0.01
        for cid in range((missing_seed or {}).get(task, 0)):
            del three[task][str(cid)]["50"]["results"]["2"]
        for cid in range((zero_final or {}).get(task, 0)):  # epoch 50 sits at curve index 50 in these fixtures
            lw[task][str(cid)]["log"]["Train/val_cross_entropy"][50] = 0.0
    ext = tmp / "external"
    (ext / "raw/lookup/lcbench_lw").mkdir(parents=True)
    (ext / "raw/lookup/lcbench_3seed").mkdir(parents=True)
    lw_path = ext / "raw/lookup/lcbench_lw/data_2k_lw.json"
    lw_path.write_text(json.dumps(lw))
    zip_path = ext / "raw/lookup/lcbench_3seed/bench_full.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("bench_full.json", json.dumps(three))
    cfg = copy.deepcopy(CFG)
    cfg["inputs"]["external_root"] = str(ext)
    cfg["inputs"]["lw"]["sha256"] = sha256_file(lw_path)
    cfg["inputs"]["three_seed"]["sha256"] = sha256_file(zip_path)
    cfg["inputs"]["derived_root"] = str(ext / "derived" / "lcbench")
    cfg["inputs"]["derived_manifest"] = str(ext / "derived" / "lcbench" / "MANIFEST.json")
    cfg["tasks"]["names"] = list(tasks)
    manifest = {"lookup_benchmarks": [
        {"name": cfg["inputs"]["lw"]["manifest_entry"], "tasks": list(tasks),
         "files": {"data_2k_lw.json": {"sha256": cfg["inputs"]["lw"]["sha256"]}}},
        {"name": cfg["inputs"]["three_seed"]["manifest_entry"],
         "files": {"bench_full.zip": {"sha256": cfg["inputs"]["three_seed"]["sha256"]}}}]}
    (ext / "MANIFEST.json").write_text(json.dumps(manifest))
    return cfg


def items_of(obj: dict):
    return stream.iter_configs(io.StringIO(json.dumps(obj)))


# Streaming reader and the test-field drop.

def test_stream_matches_json_and_drops_test_keys_at_every_depth():
    rng = np.random.default_rng(1)
    obj, _ = lw_object(rng, synth_config(rng))
    obj["results"]["nested"] = {"TeSt_inner": 1, "keep": [1, {"Test": 2, "ok": 3}]}
    data = {"taskA": {"3": obj, "1": {"config": {}, "x": 1}}, "my_TEST_task": {"0": {"a": 1}},
            "taskB": {"2": {"latest": 1}}}
    text = json.dumps(data, indent=2)
    for chunk in (3, 7, 64, 1 << 20):  # buffer boundaries everywhere
        got = list(stream.iter_configs(io.StringIO(text), chunk=chunk))
        assert [(t, c) for t, c, _ in got] == [("taskA", "3"), ("taskA", "1"), ("taskB", "2")]
        dumped = json.dumps([o for _, _, o in got])
        assert "test" not in dumped.lower()
        assert str(SENTINEL) not in dumped
        assert got[0][2]["results"]["nested"] == {"keep": [1, {"ok": 3}]}
        assert got[2][2] == {}  # "latest" contains "test": the rule drops any key containing it, in any case


def test_test_rule_is_case_insensitive_substring():
    for key in ("test", "TEST", "Train/test_cross_entropy", "final_Test_accuracy", "test_split", "latest"):
        assert stream.is_test_key(key)
    for key in ("Train/val_cross_entropy", "model_parameters", "epoch", "num_layers"):
        assert not stream.is_test_key(key)
    # No needed task, hyperparameter or field name contains "test" (critic R.6).
    assert not any(stream.is_test_key(k) for k in CFG["tasks"]["names"] + NAMES)


def test_stream_refuses_duplicates_and_trailing_text():
    with pytest.raises(stream.StructureError):
        list(stream.iter_configs(io.StringIO('{"a": {"1": {}, "1": {}}}')))
    with pytest.raises(stream.StructureError):
        list(stream.iter_configs(io.StringIO('{"a": {"1": {}}, "a": {"2": {}}}')))
    with pytest.raises(stream.StructureError):
        list(stream.iter_configs(io.StringIO('{"a": {"1": {}}} x')))
    with pytest.raises(stream.StructureError):
        list(stream.iter_configs(io.StringIO('{"a": {"1": [1, 2]}}')))
    with pytest.raises(stream.StructureError):
        list(stream.iter_configs(io.StringIO('{"a": {"1": {"b": 1}')))


def test_derived_arrays_hold_no_test_value_end_to_end(tmp_path):
    cfg = build_files(tmp_path, {"taskA": 60, "taskB": 40})
    rq2lcb_align.run(cfg, tmp_path / "alignment.json", HASH)
    rq2lcb_convert.run(cfg, tmp_path / "alignment.json", HASH)
    derived = Path(cfg["inputs"]["derived_root"])
    for task in ("taskA", "taskB"):
        with np.load(derived / f"{task}.npz") as z:
            assert sorted(z.files) == sorted(ARRAYS)
            assert not any("test" in name.lower() for name in z.files)
            for name in z.files:
                assert not np.any(z[name] == SENTINEL), name
    manifest = json.loads((derived / "MANIFEST.json").read_text())
    assert "test" not in json.dumps(manifest["arrays"]).lower()


def test_check_arrays_stops_on_a_test_field():
    arrays = {name: np.zeros(1) for name in ARRAYS}
    arrays["val_test_ce"] = np.zeros(1)
    with pytest.raises(StopRun, match="test field"):
        check_arrays(arrays, "fixture")


# Key pinning, epoch index and the alignment branch.

def test_pin_unique_suffix_or_stop():
    assert pin({"Train/val_cross_entropy": 1, "Train/val_accuracy": 2}, "val_cross_entropy", "x") == "Train/val_cross_entropy"
    with pytest.raises(StopRun, match="2 keys"):
        pin({"Train/val_cross_entropy": 1, "final_val_cross_entropy": 2}, "val_cross_entropy", "x")
    with pytest.raises(StopRun, match="0 keys"):
        pin({"Train/val_accuracy": 1}, "val_cross_entropy", "x")


def lw_task(rng, n=5, epochs=None, task="t"):
    data = {task: {}}
    for cid in range(n):
        data[task][str(cid)] = lw_object(rng, synth_config(rng), epochs)[0]
    return data


def test_read_lw_pins_keys_and_stops_on_a_second_match_or_a_changed_key():
    rng = np.random.default_rng(2)
    data = lw_task(rng)
    pinned: dict = {}
    out = read_lw(items_of(data), ["t"], NAMES, pinned)
    assert pinned == {"lw_val_cross_entropy": "Train/val_cross_entropy",
                      "lw_train_cross_entropy": "Train/train_cross_entropy", "lw_epoch": "epoch",
                      "lw_model_parameters": "model_parameters"}
    assert out["t"].epoch_index == (1, 50) and out["t"].curve_lengths == {52}
    bad = copy.deepcopy(data)
    bad["t"]["3"]["log"]["extra_val_cross_entropy"] = bad["t"]["3"]["log"]["Train/val_cross_entropy"]
    with pytest.raises(StopRun, match="unique match"):
        read_lw(items_of(bad), ["t"], NAMES, {})
    changed = copy.deepcopy(data)
    changed["t"]["4"]["log"]["val_cross_entropy"] = changed["t"]["4"]["log"].pop("Train/val_cross_entropy")
    with pytest.raises(StopRun, match="elsewhere"):
        read_lw(items_of(changed), ["t"], NAMES, {})


def test_listed_task_missing_from_either_file_stops():
    rng = np.random.default_rng(3)
    data = lw_task(rng)
    with pytest.raises(StopRun, match="absent from the lw file"):
        read_lw(items_of(data), ["t", "u"], NAMES, {})
    three = {"t": {"0": three_seed_object(rng, synth_config(rng), 0.5)}}
    with pytest.raises(StopRun, match="absent from the 3seed file"):
        read_three_seed(items_of(three), ["t", "u"], NAMES, "50", ["1", "2", "3"], {})


def test_three_seed_unexpected_seed_key_stops_and_missing_seed_is_nan():
    rng = np.random.default_rng(4)
    config = synth_config(rng)
    obj = three_seed_object(rng, config, 0.5)
    del obj["50"]["results"]["2"]
    got = read_three_seed(items_of({"t": {"0": obj}}), ["t"], NAMES, "50", ["1", "2", "3"], {}, values=True)
    assert math.isnan(got["t"].val[0][1]) and math.isfinite(got["t"].val[0][0])
    obj["50"]["results"]["4"] = obj["50"]["results"]["1"]
    with pytest.raises(StopRun, match="outside the expected"):
        read_three_seed(items_of({"t": {"0": obj}}), ["t"], NAMES, "50", ["1", "2", "3"], {})


def test_epoch_index_identification_and_its_stops():
    assert epoch_index(list(range(52)), "x") == (1, 50)
    assert epoch_index(list(range(1, 51)), "x") == (0, 49)
    assert epoch_index([0.0] + [float(e) for e in range(1, 51)] + [50.5], "x") == (1, 50)
    with pytest.raises(StopRun, match="epoch 1 occurs 2 times"):
        epoch_index([1, 1] + list(range(2, 51)), "x")
    with pytest.raises(StopRun, match="epoch 50 occurs 0 times"):
        epoch_index(list(range(50)), "x")
    with pytest.raises(StopRun, match="not at the index"):
        epoch_index([1, 99] + list(range(2, 51)), "x")
    rng = np.random.default_rng(5)
    data = lw_task(rng, n=3)
    data["t"]["2"] = lw_object(rng, synth_config(rng), list(range(1, 53)))[0]
    with pytest.raises(StopRun, match="another curve index"):
        read_lw(items_of(data), ["t"], NAMES, {})


def test_num_layers_true_reads_as_one_and_false_stops():
    assert hp_value(True, "num_layers", "x") == 1.0
    assert hp_value(3, "num_layers", "x") == 3.0
    with pytest.raises(StopRun):
        hp_value(False, "num_layers", "x")
    with pytest.raises(StopRun):
        hp_value("4", "num_layers", "x")
    with pytest.raises(StopRun):
        hp_value(float("nan"), "momentum", "x")


def test_config_ids_ascending_integer_order(tmp_path):
    with pytest.raises(StopRun, match="not a decimal integer"):
        read_lw(items_of({"t": {"a1": {"config": {}, "log": {}, "results": {}}}}), ["t"], NAMES, {})
    rng = np.random.default_rng(6)
    data = {"t": {}}
    for cid in ("10", "9", "100", "2"):  # string order would be 10, 100, 2, 9
        data["t"][cid] = lw_object(rng, synth_config(rng))[0]
    three = {"t": {cid: three_seed_object(rng, synth_config(rng), 0.5) for cid in ("100", "9")}}
    lw = read_lw(items_of(data), ["t"], NAMES, {}, values=True)
    ts = read_three_seed(items_of(three), ["t"], NAMES, "50", ["1", "2", "3"], {}, values=True)
    arrays = rq2lcb_convert.task_arrays(lw["t"], ts["t"], 1e-12, 7, 3)
    assert arrays["ids"].tolist() == [2, 9, 10, 100]
    assert arrays["three_seed_ids"].tolist() == [9, 100]
    assert arrays["hp"][3].tolist() == [float(v) if not isinstance(v, bool) else 1.0 for v in
                                        (data["t"]["100"]["config"][n] for n in NAMES)]


@pytest.mark.parametrize("n_mismatch,aligned", [(0, True), (1, True), (2, False)])
def test_alignment_branch_at_the_99_percent_threshold(tmp_path, n_mismatch, aligned):
    # 100 ids: 1 mismatch is 99% equal (aligned), 2 mismatches is 98% (not aligned).
    cfg = build_files(tmp_path, {"taskA": 100, "taskB": 30}, mismatch={"taskA": n_mismatch})
    record = rq2lcb_align.run(cfg, tmp_path / "alignment.json", HASH)
    assert record["aligned"] is aligned
    assert record["branch"] == (BRANCH_ALIGNED if aligned else BRANCH_NOT_ALIGNED)
    assert record["tasks"]["taskA"]["equal_ids"] == 100 - n_mismatch
    assert record["tasks"]["taskA"]["epoch_1_index"] == 1 and record["tasks"]["taskA"]["epoch_50_index"] == 50
    assert record["keys"]["lw_val_cross_entropy"]["key"] == "Train/val_cross_entropy"
    assert record["keys"]["three_seed_val_cross_entropy"]["key"] == "final_val_cross_entropy"
    assert json.loads((tmp_path / "alignment.json").read_text()) == json.loads(json.dumps(record))
    with pytest.raises(StopRun, match="runs once"):
        rq2lcb_align.run(cfg, tmp_path / "alignment.json", HASH)


def test_alignment_relative_tolerance():
    from leaguetst.lcbench.schema import hp_equal
    a = [1.0, 64.0, 16.0, 1e-3, 0.5, 1e-4, 0.2]
    assert hp_equal(a, [x * (1 + 5e-13) for x in a], 1e-12)
    assert not hp_equal(a, [a[0], a[1], a[2], a[3] * (1 + 5e-12), a[4], a[5], a[6]], 1e-12)


def test_sha_mismatch_stops_and_writes_nothing(tmp_path):
    cfg = build_files(tmp_path, {"taskA": 20})
    bad = copy.deepcopy(cfg)
    bad["inputs"]["lw"]["sha256"] = "f" * 64
    with pytest.raises(StopRun, match="differs from the external MANIFEST"):
        rq2lcb_align.run(bad, tmp_path / "alignment.json", HASH)
    lw_path = Path(cfg["inputs"]["external_root"]) / cfg["inputs"]["lw"]["path"]
    lw_path.write_text(lw_path.read_text() + " ")
    with pytest.raises(StopRun, match="fails its SHA-256 check"):
        rq2lcb_align.run(cfg, tmp_path / "alignment.json", HASH)
    assert not (tmp_path / "alignment.json").exists()


def test_convert_needs_matching_alignment_and_runs_once(tmp_path):
    cfg = build_files(tmp_path, {"taskA": 30})
    with pytest.raises(StopRun, match="missing"):
        rq2lcb_convert.run(cfg, tmp_path / "alignment.json", HASH)
    rq2lcb_align.run(cfg, tmp_path / "alignment.json", HASH)
    record = json.loads((tmp_path / "alignment.json").read_text())
    record["keys"]["lw_val_cross_entropy"]["key"] = "Train/other_val_cross_entropy"
    (tmp_path / "bad.json").write_text(json.dumps(record))
    with pytest.raises(StopRun):
        rq2lcb_convert.run(cfg, tmp_path / "bad.json", HASH)
    assert not Path(cfg["inputs"]["derived_root"]).exists()
    manifest = rq2lcb_convert.run(cfg, tmp_path / "alignment.json", HASH)
    assert manifest["alignment"]["branch"] == BRANCH_ALIGNED
    with pytest.raises(StopRun, match="runs once"):
        rq2lcb_convert.run(cfg, tmp_path / "alignment.json", HASH)


def test_converted_arrays_are_the_epoch_1_to_50_slice(tmp_path):
    cfg = build_files(tmp_path, {"taskA": 25}, missing_seed={"taskA": 2})
    rq2lcb_align.run(cfg, tmp_path / "alignment.json", HASH)
    rq2lcb_convert.run(cfg, tmp_path / "alignment.json", HASH)
    data = load_task(Path(cfg["inputs"]["derived_root"]) / "taskA.npz", "taskA")
    lw = json.loads((Path(cfg["inputs"]["external_root"]) / cfg["inputs"]["lw"]["path"]).read_text())
    for i, cid in enumerate(data.ids):
        obj = lw["taskA"][str(cid)]
        assert data.val[i].tolist() == obj["log"]["Train/val_cross_entropy"][1:51]
        assert data.train[i].tolist() == obj["log"]["Train/train_cross_entropy"][1:51]
        assert data.final[i] == obj["log"]["Train/val_cross_entropy"][50]
        assert data.model_parameters[i] == obj["results"]["model_parameters"]
    assert np.isnan(data.ts_val[:2, 1]).all() and np.isfinite(data.ts_val[2:]).all()
    lab = label(data, BRANCH_ALIGNED)
    assert np.isnan(lab[:2]).all()  # ids 0 and 1 lack seed 2: no finite label, so not eligible
    assert eligible(data, lab).tolist() == list(range(2, 25))
    assert label(data, BRANCH_NOT_ALIGNED).tolist() == data.final.tolist()
    full = data.ts_val[2:]
    assert seed_sd(data) == pytest.approx(math.sqrt(np.mean(np.var(full, axis=1, ddof=1))), rel=1e-15)


def test_label_excludes_ids_whose_config_block_differs():
    data = TaskData("t", np.array([0, 1, 2]), np.ones((3, 7)), np.ones((3, 50)), np.ones((3, 50)), np.ones(3),
                    np.array([0, 1, 2]), np.array([[1.0, 2.0, 3.0]] * 3), np.array([True, False, True]))
    lab = label(data, BRANCH_ALIGNED)
    assert lab[0] == 2.0 and math.isnan(lab[1]) and lab[2] == 2.0


# The unit cube and the snap.

def test_cube_scaling_with_log_coordinates():
    hp = np.array([[1, 64, 16, 1e-4, 0.1, 1e-5, 0.0], [4, 1024, 512, 1e-1, 0.99, 1e-1, 1.0],
                   [2, 256, 64, 1e-2, 0.5, 5e-2, 0.25]], dtype=float)
    x = cube(hp, NAMES, CFG["hyperparameters"]["log_scale"])
    assert x[0].tolist() == [0.0] * 7 and x[1].tolist() == [1.0] * 7
    assert x[2, 1] == pytest.approx(math.log(256 / 64) / math.log(1024 / 64))
    assert x[2, 3] == pytest.approx(2 / 3)
    assert x[2, 0] == pytest.approx(1 / 3) and x[2, 6] == pytest.approx(0.25)
    with pytest.raises(StopRun, match="constant"):
        cube(np.ones((3, 7)), NAMES, [])


def test_snap_nearest_unseen_ties_to_smaller_id():
    points = np.array([[0.5, 0.5], [0.0, 0.0], [1.0, 1.0], [0.25, 0.5], [0.75, 0.5]])
    space = CubeSpace(np.array([3, 5, 8, 11, 20]), points, ["a", "b"])
    assert space.snap([0.375, 0.5], set()) == 3  # 3 and 11 tie exactly at 0.125: the smaller id
    assert space.snap([0.5, 0.5], set()) == 3
    assert space.snap([0.5, 0.5], {3}) == 11  # 11 and 20 tie exactly at 0.25: the smaller id
    assert space.snap([0.5, 0.5], {3, 11}) == 20
    assert space.snap([0.9, 0.9], {8}) == 20
    with pytest.raises(replay.BudgetExhausted):
        space.snap([0.5, 0.5], {3, 5, 8, 11, 20})


def test_snap_brute_force():
    rng = np.random.default_rng(7)
    points = rng.uniform(0, 1, (200, 7))
    points[50] = points[10]  # an exact tie
    ids = np.arange(1000, 1200)
    space = CubeSpace(ids, points, NAMES)
    seen = set(int(c) for c in rng.choice(ids, 60, replace=False)) - {1010, 1050}
    for p in list(rng.uniform(0, 1, (30, 7))) + [points[10]]:
        dist = {int(c): math.dist(p, points[i]) for i, c in enumerate(ids) if int(c) not in seen}
        best = min(dist.values())
        assert space.snap(p, seen) == min(c for c, d in dist.items() if d == best)


# Searches: seeding as replay.run_method, the budget, RE's snapped population and TPE's tell.

def synth_space(n=400, seed=8):
    rng = np.random.default_rng(seed)
    points = rng.uniform(0, 1, (n, 7))
    ids = np.arange(n) * 3 + 1
    values = {int(c): float(0.2 + np.sum((p - 0.3) ** 2) + 0.01 * rng.uniform()) for c, p in zip(ids, points)}
    return CubeSpace(ids, points, NAMES), values


def reference_re(space, values, budget, seed):
    """RE written out again from A41's text, on the generator replay.run_method gives a method."""
    from collections import deque
    rng = np.random.default_rng(seed + 1_000_003)
    looked, population, seen = [], deque(), set()
    for index in rng.permutation(len(space.ids))[:20]:
        cid = space.ids[index]
        looked.append(cid)
        population.append((cid, values[cid]))
        seen.add(cid)
    while len(looked) < budget:
        picks = rng.choice(len(population), size=min(5, len(population)), replace=False)
        parent = min((population[i] for i in picks), key=lambda item: item[1])[0]
        point = space.points[space.index[parent]].copy()
        j = int(rng.integers(7))
        point[j] = rng.random()
        d = np.array([math.dist(point, space.points[i]) if c not in seen else math.inf
                      for i, c in enumerate(space.ids)])
        child = space.ids[int(np.argmin(d))]
        looked.append(child)
        population.append((child, values[child]))
        seen.add(child)
        population.popleft()
    return looked


@pytest.mark.parametrize("seed", range(10))
def test_re_matches_a_written_out_reference_and_spends_exactly_the_budget(seed):
    space, values = synth_space()
    got = run_search(regularized_evolution(20, 5), space, values, 100, seed)
    assert len(got) == len(set(got)) == 100
    assert got == reference_re(space, values, 100, seed)
    assert run_search(regularized_evolution(20, 5), space, values, 100, seed) == got  # deterministic
    assert run_search(regularized_evolution(20, 5), space, values, 100, seed + 1) != got


def test_runs_use_replay_run_method_seeding(monkeypatch):
    seen = {}
    real = replay.run_method

    def spy(method, table, space, budget, seed, noise_sd=0.0):
        seen.update(budget=budget, seed=seed, noise_sd=noise_sd, epochs={o[0].epochs_run for o in table.obs.values()})
        return real(method, table, space, budget, seed, noise_sd)

    import leaguetst.lcbench.search as search_mod
    monkeypatch.setattr(search_mod, "run_method", spy)
    space, values = synth_space(100)
    looked = search_mod.run_search(regularized_evolution(20, 5), space, values, 30, 4)
    assert seen == {"budget": 1500, "seed": 4, "noise_sd": 0.0, "epochs": {50}} and len(looked) == 30


class FakeReplaySpace:
    """A small categorical space with replay.Space's interface, for replay.tpe itself."""

    def __init__(self):
        fields = replay.MUTABLE_FIELDS
        self.domains = {f: [0, 1] for f in fields}
        self.choices = {}
        for bits in itertools.product([0, 1], repeat=len(fields)):
            cid = "c" + "".join(map(str, bits))
            self.choices[cid] = dict(zip(fields, bits))
        self.ids = sorted(self.choices)
        self.id_set = set(self.ids)

    def to_id(self, params):
        cid = "c" + "".join(str(params[f]) for f in replay.MUTABLE_FIELDS)
        return cid if cid in self.id_set else None


def recorded_studies(monkeypatch):
    import optuna
    studies = []
    real = optuna.create_study

    def create(*args, **kwargs):
        study = real(*args, **kwargs)
        studies.append(study)
        return study

    monkeypatch.setattr(optuna, "create_study", create)
    return studies


def tell_contract(study, looked, params_of, value_of):
    """Every asked trial is FAIL; the completed trials are the charged configs, in order, with their own params
    and the log of their value."""
    import optuna
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    failed = [t for t in study.trials if t.state == optuna.trial.TrialState.FAIL]
    assert len(done) == len(looked)
    assert len(failed) == len(study.trials) - len(done)
    for trial, cid in zip(done, looked):
        assert trial.params == params_of(cid)
        assert trial.value == math.log(value_of(cid))
    return len(failed)


def test_tpe_tells_the_snapped_config_as_replay_tpe_does(monkeypatch):
    studies = recorded_studies(monkeypatch)
    # replay.tpe on a categorical space: the behaviour A41 copies.
    space = FakeReplaySpace()
    rows = [{"config_id": c, "seed": 0, "best_val_mse": 1.0 + sum(space.choices[c].values()) / 10 + i * 1e-4,
             "val_curve": [2.0], "epochs_run": 30, "model_config": {}} for i, c in enumerate(space.ids)]
    table = replay.Table(rows)
    oracle = replay.run_method(replay.tpe(), table, space, 30 * 40, seed=1)
    replay_looked = [c for c, *_ in oracle.charges]
    replay_fail = tell_contract(studies[-1], replay_looked,
                                lambda c: {f: space.choices[c][f] for f in replay.MUTABLE_FIELDS}, table.true_value)
    assert replay_fail == len(replay_looked) + 1  # the ask whose charge ran out was told FAIL, never added
    # The LCBench TPE keeps the same contract with cube coordinates.
    cube_space, values = synth_space(300)
    looked = run_search(tpe(10, True), cube_space, values, 40, 2)
    assert len(looked) == len(set(looked)) == 40
    fails = tell_contract(studies[-1], looked, lambda c: dict(zip(NAMES, map(float, cube_space.point(c)))),
                          values.get)
    assert fails == len(looked) + 1
    assert run_search(tpe(10, True), cube_space, values, 40, 2) == looked


def test_tpe_sampler_seed_is_the_generators_first_draw(monkeypatch):
    import optuna
    seeds = []
    real = optuna.samplers.TPESampler

    def sampler(*args, **kwargs):
        seeds.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(optuna.samplers, "TPESampler", sampler)
    cube_space, values = synth_space(100)
    run_search(tpe(10, True), cube_space, values, 12, 5)
    expected = int(np.random.default_rng(5 + 1_000_003).integers(2**31))
    assert seeds == [{"seed": expected, "n_startup_trials": 10, "multivariate": True}]


# The matched draw against e5_referee.py's own code, the plain draw and E5's stream order.

def e5_matched_set(groups, pos, space, rng):
    """scripts/e5_referee.py's matched_set closure, compiled from its source with its free names bound."""
    tree = ast.parse((ROOT / "scripts" / "e5_referee.py").read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    fn = next(n for n in ast.walk(main) if isinstance(n, ast.FunctionDef) and n.name == "matched_set")
    namespace = {"groups": groups, "pos": pos, "space": space, "NEAREST": 5, "rng": rng}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "e5_referee.matched_set", "exec"), namespace)
    return namespace["matched_set"]


def synth_context(n_pool=300, seed=9):
    rng = np.random.default_rng(seed)
    pool = sorted(int(x) for x in rng.choice(5000, n_pool, replace=False))
    lab = {c: float(rng.uniform()) for c in pool}
    lab[pool[5]] = lab[pool[6]]  # a tie in the label: id order decides
    ctx = rq2lcb.TaskContext.__new__(rq2lcb.TaskContext)
    ctx.label, ctx.final = lab, {c: v + float(rng.normal(0, 0.01)) for c, v in lab.items()}
    ctx.pool, ctx.nearest, ctx.s_t = pool, 5, 0.05
    ctx.members = sorted(pool, key=lab.get)
    ctx.pos = {c: i for i, c in enumerate(ctx.members)}
    ctx.ref = SimpleNamespace(predicted={c: v + float(rng.normal(0, 0.05)) for c, v in lab.items()},
                              epoch_k={c: v + float(rng.normal(0, 0.1)) for c, v in lab.items()},
                              config_only={c: float(rng.normal()) for c in pool},
                              param_score={c: float(rng.integers(100)) for c in pool})
    return ctx


def test_matched_draw_equals_e5_referee_on_a_shared_fixture():
    ctx = synth_context()
    groups = {False: list(ctx.members)}
    pos = dict(ctx.pos)
    space = SimpleNamespace(choices={c: {"instance_norm": False} for c in ctx.pool})
    rng_ours, rng_e5 = np.random.default_rng(11), np.random.default_rng(11)
    theirs = e5_matched_set(groups, pos, space, rng_e5)
    rng_pick = np.random.default_rng(12)
    for size in (5, 40, 90, 150):  # 150 of 300 forces the widening branch
        proposed = sorted(int(x) for x in rng_pick.choice(ctx.pool, size, replace=False))
        for _ in range(5):
            assert ctx.matched_set(proposed, rng_ours) == theirs(proposed)
    # and against A24 addendum 4's matcher (e5_readability), which passes the generator in
    table = SimpleNamespace(true_value=ctx.label.get)
    matcher = e5_readability.matcher(ctx.pool, table, space)
    a, b = np.random.default_rng(13), np.random.default_rng(13)
    proposed = sorted(ctx.pool[::7])
    assert [ctx.matched_set(proposed, a) for _ in range(4)] == [matcher(proposed, b) for _ in range(4)]


def test_matched_sets_stay_in_the_pool_and_avoid_the_set():
    ctx = synth_context()
    proposed = sorted(ctx.pool[:120])
    rng = np.random.default_rng(14)
    for _ in range(10):
        m = ctx.matched_set(proposed, rng)
        assert len(m) == len(proposed) and not set(m) & set(proposed) and set(m) <= set(ctx.pool)


def test_score_runs_follows_e5_stream_order_and_skips_short_runs_before_drawing():
    ctx = synth_context()
    cfg = copy.deepcopy(CFG)
    cfg["comparison_sets"]["n_matched"], cfg["comparison_sets"]["n_plain"] = 3, 4
    train = set(ctx.pool[:10])
    pick = np.random.default_rng(15)
    runs = [("regularized_evolution", s, [int(x) for x in pick.choice(ctx.pool, 30, replace=False)]) for s in range(3)]
    runs.insert(1, ("regularized_evolution", 9, ctx.pool[:12]))  # 12 looked up, all but 2 in training: skipped
    runs += [("tpe", s, [int(x) for x in pick.choice(ctx.pool, 25, replace=False)]) for s in range(2)]
    out = rq2lcb.score_runs(ctx, runs, train, cfg)
    assert out["regularized_evolution"]["skipped"] == [{"seed": 9, "n": 2}]
    # Reference: E5's loop written out, one default_rng(0), matched then plain per run, the short run not drawing.
    rng = np.random.default_rng(0)
    groups = {False: list(ctx.members)}
    space = SimpleNamespace(choices={c: {"instance_norm": False} for c in ctx.pool})
    theirs = e5_matched_set(groups, dict(ctx.pos), space, rng)
    expected = []
    for method, seed, looked in runs:
        proposed = sorted({c for c in looked if c not in train})
        if len(proposed) < 5:
            continue
        others = [c for c in ctx.pool if c not in set(proposed)]
        matched = [theirs(proposed) for _ in range(3)]
        plain = [sorted(rng.choice(others, len(proposed), replace=False)) for _ in range(4)]
        expected.append((method, seed, rq2lcb.draws_digest(matched),
                         rq2lcb.draws_digest([[int(x) for x in p] for p in plain])))
    got = [(m, r["seed"], r["matched_draws_sha256"], r["plain_draws_sha256"]) for m in rq2lcb.METHODS
           for r in out[m]["runs"]]
    assert got == expected


def test_analyse_task_runs_re_seeds_then_tpe_seeds(monkeypatch, tmp_path):
    order = []

    def fake_search(method, space, values, budget, seed):
        order.append((method.__qualname__.split(".")[0], seed))
        return list(space.ids[seed * 7: seed * 7 + 30])

    monkeypatch.setattr(rq2lcb, "run_search", fake_search)
    cfg = build_files(tmp_path, {"taskA": 520})
    cfg["eligibility"]["min_eligible_ids"] = 500
    cfg["comparison_sets"]["n_matched"] = cfg["comparison_sets"]["n_plain"] = 2
    rq2lcb_align.run(cfg, tmp_path / "alignment.json", HASH)
    rq2lcb_convert.run(cfg, tmp_path / "alignment.json", HASH)
    record = rq2lcb.analyse_task("taskA", str(Path(cfg["inputs"]["derived_root"]) / "taskA.npz"), BRANCH_ALIGNED, cfg)
    assert order == [("regularized_evolution", s) for s in range(10)] + [("tpe", s) for s in range(10)]
    assert record["methods"]["tpe"]["value"]["runs"] == 10


# Metrics.

def brute_force_regret(values, s):
    pairs = list(itertools.combinations(values, 2))
    return (np.mean([min(a, b) for a, b in pairs]) - min(values)) / s


@pytest.mark.parametrize("n", [2, 3, 7, 40])
def test_random_pair_regret_against_enumeration(n):
    rng = np.random.default_rng(n)
    values = list(rng.uniform(0, 1, n)) + [0.5, 0.5]
    assert e5_readability.random_pair_regret(values, 0.07) == pytest.approx(brute_force_regret(values, 0.07), rel=1e-12)


def test_set_metrics_by_hand():
    ctx = synth_context(40)
    ids = sorted(ctx.pool[:12])
    m = ctx.metrics(ids)
    pred = [ctx.ref.predicted[c] for c in ids]
    lab = [ctx.label[c] for c in ids]
    assert m["tau_true"] == pytest.approx(kendalltau(pred, lab)[0])
    assert m["tau_final"] == pytest.approx(kendalltau(pred, [ctx.final[c] for c in ids])[0])
    top2 = sorted(ids, key=lambda c: ctx.ref.predicted[c])[:2]
    regret = (min(ctx.label[c] for c in top2) - min(lab)) / ctx.s_t
    assert m["top2_regret_sd"] == pytest.approx(regret)
    assert m["excess_sd"] == pytest.approx(regret - brute_force_regret(lab, ctx.s_t))
    assert m["label_sd"] == pytest.approx(float(np.std(lab, ddof=1)))
    pairs = list(itertools.combinations(range(len(ids)), 2))
    near = sum(abs(lab[a] - lab[b]) < ctx.s_t for a, b in pairs) / len(pairs)
    sep = [(a, b) for a, b in pairs if abs(lab[a] - lab[b]) >= ctx.s_t]
    sep_tau = sum(np.sign(pred[a] - pred[b]) * np.sign(lab[a] - lab[b]) for a, b in sep) / len(sep)
    assert m["near_tie_share"] == pytest.approx(near) and m["tau_separated"] == pytest.approx(sep_tau)
    assert m["tau_epoch_k"] == pytest.approx(kendalltau([ctx.ref.epoch_k[c] for c in ids], lab)[0])
    assert m["tau_param_count"] == pytest.approx(kendalltau([ctx.ref.param_score[c] for c in ids], lab)[0])
    assert m["referee_minus_epoch_k"] == pytest.approx(m["tau_true"] - m["tau_epoch_k"])


def test_referee_k_rule_draw_and_parameter_sign():
    rng = np.random.default_rng(16)
    n = 600
    hp = np.column_stack([rng.integers(1, 5, n), np.exp(rng.uniform(4, 7, n)), np.exp(rng.uniform(3, 6, n)),
                          np.exp(rng.uniform(-9, -2, n)), rng.uniform(0.1, 0.99, n), rng.uniform(1e-5, 0.1, n),
                          rng.uniform(0, 1, n)])
    q = 0.3 + 0.1 * hp[:, 6] + rng.normal(0, 0.05, n)
    val = q[:, None] + np.exp(-np.arange(1, 51) / 6)[None, :] + rng.normal(0, 0.01, (n, 50))
    data = TaskData("t", np.arange(n) * 2, hp, val, val * 0.9, hp[:, 1] * 3 + 1, np.arange(n) * 2,
                    np.repeat(q[:, None], 3, axis=1), np.ones(n, dtype=bool))
    ids = data.ids
    ref = referee.build(data, ids, CFG)
    order = np.random.default_rng(150).permutation(n)
    assert ref.k_select_ids == [int(ids[i]) for i in order[:150]]
    assert ref.train_ids == [int(ids[i]) for i in order[150:450]]
    assert ref.pool == sorted(set(map(int, ids)) - set(ref.train_ids))
    rows = order[:150]
    taus = {k: kendalltau(val[rows, :k].min(axis=1), val[rows, 49])[0] for k in (1, 2, 3)}
    assert ref.k == max((1, 2, 3), key=lambda k: (round(taus[k], 6), -k))
    t_rows = order[150:450]
    tau_p = kendalltau(data.model_parameters[t_rows], val[t_rows, 49])[0]
    assert ref.param_sign == (-1.0 if tau_p < 0 else 1.0)
    c = ref.pool[0]
    assert ref.param_score[c] == ref.param_sign * data.model_parameters[c // 2]
    assert ref.epoch_k[c] == val[c // 2, :ref.k].min()


def test_choose_k_ties_to_smaller_k():
    final = np.arange(10, dtype=float)
    val = np.column_stack([final, final, final])  # every k ranks perfectly: tie
    assert referee.choose_k(val, final, (1, 2, 3))[0] == 1


# Statistics against hand-computed values and enumeration.

def brute_wilcoxon(d):
    d = np.asarray([x for x in d if x != 0], dtype=float)
    ranks = stats.average_ranks(np.abs(d))
    t = ranks[d > 0].sum()
    sums = [sum(r for r, s in zip(ranks, signs) if s) for signs in itertools.product([0, 1], repeat=len(d))]
    lo = np.mean([x <= t + 1e-9 for x in sums])
    hi = np.mean([x >= t - 1e-9 for x in sums])
    return min(1.0, 2 * min(lo, hi))


def test_wilcoxon_by_hand():
    r = stats.wilcoxon_exact([1.0, 2.0, 3.0])
    assert r["t_plus"] == 6 and r["p"] == 0.25
    r = stats.wilcoxon_exact([-1.0, 2.0, 3.0, 4.0])  # T+ = 9 of 10; P(T+ >= 9) = 2/16
    assert r["t_plus"] == 9 and r["p"] == 0.25
    r = stats.wilcoxon_exact([0.0, 0.0, 1.5])
    assert r["n_zero"] == 2 and r["n_nonzero"] == 1 and r["p"] == 1.0
    assert stats.wilcoxon_exact([0.0, 0.0])["p"] == 1.0


@pytest.mark.parametrize("seed", range(6))
def test_wilcoxon_against_enumeration_with_ties_and_zeros(seed):
    rng = np.random.default_rng(seed)
    d = list(np.round(rng.normal(0.2, 1, 11), 1)) + [0.0, 0.3, -0.3]
    assert stats.wilcoxon_exact(d)["p"] == pytest.approx(brute_wilcoxon(d), abs=1e-12)


@pytest.mark.parametrize("seed", range(4))
def test_wilcoxon_matches_scipy_exact_without_ties(seed):
    rng = np.random.default_rng(seed + 100)
    d = rng.normal(0.3, 1, 20)
    assert stats.wilcoxon_exact(d)["p"] == pytest.approx(wilcoxon(d, method="exact").pvalue, rel=1e-10)


def test_hodges_lehmann_by_hand_and_table_constant():
    hl = stats.hodges_lehmann([1.0, 2.0, 4.0], 0.95)
    assert hl["estimate"] == 2.25  # Walsh averages 1, 1.5, 2, 2.5, 3, 4
    assert hl["low"] == -math.inf and hl["high"] == math.inf  # n = 3 cannot reach 95%
    # n = 10 at 95%: the tabled constant is C = 9 (P(T+ <= 8) = 25/1024), interval [W(9), W(47)] of 55.
    d = np.array([-0.9, -0.4, 0.1, 0.35, 0.8, 1.1, 1.6, 2.2, 2.9, 3.7])
    w = sorted((d[i] + d[j]) / 2 for i in range(10) for j in range(i, 10))
    hl = stats.hodges_lehmann(d, 0.95)
    assert (hl["low"], hl["high"]) == (w[8], w[46])
    assert hl["coverage"] == 1 - 2 * 25 / 1024
    assert hl["estimate"] == float(np.median(w))


@pytest.mark.parametrize("n,level", [(8, 0.95), (12, 0.975), (15, 0.95), (35, 0.95), (35, 0.975)])
def test_hodges_lehmann_constant_against_enumeration(n, level):
    sums = np.array([sum(r for r, s in zip(range(1, n + 1), signs) if s)
                     for signs in itertools.product([0, 1], repeat=n)]) if n <= 15 else None
    cdf = stats.null_cdf_no_ties(n)
    if sums is not None:
        assert [float(np.mean(sums <= t)) for t in range(len(cdf))] == pytest.approx(cdf.tolist(), abs=1e-15)
    alpha = 1 - level
    c = max(c for c in range(0, n * (n + 1) // 2 + 1) if c == 0 or cdf[c - 1] <= alpha / 2)
    d = np.random.default_rng(n).normal(size=n)
    w = stats.walsh_averages(d)
    hl = stats.hodges_lehmann(d, level)
    assert (hl["low"], hl["high"]) == (w[c - 1], w[len(w) - c])
    assert hl["coverage"] >= level


def signs_for(n: int, t: int) -> np.ndarray:
    """Differences 1..n (no ties) whose positive ranks sum to t."""
    positive, left = set(), t
    for r in range(n, 0, -1):
        if r <= left:
            positive.add(r)
            left -= r
    assert left == 0
    return np.array([r if r in positive else -r for r in range(1, n + 1)], dtype=float)


def test_null_distribution_against_scipy_at_n35():
    # The interval constant for n = 35 at 95% is the largest c with P(T+ <= c - 1) <= 0.025; scipy's exact test
    # (an independent implementation) puts the same boundary between T+ = c - 1 and T+ = c.
    cdf = stats.null_cdf_no_ties(35)
    c = int(np.sum(cdf <= 0.025))
    assert wilcoxon(signs_for(35, c - 1), method="exact").pvalue <= 0.05
    assert wilcoxon(signs_for(35, c), method="exact").pvalue > 0.05
    assert stats.wilcoxon_exact(signs_for(35, c - 1))["p"] == pytest.approx(
        wilcoxon(signs_for(35, c - 1), method="exact").pvalue, rel=1e-12)


def test_holm_by_hand():
    out = stats.holm({"T1": 0.01, "T2": 0.04, "T3": 0.03, "T4": 0.2}, 0.05)
    assert {k: round(v["p_holm"], 12) for k, v in out.items()} == {"T1": 0.04, "T3": 0.09, "T2": 0.09, "T4": 0.2}
    assert [k for k, v in out.items() if v["reject"]] == ["T1"]
    out = stats.holm({"T1": 0.001, "T2": 0.002, "T3": 0.9, "T4": 1.0}, 0.05)
    assert out["T1"]["reject"] and out["T2"]["reject"] and not out["T3"]["reject"]
    assert out["T2"]["p_holm"] == pytest.approx(0.006)


def test_task_bootstrap_is_seeded_and_percentile():
    d = np.random.default_rng(17).normal(0, 1, 35)
    b = stats.bootstrap_mean(d, 4000, 0, 0.95)
    rng = np.random.default_rng(0)
    means = [d[rng.integers(0, 35, 35)].mean() for _ in range(4000)]
    assert b["low"] == np.percentile(means, 2.5) and b["high"] == np.percentile(means, 97.5)
    assert b["mean"] == d.mean() and stats.bootstrap_mean(d, 4000, 0, 0.95) == b


def test_non_inferiority_rule_and_power_arithmetic():
    assert stats.non_inferior({"low": -0.049}, 0.05)
    assert not stats.non_inferior({"low": -0.05}, 0.05)
    assert not stats.non_inferior({"low": -0.2}, 0.05)
    assert round(stats.detectable_sd(35, 0.05), 2) == 0.48
    assert round(stats.detectable_sd(35, 0.0125), 2) == 0.58


# Task values, the Holm family, the reading rule, refusals.

def fake_task(rng, shift_matched, shift_plain, runs=10):
    def block():
        out = []
        for s in range(runs):
            search = {m: float(rng.normal(0.5, 0.05)) for m in rq2lcb.METRICS}
            out.append({"seed": s, "n": 90, "search": search,
                        "matched": {m: search[m] - shift_matched + float(rng.normal(0, 0.01)) for m in rq2lcb.METRICS},
                        "plain": {m: search[m] - shift_plain + float(rng.normal(0, 0.01)) for m in rq2lcb.METRICS}})
        return {"runs": out, "skipped": []}
    return {"methods": {m: {"runs": None, "value": rq2lcb.task_values(block(), 5), "missing": None}
                        for m in rq2lcb.METHODS}}


def test_task_value_missing_with_fewer_than_five_scored_runs():
    rng = np.random.default_rng(18)
    task = fake_task(rng, 0.0, 0.0, runs=4)
    assert all(v["value"] is None for v in task["methods"].values())
    block = {"runs": [{"search": {m: 1.0 for m in rq2lcb.METRICS}, "matched": {m: 0.25 for m in rq2lcb.METRICS},
                       "plain": {m: 0.5 for m in rq2lcb.METRICS}}] * 5}
    v = rq2lcb.task_values(block, 5)
    assert v["search"]["tau_true"] == 1.0 and v["diff"]["matched"]["tau_true"] == 0.75
    assert v["diff"]["plain"]["tau_true"] == 0.5


def test_summary_family_readings_and_refusals():
    rng = np.random.default_rng(19)
    # Search-like below plain by 0.1 everywhere (plain drop) and equal to matched (non-inferior).
    per_task = {f"t{i}": fake_task(rng, 0.0, -0.1) for i in range(30)}
    per_task["t_refused"] = {"refused": "12 eligible ids, fewer than the registered 1000"}
    per_task["t_missing"] = fake_task(rng, 0.0, -0.1, runs=3)
    s = rq2lcb.summarise(per_task, CFG)
    assert set(s["tests"]) == {"T1", "T2", "T3", "T4"}
    assert s["tests"]["T1"]["method"] == "regularized_evolution" and s["tests"]["T4"]["comparison"] == "plain"
    assert s["tests"]["T3"]["n_tasks"] == 30  # the refused and the missing tasks are not in the test
    assert s["tests"]["T3"]["reject"] and s["tests"]["T3"]["direction"] < 0
    assert s["non_inferiority"]["regularized_evolution"]["shown"]
    assert s["non_inferiority"]["regularized_evolution"]["hl"]["level"] == 0.975
    r = s["readings"]["regularized_evolution"]
    assert r["plain_test"] == "T3" and r["matched_test"] == "T1"
    assert "plain_drop_with_matched_non_inferiority" in r["holding"]
    assert r["selected"] == "plain_drop_with_matched_non_inferiority"
    assert s["spread"]["regularized_evolution"]["narrower"]  # plain sets are wider on every task here
    assert s["readings"]["tpe"]["plain_test"] == "T4"
    p = {k: v["wilcoxon"]["p"] for k, v in s["tests"].items()}
    assert {k: v["p_holm"] for k, v in s["tests"].items()} == {k: v["p_holm"] for k, v in stats.holm(p, 0.05).items()}


def test_reading_rule_bullets():
    def t(reject, direction):
        return {"reject": reject, "direction": direction}
    desc = {m: {"tau_epoch_k": {"matched": {"hl95": {"n": 30, "high": -0.01}}}} for m in rq2lcb.METHODS}
    ni = {m: {"shown": False} for m in rq2lcb.METHODS}
    tests = {"T1": t(True, -1), "T2": t(False, 0), "T3": t(True, -1), "T4": t(False, 0)}
    r = rq2lcb.reading("regularized_evolution", tests, ni, desc)
    assert r["holding"] == ["matched_drop"] and r["epoch_k_matched_interval_below_zero"]
    r = rq2lcb.reading("tpe", tests, ni, desc)
    assert r["holding"] == ["no_plain_rejection"] and r["selected"] == "no_plain_rejection"
    tests = {"T1": t(False, 0), "T2": t(True, 1), "T3": t(True, -1), "T4": t(True, 1)}
    assert rq2lcb.reading("regularized_evolution", tests, ni, desc)["holding"] == ["plain_drop_unresolved"]
    r = rq2lcb.reading("tpe", tests, ni, desc)
    assert r["holding"] == ["rejection_search_higher_T4", "rejection_search_higher_T2"]
    assert r["selected"] == "rejection_search_higher_T2"  # the matched rejection comes first


@pytest.mark.parametrize("plain,matched,ni,holding,selected", [
    # the four combinations the code verifier found can hold together (R2), then the single-bullet cases
    ((True, -1), (True, -1), True, ["plain_drop_with_matched_non_inferiority", "matched_drop"], "matched_drop"),
    ((False, 0), (True, -1), False, ["matched_drop", "no_plain_rejection"], "matched_drop"),
    ((False, 0), (True, 1), False, ["no_plain_rejection", "rejection_search_higher_T1"], "rejection_search_higher_T1"),
    ((True, 1), (True, -1), False, ["matched_drop", "rejection_search_higher_T3"], "matched_drop"),
    ((True, -1), (False, 0), True, ["plain_drop_with_matched_non_inferiority"], "plain_drop_with_matched_non_inferiority"),
    ((True, -1), (False, 0), False, ["plain_drop_unresolved"], "plain_drop_unresolved"),
    ((True, 1), (False, 0), True, ["rejection_search_higher_T3"], "rejection_search_higher_T3"),
    ((False, 0), (False, 0), True, ["no_plain_rejection"], "no_plain_rejection"),
])
def test_reading_precedence_selects_one(plain, matched, ni, holding, selected):
    tests = {"T1": {"reject": matched[0], "direction": matched[1]}, "T3": {"reject": plain[0], "direction": plain[1]},
             "T2": {"reject": False, "direction": 0}, "T4": {"reject": False, "direction": 0}}
    desc = {m: {"tau_epoch_k": {"matched": {"hl95": {"n": 30, "high": 0.1}}}} for m in rq2lcb.METHODS}
    r = rq2lcb.reading("regularized_evolution", tests, {m: {"shown": ni} for m in rq2lcb.METHODS}, desc)
    assert r["holding"] == holding and r["selected"] == selected


def spread_tasks(ratios):
    return {f"t{i}": {"methods": {m: {"value": {"search": {"label_sd": x}, "comparison": {"plain": {"label_sd": 1.0}}}}
                                  for m in rq2lcb.METHODS}} for i, x in enumerate(ratios)}


def test_narrowness_word_is_decided_by_the_interval_not_the_median():
    # median ratio below 1, but the 95% interval of the log ratio straddles 0: not shown to be narrower
    ratios = [0.5, 0.7, 0.9, 0.95, 0.97, 1.3, 1.6, 2.0, 0.92]
    mixed = rq2lcb.spread_reading(spread_tasks(ratios), "tpe")
    assert mixed["median_label_sd_ratio"] < 1 and not mixed["narrower"]
    hl = stats.hodges_lehmann(np.log(ratios), 0.95)
    assert mixed["log_ratio_hl95"] == hl and mixed["ratio_interval"] == [math.exp(hl["low"]), math.exp(hl["high"])]
    narrow = rq2lcb.spread_reading(spread_tasks([0.6, 0.7, 0.8, 0.75, 0.9, 0.85, 0.65, 0.7, 0.8, 0.95]), "tpe")
    assert narrow["narrower"] and narrow["ratio_interval"][1] < 1
    assert not rq2lcb.spread_reading(spread_tasks([]), "tpe")["narrower"]


def test_narrowness_word_has_three_values():
    # A41 note 1, D2: below 0 narrower than; above 0 wider than; otherwise not shown to be narrower than
    narrow = rq2lcb.spread_reading(spread_tasks([0.6, 0.7, 0.8, 0.75, 0.9, 0.85, 0.65, 0.7, 0.8, 0.95]), "tpe")
    wide = rq2lcb.spread_reading(spread_tasks([1.6, 1.7, 1.2, 1.25, 1.1, 1.15, 1.65, 1.3, 1.2, 1.05]), "tpe")
    mixed = rq2lcb.spread_reading(spread_tasks([0.5, 0.7, 0.9, 0.95, 0.97, 1.3, 1.6, 2.0, 0.92]), "tpe")
    empty = rq2lcb.spread_reading(spread_tasks([]), "tpe")
    assert narrow["word"] == "narrower than" and narrow["log_ratio_hl95"]["high"] < 0
    assert wide["word"] == "wider than" and wide["log_ratio_hl95"]["low"] > 0 and not wide["narrower"]
    assert mixed["word"] == "not shown to be narrower than" and empty["word"] == "not shown to be narrower than"
    assert "uncorrected" in narrow["rule"]
    skipped = rq2lcb.spread_reading(spread_tasks([0.8, float("nan"), 0.0, 0.9]), "tpe")
    assert skipped["n_tasks"] == 2  # a non-finite or non-positive SD is left out and counted


# A41 note 1, D1 and D2: the registered sentence texts, copied from the note, filled by the report.
NOTE_TEMPLATES = {
    "matched_drop_within_margin": ("on these tasks the referee ranks search-chosen configs worse than random configs of "
                                   "the same label range; the drop lies within E5's margin 0.05 (non-inferiority shown, "
                                   "Hodges-Lehmann [d], 97.5% interval [lo, hi])"),
    "higher": ("the referee's tau on search-chosen sets was higher than on [quality-matched | plain] random sets "
               "(Hodges-Lehmann [d], 95% interval [lo, hi], Holm-adjusted [h])"),
    "range_restriction": ("consistent with range restriction on these tasks: search-chosen sets were narrower than plain "
                          "random sets (median label-SD ratio [r], 95% interval of the ratio [lo, hi]), and against "
                          "random sets of the same label range the referee's tau was non-inferior at E5's margin 0.05 "
                          "(Hodges-Lehmann [d], 97.5% interval [lo, hi])"),
    "not_narrower": ("a drop on search-chosen sets; against random sets of the same label range the referee's tau was "
                     "non-inferior at E5's margin 0.05 (Hodges-Lehmann [d], 97.5% interval [lo, hi]); search-chosen "
                     "sets were [wider than | not shown to be narrower than] plain random sets (median label-SD ratio "
                     "[r], 95% interval of the ratio [lo, hi]), so a narrower label SD is not shown to explain the drop"),
    "may_write_2": ("Search-chosen sets ([RE | TPE]) were [narrower than | wider than | not shown to be narrower than] "
                    "plain random sets: median ratio of label SD [r] across tasks (95% interval of the ratio [lo, hi])."),
}
PLACEHOLDERS = {"[d]": r"[+-]\d\.\d{3}", "[r]": r"\d\.\d{3}", "[h]": r"\S+?", "[lo, hi]": r"\[[+-]?\d\.\d{3}, [+-]?\d\.\d{3}\]",
                "[quality-matched | plain]": "(quality-matched|plain)", "[RE | TPE]": "(RE|TPE)",
                "[wider than | not shown to be narrower than]": "(wider than|not shown to be narrower than)",
                "[narrower than | wider than | not shown to be narrower than]":
                    "(narrower than|wider than|not shown to be narrower than)"}


def template_regex(template: str) -> str:
    out, i = "", 0
    while i < len(template):
        for key, pattern in sorted(PLACEHOLDERS.items(), key=lambda kv: -len(kv[0])):
            if template.startswith(key, i):
                out, i = out + pattern, i + len(key)
                break
        else:
            out, i = out + re.escape(template[i]), i + 1
    return out


def summary_with(method="regularized_evolution", selected=None, ni=None, word=None, epoch_k_below=False):
    s = synthetic_summary()
    r = s["readings"][method]
    if selected:
        r["selected"] = selected
    r["epoch_k_matched_interval_below_zero"] = epoch_k_below
    if ni is not None:
        s["non_inferiority"][method]["shown"] = ni
    if word is not None:
        s["spread"][method]["word"] = word
        s["spread"][method]["narrower"] = word == "narrower than"
    return s


def reading_text(s, name="RE"):
    line = next(x for x in report.rq2lcb_sentences(s) if x.startswith(f"Reading for {name} "))
    return line.split("): ", 1)[1].split(". " + report.RQ2LCB_END)[0]


def test_matched_drop_with_non_inferiority_carries_the_margin_clause_then_epoch_k():
    text = reading_text(summary_with(selected="matched_drop", ni=True, epoch_k_below=True))
    clause, epoch_k = text.split("; epoch-k ranking", 1)
    assert re.fullmatch(template_regex(NOTE_TEMPLATES["matched_drop_within_margin"]), clause)
    assert epoch_k == " shows the same on these sets, so the drop is not specific to the learned referee"
    plain = reading_text(summary_with(selected="matched_drop", ni=False))
    assert plain == "on these tasks the referee ranks search-chosen configs worse than random configs of the same label range"


@pytest.mark.parametrize("selected,kind", [("rejection_search_higher_T1", "quality-matched"),
                                           ("rejection_search_higher_T3", "plain")])
def test_search_higher_sentence_is_the_fixed_text(selected, kind):
    text = reading_text(summary_with(selected=selected))
    m = re.fullmatch(template_regex(NOTE_TEMPLATES["higher"]), text)
    assert m and m.group(1) == kind


@pytest.mark.parametrize("word,form", [("narrower than", "range_restriction"), ("wider than", "not_narrower"),
                                       ("not shown to be narrower than", "not_narrower")])
def test_plain_drop_with_non_inferiority_has_two_forms(word, form):
    s = summary_with(selected="plain_drop_with_matched_non_inferiority", ni=True, word=word)
    text = reading_text(s)
    m = re.fullmatch(template_regex(NOTE_TEMPLATES[form]), text)
    assert m, text
    if form == "not_narrower":
        assert m.group(1) == word
    # "Consistent with range restriction" only when the word is "narrower than" (A41 note 1, May not write)
    re_lines = [x for x in report.rq2lcb_sentences(s) if "by RE at" in x or "(RE)" in x or x.startswith("Reading for RE ")]
    assert len(re_lines) == 4
    assert ("consistent with range restriction" in "\n".join(re_lines).lower()) == (word == "narrower than")
    second = next(x for x in report.rq2lcb_sentences(s) if x.startswith("Search-chosen sets (RE)"))
    m2 = re.fullmatch(template_regex(NOTE_TEMPLATES["may_write_2"]), second.split(" " + report.RQ2LCB_END)[0])
    assert m2 and m2.group(2) == word


def test_min_scored_runs_is_its_own_key(tmp_path, monkeypatch):
    assert CFG["refusals"]["min_scored_runs"] == 5 and CFG["search"]["min_set_size"] == 5
    monkeypatch.setattr(rq2lcb, "run_search", lambda method, space, values, budget, seed: list(space.ids[seed * 7: seed * 7 + 30]))
    cfg = build_files(tmp_path, {"taskA": 520})
    cfg["eligibility"]["min_eligible_ids"] = 500
    cfg["comparison_sets"]["n_matched"] = cfg["comparison_sets"]["n_plain"] = 2
    cfg["refusals"]["min_scored_runs"] = 11  # ten scored runs per method: both values missing; set minimum unchanged
    rq2lcb_align.run(cfg, tmp_path / "alignment.json", HASH)
    rq2lcb_convert.run(cfg, tmp_path / "alignment.json", HASH)
    record = rq2lcb.analyse_task("taskA", str(Path(cfg["inputs"]["derived_root"]) / "taskA.npz"), BRANCH_ALIGNED, cfg)
    for method in rq2lcb.METHODS:
        block = record["methods"][method]
        assert len(block["runs"]) == 10 and block["value"] is None
        assert block["missing"] == "10 scored runs, fewer than 11"


def test_refused_task_with_fewer_than_1000_eligible_ids(tmp_path):
    cfg = build_files(tmp_path, {"taskA": 120})
    rq2lcb_align.run(cfg, tmp_path / "alignment.json", HASH)
    rq2lcb_convert.run(cfg, tmp_path / "alignment.json", HASH)
    record = rq2lcb.analyse_task("taskA", str(Path(cfg["inputs"]["derived_root"]) / "taskA.npz"), BRANCH_ALIGNED, cfg)
    assert record["refused"] == "120 eligible ids, fewer than the registered 1000"
    assert "methods" not in record


def test_check_derived_stops_on_a_changed_file(tmp_path):
    cfg = build_files(tmp_path, {"taskA": 30})
    rq2lcb_align.run(cfg, tmp_path / "alignment.json", HASH)
    rq2lcb_convert.run(cfg, tmp_path / "alignment.json", HASH)
    inputs = {w: {"sha256": cfg["inputs"][w]["sha256"]} for w in ("lw", "three_seed")}
    rq2lcb.check_derived(cfg, inputs, tmp_path / "alignment.json", ["taskA"])
    path = Path(cfg["inputs"]["derived_root"]) / "taskA.npz"
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["val_ce"][0, 0] += 1
    np.savez(path, **arrays)
    with pytest.raises(StopRun, match="fails its SHA-256 check"):
        rq2lcb.check_derived(cfg, inputs, tmp_path / "alignment.json", ["taskA"])


def test_end_to_end_small_task(tmp_path):
    cfg = build_files(tmp_path, {"taskA": 560})
    cfg["eligibility"]["min_eligible_ids"] = 500
    cfg["search"]["budget_lookups"] = 30
    cfg["search"]["search_seeds"] = [0, 1, 2, 3, 4]
    cfg["comparison_sets"]["n_matched"] = cfg["comparison_sets"]["n_plain"] = 3
    rq2lcb_align.run(cfg, tmp_path / "alignment.json", HASH)
    rq2lcb_convert.run(cfg, tmp_path / "alignment.json", HASH)
    path = str(Path(cfg["inputs"]["derived_root"]) / "taskA.npz")
    record = rq2lcb.analyse_task("taskA", path, BRANCH_ALIGNED, cfg)
    assert record["n_eligible"] == 560 and record["k"] in (1, 2, 3) and record["n_pool"] == 260
    for method in rq2lcb.METHODS:
        runs = record["methods"][method]["runs"]
        assert [r["seed"] for r in runs] == [0, 1, 2, 3, 4]
        assert all(r["looked_up"] == 30 and "set_ids" not in r for r in runs)
    # Committed outputs hold per-set metrics only (A41; verifier R5): each set is its ids' SHA-256, recomputed here.
    from leaguetst.lcbench.search import method_for
    from leaguetst.lcbench.table import space_for
    data = load_task(Path(path), "taskA")
    elig = eligible(data, label(data, BRANCH_ALIGNED))
    train = set(referee.draw(elig, 150, 150, 300)[1])
    space = space_for(data, elig, cfg)
    values = {int(c): float(data.final[i]) for i, c in enumerate(data.ids)}
    for method in rq2lcb.METHODS:
        for r in record["methods"][method]["runs"]:
            looked = run_search(method_for(method, cfg), space, values, 30, r["seed"])
            proposed = sorted(set(looked) - train)
            assert r["set_ids_sha256"] == rq2lcb.draws_digest([proposed]) and r["n"] == len(proposed)
    again = rq2lcb.analyse_task("taskA", path, BRANCH_ALIGNED, cfg)
    again.pop("seconds"), record.pop("seconds")
    assert json.dumps(again, sort_keys=True) == json.dumps(record, sort_keys=True)  # deterministic
    s = rq2lcb.summarise({"taskA": record}, cfg)
    assert s["tests"]["T1"]["n_tasks"] == 1
    assert "test" not in json.dumps(record).lower().replace("tests", "")


def test_main_writes_both_files_once_with_refusals_and_any_worker_count(tmp_path, monkeypatch):
    cfg = build_files(tmp_path, {"taskA": 520, "taskB": 100, "taskC": 510})
    cfg["eligibility"]["min_eligible_ids"] = 500
    cfg["search"]["budget_lookups"] = 20
    cfg["search"]["search_seeds"] = [0, 1, 2, 3, 4]
    cfg["comparison_sets"]["n_matched"] = cfg["comparison_sets"]["n_plain"] = 2
    rq2lcb_align.run(cfg, tmp_path / "alignment.json", HASH)
    rq2lcb_convert.run(cfg, tmp_path / "alignment.json", HASH)
    monkeypatch.setattr(rq2lcb, "load_config", lambda: cfg)
    monkeypatch.setattr(rq2lcb, "checked_git_hash", lambda root, paths: HASH)
    exposure = tmp_path / "exposure.json"
    exposure.write_text(json.dumps({"prior_exposure": "not_seen", "source": "fixture"}))
    monkeypatch.setattr(rq2lcb, "EXPOSURE_PATH", exposure)
    outputs = {}
    for workers in (1, 2):
        out = tmp_path / f"out{workers}"
        cfg["outputs"].update(alignment=str(tmp_path / "alignment.json"), per_task=str(out / "per_task.json"),
                              summary=str(out / "summary.json"))
        argv = ["--workers", str(workers), "--status", str(tmp_path / "status.txt")]
        assert rq2lcb.main(argv) == 0
        assert "done" in (tmp_path / "status.txt").read_text()
        with pytest.raises(StopRun, match="runs once"):
            rq2lcb.main(argv)
        per_task = json.loads((out / "per_task.json").read_text())
        for record in per_task["tasks"].values():
            record.pop("seconds", None)
        outputs[workers] = (per_task, json.loads((out / "summary.json").read_text()))
    assert json.dumps(outputs[1], sort_keys=True) == json.dumps(outputs[2], sort_keys=True)
    per_task, summary = outputs[1]
    assert summary["refusals"] == {"taskB": "100 eligible ids, fewer than the registered 500"}
    assert summary["n_scored"] == 2 and summary["k"]["taskB"] is None and summary["git_hash"] == HASH
    assert summary["alignment"]["branch"] == BRANCH_ALIGNED and summary["prior_exposure"] == "not_seen"
    assert summary["prior_exposure_record"]["source"] == "fixture"
    assert set(summary["versions"]) == {"python", "numpy", "scipy", "scikit-learn", "optuna"}
    assert "set_ids" not in json.dumps(per_task).replace("set_ids_sha256", "")
    # At 20 lookups some runs keep fewer than five configs outside the 300 training configs: those runs are skipped
    # and a method with fewer than five scored runs has no task value, counted in missing_method_values.
    for name, test in summary["tests"].items():
        assert test["n_tasks"] == summary["n_tasks_with_value"][test["method"]]
    assert summary["tests"]["T1"]["n_tasks"] == 2
    for key, why in summary["missing_method_values"].items():
        task, method = key.split("/")
        assert per_task["tasks"][task]["methods"][method]["value"] is None and why.endswith("fewer than 5")
        assert len(per_task["tasks"][task]["methods"][method]["runs"]) < 5
    assert summary["derived"]["files"]["taskA"] == sha256_file(Path(cfg["inputs"]["derived_root"]) / "taskA.npz")
    assert set(per_task["tasks"]) == {"taskA", "taskB", "taskC"}
    verify = tmp_path / "verify" / "RQ2LCB"
    verify.mkdir(parents=True)
    (verify / "rq2lcb_verified").write_text("PASS\n")
    (verify / "critic_accept").write_text("ACCEPT\n")
    lines = report.rq2lcb_section(tmp_path / "out1" / "summary.json", tmp_path / "verify")
    assert "refused: taskB: 100 eligible ids" in "\n".join(lines)
    assert sum(x.endswith(report.RQ2LCB_END) for x in lines) >= 8


# The report section: gated on the verifier's and the critic's markers.

def synthetic_summary(prior="not_seen"):
    rng = np.random.default_rng(20)
    per_task = {f"t{i}": fake_task(rng, 0.0, -0.1) for i in range(30)}
    s = rq2lcb.summarise(per_task, CFG)
    s.update({"git_hash": HASH, "n_tasks": 31, "n_scored": 30, "refusals": {"t30": "12 eligible ids, fewer than the "
              "registered 1000"}, "missing_method_values": {}, "k": {f"t{i}": 1 + i % 3 for i in range(30)},
              "lw_3seed_coincidence_share": {f"t{i}": 0.0 for i in range(30)}, "prior_exposure": prior,
              "alignment": {"branch": BRANCH_ALIGNED}})
    return json.loads(json.dumps(s))


def test_report_section_withholds_sentences_until_both_markers(tmp_path):
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(synthetic_summary()))
    verify = tmp_path / "verify"
    text = "\n".join(report.rq2lcb_section(path, verify))
    assert "## RQ2 mechanism check on LCBench (not RQ2's answer)" in text
    assert "results/verify/RQ2LCB/critic_accept" in text and "pending verifier re-score" in text
    assert "On LCBench's" not in text and "Reading for" not in text
    (verify / "RQ2LCB").mkdir(parents=True)
    (verify / "RQ2LCB" / "rq2lcb_verified").write_text("PASS\n")
    assert "On LCBench's" not in "\n".join(report.rq2lcb_section(path, verify))
    (verify / "RQ23").mkdir()
    (verify / "RQ23" / "critic_accept").write_text("ACCEPT\n")  # another study's marker releases nothing here
    assert "On LCBench's" not in "\n".join(report.rq2lcb_section(path, verify))
    (verify / "RQ2LCB" / "critic_accept").write_text("ACCEPT\n")
    lines = report.rq2lcb_section(path, verify)
    released = [x for x in lines if x.startswith(("On LCBench's", "Search-chosen", "On ", "Reading for"))
                and x.endswith(report.RQ2LCB_END)]
    assert any(x.startswith("On LCBench's 30 tasks") for x in released)
    assert any("consistent with range restriction" in x for x in released)
    assert all("registered after" not in x for x in released)
    assert "significant" not in "\n".join(lines).lower()


def test_report_sentences_words_and_prior_exposure(tmp_path):
    s = synthetic_summary(prior="seen")
    sentences = report.rq2lcb_sentences(s)
    assert all(x.endswith("registered after LCBench summary values were seen. " + report.RQ2LCB_END) for x in sentences)
    first = sentences[0]
    assert "was not shown to differ from that on quality-matched random sets" in first
    assert "and lower than that on plain random sets" in first
    assert "non-inferiority at E5's margin 0.05 shown, 97.5% lower end" in first


# The critic's C1 to C4 for the report section (RQ2-LCB report section, REVISE, 10 Dec 2026).

def caption(s, tmp_path) -> str:
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(s))
    return report.rq2lcb_section(path, tmp_path / "verify")[3]


def test_c1_holding_readings_and_the_unlisted_combination(tmp_path):
    s = synthetic_summary()
    for method, test in (("regularized_evolution", "T1"), ("tpe", "T2")):
        s["readings"][method].update({"matched_test": test, "selected": f"rejection_search_higher_{test}",
                                      "holding": ["plain_drop_with_matched_non_inferiority",
                                                  f"rejection_search_higher_{test}"]})
    text = caption(s, tmp_path)
    assert ('Readings whose conditions held (summary.json "holding"): RE: plain drop with matched non-inferiority, '
            "rejection of T1 with the search-like value higher; TPE: plain drop with matched non-inferiority, "
            "rejection of T2 with the search-like value higher. The precedence selected RE: rejection of T1 with the "
            "search-like value higher; TPE: rejection of T2 with the search-like value higher. "
            + report.RQ2LCB_UNLISTED_NOTE) in text
    for method in ("regularized_evolution", "tpe"):  # one bullet each: no disclosure
        s["readings"][method].update({"holding": ["matched_drop"], "selected": "matched_drop"})
    text = caption(s, tmp_path)
    assert "RE: matched drop; TPE: matched drop. The precedence selected RE: matched drop; TPE: matched drop." in text
    assert report.RQ2LCB_UNLISTED_NOTE not in text
    # a plain drop with a plain-test "higher" rejection is not the unlisted combination
    s["readings"]["tpe"].update({"holding": ["plain_drop_unresolved", "rejection_search_higher_T4"]})
    assert report.RQ2LCB_UNLISTED_NOTE not in caption(s, tmp_path)


@pytest.mark.parametrize("sds,clause", [
    ((0.001, 0.002), "so the matched sets were slightly narrower than the search-chosen sets, which by itself favours "
                     "a higher tau on the search-chosen sets;"),
    ((-0.001, -0.002), "so the matched sets were slightly wider than the search-chosen sets, which by itself favours "
                       "a lower tau on the search-chosen sets;"),
    ((0.001, -0.002), None)])
def test_c2_matching_clause(tmp_path, sds, clause):
    s = synthetic_summary()
    for method, low in zip(("regularized_evolution", "tpe"), sds):
        hl = {"estimate": low * 2, "low": low, "high": low * 3} if low > 0 else {"estimate": low * 2, "low": low * 3,
                                                                                  "high": low}
        s["descriptive"][method]["label_sd"]["matched"]["hl95"] = hl
    text = caption(s, tmp_path)
    assert "Matching is not exact (descriptive, no test): search-chosen minus matched sets, label SD RE " in text
    assert "over pairs at least s_t apart, search-chosen minus matched tau was RE " in text
    if clause:
        assert clause in text
    else:
        assert "slightly narrower" not in text and "slightly wider" not in text


def test_c3_narrowness_caption_names_the_log_ratio(tmp_path):
    text = caption(synthetic_summary(), tmp_path)
    assert ("'narrower than' when the 95% Hodges-Lehmann interval of the per-task log label-SD ratio (search-like over "
            "plain) lies below 0, 'wider than' when it lies above 0") in text
    assert "the sentence prints that interval exponentiated, as a ratio, beside the median ratio over tasks" in text
    assert "label-SD ratio lies below 1" not in text


def test_c4_non_aligned_label_text_reads_shares_from_a_matching_alignment_file(tmp_path):
    align = tmp_path / "alignment.json"
    align.write_text(json.dumps({"tasks": {"a": {"equal_share": 0.0015}, "b": {"equal_share": 0.0123}}}))
    s = synthetic_summary()
    s["alignment"] = {"branch": BRANCH_NOT_ALIGNED, "path": str(align), "sha256": sha256_file(align)}
    text = caption(s, tmp_path)
    assert ("lw's epoch-50 validation cross-entropy (alignment.json: lw and 3seed config blocks agree on 0.15% to 1.23% "
            "of ids per task, below the registered 99%, so the 3seed file holds other configurations), so tau_true "
            "equals tau_final and the label shares the referee's run") in text
    assert ("(reported; selects nothing); in this branch an id names different configurations in the two files, so the "
            "share says nothing about run independence.") in text
    s["alignment"]["sha256"] = "f" * 64  # a file that does not match summary.json prints no share
    text = caption(s, tmp_path)
    assert "0.15%" not in text and "not every task reached the registered 99% agreement" in text
    s["alignment"] = {"branch": BRANCH_ALIGNED}
    text = caption(s, tmp_path)
    assert "say nothing about run independence" not in text and "agree on at least 99% of ids" in text


def test_report_section_absent_without_summary(tmp_path):
    assert report.rq2lcb_section(tmp_path / "none.json", tmp_path) == []


def test_sentences_released_default_marker_unchanged(tmp_path):
    marker = tmp_path / "m"
    marker.write_text("x")
    (tmp_path / "RQ23").mkdir()
    (tmp_path / "RQ23" / "critic_accept").write_text("x")
    assert report.sentences_released(tmp_path, marker)
    assert not report.sentences_released(tmp_path, marker, report.RQ2LCB_CRITIC)


# Fixes after the code verifier (results/verify/RQ2LCB/code_verify.md): R6 clean commit, R7 stops before any search,
# R8 prior exposure from the committed record.

def test_dirty_hash_stops_every_script_before_reading(tmp_path, monkeypatch):
    cfg = build_files(tmp_path, {"taskA": 30})
    dirty = HASH + "-dirty"
    with pytest.raises(StopRun, match="uncommitted changes"):
        rq2lcb_align.run(cfg, tmp_path / "alignment.json", dirty)
    assert not (tmp_path / "alignment.json").exists()
    rq2lcb_align.run(cfg, tmp_path / "alignment.json", HASH)
    with pytest.raises(StopRun, match="uncommitted changes"):
        rq2lcb_convert.run(cfg, tmp_path / "alignment.json", dirty)
    assert not Path(cfg["inputs"]["derived_root"]).exists()
    rq2lcb_convert.run(cfg, tmp_path / "alignment.json", HASH)
    monkeypatch.setattr(rq2lcb, "load_config", lambda: cfg)
    monkeypatch.setattr(rq2lcb, "checked_git_hash", lambda root, paths: dirty)
    monkeypatch.setattr(rq2lcb, "check_inputs", lambda c: pytest.fail("an input was opened before the hash check"))
    cfg["outputs"].update(alignment=str(tmp_path / "alignment.json"), per_task=str(tmp_path / "o" / "per_task.json"),
                          summary=str(tmp_path / "o" / "summary.json"))
    with pytest.raises(StopRun, match="uncommitted changes"):
        rq2lcb.main([])
    assert not (tmp_path / "o").exists()


def preflight_fixture(tmp_path, **kwargs):
    cfg = build_files(tmp_path, {"taskA": 520}, **kwargs)
    cfg["eligibility"]["min_eligible_ids"] = 500
    rq2lcb_align.run(cfg, tmp_path / "alignment.json", HASH)
    rq2lcb_convert.run(cfg, tmp_path / "alignment.json", HASH)
    return cfg, str(Path(cfg["inputs"]["derived_root"]) / "taskA.npz")


def test_non_positive_epoch_50_value_stops_before_the_referee_and_any_search(tmp_path, monkeypatch):
    cfg, path = preflight_fixture(tmp_path, zero_final={"taskA": 3})
    monkeypatch.setattr(rq2lcb, "run_search", lambda *a: pytest.fail("a search ran"))
    monkeypatch.setattr(rq2lcb.referee_mod, "build", lambda *a: pytest.fail("the referee was fitted"))
    with pytest.raises(StopRun, match="taskA: 3 eligible ids have a non-positive epoch-50"):
        rq2lcb.analyse_task("taskA", path, BRANCH_NOT_ALIGNED, cfg)


def test_preflight_checks_epochs_1_to_3_and_the_cube():
    from leaguetst.lcbench.table import preflight
    n = 5
    hp = np.column_stack([np.arange(1, n + 1)] * 7).astype(float)
    val = np.ones((n, 50))
    data = TaskData("t", np.arange(n), hp, val, val.copy(), np.ones(n), np.arange(n), np.ones((n, 3)),
                    np.ones(n, dtype=bool))
    preflight(data, data.ids, CFG)  # all positive and varying: passes
    data.val[2, 2] = 0.0  # epoch 3, inside the k grid
    with pytest.raises(StopRun, match="and 1 a non-positive one at epochs 1 to 3"):
        preflight(data, data.ids, CFG)
    data.val[2, 2], data.val[2, 3] = 1.0, -1.0  # epoch 4 is outside the k grid and is no log input
    preflight(data, data.ids, CFG)
    data.hp[:, 4] = 0.5  # constant momentum
    with pytest.raises(StopRun, match="t: constant cube coordinate"):
        preflight(data, data.ids, CFG)


def test_a_stop_in_a_worker_ends_the_run_with_its_reason_and_writes_nothing(tmp_path, monkeypatch):
    cfg, _ = preflight_fixture(tmp_path, zero_final={"taskA": 2})
    monkeypatch.setattr(rq2lcb, "load_config", lambda: cfg)
    monkeypatch.setattr(rq2lcb, "checked_git_hash", lambda root, paths: HASH)
    cfg["outputs"].update(alignment=str(tmp_path / "alignment.json"), per_task=str(tmp_path / "o" / "per_task.json"),
                          summary=str(tmp_path / "o" / "summary.json"))
    for workers in ("1", "2"):
        with pytest.raises(StopRun) as stop:
            rq2lcb.main(["--workers", workers])
        assert stop.value.reason.startswith("taskA: 2 eligible ids have a non-positive epoch-50")
        assert not (tmp_path / "o").exists()


def test_prior_exposure_comes_from_the_committed_record(tmp_path):
    path = ROOT / "configs" / "rq2lcb_exposure.json"
    assert json.loads(path.read_text()) == {"prior_exposure": "seen", "source": "docs/ISSUES.md 2026-12-08 entry"}
    record = rq2lcb.read_exposure(path)
    assert record["prior_exposure"] == "seen" and record["sha256"] == sha256_file(path)
    assert "configs/rq2lcb_exposure.json" in rq2lcb.DIRTY_PATHS
    with pytest.raises(StopRun, match="missing"):
        rq2lcb.read_exposure(tmp_path / "none.json")
    for bad in ({"prior_exposure": "maybe", "source": "x"}, {"prior_exposure": "seen", "source": " "}, {}):
        (tmp_path / "bad.json").write_text(json.dumps(bad))
        with pytest.raises(StopRun, match="must hold"):
            rq2lcb.read_exposure(tmp_path / "bad.json")
    with pytest.raises(SystemExit):
        rq2lcb.main(["--prior-exposure", "not_seen"])  # the flag is gone: argparse refuses it


def test_stop_survives_pickling():
    import pickle
    stop = pickle.loads(pickle.dumps(StopRun("taskA: reason")))
    assert isinstance(stop, StopRun) and stop.reason == "taskA: reason"
    assert str(stop) == "STOP (nothing written): taskA: reason"
