"""The held-out guard: names, provenance, metric, raw-series content and value fingerprints (verifier check 3)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from rl4_fixtures import (HELD_SPACE, anonymised_copy, fixture_allowlist, fixture_guard, fixture_provenance, fresh_copy,
                          heldout_like, make_table, mapped, surrogate)

from leaguetst.rl4 import guard as G
from leaguetst.rl4 import tables as T
from leaguetst.rl4.anonymize import relabel

REPO = Path(__file__).resolve().parents[1]

HELD_NAMES = ["ETTh1", "etth1_T96", "ETTh1T336", "ETT-h1", "ett_small_h1", "ETT_h1", "ETTm1", "ettm1-15min",
              "ETT-small/ETTh1.csv", "transformer_oil_temperature", "ILI", "ILI_T24", "ILINet", "ilinet_weekly", "FluView",
              "fluview", "FluNet", "flu", "influenza", "national_illness", "nationalillness", "national-illness",
              "ILITOTAL", "weighted_ili", "% WEIGHTED ILI", "covid", "covid_deaths", "COVID-19", "sars_cov_2",
              "respiratory_surveillance", "ILIT24", "pneumonia", "NREVSS"]
LEGIT_NAMES = ["electricity", "traffic", "weather", "exchange_rate", "solar_AL", "PEMS03", "nn5_daily", "tycho_measles",
               "fred_md", "beijing_air", "jena_roof", "lcbench_adult", "Fashion-MNIST", "hpob_5970_31", "pd1_task_7",
               "patch_len", "stride", "dropout", "instance_norm", "half", "full", "synthetic", "mobility", "utility"]


@pytest.fixture(scope="module")
def held():
    return heldout_like()


@pytest.fixture(scope="module")
def guard(held):
    return fixture_guard([G.build_fingerprint("ETTh1_T336", held)])


@pytest.mark.parametrize("name", HELD_NAMES)
def test_every_held_out_name_is_refused(name):
    assert G.name_hit(name)[0] == "held_out"


@pytest.mark.parametrize("name", LEGIT_NAMES)
def test_external_names_pass(name):
    assert G.name_hit(name) is None


def test_ett_sister_series_need_a_dated_allowance():
    table = surrogate(3)
    named = T.Table(table_id="ettm2_t96", dataset="ETTh2", space=table.space, obs=table.obs, provenance=table.provenance,
                    full_run_epochs=table.full_run_epochs, latent=table.latent)
    assert "sister series" in fixture_guard().reason(named)
    assert fixture_guard(allow_datasets=["ETTh2"]).name_reason(named) is None


def test_names_hidden_in_description_params_and_values_are_refused():
    base = surrogate(4)
    described = T.Table(table_id="x", dataset="synthetic", space=base.space, obs=base.obs, provenance=base.provenance,
                        full_run_epochs=30, latent=base.latent, description="weekly fluview counts")
    assert "flu" in fixture_guard().name_reason(described).lower()
    with_params = T.Table(table_id="x", dataset="synthetic", space=base.space, obs=base.obs, provenance=base.provenance,
                          full_run_epochs=30, latent=base.latent, params={"origin": {"file": "ETT-small/ETTh1.csv"}})
    assert fixture_guard().name_reason(with_params)


def _attacks(t: T.Table, rng: np.random.Generator) -> dict[str, T.Table]:
    three = [c for c in t.space.ids if len(t.values(c)) == 3] or list(t.space.ids)
    out = {
        "exact, renamed": fresh_copy(t),
        "relabelled": fresh_copy(relabel(t, 3, ("n_heads", "dropout", "instance_norm") if "n_heads" in t.space.fields
                                         else ("dropout", "instance_norm", "stride"))),
        "300-config subsample": fresh_copy(T.subsample(t, 1, 300)),
        "x 1.0001": mapped(t, lambda v: v * 1.0001),
        "x 2": mapped(t, lambda v: v * 2),
        "+ 1e-6": mapped(t, lambda v: v + 1e-6),
        "relative noise 1e-6": mapped(t, lambda v: v * (1 + 1e-6 * rng.standard_normal(len(v)))),
        "rounded to 6 digits": mapped(t, lambda v: np.array([float(f"{x:.6g}") for x in v])),
        "float32 round trip": mapped(t, lambda v: v.astype(np.float32).astype(np.float64)),
        "log": mapped(t, np.log),
        "maximise flip": mapped(t, lambda v: 10.0 - v + 1e-6),
        "seeds sorted": mapped(t, np.sort),
        "seed means": fresh_copy(t, {c: [float(np.mean(t.values(c)))] for c in t.space.ids}),
        "one seed dropped": fresh_copy(t, {c: list(t.values(c)[:2]) if len(t.values(c)) == 3 else list(t.values(c))
                                          for c in t.space.ids}),
        "one seed dropped, log": fresh_copy(t, {c: list(np.log(t.values(c)[:2])) for c in t.space.ids}),
        "random seed dropped, x3": fresh_copy(t, {c: list(3 * np.delete(np.array(t.values(c)), rng.integers(len(t.values(c)))))
                                                 if len(t.values(c)) > 1 else [3 * t.values(c)[0]] for c in t.space.ids}),
        "truncated to 100": fresh_copy(t, space=t.space.subset(three[:100])),
        "truncated to 100, x2": mapped(fresh_copy(t, space=t.space.subset(three[:100])), lambda v: 2 * v),
    }
    for order in ("keep", "reverse", "shuffle"):
        out[f"anonymised {order}"] = anonymised_copy(t, order)
        out[f"anonymised {order}, log"] = mapped(anonymised_copy(t, order), np.log)
        out[f"anonymised {order}, flip"] = mapped(anonymised_copy(t, order), lambda v: 10.0 - v + 1e-6)
    return out


def test_every_disguise_of_a_held_out_table_is_refused(held):
    fps = [G.build_fingerprint("ETTh1_T336", held)]
    attacks = _attacks(held, np.random.default_rng(0))
    passed = [name for name, table in attacks.items() if G.value_reason(table, fps) is None]
    assert not passed


def test_single_seed_held_out_table_disguises_are_refused():
    held = heldout_like(seed=11, seeds=1)
    fps = [G.build_fingerprint("one_seed", held)]
    rng = np.random.default_rng(1)
    for name, table in _attacks(held, rng).items():
        if "seed dropped" in name or "truncated" in name:
            continue
        assert G.value_reason(table, fps) is not None, name


def test_external_style_tables_pass(held):
    guard = fixture_guard([G.build_fingerprint("ETTh1_T336", held)])
    legit = [T.surrogate_table(HELD_SPACE, 500 + s, f"sur{s}", T.SurrogatePrior(curves=False)) for s in range(8)]
    legit.append(anonymised_copy(legit[0], "shuffle"))
    legit.append(heldout_like(seed=99))
    legit[-1] = fresh_copy(legit[-1], table_id="weather_t96", dataset="weather")
    for table in legit:
        assert G.value_reason(table, guard.fingerprints) is None, table.table_id
    rng = np.random.default_rng(2)
    records = [{"lr": float(rng.uniform(1e-4, 1e-1)), "depth": int(rng.integers(1, 9)), "act": str(rng.choice(["relu", "tanh"])),
                "acc": float(rng.uniform(0.6, 0.95))} for _ in range(400)]
    table = T.from_records(records, ("lr", "depth", "act"), "acc", table_id="lcbench_x", dataset="lcbench_x",
                           source="lcbench.json", source_sha256="a" * 64, metric="val_accuracy",
                           metric_split="validation", minimise=False)
    assert G.value_reason(table, guard.fingerprints) is None


def test_converter_input_is_fingerprinted_before_binning_and_flip(held):
    fps = [G.build_fingerprint("ETTh1_T336", held)]
    records = [{**held.space.choices[c], "score": v, "seed": i} for c in held.space.ids for i, v in enumerate(held.values(c))]
    table = T.from_records(records, ("patch_len", "d_model", "dropout"), "score", table_id="pd1_task", dataset="pd1",
                           source="pd1.jsonl", source_sha256="b" * 64, metric="val_error", metric_split="validation",
                           minimise=False, bins=2, seed_key="seed")
    assert table.pre_transform is not None
    assert G.value_reason(table, fps) is not None


def test_guard_refuses_to_run_without_fingerprints():
    with pytest.raises(G.HeldOutTableError):
        G.HeldOutGuard([], fixture_allowlist())


def test_committed_fingerprints_load_with_their_pinned_digest(tmp_path):
    fps = G.load_fingerprints()
    assert [f.name for f in fps] == list(G.HELD_OUT)
    assert all(f.n_configs == 2368 for f in fps)
    tampered = tmp_path / "fp.json"
    data = bytearray(G.FINGERPRINT_FILE.read_bytes())
    data[100] = ord("0") if data[100] != ord("0") else ord("1")
    tampered.write_bytes(bytes(data))
    with pytest.raises(G.HeldOutTableError):
        G.load_fingerprints(tampered)
    assert G.HeldOutGuard.default(G.ProvenanceAllowlist()).fingerprints


@pytest.mark.skipif(not (REPO / "results" / "ledger.jsonl").exists(), reason="needs the committed ledger")
def test_real_held_out_tables_rebuild_the_committed_file_and_their_disguises_are_refused():
    """Built through runner.table_rows (E1 rows, train and validation fields only)."""
    tables = G.heldout_tables()
    fps = [G.build_fingerprint(n, t) for n, t in tables.items()]
    text = G.fingerprints_json(fps)
    assert hashlib.sha256(text.encode()).hexdigest() == G.FINGERPRINT_SHA256
    committed = G.load_fingerprints()
    rng = np.random.default_rng(3)
    for name, t in tables.items():
        attacks = _attacks(t, rng) if name == "ILI_T24" else {
            k: v for k, v in _attacks(t, rng).items() if "seed dropped, log" not in k and "random seed" not in k}
        for label, table in attacks.items():
            assert G.value_reason(table, committed) is not None, (name, label)
    for s in range(3):
        legit = T.surrogate_table(T.patchtst_space(), 900 + s, f"real-style-{s}", T.SurrogatePrior(curves=False))
        assert G.value_reason(legit, committed) is None


def test_provenance_allowlist():
    sha = "c" * 64
    records = [{"x": i % 4, "y": i % 3, "score": float(i % 7) + 0.5} for i in range(60)]
    table = T.from_records(records, ("x", "y"), "score", table_id="hpob_1", dataset="hpob_1", source="hpob.json",
                           source_sha256=sha, metric="val_error", metric_split="validation")
    assert "not a registered file" in G.ProvenanceAllowlist().reason(table)
    assert G.ProvenanceAllowlist(sources=frozenset({sha})).reason(table) is None
    unknown = make_table(T.Space.product({"a": [0, 1]}), {'[0]': [1.0], '[1]': [2.0]},
                         provenance=fixture_provenance(builder="handmade"))
    assert "not registered" in fixture_allowlist().reason(unknown)
    target = make_table(T.Space.product({"a": [0, 1]}), {'[0]': [1.0], '[1]': [2.0]}, provenance=fixture_provenance(tier="target"))
    assert "deployment target" in fixture_allowlist().reason(target)
    assert G.ProvenanceAllowlist().reason(surrogate(5)) is None
    assert G.ProvenanceAllowlist().reason(T.subsample(relabel(surrogate(5), 1), 2, 40)) is None


def test_tier_c_tables_need_a_passed_series_check():
    rows = [{"config_id": f"c{i}", "seed": 1, "val_curve": [1.0, 0.9], "train_curve": [1.0, 0.8], "best_val_mse": 0.9 + i / 100,
             "epochs_run": 2, "model_config": {"patch_len": 16, "stride": 8 if i % 2 else 16, "n_layers": i % 4 + 1, "n_heads": 4,
                                               "d_model": 16 if i < 4 else 32, "ff_ratio": 2, "dropout": 0.1,
                                               "instance_norm": True}}
            for i in range(8)]
    sha = "d" * 64
    plain = T.from_patchtst_records(rows, table_id="weather_t96", dataset="weather", source="w.json", source_sha256=sha)
    allow = G.ProvenanceAllowlist(sources=frozenset({sha}))
    assert "raw-series" in allow.reason(plain)
    verdict = G.SeriesVerdict("weather:OT", True, 0.6, "", G.WindowCorrelationCheck.name, 0.98)
    checked = T.from_patchtst_records(rows, table_id="weather_t96", dataset="weather", source="w.json", source_sha256=sha,
                                      series_check=verdict.record())
    assert allow.reason(checked) is None
    assert checked.space.choices["c1"]["stride"] == "half" and checked.space.choices["c0"]["stride"] == "full"


def test_manifest_sources(tmp_path):
    path = tmp_path / "MANIFEST.json"
    path.write_text(json.dumps({"datasets": [{"name": "weather", "files": [{"path": "a.csv", "sha256": "e" * 64}]}],
                                "note": {"sha256": "f" * 64, "other": "0" * 64}}))
    assert G.ProvenanceAllowlist.from_manifest(path).sources == frozenset({"e" * 64, "f" * 64})


def test_test_metric_tables_are_refused_unless_flagged():
    sha = "1" * 64
    records = [{"x": i % 4, "score": float(i) + 0.5} for i in range(20)]
    for split in ("test", "unstated"):
        table = T.from_records(records, ("x",), "score", table_id="nb201_x", dataset="nb201", source="nb.json",
                               source_sha256=sha, metric="test_accuracy", metric_split=split)
        guard = G.HeldOutGuard(G.load_fingerprints(), G.ProvenanceAllowlist(sources=frozenset({sha})))
        assert split in guard.reason(table) or "test metric" in guard.reason(table)
        flagged = G.HeldOutGuard(G.load_fingerprints(), G.ProvenanceAllowlist(sources=frozenset({sha})),
                                 allow_test_metric=True, allow_unstated_metric=True)
        assert flagged.reason(table) is None
    with pytest.raises(ValueError):
        T.Provenance(tier="A", builder="converter.from_records", source="x", source_sha256="", metric="m", metric_split="val")


def test_check_raises_on_the_first_refused_table_and_returns_ids(guard):
    good = [surrogate(20), surrogate(21)]
    assert guard.check(good) == ["sur20", "sur21"]
    with pytest.raises(G.HeldOutTableError, match="refused"):
        guard.check(good + [fresh_copy(heldout_like())])


# Raw-series content check.

def _ar(rng: np.random.Generator, n: int, phi: float = 0.97) -> np.ndarray:
    x = np.zeros(n)
    e = rng.normal(size=n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


@pytest.fixture(scope="module")
def series():
    rng = np.random.default_rng(5)
    etth1 = {c: _ar(rng, 3000) + 3 * np.sin(np.arange(3000) * 2 * np.pi / 24 + i) for i, c in enumerate(["HUFL", "OT"])}
    ili = {c: _ar(rng, 400, 0.9) + 5 * np.sin(np.arange(400) * 2 * np.pi / 52 + i) for i, c in enumerate(["ILITOTAL", "OT"])}
    check = G.WindowCorrelationCheck.from_channels(etth1, ili, scale=0.5)
    return etth1, ili, check


def test_disguised_series_are_refused(series):
    etth1, ili, check = series
    rng = np.random.default_rng(6)
    v, w = etth1["OT"], ili["OT"]
    disguised = {
        "renamed": (v, 60), "rescaled": (3.7 * v + 12, 60), "negated": (-v, 60), "reversed": (v[::-1].copy(), 60),
        "truncated": (v[-1500:], 60), "every 2nd hour": (v[::2], 60), "noised 10%": (v + 0.1 * v.std() * rng.normal(size=len(v)), 60),
        "15-minute interpolated": (np.interp(np.arange(len(v) * 4) / 4, np.arange(len(v)), v), 15),
        "ILI rescaled": (0.3 * w - 5, 10080), "ILI every 2nd week": (w[::2], 10080), "ILI reversed": (w[::-1].copy(), 10080),
        "ILI daily forward-filled": (np.repeat(w, 7), 1440),
    }
    for name, (values, step) in disguised.items():
        verdict = check(name, values, step)
        assert not verdict.passed, (name, verdict)


def test_independent_series_pass(series):
    _, _, check = series
    rng = np.random.default_rng(7)
    for i in range(5):
        verdict = check(f"external{i}", _ar(rng, 2500) + rng.normal(size=2500), 60)
        assert verdict.passed and verdict.max_r < 0.98


def test_series_check_loads_trainval_and_guard_hook(trainval_dir, series):
    check = G.WindowCorrelationCheck.from_trainval(trainval_dir)
    assert set(check.queries) >= {"ETTh1_hourly", "ILI_weekly"}
    guard = fixture_guard(series_check=series[2])
    assert not guard.check_series("national_illness:OT", np.arange(100.0), 10080).passed
    assert not guard.check_series("x", series[0]["OT"], 60).passed
    with pytest.raises(G.HeldOutTableError):
        fixture_guard().check_series("weather", np.arange(10.0), 60)



def test_a_training_process_never_opens_the_fingerprints(tmp_path):
    """The training import graph and make_core, run in a fresh interpreter under an audit hook that records every open
    of heldout_fingerprints.json: none."""
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    code = (
        "import sys\n"
        "hits = []\n"
        "sys.addaudithook(lambda e, a: hits.append(a) if e == 'open' and 'heldout_fingerprints' in str(a[0]) else None)\n"
        "import numpy as np\n"
        "from leaguetst.rl4.core import make_core\n"
        "import leaguetst.rl4.llm.trainer, leaguetst.rl4.llm.stack, leaguetst.rl4.objective\n"
        "core = make_core('MAIN_V4_LEAGUE', validation=1, space={'a': [0, 1, 2], 'b': [0, 1]})\n"
        "core.training_tables(4, 0, np.random.default_rng(0))\n"
        "print('HITS', len(hits))\n")
    out = subprocess.run([sys.executable, "-c", code], cwd=repo, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "HITS 0" in out.stdout


def test_bundle_guard_accepts_generators_and_recorded_tables_only(tmp_path):
    full = fixture_guard()
    pool = [fresh_copy(surrogate(41), table_id="hpob_41_1"), fresh_copy(surrogate(42), table_id="hpob_42_1")]
    record = G.write_bundle_manifest(pool, full, tmp_path / "bundle.json")
    assert {t["guard"] for t in record["tables"]} == {"passed"}
    guard = G.BundleGuard(fixture_allowlist(), [t["content_digest"] for t in record["tables"]])
    guard.check(pool + [surrogate(43), relabel(surrogate(42), 3)])
    stranger = fresh_copy(surrogate(44), table_id="hpob_1_2")
    with pytest.raises(G.HeldOutTableError, match="bundle"):
        guard.check([stranger])
    with pytest.raises(G.HeldOutTableError):
        guard.check([fresh_copy(surrogate(45), table_id="ETTh1_T336")])



def test_rq3x_rows_and_paths_never_become_rl_tables(tmp_path):
    from leaguetst.external.rq3x_guard import RQ3XFirewall

    row = {"config_id": "c1", "seed": 2022, "best_val_mse": 0.4, "epochs_run": 10,
           "model_config": {f: v for f, v in zip(HELD_SPACE.fields, (8, "full", 1, 16, 0.0, False))}}
    with pytest.raises(RQ3XFirewall):
        T.from_patchtst_records([dict(row, item="RQ3X_S296")], table_id="x", dataset="d", source="s.json",
                                source_sha256="")
    with pytest.raises(RQ3XFirewall):
        T.from_patchtst_records([row], table_id="x", dataset="d", source="results/rq3x/scores.json", source_sha256="")
    table = surrogate(46)
    moved = T.Table(table_id="t", dataset="synthetic", space=table.space, obs=table.obs,
                    provenance=fixture_provenance(source="results/rq3x/x.json"), full_run_epochs=30)
    assert "A40 R8" in fixture_allowlist().reason(moved)


def _pool_tables():
    """A Tier A table (a registered converter's source) and a Tier C table (PatchTST records, a passed series check)."""
    base = surrogate(51)
    tier_a = make_table(base.space, {c: list(base.values(c)) for c in base.space.ids}, table_id="hpob_x_1",
                        dataset="hpob_x", provenance=T.Provenance(tier="A", builder="converter.from_records",
                                                                  source="hpob.json", source_sha256="a" * 64,
                                                                  metric="validation error", metric_split="validation"))
    other = surrogate(52)
    tier_c = make_table(other.space, {c: list(other.values(c)) for c in other.space.ids}, table_id="xt_tab_1",
                        dataset="pems08", provenance=T.Provenance(
                            tier="C", builder="records.patchtst", source="xt.jsonl", source_sha256="c" * 64,
                            metric="best_val_mse", metric_split="validation",
                            series_check={"passed": True, "checker": G.WindowCorrelationCheck.name, "threshold": 0.98}))
    return tier_a, tier_c


def test_bundle_guard_accepts_every_registered_copy_of_a_recorded_pool_table(tmp_path):
    from leaguetst.rl4.core import Core, TableSampler
    from leaguetst.rl4.objective import MAIN_V4

    allow = fixture_allowlist(sources=frozenset({"a" * 64, "c" * 64}))
    pool = list(_pool_tables())
    full = G.HeldOutGuard([G.build_fingerprint("ETTh1_T336", heldout_like())], allow)
    record = G.write_bundle_manifest(pool, full, tmp_path / "bundle.json")
    guard = G.BundleGuard(allow, [t["content_digest"] for t in record["tables"]])
    sampler = TableSampler([pool[0].space], pool=pool, mixture={"pool": 0.25, "relabelled": 0.25, "shuffled": 0.25,
                                                                 "subsample": 0.25})
    core = Core(sampler, [surrogate(53)], guard, MAIN_V4)
    tables = core.training_tables(48, 0, np.random.default_rng(0))
    builders = {t.provenance.builder for t in tables}
    assert {"generator.relabel", "generator.partial_shuffle", "generator.subsample", "generator.antithetic"} <= builders
    assert all(t.provenance.root_digest in {p.content_digest() for p in pool} for t in tables
               if t.provenance.builder != t.provenance.root_builder)
    draws = core.update_stats()["draws"]
    assert len(draws) == 48 and all(d["root_digest"] for d in draws if d["transforms"])
    stranger = relabel(fresh_copy(surrogate(54), table_id="hpob_y_2"), 4)
    with pytest.raises(G.HeldOutTableError, match="derives from"):
        guard.check([stranger])


def test_bundle_guard_refuses_copies_and_generator_tables_it_did_not_make(tmp_path):
    """Round-3 verifier's counter-case and its relatives: provenance alone never admits a table that arrives from the
    bundle or a file (A42.7). Only copies this process derives from a recorded table, and surrogates it builds from
    their seeds (with their copies), pass without their own digest in the record."""
    import pickle
    from dataclasses import replace

    recorded = fresh_copy(surrogate(44), table_id="hpob_1_2")
    other = fresh_copy(surrogate(55), table_id="hpob_9_9")
    G.write_bundle_manifest([recorded], fixture_guard(), tmp_path / "bundle.json")
    guard = G.BundleGuard(fixture_allowlist(), [recorded.content_digest()])
    copy = relabel(recorded, 3)
    assert guard.reason(copy) is None
    assert guard.reason(T.antithetic_twin(copy, copy.space.fields[0])) is None
    assert "derives from a table not in" in guard.reason(relabel(other, 3))
    forged = T.Table(table_id="x", dataset="openml_9", space=other.space, obs=other.obs, full_run_epochs=30,
                     provenance=replace(other.provenance, builder="generator.relabel",
                                        root_digest=recorded.content_digest(), transforms=("generator.relabel",)))
    assert "this process derived" in guard.reason(forged)
    empty = T.Table(table_id="y", dataset="openml_9", space=other.space, obs=other.obs, full_run_epochs=30,
                    provenance=replace(other.provenance, builder="generator.relabel",
                                       root_digest=recorded.content_digest(), transforms=()))
    assert guard.reason(empty)
    assert "not in the training bundle" in G.BundleGuard(fixture_allowlist()).reason(recorded)
    assert G.BundleGuard(fixture_allowlist()).reason(relabel(surrogate(3), 2)) is None
    # a copy of the forged table counts the forged table as its root: its own digest, not the claimed one
    assert "derives from a table not in" in guard.reason(relabel(forged, 2))
    # a copy read back from a file, and a copy changed after it was derived, are refused
    assert "this process derived" in guard.reason(pickle.loads(pickle.dumps(copy)))
    changed = relabel(recorded, 4)
    changed.obs = dict(other.obs)
    assert "this process derived" in guard.reason(changed)
    # a surrogate's provenance on a table this process did not build from the seed, and copies of it
    fake = surrogate(56)
    posing = T.Table(table_id="sur56", dataset="synthetic", space=other.space, obs=other.obs, full_run_epochs=30,
                     provenance=fake.provenance, params=dict(fake.params), latent=fake.latent)
    assert "built it from its seed" in guard.reason(posing)
    assert "built it from its seed" in guard.reason(relabel(posing, 2))
    assert "built it from its seed" in guard.reason(pickle.loads(pickle.dumps(fake)))
    assert guard.reason(fake) is None and guard.reason(T.subsample(relabel(fake, 2), 1, 20)) is None


def _v_tier_a():
    """A V Tier A table: HPO-B meta-validation through the registered converter (gates only)."""
    base = surrogate(57)
    return make_table(base.space, {c: list(base.values(c)) for c in base.space.ids}, table_id="hpob_v_1",
                      dataset="hpob_v", provenance=T.Provenance(tier="A", builder="converter.from_records",
                                                                source="hpob_meta_validation.json",
                                                                source_sha256="a" * 64, metric="validation error",
                                                                metric_split="validation"))


@pytest.fixture
def committed_fingerprints(monkeypatch):
    """The bundle builder's committed fingerprints, stood in for by a synthetic held-out table's (the builder still
    goes through HeldOutGuard.default and records the committed file's sha256)."""
    monkeypatch.setattr(G, "load_fingerprints", lambda *a, **k: [G.build_fingerprint("ETTh1_T336", heldout_like())])


def _bundle(folder, tables, allow):
    G.build_bundle_record(tables, folder / "bundle", allow)
    G.write_bundle_files_manifest(folder / "bundle", folder / "training_bundle_manifest.json")
    return folder / "bundle", folder / "training_bundle_manifest.json"


def test_cg29_the_guard_record_must_match_the_committed_manifest_and_fingerprints(tmp_path, committed_fingerprints):
    """A42.23 CG29: a record with one digest added, a record written under fixture fingerprints and a missing record
    are each refused; a pool table and a V Tier A table are admitted only with their digests in the record."""
    allow = fixture_allowlist(sources=frozenset({"a" * 64, "c" * 64}))
    pool, v_table = _pool_tables()[0], _v_tier_a()
    bundle, manifest = _bundle(tmp_path / "one", [pool, v_table], allow)
    record = json.loads((bundle / G.GUARD_RECORD).read_text())
    assert record["fingerprints_sha256"] == G.FINGERPRINT_SHA256
    guard = G.BundleGuard.from_bundle(bundle, allow, manifest)
    guard.check([pool, v_table])
    assert guard.record_sha256 == hashlib.sha256((bundle / G.GUARD_RECORD).read_bytes()).hexdigest()
    only_pool = G.BundleGuard.from_bundle(*_bundle(tmp_path / "two", [pool], allow)[:1], allow,
                                          tmp_path / "two" / "training_bundle_manifest.json")
    only_pool.check([pool])
    with pytest.raises(G.HeldOutTableError, match="not in the training bundle's guard record"):
        only_pool.check([v_table])
    stranger = fresh_copy(surrogate(58), table_id="hpob_9_1")
    added = dict(record, tables=record["tables"] + [{"table_id": "hpob_9_1", "content_digest": stranger.content_digest(),
                                                     "guard": "passed"}])
    (bundle / G.GUARD_RECORD).write_text(json.dumps(added, indent=1, sort_keys=True) + "\n")
    with pytest.raises(G.HeldOutTableError, match="differs from its sha256"):
        G.BundleGuard.from_bundle(bundle, allow, manifest)
    fixture_folder = tmp_path / "fixture" / "bundle"
    fixture_folder.mkdir(parents=True)
    G.write_bundle_manifest([pool], G.HeldOutGuard([G.build_fingerprint("ETTh1_T336", heldout_like(seed=9))], allow),
                            fixture_folder / G.GUARD_RECORD)
    G.write_bundle_files_manifest(fixture_folder, tmp_path / "fixture" / "manifest.json")
    with pytest.raises(G.HeldOutTableError, match="other fingerprints"):
        G.BundleGuard.from_bundle(fixture_folder, allow, tmp_path / "fixture" / "manifest.json")
    (bundle / G.GUARD_RECORD).unlink()
    with pytest.raises(G.HeldOutTableError, match="has no guard_record.json"):
        G.BundleGuard.from_bundle(bundle, allow, manifest)
    with pytest.raises(G.HeldOutTableError, match="no committed training-bundle manifest"):
        G.BundleGuard.from_bundle(bundle, allow, tmp_path / "missing.json")
    with pytest.raises(G.HeldOutTableError, match="file tables only"):
        G.build_bundle_record([surrogate(59)], tmp_path / "three", allow)
    with pytest.raises(G.HeldOutTableError, match="file tables only"):
        G.build_bundle_record([relabel(pool, 2)], tmp_path / "three", allow)


def test_make_core_reads_the_bundle_and_passes_hpob_s_unstated_metric_flag_only(tmp_path, committed_fingerprints):
    """CG15's note: HPO-B v3's unstated-metric allowance reaches the venue guard through the bundle's external
    MANIFEST; another source with an unstated split is still refused, and no blanket flag is set."""
    from leaguetst.rl4.core import make_core

    external = {"datasets": [
        {"name": "HPO-B v3", "folder": "hpob", "files": {"meta_train.json": {"sha256": "b" * 64}},
         "split_file": {"name": "splits.json", "sha256": "d" * 64}},
        {"name": "FCNet", "folder": "fcnet", "files": {"fcnet.h5": {"sha256": "e" * 64}}},
        {"name": "HPOBench", "folder": "hpobench", "files": {"x.json": {"sha256": "f" * 64}}}]}
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / G.EXTERNAL_MANIFEST).write_text(json.dumps(external))
    allow = G.ProvenanceAllowlist.from_manifest(bundle / G.EXTERNAL_MANIFEST)
    assert allow.unstated_sources == {"b" * 64, "d" * 64} and {"e" * 64, "f" * 64} <= allow.sources

    def unstated(sha, table_id, seed):
        base = surrogate(seed)
        return make_table(base.space, {c: list(base.values(c)) for c in base.space.ids}, table_id=table_id,
                          dataset=table_id, provenance=T.Provenance(tier="A", builder="converter.from_records",
                                                                    source=f"{table_id}.json", source_sha256=sha,
                                                                    metric="accuracy", metric_split="unstated"))

    hpob, fcnet = unstated("b" * 64, "hpob_5970_1", 60), unstated("e" * 64, "fcnet_naval", 61)
    with pytest.raises(G.HeldOutTableError, match="unstated"):
        G.build_bundle_record([hpob, fcnet], bundle, allow)
    G.build_bundle_record([hpob], bundle, allow)
    G.write_bundle_files_manifest(bundle, tmp_path / "manifest.json")
    core = make_core("MAIN_V4", validation=1, space={"a": [0, 1, 2], "b": [0, 1]}, bundle=str(bundle),
                     bundle_manifest=str(tmp_path / "manifest.json"))
    assert core.guard.allowlist.unstated_sources == {"b" * 64, "d" * 64} and not core.guard.allow_unstated_metric
    core.guard.check([hpob])
    with pytest.raises(G.HeldOutTableError, match="unstated"):
        core.guard.check([fcnet])
    without = G.BundleGuard(G.ProvenanceAllowlist(sources=frozenset({"b" * 64})), [hpob.content_digest()])
    with pytest.raises(G.HeldOutTableError, match="unstated"):
        without.check([hpob])


def test_the_venue_allowlist_refuses_hpob_meta_test_and_its_archive(tmp_path):
    """Confirmation F3: a second line beside CG15's converter. In the external MANIFEST's layout (files keyed by name,
    the archive under source_archive), HPO-B's meta-test file and the archive that holds it are refused sources, even
    with an unstated-metric allowance and a digest in the guard record; meta-train and meta-validation are not."""
    manifest = {"lookup_benchmarks": [
        {"name": "HPO-B meta-dataset (v1/v2/v3)", "folder": "raw/lookup/hpob",
         "files": {"hpob-data/meta-train-dataset.json": {"bytes": 1, "sha256": "1" * 64},
                   "hpob-data/meta-validation-dataset.json": {"bytes": 1, "sha256": "2" * 64},
                   "hpob-data/meta-test-dataset.json": {"bytes": 1, "sha256": "3" * 64}},
         "source_archive": {"name": "hpob-data.zip", "sha256": "4" * 64, "status": "ok"}},
        {"name": "LCBench", "folder": "raw/lookup/lcbench", "files": {"data_2k_lw.json": {"sha256": "5" * 64}}}]}
    (tmp_path / "MANIFEST.json").write_text(json.dumps(manifest))
    allow = G.ProvenanceAllowlist.from_manifest(tmp_path / "MANIFEST.json")
    assert allow.refused_sources == {"3" * 64, "4" * 64}
    assert allow.unstated_sources == {"1" * 64, "2" * 64} and allow.sources == {"1" * 64, "2" * 64, "5" * 64}

    def tier_a(sha, table_id, seed):
        base = surrogate(seed)
        return make_table(base.space, {c: list(base.values(c)) for c in base.space.ids}, table_id=table_id,
                          dataset=table_id, provenance=T.Provenance(tier="A", builder="converter.from_records",
                                                                    source=f"{table_id}.json", source_sha256=sha,
                                                                    metric="accuracy", metric_split="unstated"))

    train, valid = tier_a("1" * 64, "hpob_train_1", 62), tier_a("2" * 64, "hpob_valid_1", 63)
    test, archived = tier_a("3" * 64, "hpob_task_9", 64), tier_a("4" * 64, "hpob_task_8", 65)
    guard = G.BundleGuard(allow, [t.content_digest() for t in (train, valid, test, archived)])
    guard.check([train, valid])
    for table in (test, archived, relabel(test, 2)):
        with pytest.raises(G.HeldOutTableError, match="meta-test"):
            guard.check([table])


def test_made_here_sees_a_latent_or_curve_change_after_the_table_was_made():
    """Confirmation F4: the registry's digest covers latent values and curves, not only values, seeds and epochs."""
    from dataclasses import replace

    guard = G.BundleGuard(fixture_allowlist())
    for change in ("latent", "val_curve", "train_curve"):
        copy = relabel(surrogate(66), 2)
        assert guard.reason(copy) is None and T.made_here(copy) is not None
        cid = copy.space.ids[0]
        if change == "latent":
            copy.latent = {**copy.latent, cid: copy.latent[cid] * 2}
        else:
            seed = sorted(copy.obs[cid])[0]
            old = copy.obs[cid][seed]
            copy.obs[cid] = {**copy.obs[cid], seed: replace(old, **{change: tuple(v + 1.0 for v in getattr(old, change))
                                                                     or (1.0,)})}
        assert T.made_here(copy) is None
        assert "built it from its seed" in guard.reason(copy)
