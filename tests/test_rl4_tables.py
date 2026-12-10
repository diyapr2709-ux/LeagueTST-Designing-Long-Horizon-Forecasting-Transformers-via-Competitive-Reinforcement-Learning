"""Tables of every tier, their provenance, and the derived-table generators."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest
from rl4_fixtures import SPACE4, make_table, surrogate

from leaguetst.rl4 import tables as T
from leaguetst.search.replay import MUTABLE_FIELDS

INTERFACES_SHA256 = "35c03cf7af2d31e46447977a51299cf194c500bd029287163f065fded74bdc7b"


def test_interfaces_file_is_the_shared_copy():
    path = Path(T.__file__).with_name("interfaces.py")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == INTERFACES_SHA256


def test_space_product_lookup_and_nearest():
    space = T.Space.product({"a": [0, 1], "b": ["x", "y", "z"]}, keep=lambda c: not (c["a"] == 1 and c["b"] == "z"))
    assert len(space) == 5
    assert space.to_id({"a": 1, "b": "y"}) == T.config_key({"a": 1, "b": "y"}, ("a", "b"))
    assert space.to_id({"a": 1, "b": "z"}) is None
    assert space.choices[space.nearest({"a": 1, "b": "z"})] in ({"a": 0, "b": "z"}, {"a": 1, "b": "x"}, {"a": 1, "b": "y"})
    assert space.index_tuple(space.to_id({"a": 1, "b": "y"})) == (1, 1)


def test_from_records_bins_flips_merges_and_keeps_its_input():
    records = [{"lr": lr, "act": act, "acc": acc, "seed": seed}
               for lr, act, acc, seed in [(0.1, "relu", 0.9, 0), (0.2, "relu", 0.8, 0), (0.3, "tanh", 0.7, 1),
                                          (0.4, "tanh", 0.6, 0), (0.5, "relu", 0.95, 1), (0.6, "tanh", 0.85, 0)]]
    table = T.from_records(records, ("lr", "act"), "acc", table_id="lc_1", dataset="lc", source="lc.json",
                           source_sha256="a" * 64, metric="val_accuracy", metric_split="validation", minimise=False, bins=2,
                           seed_key="seed")
    assert table.space.domains["lr"] == (0, 1)
    top = 0.95
    flipped = (top - 0.95) + 1e-6 * (top + 1)
    assert min(v for c in table.space.ids for v in table.values(c)) == pytest.approx(flipped)
    assert table.provenance.builder == "converter.from_records" and table.provenance.metric_split == "validation"
    raw = table.pre_transform
    assert raw is not None and len(raw.space) == 6
    assert sorted(v for c in raw.space.ids for v in raw.values(c)) == sorted(r["acc"] for r in records)
    assert not table.has_curves and table.params["records"] == 6 and table.params["cells"] == len(table.space)
    # A42.5: records in one cell are its draws (as seeds are), never averaged
    assert sum(len(table.obs[c]) for c in table.space.ids) == 6 and table.params["draws_max"] >= 2


def test_from_records_keeps_every_record_of_a_cell_as_a_draw_with_its_curve():
    records = [{"a": a, "value": 1.0 + 0.1 * i, "curve": [2.0 + i, 1.0 + 0.1 * i], "cost": 2}
               for i, a in enumerate([0, 0, 0, 1, 1, 2])]
    table = T.from_records(records, ("a",), "value", table_id="d", dataset="d", source="s", source_sha256="c" * 64,
                           metric="m", metric_split="validation", cost_key="cost", curve_key="curve")
    cell = table.space.to_id({"a": 0})
    assert [o.best for o in table.obs[cell].values()] == pytest.approx([1.0, 1.1, 1.2])
    assert [o.val_curve for o in table.obs[cell].values()] == [(2.0, 1.0), (3.0, 1.1), (4.0, 1.2)]
    assert table.has_curves and table.params["draws_max"] == 3 and table.params["cells"] == 3


def test_metric_split_is_labelled_and_test_metrics_refused():
    records = [{"x": i % 3, "err": 0.1 * i + 0.05} for i in range(9)]
    common = dict(table_id="t", dataset="d", source="s", source_sha256="b" * 64, metric="test_error")
    test = T.from_records(records, ("x",), "err", metric_split="test", **common)
    assert "test metric" in T.metric_reason(test)
    assert T.metric_reason(test, allow_test_metric=True) is None
    unstated = T.from_records(records, ("x",), "err", metric_split="unstated", **common)
    assert T.metric_reason(unstated) and T.metric_reason(unstated, allow_unstated_metric=True) is None


def test_surrogates_are_seeded_and_carry_curves():
    a, b = surrogate(3), surrogate(3)
    assert a.content_digest() == b.content_digest() and surrogate(4).content_digest() != a.content_digest()
    assert a.provenance.source == "seed:3" and a.provenance.metric_split == "synthetic" and a.has_curves
    for cid in a.space.ids[:20]:
        for o in a.obs[cid].values():
            assert min(o.val_curve) == pytest.approx(o.best) and len(o.val_curve) == o.epochs_run
    assert a.full_run_epochs == 30


def test_patchtst_space_and_records():
    space = T.patchtst_space()
    assert len(space) == 2368 and space.fields == MUTABLE_FIELDS
    assert set(space.domains["stride"]) == {"half", "full"}
    rows = [{"config_id": cid, "seed": s, "val_curve": [1.0, 0.5], "train_curve": [1.0, 0.7], "best_val_mse": 0.5 + s,
             "epochs_run": 2, "model_config": {**space.choices[cid], "stride": 8 if space.choices[cid]["stride"] == "half"
                                                and space.choices[cid]["patch_len"] == 16 else space.choices[cid]["stride"]}}
            for cid in space.ids[:5] for s in (0, 1)]
    table = T.from_patchtst_records(rows, table_id="weather_t96", dataset="weather", source="x", source_sha256="c" * 64)
    assert table.full_run_epochs == 30 and table.has_curves and table.provenance.builder == "records.patchtst"
    assert all(table.space.choices[c] == space.choices[c] for c in table.space.ids)
    with pytest.raises(ValueError):
        T.from_patchtst_records(rows, table_id="x", dataset="x", source="x", source_sha256="", tier="B")


def test_diverged_runs_rank_last_and_keep_their_charge():
    table = make_table(T.Space.product({"a": [0, 1, 2]}), {"[0]": [1.0], "[1]": [math.inf], "[2]": [2.0]},
                       epochs={"[1]": [7]})
    assert table.n_diverged == 1 and table.values("[1]") == (20.0,) and table.epochs("[1]") == (7,)


def test_seed_sds():
    rng = np.random.default_rng(0)
    values = {c: list(1.0 + 0.01 * rng.normal(size=3)) for c in SPACE4.ids}
    for c in SPACE4.ids[:10]:
        values[c] = [1.0, 1.5, 0.5]
    table = make_table(SPACE4, values)
    assert table.robust_seed_sd() < table.seed_sd()
    assert table.robust_seed_sd() == pytest.approx(0.01, rel=0.25)
    single = make_table(T.Space.product({"a": [0, 1]}), {"[0]": [1.0], "[1]": [2.0]})
    assert math.isnan(single.seed_sd()) and math.isnan(single.robust_seed_sd())


def test_derived_tables_keep_provenance_and_lineage():
    base = surrogate(5)
    twin = T.antithetic_twin(base, "a")
    assert twin.provenance.lineage == (base.table_id,) and twin.provenance.root_builder == "generator.surrogate"
    flip = T.reverse_field(base.space, "a")
    assert all(twin.latent[c] == base.latent[flip[c]] for c in base.space.ids)
    shuffled = T.partial_shuffle(twin, 1, 0.5)
    assert shuffled.provenance.lineage == (twin.table_id, base.table_id)
    assert sorted(shuffled.latent.values()) == sorted(base.latent.values())
    sub = T.subsample(base, 2, 40)
    assert len(sub.space) == 40 and sub.provenance.builder == "generator.subsample"
    assert T.reversible_fields(base.space) == list(base.space.fields)
