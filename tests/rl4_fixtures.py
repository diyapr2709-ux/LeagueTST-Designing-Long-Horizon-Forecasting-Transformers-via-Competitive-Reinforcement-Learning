"""Synthetic fixtures shared by the tests/test_rl4_*.py files (no real data)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from leaguetst.rl4 import guard as G
from leaguetst.rl4.anonymize import anonymised_view
from leaguetst.rl4.tables import Provenance, Space, SurrogatePrior, Table, config_key, seed_observations, surrogate_table

SPACE4 = Space.product({"a": [0, 1, 2, 3], "b": [0, 1, 2, 3], "c": [0, 1, 2, 3], "d": [0, 1, 2, 3]})
HELD_SPACE = Space.product({"patch_len": [8, 12, 16, 24], "stride": ["full", "half"], "n_layers": [1, 2, 3, 4],
                            "d_model": [16, 32, 64, 128], "dropout": [0.0, 0.1, 0.2], "instance_norm": [False, True]})
PRIOR = SurrogatePrior(seeds=(1, 3), epochs=(10, 30))


def fixture_provenance(tier: str = "fixture", builder: str = "fixture", metric_split: str = "validation",
                       source: str = "fixture", sha: str = "") -> Provenance:
    return Provenance(tier=tier, builder=builder, source=source, source_sha256=sha, metric="fixture metric",
                      metric_split=metric_split)


def make_table(space: Space, values: Mapping[str, Sequence[float]], table_id: str = "fx", dataset: str = "synthetic",
               epochs: Mapping[str, Sequence[int]] | None = None, provenance: Provenance | None = None,
               full_run_epochs: int = 30, **kwargs: Any) -> Table:
    obs = {c: seed_observations(values[c], (epochs or {}).get(c, [30] * len(values[c]))) for c in space.ids}
    return Table(table_id=table_id, dataset=dataset, space=space, obs=obs,
                 provenance=provenance or fixture_provenance(), full_run_epochs=full_run_epochs, **kwargs)


def surrogate(seed: int, space: Space = SPACE4, prior: SurrogatePrior = PRIOR, table_id: str | None = None) -> Table:
    return surrogate_table(space, seed, table_id or f"sur{seed}", prior)


def heldout_like(seed: int = 7, seeds: int = 3) -> Table:
    """A synthetic stand-in for a held-out table: field effects, interactions and seed noise on HELD_SPACE."""
    rng = np.random.default_rng(seed)
    space = HELD_SPACE
    effects = {f: rng.normal(0, 0.05, len(space.domains[f])) for f in space.fields}
    values = {}
    for i, cid in enumerate(space.ids):
        base = 0.4 + sum(effects[f][space.index[f][i]] for f in space.fields) + 0.03 * rng.normal()
        values[cid] = list(np.exp(np.log(max(base, 0.05)) + rng.normal(0, 0.02, seeds)))
    return make_table(space, values, table_id="ETTh1_T336", dataset="ETTh1", provenance=fixture_provenance(tier="target"))


def fresh_copy(table: Table, values: Mapping[str, Sequence[float]] | None = None, space: Space | None = None,
               table_id: str = "hpob_5970_31", dataset: str = "openml_31") -> Table:
    """A copy with no lineage and a harmless name, as a converter that lost provenance would make."""
    space = space or table.space
    vals = {c: list(values[c]) if values is not None else list(table.values(c)) for c in space.ids}
    return make_table(space, vals, table_id=table_id, dataset=dataset)


def mapped(table: Table, fn) -> Table:
    return fresh_copy(table, {c: list(fn(np.array(table.values(c)))) for c in table.space.ids})


def anonymised_copy(table: Table, order: str, seed: int = 1) -> Table:
    view = anonymised_view(table.space, order, seed)
    choices, values = {}, {}
    for c in table.space.ids:
        v = view.to_view(table.space.choices[c])
        key = config_key(v, view.names)
        choices[key], values[key] = v, list(table.values(c))
    return make_table(Space(view.names, choices), values, table_id="x_table")


def fixture_allowlist(**kwargs: Any) -> G.ProvenanceAllowlist:
    return G.ProvenanceAllowlist(builders=G.TRAINING_BUILDERS | {"fixture"}, **kwargs)


def fixture_guard(fingerprints: Sequence[G.TableFingerprint] | None = None, **kwargs: Any) -> G.HeldOutGuard:
    fps = fingerprints if fingerprints is not None else [G.build_fingerprint("ETTh1_T336", heldout_like())]
    return G.HeldOutGuard(fps, fixture_allowlist(), **kwargs)
