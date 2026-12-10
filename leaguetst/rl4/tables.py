"""One table type for every tier of RQ1's fourth attempt, with provenance.

* Tier A: public lookup benchmarks, through ``from_records`` (a registered converter).
* Tier B: procedural surrogates (``surrogate_table``) over the PatchTST feasible space (``patchtst_space``) or over
  the space of a Tier A table.
* Tier C: external PatchTST tables in the repo's record format (``from_patchtst_records``); the deployment targets
  are built by the same function with tier "target".

A table holds, per config and seed, a leaguetst.search.replay.Observation (validation curve, training curve, best
value, epochs run), so replay.Oracle charges it exactly as it charges the E1 tables. Every table carries a
Provenance: the builder that made it, its source file and that file's sha256, the metric and whether the metric is a
validation, cross-validation or test metric of its own benchmark. ``metric_reason`` refuses tables scored on a test
metric (or an unstated one) for training unless a flag allows it. Derived tables (relabelled, shuffled, subsampled,
antithetic) keep the root's provenance and add their parent to the lineage.

Every table this process builds from a seed (``surrogate_table``) or derives from another table (``Table.derived``,
``Table.restricted``) is registered in-process with its content digest and provenance (``made_here``). A table that
arrives in any other way (read from the training bundle or a file, unpickled, or constructed with copied provenance)
is not registered, so guard.BundleGuard never admits it on provenance alone (A42.7). A copy's root digest and
transforms are trusted only from a registered parent; any other parent counts as a root, by its own content digest.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import weakref
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from leaguetst.external.rq3x_guard import refuse_rq3x_path, refuse_rq3x_rows
from leaguetst.search.replay import FULL_RUN_EPOCHS, MUTABLE_FIELDS, Observation

PENALTY_FACTOR = 10.0
TIERS = ("A", "B", "C", "target", "fixture")
METRIC_SPLITS = ("validation", "cv", "test", "unstated", "synthetic")
ROOT_BUILDERS = ("converter.from_records", "converter.raw", "records.patchtst", "generator.surrogate", "fixture")
DERIVED_BUILDERS = ("generator.relabel", "generator.antithetic", "generator.partial_shuffle", "generator.subsample")


def _order(value: Any) -> tuple[str, Any]:
    return (type(value).__name__, value)


def config_key(choice: Mapping[str, Any], fields: Sequence[str]) -> str:
    """Canonical id of a choice: its values in field order as compact JSON."""
    return json.dumps([choice[f] for f in fields], separators=(",", ":"), default=str)


class Space:
    """A finite set of configs over named fields; config ids are any strings."""

    def __init__(self, fields: Sequence[str], choices: Mapping[str, Mapping[str, Any]]):
        self.fields = tuple(fields)
        self.choices = {cid: {f: choice[f] for f in self.fields} for cid, choice in choices.items()}
        self.ids = tuple(sorted(self.choices))
        if not self.ids:
            raise ValueError("a space needs at least one config")
        self.domains = {f: tuple(sorted({c[f] for c in self.choices.values()}, key=_order)) for f in self.fields}
        self._by_values = {tuple(c[f] for f in self.fields): cid for cid, c in self.choices.items()}
        if len(self._by_values) != len(self.ids):
            raise ValueError("two config ids hold the same choice")
        self.index = {f: np.array([self.domains[f].index(self.choices[c][f]) for c in self.ids]) for f in self.fields}
        self.position = {cid: i for i, cid in enumerate(self.ids)}

    @classmethod
    def product(cls, domains: Mapping[str, Sequence[Any]], keep: Callable[[dict[str, Any]], bool] | None = None) -> "Space":
        """Every combination of the domains, or those ``keep`` accepts."""
        fields = tuple(domains)
        choices = {}
        for values in itertools.product(*(domains[f] for f in fields)):
            choice = dict(zip(fields, values))
            if keep is None or keep(choice):
                choices[config_key(choice, fields)] = choice
        return cls(fields, choices)

    def __len__(self) -> int:
        return len(self.ids)

    def to_id(self, choice: Mapping[str, Any]) -> str | None:
        try:
            return self._by_values.get(tuple(choice[f] for f in self.fields))
        except (KeyError, TypeError):
            return None

    def index_tuple(self, cid: str) -> tuple[int, ...]:
        """The config as value indices in domain order, field by field."""
        return tuple(int(self.index[f][self.position[cid]]) for f in self.fields)

    def nearest(self, choice: Mapping[str, Any]) -> str:
        """The config differing from ``choice`` in the fewest fields (ties to the smallest id); repairs a registered
        first configuration that lies outside the space, as AB7 repaired its first point."""
        def distance(cid: str) -> tuple[int, str]:
            c = self.choices[cid]
            return (sum(c[f] != choice.get(f) for f in self.fields), cid)

        return min(self.ids, key=distance)

    def subset(self, ids: Iterable[str]) -> "Space":
        return Space(self.fields, {cid: self.choices[cid] for cid in ids})

    def neighbours(self, cid: str) -> list[str]:
        """Configs of the space that differ from ``cid`` in exactly one field."""
        base = self.choices[cid]
        out = []
        for f in self.fields:
            for value in self.domains[f]:
                if value != base[f]:
                    other = self.to_id({**base, f: value})
                    if other is not None:
                        out.append(other)
        return out


@dataclass(frozen=True)
class Provenance:
    """Where a table came from; the guard's allowlist reads it."""

    tier: str
    builder: str
    source: str
    """A file or benchmark task, or "seed:<n>" for a generator."""
    source_sha256: str
    metric: str
    metric_split: str
    """"validation", "cv", "test", "unstated" or "synthetic"."""
    lineage: tuple[str, ...] = ()
    """Ids of the tables this one derives from, nearest first."""
    root_builder: str = ""
    root_sha256: str = ""
    series_check: Mapping[str, Any] | None = None
    """Tier C: the raw-series content check of the dataset the table was trained on (guard.SeriesVerdict.record())."""
    root_digest: str = ""
    """For a derived table: the content digest of the root table it derives from (BundleGuard reads it)."""
    transforms: tuple[str, ...] = ()
    """For a derived table: the derived builders applied, root first."""

    def __post_init__(self) -> None:
        if self.tier not in TIERS:
            raise ValueError(f"unknown tier {self.tier!r}")
        if self.metric_split not in METRIC_SPLITS:
            raise ValueError(f"unknown metric split {self.metric_split!r}; label it as one of {METRIC_SPLITS}")
        if not self.root_builder:
            object.__setattr__(self, "root_builder", self.builder)
            object.__setattr__(self, "root_sha256", self.source_sha256)

    def derive(self, parent_id: str, builder: str, root_digest: str, transforms: tuple[str, ...] = ()) -> "Provenance":
        """A copy's provenance: ``root_digest`` and the parent's ``transforms`` come from Table._chain, never from
        this provenance's own fields, which a table read from a file could have set."""
        if builder not in DERIVED_BUILDERS:
            raise ValueError(f"unknown derived builder {builder!r}")
        return replace(self, builder=builder, lineage=(parent_id, *self.lineage), root_digest=root_digest,
                       transforms=(*transforms, builder))


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def seed_observations(values: Sequence[float], epochs: Sequence[int], curves: Sequence[Sequence[float]] | None = None,
                      seeds: Sequence[int] | None = None) -> dict[int, Observation]:
    """Per-seed observations of one config; without curves the validation curve is the best value alone."""
    seeds = list(range(len(values))) if seeds is None else list(seeds)
    if not (len(seeds) == len(values) == len(epochs)) or (curves is not None and len(curves) != len(values)):
        raise ValueError("one value, epoch count (and curve) per seed")
    out = {}
    for i, seed in enumerate(seeds):
        curve = tuple(float(v) for v in curves[i]) if curves is not None else (float(values[i]),)
        out[int(seed)] = Observation(curve, (), float(values[i]), max(1, int(epochs[i])))
    return out


@dataclass
class Table:
    """Per-config, per-seed observations of one setting, and their provenance.

    A non-finite best value or curve entry (a diverged run) becomes ten times the largest finite best value and
    keeps its charge, as in replay.Table. ``latent`` holds the noise-free value of a surrogate; otherwise the true
    value is the mean over seeds. ``noise_sd`` is the SD of the fixed offset replay.Oracle adds per config on a
    one-seed table. ``pre_transform`` is a converter's input before binning and the maximise flip, kept so the
    guard can fingerprint it.
    """

    table_id: str
    dataset: str
    space: Space
    obs: dict[str, dict[int, Observation]]
    provenance: Provenance
    full_run_epochs: int
    has_curves: bool = False
    latent: dict[str, float] | None = None
    noise_sd: float = 0.0
    description: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    pre_transform: "Table | None" = None
    n_diverged: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        if set(self.obs) != set(self.space.ids):
            raise ValueError(f"{self.table_id}: observations must cover exactly the space's configs")
        finite = [o.best for seeds in self.obs.values() for o in seeds.values() if math.isfinite(o.best)]
        if not finite:
            raise ValueError(f"{self.table_id}: no finite value")
        penalty = PENALTY_FACTOR * max(finite)
        cleaned = {}
        for cid in self.space.ids:
            if not self.obs[cid]:
                raise ValueError(f"{self.table_id}: config {cid} has no seed")
            seeds = {}
            for seed, o in sorted(self.obs[cid].items()):
                best = o.best
                if not math.isfinite(best):
                    best = penalty
                    self.n_diverged += 1
                curve = tuple(v if math.isfinite(v) else penalty for v in map(float, o.val_curve)) or (best,)
                train = tuple(v if math.isfinite(v) else penalty for v in map(float, o.train_curve))
                seeds[int(seed)] = Observation(curve, train, float(best), max(1, int(o.epochs_run)))
            cleaned[cid] = seeds
        self.obs = cleaned
        if self.latent is not None and set(self.latent) != set(self.space.ids):
            raise ValueError(f"{self.table_id}: latent values must cover the space")
        if self.full_run_epochs < 1:
            raise ValueError("full_run_epochs must be at least 1")
        self._true = np.array([self.true_value(c) for c in self.space.ids])
        self._sorted = np.sort(self._true)
        best = int(np.argmin(self._true))
        self.best_id = self.space.ids[best]
        self.best_true = float(self._true[best])

    def seeds(self, cid: str) -> tuple[int, ...]:
        return tuple(sorted(self.obs[cid]))

    def values(self, cid: str) -> tuple[float, ...]:
        """Best values per seed, in seed order."""
        return tuple(self.obs[cid][s].best for s in self.seeds(cid))

    def epochs(self, cid: str) -> tuple[int, ...]:
        return tuple(self.obs[cid][s].epochs_run for s in self.seeds(cid))

    def true_value(self, cid: str) -> float:
        if self.latent is not None:
            return float(self.latent[cid])
        return float(np.mean([o.best for o in self.obs[cid].values()]))

    def true_array(self) -> np.ndarray:
        """True values in the order of ``space.ids``."""
        return self._true

    def share_at_or_below(self, value: float) -> float:
        """Share of the table's configs whose true value is at most ``value``."""
        return float(np.searchsorted(self._sorted, value, side="right")) / len(self._sorted)

    def budget_epochs(self, full_runs: float) -> int:
        """Epoch budget of ``full_runs`` full-run equivalents."""
        return int(round(full_runs * self.full_run_epochs))

    def seed_sd(self) -> float:
        """Pooled within-config seed SD (replay.Table.seed_sd's rule), else the offset SD, else nan."""
        multi = [cid for cid in self.space.ids if len(self.obs[cid]) >= 2]
        if not multi:
            return float(self.noise_sd) if self.noise_sd > 0 else float("nan")
        exclude = None
        if len(multi) < len(self.space.ids) / 2:
            shared = set.intersection(*(set(self.obs[c]) for c in self.space.ids))
            exclude = min(shared) if shared else None
        variances = []
        for cid in multi:
            values = [o.best for s, o in self.obs[cid].items() if s != exclude]
            if len(values) >= 2:
                variances.append(np.var(values, ddof=1))
        return float(np.sqrt(np.mean(variances))) if variances else float("nan")

    def robust_seed_sd(self) -> float:
        """A robust seed SD beside the pooled one (ISSUES 24 Nov): 1.4826 times the median of |a - b| / sqrt(2)
        over every pair of seeds of every config, so one noisy family cannot inflate it; nan without pairs."""
        diffs = [abs(a - b) / math.sqrt(2.0) for cid in self.space.ids
                 for a, b in itertools.combinations(self.values(cid), 2)]
        return float(1.4826 * np.median(diffs)) if diffs else float("nan")

    def content_digest(self) -> str:
        """sha256 of the configs' choices, seeds, best values and epochs (for training manifests)."""
        rows = [[cid, self.space.choices[cid], [[s, o.best, o.epochs_run] for s, o in sorted(self.obs[cid].items())]]
                for cid in self.space.ids]
        return hashlib.sha256(json.dumps(rows, default=str, separators=(",", ":")).encode()).hexdigest()

    def tagged(self, **params: Any) -> "Table":
        """A per-draw copy that shares the observations and adds ``params``; the table itself is never changed. It
        counts as made here exactly when this table does (tables.made_here), with the same generator root."""
        import copy

        out = copy.copy(self)
        out.params = {**self.params, **params}
        entry = made_here(self)
        return _register(out, entry.generator_root) if entry is not None else out

    def _chain(self) -> tuple[str, tuple[str, ...], bool]:
        """(root content digest, transforms so far, built from a seed here) for a copy of this table: inherited from
        a copy this process derived, else this table counts as the root (its own content digest, no transforms)."""
        entry = made_here(self)
        if entry is not None and self.provenance.builder in DERIVED_BUILDERS:
            return self.provenance.root_digest, self.provenance.transforms, entry.generator_root
        return self.content_digest(), (), entry is not None and entry.generator_root

    def _copy(self, table_id: str, builder: str, space: "Space", obs: dict, latent: dict | None,
              params: Mapping[str, Any] | None) -> "Table":
        root, transforms, generator_root = self._chain()
        table = Table(table_id=table_id, dataset=self.dataset, space=space, obs=obs,
                      provenance=self.provenance.derive(self.table_id, builder, root, transforms),
                      full_run_epochs=self.full_run_epochs, has_curves=self.has_curves, latent=latent,
                      noise_sd=self.noise_sd, description=self.description,
                      params={**self.params, **(params or {})}, pre_transform=self.pre_transform)
        return _register(table, generator_root)

    def derived(self, table_id: str, builder: str, mapping: Mapping[str, str], params: Mapping[str, Any] | None = None) -> "Table":
        """The table in which config c shows the observations and latent value of config mapping[c]."""
        if set(mapping) != set(self.space.ids) or set(mapping.values()) != set(self.space.ids):
            raise ValueError("a derived table needs a bijection of the space's configs")
        return self._copy(table_id, builder, self.space, {c: dict(self.obs[mapping[c]]) for c in self.space.ids},
                          None if self.latent is None else {c: self.latent[mapping[c]] for c in self.space.ids}, params)

    def restricted(self, table_id: str, builder: str, ids: Iterable[str], params: Mapping[str, Any] | None = None) -> "Table":
        """The table on a subset of the configs."""
        space = self.space.subset(ids)
        return self._copy(table_id, builder, space, {c: dict(self.obs[c]) for c in space.ids},
                          None if self.latent is None else {c: self.latent[c] for c in space.ids}, params)


@dataclass(frozen=True)
class MadeHere:
    """A table this process built or derived: its state digest (values, seeds, epochs, curves and latent values) and
    provenance then, and whether its chain starts at a surrogate this process built from its seed."""

    ref: Any
    digest: str
    provenance: Provenance
    generator_root: bool


_MADE_HERE: dict[int, MadeHere] = {}


def _state_digest(table: Table) -> str:
    """The registry's digest of a table: its content digest, every seed's validation and training curve, and the
    latent values, so a change to any of them after the table was made is seen."""
    digest = hashlib.sha256(table.content_digest().encode())
    for cid in table.space.ids:
        for seed, o in sorted(table.obs[cid].items()):
            digest.update(np.asarray(o.val_curve, dtype=float).tobytes() + b"|")
            digest.update(np.asarray(o.train_curve, dtype=float).tobytes() + b";")
    if table.latent is not None:
        digest.update(b"latent" + np.asarray([table.latent[c] for c in table.space.ids], dtype=float).tobytes())
    return digest.hexdigest()


def _register(table: Table, generator_root: bool) -> Table:
    key = id(table)

    def forget(ref: Any, key: int = key) -> None:
        entry = _MADE_HERE.get(key)
        if entry is not None and entry.ref is ref:
            del _MADE_HERE[key]

    _MADE_HERE[key] = MadeHere(weakref.ref(table, forget), _state_digest(table), table.provenance, generator_root)
    return table


def made_here(table: Table) -> MadeHere | None:
    """The registry entry when this process built or derived ``table`` and its values and provenance are unchanged
    since; None for a table from the bundle, a file or anywhere else."""
    entry = _MADE_HERE.get(id(table))
    if entry is None or entry.ref() is not table or entry.provenance != table.provenance:
        return None
    return entry if entry.digest == _state_digest(table) else None


def metric_reason(table: Table, allow_test_metric: bool = False, allow_unstated_metric: bool = False) -> str | None:
    """Why ``table`` may not be trained on because of its metric, or None."""
    split = table.provenance.metric_split
    if split == "test" and not allow_test_metric:
        return (f"its values are the test metric {table.provenance.metric!r} of its own benchmark; training rewards "
                "must mirror a validation pick (pass allow_test_metric only by a dated decision)")
    if split == "unstated" and not allow_unstated_metric:
        return f"the split of its metric {table.provenance.metric!r} is unstated"
    return None


# Tier A: converter from benchmark records.

def _bin_edges(values: np.ndarray, bins: int) -> np.ndarray:
    return np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1]))


def _flip(values: np.ndarray, top: float) -> np.ndarray:
    return (top - values) + 1e-6 * (abs(top) + 1.0)


def from_records(records: Iterable[Mapping[str, Any]], fields: Sequence[str], value_key: str, *, table_id: str,
                 dataset: str, source: str, source_sha256: str, metric: str, metric_split: str, minimise: bool = True,
                 bins: int = 4, cost_key: str | None = None, seed_key: str | None = None, curve_key: str | None = None,
                 full_run_epochs: int | None = None, description: str = "") -> Table:
    """A Tier A table from benchmark records, by A42.5's converter rule.

    A numeric field with more than ``bins`` distinct values is binned at its quartiles (codes 0 to bins - 1, low
    to high), computed from the configuration values only, never the responses; other fields keep their values. A
    score to maximise becomes one to minimise (the largest score minus the score, plus a small offset). The records
    that fall into one cell are kept as that cell's draws, as seeds are (in seed order, then record order), so a
    lookup returns one record's value drawn by (search seed, cell) and training truth is the mean of the cell's
    other records; each draw keeps its own curve. A record without a cost is charged 1, so the budget counts
    lookups. The converter's input, before binning and the flip, is kept as ``pre_transform`` for the guard's
    fingerprints. RQ3X rows and sources are refused (A40 R8).
    """
    refuse_rq3x_path(source, "RL table builder")
    records = refuse_rq3x_rows(records, "RL table builder")
    if not records:
        raise ValueError("no records")
    raw = np.array([float(r[value_key]) if r[value_key] is not None else math.nan for r in records])
    finite = raw[np.isfinite(raw)]
    top = float(finite.max()) if len(finite) else 0.0
    values = raw if minimise else _flip(raw, top)
    coded = {}
    for f in fields:
        column = [r[f] for r in records]
        numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in column)
        if numeric and len(set(column)) > bins:
            edges = _bin_edges(np.asarray(column, dtype=float), bins)
            coded[f] = [int(np.searchsorted(edges, float(v), side="right")) for v in column]
        else:
            coded[f] = column
    base = Provenance(tier="A", builder="converter.from_records", source=source, source_sha256=source_sha256,
                      metric=metric, metric_split=metric_split)

    def build(columns: Mapping[str, list], vals: np.ndarray, flip: bool) -> Table:
        cells: dict[str, dict] = {}
        for i, r in enumerate(records):
            choice = {f: columns[f][i] for f in fields}
            cell = cells.setdefault(config_key(choice, fields), {"choice": choice, "draws": []})
            curve = None
            if curve_key and r.get(curve_key) is not None:
                curve = np.asarray(r[curve_key], dtype=float)
                curve = _flip(curve, top) if flip else curve
            cell["draws"].append((repr(r[seed_key]) if seed_key else "", i,
                                  vals[i] if math.isfinite(vals[i]) else math.inf,
                                  max(1, int(round(float(r[cost_key])))) if cost_key else 1, curve))
        out = {}
        for cid, cell in cells.items():
            out[cid] = {j: Observation(tuple(map(float, c)) if c is not None and len(c) else (v,), (), v, e)
                        for j, (_, _, v, e, c) in enumerate(sorted(cell["draws"], key=lambda d: (d[0], d[1])))}
        has_curves = bool(curve_key) and all(r.get(curve_key) is not None for r in records)
        space = Space(fields, {cid: cells[cid]["choice"] for cid in cells})
        epochs = max(o.epochs_run for seeds in out.values() for o in seeds.values())
        return Table(table_id=table_id, dataset=dataset, space=space, obs=out, provenance=base,
                     full_run_epochs=full_run_epochs or epochs, has_curves=has_curves, description=description,
                     params={"draws_max": max(len(c["draws"]) for c in cells.values()), "records": len(records),
                             "cells": len(cells), "bins": bins, "minimise": minimise})

    table = build(coded, values, not minimise)
    table.pre_transform = _raw_records_table(records, value_key, {cost_key, seed_key, curve_key}, raw, base, table_id,
                                             dataset)
    return table


def _raw_records_table(records: Sequence[Mapping[str, Any]], value_key: str, special: set, raw: np.ndarray,
                       base: Provenance, table_id: str, dataset: str) -> Table:
    """The converter's input as it came: one config per record (every scalar field plus its row number), its raw
    value unbinned and unflipped, nothing averaged."""
    keys = sorted({k for r in records for k, v in r.items()
                   if k != value_key and k not in special and isinstance(v, (str, int, float, bool, np.number))})
    choices, obs = {}, {}
    finite = raw[np.isfinite(raw)]
    for i, r in enumerate(records):
        choice = {k: r.get(k, "") for k in keys}
        choice["_row"] = i
        cid = f"row{i}"
        choices[cid] = choice
        value = float(raw[i]) if math.isfinite(raw[i]) else (float(finite.max()) if len(finite) else 0.0)
        obs[cid] = {0: Observation((value,), (), value, 1)}
    return Table(table_id=f"{table_id}~raw", dataset=dataset, space=Space((*keys, "_row"), choices), obs=obs,
                 provenance=replace(base, builder="converter.raw"), full_run_epochs=1,
                 params={"records": len(records)})


# Tier B: procedural surrogates.

@dataclass(frozen=True)
class SurrogatePrior:
    """Ranges the surrogate generator draws from, one draw per table.

    The latent log value mixes field main effects (Dirichlet weights with ``concentration``), ``pairs`` random
    pairwise interactions and a component smoothed over one-field neighbours. Seed noise SD is ``noise_to_signal``
    times the latent spread. The defaults are broad and fixed in advance; they are not fitted to any table.
    """

    concentration: float = 0.5
    main_share: tuple[float, float] = (0.3, 0.9)
    interaction_share: tuple[float, float] = (0.0, 0.4)
    pairs: int = 3
    smooth_steps: int = 2
    noise_to_signal: tuple[float, float] = (0.02, 0.3)
    log_mean: tuple[float, float] = (-2.0, 1.0)
    log_spread: tuple[float, float] = (0.05, 0.5)
    seeds: tuple[int, int] = (1, 3)
    diverge_rate: tuple[float, float] = (0.0, 0.01)
    epochs: tuple[int, int] = (11, 30)
    curves: bool = True


def _standardise(x: np.ndarray) -> np.ndarray:
    sd = float(np.std(x))
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def surrogate_landscape(space: Space, rng: np.random.Generator, prior: SurrogatePrior) -> tuple[np.ndarray, dict]:
    """A standardised latent landscape over ``space.ids`` and the parameters drawn for it."""
    n = len(space)
    main_share = rng.uniform(*prior.main_share)
    inter_share = min(rng.uniform(*prior.interaction_share), 1.0 - main_share)
    smooth_share = max(0.0, 1.0 - main_share - inter_share)
    weights = rng.dirichlet(np.full(len(space.fields), prior.concentration))
    main = np.zeros(n)
    for w, f in zip(weights, space.fields):
        effect = rng.normal(size=len(space.domains[f]))
        main += math.sqrt(w) * (effect - effect.mean())[space.index[f]]
    inter = np.zeros(n)
    if len(space.fields) >= 2:
        for _ in range(prior.pairs):
            a, b = rng.choice(len(space.fields), size=2, replace=False)
            fa, fb = space.fields[int(a)], space.fields[int(b)]
            grid = rng.normal(size=(len(space.domains[fa]), len(space.domains[fb])))
            inter += grid[space.index[fa], space.index[fb]]
    smooth = rng.normal(size=n)
    neighbours = [[space.position[m] for m in space.neighbours(c)] for c in space.ids]
    for _ in range(prior.smooth_steps):
        smooth = np.array([(smooth[i] + (smooth[nb].mean() if nb else smooth[i])) / 2 for i, nb in enumerate(neighbours)])
    signal = (math.sqrt(main_share) * _standardise(main) + math.sqrt(inter_share) * _standardise(inter)
              + math.sqrt(smooth_share) * _standardise(smooth))
    params = {"main_share": main_share, "interaction_share": inter_share, "smooth_share": smooth_share,
              "field_weights": dict(zip(space.fields, map(float, weights)))}
    return _standardise(signal), params


def _curve(rng: np.random.Generator, best: float, epochs: int) -> tuple[float, ...]:
    """A decreasing validation curve of ``epochs`` points whose minimum is ``best``."""
    t = np.arange(epochs, dtype=float)
    shape = rng.uniform(0.3, 1.5) * np.exp(-t / rng.uniform(1.0, max(1.5, epochs / 2))) + 0.02 * np.abs(rng.normal(size=epochs))
    shape = shape - shape.min()
    return tuple(float(best * (1.0 + s)) for s in shape)


def surrogate_table(space: Space, seed: int, table_id: str, prior: SurrogatePrior = SurrogatePrior(),
                    description: str = "", dataset: str = "synthetic") -> Table:
    """A Tier B table over ``space``, fully determined by ``seed``: latent log value, seed noise, epochs, curves."""
    rng = np.random.default_rng(int(seed))
    signal, params = surrogate_landscape(space, rng, prior)
    mean, spread = rng.uniform(*prior.log_mean), rng.uniform(*prior.log_spread)
    latent_log = mean + spread * signal
    noise = rng.uniform(*prior.noise_to_signal) * spread
    n_seeds = int(rng.integers(prior.seeds[0], prior.seeds[1] + 1))
    values = np.exp(latent_log[:, None] + rng.normal(0.0, noise, size=(len(space), n_seeds)))
    diverged = rng.random(len(space)) < rng.uniform(*prior.diverge_rate)
    values[diverged, rng.integers(n_seeds, size=int(diverged.sum()))] = np.inf
    epochs = rng.integers(prior.epochs[0], prior.epochs[1] + 1, size=(len(space), n_seeds))
    obs = {}
    for i, cid in enumerate(space.ids):
        curves = None
        if prior.curves:
            curves = [_curve(rng, values[i, j], int(epochs[i, j])) if math.isfinite(values[i, j]) else (math.inf,)
                      for j in range(n_seeds)]
        obs[cid] = seed_observations(values[i], epochs[i], curves)
    prov = Provenance(tier="B", builder="generator.surrogate", source=f"seed:{int(seed)}", source_sha256="",
                      metric="synthetic validation loss", metric_split="synthetic")
    return _register(Table(table_id=table_id, dataset=dataset, space=space, obs=obs, provenance=prov,
                           full_run_epochs=int(prior.epochs[1]), has_curves=prior.curves,
                           latent={c: float(math.exp(latent_log[i])) for i, c in enumerate(space.ids)},
                           noise_sd=float(np.exp(mean) * noise) if n_seeds == 1 else 0.0, description=description,
                           params={**params, "log_mean": mean, "log_spread": spread, "noise_log_sd": noise,
                                   "seeds": n_seeds, "seed": int(seed)}), True)


@lru_cache(maxsize=1)
def patchtst_space() -> Space:
    """The 2,368-config PatchTST feasible space over replay.MUTABLE_FIELDS, stride as "half" or "full"."""
    from leaguetst.search.feasible import config_id, feasible_all

    choices = {}
    for config in feasible_all():
        choice = config.to_dict()
        choice["stride"] = "half" if config.stride * 2 == config.patch_len else "full"
        choices[config_id(config)] = {f: choice[f] for f in MUTABLE_FIELDS}
    return Space(MUTABLE_FIELDS, choices)


# Tier C and the deployment targets: PatchTST records.

def patchtst_choice(model_config: Mapping[str, Any]) -> dict[str, Any]:
    """The search fields of a record's model_config, stride as "half" or "full"."""
    choice = {f: model_config[f] for f in MUTABLE_FIELDS}
    stride = choice["stride"]
    if not isinstance(stride, str):
        choice["stride"] = "half" if int(stride) * 2 == int(model_config["patch_len"]) else "full"
    return choice


def from_patchtst_records(rows: Iterable[Mapping[str, Any]], *, table_id: str, dataset: str, source: str,
                          source_sha256: str, tier: str = "C", series_check: Mapping[str, Any] | None = None,
                          noise_sd: float = 0.0, description: str = "") -> Table:
    """A table from rows in the repo's record format (config_id, seed, val_curve, train_curve, best_val_mse,
    epochs_run, model_config); validation values only."""
    if tier not in ("C", "target"):
        raise ValueError("PatchTST records build Tier C tables or the deployment targets")
    refuse_rq3x_path(source, "RL table builder")
    rows = refuse_rq3x_rows(rows, "RL table builder")
    obs: dict[str, dict[int, Observation]] = {}
    choices: dict[str, dict[str, Any]] = {}
    for row in rows:
        cid = row["config_id"]
        choices[cid] = patchtst_choice(row["model_config"])
        curve = tuple(float(v) for v in row.get("val_curve", ())) or (float(row["best_val_mse"]),)
        train = tuple(float(v) for v in row.get("train_curve", ()))
        obs.setdefault(cid, {})[int(row["seed"])] = Observation(curve, train, float(row["best_val_mse"]),
                                                                max(1, int(row["epochs_run"])))
    prov = Provenance(tier=tier, builder="records.patchtst", source=source, source_sha256=source_sha256,
                      metric="best_val_mse", metric_split="validation", series_check=series_check)
    return Table(table_id=table_id, dataset=dataset, space=Space(MUTABLE_FIELDS, choices), obs=obs, provenance=prov,
                 full_run_epochs=FULL_RUN_EPOCHS, has_curves=True, noise_sd=noise_sd, description=description)


# Generators of derived tables (relabelling lives in anonymize.py).

def mapping_tag(mapping: Mapping[str, str]) -> str:
    return hashlib.sha256(json.dumps(sorted(mapping.items())).encode()).hexdigest()[:10]


def reverse_field(space: Space, name: str) -> dict[str, str]:
    """Config c -> the config with ``name``'s value reversed in domain order; refuses a space not closed under it."""
    domain = space.domains[name]
    flip = {v: domain[len(domain) - 1 - i] for i, v in enumerate(domain)}
    mapping = {}
    for cid in space.ids:
        image = space.to_id({**space.choices[cid], name: flip[space.choices[cid][name]]})
        if image is None:
            raise ValueError(f"the space is not closed under reversing {name}")
        mapping[cid] = image
    return mapping


def reversible_fields(space: Space) -> list[str]:
    """Fields with two or more values under whose reversal the space is closed."""
    out = []
    for f in space.fields:
        if len(space.domains[f]) < 2:
            continue
        try:
            reverse_field(space, f)
        except ValueError:
            continue
        out.append(f)
    return out


def antithetic_twin(table: Table, name: str) -> Table:
    """The table whose ``name`` values are reversed; with its parent it cancels any fixed preference on it.

    The twin carries params["pair"]: the parent's own pair id, or the parent's table id. The parent is never
    changed; antithetic_pair gives a per-draw parent carrying the same id, so variance filtering keeps or drops the
    two together (rewards.Group.pair).
    """
    return table.derived(f"{table.table_id}~anti-{name}", "generator.antithetic", reverse_field(table.space, name),
                         {"antithetic_field": name, "pair": table.params.get("pair") or table.table_id})


def antithetic_pair(table: Table, name: str, pair: str) -> tuple[Table, Table]:
    """(a per-draw copy of ``table`` tagged with the pair id ``pair``, its antithetic twin with the same id); the
    table itself, which may be a shared pool table, is never written to."""
    parent = table.tagged(pair=pair)
    return parent, antithetic_twin(parent, name)


def partial_shuffle(table: Table, seed: int, fraction: float) -> Table:
    """A copy in which a random ``fraction`` of configs exchange observations by a random permutation."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must lie in [0, 1]")
    rng = np.random.default_rng(int(seed))
    ids = list(table.space.ids)
    chosen = rng.choice(len(ids), size=int(round(fraction * len(ids))), replace=False)
    mapping = {cid: cid for cid in ids}
    for i, j in zip(chosen, rng.permutation(chosen)):
        mapping[ids[int(i)]] = ids[int(j)]
    return table.derived(f"{table.table_id}~sh{mapping_tag(mapping)}", "generator.partial_shuffle", mapping,
                         {"shuffle_seed": int(seed), "shuffle_fraction": fraction})


def subsample(table: Table, seed: int, n: int) -> Table:
    """The table restricted to ``n`` random configs."""
    if not 1 <= n <= len(table.space):
        raise ValueError("n must lie between 1 and the table's size")
    rng = np.random.default_rng(int(seed))
    ids = sorted(table.space.ids[int(i)] for i in rng.choice(len(table.space), size=n, replace=False))
    tag = hashlib.sha256("".join(ids).encode()).hexdigest()[:10]
    return table.restricted(f"{table.table_id}~s{n}-{tag}", "generator.subsample", ids, {"subsample_seed": int(seed)})
