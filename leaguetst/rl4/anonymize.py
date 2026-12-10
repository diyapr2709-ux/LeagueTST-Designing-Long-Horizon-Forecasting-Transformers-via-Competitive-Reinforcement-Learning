"""Deploy-time anonymisation (field names and value codes) and relabelling.

A View is how a policy sees a table: the field names and value labels it reads and writes, and the map back to the
table's own labels. ``identity_view`` shows the table as it is. ``anonymised_view`` renames the fields x1, x2, ...
(field order kept) and each field's values to codes 0, 1, ...: "keep" gives code i to the i-th value in domain
order, "reverse" the reverse, "shuffle" a seeded permutation per field. Observations stay with their configs; only
labels change, so a prior about names or values cannot help. The order-preserving view ("keep") is the deployment
copy the primary family's co-condition uses: classical baselines read only value positions, so their runs on it are
identical to their runs on the named table (tests/test_rl4_anonymize.py checks it byte for byte).

``relabel`` is different: it makes a new table in which config c shows the observations of config mapping[c]
(a block relabelling, as E4b's training episodes used), so the landscape itself moves. A label-blind method's
result distribution is unchanged by it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from leaguetst.rl4.tables import Space, Table, mapping_tag

ORDERS = ("keep", "reverse", "shuffle")


@dataclass(frozen=True)
class View:
    """Field names and value labels a policy sees, with the maps to and from the table's own labels."""

    real_fields: tuple[str, ...]
    names: tuple[str, ...]
    to_label: tuple[dict, ...]
    """Per field (table order): table value -> label."""
    domains: tuple[tuple[Any, ...], ...]
    """Per field: the labels in the order the policy is shown them."""
    anonymised: bool
    order: str

    def to_view(self, choice: Mapping[str, Any]) -> dict[str, Any]:
        return {n: m[choice[f]] for f, n, m in zip(self.real_fields, self.names, self.to_label)}

    def to_real(self, config: Mapping[str, Any]) -> dict[str, Any] | None:
        """The table's choice for a config in this view's labels, or None when a field or label is unknown."""
        out = {}
        for f, n, m in zip(self.real_fields, self.names, self.to_label):
            if n not in config:
                return None
            label = config[n]
            match = [v for v, lab in m.items() if _same(lab, label)]
            if len(match) != 1:
                return None
            out[f] = match[0]
        return out

    def fields(self) -> dict[str, tuple[Any, ...]]:
        return dict(zip(self.names, self.domains))

    def index_tuple(self, config: Mapping[str, Any]) -> tuple[int, ...]:
        """A view config as positions in the shown domains (the label-blind order baselines use)."""
        return tuple(next(i for i, lab in enumerate(d) if _same(lab, config[n])) for n, d in zip(self.names, self.domains))


def _same(a: Any, b: Any) -> bool:
    """Equal labels; a bool never equals a number, and a number never equals its string."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-12)
    return type(a) is type(b) and a == b


def identity_view(space: Space) -> View:
    return View(space.fields, space.fields, tuple({v: v for v in space.domains[f]} for f in space.fields),
                tuple(space.domains[f] for f in space.fields), False, "named")


def anonymised_view(space: Space, order: str = "keep", seed: int = 0, prefix: str = "x") -> View:
    """Fields renamed ``prefix``1, 2, ... in table order; values coded 0..m-1 by ``order``."""
    if order not in ORDERS:
        raise ValueError(f"unknown order {order}")
    rng = np.random.default_rng(int(seed))
    maps = []
    for f in space.fields:
        domain = space.domains[f]
        codes = {"keep": list(range(len(domain))), "reverse": list(range(len(domain) - 1, -1, -1)),
                 "shuffle": [int(i) for i in rng.permutation(len(domain))]}[order]
        maps.append({v: c for v, c in zip(domain, codes)})
    names = tuple(f"{prefix}{i + 1}" for i in range(len(space.fields)))
    domains = tuple(tuple(range(len(space.domains[f]))) for f in space.fields)
    return View(space.fields, names, tuple(maps), domains, True, order)


def make_view(kind: str, space: Space, seed: int = 0) -> View:
    """"named", or "anon_keep", "anon_reverse", "anon_shuffle"."""
    if kind == "named":
        return identity_view(space)
    if kind.startswith("anon_") and kind[5:] in ORDERS:
        return anonymised_view(space, kind[5:], seed)
    raise ValueError(f"unknown view {kind!r}")


def block_relabelling(space: Space, rng: np.random.Generator, free_fields: Sequence[str],
                      fixed: Mapping[str, Mapping[Any, Any]] | None = None) -> dict[str, str]:
    """A random bijection: config c shows config mapping[c].

    Values of each free field are permuted; the other fields move together as blocks. ``fixed`` sets some free
    fields' value maps (for example to alternate the instance-norm map across episodes, as E4b's N2 did).
    """
    free = tuple(free_fields)
    unknown = [f for f in free if f not in space.fields]
    if unknown:
        raise ValueError(f"unknown free fields {unknown}")
    block_fields = tuple(f for f in space.fields if f not in free)
    groups: dict[tuple, dict[tuple, str]] = {}
    for cid in space.ids:
        choice = space.choices[cid]
        groups.setdefault(tuple(choice[f] for f in block_fields), {})[tuple(choice[f] for f in free)] = cid
    full = math.prod(len(space.domains[f]) for f in free)
    if any(len(members) != full for members in groups.values()):
        raise ValueError("some blocks lack free-field combinations; this space needs other free fields")
    blocks = sorted(groups, key=repr)
    block_map = {b: blocks[j] for b, j in zip(blocks, rng.permutation(len(blocks)))}
    value_maps = {}
    for f in free:
        domain = space.domains[f]
        value_maps[f] = {v: domain[j] for v, j in zip(domain, rng.permutation(len(domain)))}
    for f, value_map in (fixed or {}).items():
        if f not in free or sorted(map(repr, value_map)) != sorted(map(repr, space.domains[f])):
            raise ValueError(f"fixed map for {f} must be a permutation of a free field's domain")
        value_maps[f] = dict(value_map)
    mapping = {}
    for block, members in groups.items():
        target = groups[block_map[block]]
        for key, cid in members.items():
            mapping[cid] = target[tuple(value_maps[f][v] for f, v in zip(free, key))]
    return mapping


def relabel_fields(space: Space) -> tuple[str, ...]:
    """The fields a block relabelling can permute: every field of a full product space; for a Tier A space that holds
    only the cells its records reached, the largest set found greedily in field order for which every block holds
    every combination (possibly none, and then no relabelling exists)."""
    chosen: tuple[str, ...] = ()
    for f in space.fields:
        trial = chosen + (f,)
        block_fields = tuple(g for g in space.fields if g not in trial)
        groups: dict[tuple, set] = {}
        for cid in space.ids:
            choice = space.choices[cid]
            groups.setdefault(tuple(choice[g] for g in block_fields), set()).add(tuple(choice[g] for g in trial))
        if all(len(members) == math.prod(len(space.domains[g]) for g in trial) for members in groups.values()):
            chosen = trial
    return chosen


def relabel(table: Table, seed: int, free_fields: Sequence[str] | None = None,
            fixed: Mapping[str, Mapping[Any, Any]] | None = None) -> Table:
    """A relabelled copy; with no free fields given, every field is free (the space must be a full product)."""
    free = tuple(free_fields) if free_fields is not None else table.space.fields
    mapping = block_relabelling(table.space, np.random.default_rng(int(seed)), free, fixed)
    return table.derived(f"{table.table_id}~r{mapping_tag(mapping)}", "generator.relabel", mapping,
                         {"relabel_seed": int(seed), "free_fields": list(free)})
