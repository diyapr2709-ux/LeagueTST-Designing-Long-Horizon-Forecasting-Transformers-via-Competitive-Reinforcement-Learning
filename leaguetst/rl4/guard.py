"""The held-out guard: no training, SFT, base choice or checkpoint choice may see ETTh1 T=336 or ILI T=24.

A table is refused when any rule fires:

1. Names. Its id, dataset, lineage, source, description, field names, string values or params name a held-out
   series. Names are compared lower-case with every separator stripped, as substrings (etth1, ettm1, ETT-h1,
   ETT_h1, ETTh1T336, ett_small_h1, transformer oil temperature, national illness, influenza, fluview, flunet,
   ilinet, ilitotal, weighted ili, covid, sars-cov, ...), plus whole-word tokens for the short names (ili, ili24,
   ilit24, flu). ETTh2, ETTm2 and other ETT members are ablation-only: refused unless the dataset is in
   ``allow_datasets`` (a dated decision).
2. Provenance. Only tables built by a registered builder are accepted: a converter or the PatchTST record builder
   from a source file whose sha256 is in the allowlist (the external MANIFEST), or a seeded generator, and tables
   derived from those. Deployment targets are refused outright.
3. Metric. A table scored on its benchmark's test metric (or an unstated one) is refused unless a flag allows it.
   The only dated allowance is A42.5's: an unstated metric for tables whose source file belongs to HPO-B v3's
   external MANIFEST entry (ProvenanceAllowlist.unstated_sources), never a blanket allow_unstated_metric.
4. Raw series. A Tier C table must carry a passed content check of the series it was trained on (SeriesVerdict
   from a registered checker; WindowCorrelationCheck is the default: sliding-window correlation against the
   ETTh1 and ILI trainval channels, threshold 0.98, with native, every-2nd-step, hourly, daily and weekly views).
5. Values. Fingerprints of the two held-out tables, on by default (the guard refuses to start without them),
   loaded from heldout_fingerprints.json with its sha256 checked. They are built once from the E1 validation
   rows that leaguetst.architect.runner.table_rows derives from results/ledger.jsonl, never from data/. A table
   (and a converter's input before any transform) is refused when
   * M1: on at least 20 configs it shares with a held-out table (matched by canonical field names and values, or
     by value positions for an anonymised copy that kept field and value order), the Spearman correlation of its
     seed means with the held-out ones is at least 0.98 in absolute value: scaling, offsets, log, rounding,
     float32 round trips, noise, seed means, re-ordered seeds, subsamples and the maximise flip;
   * M2: on those configs, the median distance from each of its seed values' rank (in its pooled seed values) to
     the nearest held-out seed rank of the same config is at most 0.02 (either orientation): dropped seeds under
     any monotone transform;
   * U1: at least 5 of its values equal held-out values (seeds, seed means, means of two seeds) to 12 significant
     digits: relabelled, anonymised, shuffled, subsampled or truncated exact copies;
   * U2: the shape of its sorted value profile (median and IQR normalised quantiles, raw or log, either
     orientation) is within 0.02 of a held-out profile at every quantile from 2% to 98%: monotone-affine
     transforms of relabelled or anonymised copies;
   * U3: per field, the sorted mean ranks of its values match a held-out table's within 0.01 under some
     matching of fields of equal size, either orientation: anonymised copies under any monotone transform.
   Monotone transforms keep ranks (M1, M2, U3); affine and log transforms keep the shape of the value profile (U2).

The fingerprint file holds the held-out tables' validation ranks under salted config hashes; only this module
reads it.

At the training venue (A42.7, A42.23 CG29) BundleGuard runs instead. On the Mac, build_bundle_record runs
HeldOutGuard with the committed fingerprints over every table of the training bundle built from a file and writes
guard_record.json into the bundle; write_bundle_files_manifest then lists every bundle file's sha256 in
training_bundle_manifest.json beside this module, which is committed and so is in the sparse checkout. BundleGuard.
from_bundle refuses a missing record or manifest, a record whose sha256 differs from the manifest's entry, and a record
written under other fingerprints than the committed file's.
"""

from __future__ import annotations

import base64
import hashlib
import itertools
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from leaguetst.rl4.tables import DERIVED_BUILDERS, Table, made_here, metric_reason

HELD_OUT = ("ETTh1_T336", "ILI_T24")
FINGERPRINT_FILE = Path(__file__).with_name("heldout_fingerprints.json")
FINGERPRINT_SHA256 = "f309e849243b75b0b3fb63e3fa724870cca98517182d5413ebd2a05e6c68323d"
SALT = "rl4-heldout-v1"

HELD_OUT_SUBSTRINGS = {
    "etth1": "ETTh1", "ettm1": "ETTh1", "transformeroil": "ETTh1", "oiltemp": "ETTh1",
    "electricitytransformer": "ETTh1", "illness": "ILI", "influenza": "ILI", "flu": "ILI", "ilinet": "ILI",
    "ilitotal": "ILI", "weightedili": "ILI", "covid": "ILI", "sarscov": "ILI", "coronavirus": "ILI",
    "respiratory": "ILI", "pneumonia": "ILI", "nrevss": "ILI", "kddcup2018": "KDD Cup 2018",
}
HELD_OUT_PATTERNS = ((re.compile(r"ett(small)?[hm]?1(?![0-9])"), "ETTh1"),)
HELD_OUT_TOKENS = ((re.compile(r"^ili"), "ILI"),)
ABLATION_SUBSTRINGS = ("etth2", "ettm2")
ABLATION_PATTERNS = (re.compile(r"ett(small)?[hm]?2(?![0-9])"),)
ABLATION_TOKENS = (re.compile(r"^ett(small)?$"),)

MIN_MATCHED = 20
RHO_MAX = 0.98
SEED_DISTANCE = 0.02
EXACT_HITS = 5
SHAPE_TOL = 0.02
EFFECT_TOL = 0.01
SHAPE_GRID = np.round(np.arange(0.02, 0.9801, 0.01), 4)
TRAINING_BUILDERS = frozenset({"converter.from_records", "records.patchtst", "generator.surrogate", *DERIVED_BUILDERS})
SOURCE_BUILDERS = frozenset({"converter.from_records", "records.patchtst"})
UNSTATED_METRIC_ENTRY = re.compile(r"(?<![a-z0-9])hpo[-_ ]?b(?![a-z])", re.IGNORECASE)
"""A42.5 (dated with A42's commit): the allow_unstated_metric flag holds for source HPO-B v3 only; the external
MANIFEST entry whose name or folder matches this pattern gives the source files it covers."""
HELD_OUT_FILE = re.compile(r"meta[-_ ]?test|\.(zip|tar|tgz|gz|bz2|xz|7z|rar)$", re.IGNORECASE)
"""Files of the HPO-B v3 entry never used as a table source at the training venue (A42.5): the meta-test split, which
is RQ1-T's, and an archive, which holds it."""
EXTERNAL_CONTENT_CHECK = "external_content_check_v1"
"""The raw-series check leaguetst/external runs when it makes a task (fingerprint.content_check, threshold 0.98),
whose maximum each Tier C task manifest carries (A42.5)."""
TIER_C_SOURCES = "tier_c_sources.json"
"""The training bundle's list of Tier C source digests (each table's XT records), registered beside the external
MANIFEST's files."""
GUARD_RECORD = "guard_record.json"
EXTERNAL_MANIFEST = "external_MANIFEST.json"
BUNDLE_MANIFEST = Path(__file__).with_name("training_bundle_manifest.json")
"""The training bundle's committed manifest (A42.5): sha256 per bundle file, the guard record included."""


class HeldOutTableError(ValueError):
    """A held-out table, a disguised copy of one, or an unregistered table reached a training step."""


def canonical(text: str) -> str:
    """Lower case, NFKC-normalised, every character other than a letter or digit removed."""
    return re.sub(r"[^a-z0-9]+", "", unicodedata.normalize("NFKC", str(text)).lower())


def _tokens(text: str) -> list[str]:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", unicodedata.normalize("NFKC", str(text)))
    return [t for t in re.split(r"[^a-z0-9]+", spaced.lower()) if t]


def _external_match(text: str) -> str:
    """leaguetst.external.guard.match (the Tier C pipeline's deny list) when that package is present."""
    try:
        from leaguetst.external.guard import match
    except ImportError:
        return ""
    return match(text, allow_ett2=True)


def name_hit(text: str) -> tuple[str, str] | None:
    """("held_out" or "ablation", series) when ``text`` names a held-out or ablation-only series.

    The lists mirror leaguetst/external/guard.py's DENIED and COMPACT patterns (any "flu" when separators are
    removed, ILI at a word start, ETT[h|m]1, ...), and that module's match is applied too when it is installed.
    """
    flat = canonical(text)
    for key, series in HELD_OUT_SUBSTRINGS.items():
        if key in flat:
            return "held_out", series
    for pattern, series in HELD_OUT_PATTERNS:
        if pattern.search(flat):
            return "held_out", series
    for token in _tokens(text):
        for pattern, series in HELD_OUT_TOKENS:
            if pattern.match(token):
                return "held_out", series
    label = _external_match(text)
    if label:
        return "held_out", label
    if any(key in flat for key in ABLATION_SUBSTRINGS) or any(p.search(flat) for p in ABLATION_PATTERNS):
        return "ablation", "ETT"
    if any(p.match(token) for token in _tokens(text) for p in ABLATION_TOKENS):
        return "ablation", "ETT"
    return None


def _strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for k, v in value.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for v in value:
            yield from _strings(v)


def table_texts(table: Table) -> list[str]:
    """Every text of a table a name could hide in."""
    prov = table.provenance
    texts = [table.table_id, table.dataset, table.description, prov.source, *prov.lineage, *table.space.fields]
    texts += [v for f in table.space.fields for v in table.space.domains[f] if isinstance(v, str)]
    texts += list(_strings(table.params))
    return [t for t in texts if t]


# Raw-series content check.

@dataclass(frozen=True)
class SeriesVerdict:
    name: str
    passed: bool
    max_r: float
    where: str
    checker: str
    threshold: float

    def record(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "max_r": self.max_r, "where": self.where,
                "checker": self.checker, "threshold": self.threshold}


def _aggregate(v: np.ndarray, k: int, how: str = "mean") -> np.ndarray | None:
    n = len(v) // k
    if n == 0:
        return None
    w = v[: n * k].reshape(n, k)
    return w.mean(1) if how == "mean" else w[:, 0]


def query_windows(channels: Mapping[str, np.ndarray], length: int, positions: int, tag: str) -> list[tuple[str, np.ndarray]]:
    """z-normalised windows of ``length`` at evenly spaced positions of every channel, and their time reversals."""
    out = []
    for name, v in channels.items():
        v = np.asarray(v, dtype=float)
        if len(v) < length:
            continue
        for s in np.linspace(0, len(v) - length, positions).astype(int):
            q = v[s:s + length].copy()
            sd = q.std()
            if sd <= 0:
                continue
            q = (q - q.mean()) / sd
            out.append((f"{tag}:{name}@{s}", q))
            out.append((f"{tag}:{name}@{s}:rev", q[::-1].copy()))
    return out


def sliding_max_corr(x: np.ndarray, queries: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray] | None:
    """Max |Pearson r| over all windows of ``x`` for each query (all of one length), and where (FFT)."""
    m = len(queries[0])
    n = len(x)
    if n < m:
        return None
    x = np.asarray(x, dtype=float) - np.mean(x)
    scale = x.std()
    if scale <= 0:
        return None
    x = x / scale
    cs = np.concatenate([[0.0], np.cumsum(x)])
    cs2 = np.concatenate([[0.0], np.cumsum(x * x)])
    mu = (cs[m:] - cs[:-m]) / m
    var = (cs2[m:] - cs2[:-m]) / m - mu * mu
    ok = var > 1e-10
    sd = np.sqrt(np.where(ok, var, 1.0))
    size = 1 << int(math.ceil(math.log2(n + m)))
    fx = np.fft.rfft(x, size)
    best, where = np.zeros(len(queries)), np.zeros(len(queries), dtype=int)
    for b in range(0, len(queries), 32):
        q = np.stack(queries[b:b + 32])
        conv = np.fft.irfft(fx[None, :] * np.fft.rfft(q[:, ::-1], size, axis=1), size, axis=1)[:, m - 1:n]
        r = np.abs(np.clip(np.where(ok[None, :], conv / (m * sd[None, :]), 0.0), -1.0, 1.0))
        idx = r.argmax(1)
        best[b:b + 32] = r[np.arange(len(q)), idx]
        where[b:b + 32] = idx
    return best, where


def series_views(values: np.ndarray, step_minutes: float) -> dict[str, np.ndarray]:
    """The candidate's native series, every second step, and hourly, daily and weekly aggregates where they fit."""
    v = np.asarray(values, dtype=float)
    out = {"native": v, "every2": v[::2]}
    step = float(step_minutes)
    for name, minutes in (("hourly", 60.0), ("daily", 1440.0), ("weekly", 10080.0)):
        if step < minutes and abs(minutes / step - round(minutes / step)) < 1e-9:
            k = int(round(minutes / step))
            out[f"{name}_mean"] = _aggregate(v, k)
            out[f"{name}_sub"] = _aggregate(v, k, "sub")
    return {k: x for k, x in out.items() if x is not None and len(x) >= 8}


class WindowCorrelationCheck:
    """Refuses a series whose views correlate with a held-out query window at |r| >= ``threshold``.

    Only long windows are used (2,016 hours, 1,008 every-2nd hours and 168 days of ETTh1; 208 weeks and 104
    every-2nd weeks of ILI): short windows saturate for any smooth series (verifier check 4).
    """

    name = "window_correlation_v1"

    def __init__(self, queries: Mapping[str, Sequence[tuple[str, np.ndarray]]], threshold: float = 0.98):
        self.queries = {k: list(v) for k, v in queries.items() if v}
        self.threshold = threshold
        if not self.queries:
            raise ValueError("no query windows")

    @classmethod
    def from_channels(cls, etth1: Mapping[str, np.ndarray], ili: Mapping[str, np.ndarray], threshold: float = 0.98,
                      scale: float = 1.0) -> "WindowCorrelationCheck":
        """Query sets from the held-out series' trainval channels; ``scale`` shrinks window lengths (tests)."""
        def length(n: int) -> int:
            return max(16, int(round(n * scale)))

        e = {k: np.asarray(v, dtype=float) for k, v in etth1.items()}
        i = {k: np.asarray(v, dtype=float) for k, v in ili.items()}
        queries = {
            "ETTh1_hourly": query_windows(e, length(2016), 4, "ETTh1"),
            "ETTh1_every2": query_windows({k: v[::2] for k, v in e.items()}, length(1008), 3, "ETTh1sub2"),
            "ETTh1_daily": query_windows({k: _aggregate(v, 24) for k, v in e.items() if len(v) >= 24}, length(168), 3, "ETTh1daily"),
            "ILI_weekly": query_windows(i, length(208), 4, "ILI"),
            "ILI_every2": query_windows({k: v[::2] for k, v in i.items()}, length(104), 3, "ILIsub2"),
        }
        return cls(queries, threshold)

    @classmethod
    def from_trainval(cls, trainval_dir: str | Path, threshold: float = 0.98) -> "WindowCorrelationCheck":
        """Query sets from data/trainval/ (ETT-small/ETTh1.csv and illness/national_illness.csv); fingerprinting only."""
        import pandas as pd

        root = Path(trainval_dir)
        etth1 = pd.read_csv(root / "ETT-small" / "ETTh1.csv")
        ili = pd.read_csv(root / "illness" / "national_illness.csv")
        return cls.from_channels({c: etth1[c].to_numpy(float) for c in etth1.columns if c != "date"},
                                 {c: ili[c].to_numpy(float) for c in ili.columns if c != "date"}, threshold)

    def __call__(self, name: str, values: Sequence[float], step_minutes: float) -> SeriesVerdict:
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)]
        best, where = 0.0, ""
        for view, x in series_views(v, step_minutes).items():
            for qset, qs in self.queries.items():
                res = sliding_max_corr(x, [q for _, q in qs])
                if res is None:
                    continue
                r, pos = res
                j = int(r.argmax())
                if r[j] > best:
                    best, where = float(r[j]), f"{view}/{qset}/{qs[j][0]}@{int(pos[j])}"
        return SeriesVerdict(name, best < self.threshold, best, where, self.name, self.threshold)


# Value fingerprints.

def _hash(text: str) -> int:
    return int(hashlib.sha256(f"{SALT}|{text}".encode()).hexdigest()[:8], 16)


def canonical_value(value: Any) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (int, float, np.integer, np.floating)):
        return f"{float(value):.10g}"
    return canonical(value)


def canonical_choice(choice: Mapping[str, Any]) -> dict[str, str]:
    """Canonical field names and values; a numeric PatchTST stride becomes "half" or "full"."""
    out = {canonical(k): canonical_value(v) for k, v in choice.items()}
    raw = {canonical(k): v for k, v in choice.items()}
    if "patchlen" in raw and "stride" in raw and not isinstance(raw["stride"], str):
        try:
            stride, patch = float(raw["stride"]), float(raw["patchlen"])
            out["stride"] = "half" if stride * 2 == patch else "full" if stride == patch else out["stride"]
        except (TypeError, ValueError):
            pass
    return out


def _value_hash(value: float) -> int:
    return _hash(f"{float(value):.11e}")


def _ranks01(values: np.ndarray) -> np.ndarray:
    """Average ranks (ties share their mean rank), 0 for the smallest, scaled to [0, 1]."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    cuts = np.flatnonzero(np.diff(xs) != 0) + 1
    starts, ends = np.concatenate([[0], cuts]), np.concatenate([cuts, [n]])
    ranks = np.empty(n)
    ranks[order] = np.repeat((starts + ends - 1) / 2.0, ends - starts)
    return ranks / max(n - 1, 1)


def _shape(values: np.ndarray) -> np.ndarray | None:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 20:
        return None
    q = np.quantile(v, SHAPE_GRID)
    med = np.quantile(v, 0.5)
    iqr = np.quantile(v, 0.75) - np.quantile(v, 0.25)
    return (q - med) / iqr if iqr > 0 else None


def _effects(fields: Sequence[str], index: Mapping[str, np.ndarray], means: np.ndarray) -> list[tuple[int, tuple[float, ...]]]:
    r = _ranks01(means)
    out = []
    for f in fields:
        idx = index[f]
        size = int(idx.max()) + 1
        if size < 2:
            continue
        counts = np.bincount(idx, minlength=size)
        sums = np.bincount(idx, weights=r, minlength=size)
        out.append((size, tuple(sorted(float(s / c) for s, c in zip(sums, counts) if c > 0))))
    return out


def _pack(array: np.ndarray, dtype: str) -> str:
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode()


def _unpack(text: str, dtype: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(text), dtype=dtype)


@dataclass
class TableFingerprint:
    """Rank and value fingerprints of one held-out table."""

    name: str
    n_configs: int
    fields: tuple[str, ...]
    sizes: tuple[int, ...]
    key_named: np.ndarray
    key_position: np.ndarray
    mean_rank: np.ndarray
    seed_rank: np.ndarray
    seed_owner: np.ndarray
    value_hashes: np.ndarray
    shapes: dict[str, np.ndarray]
    effects: list[tuple[int, tuple[float, ...]]]
    _named: dict[int, int] = field(init=False, repr=False)
    _position: dict[int, int] = field(init=False, repr=False)
    _seeds: list[list[int]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._named = {int(k): i for i, k in enumerate(self.key_named)}
        self._position = {int(k): i for i, k in enumerate(self.key_position)}
        self._seeds = [[] for _ in range(self.n_configs)]
        for j, owner in enumerate(self.seed_owner):
            self._seeds[int(owner)].append(j)
        self._value_set = set(int(h) for h in self.value_hashes)

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "n_configs": self.n_configs, "fields": list(self.fields), "sizes": list(self.sizes),
                "key_named": _pack(self.key_named, "<u4"), "key_position": _pack(self.key_position, "<u4"),
                "mean_rank": _pack(np.round(self.mean_rank * 65535), "<u2"),
                "seed_rank": _pack(np.round(self.seed_rank * 65535), "<u2"), "seed_owner": _pack(self.seed_owner, "<u2"),
                "value_hashes": _pack(np.sort(self.value_hashes), "<u4"),
                "shapes": {k: [round(float(x), 6) for x in v] for k, v in sorted(self.shapes.items())},
                "effects": [[size, [round(x, 6) for x in ranks]] for size, ranks in self.effects]}

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> "TableFingerprint":
        return cls(d["name"], int(d["n_configs"]), tuple(d["fields"]), tuple(d["sizes"]),
                   _unpack(d["key_named"], "<u4").astype(np.int64), _unpack(d["key_position"], "<u4").astype(np.int64),
                   _unpack(d["mean_rank"], "<u2") / 65535.0, _unpack(d["seed_rank"], "<u2") / 65535.0,
                   _unpack(d["seed_owner"], "<u2").astype(np.int64), _unpack(d["value_hashes"], "<u4").astype(np.int64),
                   {k: np.asarray(v, dtype=float) for k, v in d["shapes"].items()},
                   [(int(size), tuple(float(x) for x in ranks)) for size, ranks in d["effects"]])


def _named_key(choice: Mapping[str, str], fields: Sequence[str]) -> str | None:
    try:
        return json.dumps([choice[f] for f in fields])
    except KeyError:
        return None


def build_fingerprint(name: str, table: Table) -> TableFingerprint:
    """The fingerprint of a held-out table (built once, from validation values only)."""
    space = table.space
    fields = tuple(canonical(f) for f in space.fields)
    key_named, key_position, means, seed_values, seed_owner, hashes = [], [], [], [], [], set()
    two_means = []
    for i, cid in enumerate(space.ids):
        choice = canonical_choice(space.choices[cid])
        key_named.append(_hash(_named_key(choice, fields)))
        key_position.append(_hash("|".join(map(str, space.index_tuple(cid)))))
        values = np.array(table.values(cid))
        means.append(float(values.mean()))
        for v in values:
            seed_values.append(float(v))
            seed_owner.append(i)
            hashes.add(_value_hash(v))
        hashes.add(_value_hash(float(values.mean())))
        for a, b in itertools.combinations(range(len(values)), 2):
            two_means.append(float(values[[a, b]].mean()))
            hashes.add(_value_hash(two_means[-1]))
    means_arr, seeds_arr = np.array(means), np.array(seed_values)
    shapes = {}
    for label, values in (("mean", means_arr), ("seed", seeds_arr), ("mean2", np.array(two_means))):
        for transform in ("raw", "log"):
            if label == "mean2" and not len(values):
                continue
            x = np.log(values) if transform == "log" else values
            if transform == "log" and np.any(values <= 0):
                continue
            s = _shape(x)
            if s is not None:
                shapes[f"{label}_{transform}"] = s
    return TableFingerprint(name, len(space), fields, tuple(len(space.domains[f]) for f in space.fields),
                            np.array(key_named, dtype=np.int64), np.array(key_position, dtype=np.int64),
                            _ranks01(means_arr), _ranks01(seeds_arr), np.array(seed_owner, dtype=np.int64),
                            np.array(sorted(hashes), dtype=np.int64), shapes,
                            _effects(space.fields, space.index, means_arr))


def heldout_tables() -> dict[str, Table]:
    """The two held-out tables from the E1 ledger rows (runner.table_rows: train and validation fields only)."""
    from leaguetst.architect import runner
    from leaguetst.rl4.tables import from_patchtst_records

    out = {}
    for name, dataset in zip(HELD_OUT, ("ETTh1", "ILI")):
        out[name] = from_patchtst_records(runner.table_rows(dataset), table_id=name, dataset=dataset,
                                          source="results/ledger.jsonl (E1)", source_sha256="", tier="target")
    return out


def fingerprints_json(fingerprints: Sequence[TableFingerprint]) -> str:
    body = {"salt": SALT, "built_from": "leaguetst.architect.runner.table_rows (E1, validation values only)",
            "tables": [f.to_json() for f in fingerprints]}
    return json.dumps(body, sort_keys=True, separators=(",", ":")) + "\n"


def write_heldout_fingerprints(path: str | Path = FINGERPRINT_FILE) -> str:
    """Build the fingerprints from the ledger and write them; returns the file's sha256 (pin it in this module)."""
    text = fingerprints_json([build_fingerprint(name, t) for name, t in heldout_tables().items()])
    Path(path).write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def load_fingerprints(path: str | Path = FINGERPRINT_FILE, sha256: str | None = FINGERPRINT_SHA256) -> list[TableFingerprint]:
    """The committed fingerprints; refuses a missing file or one whose sha256 differs from the pinned digest."""
    data = Path(path).read_bytes()
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise HeldOutTableError(f"{path}: sha256 differs from the pinned digest; the guard will not run without its fingerprints")
    body = json.loads(data)
    if body.get("salt") != SALT:
        raise HeldOutTableError("fingerprint salt differs")
    return [TableFingerprint.from_json(d) for d in body["tables"]]


@dataclass
class _Candidate:
    """A table's values in the forms the value rules compare."""

    means: np.ndarray
    seeds: list[np.ndarray]
    named: list[int | None]
    position: list[int]
    sizes: tuple[int, ...]
    effects: list[tuple[int, tuple[float, ...]]]


def _candidate(table: Table, fields: Sequence[str]) -> _Candidate:
    space = table.space
    seeds = [np.array(table.values(c), dtype=float) for c in space.ids]
    means = np.array([s.mean() for s in seeds])
    named = []
    for cid in space.ids:
        key = _named_key(canonical_choice(space.choices[cid]), fields)
        named.append(_hash(key) if key is not None else None)
    position = [_hash("|".join(map(str, space.index_tuple(c)))) for c in space.ids]
    return _Candidate(means, seeds, named, position, tuple(len(space.domains[f]) for f in space.fields),
                      _effects(space.fields, space.index, means))


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = _ranks01(a), _ranks01(b)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def _matched_stats(fp: TableFingerprint, cand: _Candidate) -> dict[str, float]:
    """M1 and M2 on the configs the candidate shares with ``fp`` (by names, or by value positions)."""
    pairs_named = [(i, fp._named[k]) for i, k in enumerate(cand.named) if k is not None and k in fp._named]
    pairs_pos = []
    if cand.sizes == fp.sizes:
        pairs_pos = [(i, fp._position[k]) for i, k in enumerate(cand.position) if k in fp._position]
    pairs = max(pairs_named, pairs_pos, key=len)
    out = {"matched": float(len(pairs)), "m1_rho": 0.0, "m2_gap": 1.0}
    if len(pairs) < MIN_MATCHED:
        return out
    ci = np.array([i for i, _ in pairs])
    hi = np.array([j for _, j in pairs])
    out["m1_rho"] = _spearman(cand.means[ci], fp.mean_rank[hi])
    cand_values = np.concatenate([cand.seeds[i] for i in ci])
    owner = np.concatenate([[k] * len(cand.seeds[i]) for k, i in enumerate(ci)]).astype(int)
    held_index = [fp._seeds[j] for j in hi]
    width = max(len(idx) for idx in held_index)
    flat = np.concatenate([fp.seed_rank[idx] for idx in held_index])
    qh_flat = _ranks01(flat)
    padded = np.full((len(pairs), width), np.nan)
    start = 0
    for k, idx in enumerate(held_index):
        padded[k, :len(idx)] = qh_flat[start:start + len(idx)]
        start += len(idx)
    qc = _ranks01(cand_values)
    gaps = []
    for orientation in (qc, 1.0 - qc):
        d = np.nanmin(np.abs(padded[owner] - orientation[:, None]), axis=1)
        gaps.append(float(np.median(d)))
    out["m2_gap"] = min(gaps)
    return out


def _exact_hits(fp: TableFingerprint, cand: _Candidate) -> float:
    values = np.concatenate(cand.seeds + [cand.means])
    return float(len({round(float(v), 12) for v in values if _value_hash(v) in fp._value_set}))


def _shape_gap(fp: TableFingerprint, cand: _Candidate) -> float:
    if len(cand.means) < max(200, fp.n_configs // 2):
        return math.inf
    pooled = np.concatenate(cand.seeds)
    best = math.inf
    for values in (cand.means, pooled):
        forms = [values] + ([np.log(values)] if np.all(values > 0) else [])
        for x in forms:
            s = _shape(x)
            if s is None:
                continue
            for orientation in (s, -s[::-1]):
                for ref in fp.shapes.values():
                    best = min(best, float(np.max(np.abs(orientation - ref))))
    return best


def _effects_gap(a: list[tuple[int, tuple[float, ...]]], b: list[tuple[int, tuple[float, ...]]]) -> float:
    if sorted(s for s, _ in a) != sorted(s for s, _ in b):
        return math.inf
    best = math.inf
    for flip in (False, True):
        mine = [(s, tuple(sorted(1.0 - x for x in r)) if flip else r) for s, r in a]
        worst = 0.0
        for size in sorted({s for s, _ in mine}):
            xs = [np.array(r) for s, r in mine if s == size]
            ys = [np.array(r) for s, r in b if s == size]
            if len(xs) > 7:
                group = max(float(np.max(np.abs(x - y))) for x, y in zip(sorted(xs, key=tuple), sorted(ys, key=tuple)))
            else:
                group = min(max(float(np.max(np.abs(x - ys[j]))) for x, j in zip(xs, perm))
                            for perm in itertools.permutations(range(len(ys))))
            worst = max(worst, group)
        best = min(best, worst)
    return best


def value_report(table: Table, fingerprints: Sequence[TableFingerprint]) -> dict[str, dict[str, float]]:
    """Every value statistic of ``table`` (and of its converter input) against every fingerprint, for manifests:
    matched configs, M1 Spearman, M2 median gap, U1 exact hits, U2 shape gap, U3 rank-profile gap."""
    out = {}
    for label, candidate_table in (("table", table), ("pre_transform", table.pre_transform)):
        if candidate_table is None:
            continue
        cache: dict[tuple, _Candidate] = {}
        for fp in fingerprints:
            cand = cache.get(fp.fields) or cache.setdefault(fp.fields, _candidate(candidate_table, fp.fields))
            stats = _matched_stats(fp, cand)
            stats["u1_hits"] = _exact_hits(fp, cand)
            stats["u2_gap"] = _shape_gap(fp, cand)
            big = len(cand.means) >= max(200, fp.n_configs // 2) and len(cand.effects) >= 3
            stats["u3_gap"] = _effects_gap(cand.effects, fp.effects) if big else math.inf
            out[f"{label}:{fp.name}"] = stats
    return out


def value_reason(table: Table, fingerprints: Sequence[TableFingerprint]) -> str | None:
    """Why the values of ``table`` (or of its converter input) look like a held-out table's, or None."""
    for where, s in value_report(table, fingerprints).items():
        if s["u1_hits"] >= EXACT_HITS:
            return f"U1: {int(s['u1_hits'])} of its values equal {where}'s to 12 significant digits"
        if s["matched"] >= MIN_MATCHED and abs(s["m1_rho"]) >= RHO_MAX:
            return f"M1: its seed means rank like {where}'s on {int(s['matched'])} shared configs (Spearman {s['m1_rho']:+.4f})"
        if s["matched"] >= MIN_MATCHED and s["m2_gap"] <= SEED_DISTANCE:
            return f"M2: its seed values sit on {where}'s seed ranks (median gap {s['m2_gap']:.4f})"
        if s["u2_gap"] <= SHAPE_TOL:
            return f"U2: its value profile has the shape of {where}'s (max gap {s['u2_gap']:.4f})"
        if s["u3_gap"] <= EFFECT_TOL:
            return f"U3: its per-field rank profile matches {where}'s (max gap {s['u3_gap']:.4f})"
    return None


# Provenance.

@dataclass(frozen=True)
class ProvenanceAllowlist:
    """Registered builders and the sha256 of every registered source file."""

    sources: frozenset[str] = frozenset()
    builders: frozenset[str] = TRAINING_BUILDERS
    checkers: frozenset[str] = frozenset({WindowCorrelationCheck.name, EXTERNAL_CONTENT_CHECK})
    unstated_sources: frozenset[str] = frozenset()
    """Source files whose tables may carry an unstated metric split: HPO-B v3's only (A42.5)."""
    refused_sources: frozenset[str] = frozenset()
    """Source files refused whatever the converter does: HPO-B v3's meta-test file and its archive (A42.5, F3)."""
    held_out_tasks: frozenset[str] = frozenset()
    """Forecasting tasks of the committed split that never become training data: A43's held-out groups and the ETT2
    ablation tasks (a second line beside the Tier C builder's split check). Their tables' digests do not exist before
    A43's tables are built, so a Tier C table is refused by its task name."""

    @classmethod
    def from_manifest(cls, path: str | Path, **kwargs) -> "ProvenanceAllowlist":
        """Every 64-hex sha256 value found in a MANIFEST.json, as registered sources; those under the HPO-B v3 entry
        (UNSTATED_METRIC_ENTRY on its name or folder) also as the unstated-metric sources, except its meta-test file
        and its archive (HELD_OUT_FILE on the file's key or name), which are refused sources."""
        found: set[str] = set()
        unstated: set[str] = set()
        refused: set[str] = set()

        def walk(x: Any, hpob: bool, label: str) -> None:
            if isinstance(x, Mapping):
                hpob = hpob or any(UNSTATED_METRIC_ENTRY.search(str(x.get(k, ""))) for k in ("name", "folder"))
                label = str(x.get("name", label))
                for k, v in x.items():
                    if isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) and "sha" in str(k).lower():
                        found.add(v)
                        if hpob:
                            (refused if HELD_OUT_FILE.search(label) else unstated).add(v)
                    walk(v, hpob, str(k) if isinstance(v, Mapping) else label)
            elif isinstance(x, list):
                for v in x:
                    walk(v, hpob, label)

        walk(json.loads(Path(path).read_text()), False, "")
        return cls(sources=frozenset(found - refused), unstated_sources=frozenset(unstated),
                   refused_sources=frozenset(refused), **kwargs)

    def admits_unstated(self, table: Table) -> bool:
        """A42.5's dated flag: a table built by a registered converter from an HPO-B v3 source file."""
        prov = table.provenance
        return prov.root_builder in SOURCE_BUILDERS and prov.root_sha256 in self.unstated_sources

    def reason(self, table: Table) -> str | None:
        from leaguetst.external.rq3x_guard import is_rq3x_path

        prov = table.provenance
        if prov.tier == "target":
            return "it is a deployment target"
        rq3x = is_rq3x_path(prov.source)
        if rq3x:
            return f"its source {prov.source!r} is {rq3x} (A40 R8)"
        if prov.tier == "C" and ({table.dataset, str(table.params.get("task", ""))} & self.held_out_tasks):
            return f"task {table.dataset!r} is held out of training by the committed split (A43, A42.5)"
        if {prov.root_sha256, prov.source_sha256} & self.refused_sources:
            return f"its source {prov.source!r} is HPO-B's meta-test split or the archive holding it (A42.5)"
        if prov.builder not in self.builders or prov.root_builder not in self.builders:
            return f"builder {prov.builder!r} (root {prov.root_builder!r}) is not registered"
        if prov.root_builder in SOURCE_BUILDERS and prov.root_sha256 not in self.sources:
            return f"its source {prov.source!r} (sha256 {prov.root_sha256[:12]}) is not a registered file"
        if prov.root_builder == "generator.surrogate" and not str(table.params.get("seed", prov.source)).replace("seed:", "").lstrip("-").isdigit():
            return "a generator table must record its seed"
        if prov.tier == "C":
            check = prov.series_check or {}
            if not check.get("passed") or check.get("checker") not in self.checkers or float(check.get("threshold", 1.0)) > 0.98:
                return "a Tier C table needs a passed raw-series content check from a registered checker"
        return None


class HeldOutGuard:
    """Every training-side table passes through ``check``; see the module docstring for the rules."""

    def __init__(self, fingerprints: Sequence[TableFingerprint], allowlist: ProvenanceAllowlist,
                 series_check: WindowCorrelationCheck | None = None, allow_datasets: Iterable[str] = (),
                 allow_test_metric: bool = False, allow_unstated_metric: bool = False):
        if not fingerprints:
            raise HeldOutTableError("held-out fingerprints are mandatory; build them with write_heldout_fingerprints")
        self.fingerprints = list(fingerprints)
        self.fingerprints_sha256 = hashlib.sha256(fingerprints_json(self.fingerprints).encode()).hexdigest()
        self.allowlist = allowlist
        self.series_check = series_check
        self.allow = {canonical(d) for d in allow_datasets}
        self.allow_test_metric, self.allow_unstated_metric = allow_test_metric, allow_unstated_metric

    @classmethod
    def default(cls, allowlist: ProvenanceAllowlist, **kwargs) -> "HeldOutGuard":
        """The guard with the committed, digest-checked fingerprints."""
        guard = cls(load_fingerprints(), allowlist, **kwargs)
        guard.fingerprints_sha256 = FINGERPRINT_SHA256
        return guard

    def name_reason(self, table: Table) -> str | None:
        for text in table_texts(table):
            hit = name_hit(text)
            if hit and (hit[0] == "held_out" or canonical(table.dataset) not in self.allow):
                kind = "records the held-out" if hit[0] == "held_out" else "is a sister series of the held-out"
                return f"{text!r} names a series that {kind} {hit[1]}"
        return None

    def reason(self, table: Table) -> str | None:
        """Why ``table`` may not be used for training, or None."""
        return (self.name_reason(table) or self.allowlist.reason(table)
                or metric_reason(table, self.allow_test_metric,
                                 self.allow_unstated_metric or self.allowlist.admits_unstated(table))
                or value_reason(table, self.fingerprints))

    def check(self, tables: Iterable[Table]) -> list[str]:
        """The ids of ``tables`` if every one passes; raises HeldOutTableError on the first that does not."""
        ids = []
        for table in tables:
            reason = self.reason(table)
            if reason:
                raise HeldOutTableError(f"table {table.table_id!r} refused: {reason}")
            ids.append(table.table_id)
        return ids

    def check_series(self, name: str, values: Sequence[float], step_minutes: float) -> SeriesVerdict:
        """The raw-series check for the Tier C pipeline: a held-out name refuses at once, then the content check."""
        hit = name_hit(name)
        if hit and (hit[0] == "held_out" or canonical(name) not in self.allow):
            return SeriesVerdict(name, False, 1.0, "name", "name_rule", 0.98)
        if self.series_check is None:
            raise HeldOutTableError("no raw-series checker configured")
        return self.series_check(name, values, step_minutes)


# The training side (L1): no fingerprint in a training process.

class BundleGuard:
    """The guard a training process runs (A42.7): the name, provenance and metric rules of HeldOutGuard, and, instead
    of the value rules, the Mac's record of the full guard's pass (the bundle's guard record, read by from_bundle). A
    generator table (a Tier B surrogate this process built from its seed, or a copy of one) passes on its provenance.
    A registered copy (relabelled, antithetic, partially shuffled or subsampled) passes only when this process derived
    it from a recorded table (tables.made_here), by its root digest and registered transforms. Any other table passes
    only when its own content digest is in the record. A table that arrives from the bundle or a file never passes on
    provenance. It never opens heldout_fingerprints.json, which the training checkout does not hold."""

    def __init__(self, allowlist: ProvenanceAllowlist, passed: Iterable[str] = (), allow_datasets: Iterable[str] = (),
                 allow_test_metric: bool = False, allow_unstated_metric: bool = False,
                 record_sha256: str | None = None):
        self.allowlist, self.passed = allowlist, frozenset(passed)
        self.allow = {canonical(d) for d in allow_datasets}
        self.allow_test_metric, self.allow_unstated_metric = allow_test_metric, allow_unstated_metric
        self.record_sha256 = record_sha256

    @classmethod
    def from_bundle(cls, bundle: str | Path, allowlist: ProvenanceAllowlist, manifest: str | Path | None = None,
                    **kwargs) -> "BundleGuard":
        """The venue's guard from the training bundle's guard record (A42.23 CG29): refused when the committed manifest
        or the record is missing, when the record's sha256 differs from the manifest's entry, or when the record was
        written under other fingerprints than the committed file's."""
        path = bundle_file(bundle, GUARD_RECORD, manifest)
        data = path.read_bytes()
        body = json.loads(data)
        if body.get("fingerprints_sha256") != FINGERPRINT_SHA256:
            raise HeldOutTableError("the guard record was written under other fingerprints than the committed "
                                    "heldout_fingerprints.json")
        return cls(allowlist, (t["content_digest"] for t in body["tables"]),
                   record_sha256=hashlib.sha256(data).hexdigest(), **kwargs)

    name_reason = HeldOutGuard.name_reason

    def reason(self, table: Table) -> str | None:
        found = (self.name_reason(table) or self.allowlist.reason(table)
                 or metric_reason(table, self.allow_test_metric,
                                  self.allow_unstated_metric or self.allowlist.admits_unstated(table)))
        if found:
            return found
        prov = table.provenance
        made = made_here(table)
        if prov.root_builder == "generator.surrogate":
            if made is not None and made.generator_root:
                return None
            return ("a generator table or a copy of one passes only when this process built it from its seed; one "
                    "from the bundle or a file is refused (A42.7)")
        if prov.builder in DERIVED_BUILDERS:
            if made is None:
                return ("a registered copy passes only when this process derived it from a recorded table; one from "
                        "the bundle or a file is refused (A42.7)")
            if prov.root_digest in self.passed and prov.transforms and set(prov.transforms) <= set(DERIVED_BUILDERS):
                return None
            return "it derives from a table not in the training bundle's guard record"
        if table.content_digest() not in self.passed:
            return "its content is not in the training bundle's guard record"
        return None

    check = HeldOutGuard.check


def write_bundle_manifest(tables: Sequence[Table], guard: HeldOutGuard, path: str | Path) -> dict[str, Any]:
    """On the Mac, when the training bundle is built: the full guard (fingerprints included) on every pool table, and
    each table's guard pass recorded by content digest for BundleGuard; returns the record."""
    guard.check(tables)
    body = {"fingerprints_sha256": guard.fingerprints_sha256, "salt": SALT,
            "tables": [{"table_id": t.table_id, "content_digest": t.content_digest(), "guard": "passed"}
                       for t in tables]}
    Path(path).write_text(json.dumps(body, indent=1, sort_keys=True) + "\n")
    return body


def build_bundle_record(tables: Sequence[Table], bundle: str | Path, allowlist: ProvenanceAllowlist,
                        **kwargs) -> dict[str, Any]:
    """On the Mac, when the training bundle is built (A42.23 CG29): HeldOutGuard with the committed, digest-checked
    fingerprints over every table of the bundle built from a file (the Tier A and Tier C pool tables and V's Tier A
    tables), recorded in the bundle's guard_record.json. A generator table or a copy is refused here: Tier B ships as
    seeds and copies are derived at the venue."""
    made = [t.table_id for t in tables if t.provenance.root_builder == "generator.surrogate"
            or t.provenance.builder in DERIVED_BUILDERS]
    if made:
        raise HeldOutTableError(f"the training bundle ships file tables only; {made[:5]} are generator tables or copies")
    Path(bundle).mkdir(parents=True, exist_ok=True)
    return write_bundle_manifest(tables, HeldOutGuard.default(allowlist, **kwargs), Path(bundle) / GUARD_RECORD)


def write_bundle_files_manifest(bundle: str | Path, path: str | Path = BUNDLE_MANIFEST) -> dict[str, Any]:
    """The training bundle's manifest: sha256 of every file under the bundle (the guard record included), written to
    ``path`` for the commit before the bundle ships (A42.5)."""
    bundle = Path(bundle)
    files = {str(p.relative_to(bundle)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(bundle.rglob("*")) if p.is_file()}
    if GUARD_RECORD not in files:
        raise HeldOutTableError(f"{bundle} has no {GUARD_RECORD}; run build_bundle_record first")
    body = {"kind": "attempt4 training bundle", "files": files}
    Path(path).write_text(json.dumps(body, indent=1, sort_keys=True) + "\n")
    return body


def bundle_file(bundle: str | Path, name: str, manifest: str | Path | None = None) -> Path:
    """A training-bundle file after its sha256 matches its entry in the committed manifest; refused otherwise."""
    manifest = Path(manifest) if manifest is not None else BUNDLE_MANIFEST
    if not manifest.exists():
        raise HeldOutTableError(f"no committed training-bundle manifest ({manifest.name}); a registered run needs it")
    entry = json.loads(manifest.read_text()).get("files", {}).get(name)
    if not entry:
        raise HeldOutTableError(f"the committed training-bundle manifest lists no {name}")
    path = Path(bundle) / name
    if not path.is_file():
        raise HeldOutTableError(f"the training bundle has no {name}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry:
        raise HeldOutTableError(f"the bundle's {name} differs from its sha256 in the committed manifest")
    return path


def bundle_lists(name: str, manifest: str | Path | None = None) -> bool:
    """Whether the committed training-bundle manifest lists ``name``."""
    manifest = Path(manifest) if manifest is not None else BUNDLE_MANIFEST
    return manifest.exists() and name in json.loads(manifest.read_text()).get("files", {})
