"""Table files and the training bundle's table lists (A42.5, A42.7).

A table is one deterministic .npz (no pickle): value codes per config, one row per (config, draw), curves, latent
values when present, and a JSON header (fields, domains, provenance, params, content digest). ``load_table`` gives
back a tables.Table whose content digest must equal its header's. A table read from a file is never registered as
made in this process (tables.made_here), so guard.BundleGuard admits it only by its content digest in the bundle's
guard record.

The training bundle holds tables/<name>.npz for every file table, pool.json (each pool table's file, its pool source:
hpob, lcbench, pd1 or tier_c) and v.json (V's Tier A tables and its surrogate seed list). ``bundle_pool`` reads the
pool at the training venue and never opens v.json or a V file (A42.5: V is never read by a training process);
``bundle_v`` reads V for the gates. Every file is first checked against the committed bundle manifest
(guard.bundle_file).
"""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from leaguetst.rl4 import tables as T

FORMAT = "rl4-table-npz-v2"
POOL_SOURCES = ("hpob", "lcbench", "pd1", "tier_c")
"""A42.5's admitted pool sources: HPO-B v3 meta-train, LCBench, PD1 and Tier C."""


def plain(value: Any) -> Any:
    """JSON-ready Python scalars and containers (numpy scalars and tuples become Python ones and lists)."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def dumps(obj: Any) -> str:
    return json.dumps(plain(obj), sort_keys=True, separators=(",", ":"), allow_nan=True)


def _npz_bytes(arrays: Mapping[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(arrays):
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            data = io.BytesIO()
            np.lib.format.write_array(data, np.ascontiguousarray(arrays[name]), allow_pickle=False)
            zf.writestr(info, data.getvalue())
    return buf.getvalue()


def table_bytes(table: T.Table) -> bytes:
    """The table as a deterministic .npz (the same table always gives the same bytes)."""
    space = table.space
    fields = list(space.fields)
    codes = np.array([space.index_tuple(c) for c in space.ids], dtype=np.int32).reshape(len(space), len(fields))
    cols: dict[str, list] = {k: [] for k in ("config", "seed", "best", "epochs", "val_len", "val", "train_len", "train")}
    for i, cid in enumerate(space.ids):
        for seed, o in sorted(table.obs[cid].items()):
            cols["config"].append(i)
            cols["seed"].append(int(seed))
            cols["best"].append(float(o.best))
            cols["epochs"].append(int(o.epochs_run))
            cols["val_len"].append(len(o.val_curve))
            cols["val"].extend(float(v) for v in o.val_curve)
            cols["train_len"].append(len(o.train_curve))
            cols["train"].extend(float(v) for v in o.train_curve)
    meta = {"format": FORMAT, "table_id": table.table_id, "dataset": table.dataset, "fields": fields,
            "domains": [list(space.domains[f]) for f in fields], "provenance": asdict(table.provenance),
            "full_run_epochs": int(table.full_run_epochs), "has_curves": bool(table.has_curves),
            "noise_sd": float(table.noise_sd), "description": table.description, "params": table.params,
            "n_diverged": int(table.n_diverged), "content_digest": table.content_digest(),
            "has_latent": table.latent is not None}
    arrays = {"meta": np.frombuffer(dumps(meta).encode(), dtype=np.uint8), "codes": codes,
              "obs_config": np.array(cols["config"], dtype=np.int32), "obs_seed": np.array(cols["seed"], dtype=np.int64),
              "best": np.array(cols["best"], dtype=np.float64), "epochs": np.array(cols["epochs"], dtype=np.int32),
              "val_len": np.array(cols["val_len"], dtype=np.int32), "val": np.array(cols["val"], dtype=np.float64),
              "train_len": np.array(cols["train_len"], dtype=np.int32),
              "train": np.array(cols["train"], dtype=np.float64)}
    if table.latent is not None:
        arrays["latent"] = np.array([table.latent[c] for c in space.ids], dtype=np.float64)
    return _npz_bytes(arrays)


def load_table(path: str | Path, check: bool = True) -> T.Table:
    """A tables.Table from a file table_bytes wrote; refuses a file whose content digest differs from its header."""
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(bytes(arrays["meta"]).decode())
    if meta.get("format") != FORMAT:
        raise ValueError(f"{path}: not an {FORMAT} file")
    fields, domains = meta["fields"], meta["domains"]
    ids, choices = [], {}
    for row in arrays["codes"]:
        choice = {f: domains[j][int(row[j])] for j, f in enumerate(fields)}
        cid = T.config_key(choice, fields)
        ids.append(cid)
        choices[cid] = choice
    obs: dict[str, dict[int, Any]] = {cid: {} for cid in ids}
    v_end, t_end = np.cumsum(arrays["val_len"]), np.cumsum(arrays["train_len"])
    for j in range(len(arrays["best"])):
        val = arrays["val"][v_end[j] - arrays["val_len"][j]:v_end[j]]
        train = arrays["train"][t_end[j] - arrays["train_len"][j]:t_end[j]]
        obs[ids[int(arrays["obs_config"][j])]][int(arrays["obs_seed"][j])] = T.Observation(
            tuple(float(v) for v in val), tuple(float(v) for v in train), float(arrays["best"][j]),
            int(arrays["epochs"][j]))
    prov = dict(meta["provenance"])
    prov["lineage"] = tuple(prov.get("lineage") or ())
    prov["transforms"] = tuple(prov.get("transforms") or ())
    latent = ({cid: float(v) for cid, v in zip(ids, arrays["latent"])} if meta.get("has_latent") else None)
    table = T.Table(table_id=meta["table_id"], dataset=meta["dataset"], space=T.Space(fields, choices), obs=obs,
                    provenance=T.Provenance(**prov), full_run_epochs=int(meta["full_run_epochs"]),
                    has_curves=bool(meta["has_curves"]), latent=latent, noise_sd=float(meta["noise_sd"]),
                    description=meta["description"], params=dict(meta["params"]))
    table.n_diverged = int(meta["n_diverged"])
    if check and table.content_digest() != meta["content_digest"]:
        raise ValueError(f"{path}: content digest differs from its header")
    return table


def _listed(bundle: str | Path, name: str, manifest: str | Path | None) -> dict:
    from leaguetst.rl4.guard import bundle_file, bundle_lists

    if not bundle_lists(name, manifest):
        return {"tables": []}
    return json.loads(bundle_file(bundle, name, manifest).read_text())


def bundle_pool(bundle: str | Path, manifest: str | Path | None = None) -> list[T.Table]:
    """The training bundle's pool tables, each file checked against the committed manifest, each carrying its pool
    source in params["pool_source"]; v.json and V's files are never opened."""
    from leaguetst.rl4.guard import HeldOutTableError, bundle_file

    pool = []
    for row in _listed(bundle, "pool.json", manifest)["tables"]:
        if row.get("source") not in POOL_SOURCES:
            raise HeldOutTableError(f"pool table {row.get('file')} names no admitted pool source")
        table = load_table(bundle_file(bundle, row["file"], manifest))
        table.params["pool_source"] = row["source"]
        pool.append(table)
    return pool


def bundle_v(bundle: str | Path, manifest: str | Path | None = None) -> tuple[list[T.Table], dict]:
    """V's Tier A tables (HPO-B v3 meta-validation) and v.json's body, for the gates only."""
    from leaguetst.rl4.guard import bundle_file

    body = _listed(bundle, "v.json", manifest)
    return [load_table(bundle_file(bundle, row["file"], manifest)) for row in body["tables"]], body
