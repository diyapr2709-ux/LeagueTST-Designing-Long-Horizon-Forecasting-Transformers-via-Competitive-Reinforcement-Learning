"""A37 re-score: E8's two-way ANOVA within each instance_norm half, recomputed from the ledger rows alone.

Written from the A37 registration (docs/PLAN.md): the rows E8 used (E1 rows of the setting with a finite
best_val_mse; the first `seeds` rows of each config in ledger order, `seeds` the smallest row count over the whole
table's configs), kept only when instance_norm has the given value; balanced two-way ANOVA of architecture (patch
length, stride level, layers, width, ff ratio) by training setting (heads, dropout, instance_norm) with seed noise
separated when seeds > 1; per field the main-effect share (variance of the marginal means over the total) with the
marginal means and counts; the architecture and setting with the lowest marginal mean. Fields are parsed from each
row's model_config, not from leaguetst's Space. Shares are also recomputed by least-squares model comparison as a
second route. Nothing from scripts/ is imported.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HEAD, ROOT, Comparer, read_ledger, sha256  # noqa: E402

ARCH = ("patch_len", "stride", "n_layers", "d_model", "ff_ratio")
SETTING = ("n_heads", "dropout", "instance_norm")
FIELDS = ("patch_len", "stride", "n_layers", "n_heads", "d_model", "ff_ratio", "dropout", "instance_norm")
TOL = 1e-9


def choices(mc: dict) -> dict:
    c = dict(mc)
    c["stride"] = "half" if mc["stride"] * 2 == mc["patch_len"] else "full"
    return c


def table_rows(rows, dataset, horizon):
    return [r for r in rows if r["item"] == "E1" and r["dataset"] == dataset and int(r["horizon"]) == horizon
            and np.isfinite(float(r["best_val_mse"]))]


def min_rows_per_config(rows):
    counts = defaultdict(int)
    for r in rows:
        counts[r["config_id"]] += 1
    return min(counts.values())


def anova(rows, half):
    whole_seeds = min_rows_per_config(rows)
    kept = [r for r in rows if bool(r["model_config"]["instance_norm"]) is half]
    assert kept, "empty half"
    assert min_rows_per_config(kept) == whole_seeds, "the half would keep a different number of seeds"
    per = defaultdict(list)
    mcs = {}
    for r in kept:
        per[r["config_id"]].append(float(r["best_val_mse"]))
        mcs[r["config_id"]] = choices(r["model_config"])
    seeds = min(len(v) for v in per.values())
    values = {c: np.array(v[:seeds]) for c, v in per.items()}
    arch_of = {c: tuple(mcs[c][f] for f in ARCH) for c in values}
    sett_of = {c: tuple(mcs[c][f] for f in SETTING) for c in values}
    archs = sorted(set(arch_of.values()))
    setts = sorted(set(sett_of.values()), key=str)
    cube = np.full((len(archs), len(setts), seeds), np.nan)
    ai = {a: i for i, a in enumerate(archs)}
    si = {s: i for i, s in enumerate(setts)}
    for c, v in values.items():
        cube[ai[arch_of[c]], si[sett_of[c]]] = v
    assert not np.isnan(cube).any(), "not a full product"
    na, ns, nr = cube.shape
    grand = cube.mean()
    cell = cube.mean(axis=2)
    am, sm = cell.mean(axis=1), cell.mean(axis=0)
    ss_a = ns * nr * ((am - grand) ** 2).sum()
    ss_s = na * nr * ((sm - grand) ** 2).sum()
    ss_cells = nr * ((cell - grand) ** 2).sum()
    ss_int = ss_cells - ss_a - ss_s
    ss_noise = ((cube - cell[:, :, None]) ** 2).sum()
    ss_total = ((cube - grand) ** 2).sum()
    out = {"configs": len(values), "architectures": na, "settings": ns, "seeds_used": nr,
           "share": {"architecture": ss_a / ss_total, "training_setting": ss_s / ss_total,
                     "interaction": ss_int / ss_total if nr > 1 else None,
                     "interaction_plus_noise": (ss_int + ss_noise) / ss_total if nr == 1 else None,
                     "seed_noise": ss_noise / ss_total if nr > 1 else None},
           "main_effects": {}, "instance_norm_half": half}
    for f in FIELDS:
        groups = defaultdict(list)
        for c, v in values.items():
            groups[str(mcs[c][f])].append(v.mean())
        means = {k: float(np.mean(v)) for k, v in groups.items()}
        counts = {k: len(v) for k, v in groups.items()}
        between = sum(counts[k] * nr * (means[k] - grand) ** 2 for k in means)
        out["main_effects"][f] = {"share": float(between / ss_total), "means": means, "counts": counts}
    out["best_architecture"] = dict(zip(ARCH, archs[int(np.argmin(am))]))
    out["best_setting"] = dict(zip(SETTING, setts[int(np.argmin(sm))]))
    # second route: least-squares model comparison on the long vector
    y = cube.reshape(-1)
    a_idx = np.repeat(np.arange(na), ns * nr)
    s_idx = np.tile(np.repeat(np.arange(ns), nr), na)
    one = np.ones((y.size, 1))
    A = (a_idx[:, None] == np.arange(na)).astype(float)
    S = (s_idx[:, None] == np.arange(ns)).astype(float)
    C = ((a_idx * ns + s_idx)[:, None] == np.arange(na * ns)).astype(float)

    def rss(X):
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ beta
        return float(res @ res)

    tot = rss(one)
    lst = {"architecture": (tot - rss(A)) / tot, "training_setting": (tot - rss(S)) / tot,
           "cells_minus_additive": ((tot - rss(C)) - (tot - rss(np.hstack([A, S])))) / tot, "noise": rss(C) / tot}
    out["lstsq"] = lst
    return out


def main() -> int:
    rows = read_ledger()
    report = {"head": HEAD, "files": {}}
    worst = 0.0
    for dataset, horizon in (("ETTh1", 336), ("ILI", 24)):
        trows = table_rows(rows, dataset, horizon)
        for half, tag in ((False, "off"), (True, "on")):
            path = ROOT / "results" / "anova" / f"{dataset}_T{horizon}_in_{tag}.json"
            rec = json.loads(path.read_text())
            mine = anova(trows, half)
            cmp = Comparer(TOL)
            cmp.check("git_hash", rec.get("git_hash"), HEAD)
            cmp.check("table", rec.get("table"), "E1")
            cmp.check("dataset", rec["dataset"], dataset)
            cmp.check("horizon", rec["horizon"], horizon)
            cmp.check("log_scale", rec["log_scale"], False)
            for k in ("configs", "architectures", "settings", "seeds_used", "instance_norm_half"):
                cmp.check(k, rec[k], mine[k])
            for k in mine["share"]:
                cmp.check(f"share.{k}", rec["share"][k], mine["share"][k])
            cmp.check("main_effects.fields", sorted(rec["main_effects"]), sorted(mine["main_effects"]))
            for f in FIELDS:
                r, m = rec["main_effects"][f], mine["main_effects"][f]
                cmp.check(f"main.{f}.share", r["share"], m["share"])
                cmp.check(f"main.{f}.levels", sorted(r["means"]), sorted(m["means"]))
                for lvl in m["means"]:
                    cmp.check(f"main.{f}.means.{lvl}", r["means"].get(lvl), m["means"][lvl])
                    cmp.check(f"main.{f}.counts.{lvl}", r["counts"].get(lvl), m["counts"][lvl])
            for f in ARCH:
                cmp.check(f"best_architecture.{f}", rec["best_architecture"][f], mine["best_architecture"][f])
            for f in SETTING:
                cmp.check(f"best_setting.{f}", rec["best_setting"][f], mine["best_setting"][f])
            # lstsq route against the file's shares
            lst = mine["lstsq"]
            cmp.check("lstsq.architecture", rec["share"]["architecture"], lst["architecture"])
            cmp.check("lstsq.training_setting", rec["share"]["training_setting"], lst["training_setting"])
            if mine["seeds_used"] == 1:
                cmp.check("lstsq.interaction_plus_noise", rec["share"]["interaction_plus_noise"],
                          lst["cells_minus_additive"] + lst["noise"])
            else:
                cmp.check("lstsq.interaction", rec["share"]["interaction"], lst["cells_minus_additive"])
                cmp.check("lstsq.seed_noise", rec["share"]["seed_noise"], lst["noise"])
            # the halves must be 74 x 16 as registered
            cmp.check("registered 74 architectures", 74, mine["architectures"])
            cmp.check("registered 16 settings", 16, mine["settings"])
            s = cmp.summary()
            s["sha256"] = sha256(path)
            s["lstsq"] = lst
            report["files"][path.name] = s
            worst = max(worst, s["max_abs_diff"])
            print(f"{path.name}: {s['values_compared']} values, max |diff| {s['max_abs_diff']:.3e}, "
                  f"mismatches {len(s['mismatches'])}")
            for m in s["mismatches"][:10]:
                print("   ", m)
    # the whole-table E8 files, recomputed the same way without the split (no instance_norm filter)
    report["whole_table"] = {}
    for dataset, horizon in (("ETTh1", 336), ("ILI", 24)):
        trows = table_rows(rows, dataset, horizon)
        rec = json.loads((ROOT / "results" / "anova" / f"{dataset}_T{horizon}.json").read_text())
        both = []
        # whole table: emulate by running the same computation with no filter
        import types
        per = defaultdict(list); mcs = {}
        for r in trows:
            per[r["config_id"]].append(float(r["best_val_mse"])); mcs[r["config_id"]] = choices(r["model_config"])
        seeds = min(len(v) for v in per.values())
        values = {c: np.array(v[:seeds]) for c, v in per.items()}
        archs = sorted({tuple(mcs[c][f] for f in ARCH) for c in values})
        setts = sorted({tuple(mcs[c][f] for f in SETTING) for c in values}, key=str)
        cube = np.full((len(archs), len(setts), seeds), np.nan)
        for c, v in values.items():
            cube[archs.index(tuple(mcs[c][f] for f in ARCH)), setts.index(tuple(mcs[c][f] for f in SETTING))] = v
        grand = cube.mean(); cell = cube.mean(axis=2); am, sm = cell.mean(axis=1), cell.mean(axis=0)
        na, ns, nr = cube.shape
        ss_a = ns * nr * ((am - grand) ** 2).sum(); ss_s = na * nr * ((sm - grand) ** 2).sum()
        ss_total = ((cube - grand) ** 2).sum()
        gaps = {"architecture": abs(rec["share"]["architecture"] - ss_a / ss_total),
                "training_setting": abs(rec["share"]["training_setting"] - ss_s / ss_total),
                "configs": rec["configs"] - len(values)}
        report["whole_table"][f"{dataset}_T{horizon}.json"] = gaps
        print(f"whole-table {dataset}_T{horizon}.json gaps {gaps}")
    report["max_abs_diff"] = worst
    report["pass"] = all(not v["mismatches"] for v in report["files"].values())
    out = Path(__file__).resolve().parent / "a37_rescore.json"
    out.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print("A37", "PASS" if report["pass"] else "FAIL", f"max |diff| {worst:.3e}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
