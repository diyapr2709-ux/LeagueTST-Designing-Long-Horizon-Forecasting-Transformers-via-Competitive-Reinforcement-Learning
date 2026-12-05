"""A38 re-score: split-half stability of the ETTh1 T=336 table, from the committed per-window files alone.

Written from the A38 registration: the 2,368 seed-2021 E1 ETTh1 T=336 rows; each row's per-window .npy must match
the ledger's perwindow_sha256 and its mean must be within 1e-4 of best_val_mse; N windows in time order;
h = floor((N - 672) / 2); first half windows 0..h-1, second half the last h windows; per config the mean over each
half; Spearman (own average ranks + own Pearson) overall and within each instance_norm half; the rank in each half of
the other half's best config (1 + number strictly below). Nothing from scripts/ is imported.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HEAD, ROOT, Comparer, read_ledger, sha256  # noqa: E402

TOL = 1e-9
GAP = 672


def avg_ranks(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x))
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def pearson(a, b):
    a = np.asarray(a, float) - np.mean(a)
    b = np.asarray(b, float) - np.mean(b)
    return float((a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum()))


def part(first, second, ids):
    b1, b2 = int(np.argmin(first)), int(np.argmin(second))
    assert (first == first[b1]).sum() == 1 and (second == second[b2]).sum() == 1, "tie at the best"
    return {"configs": len(ids), "spearman": pearson(avg_ranks(first), avg_ranks(second)),
            "best_in_first": {"config_id": ids[b1], "rank_in_second": 1 + int((second < second[b1]).sum())},
            "best_in_second": {"config_id": ids[b2], "rank_in_first": 1 + int((first < first[b2]).sum())}}


def main() -> int:
    rows = [r for r in read_ledger() if r["item"] == "E1" and r["dataset"] == "ETTh1" and int(r["horizon"]) == 336
            and int(r["seed"]) == 2021]
    ids = [r["config_id"] for r in rows]
    assert len(ids) == 2368 and len(set(ids)) == 2368, len(ids)
    assert {int(r["input_len"]) for r in rows} == {336}
    folder = ROOT / "results" / "runs" / "E1" / "ETTh1_T336_s2021" / "perwindow"
    mats, worst = [], 0.0
    bad_sha = []
    for r in rows:
        p = folder / f"{r['config_id']}.npy"
        if sha256(p) != r["perwindow_sha256"]:
            bad_sha.append(r["config_id"])
        v = np.load(p).astype(np.float64)
        worst = max(worst, abs(float(v.mean()) - float(r["best_val_mse"])))
        mats.append(v)
    assert not bad_sha, f"{len(bad_sha)} digests differ"
    assert worst <= 1e-4, worst
    m = np.stack(mats)
    n = m.shape[1]
    h = (n - GAP) // 2
    first = m[:, :h].mean(axis=1)
    second = m[:, n - h:].mean(axis=1)
    # the halves share no hour: last input hour of window h-1 is h-1+672-1 < first hour of window n-h
    assert (h - 1) + GAP - 1 < n - h, "halves share an hour"
    on = np.array([bool(r["model_config"]["instance_norm"]) for r in rows])
    mine = {"windows": n, "h": h, "gap": GAP, "first_half": [0, h - 1], "second_half": [n - h, n - 1],
            "windows_between": n - 2 * h, "worst_mean_gap": worst, "overall": part(first, second, ids),
            "within_instance_norm": {"off": part(first[~on], second[~on], [i for i, o in zip(ids, on) if not o]),
                                     "on": part(first[on], second[on], [i for i, o in zip(ids, on) if o])}}
    path = ROOT / "results" / "temporal" / "ETTh1_T336_splithalf.json"
    rec = json.loads(path.read_text())
    cmp = Comparer(TOL)
    cmp.check("git_hash", rec["git_hash"], HEAD)
    for k in ("dataset", "horizon", "seed"):
        cmp.check(k, rec[k], {"dataset": "ETTh1", "horizon": 336, "seed": 2021}[k])
    for k in ("windows", "h", "gap", "first_half", "second_half", "windows_between"):
        cmp.check(k, rec[k], mine[k])
    cmp.check("worst_mean_gap", rec["worst_mean_gap"], mine["worst_mean_gap"])
    for label, a, b in (("overall", rec["overall"], mine["overall"]),
                        ("off", rec["within_instance_norm"]["off"], mine["within_instance_norm"]["off"]),
                        ("on", rec["within_instance_norm"]["on"], mine["within_instance_norm"]["on"])):
        cmp.check(f"{label}.configs", a["configs"], b["configs"])
        cmp.check(f"{label}.spearman", a["spearman"], b["spearman"])
        for side, key in (("best_in_first", "rank_in_second"), ("best_in_second", "rank_in_first")):
            cmp.check(f"{label}.{side}.config_id", a[side]["config_id"], b[side]["config_id"])
            cmp.check(f"{label}.{side}.{key}", a[side][key], b[side][key])
    # scipy cross-check of my Spearman
    from scipy.stats import spearmanr
    cmp.check("scipy.spearman.overall", rec["overall"]["spearman"], float(spearmanr(first, second)[0]))
    s = cmp.summary()
    s.update({"sha256": sha256(path), "head": HEAD, "perwindow_files": len(rows), "digests_checked": len(rows),
              "pass": not s["mismatches"]})
    (Path(__file__).resolve().parent / "a38_rescore.json").write_text(json.dumps(s, indent=1, sort_keys=True) + "\n")
    print(f"A38 {'PASS' if s['pass'] else 'FAIL'}: {s['values_compared']} values, max |diff| {s['max_abs_diff']:.3e}, "
          f"{len(rows)} digests checked, worst mean gap {worst:.3e}")
    for x in s["mismatches"]:
        print("   ", x)
    return 0 if s["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
