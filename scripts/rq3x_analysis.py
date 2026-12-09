"""A40 (RQ3X): per-family and across-family statistics of one stage; writes results/rq3x/rq3x_<stage>.json once.

Per family (A40, Per family):
1. PatchTST/42 contrast on validation from the records, over the seeds complete in both arms: d = mean over seed
   pairs of (on minus off), r = d / mean of off; leaguetst.eval.stats.endpoint_bootstrap on the records' per-window
   validation files (SHA-256 checked; blocks L + T; 4,000 resamples; seed 0; 95% percentile; windows resampled in
   blocks shared by both arms, seeds per arm), flagged as a rotation when the segment has no more windows than L + T;
   exact two-sided sign-flip permutation over the seed pairs. Positive d means off lower.
2. Twin table (validation, one seed, 30-epoch cap): scripts/anova.py's balanced computation (instance_norm
   main-effect share and the value at its lower marginal mean); the share of the 148 twin pairs with off lower; the
   median paired difference (on minus off); the share of pairs with |on - off| above sqrt(2) x the yardstick's pooled
   seed SD; per instance_norm half, the share of runs whose best epoch is the 30-epoch cap.
3. Yardstick: pooled seed SD over the 32 configs (ddof 1 per config, root mean of the variances) and over the 16
   twin differences.
4. Later segment, unless refused, from scripts/rq3x_later.py's CPU scores (validation re-scored on the same path):
   PatchTST/42's d, r, interval and sign on the later segment; sign agreement (a zero counts as disagreement);
   validation-to-later Spearman over the configs and within each instance_norm half; top-10% overlap (30 lowest on
   each, ties by config id); the later rank (1 is best) of the validation-best config, overall and within each half;
   the share of twin pairs with off lower on the later segment; the same on later-1 and later-2 (descriptive).
5. Shift (descriptive moderator, training rows only): mean over channels of |mean of the last fifth minus mean of the
   first fifth of the training rows| in training-SD units.
6. Validation split-half (A38's construction on the CPU validation arrays): Spearman between the two halves'
   per-config means over the configs and within each instance_norm half. Descriptive; never set beside ETTh1's A38.

Across families (unit = family; counted families only; exchange_fx is a control and never counted):
1. A, the counted families with a later reading whose validation sign holds on the later segment, out of n_L; exact
   two-sided sign test against 1/2 and a Clopper-Pearson 95% interval; beside it (descriptive) the agreement count
   among families whose validation sign-flip p is at most 0.05 and among the others. Stage train's A is interim and
   labelled "training-side families only"; stage heldout's is the registered primary over all counted families.
2. Secondary, descriptive: families with d above 0; intervals above, below or including 0; exact two-sided sign test;
   exact two-sided Wilcoxon signed-rank on r.
3. Not registered and not run: a hierarchical model.
4. Descriptive, one point per family, and a two-sided Spearman (exact permutation p) between shift and r.
5. No MSE is pooled or averaged across families.

Refusals are printed with their reasons. Any input whose digest differs from families.json, the specs or the ledger
rows stops the script before anything is written.

    .venv/bin/python scripts/rq3x_analysis.py --stage train --runs XT=results/runs/XT ...
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from leaguetst.eval.stats import endpoint_bootstrap  # noqa: E402
from leaguetst.external import rq3x_config as rc  # noqa: E402
from leaguetst.external import rq3x_records as rr  # noqa: E402
from leaguetst.external.tasks import MANIFEST_NAME, load_task_values  # noqa: E402
from leaguetst.utils import sha256_file  # noqa: E402

TRAIN_LABEL = "training-side families only"


class InputDigestError(SystemExit):
    """An input's digest differs from families.json, the specs or the ledger rows: nothing is written."""


# ------------------------------------------------------------------------------------------- exact statistics

def sign_test(k: int, n: int) -> float:
    """Exact two-sided sign test of k successes in n against 1/2: twice the smaller tail, at most 1."""
    if n < 1:
        return float("nan")
    lower = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    upper = sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return min(1.0, 2.0 * min(lower, upper))


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Clopper-Pearson interval for k of n."""
    if n < 1:
        return float("nan"), float("nan")
    alpha = 1.0 - level
    low = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return low, high


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks 1..n with ties sharing their mean rank."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values))
    sorted_values = values[order]
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and sorted_values[j + 1] == sorted_values[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def wilcoxon_exact(x: list[float]) -> dict[str, Any]:
    """Exact two-sided Wilcoxon signed-rank test (zeros dropped and counted; tied |x| share mean ranks).

    The null distribution of W+ comes from all 2^n sign assignments of the ranks; p is twice the smaller tail, at most 1.
    """
    values = np.asarray([v for v in x if v != 0.0], dtype=np.float64)
    zeros = len(x) - len(values)
    n = len(values)
    if n == 0:
        return {"n": 0, "zeros": zeros, "w_plus": None, "w": None, "p": float("nan")}
    ranks = average_ranks(np.abs(values))
    w_plus = float(ranks[values > 0].sum())
    totals = np.array([sum(r for r, s in zip(ranks, signs) if s) for signs in itertools.product((0, 1), repeat=n)])
    eps = 1e-9
    lower = float(np.mean(totals <= w_plus + eps))
    upper = float(np.mean(totals >= w_plus - eps))
    return {"n": n, "zeros": zeros, "w_plus": w_plus, "w": float(min(w_plus, ranks.sum() - w_plus)),
            "p": min(1.0, 2.0 * min(lower, upper))}


def sign_flip(diffs: list[float]) -> float:
    """Exact two-sided sign-flip permutation p of the mean paired difference (2^n relabellings)."""
    d = np.asarray(diffs, dtype=np.float64)
    if len(d) == 0:
        return float("nan")
    observed = abs(d.mean())
    flips = np.array(list(itertools.product((1.0, -1.0), repeat=len(d))))
    stats = np.abs((flips * d[None, :]).mean(axis=1))
    return float(np.mean(stats >= observed - 1e-12 * max(1.0, observed)))


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman's rho: Pearson correlation of average ranks."""
    rx, ry = average_ranks(np.asarray(x, dtype=np.float64)), average_ranks(np.asarray(y, dtype=np.float64))
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def spearman_exact(x: list[float], y: list[float]) -> dict[str, Any]:
    """Two-sided Spearman with an exact permutation p over all n! orderings (n <= 9)."""
    n = len(x)
    if n < 3 or n > 9:
        return {"n": n, "rho": spearman(np.array(x), np.array(y)) if n >= 2 else float("nan"), "p": float("nan")}
    rho = spearman(np.array(x), np.array(y))
    if not math.isfinite(rho):
        return {"n": n, "rho": rho, "p": float("nan")}
    rx = average_ranks(np.asarray(x, dtype=np.float64))
    ry = average_ranks(np.asarray(y, dtype=np.float64))
    count = total = 0
    for perm in itertools.permutations(range(n)):
        r = float(np.corrcoef(rx, ry[list(perm)])[0, 1])
        count += abs(r) >= abs(rho) - 1e-12
        total += 1
    return {"n": n, "rho": rho, "p": count / total}


def power_statement(n: int) -> str:
    """A40's power statement for an exact two-sided sign test at n families (exact combinatorics)."""
    if n < 1:
        return "no family"
    smallest = sign_test(n, n)
    if smallest < 0.05:
        return f"at {n} families only {n} of {n} gives p below 0.05 (p {smallest:.4f})" if sign_test(n - 1, n) >= 0.05 \
            else f"at {n} families p below 0.05 needs a count far from {n / 2}"
    return f"at {n} families no outcome reaches 0.05 (smallest p {smallest:.4f})"


def sign_of(value: float) -> int:
    return 0 if value == 0 or not math.isfinite(value) else (1 if value > 0 else -1)


def interval_class(low: float, high: float) -> str:
    return "above 0" if low > 0 else ("below 0" if high < 0 else "includes 0")


# ------------------------------------------------------------------------------------------------- per family

def load_array(path: str, digest: str) -> np.ndarray:
    """A per-window array whose SHA-256 must be the recorded one; otherwise nothing is written."""
    if not Path(path).is_file() or sha256_file(path) != digest:
        raise InputDigestError(f"{path}: SHA-256 differs from its record or ledger row; nothing written")
    return np.load(path, allow_pickle=False).astype(np.float64)


def contrast(on: dict[int, float], off: dict[int, float], on_pw: dict[int, np.ndarray], off_pw: dict[int, np.ndarray],
             input_len: int, horizon: int, stats: dict[str, Any]) -> dict[str, Any]:
    """d, r, the window-block interval, the sign-flip p and the sign, over the seeds complete in both arms."""
    seeds = sorted(set(on) & set(off))
    diffs = [on[s] - off[s] for s in seeds]
    d = float(np.mean(diffs))
    mean_off = float(np.mean([off[s] for s in seeds]))
    a = {horizon: np.stack([on_pw[s] for s in seeds])}
    b = {horizon: np.stack([off_pw[s] for s in seeds])}
    block = input_len + horizon
    boot = endpoint_bootstrap(a, b, {horizon: block}, n_resamples=int(stats["n_resamples"]), level=float(stats["level"]),
                              seed=int(stats["seed"]))
    windows = int(a[horizon].shape[1])
    return {"pairs": len(seeds), "seeds": seeds, "d": d, "r": d / mean_off if mean_off else float("nan"),
            "low": boot["low"], "high": boot["high"], "interval": interval_class(boot["low"], boot["high"]),
            "bootstrap_diff": boot["diff"], "windows": windows, "rotation": windows <= block,
            "rotation_note": ("the segment has no more windows than L + T: the window resample is a rotation and the "
                              "interval carries seed variance only") if windows <= block else "",
            "sign_flip_p": sign_flip(diffs), "sign": sign_of(d), "off_lower": d > 0}


def yardstick_item(values: dict[tuple[str, int], float], pairs: list[tuple[str, str]], seeds: list[int]) -> dict[str, Any]:
    """Pooled seed SD over the configs (ddof 1, root mean of variances) and over the twin differences."""
    configs = sorted({c for c, _ in values})
    var_c = [np.var([values[(c, s)] for s in seeds], ddof=1) for c in configs]
    var_d = [np.var([values[(on, s)] - values[(off, s)] for s in seeds], ddof=1) for on, off in pairs]
    return {"configs": len(configs), "twin_pairs": len(pairs), "seeds": seeds,
            "pooled_sd": float(math.sqrt(np.mean(var_c))), "pooled_sd_twin_diff": float(math.sqrt(np.mean(var_d)))}


def twin_item(rows: dict[str, dict[str, Any]], dataset: str, horizon: int, cap: int, sd: float | None) -> dict[str, Any]:
    """Item 2 on the 296 records: ANOVA share, twin shares, median difference, threshold share, cap share per half."""
    import anova

    result = anova.compute(list(rows.values()), dataset, horizon)
    effect = result["main_effects"]["instance_norm"]
    pairs = rr.twin_pairs(rows)
    diffs = np.array([rows[on]["best_val_mse"] - rows[off]["best_val_mse"] for on, off in pairs])
    out = {"anova_instance_norm_share": effect["share"], "lower_mean_instance_norm": min(effect["means"], key=effect["means"].get),
           "twin_pairs": len(pairs), "share_off_lower": float(np.mean(diffs > 0)), "median_on_minus_off": float(np.median(diffs)),
           "cap": cap}
    for label, flag in (("on", True), ("off", False)):
        half = [r for r in rows.values() if bool(r["model_config"]["instance_norm"]) is flag]
        out[f"cap_share_{label}"] = float(np.mean([int(r["best_epoch"]) == cap for r in half]))
    if sd is not None:
        out["share_above_threshold"] = float(np.mean(np.abs(diffs) > math.sqrt(2.0) * sd))
        out["threshold"] = math.sqrt(2.0) * sd
    else:
        out["share_above_threshold"] = None
        out["threshold_refused"] = "the yardstick is refused"
    return out


def lowest(values: dict[str, float], n: int) -> list[str]:
    """The n configs with the lowest values, ties by config id."""
    return [c for c, _ in sorted(values.items(), key=lambda kv: (kv[1], kv[0]))[:n]]


def best_rank(val: dict[str, float], later: dict[str, float]) -> dict[str, Any]:
    """The later rank (1 is best) of the validation-best config (ties by config id)."""
    best = lowest(val, 1)[0]
    return {"config_id": best, "rank": 1 + sum(v < later[best] for v in later.values()), "of": len(later)}


def table_later(val: dict[str, float], later: dict[str, float], norm: dict[str, bool], pairs: list[tuple[str, str]],
                top_n: int) -> dict[str, Any]:
    """Item 4's table statistics on one later segment (whole or a half) over the configs that pass item 4."""
    ids = sorted(later)
    out = {"configs": len(ids), "spearman": spearman(np.array([val[c] for c in ids]), np.array([later[c] for c in ids])),
           "top_overlap": len(set(lowest({c: val[c] for c in ids}, top_n)) & set(lowest(later, top_n))) / top_n,
           "validation_best": best_rank({c: val[c] for c in ids}, later), "within": {}}
    for label, flag in (("on", True), ("off", False)):
        half = [c for c in ids if norm[c] is flag]
        if len(half) >= 2:
            out["within"][label] = {"configs": len(half), "spearman": spearman(np.array([val[c] for c in half]),
                                                                                np.array([later[c] for c in half])),
                                    "validation_best": best_rank({c: val[c] for c in half}, {c: later[c] for c in half})}
    both = [(on, off) for on, off in pairs if on in later and off in later]
    out["twin_pairs"] = len(both)
    out["share_off_lower"] = float(np.mean([later[on] > later[off] for on, off in both])) if both else None
    return out


def shift_statistic(train: np.ndarray) -> float:
    """Mean over channels of |mean(last fifth) - mean(first fifth)| of the training rows, in training-SD units."""
    fifth = len(train) // 5
    if fifth < 1:
        return float("nan")
    sd = train.std(axis=0)
    sd = np.where(sd == 0.0, 1.0, sd)
    return float(np.mean(np.abs(train[-fifth:].mean(axis=0) - train[:fifth].mean(axis=0)) / sd))


def split_half_item(matrix: np.ndarray, ids: list[str], norm_on: np.ndarray, gap: int) -> dict[str, Any]:
    """A38's construction (h = floor((N - gap) / 2), first and last h windows): Spearman of the half-means."""
    n = matrix.shape[1]
    h = (n - gap) // 2
    if h < 1:
        return {"refused": f"{n} validation windows leave no split halves with a gap of L + T = {gap}", "windows": n}
    first, second = matrix[:, :h].mean(axis=1), matrix[:, n - h:].mean(axis=1)
    out = {"windows": n, "gap": gap, "h": h, "configs": len(ids), "spearman": spearman(first, second), "within": {}}
    for label, mask in (("on", norm_on), ("off", ~norm_on)):
        keep = np.flatnonzero(mask)
        if keep.size >= 2:
            out["within"][label] = {"configs": int(keep.size), "spearman": spearman(first[keep], second[keep])}
    return out


def pt42_later(doc: dict[str, Any], input_len: int, horizon: int, stats: dict[str, Any], min_pairs: int,
               min_half: int) -> dict[str, Any]:
    """Item 4's PatchTST/42 contrast on the later segment, over the seed pairs whose checkpoints pass item 4."""
    passing = {(c["config_id"], c["seed"]): c for c in doc["checkpoints"]
               if c["kind"] == "pt42" and c.get("usable") and c.get("checkpoint_ok") and c.get("within_tolerance")
               and "later_mse" in c}
    keys = sorted({c for c, _ in passing})
    on_key = next((k for k in keys if k.endswith("_in1")), None)
    off_key = next((k for k in keys if k.endswith("_in0")), None)
    seeds = sorted(s for (c, s) in passing if c == on_key and (off_key, s) in passing) if on_key and off_key else []
    if len(seeds) < min_pairs:
        return {"refused": f"{len(seeds)} PatchTST/42 seed pairs pass item 4, fewer than {min_pairs}", "pairs": len(seeds)}
    on = {s: passing[(on_key, s)] for s in seeds}
    off = {s: passing[(off_key, s)] for s in seeds}
    val = contrast({s: on[s]["cpu_val_mse"] for s in seeds}, {s: off[s]["cpu_val_mse"] for s in seeds},
                   {s: load_array(on[s]["val_array"]["path"], on[s]["val_array"]["sha256"]) for s in seeds},
                   {s: load_array(off[s]["val_array"]["path"], off[s]["val_array"]["sha256"]) for s in seeds},
                   input_len, horizon, stats)
    later_pw_on = {s: load_array(on[s]["later_array"]["path"], on[s]["later_array"]["sha256"]) for s in seeds}
    later_pw_off = {s: load_array(off[s]["later_array"]["path"], off[s]["later_array"]["sha256"]) for s in seeds}
    later = contrast({s: on[s]["later_mse"] for s in seeds}, {s: off[s]["later_mse"] for s in seeds}, later_pw_on,
                     later_pw_off, input_len, horizon, stats)
    out = {"pairs": len(seeds), "validation_cpu": val, "later": later,
           "agreement": val["sign"] != 0 and val["sign"] == later["sign"], "halves": {}}
    counts = doc["later"].get("half_windows", {})
    ranges = doc["later"].get("halves", {})
    for half in ("later_1", "later_2"):
        if counts.get(half, 0) < min_half:
            out["halves"][half] = {"refused": f"{counts.get(half, 0)} windows, fewer than {min_half}"}
            continue
        first, last = ranges[half]
        index = np.arange(first, last + 1)
        if len(index) != counts[half]:
            raise InputDigestError(f"{half}: the scorer's window range and count disagree; nothing written")
        part = contrast({s: on[s][f"{half}_mse"] for s in seeds}, {s: off[s][f"{half}_mse"] for s in seeds},
                        {s: later_pw_on[s][index] for s in seeds}, {s: later_pw_off[s][index] for s in seeds},
                        input_len, horizon, stats)
        part["agreement"] = val["sign"] != 0 and val["sign"] == part["sign"]
        part["descriptive"] = True
        out["halves"][half] = part
    return out


def later_item(doc: dict[str, Any] | None, twin_ok: bool, rq3x: dict[str, Any], input_len: int, horizon: int
               ) -> dict[str, Any]:
    """Item 4, unless refused (Refusals, item 2)."""
    if doc is None:
        return {"refused": "no scorer output (scripts/rq3x_later.py) for this task"}
    if not doc["later"].get("read"):
        return {"refused": f"later reading refused: {doc['later'].get('refused', 'not read')}"}
    refusals = rq3x["refusals"]
    stats = rq3x["statistics"]["bootstrap"]
    min_half = int(rq3x["later"]["min_windows_per_half"])
    out: dict[str, Any] = {"rows": doc["later"]["rows"], "windows": doc["later"]["windows"],
                           "half_windows": doc["later"].get("half_windows", {})}
    out["pt42"] = pt42_later(doc, input_len, horizon, stats, int(refusals["min_pt42_pairs"]), min_half)
    table = [c for c in doc["checkpoints"] if c["kind"] == "table"]
    fails = [c for c in table if c.get("usable") and not (c.get("checkpoint_ok") and c.get("within_tolerance"))]
    out["table_checkpoints_failing_item4"] = len(fails)
    if not twin_ok:
        out["table"] = {"refused": "twin items refused (a config is missing or unusable)"}
    elif len(fails) > int(refusals["max_failed_table_checkpoints"]):
        out["table"] = {"refused": f"{len(fails)} of 296 table checkpoints fail item 4, more than "
                                   f"{refusals['max_failed_table_checkpoints']}"}
    else:
        passing = [c for c in table if c.get("usable") and c.get("checkpoint_ok") and c.get("within_tolerance")
                   and "later_mse" in c]
        val = {c["config_id"]: c["cpu_val_mse"] for c in passing}
        from leaguetst.search import configs_by_id

        configs = configs_by_id()
        norm = {c: bool(configs[c].instance_norm) for c in val}
        pairs = rr.twin_pairs(rr.subset_ids("s296"))
        top_n = int(rq3x["statistics"]["top_n"])
        out["table"] = {"whole": table_later(val, {c["config_id"]: c["later_mse"] for c in passing}, norm, pairs, top_n)}
        for half in ("later_1", "later_2"):
            if out["half_windows"].get(half, 0) < min_half:
                out["table"][half] = {"refused": f"{out['half_windows'].get(half, 0)} windows, fewer than {min_half}"}
            else:
                out["table"][half] = table_later(val, {c["config_id"]: c[f"{half}_mse"] for c in passing}, norm, pairs,
                                                 top_n)
    return out


SCORER_KEYS = ("item", "checkpoint_sha256", "best_val_mse")


def check_scorer_doc(doc: dict[str, Any], checkpoints: list[dict[str, Any]], specs: dict[str, dict[str, Any]],
                     task: str) -> None:
    """Refusals, item 5 (code verifier F8): the scorer's rows and spec digests must be the current ones."""
    recorded = {k[len("specs/"):]: v for k, v in doc.get("inputs_sha256", {}).items() if k.startswith("specs/")}
    current = {name: s["_sha256"] for name, s in specs.items()}
    pinning = {name for name, s in specs.items() if task in s.get("tasks", {})}
    changed = sorted(n for n, digest in recorded.items() if current.get(n) != digest)
    unseen = sorted(pinning - set(recorded))
    if changed or unseen:
        raise InputDigestError(f"{task}: specs changed since scoring ({changed}) or are new ({unseen}); nothing written")
    now = {(c["kind"], c["config_id"], int(c["seed"])): c for c in checkpoints}
    then = {(c["kind"], c["config_id"], int(c["seed"])): c for c in doc["checkpoints"]}
    if set(now) != set(then):
        raise InputDigestError(f"{task}: the scorer's checkpoints are not the current ones; nothing written")
    for key, c in now.items():
        old = then[key]
        if bool(old.get("usable")) != bool(c["usable"]):
            raise InputDigestError(f"{task} {key}: usable now {c['usable']}, at scoring {old.get('usable')}; nothing written")
        if c["usable"]:
            row = c["row"]
            if old.get("item") != c["item"] or old.get("checkpoint_sha256") != row["checkpoint_sha256"] or \
                    old.get("best_val_mse") != float(row["best_val_mse"]):
                raise InputDigestError(f"{task} {key}: the scorer's record differs from the current one; nothing written")


def family(group: str, entry: dict[str, Any], *, rq3x: dict[str, Any], records: rr.Records,
           specs: dict[str, dict[str, Any]], tasks_root: Path, later_doc: dict[str, Any] | None,
           root: Path) -> dict[str, Any]:
    """Every per-family item of one family (A40, Per family 1 to 6), with its refusals."""
    task = entry["task"]
    spec_list = list(specs.values())
    try:
        manifest_sha256, _ = rr.manifest_digest(spec_list, task)
    except ValueError as error:
        raise InputDigestError(f"{task}: {error}; nothing written") from error
    if sha256_file(tasks_root / task / MANIFEST_NAME) != manifest_sha256:
        raise InputDigestError(f"{task}: the task folder's manifest differs from the one the specs pin; nothing written")
    spec_task = next(s["tasks"][task] for s in spec_list if task in s.get("tasks", {}))
    input_len, horizon = int(spec_task["input_len"]), int(spec_task["horizon"])
    checkpoints, notes = rr.family_checkpoints(records, task, spec_task, manifest_sha256, rq3x, root)
    if later_doc is None:
        raise InputDigestError(f"{task}: no scorer output (results/rq3x/later/{task}.json); nothing written")
    check_scorer_doc(later_doc, checkpoints, specs, task)
    refusals: list[str] = []
    out: dict[str, Any] = {"group": group, "task": task, "role": entry["role"], "side": entry["side"],
                           "shape": spec_task["shape"], "input_len": input_len, "horizon": horizon,
                           "xt_pilot_used": notes["xt_pilot_used"], "determinism_xt_vs_pilot": notes["determinism"]}
    stats = rq3x["statistics"]["bootstrap"]

    # 1. PatchTST/42 on validation, from the records.
    pt = {(c["config_id"], c["seed"]): c for c in checkpoints if c["kind"] == "pt42"}
    on_key, off_key = rq3x["runs"]["pt42"]["keys"][spec_task["shape"]]
    seeds = [s for s in rq3x["runs"]["pt42"]["seeds"] if pt[(on_key, s)]["usable"] and pt[(off_key, s)]["usable"]]
    unusable = [f"{k} s{s}: {c['reason']}" for (k, s), c in pt.items() if not c["usable"]]
    if len(seeds) < int(rq3x["refusals"]["min_pt42_pairs"]):
        out["pt42"] = {"refused": f"{len(seeds)} seed pairs complete, fewer than {rq3x['refusals']['min_pt42_pairs']} "
                                  "(rule 6); the family is not counted", "unusable": unusable}
        refusals.append(out["pt42"]["refused"])
    else:
        def pw(c: dict[str, Any]) -> np.ndarray:
            return load_array(c["perwindow"], c["row"]["perwindow_sha256"])

        out["pt42"] = contrast({s: float(pt[(on_key, s)]["row"]["best_val_mse"]) for s in seeds},
                               {s: float(pt[(off_key, s)]["row"]["best_val_mse"]) for s in seeds},
                               {s: pw(pt[(on_key, s)]) for s in seeds}, {s: pw(pt[(off_key, s)]) for s in seeds},
                               input_len, horizon, stats)
        out["pt42"]["unusable"] = unusable
        history_best = {}
        for s in seeds:
            for key in (on_key, off_key):
                curve = json.loads(Path(pt[(key, s)]["record_path"]).read_text(encoding="utf-8"))["history"]
                history_best[f"{key}_s{s}"] = min(h["val_mse"] for h in curve[:30])
        out["pt42"]["best_in_epochs_1_to_30"] = history_best

    # 3. Yardstick (its seed 2021 from the twin table).
    table = {c["config_id"]: c for c in checkpoints if c["kind"] == "table"}
    yard = rr.yardstick_checkpoints(records, task, spec_task, manifest_sha256, rq3x)
    ids = rq3x["runs"]["yardstick"]["config_ids"]
    values: dict[tuple[str, int], float] = {}
    missing = []
    for c in yard + [dict(table[i], seed=int(rq3x["runs"]["twin_table"]["seed"])) for i in ids]:
        if c["usable"]:
            values[(c["config_id"], int(c["seed"]))] = float(c["row"]["best_val_mse"])
        else:
            missing.append(f"{c['config_id']} s{c['seed']}: {c['reason']}")
    yard_seeds = [int(rq3x["runs"]["twin_table"]["seed"])] + [int(s) for s in rq3x["runs"]["yardstick"]["seeds"]]
    if missing:
        out["yardstick"] = {"refused": f"{len(missing)} of {len(ids) * len(yard_seeds)} yardstick records missing or "
                                       "unusable", "missing": missing[:20]}
        refusals.append(out["yardstick"]["refused"])
        sd = None
    else:
        out["yardstick"] = yardstick_item(values, rr.twin_pairs(ids), yard_seeds)
        sd = out["yardstick"]["pooled_sd"]

    # 2. Twin table.
    bad = [f"{c}: {v['reason']}" for c, v in table.items() if not v["usable"]]
    twin_ok = not bad
    if bad:
        out["twin"] = {"refused": f"{len(bad)} of 296 configs missing or unusable after the one relaunch", "missing": bad[:20]}
        refusals.append(out["twin"]["refused"])
    else:
        out["twin"] = twin_item({c: v["row"] for c, v in table.items()}, task, horizon,
                                int(rq3x["runs"]["twin_table"]["epochs"]), sd)
        out["twin"]["items_by_record"] = {i: sum(v["item"] == i for v in table.values()) for i in rr.TABLE_ITEMS}

    # 4. Later segment.
    out["later"] = later_item(later_doc, twin_ok, rq3x, input_len, horizon)
    lpt = out["later"].get("pt42", {}) if "refused" not in out["later"] else {}
    if "validation_cpu" in lpt and "sign" in out["pt42"]:
        # Code verifier, ruling 3: item 1's record sign beside item 4's CPU sign, flagged when they differ.
        lpt["validation_record_sign"] = out["pt42"]["sign"]
        lpt["record_and_cpu_signs_differ"] = out["pt42"]["sign"] != lpt["validation_cpu"]["sign"]
    if "refused" in out["later"]:
        refusals.append(out["later"]["refused"])
    elif "refused" in out["later"].get("pt42", {}):
        refusals.append("later contrast: " + out["later"]["pt42"]["refused"])

    # 5. Shift, on the training rows only.
    manifest, raw = load_task_values(tasks_root / task)
    out["shift"] = shift_statistic(raw[: int(manifest["train_end"])])

    # 6. Validation split-half on the CPU validation arrays.
    if later_doc is None:
        out["split_half"] = {"refused": "no scorer output, so no CPU validation arrays"}
    else:
        rows = [c for c in later_doc["checkpoints"] if c["kind"] == "table" and c.get("val_array")]
        if len(rows) < 4:
            out["split_half"] = {"refused": f"{len(rows)} CPU validation arrays"}
        else:
            from leaguetst.search import configs_by_id

            configs = configs_by_id()
            matrix = np.stack([load_array(c["val_array"]["path"], c["val_array"]["sha256"]) for c in rows])
            norm_on = np.array([bool(configs[c["config_id"]].instance_norm) for c in rows])
            out["split_half"] = split_half_item(matrix, [c["config_id"] for c in rows], norm_on, input_len + horizon)
    out["refusals"] = refusals
    out["counted"] = entry["role"] == "counted" and "refused" not in out["pt42"]
    return out


# ------------------------------------------------------------------------------------------------ across families

def across(per_family: dict[str, dict[str, Any]], label: str, split_p: float) -> dict[str, Any]:
    """A40, Across families 1, 2 and 4, over counted families (never exchange_fx)."""
    counted = {g: f for g, f in per_family.items() if f.get("counted")}
    with_later = {g: f for g, f in counted.items() if "refused" not in f["later"] and "refused" not in f["later"]["pt42"]}
    n_l = len(with_later)
    a = sum(bool(f["later"]["pt42"]["agreement"]) for f in with_later.values())
    low, high = clopper_pearson(a, n_l)
    strong = [g for g, f in with_later.items() if f["pt42"]["sign_flip_p"] <= split_p]
    primary = {"label": label, "a": a, "n_l": n_l, "families": sorted(with_later), "sign_test_p": sign_test(a, n_l),
               "clopper_pearson_95": [low, high], "power": power_statement(n_l),
               "beside_a": {"validation_sign_flip_p_at_most": split_p,
                            "agree_among_strong": sum(bool(with_later[g]["later"]["pt42"]["agreement"]) for g in strong),
                            "strong": len(strong),
                            "agree_among_others": a - sum(bool(with_later[g]["later"]["pt42"]["agreement"]) for g in strong),
                            "others": n_l - len(strong), "descriptive": True}}
    n = len(counted)
    k = sum(f["pt42"]["d"] > 0 for f in counted.values())
    classes = [f["pt42"]["interval"] for f in counted.values()]
    secondary = {"label": label, "descriptive": True, "n": n, "families": sorted(counted), "d_above_0": k,
                 "intervals_above_0": classes.count("above 0"), "intervals_below_0": classes.count("below 0"),
                 "intervals_include_0": classes.count("includes 0"), "sign_test_p": sign_test(k, n),
                 "power": power_statement(n), "wilcoxon_r": wilcoxon_exact([f["pt42"]["r"] for f in counted.values()])}
    points = {}
    for g, f in sorted(counted.items()):
        whole = (f["later"].get("table") or {}).get("whole") if "refused" not in f["later"] else None
        points[g] = {"task": f["task"], "instance_norm_share": (f["twin"] or {}).get("anova_instance_norm_share"),
                     "twin_share_off_lower": (f["twin"] or {}).get("share_off_lower"),
                     "spearman_val_later": whole["spearman"] if whole else None,
                     "top10_overlap": whole["top_overlap"] if whole else None,
                     "later_rank_of_validation_best": whole["validation_best"]["rank"] if whole else None,
                     "split_half_spearman": f["split_half"].get("spearman"), "shift": f["shift"], "r": f["pt42"]["r"]}
    moderator = spearman_exact([p["shift"] for p in points.values()], [p["r"] for p in points.values()])
    return {"primary_a": primary, "secondary": secondary, "points": points,
            "shift_vs_r": {**moderator, "descriptive": True, "two_sided": True},
            "not_run": "a Bayesian hierarchical model (L37) is not registered and not run",
            "no_pooled_mse": True}


# ------------------------------------------------------------------------------------------------------ main

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=rc.STAGES)
    parser.add_argument("--runs", nargs="*", default=[], help="ITEM=FOLDER of fetched records (default results/runs/ITEM)")
    parser.add_argument("--tasks-root", help="default: configs/external_tasks.json's tasks_root")
    parser.add_argument("--final-v2-decision", default="", help="stage T: the owner's dated decision, quoted from PLAN")
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    rq3x = rc.load_rq3x(root)

    out_path = root / rq3x["outputs"][args.stage]
    problems = [p for p in (rc.git_problem(rc.CONFIG, root), rc.clean_problem(root),
                            rc.stage_gate(root, args.stage, args.final_v2_decision)) if p]
    if out_path.exists():
        problems.append(f"{out_path} exists; each stage is analysed once")
    from leaguetst.utils.githash import checked_git_hash

    git_hash = checked_git_hash(root, ("leaguetst", "scripts"))
    if git_hash.endswith("-dirty"):
        problems.append("the worktree is not clean")
    if not (root / rc.EXTERNAL_LEDGER).is_file():
        problems.append(f"{rc.EXTERNAL_LEDGER} is missing")
    if problems:
        print("refused, nothing written: " + "; ".join(problems), file=sys.stderr)
        return 1
    families = rc.load_families(root)
    config = json.loads((root / rc.TASKS_CONFIG).read_text(encoding="utf-8"))
    tasks_root = Path(args.tasks_root or config["tasks_root"])
    runs = {item: Path(folder) for item, folder in rc.parse_pairs(args.runs, "--runs").items()}
    records = rr.Records(root / rc.EXTERNAL_LEDGER, {i: runs.get(i, root / "results" / "runs" / i) for i in rr.ALL_ITEMS})
    if records.duplicates:
        print(f"refused, nothing written: conflicting ledger rows {records.duplicates[:3]}", file=sys.stderr)
        return 1
    specs = rr.load_specs(root / rc.SPECS)
    families_sha = sha256_file(root / rc.FAMILIES)
    inputs = {"families.json": families_sha, str(rc.EXTERNAL_LEDGER): sha256_file(root / rc.EXTERNAL_LEDGER),
              **{f"specs/{k}": v["_sha256"] for k, v in specs.items()}}
    per_family: dict[str, dict[str, Any]] = {}
    absent = [t for _, t, _ in rc.stage_tasks(families, rq3x, args.stage) if not (root / rc.LATER_JSON / f"{t}.json").exists()]
    if absent:
        print(f"refused, nothing written: no scorer output for {absent} (scripts/rq3x_later.py first)", file=sys.stderr)
        return 1
    refused_families = {g: e["family_refused"] for g, e in families["groups"].items()
                        if e.get("family_refused") and rc.side_of_group(rq3x, g) == ("train" if args.stage == "train" else "heldout")}
    for group, task, entry in rc.stage_tasks(families, rq3x, args.stage):
        later_path = root / rc.LATER_JSON / f"{task}.json"
        later_doc = json.loads(later_path.read_text(encoding="utf-8")) if later_path.exists() else None
        if later_doc is not None:
            inputs[f"later/{task}.json"] = sha256_file(later_path)
            if later_doc["inputs_sha256"].get("families.json") != families_sha:
                raise InputDigestError(f"{later_path} was scored against another families.json; nothing written")
        try:
            per_family[group] = family(group, entry, rq3x=rq3x, records=records, specs=specs, tasks_root=tasks_root,
                                       later_doc=later_doc, root=root)
        except rr.InputMismatch as error:
            raise InputDigestError(f"{error}; nothing written") from error
    split_p = float(rq3x["statistics"]["agreement_split_p"])
    document: dict[str, Any] = {"kind": "leaguetst_rq3x_analysis", "registration": rc.REGISTRATION, "stage": args.stage,
                                "git_hash": git_hash, "inputs_sha256": inputs, "families": per_family,
                                "refused_families": refused_families,
                                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                "scope": "external datasets, validation and the segment that follows validation; says "
                                         "nothing about ETTh1's test period"}
    if args.stage == "train":
        document["across"] = across(per_family, TRAIN_LABEL + " (interim)", split_p)
    else:
        train_path = root / rq3x["outputs"]["train"]
        reason = rc.git_problem(rq3x["outputs"]["train"], root)
        if reason:
            raise SystemExit(f"stage H reads the committed stage-T output: {reason}")
        train = json.loads(train_path.read_text(encoding="utf-8"))
        inputs[rq3x["outputs"]["train"]] = sha256_file(train_path)
        merged = {**train["families"], **per_family}
        document["across"] = across(merged, "all counted families (registered primary)", split_p)
        document["across_train_stage"] = train["across"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(document, indent=2, sort_keys=True, default=rc.jsonable) + "\n", encoding="utf-8")
    for group, f in per_family.items():
        print(f"{group} ({f['task']}, {f['role']}): " + ("; ".join(f["refusals"]) if f["refusals"] else "no refusal"))
    for group, reason in refused_families.items():
        print(f"{group}: refused ({reason})")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
