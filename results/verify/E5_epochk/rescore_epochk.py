"""Independent re-score of results/e5/<setting>_epochk_<tag>.json (A24 addendum 3).

Own implementation of the registered rule. Uses leaguetst.search.replay.Space and _features (the
registration names the referee's features) and the ledger reader; nothing from scripts/e5_epochk.py or
scripts/e5_referee.py is imported or called. Read-only on tracked files.
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

import numpy as np
from scipy.stats import kendalltau
from scipy.stats import t as student_t
from sklearn.ensemble import GradientBoostingRegressor

ROOT = "/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning"
OUT_DIR = "/private/tmp/claude-501/s/867703060776/scratchpad/verifier_epochk"
sys.path.insert(0, ROOT)
from leaguetst.ledger import read_rows  # noqa: E402
from leaguetst.search.replay import Space, _features  # noqa: E402

SEED, DRAW_SEED, N_EVAL, N_TRAIN, FLOOR = 2021, 150, 150, 300, 5


def load_table(dataset: str, horizon: int):
    obs: dict[str, dict[int, dict]] = {}
    curve_len_eq_epochs = True
    for r in read_rows(os.path.join(ROOT, "results", "ledger.jsonl")):
        if r["item"] != "E1" or r["dataset"] != dataset or int(r["horizon"]) != horizon:
            continue
        best = float(r["best_val_mse"])
        val = tuple(map(float, r["val_curve"]))
        assert math.isfinite(best) and all(math.isfinite(v) for v in val), "diverged row; penalty rule would apply"
        epochs_run = max(1, int(r["epochs_run"]))
        curve_len_eq_epochs &= len(val) == epochs_run
        obs.setdefault(r["config_id"], {})[int(r["seed"])] = {
            "best": best, "val": val, "train": tuple(map(float, r["train_curve"])), "epochs_run": epochs_run}
    true = {c: float(np.mean([o["best"] for o in s.values()])) for c, s in obs.items()}
    return obs, true, curve_len_eq_epochs


def referee(obs, dataset, horizon):
    ids = sorted(c for c in obs if SEED in obs[c])
    space = Space(sorted(obs))
    k = int(json.load(open(os.path.join(ROOT, "results", "fidelity", f"{dataset}_T{horizon}.json")))["chosen_k"])
    order = np.random.default_rng(DRAW_SEED).permutation(len(ids))
    train = {ids[i] for i in order[N_EVAL:N_EVAL + N_TRAIN]}
    assert len(train) == N_TRAIN

    def feats(c):
        o = obs[c][SEED]
        return _features(space, c, o["val"][:k], o["train"][:k], k)

    fit = sorted(train)
    model = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=0)
    model.fit(np.array([feats(c) for c in fit]), np.log([obs[c][SEED]["best"] for c in fit]))
    pool = [c for c in ids if c not in train]
    pred = dict(zip(pool, model.predict(np.array([feats(c) for c in pool]))))
    return k, pool, pred


def epochk(obs, c, k):
    o = obs[c][SEED]
    # best validation MSE in epochs 1..k of the seed-2021 curve; a run stopped before k counts complete
    return float(min(o["val"][: min(k, o["epochs_run"])]))


def disk_sources(setting: str, tag: str) -> list[str]:
    if tag == "e4":
        files = sorted(glob.glob(os.path.join(ROOT, "results", "search", "*", setting, "*_runs.jsonl")))
    else:
        files = sorted(glob.glob(os.path.join(ROOT, "results", "e4b", "search", setting, "*", "*_runs.jsonl")))
    files = [p for p in files if os.path.basename(p) != "cpu_runs.jsonl"
             and not os.path.basename(p).startswith("transfer_from_")]
    return [os.path.relpath(p, ROOT) for p in files]


def main(dataset: str, horizon: int, tag: str, obs, true, k, pool, pred) -> dict:
    setting = f"{dataset}_T{horizon}"
    rec = json.load(open(os.path.join(ROOT, "results", "e5", f"{setting}_epochk_{tag}.json")))
    e5 = json.load(open(os.path.join(ROOT, "results", "e5", f"{setting}.json" if tag == "e4" else f"{setting}_e4b.json")))
    rep: dict = {"setting": setting, "tag": tag}

    # (3) sources
    disk = disk_sources(setting, tag)
    rep["sources_equal_disk"] = rec["sources"] == disk
    rep["n_sources_file"], rep["n_sources_disk"] = len(rec["sources"]), len(disk)
    rep["sources_from_results_search"] = [s for s in rec["sources"] if s.startswith("results/search/")]
    rep["sources_items_e4"] = sorted({s.split("/")[2] for s in rec["sources"] if s.startswith("results/search/")})
    rep["sources_methods"] = sorted({os.path.basename(s)[: -len("_runs.jsonl")] for s in rec["sources"]})
    rep["e4b_sources_all_under_results_e4b_search"] = all(s.startswith(f"results/e4b/search/{setting}/") for s in rec["sources"]) if tag == "e4b" else None
    rep["e4b_shards"] = sorted({s.split("/")[4] for s in rec["sources"]}) if tag == "e4b" else None

    # score my own way, from the files the record names (checked equal to disk above)
    runs = []
    for s in rec["sources"]:
        runs += [json.loads(l) for l in open(os.path.join(ROOT, s)) if l.strip()]
    rep["n_runs_in_files"] = len(runs)
    by: dict[str, list] = {}
    skipped = []
    for run in runs:
        proposed = sorted({ch[0] for ch in run["charges"] if ch[0] in pred})
        if len(proposed) < FLOOR:
            skipped.append((run["method"], run["seed"], len(proposed)))
            continue
        t = [true[c] for c in proposed]
        r_tau = float(kendalltau([pred[c] for c in proposed], t)[0])
        e_tau = float(kendalltau([epochk(obs, c, k) for c in proposed], t)[0])
        by.setdefault(run["method"], []).append({"seed": run["seed"], "n": len(proposed), "referee_tau": r_tau,
                                                 "epochk_tau": e_tau, "diff": r_tau - e_tau})
    rep["skipped_by_floor"] = skipped
    kk = len(by)
    alpha = 0.05 / kk
    mine = {}
    for m, es in sorted(by.items()):
        d = np.array([e["diff"] for e in es])
        n = len(d)
        half = float(student_t.ppf(1 - alpha / 2, n - 1) * d.std(ddof=1) / np.sqrt(n)) if n >= 2 else float("nan")
        mine[m] = {"runs": n, "mean_proposals": float(np.mean([e["n"] for e in es])),
                   "referee_tau": float(np.mean([e["referee_tau"] for e in es])),
                   "epochk_tau": float(np.mean([e["epochk_tau"] for e in es])),
                   "diff": float(d.mean()), "low": float(d.mean() - half), "high": float(d.mean() + half),
                   "referee_above_epochk": bool(n >= 2 and d.mean() - half > 0), "_runs": es}

    # (2) k and level
    rep["k_mine"], rep["k_file"] = k, rec["k"]
    rep["k_methods"] = kk
    rep["interval_level_mine"], rep["interval_level_file"] = 1 - alpha, rec["interval_level"]
    rep["pool_size"] = len(pool)
    rep["methods_equal"] = sorted(mine) == sorted(rec["methods"])

    # (1) field-wise max abs differences
    fields = {f: 0.0 for f in ("runs", "mean_proposals", "referee_tau", "epochk_tau", "diff", "low", "high")}
    flag_mismatch = 0
    per_run = {f: 0.0 for f in ("n", "referee_tau", "epochk_tau", "diff")}
    seeds_mismatch = 0
    diff_identity = 0.0
    for m, blk in rec["methods"].items():
        a, b = blk["summary"], mine[m]
        for f in fields:
            fields[f] = max(fields[f], abs(a[f] - b[f]))
        flag_mismatch += int(a["referee_above_epochk"] != b["referee_above_epochk"])
        ra = sorted(blk["runs"], key=lambda e: e["seed"])
        rb = sorted(b["_runs"], key=lambda e: e["seed"])
        seeds_mismatch += int([e["seed"] for e in ra] != [e["seed"] for e in rb])
        for x, y in zip(ra, rb):
            for f in per_run:
                per_run[f] = max(per_run[f], abs(x[f] - y[f]))
            diff_identity = max(diff_identity, abs(x["diff"] - (x["referee_tau"] - x["epochk_tau"])))
        # flag consistent with its own interval
        assert a["referee_above_epochk"] == (a["low"] > 0)
    rep["maxabs_summary"] = fields
    rep["flag_mismatches"] = flag_mismatch
    rep["seed_list_mismatches"] = seeds_mismatch
    rep["maxabs_per_run"] = per_run
    rep["file_diff_equals_ref_minus_epochk_maxabs"] = diff_identity
    rep["seeds_per_method_file"] = {m: sorted(e["seed"] for e in rec["methods"][m]["runs"]) for m in rec["methods"]}
    rep["runs_per_method_file"] = {m: rec["methods"][m]["summary"]["runs"] for m in rec["methods"]}
    rep["runs_per_method_in_files"] = {m: sum(1 for r in runs if r["method"] == m) for m in sorted({r["method"] for r in runs})}

    # (4) referee_tau equals E5 tau_true proposals run by run
    e5_max, e5_n_mismatch, e5_missing = 0.0, 0, []
    rep["e5_methods_equal"] = sorted(e5["methods"]) == sorted(rec["methods"])
    for m, blk in rec["methods"].items():
        if m not in e5["methods"]:
            e5_missing.append(m)
            continue
        e5_runs = {e["seed"]: e for e in e5["methods"][m]["runs"]}
        for e in blk["runs"]:
            if e["seed"] not in e5_runs:
                e5_missing.append((m, e["seed"]))
                continue
            e5_max = max(e5_max, abs(e["referee_tau"] - e5_runs[e["seed"]]["proposals"]["tau_true"]))
            e5_n_mismatch += int(e["n"] != e5_runs[e["seed"]]["n"])
    rep["e5_referee_tau_maxabs"] = e5_max
    rep["e5_n_mismatches"] = e5_n_mismatch
    rep["e5_missing"] = e5_missing
    rep["e5_k_file"] = e5["k"]

    # (5) report rows
    label = f"{dataset} T={horizon} ({tag}, k={rec['k']})"
    lines = [l for l in open(os.path.join(ROOT, "docs", "REPORT_DRAFT.md")) if l.startswith(f"| {label} |")]
    found_all, rows = True, []
    for m, blk in sorted(rec["methods"].items()):
        s = blk["summary"]
        exp = (f"| {label} | {m} | {s['runs']} | {s['referee_tau']:.3f} | {s['epochk_tau']:.3f} | "
               f"{s['diff']:+.3f} [{s['low']:+.3f}, {s['high']:+.3f}] | {'yes' if s['referee_above_epochk'] else 'no'} |")
        ok = any(l.strip() == exp for l in lines)
        found_all &= ok
        rows.append((m, ok))
    rep["report_rows_for_label"] = len(lines)
    rep["report_rows_match"] = found_all
    rep["report_rows"] = rows

    # diagnostics on the epoch-k value
    rep["epochk_ties_in_pool"] = len(pool) - len({epochk(obs, c, k) for c in pool})
    rep["pool_epochs_run_lt_k"] = sum(1 for c in pool if obs[c][SEED]["epochs_run"] < k)
    rep["single_seed_share_pool"] = float(np.mean([len(obs[c]) == 1 for c in pool]))
    return rep


if __name__ == "__main__":
    out = {}
    for ds, h in (("ETTh1", 336), ("ILI", 24)):
        obs, true, cl = load_table(ds, h)
        k, pool, pred = referee(obs, ds, h)
        for tag in ("e4", "e4b"):
            r = main(ds, h, tag, obs, true, k, pool, pred)
            r["curve_len_equals_epochs_run_all_rows"] = cl
            out[f"{ds}_T{h}_{tag}"] = r
    # report section header + row count
    md = open(os.path.join(ROOT, "docs", "REPORT_DRAFT.md")).read().split("\n")
    i = md.index("## A24 addendum 3: the referee against epoch-k ranking on the same proposals")
    j = next(n for n in range(i + 1, len(md)) if md[n].startswith("## "))
    data_rows = [l for l in md[i:j] if l.startswith("| ") and not l.startswith("| setting") and not l.startswith("|---")]
    out["report_section_data_rows"] = len(data_rows)
    path = os.path.join(OUT_DIR, "rescore_output.json")
    json.dump(out, open(path, "w"), indent=1, sort_keys=True, default=str)
    print(json.dumps(out, indent=1, sort_keys=True, default=str))
