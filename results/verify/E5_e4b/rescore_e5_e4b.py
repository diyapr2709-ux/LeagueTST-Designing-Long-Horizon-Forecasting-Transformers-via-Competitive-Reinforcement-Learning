"""Independent re-score of results/e5/<setting>_e4b.json (A24 addendum 2).

Own implementation of the registered rule. Uses leaguetst.search.replay.Space and _features
(the registration names them) and the ledger reader; nothing from scripts/e5_referee.py is
imported or called. Two passes over the random parts: (a) replaying the generator order the
rule implies (one default_rng(0) consumed run by run, matched before plain); (b) an
independent seed, to show the random parts agree to Monte Carlo noise regardless of order.
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
import sys

import numpy as np
from scipy.stats import kendalltau
from scipy.stats import t as student_t
from sklearn.ensemble import GradientBoostingRegressor

ROOT = "/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning"
sys.path.insert(0, ROOT)
from leaguetst.ledger import read_rows  # noqa: E402
from leaguetst.search.replay import Space, _features  # noqa: E402

SEED, DRAW_SEED, N_EVAL, N_TRAIN = 2021, 150, 150, 300
N_MATCHED, NEAREST, MARGIN, FLOOR = 200, 5, 0.05, 5
METRICS = ("tau_true", "tau_final", "top2_regret_sd")


def load_table(dataset: str, horizon: int):
    obs: dict[str, dict[int, dict]] = {}
    for r in read_rows(os.path.join(ROOT, "results", "ledger.jsonl")):
        if r["item"] != "E1" or r["dataset"] != dataset or int(r["horizon"]) != horizon:
            continue
        best = float(r["best_val_mse"])
        assert math.isfinite(best), "diverged row present; penalty rule would apply"
        obs.setdefault(r["config_id"], {})[int(r["seed"])] = {
            "best": best, "val": tuple(map(float, r["val_curve"])), "train": tuple(map(float, r["train_curve"]))}
    true = {c: float(np.mean([o["best"] for o in s.values()])) for c, s in obs.items()}
    # pooled seed SD, A20 rule: configs with 2+ seeds; when they are fewer than half, drop the shared seed
    multi = [s for s in obs.values() if len(s) >= 2]
    exclude = None
    if len(multi) < len(obs) / 2:
        shared = set.intersection(*(set(s) for s in obs.values()))
        exclude = min(shared) if shared else None
    var = [np.var([o["best"] for sd, o in s.items() if sd != exclude], ddof=1) for s in multi
           if len([1 for sd in s if sd != exclude]) >= 2]
    return obs, true, float(np.sqrt(np.mean(var)))


def main(dataset: str, horizon: int) -> dict:
    setting = f"{dataset}_T{horizon}"
    rec = json.load(open(os.path.join(ROOT, "results", "e5", f"{setting}_e4b.json")))
    obs, true, sd = load_table(dataset, horizon)
    ids = sorted(c for c in obs if SEED in obs[c])
    space = Space(sorted(obs))
    k = json.load(open(os.path.join(ROOT, "results", "fidelity", f"{setting}.json")))["chosen_k"]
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
    groups: dict = {}
    for c in pool:
        groups.setdefault(space.choices[c]["instance_norm"], []).append(c)
    for m in groups.values():
        m.sort(key=true.get)
    pos = {c: i for m in groups.values() for i, c in enumerate(m)}

    def metrics(sel):
        p = [pred[c] for c in sel]
        f = [obs[c][SEED]["best"] for c in sel]
        t = [true[c] for c in sel]
        top2 = sorted(sel, key=pred.get)[:2]
        return {"tau_true": float(kendalltau(p, t)[0]), "tau_final": float(kendalltau(p, f)[0]),
                "top2_regret_sd": float((min(true[c] for c in top2) - min(t)) / sd)}

    def matched(proposed, rng):
        taken, pick = set(proposed), set()
        for c in proposed:
            mem, i = groups[space.choices[c]["instance_norm"]], pos[c]
            near = [x for x in mem[max(0, i - 3 * NEAREST): i + 3 * NEAREST + 1] if x not in taken and x not in pick]
            if not near:
                near = [x for x in mem if x not in taken and x not in pick]
            near.sort(key=lambda x: abs(pos[x] - i))
            pick.add(near[int(rng.integers(min(NEAREST, len(near))))])
        return sorted(pick)

    # run files: every <root>/<setting>/<shard>/*_runs.jsonl, sorted by path, cpu and transfer_from_ excluded
    files = sorted(glob.glob(os.path.join(ROOT, "results", "e4b", "search", setting, "*", "*_runs.jsonl")))
    files = [p for p in files if os.path.basename(p) != "cpu_runs.jsonl"
             and not os.path.basename(p).startswith("transfer_from_")]
    rel = [os.path.relpath(p, ROOT) for p in files]
    runs = []
    for p in files:
        runs += [json.loads(l) for l in open(p) if l.strip()]
    skipped = []

    def score(rng_seed):
        rng = np.random.default_rng(rng_seed)
        by: dict[str, list] = {}
        for run in runs:
            proposed = sorted({ch[0] for ch in run["charges"] if ch[0] in pred})
            if len(proposed) < FLOOR:
                skipped.append((run["method"], run["seed"], len(proposed)))
                continue
            own = metrics(proposed)
            others = [c for c in pool if c not in set(proposed)]
            ms = [metrics(matched(proposed, rng)) for _ in range(N_MATCHED)]
            ps = [metrics(sorted(rng.choice(others, len(proposed), replace=False))) for _ in range(N_MATCHED)]
            by.setdefault(run["method"], []).append({
                "seed": run["seed"], "n": len(proposed), "proposals": own,
                "matched": {m: float(np.mean([x[m] for x in ms])) for m in METRICS},
                "plain": {m: float(np.mean([x[m] for x in ps])) for m in METRICS}})
        kk = len(by)
        alpha = 0.05 / kk
        out = {}
        for method, es in sorted(by.items()):
            s = {"runs": len(es), "mean_proposals": float(np.mean([e["n"] for e in es]))}
            for m in METRICS:
                own = np.array([e["proposals"][m] for e in es])
                s[m] = {"proposals": float(own.mean())}
                for kind in ("matched", "plain"):
                    oth = np.array([e[kind][m] for e in es])
                    d = own - oth
                    half = student_t.ppf(1 - alpha / 2, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
                    s[m][kind] = {"mean": float(oth.mean()), "diff": float(d.mean()),
                                  "low": float(d.mean() - half), "high": float(d.mean() + half)}
            s["non_inferior"] = bool(s["tau_true"]["matched"]["low"] > -MARGIN)
            out[method] = {"summary": s, "runs": es}
        return out, kk, 1 - alpha

    report = {"setting": setting, "k_table": k, "seed_sd_mine": sd, "seed_sd_file": rec["seed_sd"],
              "pool_size": len(pool), "n_ids_with_2021": len(ids), "n_configs": len(obs)}
    report["k_file"] = rec["k"]
    report["sources_equal_disk"] = rec["sources"] == rel
    report["n_sources_file"] = len(rec["sources"])
    report["n_sources_disk"] = len(rel)
    report["sources_from_results_search"] = [s for s in rec["sources"] if not s.startswith("results/e4b/search/")]
    report["n_runs_in_files"] = len(runs)
    report["runs_per_method_in_files"] = {m: sum(1 for r in runs if r["method"] == m) for m in sorted({r["method"] for r in runs})}

    exact, kk, level = score(0)
    report["k_methods"] = kk
    report["interval_level_mine"] = level
    report["interval_level_file"] = rec["interval_level"]
    report["skipped_by_floor"] = skipped[: len(skipped) // 1] if skipped else []
    report["methods_equal"] = sorted(exact) == sorted(rec["methods"])
    report["runs_per_method_file"] = {m: rec["methods"][m]["summary"]["runs"] for m in rec["methods"]}
    report["seeds_per_method_file"] = {m: sorted(r["seed"] for r in rec["methods"][m]["runs"]) for m in rec["methods"]}

    # field-wise maximum absolute differences, exact-order replay
    def compare(mine):
        fields = {"runs": 0.0, "mean_proposals": 0.0, "non_inferior_mismatch": 0}
        per_run_prop = 0.0
        per_run_n = 0
        per_run_rand = 0.0
        for method, blk in rec["methods"].items():
            a, b = blk["summary"], mine[method]["summary"]
            fields["runs"] = max(fields["runs"], abs(a["runs"] - b["runs"]))
            fields["mean_proposals"] = max(fields["mean_proposals"], abs(a["mean_proposals"] - b["mean_proposals"]))
            fields["non_inferior_mismatch"] += int(a["non_inferior"] != b["non_inferior"])
            for m in METRICS:
                fields[f"{m}.proposals"] = max(fields.get(f"{m}.proposals", 0.0), abs(a[m]["proposals"] - b[m]["proposals"]))
                for kind in ("matched", "plain"):
                    for f in ("mean", "diff", "low", "high"):
                        key = f"{m}.{kind}.{f}"
                        fields[key] = max(fields.get(key, 0.0), abs(a[m][kind][f] - b[m][kind][f]))
            ra = sorted(blk["runs"], key=lambda e: e["seed"])
            rb = sorted(mine[method]["runs"], key=lambda e: e["seed"])
            assert [e["seed"] for e in ra] == [e["seed"] for e in rb]
            for x, y in zip(ra, rb):
                per_run_n += int(x["n"] != y["n"])
                for m in METRICS:
                    per_run_prop = max(per_run_prop, abs(x["proposals"][m] - y["proposals"][m]))
                    for kind in ("matched", "plain"):
                        per_run_rand = max(per_run_rand, abs(x[kind][m] - y[kind][m]))
        fields["per_run.n_mismatches"] = per_run_n
        fields["per_run.proposals_metrics"] = per_run_prop
        fields["per_run.matched_plain_means"] = per_run_rand
        return fields

    report["maxabs_exact_order_rng0"] = compare(exact)
    indep, _, _ = score(12345)
    report["maxabs_independent_rng"] = compare(indep)
    # t multiplier for the two run counts
    report["t_multiplier"] = {n: float(student_t.ppf(1 - (0.05 / kk) / 2, n - 1)) for n in sorted({s["runs"] for s in (b["summary"] for b in rec["methods"].values())})}

    # report table check
    label = f"{dataset} T={horizon} (e4b arms, A24 addendum 2)"
    rows = [l for l in open(os.path.join(ROOT, "docs", "REPORT_DRAFT.md")) if l.startswith(f"| {label} |")]
    table_ok, table_rows = True, []
    for method, blk in sorted(rec["methods"].items()):
        s = blk["summary"]
        v = s["tau_true"]
        exp = (f"| {label} | {method} | {s['runs']} | {v['proposals']:.3f} | {v['matched']['diff']:+.3f} "
               f"[{v['matched']['low']:+.3f}, {v['matched']['high']:+.3f}] | {'yes' if s['non_inferior'] else 'no'} |")
        found = any(l.strip() == exp for l in rows)
        table_ok &= found
        table_rows.append((method, found))
    report["report_rows_found"] = len(rows)
    report["report_table_matches_json"] = table_ok
    report["report_rows"] = table_rows
    # tau_true vs tau_final identity check (single-seed share)
    single = sum(1 for c in pool if len(obs[c]) == 1)
    report["pool_single_seed_share"] = single / len(pool)
    report["true_ties_in_pool"] = len(pool) - len({true[c] for c in pool})
    report["pred_ties_in_pool"] = len(pool) - len({round(pred[c], 12) for c in pool})
    report["group_sizes"] = {str(g): len(m) for g, m in groups.items()}
    # how often did matched_set fall back to the whole group, and the mean rank gap of matched picks (rng seed 7)
    rng = np.random.default_rng(7)
    fallbacks, gaps = 0, []
    for run in runs[:10]:
        proposed = sorted({ch[0] for ch in run["charges"] if ch[0] in pred})
        taken, pick = set(proposed), set()
        for c in proposed:
            mem, i = groups[space.choices[c]["instance_norm"]], pos[c]
            near = [x for x in mem[max(0, i - 3 * NEAREST): i + 3 * NEAREST + 1] if x not in taken and x not in pick]
            if not near:
                fallbacks += 1
                near = [x for x in mem if x not in taken and x not in pick]
            near.sort(key=lambda x: abs(pos[x] - i))
            ch = near[int(rng.integers(min(NEAREST, len(near))))]
            pick.add(ch)
            gaps.append(abs(pos[ch] - i))
    report["matched_diag_first10runs"] = {"whole_group_fallbacks": fallbacks, "mean_rank_gap": float(np.mean(gaps)),
                                         "max_rank_gap": int(max(gaps)), "share_gap_gt_5": float(np.mean(np.array(gaps) > 5))}
    return report


if __name__ == "__main__":
    out = {}
    for ds, h in (("ETTh1", 336), ("ILI", 24)):
        out[f"{ds}_T{h}"] = main(ds, h)
    path = "/private/tmp/claude-501/s/867703060776/scratchpad/verifier_e5/rescore_output.json"
    json.dump(out, open(path, "w"), indent=1, sort_keys=True, default=str)
    print(json.dumps(out, indent=1, sort_keys=True, default=str))
