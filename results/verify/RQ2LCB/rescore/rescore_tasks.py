# Per-task independent re-score of RQ2-LCB from the derived arrays (A41 with note 1).
# Usage: python rescore_tasks.py OUT_DIR [--workers 8] [--tasks a,b,...]
# Writes OUT_DIR/<task>.json (config ids are kept only in the scratch output, never in the repository) and
# OUT_DIR/status.txt.
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import indep_core as ic  # noqa: E402

sys.path.insert(0, str(ic.ROOT))  # for leaguetst.search.replay (Oracle accounting only)

CFG = json.loads((ic.ROOT / "configs" / "rq2lcb.json").read_text())
DERIVED = Path(CFG["inputs"]["derived_root"])


def analyse(task: str) -> dict:
    t0 = time.time()
    d, names = ic.load_task(DERIVED / f"{task}.npz")
    ids = d["ids"].astype(np.int64)
    val, tr, hp = d["val_ce"], d["train_ce"], d["hp"]
    assert val.shape == (len(ids), 50) and tr.shape == (len(ids), 50), "epochs 1 to 50 expected"
    lw50 = val[:, 49].copy()
    label = lw50.copy()  # branch lw_epoch50 (alignment.json)
    elig_mask = np.isfinite(val).all(1) & np.isfinite(tr).all(1) & np.isfinite(label)
    el = ids[elig_mask]
    out = {"task": task, "n_ids": int(len(ids)), "n_eligible": int(len(el)), "arrays": names}
    if len(el) < CFG["eligibility"]["min_eligible_ids"]:
        out["refused"] = f"{len(el)} eligible ids"
        return out
    row = {int(c): i for i, c in enumerate(ids)}
    # note 1 R7 preflight
    er = np.array([row[int(c)] for c in el])
    out["preflight_nonpositive"] = int(np.sum(~(val[er][:, [0, 1, 2, 49]] > 0).all(1)))
    xlog = hp[:, [1, 2, 3]]
    out["preflight_cube_ok"] = bool((xlog > 0).all() and (np.ptp(ic.hp_features(hp), axis=0) > 0).all())
    # s_t from every 3seed config with three finite budget-50 seeds
    ts = d["three_seed_val_ce"]
    full = ts[np.isfinite(ts).all(1)]
    s_t = float(math.sqrt(np.mean(np.var(full, axis=1, ddof=1))))
    out["seed_sd"] = s_t
    # coincidence share (reported only)
    ts_row = {int(c): i for i, c in enumerate(d["three_seed_ids"])}
    hits = 0
    for c in el:
        j = ts_row.get(int(c))
        if j is not None:
            vals = ts[j][np.isfinite(ts[j])]
            hits += bool(np.any(np.abs(vals - lw50[row[int(c)]]) <= 1e-9))
    out["lw_3seed_coincidence_share"] = hits / len(el)
    # referee: default_rng(150).permutation over the eligible ids in id order
    perm = np.random.default_rng(150).permutation(el)
    perm2 = el[np.random.default_rng(150).permutation(len(el))]
    out["perm_forms_agree"] = bool(np.array_equal(perm, perm2))
    ksel = [int(c) for c in perm[:150]]
    train = [int(c) for c in perm[150:450]]
    train_set = set(train)
    pool = [int(c) for c in el if int(c) not in train_set]
    out["n_pool"] = len(pool)
    out["train_ids_sha256"] = ic.digest([sorted(train)])
    ks = [row[c] for c in ksel]
    k_taus = {k: ic.tau_b(val[ks, :k].min(1), lw50[ks]) for k in (1, 2, 3)}
    k = sorted((1, 2, 3), key=lambda kk: (-round(k_taus[kk], 6), kk))[0]
    out["k"], out["k_taus"] = k, {str(kk): v for kk, v in k_taus.items()}
    from sklearn.ensemble import GradientBoostingRegressor
    hpf = ic.hp_features(hp)
    feats = np.hstack([hpf, np.log(val[:, :k]), np.log(np.maximum(tr[:, :k], 1e-12))])
    fit = [row[c] for c in sorted(train)]
    pr = [row[c] for c in pool]
    y = np.log(lw50[fit])
    ref = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=0).fit(feats[fit], y)
    cfo = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=0).fit(hpf[fit], y)
    pred = dict(zip(pool, ref.predict(feats[pr]).tolist()))
    conf = dict(zip(pool, cfo.predict(hpf[pr]).tolist()))
    tau_pc = ic.tau_b(d["model_parameters"][fit], lw50[fit])
    sign = 1.0 if tau_pc >= 0 else -1.0
    out["param_count_tau_train"], out["param_count_sign"] = tau_pc, sign
    lab_of = {int(c): float(label[row[int(c)]]) for c in el}
    fin_of = {int(c): float(lw50[row[int(c)]]) for c in el}
    ek_of = {c: float(val[row[c], :k].min()) for c in pool}
    pc_of = {c: sign * float(d["model_parameters"][row[c]]) for c in pool}
    score = ic.SetScorer(lab_of, fin_of, pred, ek_of, conf, pc_of, s_t)
    # cube from all of the task's configs; eligible points for the snap
    cube = ic.cube_of(hp)
    el_pts = cube[er]
    el_vals = lw50[er]
    # searches, then the draws in E5's stream order
    rng = np.random.default_rng(0)
    matched_set = ic.make_drawer(pool, lab_of, CFG["comparison_sets"]["matched_nearest"])
    out["methods"] = {}
    for method in ("regularized_evolution", "tpe"):
        runs, skipped = [], []
        for seed in range(10):
            looked, acct = ic.run_search(method, el, el_pts, el_vals, seed, CFG["search"]["budget_lookups"])
            prop = sorted(c for c in looked if c not in train_set)
            entry = {"seed": seed, "looked_up": len(looked), "n": len(prop), "accounting": acct,
                     "looked_ids": looked}
            if len(prop) < CFG["search"]["min_set_size"]:
                skipped.append(entry)
                continue
            ms = [matched_set(prop, rng) for _ in range(CFG["comparison_sets"]["n_matched"])]
            others = [c for c in pool if c not in set(prop)]
            ps = [sorted(int(x) for x in rng.choice(others, len(prop), replace=False))
                  for _ in range(CFG["comparison_sets"]["n_plain"])]
            entry.update({"set_ids_sha256": ic.digest([prop]), "matched_draws_sha256": ic.digest(ms),
                          "plain_draws_sha256": ic.digest(ps), "search": score(prop),
                          "matched": ic.mean_metrics([score(x) for x in ms]),
                          "plain": ic.mean_metrics([score(x) for x in ps])})
            # spot check: R closed form against enumeration over pairs, on the search set
            lab = np.array([lab_of[c] for c in prop])
            i, j = ic._iu(len(prop))
            r_enum = float(np.mean(np.minimum(lab[i], lab[j])) - lab.min()) / s_t
            entry["R_enum_diff"] = abs(r_enum - entry["search"]["random_pair_regret_sd"])
            runs.append(entry)
        out["methods"][method] = {"runs": runs, "skipped": skipped}
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tasks", default="")
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = a.tasks.split(",") if a.tasks else CFG["tasks"]["names"]
    status = out_dir / "status.txt"
    status.write_text(f"started {time.ctime()} tasks {len(tasks)}\n")
    done = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(analyse, t): t for t in tasks}
        for f in as_completed(futs):
            t = futs[f]
            try:
                res = f.result()
                (out_dir / f"{t}.json").write_text(json.dumps(res))
                done += 1
                with status.open("a") as s:
                    s.write(f"{time.ctime()} done {t} ({res.get('seconds')} s) {done}/{len(tasks)}\n")
            except Exception as e:  # noqa: BLE001
                with status.open("a") as s:
                    s.write(f"{time.ctime()} FAILED {t}: {e!r}\n")
    with status.open("a") as s:
        s.write(f"finished {time.ctime()} {done}/{len(tasks)}\n")


if __name__ == "__main__":
    main()
