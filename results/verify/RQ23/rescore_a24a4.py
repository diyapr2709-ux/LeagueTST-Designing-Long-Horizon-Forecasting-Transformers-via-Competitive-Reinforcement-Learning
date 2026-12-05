"""A24 addendum 4 re-score: an independent replay of E5's per-run loop and the addendum's metrics.

Written from the A24 and A24 addendum 4 registrations. Nothing under scripts/ is imported. The referee is rebuilt
from the committed leaguetst library (Table, Space, _features) and sklearn exactly as A24 registers it: the E1 rows
of the setting, the DRAW_SEED (150) permutation of the seed-2021 configs, training slice [150, 450), gradient-boosted
trees (100, depth 3, random_state 0) on the log seed-2021 best value, features at the table's chosen k; the pool is
every other seed-2021 config. The seed SD, true values (mean over seeds of best_val_mse), final values (seed 2021),
the matcher, the plain draws, tau-b, top-2 regret, the random-pair regret R, the near-tie share, the separated-pair
tau, the held-out label and the t intervals are all my own code. The generator is numpy default_rng(0), consumed per
run as 200 matched draws then 200 plain draws, runs of unlisted methods skipped before they touch it.

    .venv/bin/python results/verify/RQ23/rescore_a24a4.py ETTh1 336 e4
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau
from scipy.stats import t as student_t
from sklearn.ensemble import GradientBoostingRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import HEAD, ROOT, Comparer, read_ledger, sha256  # noqa: E402

sys.path.insert(0, str(ROOT))
from leaguetst.search.replay import Space, Table, _features  # noqa: E402

N_EVAL, N_TRAIN, DRAW_SEED = 150, 300, 150  # scripts/fidelity.py line 34 at HEAD
SEED, N_MATCHED, NEAREST, MIN_PROPOSALS = 2021, 200, 5, 5
HELDOUT = (2022, 2023)
TOL_REPRO = 1e-12   # the registered reproduction tolerance against the E5 file
TOL = 1e-9          # my agreement tolerance against the readability file


def tau_b(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    a, b = np.triu_indices(n, 1)
    dx, dy = np.sign(x[a] - x[b]), np.sign(y[a] - y[b])
    n0 = n * (n - 1) / 2
    tx, ty = int((dx == 0).sum()), int((dy == 0).sum())
    den = math.sqrt((n0 - tx) * (n0 - ty))
    return float((dx * dy).sum() / den) if den > 0 else float("nan")


def seed_sd_own(obs: dict[str, dict[int, float]]) -> float:
    """Pooled seed SD as A20 registers it: root mean within-config variance (ddof 1) over configs with 2+ seeds; when
    fewer than half the configs have 2+ seeds, the seed shared by every config is left out."""
    multi = [s for s in obs.values() if len(s) >= 2]
    exclude = None
    if len(multi) < len(obs) / 2:
        shared = set.intersection(*(set(s) for s in obs.values()))
        exclude = min(shared) if shared else None
    var = []
    for s in multi:
        vals = [v for seed, v in s.items() if seed != exclude]
        if len(vals) >= 2:
            var.append(np.var(vals, ddof=1))
    return float(np.sqrt(np.mean(var)))


def random_pair_regret(values, s):
    v = sorted(float(x) for x in values)
    n = len(v)
    return sum((n - 1 - j) * (v[j] - v[0]) for j in range(n)) / (n * (n - 1) / 2) / s


def spread(pred, true, s):
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    a, b = np.triu_indices(len(true), 1)
    dt, dp = true[a] - true[b], pred[a] - pred[b]
    sep = np.abs(dt) >= s
    near = float((~sep).sum() / len(dt))
    if not sep.any():
        return near, float("nan")
    return near, float((np.sign(dp[sep]) * np.sign(dt[sep])).sum() / sep.sum())


def t_int(values, alpha):
    x = np.asarray(values, float)
    n = len(x)
    m = float(x.mean())
    if n < 2:
        return m, float("nan"), float("nan")
    half = float(student_t.ppf(1 - alpha / 2, n - 1)) * float(np.std(x, ddof=1)) / math.sqrt(n)
    return m, m - half, m + half


def main() -> int:
    dataset, horizon, tag = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    setting = f"{dataset}_T{horizon}"
    rec_e5_path = ROOT / "results" / "e5" / (f"{setting}.json" if tag == "e4" else f"{setting}_{tag}.json")
    read_path = ROOT / "results" / "e5" / (f"{setting}_readability.json" if tag == "e4" else f"{setting}_readability_{tag}.json")
    rec_e5 = json.loads(rec_e5_path.read_text())
    rec = json.loads(read_path.read_text())

    rows = [r for r in read_ledger() if r["item"] == "E1" and r["dataset"] == dataset and int(r["horizon"]) == horizon]
    assert all(math.isfinite(float(r["best_val_mse"])) for r in rows), "non-finite E1 row"
    # own per-config observations
    obs: dict[str, dict[int, float]] = {}
    for r in rows:
        obs.setdefault(r["config_id"], {})[int(r["seed"])] = float(r["best_val_mse"])
    true = {c: float(np.mean(list(s.values()))) for c, s in obs.items()}
    final = {c: s[SEED] for c, s in obs.items() if SEED in s}
    sd = seed_sd_own(obs)
    inorm = {r["config_id"]: bool(r["model_config"]["instance_norm"]) for r in rows}

    # the referee, as A24 registers it, from library primitives
    table = Table(rows)
    space = Space(table.ids)
    k = int(json.loads((ROOT / "results" / "fidelity" / f"{setting}.json").read_text())["chosen_k"])
    ids = [c for c in table.ids if SEED in table.obs[c]]
    order = np.random.default_rng(DRAW_SEED).permutation(len(ids))
    train = {ids[i] for i in order[N_EVAL:N_EVAL + N_TRAIN]}
    assert len(train) == N_TRAIN

    def feats(cid):
        o = table.obs[cid][SEED]
        return _features(space, cid, o.val_curve[:k], o.train_curve[:k], k)

    fit_ids = sorted(train)
    model = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=0)
    model.fit(np.array([feats(c) for c in fit_ids]), np.log([final[c] for c in fit_ids]))
    pool = [c for c in ids if c not in train]
    predicted = {c: float(v) for c, v in zip(pool, model.predict(np.array([feats(c) for c in pool])))}
    # library true values must equal mine (no diverged rows)
    assert max(abs(table.true_value(c) - true[c]) for c in pool) == 0.0

    # run files in E5's order
    files = []
    if tag == "e4":
        for item_dir in sorted((ROOT / "results" / "search").glob("*")):
            files += sorted((item_dir / setting).glob("*_runs.jsonl"))
    else:
        files += sorted((ROOT / "results" / "e4b" / "search" / setting).glob("*/*_runs.jsonl"))
    files = [p for p in files if p.name != "cpu_runs.jsonl" and not p.name.startswith("transfer_from_")]
    sources = [str(p.relative_to(ROOT)) for p in files]
    runs = []
    for p in files:
        runs += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    listed = set(rec_e5["methods"])
    s = float(rec_e5["seed_sd"])
    do_spread, do_heldout = tag == "e4b", tag == "e4b" and dataset == "ILI"

    groups: dict[bool, list[str]] = {}
    for c in pool:
        groups.setdefault(inorm[c], []).append(c)
    for g in groups.values():
        g.sort(key=lambda c: true[c])
    pos = {c: i for g in groups.values() for i, c in enumerate(g)}

    def matched(proposed, rng):
        taken, pick = set(proposed), set()
        for c in proposed:
            members, i = groups[inorm[c]], pos[c]
            near = [x for x in members[max(0, i - 3 * NEAREST): i + 3 * NEAREST + 1] if x not in taken and x not in pick]
            if not near:
                near = [x for x in members if x not in taken and x not in pick]
            near.sort(key=lambda x: abs(pos[x] - i))
            pick.add(near[int(rng.integers(min(NEAREST, len(near))))])
        return sorted(pick)

    def values(ids_):
        pred = [predicted[c] for c in ids_]
        tv = [true[c] for c in ids_]
        fv = [final[c] for c in ids_]
        top2 = sorted(ids_, key=predicted.get)[:2]
        out = {"tau_true": tau_b(pred, tv), "tau_final": tau_b(pred, fv),
               "top2_regret_sd": (min(true[c] for c in top2) - min(tv)) / sd}
        r = random_pair_regret(tv, s)
        out["random_pair_regret_sd"] = r
        out["excess_sd"] = out["top2_regret_sd"] - r
        if do_spread:
            out["sd_true"] = float(np.std(tv, ddof=1))
            out["near_tie_share"], out["tau_separated"] = spread(pred, tv, s)
        if do_heldout:
            lab = [float(np.mean([obs[c][x] for x in HELDOUT])) for c in ids_]
            out["tau_heldout_label"] = tau_b(pred, lab)
        return out

    rng = np.random.default_rng(0)
    by_method: dict[str, list[dict]] = {}
    skipped: dict[str, int] = {}
    scipy_checks = Comparer(1e-12)
    for run in runs:
        if run["method"] not in listed:
            skipped[run["method"]] = skipped.get(run["method"], 0) + 1
            continue
        proposed = sorted({c for c, *_ in run["charges"] if c in predicted})
        if len(proposed) < MIN_PROPOSALS:
            continue
        others = [c for c in pool if c not in set(proposed)]
        msets = [matched(proposed, rng) for _ in range(N_MATCHED)]
        psets = [sorted(rng.choice(others, len(proposed), replace=False)) for _ in range(N_MATCHED)]
        own = values(proposed)
        # scipy cross-check of my tau-b on the proposal set
        scipy_checks.check("tau_true scipy", own["tau_true"],
                           float(kendalltau([predicted[c] for c in proposed], [true[c] for c in proposed])[0]))
        entry = {"seed": run["seed"], "n": len(proposed), "proposals": own}
        for kind, sets in (("matched", msets), ("plain", psets)):
            per = [values(x) for x in sets]
            entry[kind] = {m: float(np.mean([v[m] for v in per])) for m in per[0]}
        if do_heldout:
            seen = {}
            for c, seed, *_ in run["charges"]:
                seen.setdefault(c, int(seed))
            entry["seen_seed_in_label"] = sum(1 for c in proposed if seen[c] in HELDOUT)
        by_method.setdefault(run["method"], []).append(entry)

    # (A) my own reproduction check of the E5 file at 1e-12
    repro = Comparer(TOL_REPRO)
    repro.check("k", rec_e5["k"], k)
    repro.check("seed_sd", rec_e5["seed_sd"], sd)
    alpha = 0.05 / max(1, len(listed))
    repro.check("interval_level", rec_e5["interval_level"], 1 - alpha)
    if "sources" in rec_e5:
        repro.check("sources", rec_e5["sources"], sources)
    repro.check("methods", sorted(rec_e5["methods"]), sorted(by_method))
    for m in sorted(listed):
        old, new = rec_e5["methods"][m]["runs"], by_method.get(m, [])
        repro.check(f"{m}.runs", len(old), len(new))
        for i, (a, b) in enumerate(zip(old, new)):
            repro.check(f"{m}[{i}].seed", a["seed"], b["seed"])
            repro.check(f"{m}[{i}].n", a["n"], b["n"])
            for kind in ("proposals", "matched", "plain"):
                for met in ("tau_true", "tau_final", "top2_regret_sd"):
                    repro.check(f"{m}[{i}].{kind}.{met}", a[kind][met], b[kind][met])

    # (B) agreement with the readability file, every value
    cmp = Comparer(TOL)
    cmp.check("git_hash", rec["git_hash"], HEAD)
    cmp.check("reproduced", rec["reproduced"], True)
    cmp.check("mismatches", rec["mismatches"], 0)
    cmp.check("refusal", rec["refusal"], [])
    cmp.check("tolerance", rec["tolerance"], TOL_REPRO)
    cmp.check("k", rec["k"], k)
    cmp.check("seed_sd", rec["seed_sd"], s)
    cmp.check("own seed_sd equals recorded", s, sd)
    cmp.check("interval_level", rec["interval_level"], 1 - alpha)
    cmp.check("n_matched", rec["n_matched"], N_MATCHED)
    cmp.check("recorded", rec["recorded"], str(rec_e5_path.relative_to(ROOT)))
    cmp.check("sources", rec["sources"], sources)
    cmp.check("skipped_methods", rec["skipped_methods"], skipped)
    cmp.check("tag", rec["tag"], tag)
    cmp.check("dataset", rec["dataset"], dataset)
    cmp.check("horizon", rec["horizon"], horizon)
    n_values = sum(9 * len(v) for v in by_method.values())
    cmp.check("values_compared", rec["values_compared"], n_values)
    cmp.check("methods", sorted(rec["methods"]), sorted(by_method))
    if do_heldout:
        cmp.check("heldout_seeds", rec["heldout_seeds"], list(HELDOUT))
    for m, entries in by_method.items():
        block = rec["methods"][m]
        cmp.check(f"{m}.runs count", len(block["runs"]), len(entries))
        for i, (a, b) in enumerate(zip(block["runs"], entries)):
            cmp.check(f"{m}[{i}].seed", a["seed"], b["seed"])
            cmp.check(f"{m}[{i}].n", a["n"], b["n"])
            for kind in ("proposals", "matched", "plain"):
                cmp.check(f"{m}[{i}].{kind}.keys", sorted(a[kind]), sorted(b[kind]))
                for met in b[kind]:
                    cmp.check(f"{m}[{i}].{kind}.{met}", a[kind].get(met), b[kind][met])
            if do_heldout:
                cmp.check(f"{m}[{i}].seen_seed_in_label", a["seen_seed_in_label"], b["seen_seed_in_label"])
        sm = block["summary"]
        cmp.check(f"{m}.summary.runs", sm["runs"], len(entries))
        cmp.check(f"{m}.summary.mean_proposals", sm["mean_proposals"], float(np.mean([e["n"] for e in entries])))
        for met in entries[0]["proposals"]:
            own = np.array([e["proposals"][met] for e in entries], float)
            mean, low, high = t_int(own, alpha)
            cmp.check(f"{m}.summary.{met}.proposals", sm[met]["proposals"], mean)
            cmp.check(f"{m}.summary.{met}.proposals_low", sm[met]["proposals_low"], low)
            cmp.check(f"{m}.summary.{met}.proposals_high", sm[met]["proposals_high"], high)
            for kind in ("matched", "plain"):
                other = np.array([e[kind][met] for e in entries], float)
                d, lo, hi = t_int(own - other, alpha)
                cmp.check(f"{m}.summary.{met}.{kind}.mean", sm[met][kind]["mean"], float(other.mean()))
                cmp.check(f"{m}.summary.{met}.{kind}.diff", sm[met][kind]["diff"], d)
                cmp.check(f"{m}.summary.{met}.{kind}.low", sm[met][kind]["low"], lo)
                cmp.check(f"{m}.summary.{met}.{kind}.high", sm[met][kind]["high"], hi)
        if do_heldout:
            cmp.check(f"{m}.summary.seen_seed_in_label", sm["seen_seed_in_label"], sum(e["seen_seed_in_label"] for e in entries))
            cmp.check(f"{m}.summary.proposals_scored", sm["proposals_scored"], sum(e["n"] for e in entries))
    if do_heldout:
        seen = sum(e["seen_seed_in_label"] for v in by_method.values() for e in v)
        scored = sum(e["n"] for v in by_method.values() for e in v)
        cmp.check("seen_seed_in_label_share", rec["seen_seed_in_label_share"], seen / scored)

    out = {"file": read_path.name, "sha256": sha256(read_path), "e5_file": rec_e5_path.name, "e5_sha256": sha256(rec_e5_path),
           "head": HEAD, "k": k, "seed_sd_own": sd, "runs_replayed": sum(len(v) for v in by_method.values()),
           "skipped": skipped, "e5_reproduction": repro.summary(), "readability_agreement": cmp.summary(),
           "scipy_tau_check": scipy_checks.summary()}
    out["pass"] = not repro.mismatches and not cmp.mismatches and not scipy_checks.mismatches
    (HERE / f"a24a4_{setting}_{tag}_rescore.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"{read_path.name}: {'PASS' if out['pass'] else 'FAIL'}; E5 reproduction {repro.count} values max |diff| "
          f"{repro.max_diff:.3e} ({len(repro.mismatches)} mismatches); readability agreement {cmp.count} values max |diff| "
          f"{cmp.max_diff:.3e} ({len(cmp.mismatches)} mismatches); scipy tau check max {scipy_checks.max_diff:.1e}")
    for x in (repro.mismatches + cmp.mismatches)[:20]:
        print("   ", x)
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
