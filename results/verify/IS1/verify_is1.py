"""Independent re-score of IS1 (docs/prereg_IS1.md, docs/is1_registration.json) at HEAD d5b69589.

Own code for: the table (per config, per seed), the pooled seed SD, the drawn-seed rule, the LQ endpoint on the real
table and on a copy, random search's replay at seeds 0 to 499, the two-sample permutation test and bootstrap, the
paired sign-flip test and bootstrap, Holm, the fresh-seed union and the pick rule, the ledger checks, provenance, the
sacct SU sum and the interim-look timing. The library is used only for the registered copy mapping
(leaguetst.architect.is1_plans.copy_mapping; its sha256 is recomputed here and checked against every job's
copies.jsonl) and for Space (to confirm the feasible id set equals the table's ids). scripts/is1_analysis.py is not
imported. Reads nothing under data/ except nothing at all: every table value comes from results/ledger.jsonl (item E1).

Run: .venv/bin/python results/verify/IS1/verify_is1.py
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from leaguetst.architect.is1_plans import copy_mapping  # noqa: E402  (registered copy definition; hash checked below)
from leaguetst.search.replay import Space  # noqa: E402  (feasible id set only)

REG = json.loads((ROOT / "docs" / "is1_registration.json").read_text())
HORIZON = {"ETTh1": 336, "ILI": 24}
SETTING = {d: f"{d}_T{h}" for d, h in HORIZON.items()}
FULL = 30
LQ50, LQ25 = 1500, 750
PICK_DEVICE = ("cuda", "NVIDIA A100-SXM4-40GB MIG 1g.5gb")
EXPECTED = {  # from results/is1/summary.md at d5b69589
    ("IS", "ETTh1"): (-0.345, -0.562, -0.149), ("IS", "ILI"): (-0.070, -0.271, 0.126),
    ("MEM", "ETTh1"): (-0.009, -0.014, -0.003), ("MEM", "ILI"): (0.000, -0.004, 0.004)}
REPORT: list[str] = []


def say(*parts):
    line = " ".join(str(p) for p in parts)
    REPORT.append(line)
    print(line)


# ------------------------------------------------------------------------------------------------- table (own code)
class MyTable:
    def __init__(self, rows):
        self.obs = defaultdict(dict)  # cid -> seed -> (best, epochs_run)
        for r in rows:
            best = float(r["best_val_mse"])
            assert math.isfinite(best), "diverged rows need the penalty rule; none expected here"
            self.obs[r["config_id"]][int(r["seed"])] = (best, max(1, int(r["epochs_run"])))
        self.ids = sorted(self.obs)

    def seed_sd(self):
        multi = [s for s in self.obs.values() if len(s) >= 2]
        exclude = None
        if len(multi) < len(self.obs) / 2:
            shared = set.intersection(*(set(s) for s in self.obs.values()))
            exclude = min(shared) if shared else None
        var = []
        for seeds in multi:
            v = [b for s, (b, _) in seeds.items() if s != exclude]
            if len(v) >= 2:
                var.append(np.var(v, ddof=1))
        return float(np.sqrt(np.mean(var)))


def drawn_seed(sorted_seeds, run_seed, cid):
    digest = hashlib.sha256(f"{run_seed}:{cid}".encode()).hexdigest()
    return sorted_seeds[int(digest[:12], 16) % len(sorted_seeds)]


def value_fn(d, table, mapping, run_seed):
    """Value of a label on the searched table: ETTh1 best at seed 2021; ILI held-out mean over unseen seeds.
    The held-out seed is drawn with the *label* (what the search saw), as Table.heldout_value does on a copy."""
    if d == "ETTh1":
        return lambda label: table.obs[mapping[label]][2021][0]

    def v(label):
        seeds = table.obs[mapping[label]]
        seen = drawn_seed(sorted(seeds), run_seed, label)
        others = [b for s, (b, _) in seeds.items() if s != seen]
        return float(np.mean(others)) if others else float(np.mean([b for b, _ in seeds.values()]))
    return v


def lq(run, d, table, mapping, sigma, budget, ref_cache):
    seed = int(run["seed"])
    value = value_fn(d, table, mapping, seed)
    key = (d, id(mapping), seed if d == "ILI" else -1)
    if key not in ref_cache:
        ref_cache[key] = min(value(c) for c in table.ids)
    ref = ref_cache[key]
    seen, spent, regrets = set(), 0, []
    for cid, _obs_seed, epochs, kind, _read in run["charges"]:
        if spent + int(epochs) > budget:
            break
        spent += int(epochs)
        if kind != "full" or cid in seen:
            continue
        seen.add(cid)
        regrets.append((value(cid) - ref) / sigma)
    return float(np.mean(regrets)) if regrets else None


def random_replay(table, ids, seed, budget=3000):
    """E3's random search replayed: permutation from default_rng(seed + 1_000_003), each config charged the epochs of
    its drawn seed's run, stop at the first charge that would exceed the budget."""
    rng = np.random.default_rng(seed + 1_000_003)
    spent, charges = 0, []
    for idx in rng.permutation(len(ids)):
        cid = ids[idx]
        s = drawn_seed(sorted(table.obs[cid]), seed, cid)
        epochs = table.obs[cid][s][1]
        if spent + epochs > budget:
            break
        spent += epochs
        charges.append([cid, s, epochs, "full", epochs])
    return {"method": "random_replay", "seed": seed, "spent": spent, "charges": charges}


# ---------------------------------------------------------------------------------------------- statistics (own)
def perm_two_sample(a, b, n_perm=100_000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled = np.concatenate([a, b])
    k, n = len(a), len(pooled)
    obs = a.mean() - b.mean()
    tol = 1e-12 * max(1.0, abs(obs))
    rng = np.random.default_rng(seed)
    extreme = 0
    for start in range(0, n_perm, 5000):
        m = min(5000, n_perm - start)
        keys = rng.random((m, n))
        order = np.argsort(keys, axis=1)
        pa = pooled[order[:, :k]].mean(1)
        pb = pooled[order[:, k:]].mean(1)
        extreme += int((np.abs(pa - pb) >= abs(obs) - tol).sum())
    return float(obs), (extreme + 1) / (n_perm + 1)


def boot_two_sample(a, b, resamples=4000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    ba = a[rng.integers(0, len(a), (resamples, len(a)))].mean(1)
    bb = b[rng.integers(0, len(b), (resamples, len(b)))].mean(1)
    lo, hi = np.quantile(ba - bb, [0.025, 0.975])
    return float(lo), float(hi)


def signflip_paired(a, b, n_perm=200_000, seed=0):
    d = np.asarray(a, float) - np.asarray(b, float)
    n, obs = len(d), abs(d.mean())
    tol = 1e-12 * max(1.0, obs)
    if n <= 20:  # exact over all 2^n sign patterns, in chunks
        total, extreme = 2 ** n, 0
        for start in range(0, total, 1 << 16):
            codes = np.arange(start, min(total, start + (1 << 16)), dtype=np.int64)
            signs = np.where(((codes[:, None] >> np.arange(n)) & 1) == 1, -1.0, 1.0)
            extreme += int((np.abs(signs @ d) / n >= obs - tol).sum())
        return float(d.mean()), extreme / total, "exact"
    rng = np.random.default_rng(seed)
    signs = rng.choice((1.0, -1.0), size=(n_perm, n))
    extreme = int((np.abs(signs @ d) / n >= obs - tol).sum())
    return float(d.mean()), (extreme + 1) / (n_perm + 1), f"MC {n_perm}"


def boot_paired(a, b, resamples=4000, seed=0):
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    bm = d[rng.integers(0, len(d), (resamples, len(d)))].mean(1)
    lo, hi = np.quantile(bm, [0.025, 0.975])
    return float(lo), float(hi)


def holm(pvals: dict, alpha=0.05):
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    m, still, out = len(ordered), True, {}
    for i, (k, p) in enumerate(ordered):
        still = still and p <= alpha / (m - i)
        out[k] = still
    return out


# ------------------------------------------------------------------------------------------------------ loading
def jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def runs_in(folder, method):
    out = {}
    for f in sorted(glob.glob(str(ROOT / folder / "**" / "*_runs.jsonl"), recursive=True)):
        for r in jsonl(f):
            if r["method"] == method:
                s = int(r["seed"])
                assert s not in out, f"{method} seed {s} twice"
                out[s] = r
    return out


def main():
    say(f"# verify_is1.py run {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    ledger = [json.loads(x) for x in (ROOT / "results" / "ledger.jsonl").read_text().splitlines() if x.strip()]
    tables, sigma, ids = {}, {}, {}
    for d, h in HORIZON.items():
        rows = [r for r in ledger if r["item"] == "E1" and r["dataset"] == d and int(r["horizon"]) == h]
        tables[d] = MyTable(rows)
        sigma[d] = tables[d].seed_sd()
        sp = Space(tables[d].ids)
        assert sp.ids == tables[d].ids, "feasible set differs from table ids"
        ids[d] = tables[d].ids
        say(f"{d}: {len(rows)} E1 rows, {len(ids[d])} configs, pooled seed SD {sigma[d]:.6f}")
    results = {}

    # ---------------------------------------------------------------- copies: recompute mapping hash, check jobs' logs
    say("\n## copies.jsonl hashes against the registered mapping (own sha256 of sorted mapping items)")
    mappings = {}
    bad_copies, n_copy_entries = [], 0
    for d in HORIZON:
        sp = Space(ids[d])
        base = ROOT / "results" / "is1" / "search" / SETTING[d]
        logged = [e for f in sorted(base.rglob("copies.jsonl")) for e in jsonl(f)]
        for e in logged:
            n_copy_entries += 1
            m = copy_mapping(sp, d, e["seed"], e["copy"])
            mappings[(d, e["seed"], e["copy"])] = m
            h = hashlib.sha256(json.dumps(sorted(m.items())).encode()).hexdigest()
            if h != e["sha256"]:
                bad_copies.append((d, e["seed"], e["copy"]))
            if e["copy"] != "real":
                assert sorted(m) == ids[d] and sorted(m.values()) == ids[d], "copy is not a bijection"
    say(f"{n_copy_entries} logged copies, {len(bad_copies)} hash mismatches {bad_copies[:3]}")
    results["copies_ok"] = not bad_copies

    def mapping_for(d, seed, copy):
        key = (d, seed, copy)
        if key not in mappings:
            mappings[key] = copy_mapping(Space(ids[d]), d, seed, copy)
        return mappings[key]

    # ---------------------------------------------------------------------------------------- check 1: IS claim
    say("\n## Check 1: IS (is1_league2_<X> on copies, LQ50, vs random_replay 0..499, two-sample)")
    ref_cache = {}
    replay_lq = {}
    for d in HORIZON:
        rep = {s: random_replay(tables[d], ids[d], s) for s in range(500)}
        # sanity: my replay reproduces E3's random runs' charges at seeds 0..29
        e3 = runs_in(f"results/search/E3/{SETTING[d]}", "random")
        same = sum(1 for s in e3 if [c[0] for c in e3[s]["charges"]] == [c[0] for c in rep[s]["charges"]]
                   and [c[2] for c in e3[s]["charges"]] == [c[2] for c in rep[s]["charges"]])
        say(f"{d}: own replay reproduces E3 random charges (ids and epochs) at {same}/{len(e3)} seeds")
        ident = {c: c for c in ids[d]}
        replay_lq[d] = {b: [lq(rep[s], d, tables[d], ident, sigma[d], b, ref_cache) for s in range(500)] for b in (LQ25, LQ50)}
        say(f"{d}: random_replay LQ50 mean {np.mean(replay_lq[d][LQ50]):.4f} sd {np.std(replay_lq[d][LQ50], ddof=1):.4f}; "
            f"LQ25 mean {np.mean(replay_lq[d][LQ25]):.4f}")
    is_p = {}
    for d in HORIZON:
        arm = f"is1_league2_{d}"
        held = runs_in(f"results/is1/search/{SETTING[d]}", arm + "_heldout")
        twin = runs_in(f"results/is1/search/{SETTING[d]}", arm + "_heldtwin")
        seeds = sorted(set(held) & set(twin) & set(range(20)))
        a = {}
        for s in seeds:
            v1 = lq(held[s], d, tables[d], mapping_for(d, s, "heldout"), sigma[d], LQ50, ref_cache)
            v2 = lq(twin[s], d, tables[d], mapping_for(d, s, "heldtwin"), sigma[d], LQ50, ref_cache)
            a[s] = (v1 + v2) / 2
        a_list, b_list = [a[s] for s in seeds], replay_lq[d][LQ50]
        diff, p = perm_two_sample(a_list, b_list, seed=0)
        _, p2 = perm_two_sample(a_list, b_list, seed=7)
        lo, hi = boot_two_sample(a_list, b_list, seed=0)
        lo2, hi2 = boot_two_sample(a_list, b_list, seed=7)
        a25 = [(lq(held[s], d, tables[d], mapping_for(d, s, "heldout"), sigma[d], LQ25, ref_cache)
                + lq(twin[s], d, tables[d], mapping_for(d, s, "heldtwin"), sigma[d], LQ25, ref_cache)) / 2 for s in seeds]
        d25 = float(np.mean(a25) - np.mean(replay_lq[d][LQ25]))
        lo25, hi25 = boot_two_sample(a25, replay_lq[d][LQ25], seed=0)
        is_p[d] = p
        results[("IS", d)] = {"n": (len(a_list), len(b_list)), "diff": diff, "low": lo, "high": hi, "p": p,
                              "p_seed7": p2, "low_seed7": lo2, "high_seed7": hi2, "lq25": (d25, lo25, hi25),
                              "a_values": a_list}
        say(f"{d} IS: n {len(a_list)}/{len(b_list)}; IS mean {np.mean(a_list):.4f}; diff {diff:+.4f} "
            f"[{lo:+.4f}, {hi:+.4f}] (boot seed 0; seed 7: [{lo2:+.4f}, {hi2:+.4f}]); p {p:.3g} (MC seed 0; seed 7: {p2:.3g}); "
            f"LQ25 {d25:+.4f} [{lo25:+.4f}, {hi25:+.4f}]")

    # ---------------------------------------------------------------------------------------- check 2: MEM claim
    say("\n## Check 2: MEM (is1_norelabel2_<X> vs random, fresh@25+50, paired by search seed)")
    mem_p = {}
    fresh_all = {}
    for d in HORIZON:
        chosen = {}
        for item in ("PICK_E4B", "PICK_IS1"):  # PICK_E4B first: it is kept for a (config, seed) in both
            for r in ledger:
                if r["item"] != item or r["dataset"] != d or int(r["horizon"]) != HORIZON[d]:
                    continue
                if item == "PICK_IS1":
                    assert (r.get("device"), r.get("gpu")) == PICK_DEVICE, "PICK_IS1 row off the registered device"
                chosen.setdefault((r["config_id"], int(r["seed"])), r)
        by_cfg = defaultdict(dict)
        for (c, s), r in chosen.items():
            by_cfg[c][s] = float(r["best_val_mse"])
        fresh = {c: float(np.mean([v[4001], v[4002]])) for c, v in by_cfg.items() if 4001 in v and 4002 in v}
        fresh_all[d] = fresh
        both = sum(1 for (c, s) in chosen if any(r["item"] == "PICK_IS1" and r["config_id"] == c and int(r["seed"]) == s
                                                for r in ledger) and chosen[(c, s)]["item"] == "PICK_E4B")
        say(f"{d}: fresh union {len(chosen)} (config, seed) rows, {len(fresh)} configs with both fresh seeds; "
            f"(config, seed) present in both items and taken from PICK_E4B: {both}")

        def fresh_value(run):
            vals = []
            for b in (25, 50):
                inc = None
                for spent, cid in run["trace"]:
                    if spent <= b * FULL:
                        inc = cid
                    else:
                        break
                if inc is None or inc not in fresh:
                    return None
                vals.append(fresh[inc])
            return float(np.mean(vals))

        mem = runs_in(f"results/is1/search/{SETTING[d]}", f"is1_norelabel2_{d}")
        rnd = runs_in(f"results/search/E3/{SETTING[d]}", "random")
        reg_seeds = REG["tables"][d]["arms"][f"is1_norelabel2_{d}"]["seeds"]
        a, b = {}, {}
        for s in reg_seeds:
            if s in mem and s in rnd:
                va, vb = fresh_value(mem[s]), fresh_value(rnd[s])
                if va is not None and vb is not None:
                    a[s], b[s] = va, vb
        seeds = sorted(set(a) & set(b))
        a_list, b_list = [a[s] for s in seeds], [b[s] for s in seeds]
        diff, p, how = signflip_paired(a_list, b_list, seed=0)
        _, p2, _ = signflip_paired(a_list, b_list, seed=7)
        lo, hi = boot_paired(a_list, b_list, seed=0)
        lo2, hi2 = boot_paired(a_list, b_list, seed=7)
        neg = int((np.array(a_list) < np.array(b_list)).sum())
        mem_p[d] = p
        results[("MEM", d)] = {"n": len(seeds), "diff": diff, "low": lo, "high": hi, "p": p, "how": how,
                               "p_seed7": p2, "low_seed7": lo2, "high_seed7": hi2, "negative_pairs": neg,
                               "a_values": a_list, "b_values": b_list}
        say(f"{d} MEM: {len(seeds)} pairs (seeds {seeds[0]}..{seeds[-1]}); diff {diff:+.5f} [{lo:+.5f}, {hi:+.5f}] "
            f"(boot seed 0; seed 7: [{lo2:+.5f}, {hi2:+.5f}]); sign-flip p {p:.4g} ({how}; seed 7: {p2:.4g}); "
            f"negative pairs {neg}/{len(seeds)}")

    # ---------------------------------------------------------------------------------------- Holm over the family
    say("\n## Holm over the registered family IS1 (2 tests, both ETTh1)")
    fam = {"IS ETTh1": is_p["ETTh1"], "MEM ETTh1": mem_p["ETTh1"]}
    rej = holm(fam)
    for k, v in fam.items():
        tbl = k.split()[1]
        role = k.split()[0]
        r = results[(role, tbl)]
        predicted_dir = rej[k] and r["diff"] < 0 and r["high"] < 0
        say(f"{k}: p {v:.3g} -> Holm {'reject' if rej[k] else 'no'}; interval entirely below 0: {r['high'] < 0}; "
            f"rejection in the predicted direction: {predicted_dir}")
        results[(role, tbl)]["holm"] = bool(rej[k])
        results[(role, tbl)]["predicted_direction"] = bool(predicted_dir)
    for d in ("ILI",):
        say(f"ILI (descriptive, outside the family): IS p {is_p['ILI']:.3g}, MEM p {mem_p['ILI']:.3g}; "
            f"IS interval contains 0: {results[('IS', 'ILI')]['low'] < 0 < results[('IS', 'ILI')]['high']}; "
            f"MEM interval contains 0: {results[('MEM', 'ILI')]['low'] < 0 < results[('MEM', 'ILI')]['high']}")

    # ---------------------------------------------------------------------------------------- manipulation check
    say("\n## Manipulation check (descriptive): is1_norelabel2_<X> on copies LQ50 vs random_replay")
    for d in HORIZON:
        arm = f"is1_norelabel2_{d}"
        held = runs_in(f"results/is1/search/{SETTING[d]}", arm + "_heldout")
        twin = runs_in(f"results/is1/search/{SETTING[d]}", arm + "_heldtwin")
        seeds = sorted(set(held) & set(twin))
        a = [(lq(held[s], d, tables[d], mapping_for(d, s, "heldout"), sigma[d], LQ50, ref_cache)
              + lq(twin[s], d, tables[d], mapping_for(d, s, "heldtwin"), sigma[d], LQ50, ref_cache)) / 2 for s in seeds]
        diff, p = perm_two_sample(a, replay_lq[d][LQ50], seed=0)
        lo, hi = boot_two_sample(a, replay_lq[d][LQ50], seed=0)
        results[("MANIP", d)] = {"n": len(a), "diff": diff, "low": lo, "high": hi, "p": p}
        say(f"{d}: n {len(a)}/500; diff {diff:+.4f} [{lo:+.4f}, {hi:+.4f}] p {p:.3g}; interval entirely below 0: {hi < 0}")
        real = runs_in(f"results/is1/search/{SETTING[d]}", arm)
        ident = {c: c for c in ids[d]}
        ar = [lq(real[s], d, tables[d], ident, sigma[d], LQ50, ref_cache) for s in sorted(real)]
        dr, pr = perm_two_sample(ar, replay_lq[d][LQ50], seed=0)
        lor, hir = boot_two_sample(ar, replay_lq[d][LQ50], seed=0)
        results[("MEMREAL", d)] = {"n": len(ar), "diff": dr, "low": lor, "high": hir, "p": pr}
        say(f"{d}: MEM on the real table LQ50 vs replay: n {len(ar)}/500; {dr:+.4f} [{lor:+.4f}, {hir:+.4f}] p {pr:.3g}")

    # ---------------------------------------------------------------------------------------- check 3: PICK_IS1 rows
    say("\n## Check 3: PICK_IS1 ledger rows")
    pick_rows = [r for r in ledger if r["item"] == "PICK_IS1"]
    cnt = Counter((r["dataset"], int(r["horizon"]), int(r["seed"])) for r in pick_rows)
    bad = [r["row_id"] for r in pick_rows if r.get("device") != PICK_DEVICE[0] or r.get("gpu") != PICK_DEVICE[1]
           or int(r["seed"]) not in (4001, 4002) or not str(r.get("git_hash", "")).startswith("7cb57ba2")]
    say(f"rows {len(pick_rows)}; per (dataset, horizon, seed): {dict(sorted(cnt.items()))}; "
        f"rows failing device/gpu/seed/git checks: {len(bad)}")
    say(f"git hashes on PICK_IS1 rows: {sorted({r.get('git_hash') for r in pick_rows})}")
    say(f"diverged flags: {Counter(bool(r.get('diverged')) for r in pick_rows)}")
    ids_ok = True
    for d in HORIZON:
        listed = (ROOT / "results" / "is1" / "picks" / f"{SETTING[d]}_ids_1.txt").read_text().split()
        have = defaultdict(set)
        for r in pick_rows:
            if r["dataset"] == d:
                have[r["config_id"]].add(int(r["seed"]))
        missing = [c for c in listed if have.get(c) != {4001, 4002}]
        extra = sorted(set(have) - set(listed))
        dup = Counter(c for c in listed)
        say(f"{d}: {len(listed)} ids listed ({sum(v > 1 for v in dup.values())} duplicates), "
            f"{len(listed) - len(missing)} with rows at both seeds, {len(missing)} missing, {len(extra)} unlisted configs with rows")
        ids_ok = ids_ok and not missing and not extra
    results["check3"] = len(pick_rows) == 200 and not bad and ids_ok and dict(cnt) == {
        ("ETTh1", 336, 4001): 59, ("ETTh1", 336, 4002): 59, ("ILI", 24, 4001): 41, ("ILI", 24, 4002): 41}

    # ---------------------------------------------------------------------------------------- check 4: provenance
    say("\n## Check 4: provenance of IS1 search records and preflights")
    seen = {"gpu": Counter(), "git": Counter(), "tarball": Counter(), "backend": Counter(), "item": Counter(),
            "train_gpu": Counter(), "train_git": Counter()}
    n_rec = n_train = n_pre = 0
    missing_fields = []
    hosts, jobids = set(), set()
    pre_not_ok = 0
    for d in HORIZON:
        base = ROOT / "results" / "is1" / "search" / SETTING[d]
        for f in sorted(base.rglob("*_runs.jsonl")):
            for r in jsonl(f):
                n_rec += 1
                env = r.get("env") or {}
                seen["gpu"][env.get("gpu_name")] += 1
                seen["git"][env.get("git_hash")] += 1
                seen["backend"][env.get("backend")] += 1
                seen["item"][r.get("item", env.get("item"))] += 1
                if not env.get("host") or not env.get("slurm_job_id") or env.get("backend") != "hpc:login-a":
                    missing_fields.append(f"{r['method']}:{r['seed']}")
                hosts.add(env.get("host"))
                jobids.add(env.get("slurm_job_id"))
        for f in sorted(base.rglob("training.jsonl")):
            for r in jsonl(f):
                n_train += 1
                env = r.get("env") or {}
                seen["train_gpu"][env.get("gpu_name")] += 1
                seen["train_git"][env.get("git_hash")] += 1
                if not env.get("host") or not env.get("slurm_job_id") or env.get("backend") != "hpc:login-a":
                    missing_fields.append(f"training {r['job']['run_name']}")
        for f in sorted(base.rglob("preflight.json")):
            p = json.loads(f.read_text())
            n_pre += 1
            seen["git"][p.get("git_hash")] += 1
            seen["tarball"][(p.get("env_tarball") or {}).get("sha256")] += 1
            pre_not_ok += 0 if p.get("ok") else 1
            if not p.get("host") or not p.get("slurm_job_id"):
                missing_fields.append(f"preflight {f.parent.name}")
    say(f"{n_rec} search records, {n_train} training records, {n_pre} preflights; preflights not ok: {pre_not_ok}")
    say(f"gpu names (search): {dict(seen['gpu'])}; (training): {dict(seen['train_gpu'])}")
    say(f"git hashes (search + preflights): {dict(seen['git'])}; (training): {dict(seen['train_git'])}")
    say(f"env tarball sha256 (preflights): {dict(seen['tarball'])}")
    say(f"backends: {dict(seen['backend'])}; distinct hosts {len(hosts)} (names withheld), distinct Slurm job ids {len(jobids)}")
    say(f"records lacking host / Slurm job id / registered backend: {len(missing_fields)} {missing_fields[:3]}")
    adopted_sha = hashlib.sha256((ROOT / "results" / "is1" / "adopted.json").read_bytes()).hexdigest()
    sha_files = sorted((ROOT / "results" / "is1" / "search").rglob("adopted.sha256"))
    sha_bad = [f for f in sha_files if f.read_text().strip() != adopted_sha]
    say(f"adopted.json sha256 {adopted_sha}; {len(sha_files)} adopted.sha256 files, {len(sha_bad)} differ")
    results["check4"] = (len(seen["gpu"]) == 1 and len(seen["git"]) == 1 and len(seen["tarball"]) == 1
                         and list(seen["git"])[0].startswith("4f01b1ba") and not missing_fields and not sha_bad
                         and pre_not_ok == 0 and not bad_copies
                         and adopted_sha == "b52aad553624c1a64246caa4f099fe258945286faccb246677b6f9ef419db822")

    # ---------------------------------------------------------------------------------------- check 5: budget
    say("\n## Check 5: SU from results/is1/jobs/*.sacct (billing x elapsed hours, job steps excluded)")
    total = 0.0
    for f in sorted((ROOT / "results" / "is1" / "jobs").glob("*.sacct")):
        lines = [x.split("|") for x in f.read_text().splitlines() if x.strip()]
        header = lines[0]
        su = 0.0
        n_alloc = 0
        states = Counter()
        for row in lines[1:]:
            e = dict(zip(header, row))
            if "." in e["JobID"]:
                continue
            n_alloc += 1
            states[e["State"].split()[0]] += 1
            days, _, clock = e["Elapsed"].rpartition("-")
            h, m, s = (int(x) for x in clock.split(":"))
            hours = (int(days) if days else 0) * 24 + h + m / 60 + s / 3600
            billing = next((float(t.split("=")[1]) for t in e["AllocTRES"].split(",") if t.startswith("billing=")), 0.0)
            su += hours * billing
        total += su
        say(f"{f.name}: {n_alloc} allocations {dict(states)}; {su:.2f} SU")
    say(f"TOTAL {total:.1f} SU of 1000")
    results["su_total"] = total
    results["check5"] = total <= 1000

    # ---------------------------------------------------------------------------------------- check 6: run counts
    say("\n## Check 6: registered run counts")
    present_total = 0
    missing_total = []
    for d in HORIZON:
        for method, arm in REG["tables"][d]["arms"].items():
            if arm["kind"] != "is1":
                continue
            runs = runs_in(arm["dir"], method)
            missing = [s for s in arm["seeds"] if s not in runs]
            extra = [s for s in runs if s not in arm["seeds"]]
            present_total += len(runs)
            missing_total += [f"{method}:{s}" for s in missing]
            say(f"{d} {method}: {len(runs)}/{len(arm['seeds'])} present, missing {missing}, unregistered seeds {extra}")
    errors = [f for f in (ROOT / "results" / "is1" / "search").rglob("errors.jsonl")]
    starts = Counter()
    for f in (ROOT / "results" / "is1" / "search").rglob("starts.jsonl"):
        for e in jsonl(f):
            if e["kind"] == "train":
                starts[e["run_name"]] += 1
    retried = [k for k, v in starts.items() if v > 1]
    say(f"present {present_total}, missing {len(missing_total)}, errors.jsonl files {len(errors)}, "
        f"training starts {len(starts)} policies, retried (started twice) {len(retried)}")
    results["check6"] = present_total == 350 and not missing_total and not errors and not retried

    # ---------------------------------------------------------------------------------------- check 7: interim look
    say("\n## Check 7: interim-look guard (Slurm times, UTC assumed as recorded; file mtimes)")
    def times(jobid):
        f = ROOT / "results" / "is1" / "jobs" / f"login-a_{jobid}.times"
        lines = [x.split("|") for x in f.read_text().splitlines() if x.strip()]
        hdr = lines[0]
        out = []
        for row in lines[1:]:
            e = dict(zip(hdr, row))
            if "." in e["JobID"] or e["Start"] in ("None", "Unknown", ""):
                continue
            out.append((datetime.fromisoformat(e["Start"]), datetime.fromisoformat(e["End"]), e["JobID"]))
        return out
    blocks = ["24403270", "24403278", "24403310", "24403412", "24403464"]
    picks = ["24405709", "24405710", "24405711"]
    aborted_picks = ["24403532", "24403533", "24403550", "24403551"]
    block_end = max(t[1] for j in blocks for t in times(j))
    block_start = min(t[0] for j in blocks for t in times(j))
    pick_start = min(t[0] for j in picks for t in times(j))
    pick_end = max(t[1] for j in picks for t in times(j))
    say(f"blocks (smoke + 4 blocks) ran {block_start} .. {block_end}; picks ran {pick_start} .. {pick_end}; "
        f"first pick start after last block end: {pick_start > block_end}")
    for j in aborted_picks:
        tt = times(j)
        if tt:
            say(f"aborted pick array {j}: {min(t[0] for t in tt)} .. {max(t[1] for t in tt)} (stopped at preflight / "
                f"setup, trained nothing per .note; after last block end: {min(t[0] for t in tt) > block_end})")
    # the .times files carry cluster-local wall-clock times; the records carry UTC. Compare the pick rows' UTC
    # finished_at with the analysis mtime (UTC) and with the picks' Slurm End (local).
    pick_rows_fin = max(datetime.fromisoformat(r["finished_at"]) for r in pick_rows)
    mtime = datetime.fromtimestamp(os.stat(ROOT / "results" / "is1" / "analysis.json").st_mtime, tz=timezone.utc)
    say(f"last PICK_IS1 finished_at (UTC) {pick_rows_fin.isoformat()}; analysis.json mtime (UTC) {mtime.isoformat()}; "
        f"analysis after last pick finished: {mtime > pick_rows_fin}")
    results["check7"] = pick_start > block_end and mtime > pick_rows_fin

    # ---------------------------------------------------------------------------------------- check 8: compare
    say("\n## Check 8: comparison with results/is1/claims.json and summary.md")
    claims = json.loads((ROOT / "results" / "is1" / "claims.json").read_text())["claims"]
    analysis = json.loads((ROOT / "results" / "is1" / "analysis.json").read_text())
    rows = {c["role"]: c for c in claims}
    for row in analysis["descriptive"]:
        if row["role"] in ("IS", "MEM"):
            rows[f"{row['role']} ILI"] = row
    discrepancies = []
    for (role, d), exp in EXPECTED.items():
        r = results[(role, d)]
        theirs = rows[role] if d == "ETTh1" else rows[f"{role} ILI"]
        iv = theirs["interval"]
        # a_values identical?
        same_a = np.allclose(theirs["a_values"], r["a_values"], atol=1e-9)
        same_b = (np.allclose(theirs["b_values"], replay_lq[d][LQ50], atol=1e-9) if role == "IS"
                  else np.allclose(theirs["b_values"], r["b_values"], atol=1e-9))
        say(f"{role} {d}: mine {r['diff']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}] p {r['p']:.3g} | "
            f"theirs {iv['mean_diff']:+.4f} [{iv['low']:+.4f}, {iv['high']:+.4f}] p {theirs['p']:.3g} | "
            f"summary.md {exp[0]:+.3f} [{exp[1]:+.3f}, {exp[2]:+.3f}] | per-seed values identical: a {same_a}, b {same_b}")
        if abs(r["diff"] - iv["mean_diff"]) > 1e-6:
            discrepancies.append(f"{role} {d}: mean diff {r['diff']} vs {iv['mean_diff']}")
        if abs(r["low"] - iv["low"]) > 0.02 * max(1e-3, abs(iv["mean_diff"]) + (iv["high"] - iv["low"])) or \
           abs(r["high"] - iv["high"]) > 0.02 * max(1e-3, abs(iv["mean_diff"]) + (iv["high"] - iv["low"])):
            discrepancies.append(f"{role} {d}: interval [{r['low']}, {r['high']}] vs [{iv['low']}, {iv['high']}]")
        if (r["high"] < 0) != (iv["high"] < 0) or (r["low"] > 0) != (iv["low"] > 0):
            discrepancies.append(f"{role} {d}: interval sign decision differs")
        if d == "ETTh1" and bool(theirs.get("rejected_after_holm")) != r["holm"]:
            discrepancies.append(f"{role} {d}: Holm decision {r['holm']} vs {theirs.get('rejected_after_holm')}")
        if not same_a or not same_b:
            discrepancies.append(f"{role} {d}: per-seed values differ")
    man = [x for x in analysis["descriptive"] if x["role"] == "manipulation check"]
    for x in man:
        r = results[("MANIP", x["table"])]
        say(f"manipulation check {x['table']}: mine {r['diff']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}] | theirs "
            f"{x['interval']['mean_diff']:+.4f} [{x['interval']['low']:+.4f}, {x['interval']['high']:+.4f}]")
        if abs(r["diff"] - x["interval"]["mean_diff"]) > 1e-6:
            discrepancies.append(f"manipulation {x['table']}: {r['diff']} vs {x['interval']['mean_diff']}")
    say(f"decision in analysis.json: {analysis['decision']}")
    say(f"discrepancies: {len(discrepancies)} {discrepancies}")
    results["discrepancies"] = discrepancies

    # ---------------------------------------------------------------------------------------- verdict
    say("\n## Summary")
    ili_is = results[("IS", "ILI")]
    ok1 = (results[("IS", "ETTh1")]["predicted_direction"] and ili_is["low"] < 0 < ili_is["high"]
           and not any("IS" in x for x in discrepancies))
    ok2 = results[("MEM", "ETTh1")]["predicted_direction"] and not any("MEM" in x for x in discrepancies)
    for name, ok in (("1 IS", ok1), ("2 MEM", ok2), ("3 PICK_IS1 rows", results["check3"]), ("4 provenance", results["check4"]),
                     ("5 budget", results["check5"]), ("6 run counts", results["check6"]), ("7 interim look", results["check7"]),
                     ("8 comparison", not discrepancies)):
        say(f"check {name}: {'PASS' if ok else 'FAIL'}")
    verdict = all([ok1, ok2, results["check3"], results["check4"], results["check5"], results["check6"], results["check7"],
                   not discrepancies])
    say(f"Verifier: {'PASS' if verdict else 'FAIL'}")
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
