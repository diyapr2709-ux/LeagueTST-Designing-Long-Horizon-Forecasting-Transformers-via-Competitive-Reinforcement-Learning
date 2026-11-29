"""Independent re-score of the K4 fallback (A33) on ETTh1 T336.

Verifier scratch script. Reads the repo at a pinned commit through git show,
writes only into this folder. Does not import scripts/picks.py. Uses the
repo only for cross-checks (Table, regret_from_trace, permutation_test, holm).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
import subprocess
import sys
from collections import Counter, deque, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning")
OUT = Path(__file__).resolve().parent
COMMIT = "87cbe6472df20fbba37a8cd6187cc3f2e4b493f1"      # K4F ILI commit; K4F inputs identical at later HEADs (checked)
ETTH1_COMMIT = "1a9ee9bb21e50dd5ccc21a18516fe217c822c021"
PRE_K4F = "94b7f806a5c4bcdd85c608486836d89f69b1f792"
TABLES = {
    # pre: ledger and ids files before this table's batch 3; hash: commit the batch-3 queue started from
    "ETTh1": {"horizon": 336, "pre": "ee3a8aa8ee83db635877d54922a089c7e8454ae9", "after": ETTH1_COMMIT,
              "hash": "ee3a8aa8ee83db635877d54922a089c7e8454ae9", "new": (-6, -2)},
    "ILI": {"horizon": 24, "pre": ETTH1_COMMIT, "after": COMMIT, "hash": ETTH1_COMMIT, "new": (-2, None)},
}
DATASET = sys.argv[1]
HORIZON = TABLES[DATASET]["horizon"]
PRE_BATCH3 = TABLES[DATASET]["pre"]
SETTING = f"{DATASET}_T{HORIZON}"
FULL = 30
BUDGET_EPOCHS = 100 * FULL
BUDGETS = (25, 50, 100)
FRESH = (4001, 4002)
FIELDS = ("patch_len", "stride", "n_layers", "n_heads", "d_model", "ff_ratio", "dropout", "instance_norm")
POP, TOUR = 20, 5

problems: list[str] = []
notes: list[str] = []


def check(cond, msg):
    if not cond:
        problems.append(msg)
    return bool(cond)


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def git_bytes(spec: str) -> bytes:
    return subprocess.run(["git", "show", spec], cwd=ROOT, capture_output=True, check=True).stdout


def jsonl(text: str) -> list[dict]:
    return [json.loads(l) for l in text.splitlines() if l.strip()]


# ---------------------------------------------------------------- inputs (pinned)
HEAD = git("rev-parse", "HEAD").strip()
K4F_INPUTS = ["results/ledger.jsonl", "results/picks", "results/search/K4F", "results/search/E3", "results/search/E4",
              "results/runs/PICK", "leaguetst/search/replay.py", "leaguetst/eval/stats.py", "leaguetst/eval/rescore.py", "scripts/picks.py"]
changed_since = [f for f in git("diff", "--name-only", COMMIT, HEAD, "--", *K4F_INPUTS).split()
                 if not f.endswith(("summary.md", "summary.json", "budget.json"))]  # summaries are not read by picks.py
inputs_same_at_head = not changed_since
check(inputs_same_at_head, f"K4F inputs changed between {COMMIT[:8]} and HEAD {HEAD[:8]}: {changed_since}")
notes.append("files under the K4F inputs changed after the pinned commit (not read by picks.py): "
             + ", ".join(f for f in git("diff", "--name-only", COMMIT, HEAD, "--", *K4F_INPUTS).split() if f not in changed_since))
ledger_text = git_bytes(f"{COMMIT}:results/ledger.jsonl").decode()
ledger_lines = [l for l in ledger_text.splitlines() if l.strip()]
rows = [json.loads(l) for l in ledger_lines]
e1 = [r for r in rows if r["item"] == "E1" and r["dataset"] == DATASET and int(r["horizon"]) == HORIZON]

# ---------------------------------------------------------------- my table
ID_RE = re.compile(r"^p(\d+)s(\d+)l(\d+)h(\d+)d(\d+)f(\d+)r(\d+)n([01])([im])$")


def parse_id(cid: str) -> dict:
    m = ID_RE.match(cid)
    if not m:
        raise ValueError(cid)
    p, s, l, h, d, f, r, n, mode = m.groups()
    p, s = int(p), int(s)
    if s == p:
        stride = "full"
    elif 2 * s == p:
        stride = "half"
    else:
        raise ValueError(f"{cid}: stride neither half nor full")
    return {"patch_len": p, "stride": stride, "n_layers": int(l), "n_heads": int(h), "d_model": int(d),
            "ff_ratio": int(f), "dropout": int(r) / 10, "instance_norm": n == "1", "mode": mode, "stride_int": s}


dup_e1 = Counter((r["config_id"], int(r["seed"])) for r in e1)
check(max(dup_e1.values()) == 1, f"E1 has duplicate (config, seed) rows: {[k for k, v in dup_e1.items() if v > 1][:5]}")
finite = [float(r["best_val_mse"]) for r in e1 if math.isfinite(float(r["best_val_mse"]))]
penalty = 10.0 * max(finite)
obs: dict[str, dict[int, tuple[float, int]]] = {}
n_diverged = 0
for r in e1:
    best = float(r["best_val_mse"])
    if not math.isfinite(best):
        best = penalty
        n_diverged += 1
    obs.setdefault(r["config_id"], {})[int(r["seed"])] = (best, max(1, int(r["epochs_run"])))
    mc, ch = r["model_config"], parse_id(r["config_id"])
    check(mc["patch_len"] == ch["patch_len"] and mc["stride"] == ch["stride_int"] and mc["n_layers"] == ch["n_layers"]
          and mc["n_heads"] == ch["n_heads"] and mc["d_model"] == ch["d_model"] and mc["ff_ratio"] == ch["ff_ratio"]
          and abs(mc["dropout"] - ch["dropout"]) < 1e-12 and bool(mc["instance_norm"]) == ch["instance_norm"]
          and mc["channel_mode"] == ("independent" if ch["mode"] == "i" else "mixing"),
          f"E1 model_config does not match id {r['config_id']}")
ids = sorted(obs)
id_set = set(ids)
true = {c: float(np.mean([v[0] for v in s.values()])) for c, s in obs.items()}
choices = {c: parse_id(c) for c in ids}
check(all(choices[c]["mode"] == "i" for c in ids), "table holds channel-mixing configs")
domains = {f: sorted({choices[c][f] for c in ids}) for f in FIELDS}


def build_id(ch: dict) -> str:
    p = ch["patch_len"]
    s = p if ch["stride"] == "full" else p // 2
    return (f"p{p}s{s}l{ch['n_layers']}h{ch['n_heads']}d{ch['d_model']}f{ch['ff_ratio']}"
            f"r{round(ch['dropout'] * 10)}n{int(ch['instance_norm'])}i")


def to_id(ch: dict):
    c = build_id(ch)
    return c if c in id_set else None


check(all(build_id(choices[c]) == c for c in ids), "id round trip fails")


def dist(a: str, b: str) -> int:
    return sum(choices[a][f] != choices[b][f] for f in FIELDS)


one_field: dict[str, list[str]] = {}
for c in ids:
    base = choices[c]
    out = set()
    for name in FIELDS:
        for value in domains[name]:
            if value == base[name]:
                continue
            child = to_id({**base, name: value})
            if child is not None:
                out.add(child)
    one_field[c] = sorted(out)
    check(all(dist(c, x) == 1 for x in out), f"one-field set of {c} holds a config at distance != 1")

# pooled seed SD (observation noise on one-seed tables), my implementation
multi = [s for s in obs.values() if len(s) >= 2]
exclude = None
if len(multi) < len(obs) / 2:
    shared = set.intersection(*(set(s) for s in obs.values()))
    exclude = min(shared) if shared else None
variances = []
for s in multi:
    vals = [v[0] for sd, v in s.items() if sd != exclude]
    if len(vals) >= 2:
        variances.append(np.var(vals, ddof=1))
seed_sd = float(np.sqrt(np.mean(variances)))
single_share = sum(len(obs[c]) == 1 for c in ids) / len(ids)
noise_sd = seed_sd if single_share > 0.5 else 0.0
most = max(len(s) for s in obs.values())
ref = {c: v for c, v in true.items() if len(obs[c]) == most}
best_id = min(ref, key=ref.get)


def drawn(run_seed: int, cid: str) -> int:
    seeds = sorted(obs[cid])
    d = hashlib.sha256(f"{run_seed}:{cid}".encode()).hexdigest()
    return seeds[int(d[:12], 16) % len(seeds)]


_obs_cache: dict = {}


def observed(run_seed: int, cid: str, sd: float):
    key = (run_seed, cid, sd)
    if key not in _obs_cache:
        s = drawn(run_seed, cid)
        best, ep = obs[cid][s]
        if sd > 0 and len(obs[cid]) == 1:
            d = hashlib.sha256(f"noise:{run_seed}:{cid}".encode()).hexdigest()
            off = float(np.random.default_rng(int(d[:15], 16)).normal(0.0, sd))
            best = max(best + off, 1e-9)
        _obs_cache[key] = (s, best, ep)
    return _obs_cache[key]


def trace_from_charges(run_seed: int, charges: list, sd: float) -> list:
    spent, vals, tr = 0, {}, []
    for cid, oseed, extra, kind, read_epoch in charges:
        spent += int(extra)
        if kind == "full" and cid not in vals:
            vals[cid] = observed(run_seed, cid, sd)[1]
            inc = min(vals, key=vals.get)
            tr.append([spent, inc])
    return tr


def incumbent(trace, budget_epochs: int):
    inc = None
    for spent, cid in trace:
        if spent <= budget_epochs:
            inc = cid
        else:
            break
    return inc


class Exhausted(Exception):
    pass


def my_nearest(base: dict, rng, seen: set) -> str:
    best, bd = [], None
    for c in ids:
        if c in seen:
            continue
        d = sum(choices[c][f] != base[f] for f in FIELDS)
        if bd is None or d < bd:
            best, bd = [c], d
        elif d == bd:
            best.append(c)
    if not best:
        raise Exhausted
    return best[rng.integers(len(best))]


def my_mutate(parent: str, rng, seen: set, tries: int = 200) -> str:
    base = choices[parent]
    for _ in range(tries):
        name = FIELDS[rng.integers(len(FIELDS))]
        options = [v for v in domains[name] if v != base[name]]
        if not options:
            continue
        child = to_id({**base, name: options[rng.integers(len(options))]})
        if child is None:
            continue
        if child not in seen:
            return child
    return my_nearest(base, rng, seen)


def replica_re(run_seed: int, sd: float) -> list:
    rng = np.random.default_rng(run_seed + 1_000_003)
    spent, charges, seen, pop = 0, [], set(), deque()

    def charge(cid):
        nonlocal spent
        s, v, ep = observed(run_seed, cid, sd)
        if spent + ep > BUDGET_EPOCHS:
            raise Exhausted
        spent += ep
        charges.append([cid, s, ep, "full", ep])
        return v

    try:
        for idx in rng.permutation(len(ids))[:POP]:
            cid = ids[idx]
            pop.append((cid, charge(cid)))
            seen.add(cid)
        while True:
            picks = rng.choice(len(pop), size=min(TOUR, len(pop)), replace=False)
            parent = min((pop[i] for i in picks), key=lambda t: t[1])[0]
            child = my_mutate(parent, rng, seen)
            pop.append((child, charge(child)))
            seen.add(child)
            pop.popleft()
    except Exhausted:
        pass
    return charges


# ---------------------------------------------------------------- runs (pinned)
def runs_in(item: str) -> list[dict]:
    names = sorted(n for n in git("ls-tree", "--name-only", f"{COMMIT}:results/search/{item}/{SETTING}").split()
                   if n.endswith("_runs.jsonl"))
    out = []
    for n in names:
        out += jsonl(git_bytes(f"{COMMIT}:results/search/{item}/{SETTING}/{n}").decode())
    return out


search_items = sorted(n for n in git("ls-tree", "--name-only", f"{COMMIT}:results/search").split())
all_runs = []
for item in search_items:
    try:
        all_runs += runs_in(item)
    except subprocess.CalledProcessError:
        pass  # item has no ETTh1_T336 folder at this commit (E4smoke)
dup_runs = Counter((r["method"], int(r["seed"])) for r in all_runs)
check(max(dup_runs.values()) == 1, f"duplicate (method, seed) runs: {[k for k, v in dup_runs.items() if v > 1][:5]}")
qwen = sorted((r for r in all_runs if r["method"] == "qwen_re"), key=lambda r: r["seed"])
re_runs = {int(r["seed"]): r for r in all_runs if r["method"] == "re"}

# ---------------------------------------------------------------- 1. records
rec = {"table": {"configs": len(ids), "rows": len(e1), "diverged": n_diverged, "seed_sd": seed_sd, "noise_sd": noise_sd,
                 "single_seed_share": single_share, "best_id": best_id, "best_true": ref[best_id]}}
check([r["seed"] for r in qwen] == list(range(10)), f"qwen_re seeds are {[r['seed'] for r in qwen]}")
max_epochs = max(ep for s in obs.values() for _, ep in s.values())

# RE replica on all 30 E3 seeds: validates my reproduction of the RNG stream, mutation and oracle
re_replica = {}
for s, run in sorted(re_runs.items()):
    mine = replica_re(s, noise_sd)
    same = mine == [[c[0], int(c[1]), int(c[2]), c[3], int(c[4])] for c in run["charges"]]
    re_replica[s] = same
    check(same, f"RE replica differs from E3 re seed {s}")
    tr = trace_from_charges(s, run["charges"], float(run["noise_sd"]))
    check(tr == [[int(a), b] for a, b in run["trace"]], f"E3 re seed {s}: trace does not recount from charges")
rec["re_replica_matches"] = sum(re_replica.values())

per_seed = {}
for run in qwen:
    s = int(run["seed"])
    ch = [[c[0], int(c[1]), int(c[2]), c[3], int(c[4])] for c in run["charges"]]
    cids = [c[0] for c in ch]
    info = {}
    sd = float(run["noise_sd"])
    check(abs(sd - noise_sd) < 1e-15, f"seed {s}: noise_sd {sd} vs mine {noise_sd}")
    spent = sum(c[2] for c in ch)
    info["spent"] = spent
    check(spent == run["spent"], f"seed {s}: sum of charges {spent} != spent {run['spent']}")
    check(spent <= BUDGET_EPOCHS, f"seed {s}: spent {spent} > {BUDGET_EPOCHS}")
    check(len(set(cids)) == len(cids), f"seed {s}: a config charged twice")
    check(run["lookups"] == len(ch) == len(run["trace"]), f"seed {s}: lookups {run['lookups']}, charges {len(ch)}, trace {len(run['trace'])}")
    check(all(c in id_set for c in cids), f"seed {s}: charged config not in E1 table")
    for cid, oseed, extra, kind, read_epoch in ch:
        exp_seed = drawn(s, cid)
        ep = obs[cid][exp_seed][1]
        check(kind == "full" and oseed == exp_seed and extra == ep and read_epoch == ep,
              f"seed {s}: charge {cid} ({oseed}, {extra}, {kind}, {read_epoch}) expected ({exp_seed}, {ep}, full, {ep})")
    # first 20 full charges equal RE's for the same seed
    re_ch = [[c[0], int(c[1]), int(c[2]), c[3], int(c[4])] for c in re_runs[s]["charges"]]
    info["first20_equal_re"] = ch[:POP] == re_ch[:POP]
    check(info["first20_equal_re"], f"seed {s}: first 20 charges differ from E3 re")
    # trace recount
    tr = trace_from_charges(s, ch, sd)
    info["trace_recounts"] = tr == [[int(a), b] for a, b in run["trace"]]
    check(info["trace_recounts"], f"seed {s}: trace does not recount from charges")
    # one field from a member of the aging population (last 20 charges)
    off = [k for k in range(POP, len(cids)) if not any(dist(m, cids[k]) == 1 for m in cids[k - POP:k])]
    info["children"] = len(cids) - POP
    info["children_not_one_field_from_population"] = [(k, cids[k]) for k in off]
    # reproduce the RNG stream: initial population, tournament, parent, fallback mutation
    rng = np.random.default_rng(s + 1_000_003)
    init = [ids[i] for i in rng.permutation(len(ids))[:POP]]
    info["initial_population_from_rng"] = init == cids[:POP]
    check(info["initial_population_from_rng"], f"seed {s}: initial population differs from the RNG stream")
    pop = deque((c, observed(s, c, sd)[1]) for c in cids[:POP])
    seen = set(cids[:POP])
    calls = model = fb = 0
    reasons = Counter()
    not_parent_child, fallback_events = [], []
    k = POP
    final = None
    while True:
        picks = rng.choice(len(pop), size=min(TOUR, len(pop)), replace=False)
        parent = min((pop[i] for i in picks), key=lambda t: t[1])[0]
        calls += 1
        opts = [c for c in one_field[parent] if c not in seen]
        if k >= len(cids):  # the last call: its child would exceed the budget
            remaining = BUDGET_EPOCHS - spent
            if opts:
                model += 1
                reasons["model child"] += 1
                costs = [observed(s, o, sd)[2] for o in opts]
                final = {"kind": "model", "remaining": remaining, "options": len(opts),
                         "options_over_budget": sum(c > remaining for c in costs)}
                check(any(c > remaining for c in costs), f"seed {s}: no allowed child could exceed the remaining {remaining}")
            else:
                fb += 1
                reasons["no unseen one-field child"] += 1
                child = my_mutate(parent, rng, seen)
                cost = observed(s, child, sd)[2]
                final = {"kind": "fallback", "remaining": remaining, "child": child, "cost": cost}
                check(cost > remaining, f"seed {s}: fallback child {child} costs {cost} <= remaining {remaining}")
            break
        child = cids[k]
        if opts:
            model += 1
            reasons["model child"] += 1
            if child not in opts:
                not_parent_child.append((k, parent, child, dist(parent, child)))
        else:
            fb += 1
            reasons["no unseen one-field child"] += 1
            expected = my_mutate(parent, rng, seen)
            fallback_events.append({"index": k, "parent": parent, "child": child, "expected_child": expected,
                                    "match": expected == child, "distance_to_parent": dist(parent, child),
                                    "min_distance_to_population": min(dist(m, child) for m, _ in pop),
                                    "parent_one_field_configs": len(one_field[parent])})
            check(expected == child, f"seed {s}: fallback child {child} != RE mutation {expected}")
        pop.append((child, observed(s, child, sd)[1]))
        seen.add(child)
        pop.popleft()
        k += 1
    check(not not_parent_child, f"seed {s}: children not one field from the tournament parent: {not_parent_child[:3]}")
    info["children_one_field_from_tournament_parent"] = (len(cids) - POP) - len(not_parent_child) - len(fallback_events)
    info["fallback_events"] = fallback_events
    info["final_call"] = final
    info["counts_mine"] = {"mutation_calls": calls, "model_children": model, "fallbacks": fb, "reasons": dict(reasons)}
    info["counts_file"] = {"mutation_calls": run["mutation_calls"], "model_children": run["model_children"],
                           "fallbacks": run["fallbacks"], "reasons": run["reasons"]}
    check(info["counts_mine"] == info["counts_file"], f"seed {s}: counts {info['counts_mine']} vs file {info['counts_file']}")
    check(calls == len(cids) - POP + 1, f"seed {s}: calls != children + 1")
    check(BUDGET_EPOCHS - spent < max_epochs, f"seed {s}: {BUDGET_EPOCHS - spent} epochs left, a child could still fit")
    # off-population children other than registered fallbacks are violations
    fb_idx = {e["index"] for e in fallback_events}
    check(all(k in fb_idx for k, _ in off), f"seed {s}: non-fallback child not one field from the population: {off}")
    info["meta"] = {k2: run[k2] for k2 in ("device", "machine", "torch", "model", "revision", "git_hash", "k")}
    per_seed[s] = info
rec["per_seed"] = per_seed

# ---------------------------------------------------------------- cross-checks with the repo's Table / regret_from_trace
sys.path.insert(0, str(ROOT))
from leaguetst.search.replay import FULL_RUN_EPOCHS, Table, no_incumbent_value, regret_from_trace  # noqa: E402
from leaguetst.eval.stats import holm as lib_holm, permutation_test as lib_perm  # noqa: E402

T = Table(e1)
check(FULL_RUN_EPOCHS == FULL, "FULL_RUN_EPOCHS differs")
check(T.ids == ids and all(T.true_value(c) == true[c] for c in ids), "my table differs from Table")
check(T.seed_sd() == seed_sd, f"seed_sd {seed_sd} vs Table {T.seed_sd()}")
check(T.best_id == best_id, "best id differs")
fallback_value = no_incumbent_value(T)
try:
    from leaguetst.search.replay import Space  # cross-check only
    SP = Space(T.ids)
    check(SP.ids == ids, "Space ids differ from the table ids")
    check({f: list(SP.domains[f]) for f in FIELDS} == {f: list(domains[f]) for f in FIELDS}, "Space domains differ from mine")
    rec["space_crosscheck"] = "Space(table.ids).ids and .domains equal mine"
except Exception as error:  # noqa: BLE001
    rec["space_crosscheck"] = f"not run: {error}"

# ---------------------------------------------------------------- 2. picks
def fresh_from(rows_: list[dict]) -> tuple[dict, dict, Counter]:
    by_cfg = defaultdict(dict)
    dup = Counter()
    for r in rows_:
        if r["item"] == "PICK" and r["dataset"] == DATASET and int(r["horizon"]) == HORIZON:
            dup[(r["config_id"], int(r["seed"]))] += 1
            by_cfg[r["config_id"]][int(r["seed"])] = r["best_val_mse"]
    fr = {c: float(np.mean([v[s] for s in FRESH])) for c, v in by_cfg.items() if all(s in v for s in FRESH)}
    return fr, by_cfg, dup


fresh, by_cfg, dup_pick = fresh_from(rows)
check(max(dup_pick.values()) == 1, f"duplicate PICK rows: {[k for k, v in dup_pick.items() if v > 1][:5]}")
pre_text = git_bytes(f"{PRE_BATCH3}:results/ledger.jsonl").decode()
fresh_before, _, _ = fresh_from(jsonl(pre_text))

picks = []  # (method, seed, budget, cid)
lib_mismatch = 0
for run in all_runs:
    for b in BUDGETS:
        mine = incumbent(run["trace"], b * FULL)
        _, theirs = regret_from_trace(run["trace"], T, b * FULL_RUN_EPOCHS, fallback_value)
        lib_mismatch += mine != theirs
        picks.append((run["method"], int(run["seed"]), b, mine))
check(lib_mismatch == 0, f"{lib_mismatch} picks differ from regret_from_trace")

qpicks = {(s, b): c for m, s, b, c in picks if m == "qwen_re"}
rpicks = {(s, b): c for m, s, b, c in picks if m == "re"}
check(all(qpicks[(s, b)] is not None for s in range(10) for b in BUDGETS), "a qwen_re cell has no incumbent")
for (s, b), c in qpicks.items():
    check(c in fresh, f"qwen_re seed {s} @{b}: pick {c} has no rows at both fresh seeds")
rec["qwen_re_picks"] = {f"seed {s}": {str(b): qpicks[(s, b)] for b in BUDGETS} for s in range(10)}
qset = {c for c in qpicks.values() if c}
listed_before = set()
for n in (f"{SETTING}_ids_1.txt", f"{SETTING}_ids_2.txt"):
    listed_before |= set(git_bytes(f"{PRE_BATCH3}:results/picks/{n}").decode().split())
listed_files_before = sorted(n for n in git("ls-tree", "--name-only", f"{PRE_BATCH3}:results/picks").split()
                             if n.startswith(f"{SETTING}_ids_"))
check(listed_files_before == [f"{SETTING}_ids_1.txt", f"{SETTING}_ids_2.txt"], f"ids files before batch 3: {listed_files_before}")
ids3 = git_bytes(f"{COMMIT}:results/picks/{SETTING}_ids_3.txt").decode().split()
need = sorted(qset - set(fresh_before))
expected_ids3 = sorted(qset - set(fresh_before) - listed_before)
rec["ids_3"] = {"file": ids3, "qwen_re_picks_without_fresh_rows_before_batch3": need,
                "collect_rule_expected": expected_ids3, "distinct_qwen_re_picks": len(qset),
                "already_reseeded_before_batch3": len(qset & set(fresh_before))}
check(ids3 == need == expected_ids3, f"ids_3 {ids3} vs need {need} vs collect rule {expected_ids3}")

# the four new ledger rows
l_pre_e = git_bytes("ee3a8aa8ee83db635877d54922a089c7e8454ae9:results/ledger.jsonl").decode()
l_e = git_bytes(f"{ETTH1_COMMIT}:results/ledger.jsonl").decode()
grow_e = [json.loads(l) for l in l_e[len(l_pre_e):].splitlines() if l.strip()]
grow_i = [json.loads(l) for l in ledger_text[len(l_e):].splitlines() if l.strip()]
ledger_chain = {"etth1_commit_is_pre_plus_4": l_e.startswith(l_pre_e) and len(grow_e) == 4
                and all(r["dataset"] == "ETTh1" and r["item"] == "PICK" for r in grow_e),
                "ili_commit_is_etth1_plus_2": ledger_text.startswith(l_e) and len(grow_i) == 2
                and all(r["dataset"] == "ILI" and r["item"] == "PICK" for r in grow_i)}
check(all(ledger_chain.values()), f"ledger chain {ledger_chain}")
a_, b_ = TABLES[DATASET]["new"]
new_rows = rows[a_:b_]
check(new_rows == (grow_e if DATASET == "ETTh1" else grow_i), "new rows are not the batch-3 append of this table")
e1_training = {json.dumps(r["training"], sort_keys=True) for r in e1}
pick_training_before = {json.dumps(r["training"], sort_keys=True) for r in rows[:-4]
                        if r["item"] == "PICK" and r["dataset"] == DATASET and int(r["horizon"]) == HORIZON}
e1_nsamples = {r["val"]["n_samples"] for r in e1}
nr = []
for r in new_rows:
    cid, s = r["config_id"], int(r["seed"])
    ch = parse_id(cid)
    mc = r["model_config"]
    base = ROOT / "results" / "runs" / "PICK" / f"{SETTING}_s{s}"
    files = {k: base / k / f"{cid}.{ext}" for k, ext in (("records", "json"), ("perwindow", "npy"), ("ckpt", "pt"))}
    exist = {k: p.exists() for k, p in files.items()}
    tracked = {k: bool(git("ls-files", str(p.relative_to(ROOT))).strip()) for k, p in files.items()}
    sha_ok = {"perwindow": exist["perwindow"] and hashlib.sha256(files["perwindow"].read_bytes()).hexdigest() == r["perwindow_sha256"],
              "ckpt": exist["ckpt"] and hashlib.sha256(files["ckpt"].read_bytes()).hexdigest() == r["checkpoint_sha256"]}
    pw = np.load(files["perwindow"]) if exist["perwindow"] else None
    record = json.loads(files["records"].read_text()) if exist["records"] else {}
    rec_match = {k: record.get(k) == r.get(k) for k in ("config_id", "seed", "best_val_mse", "checkpoint_sha256",
                                                          "perwindow_sha256", "model_config", "training", "epochs_run")}
    hist = record.get("history", [])
    rec_match["history_val_mse_eq_val_curve"] = [e["val_mse"] for e in hist] == r["val_curve"]
    rec_match["history_train_loss_eq_train_curve"] = [e["train_loss"] for e in hist] == r["train_curve"]
    rec_match["record_device_mps"] = record.get("environment", {}).get("device") == "mps"
    rec_match["record_git_hash"] = record.get("git_hash", record.get("environment", {}).get("git_hash")) == r["git_hash"]
    rec_match["record_files_named"] = record.get("checkpoint") == f"{cid}.pt" and record.get("perwindow") == f"{cid}.npy"
    vc = r["val_curve"]
    entry = {
        "config_id": cid, "seed": s, "best_val_mse": r["best_val_mse"], "device": r["device"], "source": r["source"],
        "git_hash": r["git_hash"], "item": r["item"], "dataset": r["dataset"], "horizon": r["horizon"], "input_len": r["input_len"],
        "files_exist": exist, "files_tracked_in_git": tracked, "sha256_match": sha_ok, "record_matches_row": rec_match,
        "perwindow_n": None if pw is None else int(pw.size),
        "perwindow_mean_minus_best": None if pw is None else float(np.mean(pw.astype(np.float64)) - r["best_val_mse"]),
        "best_is_min_val_curve": float(min(vc)) == float(r["best_val_mse"]) and abs(r["val"]["mse"] - r["best_val_mse"]) < 1e-12,
        "best_epoch_consistent": int(np.argmin(vc)) + 1 == int(r["best_epoch"]),
        "epochs_charged_eq_run_eq_curve": r["epochs_charged"] == r["epochs_run"] == len(vc),
        "n_params_within_budget": r["n_params"] <= r["budget"], "val_n_samples": r["val"]["n_samples"],
        "training": r["training"],
        "training_same_as_E1": json.dumps(r["training"], sort_keys=True) in e1_training and len(e1_training) == 1,
        "training_same_as_earlier_PICK": json.dumps(r["training"], sort_keys=True) in pick_training_before and len(pick_training_before) == 1,
        "model_config_matches_id": (mc["patch_len"] == ch["patch_len"] and mc["stride"] == ch["stride_int"]
                                    and mc["n_layers"] == ch["n_layers"] and mc["n_heads"] == ch["n_heads"]
                                    and mc["d_model"] == ch["d_model"] and mc["ff_ratio"] == ch["ff_ratio"]
                                    and abs(mc["dropout"] - ch["dropout"]) < 1e-12
                                    and bool(mc["instance_norm"]) == ch["instance_norm"] and mc["channel_mode"] == "independent"),
    }
    nr.append(entry)
    check(r["item"] == "PICK" and r["dataset"] == DATASET and int(r["horizon"]) == HORIZON and s in FRESH and cid in ids3,
          f"new row {cid} s{s}: item/setting/seed/config")
    check(r["device"] == "mps", f"new row {cid} s{s}: device {r['device']}")
    check(r["source"] == f"modal:local-mps:leaguetst-runs/PICK/{SETTING}_s{s}", f"new row {cid} s{s}: source {r['source']}")
    if r["git_hash"] != TABLES[DATASET]["hash"]:
        if r["git_hash"] == TABLES[DATASET]["hash"] + "-dirty":
            notes.append(f"new row {cid} s{s}: git hash {r['git_hash']} (queue started at {TABLES[DATASET]['hash'][:8]}; "
                         "run_local marks -dirty when git status under leaguetst/ or configs/ is non-empty, untracked files included)")
        else:
            check(False, f"new row {cid} s{s}: git hash {r['git_hash']}")
    check(all(exist.values()) and all(tracked.values()), f"new row {cid} s{s}: files {exist} tracked {tracked}")
    check(all(sha_ok.values()), f"new row {cid} s{s}: sha256 {sha_ok}")
    check(all(rec_match.values()), f"new row {cid} s{s}: record differs from row {rec_match}")
    check(entry["best_is_min_val_curve"] and entry["best_epoch_consistent"] and entry["epochs_charged_eq_run_eq_curve"],
          f"new row {cid} s{s}: curve consistency")
    check(entry["training_same_as_E1"] and entry["training_same_as_earlier_PICK"], f"new row {cid} s{s}: recipe differs")
    check(entry["model_config_matches_id"] and entry["n_params_within_budget"], f"new row {cid} s{s}: config")
    check(r["val"]["n_samples"] in e1_nsamples and len(e1_nsamples) == 1, f"new row {cid} s{s}: n_samples {r['val']['n_samples']}")
    check(entry["perwindow_n"] == r["val"]["n_samples"] and abs(entry["perwindow_mean_minus_best"]) < 1e-6,
          f"new row {cid} s{s}: per-window mean off by {entry['perwindow_mean_minus_best']}")
check(sorted((e["config_id"], e["seed"]) for e in nr) == sorted((c, s) for c in ids3 for s in FRESH),
      "the 4 new rows are not ids_3 x {4001, 4002}")
check(len({r["row_id"] for r in rows}) == len(rows), "row ids not unique")
rec["new_rows"] = nr
rec["qwen_re_pick_devices"] = dict(Counter(
    ("+".join(sorted({r.get("device") or "?" for r in rows if r["item"] == "PICK" and r["dataset"] == DATASET
                      and int(r["horizon"]) == HORIZON and r["config_id"] == c and int(r["seed"]) in FRESH})))
    for c in sorted(qset)))

# blind overlap: batch-3 configs among other methods' picks in left-out cells (ids only)
values = defaultdict(list)
incomplete = Counter()
for m, s, b, c in sorted(picks, key=lambda t: (t[0], t[1], t[2], t[3] or "")):
    if c is None:
        continue
    if c not in fresh:
        incomplete[(m, b)] += 1
        continue
    values[(m, b)].append(fresh[c])
for cell in incomplete:
    values.pop(cell, None)
left_out_cfgs = {c for m, s, b, c in picks if c and (m, b) in incomplete and c not in fresh}
rec["blind_overlap"] = {"batch3_configs": ids3, "left_out_cell_configs_without_fresh": len(left_out_cfgs),
                        "overlap": sorted(set(ids3) & left_out_cfgs),
                        "batch3_configs_picked_by_other_methods": sorted({(m, s, b) for m, s, b, c in picks if c in ids3 and m != "qwen_re"})}
check(not (set(ids3) & left_out_cfgs), "batch-3 config is a pick of a left-out cell")
rec["left_out_mine"] = {f"{m} @{b}": n for (m, b), n in sorted(incomplete.items())}

# ---------------------------------------------------------------- 3. registered test
FALLBACK = {"qwen_re"}


def exact_perm_p(a, b) -> float:
    """Exact two-sided permutation p for mean(a) - mean(b), by meet in the middle over subset sums."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled = np.concatenate([a, b])
    n, k = len(pooled), len(a)
    obs_d = a.mean() - b.mean()
    total = pooled.sum()
    tol = 1e-12 * max(1.0, abs(obs_d))
    c = abs(obs_d) - tol
    if c <= 0:
        return 1.0
    alpha, beta = 1 / k + 1 / (n - k), total / (n - k)
    s_hi, s_lo = (c + beta) / alpha, (-c + beta) / alpha
    h = n // 2
    A, B = pooled[:h], pooled[h:]

    def sums(x, j):
        if j == 0:
            return np.zeros(1)
        idx = np.array(list(itertools.combinations(range(len(x)), j)))
        return x[idx].sum(axis=1)

    count = 0
    for j in range(0, k + 1):
        if j > len(A) or k - j > len(B):
            continue
        sa, sb = sums(A, j), np.sort(sums(B, k - j))
        count += int((len(sb) - np.searchsorted(sb, s_hi - sa, side="left")).sum())
        count += int(np.searchsorted(sb, s_lo - sa, side="right").sum())
    return count / math.comb(n, k)


def mc_perm_p(a, b, n_perm: int, seed: int, chunk: int = 50_000) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled = np.concatenate([a, b])
    n, k = len(pooled), len(a)
    obs_d = abs(a.mean() - b.mean())
    tol = 1e-12 * max(1.0, obs_d)
    rng = np.random.default_rng(seed)
    extreme, done = 0, 0
    total = pooled.sum()
    while done < n_perm:
        m = min(chunk, n_perm - done)
        perm = np.argsort(rng.random((m, n)), axis=1)
        sa = pooled[perm[:, :k]].sum(axis=1)
        d = sa / k - (total - sa) / (n - k)
        extreme += int((np.abs(d) >= obs_d - tol).sum())
        done += m
    return (extreme + 1) / (n_perm + 1)


def my_holm(p: dict, alpha: float = 0.05) -> dict:
    order = sorted(p.items(), key=lambda kv: kv[1])
    out, still = {}, True
    for i, (name, pv) in enumerate(order):
        still = still and pv <= alpha / (len(order) - i)
        out[name] = still
    return out


analysis = json.loads(git_bytes(f"{COMMIT}:results/picks/{SETTING}_analysis.json").decode())
test = {}
p_lib, p_exact, p_mc = {}, {}, {}
for b in BUDGETS:
    qa = [fresh[qpicks[(s, b)]] for s in range(10)]
    rb = [fresh[rpicks[(s, b)]] for s in sorted(s for s, bb in rpicks if bb == b)]
    check(qa == values[("qwen_re", b)] and rb == values[("re", b)], f"@{b}: value order differs from the cell order")
    name = f"qwen_re vs re @{b}"
    p_lib[name] = lib_perm(np.array(qa), np.array(rb))["p"]
    p_exact[name] = exact_perm_p(qa, rb)
    p_mc[name] = mc_perm_p(qa, rb, 1_000_000, 20261129 + b)
    test[name] = {"n_qwen_re": len(qa), "n_re": len(rb), "mean_qwen_re": float(np.mean(qa)), "mean_re": float(np.mean(rb)),
                  "diff_qwen_re_minus_re": float(np.mean(qa) - np.mean(rb)),
                  "median_qwen_re": float(np.median(qa)), "median_re": float(np.median(rb)),
                  "p_file": analysis["k4_fallback_vs_re"][name]["p"], "p_lib_recomputed": p_lib[name],
                  "p_exact_mine": p_exact[name], "p_mc_mine_1e6": p_mc[name],
                  "file_holm": analysis["k4_fallback_vs_re"][name]["significant_after_holm"]}
holm_mine = my_holm(p_exact)
holm_lib_file = lib_holm({k: v["p_file"] for k, v in test.items()})
holm_file_p_mine = my_holm({k: v["p_file"] for k, v in test.items()})
for name, t in test.items():
    se = math.sqrt(t["p_exact_mine"] * (1 - t["p_exact_mine"]) / 100_000)
    t["file_p_minus_exact_in_mc_se"] = (t["p_file"] - t["p_exact_mine"]) / se
    t["holm_mine_on_exact_p"] = holm_mine[name]
    t["holm_lib_on_file_p"] = holm_lib_file[name]
    t["holm_mine_on_file_p"] = holm_file_p_mine[name]
    t["win"] = bool(holm_mine[name] and t["diff_qwen_re_minus_re"] < 0)
    check(t["p_lib_recomputed"] == t["p_file"], f"{name}: library recompute {t['p_lib_recomputed']} != file {t['p_file']}")
    check(abs(t["file_p_minus_exact_in_mc_se"]) < 4, f"{name}: file p {t['p_file']} vs exact {t['p_exact_mine']}")
    check(t["file_holm"] == t["holm_mine_on_exact_p"] == t["holm_lib_on_file_p"] == t["holm_mine_on_file_p"], f"{name}: Holm differs")
rec["registered_test"] = test

# ---------------------------------------------------------------- 4. descriptive
summary_mine = defaultdict(dict)
rng0 = np.random.default_rng(0)
rng33 = np.random.default_rng(33)
for (m, b), vals in sorted(values.items()):
    arr = np.array(vals)
    stream = rng33 if m in FALLBACK else rng0
    boots = arr[stream.integers(0, len(arr), (4000, len(arr)))].mean(axis=1)
    summary_mine[m][str(b)] = {"n": len(arr), "mean": float(arr.mean()), "median": float(np.median(arr)),
                               "low": float(np.quantile(boots, 0.025)), "high": float(np.quantile(boots, 0.975))}
rec["qwen_re_summary_mine"] = summary_mine["qwen_re"]
check(summary_mine["qwen_re"] == analysis["methods"]["qwen_re"], "methods.qwen_re differs from my replication")
other_methods_equal = {m: summary_mine[m] == analysis["methods"].get(m) for m in summary_mine if m != "qwen_re"}
rec["other_methods_summary_replicated"] = other_methods_equal
check(set(summary_mine) == set(analysis["methods"]), "method sets differ")
check(all(other_methods_equal.values()), f"other methods' summaries differ: {[m for m, v in other_methods_equal.items() if not v]}")
check(rec["left_out_mine"] == analysis["left_out"], f"left_out {rec['left_out_mine']} vs file {analysis['left_out']}")

paired_file = analysis["k4_fallback_paired_vs_re"]
paired = {}
rng34 = np.random.default_rng(34)
for b in BUDGETS:
    diff = np.array([fresh[qpicks[(s, b)]] - fresh[rpicks[(s, b)]] for s in range(10)])
    boots = diff[rng34.integers(0, len(diff), (4000, len(diff)))].mean(axis=1)
    rep = {"seeds": list(range(10)), "mean_diff": float(diff.mean()), "low": float(np.quantile(boots, 0.025)),
           "high": float(np.quantile(boots, 0.975))}
    # my own bootstrap: another seed, 200,000 resamples; and the Monte Carlo spread of 4000-resample endpoints
    own = np.random.default_rng(777_000 + b)
    big = diff[own.integers(0, 10, (200_000, 10))].mean(axis=1)
    lows, highs = [], []
    for r_ in range(500):
        g = np.random.default_rng(10_000 + 1000 * b + r_)
        bt = diff[g.integers(0, 10, (4000, 10))].mean(axis=1)
        lows.append(np.quantile(bt, 0.025))
        highs.append(np.quantile(bt, 0.975))
    name = f"qwen_re minus re @{b}"
    f = paired_file[name]
    paired[name] = {"per_seed_diff": diff.tolist(), "file": f, "replicated_stream34": rep,
                    "own_200k": {"low": float(np.quantile(big, 0.025)), "high": float(np.quantile(big, 0.975)),
                                 "seed": 777_000 + b},
                    "mc_sd_of_4000_endpoints": {"low": float(np.std(lows)), "high": float(np.std(highs))},
                    "positive_seeds": int((diff > 0).sum()), "negative_seeds": int((diff < 0).sum()), "zero_seeds": int((diff == 0).sum())}
    p = paired[name]
    p["file_vs_own_in_mc_sd"] = {"low": (f["low"] - p["own_200k"]["low"]) / p["mc_sd_of_4000_endpoints"]["low"],
                                 "high": (f["high"] - p["own_200k"]["high"]) / p["mc_sd_of_4000_endpoints"]["high"]}
    check(rep == f, f"{name}: stream-34 replication differs from file")
    check(abs(p["file_vs_own_in_mc_sd"]["low"]) < 3 and abs(p["file_vs_own_in_mc_sd"]["high"]) < 3, f"{name}: own bootstrap disagrees")
rec["paired"] = paired

# ---------------------------------------------------------------- 5. invariance against the pre-K4F file
old = json.loads(git_bytes(f"{PRE_K4F}:results/picks/{SETTING}_analysis.json").decode())
new = json.loads(json.dumps(analysis))
diffs = []
for key in sorted(set(old) | set(new)):
    if key in ("k4_fallback_vs_re", "k4_fallback_paired_vs_re"):
        continue
    if key == "methods":
        o = {m: v for m, v in old.get(key, {}).items()}
        n_ = {m: v for m, v in new.get(key, {}).items() if m != "qwen_re"}
    elif key == "left_out":
        o = {c: v for c, v in old.get(key, {}).items()}
        n_ = {c: v for c, v in new.get(key, {}).items() if not c.startswith("qwen_re ")}
    else:
        o, n_ = old.get(key), new.get(key)
    if o != n_:
        if isinstance(o, dict) and isinstance(n_, dict):
            for sub in sorted(set(o) | set(n_)):
                if o.get(sub) != n_.get(sub):
                    diffs.append(f"{key}.{sub}: {o.get(sub)} -> {n_.get(sub)}")
        else:
            diffs.append(f"{key}: {o} -> {n_}")
stripped = {k: v for k, v in new.items() if k not in ("k4_fallback_vs_re", "k4_fallback_paired_vs_re")}
stripped["methods"] = {m: v for m, v in stripped["methods"].items() if m != "qwen_re"}
stripped["left_out"] = {c: v for c, v in stripped["left_out"].items() if not c.startswith("qwen_re ")}
old_text = git_bytes(f"{PRE_K4F}:results/picks/{SETTING}_analysis.json").decode()
rec["invariance"] = {"differences": diffs, "old_has_qwen_re": "qwen_re" in old.get("methods", {}),
                     "old_keys": sorted(old), "new_keys": sorted(new),
                     "byte_identical_after_stripping_K4F_keys": json.dumps(stripped, indent=2, sort_keys=True) + "\n" == old_text}
check(not diffs, f"invariance differences: {diffs[:5]}")

# ---------------------------------------------------------------- 6. K4 reading (descriptive medians)
k4_methods = ["qwen_re", "re", "qwen_prompted"] + sorted(m for m in analysis["methods"] if m.startswith("grpo"))
k4 = {}
for b in BUDGETS:
    row = {}
    for m in k4_methods:
        fm = analysis["methods"].get(m, {}).get(str(b))
        mm = summary_mine.get(m, {}).get(str(b))
        row[m] = {"file_median": fm and fm["median"], "my_median": mm and mm["median"], "n": fm and fm["n"],
                  "left_out": analysis["left_out"].get(f"{m} @{b}")}
        if fm or mm:
            check(fm == mm, f"K4 {m} @{b}: file {fm} vs mine {mm}")
    q = row["qwen_re"]["my_median"]
    row["qwen_re_median_minus"] = {m: (q - row[m]["my_median"]) if row[m]["my_median"] is not None else None
                                   for m in k4_methods[1:]}
    k4[str(b)] = row
rec["k4_reading"] = k4

# ---------------------------------------------------------------- G2 coverage of the new rows (which PICK rows G2 picks)
pick_all = [r for r in rows if r["item"] == "PICK"]
groups = defaultdict(list)
for r in pick_all:
    groups[(r["dataset"], r["horizon"], r["seed"])].append(r)
chosen = {r["row_id"] for r in pick_all if int(hashlib.sha256(r["row_id"].encode()).hexdigest(), 16) % 20 == 0}
for g in groups.values():
    for r in sorted(g, key=lambda r: r["best_val_mse"])[:20]:
        chosen.add(r["row_id"])
rec["g2_selection"] = {"pick_rows": len(pick_all), "chosen": len(chosen),
                       "new_rows_in_g2_selection": [(r["config_id"], r["seed"], r["row_id"] in chosen) for r in new_rows]}

rescored = [x for x in (json.loads((OUT / "rescore_new_rows.json").read_text()) if (OUT / "rescore_new_rows.json").exists() else [])
            if x["dataset"] == DATASET]
rec["new_rows_rescored_from_checkpoints"] = rescored
check(len(rescored) == len(new_rows) and all(x["gap_best"] <= 1e-6 and x["gap_val"] <= 1e-6 and x["n_windows"] == x["val_n_samples"]
                                               for x in rescored),
      "new rows: NumPy re-score from checkpoints off by more than 1e-6 (or not run)")
rec["problems"] = problems
rec["notes"] = notes
rec["commit"] = COMMIT
rec["head_at_run"] = HEAD
rec["k4f_inputs_identical_at_head"] = inputs_same_at_head
rec["ledger_chain"] = ledger_chain
(OUT / f"rescore_{DATASET}.json").write_text(json.dumps(rec, indent=2, sort_keys=True, default=str) + "\n")
print(json.dumps({"problems": problems, "notes": notes, "re_replica_matches": rec["re_replica_matches"],
                  "ids_3": rec["ids_3"], "test": {k: {kk: v[kk] for kk in ("p_file", "p_lib_recomputed", "p_exact_mine", "p_mc_mine_1e6", "diff_qwen_re_minus_re", "holm_mine_on_exact_p")} for k, v in test.items()},
                  "invariance": rec["invariance"]["differences"], "byte_identical": rec["invariance"]["byte_identical_after_stripping_K4F_keys"],
                  "g2": rec["g2_selection"]}, indent=1, default=str))
