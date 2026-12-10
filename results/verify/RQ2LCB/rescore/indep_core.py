# Independent re-score of RQ2-LCB (A41 with note 1): the verifier's own implementation.
# It imports nothing from leaguetst.lcbench or scripts/rq2lcb.py. It uses leaguetst.search.replay's Oracle,
# Observation and BudgetExhausted only for the search accounting, as A41 requires ("seeded as replay.run_method",
# replay.Oracle accounting). The statistics, draws and search loops follow the earlier code verifier's independent
# code (scratchpad verify_rq2lcb/indep.py), with a vectorised snap and per-set metrics written again here.
from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import defaultdict, deque
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[4]
HP = ["num_layers", "max_units", "batch_size", "learning_rate", "momentum", "weight_decay", "max_dropout"]
LOG = {"max_units", "batch_size", "learning_rate"}
METRICS = ("tau_true", "tau_final", "top2_regret_sd", "random_pair_regret_sd", "excess_sd", "label_sd",
           "near_tie_share", "tau_separated", "tau_epoch_k", "tau_config_only", "tau_param_count",
           "referee_minus_epoch_k")


def digest(sets) -> str:
    return hashlib.sha256(json.dumps(sets, separators=(",", ":")).encode()).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------- Kendall tau-b and pair quantities ----------------

_IU: dict[int, tuple] = {}


def _iu(n):
    if n not in _IU:
        _IU[n] = np.triu_indices(n, 1)
    return _IU[n]


def pair_signs(x):
    x = np.asarray(x, dtype=float)
    i, j = _iu(len(x))
    return np.sign(x[i] - x[j])


def tau_b_signs(sx, sy) -> float:
    n0 = len(sx)
    tx = n0 - np.count_nonzero(sx)
    ty = n0 - np.count_nonzero(sy)
    den = math.sqrt(float(n0 - tx) * float(n0 - ty))
    return float(np.dot(sx, sy)) / den if den > 0 else math.nan


def tau_b(x, y) -> float:
    return tau_b_signs(pair_signs(x), pair_signs(y))


def pair_regret_closed(v_sorted, s):
    """A24 addendum 4: R = sum_{i=1}^{n-1} (n - i)(v(i) - v(1)) / (C(n,2) s), v ascending (1-indexed)."""
    v = np.asarray(v_sorted, dtype=float)
    n = len(v)
    w = n - np.arange(1, n + 1)  # (n - i) for i = 1..n
    return float(np.sum(w * (v - v[0])) / (n * (n - 1) / 2) / s)


# ---------------- exact Wilcoxon, Hodges-Lehmann, Holm ----------------

def _null_counts(int_ranks):
    dist = {0: 1}
    for r in int_ranks:
        nxt = defaultdict(int)
        for s, c in dist.items():
            nxt[s] += c
            nxt[s + r] += c
        dist = nxt
    return dict(dist)


def wilcoxon_exact(d):
    d = [float(x) for x in d]
    nz = [x for x in d if x != 0.0]
    n = len(nz)
    if n == 0:
        return {"n": len(d), "n_zero": len(d), "n_nonzero": 0, "p": 1.0, "t_plus": 0.0, "ties": False}
    r = rankdata([abs(x) for x in nz], method="average")
    ties = len(set(abs(x) for x in nz)) < n
    r2 = [int(round(2 * x)) for x in r]
    t2 = sum(rr for rr, x in zip(r2, nz) if x > 0)
    dist = _null_counts(r2)
    tot = sum(dist.values())
    le = sum(c for s, c in dist.items() if s <= t2)
    ge = sum(c for s, c in dist.items() if s >= t2)
    p = min(Fraction(1), 2 * Fraction(min(le, ge), tot))
    return {"n": len(d), "n_zero": len(d) - n, "n_nonzero": n, "p": float(p), "t_plus": t2 / 2, "ties": ties}


def hodges_lehmann(d, level):
    d = [float(x) for x in d]
    n = len(d)
    if n == 0:
        return {"estimate": math.nan, "low": math.nan, "high": math.nan, "coverage": math.nan, "n": 0, "level": level}
    w = sorted((d[i] + d[j]) / 2 for i in range(n) for j in range(i, n))
    m = len(w)
    est = (w[(m - 1) // 2] + w[m // 2]) / 2
    dist = _null_counts(range(1, n + 1))
    tot = 2 ** n
    a2 = (1 - Fraction(str(level))) / 2
    cum, C, tail = 0, 0, Fraction(0)
    for t in range(0, m + 1):
        cum += dist.get(t, 0)
        if Fraction(cum, tot) <= a2:
            C, tail = t + 1, Fraction(cum, tot)
        else:
            break
    if C == 0:
        return {"estimate": est, "low": -math.inf, "high": math.inf, "coverage": 1.0, "n": n, "level": level}
    return {"estimate": est, "low": w[C - 1], "high": w[m - C], "coverage": float(1 - 2 * tail), "n": n,
            "level": level}


def holm(p: dict, alpha=0.05):
    items = sorted(p.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    out, best = {}, 0.0
    for i, (k, v) in enumerate(items, start=1):
        best = max(best, min(1.0, (m - i + 1) * v))
        out[k] = best
    return {k: {"p_holm": v, "reject": v <= alpha} for k, v in out.items()}


def task_bootstrap(d, n_resamples=4000, seed=0, level=0.95):
    d = np.asarray(d, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_resamples, len(d)))
    means = d[idx].mean(axis=1)
    a = (1 - level) / 2 * 100
    lo, hi = np.percentile(means, [a, 100 - a])
    return {"mean": float(d.mean()), "low": float(lo), "high": float(hi)}


# ---------------- task data ----------------

def load_task(path):
    z = np.load(path, allow_pickle=False)
    names = list(z.files)
    bad = [k for k in names if "test" in k.lower()]
    if bad:
        raise SystemExit(f"test field in {path}: {bad}")
    d = {k: z[k] for k in names}
    order = np.argsort(d["ids"], kind="stable")
    for k in ("ids", "hp", "val_ce", "train_ce", "model_parameters"):
        d[k] = d[k][order]
    o3 = np.argsort(d["three_seed_ids"], kind="stable")
    for k in ("three_seed_ids", "three_seed_val_ce", "three_seed_config_equal"):
        d[k] = d[k][o3]
    return d, names


def cube_of(hp):
    x = np.array(hp, dtype=float)
    for j, nm in enumerate(HP):
        if nm in LOG:
            x[:, j] = np.log10(x[:, j])  # any base gives the same scaled value
    lo, hi = x.min(0), x.max(0)
    return (x - lo) / (hi - lo)


def hp_features(hp):
    x = np.array(hp, dtype=float)
    for j, nm in enumerate(HP):
        if nm in LOG:
            x[:, j] = np.log(x[:, j])
    return x


# ---------------- searches (replay.Oracle accounting) ----------------

def _oracle(ids, values, seed, budget_epochs):
    from leaguetst.search.replay import Observation, Oracle

    class _T:
        pass

    t = _T()
    t.obs = {int(c): {0: Observation((float(v),), (), float(v), 50)} for c, v in zip(ids, values)}
    return Oracle(t, budget_epochs, seed, 0.0)


def run_search(method, ids, pts, values, seed, budget_lookups=100, pop=20, sample=5, n_startup=10):
    """ids ascending (eligible); pts their cube points; values lw epoch-50 values (aligned with ids)."""
    from leaguetst.search.replay import BudgetExhausted

    oracle = _oracle(ids, values, seed, budget_lookups * 50)
    rng = np.random.default_rng(seed + 1_000_003)
    n = len(ids)
    avail = np.ones(n, dtype=bool)
    index_of = {int(c): i for i, c in enumerate(ids)}

    def snap(pt):
        dd = np.sum((pts - np.asarray(pt, dtype=float)) ** 2, axis=1)
        dd[~avail] = np.inf
        m = dd.min()
        if not np.isfinite(m):
            raise BudgetExhausted
        return int(ids[int(np.flatnonzero(dd == m)[0])])  # ties: smaller id (ids ascending)

    def look(c):
        v = oracle.full(c)
        avail[index_of[c]] = False
        return v

    try:
        if method == "regularized_evolution":
            population = deque()
            for idx in rng.permutation(n)[:pop]:
                c = int(ids[idx])
                population.append((c, look(c)))
            while True:
                picks = rng.choice(len(population), size=min(sample, len(population)), replace=False)
                parent = min((population[i] for i in picks), key=lambda t: t[1])[0]
                pt = np.array(pts[index_of[parent]], dtype=float)
                j = int(rng.integers(len(pt)))  # the coordinate first
                pt[j] = rng.random()  # then its new value
                c = snap(pt)
                population.append((c, look(c)))
                population.popleft()
        elif method == "tpe":
            import warnings

            import optuna
            warnings.filterwarnings("ignore")
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            dists = {nm: optuna.distributions.FloatDistribution(0.0, 1.0) for nm in HP}
            sampler = optuna.samplers.TPESampler(seed=int(rng.integers(2 ** 31)), n_startup_trials=n_startup,
                                                 multivariate=True)
            study = optuna.create_study(direction="minimize", sampler=sampler)
            while True:
                tr = study.ask(dists)
                c = snap([tr.params[nm] for nm in HP])
                study.tell(tr, state=optuna.trial.TrialState.FAIL)
                v = look(c)
                study.add_trial(optuna.trial.create_trial(
                    params={nm: float(x) for nm, x in zip(HP, pts[index_of[c]])}, distributions=dists,
                    value=math.log(v)))
        else:
            raise ValueError(method)
    except BudgetExhausted:
        pass
    looked = []
    for ch in oracle.charges:
        if ch[0] not in looked:
            looked.append(ch[0])
    acct = {"spent": oracle.spent, "charges": len(oracle.charges), "distinct": len(looked),
            "all_50": all(ch[2] == 50 for ch in oracle.charges)}
    return looked, acct


# ---------------- matched and plain draws (E5's matched_set, E5's stream order) ----------------

def make_drawer(pool, label_of, nearest=5):
    members = sorted(pool, key=lambda c: (label_of[c], c))
    pos = {c: i for i, c in enumerate(members)}

    def matched(prop, rng):
        taken, pick = set(prop), set()
        for c in prop:
            i = pos[c]
            near = [x for x in members[max(0, i - 3 * nearest): i + 3 * nearest + 1] if x not in taken and x not in pick]
            if not near:
                near = [x for x in members if x not in taken and x not in pick]
            near.sort(key=lambda x: abs(pos[x] - i))
            pick.add(near[int(rng.integers(min(nearest, len(near))))])
        return sorted(pick)

    return matched


# ---------------- per-set metrics ----------------

class SetScorer:
    def __init__(self, label_of, final_of, pred_of, epochk_of, config_of, param_of, s_t):
        self.l, self.f, self.p = label_of, final_of, pred_of
        self.e, self.c, self.q = epochk_of, config_of, param_of
        self.s = s_t

    def __call__(self, ids):
        ids = sorted(ids)
        lab = np.array([self.l[c] for c in ids])
        pred = np.array([self.p[c] for c in ids])
        sl = pair_signs(lab)
        sp = pair_signs(pred)
        out = {"tau_true": tau_b_signs(sp, sl), "tau_final": tau_b(pred, [self.f[c] for c in ids])}
        top2 = sorted(ids, key=lambda c: (self.p[c], c))[:2]
        best = lab.min()
        out["top2_regret_sd"] = float((min(self.l[c] for c in top2) - best) / self.s)
        out["random_pair_regret_sd"] = pair_regret_closed(np.sort(lab), self.s)
        out["excess_sd"] = out["top2_regret_sd"] - out["random_pair_regret_sd"]
        out["label_sd"] = float(np.std(lab, ddof=1))
        i, j = _iu(len(ids))
        sep = np.abs(lab[i] - lab[j]) >= self.s
        out["near_tie_share"] = float(1 - sep.sum() / len(sep))
        out["tau_separated"] = float(np.dot(sp[sep], sl[sep]) / sep.sum()) if sep.any() else math.nan
        out["tau_epoch_k"] = tau_b_signs(pair_signs([self.e[c] for c in ids]), sl)
        out["tau_config_only"] = tau_b_signs(pair_signs([self.c[c] for c in ids]), sl)
        out["tau_param_count"] = tau_b_signs(pair_signs([self.q[c] for c in ids]), sl)
        out["referee_minus_epoch_k"] = out["tau_true"] - out["tau_epoch_k"]
        return out


def mean_metrics(rows):
    return {m: float(np.mean([r[m] for r in rows])) for m in METRICS}
