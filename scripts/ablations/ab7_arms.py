"""AB7, part 2 (S2, S3, S4): CPU replay arms on the ILI table (docs/strategy_scout_2026-11-27.md, section 3). CPU.

Secondary arms added on 28 Nov, after the main results were seen; none can become an RQ1 claim. Every arm
is a drop-in method over the same table, oracle, budget (100 full runs of 30 epochs), 30 seeds and charging
rule as E3 (leaguetst.search.replay); random and TPE are re-run in this file as the references so every
comparison shares the oracle's common random numbers. Endpoints: ILI held-out AUC (common.by_seed, pooled
seed-SD units) and the pick at budget 100 (held-out regret, the same units); both leave out every table seed
a run saw.

* reseed (S2, "reseed the incumbent"): random search for K_RESEED distinct configs, then a second table seed
  for the top M_RESEED by observed value, charged RESEED_EPOCHS each; from then on the incumbent is the best
  2-seed mean, every further random config is trained once and reseeded when its single value beats the
  incumbent's mean. The pick is scored on the seeds the run never saw (the third seed on ILI).
* prior_random (S3a) and prior_tpe (S3b), piBO style (arXiv 2204.11051): the untrained Qwen 1.5B's per-field
  marginals over the configs it looked up on ETTh1 (PRIOR_FILE, Laplace-smoothed) rescale sampling by
  prod_fields prior(field)^(beta/n), beta = BETA (= N/10 with N = 100 configs), n = the 1-based index of the
  evaluation about to be made. prior_random samples unseen configs with that weight; prior_tpe draws its
  n_startup configs the same way, then multiplies TPE's candidate acquisition l(x)/g(x) by the same factor
  (PriorTPESampler, a subclass of optuna's TPESampler; the raw proposal is repaired as tpe() repairs it).
* first_random and first_tpe (S4 i, Rodrigues): every run's first evaluated config is FIRST, the field-wise
  median of the space repaired to the nearest feasible config (portfolio([FIRST]) and tpe(warm_start=[FIRST])).
* epoch1_top10 (S4 ii, Egele): rounds of K_SCREEN random configs screened at epoch SCREEN_EPOCH (charged one
  epoch each) and the best TOP_SCREEN of each round trained in full (screened_search(k=1, group=100,
  promote=10, use_referee=False)); the table stores per-epoch validation curves, so the epoch-1 value is read.

    .venv/bin/python scripts/ablations/ab7_arms.py           # writes results/ablations/AB7-arms.json
"""

from __future__ import annotations

import functools
import hashlib
import math
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MAX_EPOCHS, OUT, ROOT, apply_holm, by_seed, code_hash, compare, load_table, mean_ci, \
    observation_noise, provenance, read_runs, replay, setting, summarise, write_json, write_runs  # noqa: E402

from leaguetst.search.replay import (  # noqa: E402
    FULL_RUN_EPOCHS, MUTABLE_FIELDS, BudgetExhausted, Oracle, Space, Table, nearest_unseen, no_incumbent_value, portfolio,
    random_search, screened_search, tpe,
)

SEEDS = 30                                  # E3's seeds (external_hpo.SEEDS): range(30)
DATASET = "ILI"                             # the only table with held-out seeds
BUDGET_CONFIGS = MAX_EPOCHS // FULL_RUN_EPOCHS   # N = 100
K_RESEED, M_RESEED, RESEED_EPOCHS = 40, 10, FULL_RUN_EPOCHS
BETA = BUDGET_CONFIGS / 10                  # piBO's beta = N/10
N_STARTUP = 10                              # tpe()'s default n_startup
K_SCREEN, TOP_SCREEN, SCREEN_EPOCH = 100, 10, 1
PRIOR_FILE = "results/search/E3/ETTh1_T336/qwen_prompted_runs.jsonl"
PRIOR_METHOD = "qwen_prompted"
FIRST = "p16s8l3h8d16f2r2n1i"               # first_config(space): the median config, d_model repaired 32 -> 16
E3_RUNS = "results/search/E3/ILI_T24/cpu_runs.jsonl"
REFERENCES = ("random", "tpe")
# Registered family (Holm over 5): the tests of S2 and S3; S4 are controls, reported unadjusted.
COMPARISONS = (("reseed", "random", "auc"), ("reseed", "random", BUDGET_CONFIGS), ("prior_random", "random", "auc"),
               ("prior_tpe", "random", "auc"), ("prior_tpe", "tpe", "auc"))
CONTROLS = (("first_random", "random", "auc"), ("first_tpe", "tpe", "auc"), ("epoch1_top10", "random", "auc"))
FAMILY = len(COMPARISONS)

Method = Callable[[Oracle, Space, np.random.Generator], None]


# ---------------------------------------------------------------- S2: reseed the incumbent

def second_seed(oracle: Oracle, cid: str) -> int:
    """The table seed a reseed reads for ``cid``: fixed by (run seed, config id), never the seed the run drew."""
    others = [s for s in sorted(oracle.table.obs[cid]) if s != oracle.obs_seed[cid]]
    if not others:
        raise ValueError(f"{cid} has no second seed")
    digest = hashlib.sha256(f"reseed:{oracle.seed}:{cid}".encode()).hexdigest()
    return others[int(digest[:12], 16) % len(others)]


def reseed_search(k: int = K_RESEED, m: int = M_RESEED, epochs: int = RESEED_EPOCHS) -> Method:
    """Random search that buys a second seed for its best configs and picks by the 2-seed mean."""

    def run(oracle: Oracle, space: Space, rng: np.random.Generator) -> None:
        means: dict[str, float] = {}

        def incumbent() -> str:
            return min(means, key=means.get) if means else min(oracle.full_values, key=oracle.full_values.get)

        def evaluate(cid: str) -> float:
            new = cid not in oracle.full_values
            value = oracle.full(cid)
            if new and means:                       # the oracle's own trace entry ranks by one seed; rank by the mean
                oracle.trace[-1] = (oracle.spent, incumbent())
            return value

        def reseed(cid: str) -> None:
            if cid in means:
                return
            if oracle.spent + epochs > oracle.budget:
                raise BudgetExhausted
            seed = second_seed(oracle, cid)
            obs = oracle.table.obs[cid][seed]
            oracle.spent += epochs
            oracle.charged[cid] = oracle.charged.get(cid, 0) + epochs
            oracle.charges.append((cid, seed, epochs, "reseed", obs.epochs_run))
            means[cid] = (oracle.full_values[cid] + obs.best) / 2
            oracle.trace.append((oracle.spent, incumbent()))

        order = iter(rng.permutation(len(space.ids)))
        for _ in range(k):
            evaluate(space.ids[next(order)])
        for cid in sorted(oracle.full_values, key=oracle.full_values.get)[:m]:
            reseed(cid)
        while True:
            cid = space.ids[next(order)]
            if evaluate(cid) < means[incumbent()]:
                reseed(cid)

    return run


# ---------------------------------------------------------------- S3: the LLM as a decaying prior

def field_prior(space: Space, cids: Iterable[str], alpha: float = 1.0) -> dict[str, dict[Any, float]]:
    """Per-field marginal of the configs ``cids`` over the space's domains, Laplace-smoothed by ``alpha``."""
    counts = {f: {v: alpha for v in space.domains[f]} for f in MUTABLE_FIELDS}
    for cid in cids:
        choice = space.choices[cid]
        for f in MUTABLE_FIELDS:
            counts[f][choice[f]] += 1.0
    return {f: {v: c / sum(counts[f].values()) for v, c in counts[f].items()} for f in MUTABLE_FIELDS}


def load_prior(space: Space, path: Path = ROOT / PRIOR_FILE, method: str = PRIOR_METHOD) -> tuple[dict[str, dict[Any, float]], dict[str, Any]]:
    """The prompted model's field marginals from the configs its committed runs looked up (one count per charge)."""
    runs = [r for r in read_runs(path) if r["method"] == method]
    cids = [c[0] for r in runs for c in r["charges"]]
    known = [c for c in cids if c in space.choices]
    info = {"file": str(Path(path).resolve().relative_to(ROOT)) if Path(path).resolve().is_relative_to(ROOT) else str(path),
            "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "method": method, "runs": len(runs),
            "configs_counted": len(known), "configs_outside_space": len(cids) - len(known), "smoothing_alpha": 1.0}
    return field_prior(space, known), info


def log_prior_table(space: Space, prior: dict[str, dict[Any, float]]) -> np.ndarray:
    """log prod_fields prior(field) for every config of the space, in space.ids order."""
    return np.array([sum(math.log(prior[f][space.choices[cid][f]]) for f in MUTABLE_FIELDS) for cid in space.ids])


def prior_weights(log_prior: np.ndarray, exponent: float, mask: np.ndarray) -> np.ndarray:
    """Sampling weights prior^exponent over the configs where ``mask`` is true."""
    z = np.where(mask, exponent * log_prior, -np.inf)
    w = np.exp(z - z.max())
    return w / w.sum()


def prior_draw(space: Space, log_prior: np.ndarray, unseen: np.ndarray, n: int, beta: float, rng: np.random.Generator) -> str:
    """One unseen config drawn with weight prior^(beta/n), n the 1-based index of this evaluation."""
    index = int(rng.choice(len(space.ids), p=prior_weights(log_prior, beta / n, unseen)))
    unseen[index] = False
    return space.ids[index]


def prior_random(prior: dict[str, dict[Any, float]], beta: float = BETA) -> Method:
    """Random search whose sampling weights decay from the prior towards uniform (piBO's schedule)."""

    def run(oracle: Oracle, space: Space, rng: np.random.Generator) -> None:
        log_prior = log_prior_table(space, prior)
        unseen = np.ones(len(space.ids), dtype=bool)
        n = 1
        while unseen.any():
            oracle.full(prior_draw(space, log_prior, unseen, n, beta, rng))
            n += 1

    return run


def _prior_tpe_sampler(space: Space, prior: dict[str, dict[Any, float]], beta: float, seed: int, n_startup: int):
    import optuna

    class PriorTPESampler(optuna.samplers.TPESampler):
        """TPE whose candidate acquisition l(x)/g(x) is multiplied by prior(x)^(beta/n) (piBO).

        Candidates reach ``_compute_acquisition_func`` as per-field arrays of domain
        indices; ``n_evaluated`` is set by the search loop before every ask.
        """

        n_evaluated = 0

        def _compute_acquisition_func(self, samples, mpe_below, mpe_above):
            acq = super()._compute_acquisition_func(samples, mpe_below, mpe_above)
            exponent = beta / (self.n_evaluated + 1)
            for name, values in samples.items():
                acq = acq + exponent * self.log_prior[name][np.asarray(values).astype(int)]
            return acq

    sampler = PriorTPESampler(seed=seed, n_startup_trials=n_startup, multivariate=True)
    sampler.log_prior = {f: np.array([math.log(prior[f][v]) for v in space.domains[f]]) for f in MUTABLE_FIELDS}
    return sampler


def prior_tpe(prior: dict[str, dict[Any, float]], beta: float = BETA, n_startup: int = N_STARTUP, max_trials: int = 5_000) -> Method:
    """tpe() with the prior in its start-up draws and its acquisition (the loop mirrors leaguetst.search.replay.tpe)."""

    def run(oracle: Oracle, space: Space, rng: np.random.Generator) -> None:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        distributions = {f: optuna.distributions.CategoricalDistribution(space.domains[f]) for f in MUTABLE_FIELDS}
        sampler = _prior_tpe_sampler(space, prior, beta, int(rng.integers(2**31)), n_startup)
        study = optuna.create_study(direction="minimize", sampler=sampler)
        log_prior = log_prior_table(space, prior)
        unseen = np.ones(len(space.ids), dtype=bool)
        seen: set[str] = set()

        def evaluate(cid: str) -> None:
            value = oracle.full(cid)
            seen.add(cid)
            unseen[space.ids.index(cid)] = False
            study.add_trial(optuna.trial.create_trial(
                params={f: space.choices[cid][f] for f in MUTABLE_FIELDS}, distributions=distributions, value=math.log(value)))

        for n in range(1, n_startup + 1):
            evaluate(prior_draw(space, log_prior, unseen, n, beta, rng))
        for _ in range(max_trials):
            sampler.n_evaluated = len(seen)
            trial = study.ask(distributions)
            cid = space.to_id(trial.params)
            if cid is None or cid in seen:
                cid = nearest_unseen(trial.params, space, seen, rng)
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            evaluate(cid)

    return run


# ---------------------------------------------------------------- S4: controls

def first_config(space: Space) -> str:
    """The field-wise median of the space (element len//2 of each sorted domain), repaired to the nearest
    feasible config by fields changed, ties broken by the smallest config id."""
    median = {f: space.domains[f][len(space.domains[f]) // 2] for f in MUTABLE_FIELDS}
    cid = space.to_id(median)
    if cid is not None:
        return cid
    return min(space.ids, key=lambda c: (sum(space.choices[c][f] != median[f] for f in MUTABLE_FIELDS), c))


def epoch1_top10() -> Method:
    return screened_search(k=SCREEN_EPOCH, group=K_SCREEN, promote=TOP_SCREEN, use_referee=False)


# ---------------------------------------------------------------- arms, scoring, tests

ARMS = {"random": "reference: E3's random search, re-run here",
        "tpe": "reference: E3's TPE (optuna, multivariate, 10 start-up configs), re-run here",
        "reseed": f"S2: random for {K_RESEED} configs, a second seed for the top {M_RESEED} ({RESEED_EPOCHS} epochs each), "
                  "then reseed every new config that beats the incumbent's 2-seed mean; pick by 2-seed mean",
        "prior_random": f"S3a: random with weights prior^(beta/n), beta {BETA:g}, prior = untrained Qwen's ETTh1 field marginals",
        "prior_tpe": "S3b: TPE whose start-up draws and candidate acquisition are weighted by the same decaying prior",
        "first_random": f"S4 i: random search whose first evaluated config is {FIRST}",
        "first_tpe": f"S4 i: TPE whose first evaluated config is {FIRST}",
        "epoch1_top10": f"S4 ii: rounds of {K_SCREEN} random configs at epoch {SCREEN_EPOCH}, the best {TOP_SCREEN} trained in full"}


def arms(prior: dict[str, dict[Any, float]]) -> dict[str, Callable[[], Method]]:
    """A factory per arm of ARMS (the prior enters S3's two arms only)."""
    return {"random": lambda: random_search, "tpe": lambda: tpe(),
            "reseed": reseed_search,
            "prior_random": functools.partial(prior_random, prior), "prior_tpe": functools.partial(prior_tpe, prior),
            "first_random": lambda: portfolio([FIRST]), "first_tpe": lambda: tpe(warm_start=[FIRST]),
            "epoch1_top10": epoch1_top10}


def seen_seeds(run: dict[str, Any]) -> dict[str, set[int]]:
    """Every table seed a run read per config (the drawn seed, plus the second seed of a reseed)."""
    out: dict[str, set[int]] = {}
    for cid, seed, *_ in run["charges"]:
        out.setdefault(cid, set()).add(int(seed))
    return out


def heldout_regret(run: dict[str, Any], table: Table, budget: int, fallback: float) -> float:
    """Regret of the incumbent at ``budget`` epochs on the seeds the run never saw (in-sample if none are left)."""
    incumbent = None
    for spent, cid in run["trace"]:
        if spent <= budget:
            incumbent = cid
        else:
            break
    if not incumbent:
        return fallback - table.best_true
    seen = seen_seeds(run).get(incumbent, set())
    others = [o.best for s, o in table.obs[incumbent].items() if s not in seen]
    return (float(np.mean(others)) if others else table.true_value(incumbent)) - table.best_true


def metric(run: dict[str, Any], table: Table, which: str | int) -> float:
    """common.auc's endpoint, leaving out every seed a run saw: AUC over budgets 1 to 100, or the regret at a budget."""
    fallback, sigma = no_incumbent_value(table), table.seed_sd()
    if which == "auc":
        grid = range(FULL_RUN_EPOCHS, MAX_EPOCHS + 1, FULL_RUN_EPOCHS)
        return float(np.mean([heldout_regret(run, table, g, fallback) for g in grid]) / sigma)
    return heldout_regret(run, table, int(which) * FULL_RUN_EPOCHS, fallback) / sigma


def values(runs: list[dict[str, Any]], arm: str, table: Table, which: str | int) -> list[float]:
    return [metric(r, table, which) for r in sorted((r for r in runs if r["method"] == arm), key=lambda r: int(r["seed"]))]


def tests(runs: list[dict[str, Any]], table: Table) -> dict[str, Any]:
    def label(arm: str, ref: str, which: str | int) -> str:
        return f"{arm} vs {ref} {'AUC' if which == 'auc' else f'pick @{which}'}"

    registered = {label(a, r, w): compare(values(runs, a, table, w), values(runs, r, table, w), FAMILY) for a, r, w in COMPARISONS}
    controls = {label(a, r, w): compare(values(runs, a, table, w), values(runs, r, table, w), 1) for a, r, w in CONTROLS}
    return {"registered": apply_holm(registered, FAMILY), "controls": controls}


def analyze(runs: list[dict[str, Any]], table: Table, prior_info: dict[str, Any], seeds: int) -> dict[str, Any]:
    names = sorted({r["method"] for r in runs})
    per_arm = {a: {"auc": mean_ci(values(runs, a, table, "auc")), "pick_100": mean_ci(values(runs, a, table, BUDGET_CONFIGS)),
                   "auc_by_seed": values(runs, a, table, "auc"), "pick_100_by_seed": values(runs, a, table, BUDGET_CONFIGS),
                   "spent": mean_ci([r["spent"] for r in runs if r["method"] == a]),
                   "reseeds": mean_ci([sum(c[3] == "reseed" for c in r["charges"]) for r in runs if r["method"] == a])}
               for a in names}
    return {"family": "AB7 part 2 (S2, S3, S4)", "secondary": "added 28 Nov after the main results were seen; never an RQ1 claim",
            "dataset": setting(DATASET), "seeds": seeds, "budget_epochs": MAX_EPOCHS,
            "parameters": {"k_reseed": K_RESEED, "m_reseed": M_RESEED, "reseed_epochs": RESEED_EPOCHS, "beta": BETA,
                           "beta_rule": "N/10, N = 100 configs; exponent beta/n, n = 1-based index of the evaluation",
                           "n_startup": N_STARTUP, "first_config": FIRST, "k_screen": K_SCREEN, "top_screen": TOP_SCREEN,
                           "screen_epoch": SCREEN_EPOCH},
            "prior": prior_info, "holm_family": FAMILY, "definitions": dict(ARMS), "arms": per_arm,
            "summary": summarise(runs, table),
            "summary_note": "summary uses E3's scoring (common.summarise: the drawn seed left out); arms and tests leave out every seed a run saw",
            "tests": tests(runs, table)}


def build() -> dict[str, Any]:
    table, space = load_table(DATASET)
    prior, _ = load_prior(space)
    return {"table": table, "space": space, "noise": observation_noise(table), "factories": arms(prior)}


def e3_check(runs: list[dict[str, Any]], table: Table) -> dict[str, Any]:
    """The in-file references against E3's committed runs of the same methods and seeds (largest AUC difference)."""
    e3 = read_runs(ROOT / E3_RUNS)
    out = {}
    for ref in REFERENCES:
        ours, theirs = by_seed(runs, ref, table), by_seed(e3, ref, table)
        shared = sorted(set(ours) & set(theirs))
        out[ref] = {"seeds_shared": len(shared), "max_abs_auc_difference": max((abs(ours[s] - theirs[s]) for s in shared), default=None)}
    return out


def main(seeds: int = SEEDS) -> int:
    if code_hash().endswith("-dirty"):
        raise SystemExit("scripts/ or leaguetst/ has uncommitted changes; commit before writing results")
    table, space = load_table(DATASET)
    assert first_config(space) == FIRST, f"first_config gives {first_config(space)}, registered {FIRST}"
    prior, prior_info = load_prior(space)
    runs = replay(build, list(ARMS), seeds)
    write_runs(OUT / "AB7-arms" / f"{setting(DATASET)}.jsonl", runs)
    result = analyze(runs, table, prior_info, seeds)
    result["e3_check"] = e3_check(runs, table)
    result["provenance"] = provenance(__file__, ["results/ledger.jsonl", PRIOR_FILE, E3_RUNS])
    write_json(OUT / "AB7-arms.json", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
