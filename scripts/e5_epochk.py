"""A24 addendum 3 (RQ2): the referee against plain epoch-k ranking on the same proposal sets.

A9 kept the referee because it beats epoch-k ranking on random table configs
(results/fidelity/). This script asks whether that holds on the architect's
own proposals. For every run E5 scored (scripts/e5_referee.py: the E4 files
under results/search and the E4b shard files under results/e4b/search) the
referee is rebuilt exactly as E5 builds it: the same Table from the E1 ledger
rows, the same DRAW_SEED permutation, the same gradient-boosted trees on the
log best value, the same features at the table's chosen k, the same pool of
seed-2021 configs minus the 300 training configs. The epoch-k prediction of a
proposal is the best validation MSE in epochs 1 to k of its seed-2021 curve
(replay.py's best-so-far lookup at k, as scripts/fidelity.py screens).

Per run: Kendall tau of the referee's prediction and of the epoch-k value
against the multi-seed mean (tau_true, as E5), and the difference referee
minus epoch-k. Per method: the mean of both and of the difference over runs,
with a t interval over runs at level 1 - 0.05/k, k the methods in the file
(as A24). Descriptive: the referee is "above epoch-k on the proposals" when
the interval of the difference lies above 0. No margin, no claim under rule 6
beyond the interval.

Output: results/e5/<setting>_epochk_<tag>.json (tag e4 for results/search,
e4b for results/e4b/search with --only-extra).

Example:
    python scripts/e5_epochk.py --dataset ETTh1 --horizon 336 --tag e4
    python scripts/e5_epochk.py --dataset ETTh1 --horizon 336 --tag e4b --extra-root results/e4b/search --only-extra
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from e5_referee import run_files  # noqa: E402
from fidelity import DRAW_SEED, N_EVAL, N_TRAIN  # noqa: E402
from leaguetst.ledger import read_rows  # noqa: E402
from leaguetst.search.replay import Space, Table, _features  # noqa: E402

SEED = 2021
MIN_PROPOSALS = 5
TAGS = ("e4", "e4b")


def out_path(setting: str, tag: str) -> Path:
    """results/e5/<setting>_epochk_<tag>.json."""
    return ROOT / "results" / "e5" / f"{setting}_epochk_{tag}.json"


def epoch_k_value(table: Table, cid: str, k: int, seed: int = SEED) -> float:
    """Best validation MSE in epochs 1 to k of the seed curve: replay.py's partial lookup at k.

    A run that stopped before epoch k counts as complete, as in scripts/fidelity.py.
    """
    obs = table.obs[cid][seed]
    return float(min(obs.val_curve[: min(k, obs.epochs_run)]))


def fit_referee(rows: list[dict], dataset: str, horizon: int, fidelity_dir: Path | None = None):
    """The E5 referee: (table, space, k, pool, predicted).

    rows are the E1 ledger rows of the setting. k is the chosen_k of
    results/fidelity/<setting>.json (fidelity_dir overrides the folder). The
    training set is the DRAW_SEED permutation's slice [N_EVAL, N_EVAL + N_TRAIN)
    of the seed-2021 configs; the pool is every other seed-2021 config, and
    predicted maps each pool config to the referee's log-value prediction.
    """
    from sklearn.ensemble import GradientBoostingRegressor

    fidelity_dir = fidelity_dir or ROOT / "results" / "fidelity"
    k = int(json.loads((fidelity_dir / f"{dataset}_T{horizon}.json").read_text())["chosen_k"])
    table = Table(rows)
    space = Space(table.ids)
    ids = [c for c in table.ids if SEED in table.obs[c]]
    order = np.random.default_rng(DRAW_SEED).permutation(len(ids))
    train = {ids[i] for i in order[N_EVAL:N_EVAL + N_TRAIN]}

    def feats(cid: str) -> list[float]:
        obs = table.obs[cid][SEED]
        return _features(space, cid, obs.val_curve[:k], obs.train_curve[:k], k)

    model = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=0)
    fit_ids = sorted(train)
    model.fit(np.array([feats(c) for c in fit_ids]), np.log([table.obs[c][SEED].best for c in fit_ids]))
    pool = [c for c in ids if c not in train]
    predicted = {c: float(v) for c, v in zip(pool, model.predict(np.array([feats(c) for c in pool])))}
    return table, space, k, pool, predicted


def score_run(proposed: list[str], table: Table, k: int, predicted: dict[str, float]) -> dict[str, float]:
    """tau_true of the referee and of the epoch-k value on one proposal set, and their difference."""
    true = [table.true_value(c) for c in proposed]
    referee = float(kendalltau([predicted[c] for c in proposed], true)[0])
    epochk = float(kendalltau([epoch_k_value(table, c, k) for c in proposed], true)[0])
    return {"referee_tau": referee, "epochk_tau": epochk, "diff": referee - epochk}


def score_runs(runs: list[dict], table: Table, k: int, predicted: dict[str, float]) -> dict[str, list[dict]]:
    """Per method, one entry per run with at least MIN_PROPOSALS distinct charged configs in the pool (as E5)."""
    by_method: dict[str, list[dict]] = {}
    for run in runs:
        proposed = sorted({c for c, *_ in run["charges"] if c in predicted})
        if len(proposed) < MIN_PROPOSALS:
            continue
        entry = {"seed": run["seed"], "n": len(proposed)}
        entry.update(score_run(proposed, table, k, predicted))
        by_method.setdefault(run["method"], []).append(entry)
    return by_method


def summarise(entries: list[dict], alpha: float) -> dict:
    """Means over runs and the t interval of the difference at level 1 - alpha; the flag is low > 0.

    With one run the interval is undefined (nan) and the flag is False.
    """
    diff = np.array([e["diff"] for e in entries], dtype=float)
    n = len(diff)
    if n >= 2:
        half = float(student_t.ppf(1 - alpha / 2, n - 1) * diff.std(ddof=1) / np.sqrt(n))
    else:
        half = float("nan")
    low, high = float(diff.mean() - half), float(diff.mean() + half)
    return {"runs": n, "mean_proposals": float(np.mean([e["n"] for e in entries])),
            "referee_tau": float(np.mean([e["referee_tau"] for e in entries])),
            "epochk_tau": float(np.mean([e["epochk_tau"] for e in entries])),
            "diff": float(diff.mean()), "low": low, "high": high,
            "referee_above_epochk": bool(n >= 2 and low > 0)}


def build_result(dataset: str, horizon: int, k: int, tag: str, sources: list[str],
                 by_method: dict[str, list[dict]]) -> dict:
    """The output file's content; the interval level uses the methods in this file as the family."""
    alpha = 0.05 / max(1, len(by_method))
    result = {"dataset": dataset, "horizon": horizon, "k": k, "tag": tag, "sources": sources,
              "interval_level": 1 - alpha, "methods": {}}
    for method, entries in sorted(by_method.items()):
        result["methods"][method] = {"summary": summarise(entries, alpha), "runs": entries}
    return result


def print_table(setting: str, result: dict) -> None:
    print(f"{setting} ({result['tag']}), k = {result['k']}, interval level {result['interval_level']:.4f}")
    print(f"{'method':28s} {'runs':>4s} {'referee':>8s} {'epoch-k':>8s} {'diff':>8s} {'interval':>18s} above")
    for method, block in result["methods"].items():
        s = block["summary"]
        print(f"{method:28s} {s['runs']:4d} {s['referee_tau']:8.3f} {s['epochk_tau']:8.3f} {s['diff']:+8.3f} "
              f"[{s['low']:+.3f}, {s['high']:+.3f}] {'yes' if s['referee_above_epochk'] else 'no'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--tag", required=True, choices=TAGS,
                        help="e4 (results/search) or e4b (results/e4b/search with --only-extra)")
    parser.add_argument("--extra-root", action="append", default=[],
                        help="a root holding <setting>/<shard>/*_runs.jsonl, e.g. results/e4b/search (repeatable)")
    parser.add_argument("--only-extra", action="store_true", help="score only the extra roots, not results/search")
    args = parser.parse_args()
    if args.only_extra and not args.extra_root:
        raise SystemExit("--only-extra needs at least one --extra-root")

    setting = f"{args.dataset}_T{args.horizon}"
    rows = [r for r in read_rows(ROOT / "results" / "ledger.jsonl") if r["item"] == "E1"
            and r["dataset"] == args.dataset and int(r["horizon"]) == args.horizon]
    table, _space, k, _pool, predicted = fit_referee(rows, args.dataset, args.horizon)
    files = run_files(setting, [ROOT / p if not Path(p).is_absolute() else Path(p) for p in args.extra_root],
                      args.only_extra)
    runs = []
    for path in files:
        runs += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    by_method = score_runs(runs, table, k, predicted)
    result = build_result(args.dataset, args.horizon, k, args.tag, [str(p.relative_to(ROOT)) for p in files],
                          by_method)
    out = out_path(setting, args.tag)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print_table(setting, result)
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
