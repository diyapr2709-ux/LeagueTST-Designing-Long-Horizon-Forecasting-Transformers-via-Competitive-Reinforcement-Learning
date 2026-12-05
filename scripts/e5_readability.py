"""A24 addendum 4 (RQ2): readability of E5's metrics on the same sets.

E5 (scripts/e5_referee.py, unchanged) scored, per LLM search run, the
referee's Kendall tau and top-2 regret on the run's proposals, on 200
quality-matched random sets and on 200 plain random sets. This script replays
E5's per-run loop with the same referee (e5_epochk.fit_referee, which builds
it exactly as E5 does: same E1 rows, DRAW_SEED training draw, trees, features
and chosen k), the same pool and matching groups, the same run files in E5's
order and the same generator, numpy default_rng(0), consumed per run as the
200 matched draws and then the 200 plain draws. A file is refused unless every
recorded per-run value (tau_true, tau_final and top2_regret_sd on proposals,
matched and plain, with each run's search seed and set size) is reproduced
within 1e-12; the recorded k, seed_sd, interval level and, when the file has
them, sources must agree too. A refused file is named in the output with the
reasons, its values are left out, and the script exits nonzero. No tolerance is
relaxed.

Only the methods the recorded E5 file lists are replayed. A run of any other
method (K4F's qwen_re under results/search, added after the E4-era files were
written) is skipped before it touches the generator, so the recorded runs see
the generator stream E5 gave them. The interval family is the recorded file's:
level 1 - 0.05/k with k its methods.

Per set (proposals; matched and plain as the mean over the same 200 draws),
with v(1) <= ... <= v(n) the set's true table values (Table.true_value, E5's
regret target) and s the recorded file's seed_sd:

1. every file: the exact random-pair regret
   R = sum over i = 1 to n-1 of (n - i)(v(i) - v(1)) / (C(n,2) s),
   the expected regret of a pair drawn uniformly from the set, and the excess,
   the referee's top-2 regret minus R on the same set;
2. e4b files: the SD of the true values (ddof 1); the share of pairs with
   |v_a - v_b| < s; Kendall tau of the referee's prediction against the true
   values over the pairs with |v_a - v_b| >= s, as (concordant - discordant)
   / pairs, where a pair the prediction ties counts as neither;
3. the ILI e4b file, exploratory: Kendall tau-b (scipy, as E5) of the
   referee's prediction against the mean of seeds 2022 and 2023, on E5's
   same draws (matched on the three-seed mean, not re-drawn). Each run also
   records how many of its proposals the search saw at seed 2022 or 2023
   (the seed in the config's charge), so the share of proposals whose seen
   seed is inside that label can be reported from the file.

Per method: the mean over search seeds on proposals, and proposals minus
matched and minus plain, each with the t interval over search seeds at the
file's level (as e5_referee.py). Descriptive: no margin, no flag.

Output: results/e5/<setting>_readability.json for tag e4 (replays the E4-era
results/e5/<setting>.json over the run files under results/search) and
results/e5/<setting>_readability_e4b.json for tag e4b (replays
results/e5/<setting>_e4b.json over results/e4b/search only, as E5 ran with
--extra-root results/e4b/search --only-extra).

Example:
    python scripts/e5_readability.py --dataset ETTh1 --horizon 336 --tag e4
    python scripts/e5_readability.py --dataset ILI --horizon 24 --tag e4b
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import e5_referee  # noqa: E402
from e5_epochk import fit_referee  # noqa: E402
from leaguetst.ledger import read_rows  # noqa: E402
from leaguetst.search.replay import Space, Table  # noqa: E402
from leaguetst.utils.githash import checked_git_hash  # noqa: E402

TAGS = ("e4", "e4b")
TOLERANCE = 1e-12
HELDOUT_SEEDS = (2022, 2023)
MIN_PROPOSALS = 5
KINDS = ("matched", "plain")
E4B_ROOT = Path("results") / "e4b" / "search"
MAX_LISTED = 20


def out_path(setting: str, tag: str, root: Path | None = None) -> Path:
    """results/e5/<setting>_readability.json (tag e4) or results/e5/<setting>_readability_e4b.json (tag e4b)."""
    if tag not in TAGS:
        raise ValueError(f"tag must be one of {TAGS}, not {tag!r}")
    name = f"{setting}_readability.json" if tag == "e4" else f"{setting}_readability_{tag}.json"
    return (root or ROOT) / "results" / "e5" / name


def recorded_path(setting: str, tag: str, root: Path | None = None) -> Path:
    """The E5 file a tag replays: results/e5/<setting>.json (e4) or results/e5/<setting>_e4b.json (e4b)."""
    if tag not in TAGS:
        raise ValueError(f"tag must be one of {TAGS}, not {tag!r}")
    name = f"{setting}.json" if tag == "e4" else f"{setting}_{tag}.json"
    return (root or ROOT) / "results" / "e5" / name


def random_pair_regret(values, s: float) -> float:
    """Expected regret, in units of s, of a pair drawn uniformly from the set: E[min of the pair] minus the set's best.

    With v sorted ascending, v(i) is the better value of exactly n - i of the C(n,2) pairs, so the
    expectation is sum over i of (n - i)(v(i) - v(1)) / C(n,2); exact, ties included.
    """
    v = np.sort(np.asarray(values, dtype=float))
    n = len(v)
    if n < 2:
        raise ValueError("a random pair needs at least two values")
    weights = n - np.arange(1, n + 1)
    return float(np.sum(weights * (v - v[0])) / (n * (n - 1) / 2 * s))


def pair_spread(predicted, true, s: float) -> tuple[float, float]:
    """(near-tie share, separated-pair tau) of one set.

    The near-tie share is the share of all pairs whose true values differ by less than s. The
    separated-pair tau is (concordant - discordant) / pairs over the pairs whose true values differ by at
    least s; a pair the prediction ties counts in the denominator only. With no separated pair it is nan.
    """
    pred = np.asarray(predicted, dtype=float)
    true = np.asarray(true, dtype=float)
    a, b = np.triu_indices(len(true), 1)
    d_true, d_pred = true[a] - true[b], pred[a] - pred[b]
    separated = np.abs(d_true) >= s
    near_share = float(np.mean(~separated))
    n_sep = int(separated.sum())
    if n_sep == 0:
        return near_share, float("nan")
    return near_share, float(np.sum(np.sign(d_pred[separated]) * np.sign(d_true[separated])) / n_sep)


def heldout_label(table: Table, cid: str) -> float:
    """Mean of the config's best values at seeds 2022 and 2023; both must be in the table."""
    seeds = table.obs[cid]
    missing = [x for x in HELDOUT_SEEDS if x not in seeds]
    if missing:
        raise ValueError(f"{cid} has no table value at seed(s) {missing}; the held-out label needs both")
    return float(np.mean([seeds[x].best for x in HELDOUT_SEEDS]))


def set_values(ids: list[str], predicted: dict[str, float], table: Table, sd: float, s: float,
               spread: bool, heldout: bool) -> dict[str, float]:
    """E5's three values on one set (e5_referee.metrics, with E5's own seed SD) and this addendum's values."""
    values = e5_referee.metrics(ids, predicted, table, sd)
    true = [table.true_value(c) for c in ids]
    pred = [predicted[c] for c in ids]
    r = random_pair_regret(true, s)
    values["random_pair_regret_sd"] = r
    values["excess_sd"] = values["top2_regret_sd"] - r
    if spread:
        values["sd_true"] = float(np.std(true, ddof=1))
        values["near_tie_share"], values["tau_separated"] = pair_spread(pred, true, s)
    if heldout:
        values["tau_heldout_label"] = float(kendalltau(pred, [heldout_label(table, c) for c in ids])[0])
    return values


def matcher(pool: list[str], table: Table, space: Space):
    """E5's matched_set (e5_referee.main), with the generator passed in instead of closed over."""
    nearest = e5_referee.NEAREST
    groups: dict = {}
    for c in pool:
        groups.setdefault(space.choices[c]["instance_norm"], []).append(c)
    for members in groups.values():
        members.sort(key=table.true_value)
    pos = {c: i for members in groups.values() for i, c in enumerate(members)}

    def matched_set(proposed: list[str], rng: np.random.Generator) -> list[str]:
        taken, pick = set(proposed), set()
        for c in proposed:
            members, i = groups[space.choices[c]["instance_norm"]], pos[c]
            near = [x for x in members[max(0, i - 3 * nearest): i + 3 * nearest + 1] if x not in taken and x not in pick]
            if not near:  # every neighbour is taken: widen to the whole group
                near = [x for x in members if x not in taken and x not in pick]
            near.sort(key=lambda x: abs(pos[x] - i))
            pick.add(near[int(rng.integers(min(nearest, len(near))))])
        return sorted(pick)

    return matched_set


def replay(runs: list[dict], listed: set[str], pool: list[str], predicted: dict[str, float], table: Table,
           space: Space, sd: float, s: float, spread: bool, heldout: bool) -> tuple[dict[str, list[dict]], dict[str, int]]:
    """E5's per-run loop on the same generator stream; returns (entries per method, skipped runs per method).

    A run of a method not in ``listed`` is skipped before it touches the generator. A run with fewer than
    five distinct charged configs in the pool is skipped as in E5 (it never drew).
    """
    matched_set = matcher(pool, table, space)
    rng = np.random.default_rng(0)
    by_method: dict[str, list[dict]] = {}
    skipped: dict[str, int] = {}
    for run in runs:
        if run["method"] not in listed:
            skipped[run["method"]] = skipped.get(run["method"], 0) + 1
            continue
        proposed = sorted({c for c, *_ in run["charges"] if c in predicted})
        if len(proposed) < MIN_PROPOSALS:
            continue
        others = [c for c in pool if c not in set(proposed)]
        matched_sets = [matched_set(proposed, rng) for _ in range(e5_referee.N_MATCHED)]
        plain_sets = [sorted(rng.choice(others, len(proposed), replace=False)) for _ in range(e5_referee.N_MATCHED)]
        entry = {"seed": run["seed"], "n": len(proposed),
                 "proposals": set_values(proposed, predicted, table, sd, s, spread, heldout)}
        for kind, sets in zip(KINDS, (matched_sets, plain_sets)):
            per_set = [set_values(x, predicted, table, sd, s, spread, heldout) for x in sets]
            entry[kind] = {m: float(np.mean([v[m] for v in per_set])) for m in per_set[0]}
        if heldout:
            seen: dict[str, int] = {}
            for c, seed, *_ in run["charges"]:
                seen.setdefault(c, int(seed))
            entry["seen_seed_in_label"] = sum(1 for c in proposed if seen[c] in HELDOUT_SEEDS)
        by_method.setdefault(run["method"], []).append(entry)
    return by_method, skipped


def close(recorded, replayed) -> bool:
    """Equal within TOLERANCE; two nans are equal."""
    x, y = float(recorded), float(replayed)
    if math.isnan(x) or math.isnan(y):
        return math.isnan(x) and math.isnan(y)
    return abs(x - y) <= TOLERANCE


def check(recorded_methods: dict, by_method: dict[str, list[dict]]) -> tuple[int, list[str]]:
    """(values compared, mismatches): every recorded run against the replayed run in the same position."""
    compared, mismatches = 0, []
    for method in sorted(set(recorded_methods) | set(by_method)):
        old = recorded_methods.get(method, {}).get("runs", [])
        new = by_method.get(method, [])
        if len(old) != len(new):
            mismatches.append(f"{method}: {len(old)} recorded runs, {len(new)} replayed")
            continue
        for i, (a, b) in enumerate(zip(old, new)):
            if a["seed"] != b["seed"] or a["n"] != b["n"]:
                mismatches.append(f"{method} run {i}: recorded seed {a['seed']} n {a['n']}, "
                                  f"replayed seed {b['seed']} n {b['n']}")
                continue
            for kind in ("proposals",) + KINDS:
                for m in e5_referee.METRICS:
                    compared += 1
                    if not close(a[kind][m], b[kind][m]):
                        mismatches.append(f"{method} seed {a['seed']} {kind} {m}: recorded {a[kind][m]!r}, "
                                          f"replayed {b[kind][m]!r}")
    return compared, mismatches


def t_interval(values, alpha: float) -> tuple[float, float, float]:
    """(mean, low, high) with the t interval at level 1 - alpha; nan bounds for a single value."""
    a = np.asarray(values, dtype=float)
    n = len(a)
    half = float(student_t.ppf(1 - alpha / 2, n - 1) * a.std(ddof=1) / np.sqrt(n)) if n >= 2 else float("nan")
    return float(a.mean()), float(a.mean() - half), float(a.mean() + half)


def summarise(entries: list[dict], alpha: float) -> dict:
    """Per metric: the mean over search seeds on proposals with its interval, and proposals minus each comparison."""
    summary = {"runs": len(entries), "mean_proposals": float(np.mean([e["n"] for e in entries]))}
    for m in entries[0]["proposals"]:
        own = np.array([e["proposals"][m] for e in entries], dtype=float)
        mean, low, high = t_interval(own, alpha)
        summary[m] = {"proposals": mean, "proposals_low": low, "proposals_high": high}
        for kind in KINDS:
            other = np.array([e[kind][m] for e in entries], dtype=float)
            diff, low, high = t_interval(own - other, alpha)
            summary[m][kind] = {"mean": float(other.mean()), "diff": diff, "low": low, "high": high}
    if "seen_seed_in_label" in entries[0]:
        summary["seen_seed_in_label"] = int(sum(e["seen_seed_in_label"] for e in entries))
        summary["proposals_scored"] = int(sum(e["n"] for e in entries))
    return summary


def readability(dataset: str, horizon: int, tag: str, root: Path, git_hash: str) -> dict:
    """Replay one recorded E5 file, check it, and return the output file's content.

    For tag e4 the run files come from e5_referee.run_files over results/search, so ``root`` must be the
    root e5_referee reads (its ROOT).
    """
    if tag == "e4" and Path(e5_referee.ROOT) != Path(root):
        raise ValueError(f"tag e4 reads results/search under e5_referee.ROOT ({e5_referee.ROOT}), not {root}")
    setting = f"{dataset}_T{horizon}"
    recorded_file = recorded_path(setting, tag, root)
    recorded = json.loads(recorded_file.read_text())
    rows = [r for r in read_rows(root / "results" / "ledger.jsonl") if r["item"] == "E1"
            and r["dataset"] == dataset and int(r["horizon"]) == horizon]
    table, space, k, pool, predicted = fit_referee(rows, dataset, horizon, fidelity_dir=root / "results" / "fidelity")
    sd = table.seed_sd()
    s = float(recorded["seed_sd"])
    files = e5_referee.run_files(setting, [root / E4B_ROOT] if tag == "e4b" else [], tag == "e4b")
    sources = [str(p.relative_to(root)) for p in files]
    runs = []
    for path in files:
        runs += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    listed = set(recorded["methods"])
    spread, heldout = tag == "e4b", tag == "e4b" and dataset == "ILI"
    by_method, skipped = replay(runs, listed, pool, predicted, table, space, sd, s, spread, heldout)
    alpha = 0.05 / max(1, len(listed))

    refusal = []
    if int(recorded["k"]) != k:
        refusal.append(f"k: recorded {recorded['k']}, rebuilt {k}")
    if not close(recorded["seed_sd"], sd):
        refusal.append(f"seed_sd: recorded {recorded['seed_sd']!r}, rebuilt {sd!r}")
    if not close(recorded["interval_level"], 1 - alpha):
        refusal.append(f"interval_level: recorded {recorded['interval_level']!r}, 1 - 0.05/{len(listed)} = {1 - alpha!r}")
    if "sources" in recorded and recorded["sources"] != sources:
        refusal.append(f"sources: the {len(recorded['sources'])} recorded run files differ from the {len(sources)} read today")
    compared, mismatches = check(recorded["methods"], by_method)
    refusal += mismatches

    result = {"dataset": dataset, "horizon": horizon, "tag": tag, "k": k, "seed_sd": s,
              "recorded": str(recorded_file.relative_to(root)), "sources": sources, "skipped_methods": skipped,
              "n_matched": e5_referee.N_MATCHED, "tolerance": TOLERANCE, "values_compared": compared,
              "interval_level": 1 - alpha, "reproduced": not refusal, "mismatches": len(refusal),
              "refusal": refusal[:MAX_LISTED], "git_hash": git_hash, "methods": {}}
    if heldout:
        result["heldout_seeds"] = list(HELDOUT_SEEDS)
    if refusal:
        return result
    for method, entries in sorted(by_method.items()):
        result["methods"][method] = {"summary": summarise(entries, alpha), "runs": entries}
    if heldout:
        seen = sum(v["summary"]["seen_seed_in_label"] for v in result["methods"].values())
        scored = sum(v["summary"]["proposals_scored"] for v in result["methods"].values())
        result["seen_seed_in_label_share"] = seen / scored if scored else float("nan")
    return result


def print_result(result: dict) -> None:
    setting = f"{result['dataset']}_T{result['horizon']}"
    if not result["reproduced"]:
        print(f"{setting} ({result['tag']}): REFUSED, {result['recorded']} is not reproduced within {TOLERANCE} "
              f"({result['mismatches']} problems)")
        for line in result["refusal"]:
            print(f"  {line}")
        return
    print(f"{setting} ({result['tag']}): {result['recorded']} reproduced ({result['values_compared']} values), "
          f"interval level {result['interval_level']:.4f}" +
          (f"; skipped runs of {result['skipped_methods']}" if result["skipped_methods"] else ""))
    for method, block in result["methods"].items():
        s = block["summary"]
        x = s["excess_sd"]
        print(f"  {method}: {s['runs']} runs; top-2 regret {s['top2_regret_sd']['proposals']:.3f}, random pair "
              f"{s['random_pair_regret_sd']['proposals']:.3f}, excess {x['proposals']:+.3f} "
              f"[{x['proposals_low']:+.3f}, {x['proposals_high']:+.3f}], minus matched {x['matched']['diff']:+.3f} "
              f"[{x['matched']['low']:+.3f}, {x['matched']['high']:+.3f}]")
        if "tau_separated" in s:
            t = s["tau_separated"]
            print(f"    SD of true values {s['sd_true']['proposals']:.4f} (plain {s['sd_true']['plain']['mean']:.4f}), "
                  f"near-tie share {s['near_tie_share']['proposals']:.3f}, separated-pair tau {t['proposals']:.3f} "
                  f"minus matched {t['matched']['diff']:+.3f} [{t['matched']['low']:+.3f}, {t['matched']['high']:+.3f}]")
        if "tau_heldout_label" in s:
            h = s["tau_heldout_label"]
            print(f"    tau against the 2022-2023 mean {h['proposals']:.3f} minus matched {h['matched']['diff']:+.3f} "
                  f"[{h['matched']['low']:+.3f}, {h['matched']['high']:+.3f}] (exploratory)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--tag", required=True, choices=TAGS,
                        help="e4 (results/e5/<setting>.json over results/search) or e4b "
                             "(results/e5/<setting>_e4b.json over results/e4b/search only)")
    args = parser.parse_args()
    setting = f"{args.dataset}_T{args.horizon}"
    git_hash = checked_git_hash(ROOT, ("leaguetst", "scripts"))
    result = readability(args.dataset, args.horizon, args.tag, ROOT, git_hash)
    out = out_path(setting, args.tag, ROOT)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print_result(result)
    print(f"wrote {out.relative_to(ROOT)}")
    return 0 if result["reproduced"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
