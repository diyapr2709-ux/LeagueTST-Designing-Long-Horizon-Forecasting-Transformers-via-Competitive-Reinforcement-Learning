"""RQ1's primary family for attempt 4 (critic 2.3), the league family, and the rules for where records live.

Primary family: one fixed sequence at alpha 0.0125 (Bonferroni over four attempts) for a trained arm (grpo, and
separately the league arm), against sft (the same LLM without RL), then random search, TPE warm-started from the
training tables, TPE, RE and ASHA. Each test is a two-sided paired sign-flip test over search seeds
(leaguetst.eval.paired); lower values are better. A test is credited only if it rejects with the trained arm
lower, every earlier test was credited, and three co-conditions hold:

* the same test on the order-preserving anonymised copy rejects at the same level in the same direction;
* each policy's mean paired difference is on the win side;
* the hierarchical 95% interval (policies resampled, then search seeds within each) lies below 0.

The first test that is not credited stops the sequence; later tests are reported "not reached" and never credited,
whatever their p. "RQ1: yes" needs all six credited.

League family (caveat audit C1): league vs no league and league vs uniform rivals, Holm at 0.05; "competitive" is
allowed only when both reject in the league's favour (A5).

Gate G4 as registered in A42.10 and A42.11 with the critic's texts (E9, E10) is ``primary_family``: two fixed
sequences, S_L for league_v3 and S_G for grpo_v3, each against sft_v3, random, tpe_warm, tpe, re and asha, each
starting at 0.00625; a test's credited p-value is p* = max(p_main, p_worst, p_anon) when the trained arm's mean
paired difference is below 0 in all three, every policy's mean is below 0 and the hierarchical interval lies below
0 (main analysis), else 1; a test is credited when p* is at most its sequence's current level and every earlier
test was credited; a sequence whose six tests are all credited passes its level to the other, which resumes at its
first non-credited test at 0.0125; a sequence stopped at G-ID passes nothing. The worst case is E4b's rule D5. A
trained arm whose values lack a policy index for a registered seed, or whose blocks are not the registered ones
(five policies of 20 seeds; three of 20 for shuffled_v3), is refused. Family L: league_v3 against grpo_v3 and
against uniform_v3, Holm at 0.025 on p*.

Inputs are read only from committed files listed, with their sha256, in a committed input manifest
(``load_committed_inputs``). Records of attempt 4 live under results/attempt4/; results/search/ (read by picks.py
and e5_referee.py) is refused.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from leaguetst.eval.paired import paired_bootstrap, paired_permutation_test

ALPHA = 0.0125
SEQUENCE = ("sft", "random", "tpe_warm", "tpe", "re", "asha")
RESULTS_ROOT = Path("results") / "attempt4"
FORBIDDEN_ROOTS = (Path("results") / "search",)


# Where records live.

def output_path(*parts: str, root: str | Path = RESULTS_ROOT) -> Path:
    """A path under attempt 4's results root; refuses results/search/ and anything outside the root."""
    path = Path(root).joinpath(*parts)
    norm = Path(*[p for p in path.parts if p not in (".",)])
    for bad in FORBIDDEN_ROOTS:
        if norm.parts[: len(bad.parts)] == bad.parts or bad.as_posix() in norm.as_posix():
            raise ValueError(f"{path}: attempt-4 records never go under {bad}/ (picks.py and e5_referee.py read it)")
    if ".." in norm.parts:
        raise ValueError(f"{path}: no parent references in a record path")
    return path


def write_json(path: str | Path, obj: Any) -> Path:
    """Write a record (sorted keys); the path must pass ``output_path``'s rules."""
    path = Path(path)
    output_path(str(path), root=".")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True, indent=1, default=float) + "\n")
    return path


# Hashes and git.

def sha256_path(path: str | Path) -> str:
    """sha256 of a file, or of a directory as its sorted (relative path, file sha256) list."""
    path = Path(path)
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    if path.is_dir():
        rows = [[p.relative_to(path).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest()]
                for p in sorted(path.rglob("*")) if p.is_file()]
        return hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    raise FileNotFoundError(path)


def _git(repo: str | Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)


def require_committed(path: str | Path, repo: str | Path) -> dict[str, str]:
    """The commit and time of a tracked, unmodified file; raises if it is untracked or changed since HEAD."""
    rel = str(Path(path).resolve().relative_to(Path(repo).resolve()))
    if _git(repo, "ls-files", "--error-unmatch", "--", rel).returncode != 0:
        raise ValueError(f"{rel} is not committed")
    if _git(repo, "diff", "--quiet", "HEAD", "--", rel).returncode != 0:
        raise ValueError(f"{rel} differs from its committed version")
    log = _git(repo, "log", "-1", "--format=%H %ct", "--", rel).stdout.split()
    return {"path": rel, "commit": log[0], "time": log[1]}


def input_manifest(paths: Sequence[str | Path], repo: str | Path) -> dict[str, Any]:
    """The manifest of analysis inputs: each file's path (relative to the repo) and sha256."""
    root = Path(repo).resolve()
    files = {str(Path(p).resolve().relative_to(root)): sha256_path(p) for p in paths}
    return {"files": files, "digest": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}


def load_committed_inputs(manifest_path: str | Path, repo: str | Path) -> dict[str, Any]:
    """Parsed JSON of every input the committed manifest lists; refuses an uncommitted or changed manifest or
    input, and any input whose sha256 differs from the manifest's."""
    require_committed(manifest_path, repo)
    manifest = json.loads(Path(manifest_path).read_text())
    out = {}
    for rel, digest in sorted(manifest["files"].items()):
        path = Path(repo) / rel
        require_committed(path, repo)
        if sha256_path(path) != digest:
            raise ValueError(f"{rel}: sha256 differs from the input manifest")
        out[rel] = json.loads(path.read_text())
    return out


# Comparisons.

@dataclass
class ArmValues:
    """One arm's endpoint value per search seed (lower is better) and the policy that produced it; ``failed`` seeds
    (failed or retried searches) and ``failed_policies`` (whose whole block counts as failed) feed the worst case."""

    values: dict[int, float]
    policy: dict[int, int] = field(default_factory=dict)
    failed: frozenset[int] = frozenset()
    failed_policies: frozenset[int] = frozenset()

    def failed_seeds(self) -> set[int]:
        return set(self.failed) | {s for s, p in self.policy.items() if p in self.failed_policies}

    def policy_of(self, seed: int) -> int:
        return self.policy.get(seed, 0)


def hierarchical_bootstrap(diffs_by_policy: Sequence[np.ndarray], resamples: int = 4000, level: float = 0.95,
                           seed: int = 0) -> tuple[float, float]:
    """Percentile interval of the mean difference: resample policies, then search seeds within each."""
    rng = np.random.default_rng(seed)
    groups = [np.asarray(d, dtype=float) for d in diffs_by_policy if len(d)]
    if not groups:
        raise ValueError("no differences")
    stats = np.empty(resamples)
    for b in range(resamples):
        chosen = rng.integers(len(groups), size=len(groups))
        stats[b] = np.mean([groups[j][rng.integers(len(groups[j]), size=len(groups[j]))].mean() for j in chosen])
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(stats, [tail, 1.0 - tail])
    return float(low), float(high)


def compare(test: ArmValues, comparator: ArmValues, alpha: float = ALPHA, resamples: int = 4000,
            permutations: int = 200_000) -> dict[str, Any]:
    """Paired comparison by search seed: sign-flip p, seed-level and hierarchical intervals, per-policy means."""
    seeds = sorted(set(test.values) & set(comparator.values))
    if len(seeds) < 2:
        raise ValueError("a paired comparison needs at least two shared search seeds")
    a = np.array([test.values[s] for s in seeds], dtype=float)
    b = np.array([comparator.values[s] for s in seeds], dtype=float)
    d = a - b
    by_policy: dict[int, list[float]] = {}
    for s, x in zip(seeds, d):
        by_policy.setdefault(test.policy_of(s), []).append(float(x))
    policy_means = {p: float(np.mean(v)) for p, v in sorted(by_policy.items())}
    low, high = hierarchical_bootstrap([np.array(v) for _, v in sorted(by_policy.items())], resamples)
    test_p = paired_permutation_test(a, b, n_permutations=permutations)
    seed_ci = paired_bootstrap(a, b, resamples)
    mean = float(d.mean())
    return {"n": len(seeds), "mean_diff": mean, "p": float(test_p["p"]), "seed_interval": [seed_ci["low"], seed_ci["high"]],
            "policy_interval": [low, high], "policy_means": policy_means, "policies": len(policy_means),
            "rejected": bool(test_p["p"] <= alpha and mean < 0), "all_policies_win_side": all(m < 0 for m in policy_means.values()),
            "policy_interval_excludes_0": bool(high < 0), "negative_pairs": int((d < 0).sum())}


def primary_sequence(arms: Mapping[str, ArmValues], test_arm: str, anonymised: Mapping[str, ArmValues] | None,
                     sequence: Sequence[str] = SEQUENCE, alpha: float = ALPHA, resamples: int = 4000,
                     permutations: int = 200_000) -> dict[str, Any]:
    """The fixed sequence with its co-conditions; see the module docstring."""
    tests, stopped = [], False
    for comparator in sequence:
        main = compare(arms[test_arm], arms[comparator], alpha, resamples, permutations)
        anon = compare(anonymised[test_arm], anonymised[comparator], alpha, resamples, permutations) if anonymised else None
        co = {"anonymised_copy": bool(anon is not None and anon["rejected"]),
              "all_policies_win_side": main["all_policies_win_side"],
              "policy_interval_excludes_0": main["policy_interval_excludes_0"]}
        if stopped:
            status, credited = "not reached", False
        else:
            credited = main["rejected"] and all(co.values())
            status = "credited" if credited else ("rejected, co-condition failed" if main["rejected"] else "not rejected")
            stopped = not credited
        tests.append({"comparator": comparator, "status": status, "credited": credited, "co_conditions": co,
                      "main": main, "anonymised": anon})
    answer = "yes" if all(t["credited"] for t in tests) and len(tests) == len(sequence) else "no"
    return {"test_arm": test_arm, "alpha": alpha, "sequence": list(sequence), "tests": tests, "rq1": answer}


def holm(p_values: Mapping[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    order = sorted(p_values, key=lambda k: p_values[k])
    m, running, stop, out = len(order), 0.0, False, {}
    for rank, name in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[name]))
        reject = bool((not stop) and p_values[name] <= alpha / (m - rank))
        stop = stop or not reject
        out[name] = {"p": float(p_values[name]), "p_holm": float(running), "reject": reject}
    return out


def league_family(arms: Mapping[str, ArmValues], league: str = "grpo_league", none: str = "grpo",
                  uniform: str = "grpo_uniform", alpha: float = 0.05, resamples: int = 4000,
                  permutations: int = 200_000) -> dict[str, Any]:
    """League vs no league and vs uniform rivals (Holm); "competitive" only if both reject with the league lower."""
    comps = {"vs_none": compare(arms[league], arms[none], 1.0, resamples, permutations),
             "vs_uniform": compare(arms[league], arms[uniform], 1.0, resamples, permutations)}
    adjusted = holm({k: v["p"] for k, v in comps.items()}, alpha)
    for k in comps:
        comps[k]["holm"] = adjusted[k]
        comps[k]["rejected"] = adjusted[k]["reject"] and comps[k]["mean_diff"] < 0
    return {"tests": comps, "competitive": all(c["rejected"] for c in comps.values()), "alpha": alpha}


def arms_from_inputs(inputs: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, ArmValues], dict[str, ArmValues]]:
    """(named, anonymised) arms from input records {"arm", "copy": "named" or "anon_keep", "values", "policy"}."""
    named, anon = {}, {}
    for record in inputs.values():
        arm = ArmValues({int(s): float(v) for s, v in record["values"].items()},
                        {int(s): int(p) for s, p in record.get("policy", {}).items()},
                        frozenset(int(s) for s in record.get("failed", ())),
                        frozenset(int(q) for q in record.get("failed_policies", ())))
        target = named if record["copy"] == "named" else anon if record["copy"] == "anon_keep" else None
        if target is None:
            raise ValueError(f"unknown copy {record['copy']!r}")
        if record["arm"] in target:
            raise ValueError(f"arm {record['arm']} listed twice for copy {record['copy']}")
        target[record["arm"]] = arm
    return named, anon


def primary_sequence_from_files(manifest_path: str | Path, repo: str | Path, test_arm: str,
                                sequence: Sequence[str] = SEQUENCE, alpha: float = ALPHA, resamples: int = 4000,
                                permutations: int = 200_000) -> dict[str, Any]:
    """The primary family from committed inputs only (gate G4's entry point)."""
    named, anon = arms_from_inputs(load_committed_inputs(manifest_path, repo))
    result = primary_sequence(named, test_arm, anon or None, sequence, alpha, resamples, permutations)
    result["inputs"] = json.loads(Path(manifest_path).read_text())["digest"]
    return result


# Attempt 4's registered G4 (A42.10, A42.11; critic E9, E10).

SEQUENCE_V4 = ("sft_v3", "random", "tpe_warm", "tpe", "re", "asha")
SEQUENCES_V4 = {"S_L": "league_v3", "S_G": "grpo_v3"}
SEEDS_V4 = tuple(range(100))
BLOCK = 20
POLICY_BLOCKS = {"league_v3": 5, "grpo_v3": 5, "uniform_v3": 5, "shuffled_v3": 3, "sft_v3": 5}
LEAGUE_ALPHA = 0.025


def check_policy_map(name: str, arm: ArmValues, n_policies: int, block: int = BLOCK) -> None:
    """Refuse an arm whose values lack a policy index for a registered seed or whose blocks are not contiguous blocks of
    ``block`` seeds (seed s to policy s // block)."""
    seeds = range(n_policies * block)
    missing = [s for s in seeds if s not in arm.policy]
    wrong = [s for s in seeds if s in arm.policy and arm.policy[s] != s // block]
    if missing or wrong:
        raise ValueError(f"{name}: policy map incomplete or not the registered blocks (missing {missing[:5]}, "
                         f"wrong {wrong[:5]})")


def worst_case(test: ArmValues, comparator: ArmValues, seeds: Sequence[int]) -> tuple[ArmValues, ArmValues]:
    """E4b's rule D5: a registered seed the arm under test lacks, failed or retried takes the worst value observed in
    either arm over all their seeds; such a seed of the comparator takes the best (lower is better)."""
    seen = [v for v in list(test.values.values()) + list(comparator.values.values()) if np.isfinite(v)]
    worst, best = max(seen), min(seen)
    bad_t, bad_c = test.failed_seeds(), comparator.failed_seeds()
    t = {s: worst if s not in test.values or s in bad_t or not np.isfinite(test.values[s]) else test.values[s]
         for s in seeds}
    c = {s: best if s not in comparator.values or s in bad_c or not np.isfinite(comparator.values[s])
         else comparator.values[s] for s in seeds}
    return ArmValues(t, dict(test.policy)), ArmValues(c, dict(comparator.policy))


def completed(arm: ArmValues) -> ArmValues:
    """The arm's completed seeds only (the main analysis)."""
    bad = arm.failed_seeds()
    return ArmValues({s: v for s, v in arm.values.items() if s not in bad and np.isfinite(v)}, dict(arm.policy))


def p_star(main: Mapping[str, Any], worst: Mapping[str, Any], anon: Mapping[str, Any] | None) -> float:
    """max(p_main, p_worst, p_anon) when the trained arm's mean is below 0 in all three, every policy's mean is below 0
    and the hierarchical interval lies below 0 (main analysis); else 1."""
    if anon is None:
        return 1.0
    ok = (all(r["mean_diff"] < 0 for r in (main, worst, anon)) and main["all_policies_win_side"]
          and main["policy_interval_excludes_0"])
    return float(max(main["p"], worst["p"], anon["p"])) if ok else 1.0


def test_entry(test_arm: str, comparator: str, arms: Mapping[str, ArmValues], anon: Mapping[str, ArmValues] | None,
               seeds: Sequence[int] = SEEDS_V4, resamples: int = 4000, permutations: int = 200_000) -> dict[str, Any]:
    """One registered test: the main, worst-case and anonymised-copy comparisons and its p*."""
    main = compare(completed(arms[test_arm]), completed(arms[comparator]), 1.0, resamples, permutations)
    wt, wc = worst_case(arms[test_arm], arms[comparator], seeds)
    worst = compare(wt, wc, 1.0, resamples, permutations)
    an = None
    if anon and test_arm in anon and comparator in anon:
        an = compare(completed(anon[test_arm]), completed(anon[comparator]), 1.0, resamples, permutations)
    return {"comparator": comparator, "main": main, "worst": worst, "anonymised": an, "p_star": p_star(main, worst, an)}


def sequence_procedure(p_stars: Mapping[str, Sequence[float]], alpha: float = ALPHA,
                       stopped: Sequence[str] = ()) -> dict[str, dict[str, Any]]:
    """The two-sequence procedure on credited p-values: each sequence starts at alpha over the number of sequences,
    credits in order while p* is at most its level, and a sequence whose tests are all credited passes its level to the
    sequences still running, which resume at their first non-credited test; a stopped (G-ID) sequence credits and
    passes nothing. Returns, per sequence, the credited count, its final level and the level each test was tested at."""
    names = list(p_stars)
    level = {n: alpha / len(names) for n in names}
    pos = {n: 0 for n in names}
    tested: dict[str, list[float | None]] = {n: [None] * len(p_stars[n]) for n in names}
    passed: set[str] = set()
    handled: set[str] = set()

    def advance(n: str) -> None:
        if n in stopped:
            return
        while pos[n] < len(p_stars[n]):
            tested[n][pos[n]] = level[n]
            if p_stars[n][pos[n]] > level[n]:
                return
            pos[n] += 1

    for n in names:
        advance(n)
    changed = True
    while changed:
        changed = False
        for n in names:
            if n in stopped or n in handled or pos[n] < len(p_stars[n]):
                continue
            handled.add(n)
            others = [m for m in names if m not in stopped and pos[m] < len(p_stars[m])]
            if not others:
                continue
            passed.add(n)
            for m in others:
                level[m] += level[n] / len(others)
                advance(m)
            level[n] = 0.0
            changed = True
    return {n: {"credited": pos[n], "level": level[n], "tested_at": tested[n], "passed_level": n in passed,
                "stopped_at_gid": n in stopped} for n in names}


def primary_family(arms: Mapping[str, ArmValues], anon: Mapping[str, ArmValues] | None,
                   deployed: Mapping[str, bool] | None = None, alpha: float = ALPHA, resamples: int = 4000,
                   permutations: int = 200_000) -> dict[str, Any]:
    """Gate G4: both sequences with their statuses, family L and the answer (see the module docstring)."""
    deployed = dict(deployed or {})
    for name, n in POLICY_BLOCKS.items():
        for copy in (arms, anon or {}):
            if name in copy:
                check_policy_map(name, copy[name], n)
    stopped = [s for s, arm in SEQUENCES_V4.items() if not deployed.get(arm, True)]
    entries = {s: [test_entry(arm, c, arms, anon, SEEDS_V4, resamples, permutations) if s not in stopped
                   else {"comparator": c, "p_star": 1.0} for c in SEQUENCE_V4] for s, arm in SEQUENCES_V4.items()}
    proc = sequence_procedure({s: [e["p_star"] for e in entries[s]] for s in entries}, alpha, stopped)
    for s, rows in entries.items():
        for i, e in enumerate(rows):
            at = proc[s]["tested_at"][i]
            e["tested_at"] = at
            if s in stopped:
                e["status"] = "stopped at G-ID"
            elif i < proc[s]["credited"]:
                e["status"] = "credited"
            elif i == proc[s]["credited"]:
                e["status"] = "rejected, co-condition failed" if e["main"]["p"] <= at and e["main"]["mean_diff"] < 0 \
                    else "not rejected"
            else:
                e["status"] = "not reached"
            e["credited"] = e["status"] == "credited"
    family_l = league_family_v4(arms, anon, deployed, resamples, permutations)
    family_l["competitive"] = family_l["competitive"] and bool(entries["S_L"][0].get("credited"))
    full = {s: proc[s]["credited"] == len(SEQUENCE_V4) for s in entries}
    first = {s: next((e["comparator"] for e in entries[s] if not e["credited"]), None) for s in entries}
    if full["S_L"]:
        answer = "RQ1: yes"
    elif full["S_G"]:
        answer = f"RQ1 as worded: no (S_L stopped at {first['S_L']}); the GRPO-trained architect without a league: yes"
    else:
        answer = f"RQ1: no (S_L stopped at {first['S_L']}, S_G stopped at {first['S_G']})"
    answer += "; the league " + ("was" if family_l["competitive"] else "was not") + " shown to matter (family L)"
    return {"alpha": alpha, "sequences": {s: {"arm": SEQUENCES_V4[s], "tests": entries[s], **proc[s]} for s in entries},
            "family_l": family_l, "answer": answer}


def league_family_v4(arms: Mapping[str, ArmValues], anon: Mapping[str, ArmValues] | None,
                     deployed: Mapping[str, bool] | None = None, resamples: int = 4000,
                     permutations: int = 200_000) -> dict[str, Any]:
    """Family L: league_v3 against grpo_v3 and against uniform_v3, Holm at 0.025 on p* (league_v3 as the arm under
    test); a comparison with an undeployed arm enters at p 1. "Competitive" also needs uniform_v3 at five policies
    (and, in primary_family, test 1 of S_L credited)."""
    deployed = dict(deployed or {})
    tests = {}
    for other in ("grpo_v3", "uniform_v3"):
        if deployed.get("league_v3", True) and deployed.get(other, True) and other in arms and "league_v3" in arms:
            tests[other] = test_entry("league_v3", other, arms, anon, SEEDS_V4, resamples, permutations)
        else:
            tests[other] = {"comparator": other, "p_star": 1.0}
    adjusted = holm({k: v["p_star"] for k, v in tests.items()}, LEAGUE_ALPHA)
    uniform_policies = len({p for p in arms["uniform_v3"].policy.values()}) if "uniform_v3" in arms else 0
    for k in tests:
        tests[k]["holm"] = adjusted[k]
        tests[k]["rejected"] = adjusted[k]["reject"]
    competitive = all(t["rejected"] for t in tests.values()) and uniform_policies >= 5
    return {"alpha": LEAGUE_ALPHA, "tests": tests, "competitive": competitive, "uniform_policies": uniform_policies}


def primary_family_from_files(manifest_path: str | Path, repo: str | Path, deployed: Mapping[str, bool] | None = None,
                              resamples: int = 4000, permutations: int = 200_000) -> dict[str, Any]:
    """Gate G4 from committed inputs only."""
    named, anon = arms_from_inputs(load_committed_inputs(manifest_path, repo))
    result = primary_family(named, anon or None, deployed, ALPHA, resamples, permutations)
    result["inputs"] = json.loads(Path(manifest_path).read_text())["digest"]
    return result
