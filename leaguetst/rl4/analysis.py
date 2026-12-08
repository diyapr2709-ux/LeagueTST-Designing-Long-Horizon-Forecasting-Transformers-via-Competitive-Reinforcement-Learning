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
    """One arm's endpoint value per search seed (lower is better) and the policy that produced it."""

    values: dict[int, float]
    policy: dict[int, int] = field(default_factory=dict)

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
                        {int(s): int(p) for s, p in record.get("policy", {}).items()})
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
