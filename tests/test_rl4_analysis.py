"""The primary fixed sequence with its co-conditions, the league family, committed inputs and the output root."""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest

from leaguetst.rl4 import analysis as A

SEEDS = list(range(100))
FAST = {"resamples": 1000, "permutations": 20_000}


def _arm(shift: float, policies: int = 5, noise: float = 0.3, seed: int = 0, per_policy=None) -> A.ArmValues:
    rng = np.random.default_rng(seed)
    values, policy = {}, {}
    for i, s in enumerate(SEEDS):
        p = i * policies // len(SEEDS)
        extra = per_policy[p] if per_policy is not None else 0.0
        values[s] = 1.0 + shift + extra + noise * rng.normal()
        policy[s] = p
    return A.ArmValues(values, policy)


def _arms(grpo_shift: float, overrides=None) -> dict[str, A.ArmValues]:
    arms = {"grpo": _arm(grpo_shift, seed=1)}
    for j, name in enumerate(A.SEQUENCE):
        arms[name] = _arm(0.0, policies=5 if name == "sft" else 1, seed=10 + j)
    arms.update(overrides or {})
    return arms


def test_a_clear_win_on_every_test_and_copy_is_yes():
    out = A.primary_sequence(_arms(-0.5), "grpo", _arms(-0.5), **FAST)
    assert out["rq1"] == "yes" and [t["status"] for t in out["tests"]] == ["credited"] * 6
    assert all(t["main"]["policies"] == 5 for t in out["tests"])


def test_a_rejection_after_a_non_rejection_is_not_credited():
    arms = _arms(-0.5, {"sft": _arm(-0.5, seed=99)})
    out = A.primary_sequence(arms, "grpo", arms, **FAST)
    assert out["tests"][0]["status"] == "not rejected"
    assert out["tests"][1]["main"]["rejected"] and out["tests"][1]["status"] == "not reached"
    assert not any(t["credited"] for t in out["tests"]) and out["rq1"] == "no"


def test_co_conditions_block_credit():
    arms = _arms(-0.5)
    anon_fail = _arms(0.0)
    out = A.primary_sequence(arms, "grpo", anon_fail, **FAST)
    assert out["tests"][0]["status"] == "rejected, co-condition failed" and not out["tests"][0]["co_conditions"]["anonymised_copy"]
    one_bad_policy = dict(arms, grpo=_arm(-0.5, seed=1, per_policy=[0, 0, 0, 0, 1.0]))
    out = A.primary_sequence(one_bad_policy, "grpo", dict(anon_fail, grpo=one_bad_policy["grpo"], sft=arms["sft"]), **FAST)
    first = out["tests"][0]
    assert not first["co_conditions"]["all_policies_win_side"] and not first["credited"]
    assert A.primary_sequence(arms, "grpo", None, **FAST)["rq1"] == "no"


def test_hierarchical_interval_widens_with_policy_spread():
    rng = np.random.default_rng(0)
    tight = [rng.normal(-0.3, 0.2, 20) for _ in range(5)]
    spread = [rng.normal(m, 0.2, 20) for m in (-1.0, -0.6, -0.3, 0.0, 0.4)]
    lo_t, hi_t = A.hierarchical_bootstrap(tight, 2000)
    lo_s, hi_s = A.hierarchical_bootstrap(spread, 2000)
    assert lo_t < np.mean(np.concatenate(tight)) < hi_t and (hi_s - lo_s) > 2 * (hi_t - lo_t)


def test_league_family_needs_both_rejections_for_competitive():
    arms = {"grpo_league": _arm(-0.5, seed=1), "grpo": _arm(0.0, seed=2), "grpo_uniform": _arm(0.0, seed=3)}
    assert A.league_family(arms, **FAST)["competitive"]
    arms["grpo_uniform"] = _arm(-0.5, seed=4)
    out = A.league_family(arms, **FAST)
    assert out["tests"]["vs_none"]["rejected"] and not out["competitive"]


def test_output_root_refuses_results_search(tmp_path):
    assert A.output_path("e4", "runs.json") == A.RESULTS_ROOT / "e4" / "runs.json"
    for bad in ("results/search/x.json", "./results/search/E4/runs.jsonl"):
        with pytest.raises(ValueError):
            A.output_path(bad, root=".")
    with pytest.raises(ValueError):
        A.output_path("../search/x.json")
    with pytest.raises(ValueError):
        A.write_json("results/search/x.json", {})


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_analysis_reads_only_committed_inputs_listed_in_a_manifest(tmp_path):
    repo = tmp_path / "repo"
    (repo / "results" / "attempt4").mkdir(parents=True)
    paths = []
    for copy, shift in (("named", -0.5), ("anon_keep", -0.5)):
        for name, arm in _arms(shift).items():
            path = repo / "results" / "attempt4" / f"{copy}_{name}.json"
            path.write_text(json.dumps({"arm": name, "copy": copy, "values": {str(s): v for s, v in arm.values.items()},
                                        "policy": {str(s): p for s, p in arm.policy.items()}}))
            paths.append(path)
    manifest_path = repo / "inputs.json"
    manifest_path.write_text(json.dumps(A.input_manifest(paths, repo)))
    _git(repo, "init", "-q")
    with pytest.raises(ValueError, match="not committed"):
        A.primary_sequence_from_files(manifest_path, repo, "grpo", **FAST)
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "inputs")
    out = A.primary_sequence_from_files(manifest_path, repo, "grpo", **FAST)
    assert out["rq1"] == "yes" and out["inputs"] == json.loads(manifest_path.read_text())["digest"]
    paths[0].write_text(paths[0].read_text().replace("named", "named "))
    with pytest.raises(ValueError, match="differs"):
        A.primary_sequence_from_files(manifest_path, repo, "grpo", **FAST)
