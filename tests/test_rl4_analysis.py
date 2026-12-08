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


# Attempt 4's G4 (A42.10 with the critic's E9 and E10).

GOOD, BAD = 0.001, 0.5


def test_g4_procedure_on_synthetic_claims():
    run = A.sequence_procedure
    # A rejection at test 2 after a non-rejection at test 1 is never credited.
    out = run({"S_L": [BAD, GOOD, GOOD, GOOD, GOOD, GOOD], "S_G": [BAD] * 6})
    assert out["S_L"]["credited"] == 0 and out["S_L"]["tested_at"][1] is None
    # A co-condition failure (p* = 1) stops the sequence.
    out = run({"S_L": [GOOD, GOOD, 1.0, GOOD, GOOD, GOOD], "S_G": [BAD] * 6})
    assert out["S_L"]["credited"] == 2 and not out["S_L"]["passed_level"]
    # Five credits pass nothing; six pass the level, and the other sequence resumes at its first non-credit at 0.0125
    # and stops again at its next non-credit.
    out = run({"S_L": [GOOD] * 5 + [BAD], "S_G": [GOOD, 0.01, BAD, GOOD, GOOD, GOOD]})
    assert out["S_G"]["credited"] == 1 and out["S_G"]["level"] == pytest.approx(0.00625)
    out = run({"S_L": [GOOD] * 6, "S_G": [GOOD, 0.01, BAD, GOOD, GOOD, GOOD]})
    assert out["S_L"]["passed_level"] and out["S_G"]["credited"] == 2
    assert out["S_G"]["tested_at"][:3] == [pytest.approx(0.00625), pytest.approx(0.0125), pytest.approx(0.0125)]
    assert out["S_G"]["tested_at"][3:] == [None, None, None]
    # The pass works in either direction; a sequence stopped at G-ID passes no level and credits nothing.
    out = run({"S_L": [GOOD, 0.01, BAD, GOOD, GOOD, GOOD], "S_G": [GOOD] * 6})
    assert out["S_L"]["credited"] == 2
    out = run({"S_L": [0.0] * 6, "S_G": [GOOD, 0.01, BAD, GOOD, GOOD, GOOD]}, stopped=["S_L"])
    assert out["S_L"]["credited"] == 0 and not out["S_L"]["passed_level"] and out["S_G"]["credited"] == 1


def _cmp(mean, p, policies_ok=True, interval_ok=True):
    return {"mean_diff": mean, "p": p, "all_policies_win_side": policies_ok, "policy_interval_excludes_0": interval_ok}


def test_p_star_takes_the_worst_case_and_the_anonymised_copy():
    assert A.p_star(_cmp(-1, 0.001), _cmp(-1, 0.004), _cmp(-1, 0.002)) == 0.004
    assert A.p_star(_cmp(-1, 0.001), _cmp(-1, 0.001), _cmp(-1, 0.009)) == 0.009
    assert A.p_star(_cmp(-1, 0.001), _cmp(0.1, 0.001), _cmp(-1, 0.001)) == 1.0
    assert A.p_star(_cmp(-1, 0.001), _cmp(-1, 0.001), _cmp(0.2, 0.001)) == 1.0
    assert A.p_star(_cmp(-1, 0.001, policies_ok=False), _cmp(-1, 0.001), _cmp(-1, 0.001)) == 1.0
    assert A.p_star(_cmp(-1, 0.001, interval_ok=False), _cmp(-1, 0.001), _cmp(-1, 0.001)) == 1.0
    assert A.p_star(_cmp(-1, 0.001), _cmp(-1, 0.001), None) == 1.0


def test_worst_case_is_e4b_rule_d5():
    test = A.ArmValues({0: 1.0, 1: 2.0, 2: 3.0, 4: 1.5}, {s: s // 2 for s in range(6)}, failed=frozenset({4}),
                       failed_policies=frozenset({1}))
    comp = A.ArmValues({s: 2.5 for s in range(6)} | {5: 0.5}, failed=frozenset({5}))
    wt, wc = A.worst_case(test, comp, range(6))
    worst, best = 3.0, 0.5
    assert wt.values == {0: 1.0, 1: 2.0, 2: worst, 3: worst, 4: worst, 5: worst}
    assert wc.values == {0: 2.5, 1: 2.5, 2: 2.5, 3: 2.5, 4: 2.5, 5: best}


def test_g4_refuses_an_incomplete_or_unregistered_policy_map():
    good = A.ArmValues({s: 1.0 for s in range(100)}, {s: s // 20 for s in range(100)})
    A.check_policy_map("grpo_v3", good, 5)
    A.check_policy_map("shuffled_v3", A.ArmValues({s: 1.0 for s in range(60)}, {s: s // 20 for s in range(60)}), 3)
    with pytest.raises(ValueError, match="policy map"):
        A.check_policy_map("grpo_v3", A.ArmValues(good.values, {s: s // 20 for s in range(99)}), 5)
    with pytest.raises(ValueError, match="policy map"):
        A.check_policy_map("grpo_v3", A.ArmValues(good.values, {s: s % 5 for s in range(100)}), 5)


def _v4_arms(rng, shift, anon_shift=None):
    base = rng.normal(0.4, 0.05, 100)
    blocks = {s: s // 20 for s in range(100)}
    named, anon = {}, {}
    for name, offset in (("league_v3", shift), ("grpo_v3", shift), ("uniform_v3", shift), ("sft_v3", 0.0),
                         ("random", 0.0), ("tpe_warm", 0.0), ("tpe", 0.0), ("re", 0.0), ("asha", 0.0)):
        policy = blocks if name in A.POLICY_BLOCKS else {}
        named[name] = A.ArmValues(dict(enumerate(base + offset + rng.normal(0, 0.01, 100))), policy)
        a_off = offset if anon_shift is None or offset == 0.0 else anon_shift
        anon[name] = A.ArmValues(dict(enumerate(base + a_off + rng.normal(0, 0.01, 100))), policy)
    return named, anon


def test_g4_end_to_end_on_synthetic_arms():
    named, anon = _v4_arms(np.random.default_rng(1), -0.05)
    out = A.primary_family(named, anon, resamples=200, permutations=2000)
    assert all(e["status"] == "credited" for s in out["sequences"].values() for e in s["tests"])
    assert out["answer"].startswith("RQ1: yes") and "was not shown to matter" in out["answer"]
    assert not out["family_l"]["competitive"]
    named, anon = _v4_arms(np.random.default_rng(2), -0.05, anon_shift=+0.05)
    out = A.primary_family(named, anon, resamples=200, permutations=2000)
    statuses = [e["status"] for e in out["sequences"]["S_L"]["tests"]]
    assert statuses == ["rejected, co-condition failed"] + ["not reached"] * 5 and out["answer"].startswith("RQ1: no")
    named, anon = _v4_arms(np.random.default_rng(3), -0.05)
    out = A.primary_family(named, anon, deployed={"league_v3": False}, resamples=200, permutations=2000)
    assert {e["status"] for e in out["sequences"]["S_L"]["tests"]} == {"stopped at G-ID"}
    assert out["sequences"]["S_G"]["level"] == pytest.approx(A.ALPHA / 2) and out["family_l"]["tests"]["grpo_v3"]["p_star"] == 1.0
    bad = dict(named)
    bad["grpo_v3"] = A.ArmValues(named["grpo_v3"].values, {s: 0 for s in range(100)})
    with pytest.raises(ValueError, match="policy map"):
        A.primary_family(bad, anon, resamples=200, permutations=2000)


def test_g4_familywise_error_under_the_global_null_is_at_most_0_0125():
    """Every arm equal in distribution (shared seed effects, so the twelve tests are correlated); p* taken as p_main
    with every co-condition passing except the mean's sign, an upper bound on the procedure's rejections."""
    rng = np.random.default_rng(20261208)
    sims, flips, n = 2000, 2000, 100
    signs = rng.choice([-1.0, 1.0], size=(flips, n))
    rejections = 0
    for _ in range(sims):
        seed_effect = rng.normal(0, 1, n)
        values = {a: seed_effect + rng.normal(0, 1, n) for a in ("league_v3", "grpo_v3") + A.SEQUENCE_V4}
        p_stars = {}
        for seq, arm in A.SEQUENCES_V4.items():
            d = np.array([values[arm] - values[c] for c in A.SEQUENCE_V4])
            stat = np.abs(signs @ d.T) >= np.abs(d.sum(axis=1)) - 1e-12
            p = (1 + stat.sum(axis=0)) / (1 + flips)
            p_stars[seq] = [float(pi) if d[i].mean() < 0 else 1.0 for i, pi in enumerate(p)]
        out = A.sequence_procedure(p_stars)
        rejections += any(out[s]["credited"] > 0 for s in out)
    rate = rejections / sims
    assert rate <= A.ALPHA + 3 * np.sqrt(A.ALPHA * (1 - A.ALPHA) / sims)
