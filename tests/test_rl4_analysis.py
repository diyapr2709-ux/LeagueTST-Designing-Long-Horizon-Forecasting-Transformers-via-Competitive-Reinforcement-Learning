"""Gate G4 (two sequences, p*, worst case, family L), committed inputs and the output root."""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest

from leaguetst.rl4 import analysis as A



def test_hierarchical_interval_widens_with_policy_spread():
    rng = np.random.default_rng(0)
    tight = [rng.normal(-0.3, 0.2, 20) for _ in range(5)]
    spread = [rng.normal(m, 0.2, 20) for m in (-1.0, -0.6, -0.3, 0.0, 0.4)]
    lo_t, hi_t = A.hierarchical_bootstrap(tight, 2000)
    lo_s, hi_s = A.hierarchical_bootstrap(spread, 2000)
    assert lo_t < np.mean(np.concatenate(tight)) < hi_t and (hi_s - lo_s) > 2 * (hi_t - lo_t)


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


def test_g4_with_uniform_v3_at_three_policies_after_ladder_step_1():
    named, anon = _v4_arms(np.random.default_rng(4), -0.05)
    for copy in (named, anon):
        u = copy["uniform_v3"]
        copy["uniform_v3"] = A.ArmValues({s: v for s, v in u.values.items() if s < 60}, {s: s // 20 for s in range(60)})
    with pytest.raises(ValueError, match="policy map"):
        A.primary_family(named, anon, resamples=200, permutations=2000)
    out = A.primary_family(named, anon, resamples=200, permutations=2000, uniform_policies=3)
    assert out["family_l"]["tests"]["uniform_v3"]["descriptive"] and not out["family_l"]["competitive"]
    assert out["sequences"]["S_L"]["credited"] == 6


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_g4_reads_only_committed_inputs_listed_in_a_manifest(tmp_path):
    repo = tmp_path / "repo"
    (repo / "results" / "attempt4").mkdir(parents=True)
    named, anon = _v4_arms(np.random.default_rng(5), -0.05)
    named["grpo_v3"] = A.ArmValues(named["grpo_v3"].values, named["grpo_v3"].policy, failed=frozenset({3}))
    paths = []
    for copy, arms in (("named", named), ("anon_keep", anon)):
        for name, arm in arms.items():
            path = repo / "results" / "attempt4" / f"{copy}_{name}.json"
            path.write_text(json.dumps({"arm": name, "copy": copy, "values": {str(s): v for s, v in arm.values.items()},
                                        "policy": {str(s): p for s, p in arm.policy.items()},
                                        "failed": sorted(arm.failed)}))
            paths.append(path)
    manifest_path = repo / "inputs.json"
    manifest_path.write_text(json.dumps(A.input_manifest(paths, repo)))
    _git(repo, "init", "-q")
    with pytest.raises(ValueError, match="not committed"):
        A.primary_sequence_from_files(manifest_path, repo, resamples=200, permutations=2000)
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "inputs")
    out = A.primary_sequence_from_files(manifest_path, repo, resamples=200, permutations=2000)
    assert out["answer"].startswith("RQ1: yes") and out["inputs"] == json.loads(manifest_path.read_text())["digest"]
    first = out["sequences"]["S_G"]["tests"][0]
    assert first["worst"]["n"] == 100 and first["main"]["n"] == 99 and first["p_star"] >= first["main"]["p"]
    paths[0].write_text(paths[0].read_text().replace("named", "named "))
    with pytest.raises(ValueError, match="differs"):
        A.primary_sequence_from_files(manifest_path, repo, resamples=200, permutations=2000)
