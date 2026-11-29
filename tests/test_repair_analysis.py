"""scripts/ablations/repair_analysis.py and report.repair_section (AB3 addendum 6) on synthetic records only.

Nothing here reads the pilot's files: every record is built below, and every path the module would read is
replaced by a temporary one (or by a trap that fails on any use).
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "ablations"))

import common  # noqa: E402
import llm_tests  # noqa: E402
import repair_analysis as ra  # noqa: E402

from leaguetst.search import configs_by_id  # noqa: E402
from leaguetst.search.replay import Space, Table, random_search, run_method  # noqa: E402

R0, R1, R2 = (ra.ARMS[a]["method"] for a in ("R0", "R1", "R2"))


class Trap:
    """Stands in for a pilot path: any use fails the test."""

    def __getattr__(self, name):
        raise AssertionError(f"pilot path used: {name}")

    def __truediv__(self, other):
        raise AssertionError("pilot path used")

    def __fspath__(self):
        raise AssertionError("pilot path used")


@pytest.fixture(autouse=True)
def no_pilot_paths(monkeypatch):
    for name in ("PILOT", "AB3", "REF", "REVIN_ON_RUNS", "RESULT"):
        monkeypatch.setattr(ra, name, Trap())


# ---------------------------------------------------------------- synthetic table and records

@pytest.fixture(scope="module")
def table() -> Table:
    rng = np.random.default_rng(2)
    rows = []
    for cid, config in configs_by_id().items():
        quality = 0.4 + 0.04 * (not config.instance_norm) + 0.02 * config.n_layers
        for seed in (2021, 2022, 2023):
            n = int(rng.integers(10, 31))
            curve = list(quality * (1 + np.exp(-np.arange(1, n + 1) / 3)) + rng.normal(0, 0.005, n))
            rows.append({"config_id": cid, "seed": seed, "val_curve": curve, "train_curve": [v * 0.8 for v in curve],
                         "best_val_mse": min(curve), "epochs_run": n, "model_config": config.to_dict()})
    return Table(rows)


def search(table, ids, method, seed, policy=None, repeats=4):
    oracle = run_method(random_search, table, Space(ids), common.MAX_EPOCHS, seed, 0.0)
    record = common.record(method, seed, oracle, 0.0)
    record.update({"proposals": 80, "invalid": 2, "repaired": 1, "repeats": repeats, "steps": 10, "seconds": 1.0})
    if policy is not None:
        record["policy"] = policy
    return record


def update_row(step, kl, adv=None, rivals=4, repeat=0.1):
    row = {"step": step, "episode": 1, "loss": 0.1, "kl": kl, "reward_mean": 1.0 + step / 100, "repeat_rate": repeat,
           "invalid_rate": 0.0, "rivals": rivals, "unique_rate": 1.0, "onpolicy_mean": 0.001, "onpolicy_gap": 0.01}
    if adv is not None:
        row["advantage_abs_mean"] = adv
    return row


def skipped_row(step):
    return {"step": step, "episode": 1, "skipped": "tied", "loss": None, "kl": None, "onpolicy_gap": None, "onpolicy_mean": None,
            "reward_mean": 0.9, "repeat_rate": 1.0, "invalid_rate": 0.0, "rivals": 4, "unique_rate": 0.125, "own_reward": -1.0}


def repaired_record(name, seed, kl, adv, skipped=(), missing=()):
    log = [skipped_row(s) if s in skipped else update_row(s, kl(s), adv) for s in range(1, 31) if s not in missing]
    return {"job": {"run_name": name, "seed": seed, "beta": 0.04, "steps": 30}, "log": log, "skipped_tied": len(skipped),
            "flags": {"advantage": "centered", "skip_tied": True}, "label": "exploratory"}


def ab3_record(p):
    """llm_mps.py's layout: 120 steps, no advantage field, step 1 without rivals, one step with no budget left."""
    log = [update_row(s, 0.01, rivals=0 if s == 1 else 4) for s in range(1, 121) if s not in (13, 77)]
    return {"job": {"run_name": f"grpo_league_ETTh1_seed{100 + p}", "seed": 100 + p, "beta": 0.04, "steps": 120}, "log": log}


@pytest.fixture(scope="module")
def records(table):
    space = Space(table.ids)
    on = [c for c in space.ids if space.choices[c]["instance_norm"]]
    pilot = [search(table, on, R0, p + 10 * k, p) for p in range(10) for k in range(3)]
    pilot += [search(table, space.ids, m, p + 10 * k, p) for m in (R1, R2) for p in range(10) for k in range(3)]
    training = []
    for p in range(10):
        # R1: every policy moves (KL 1e-4 * step: the last five updates, steps 26 to 30, average 0.0028); policy 0 skips the tied
        # steps 26 and 29 and has no budget at step 5, so it makes 27 updates and its window is steps 24, 25, 27, 28 and 30
        skipped = (26, 29) if p == 0 else ()
        missing = (5,) if p == 0 else ()
        training.append(repaired_record(f"grpo_league_ETTh1_seed{100 + p}_centered_tied", 100 + p, lambda s: 1e-4 * s, 0.05 * (p + 1), skipped, missing))
        # R2: only 7 policies move (policies 0 to 2 stay at 5e-4), so the check fails
        training.append(repaired_record(f"grpo_league_ETTh1_seed{100 + p}_centered_tied_fkl", 100 + p,
                                        (lambda s: 5e-4) if p < 3 else (lambda s: 0.0025), 0.02))
    ab3_runs = [search(table, space.ids, ra.AB3_METHOD, p) for p in range(10)]
    ab3_runs += [search(table, space.ids, "grpo_league_from_ETTh1_steps60_mps", p) for p in range(10)]  # filtered out
    ab3_training = [ab3_record(p) for p in range(10)]
    ref_runs = [search(table, space.ids, ra.REF_METHOD, s) for s in range(30)]
    revin_runs = [search(table, on, ra.REVIN_ON_METHOD, s) for s in range(30)]
    return {"pilot": pilot, "training": training, "errors": [], "ab3_runs": ab3_runs, "ab3_training": ab3_training,
            "ref_runs": ref_runs, "revin_runs": revin_runs}


@pytest.fixture(scope="module")
def result(records, table):
    r = records
    return ra.analyze(r["pilot"], r["training"], r["errors"], r["ab3_runs"], r["ab3_training"], r["ref_runs"], r["revin_runs"], table)


# ---------------------------------------------------------------- names and design agree with the pilot's script

def test_arm_names_match_llm_mps_repaired():
    spec = importlib.util.spec_from_file_location("llm_mps_repaired", ROOT / "scripts" / "ablations" / "llm_mps_repaired.py")
    rep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rep)
    r1 = {**rep.DEFAULT_FLAGS, "advantage": "centered", "skip_tied": True}
    r2 = {**r1, "kl": "forward"}
    r0 = {**rep.DEFAULT_FLAGS, "revin_on_deploy": True}
    assert rep.method_name("ETTh1", 30, r1) == R1 and rep.method_name("ETTh1", 30, r2) == R2
    assert rep.method_name("ETTh1", 30, r0, stem="grpo_league_ab3adapters_from") == R0
    assert [rep.run_name("ETTh1", 100 + p, r1) for p in range(10)] == ra.run_names(ra.ARMS["R1"])
    assert [rep.run_name("ETTh1", 100 + p, r2) for p in range(10)] == ra.run_names(ra.ARMS["R2"])
    assert all(rep.deployment_seeds(p, 3) == ra.expected_seeds(p) for p in range(10))
    assert ra.AB3_METHOD == "grpo_league_from_ETTh1_steps30_mps" and ra.ITEM == rep.DEFAULT_ITEM


def test_registered_constants():
    assert (ra.KL_THRESHOLD, ra.KL_WINDOW, ra.MIN_MOVED, ra.POLICIES, ra.SEARCHES, ra.STEPS, ra.BETA) == (0.002, 5, 8, 10, 3, 30, 0.04)
    assert ra.WORDING == "exploratory; motivates a registered A31 arm"


# ---------------------------------------------------------------- outcomes

def test_auc_over_searches_and_over_policies(result, records, table):
    for arm, method in (("R0", R0), ("R1", R1)):
        a = result["arms"][arm]
        values = common.by_seed(records["pilot"], method, table)
        assert a["searches"] == 30 and a["auc_searches"]["n"] == 30 and a["auc_searches"]["mean"] == pytest.approx(np.mean(list(values.values())))
        policy = [np.mean([values[p + 10 * k] for k in range(3)]) for p in range(10)]
        assert a["auc_policies"]["n"] == 10 and a["auc_policies"]["mean"] == pytest.approx(np.mean(policy))
        assert a["auc_policies"]["low"] == pytest.approx(common.mean_ci(policy)["low"])


def test_revin_share_is_addendum_4s(result, records):
    assert result["arms"]["R0"]["revin"]["share_off"] == 0.0             # by construction
    r1 = [r for r in records["pilot"] if r["method"] == R1]
    assert result["arms"]["R1"]["revin"]["share_off"] == pytest.approx(llm_tests.revin_off_share(r1))
    assert result["arms"]["R1"]["revin"]["per_policy"]["3"] == pytest.approx(llm_tests.revin_off_share([r for r in r1 if r["policy"] == 3]))
    assert result["references"]["ABL_P_ref_mps"]["revin"]["share_off"] == pytest.approx(llm_tests.revin_off_share(records["ref_runs"]))
    assert result["arms"]["R0"]["policies_above_untrained_share"] == 0


def test_diagnostics_reuse_llm_tests(result, records):
    r2 = [r for r in records["pilot"] if r["method"] == R2]
    assert result["arms"]["R2"]["diagnostics"] == llm_tests.diagnostics(r2)
    assert result["arms"]["R2"]["diagnostics"]["repeat_rate"] == pytest.approx(4 / 80)


def test_paired_differences(result, records, table):
    arm = common.by_seed(records["pilot"], R1, table)
    ab3 = common.by_seed(records["ab3_runs"], ra.AB3_METHOD, table)
    ref = common.by_seed(records["ref_runs"], ra.REF_METHOD, table)
    same = [arm[p] - ab3[p] for p in range(10)]
    pm = [np.mean([arm[p + 10 * k] for k in range(3)]) - ab3[p] for p in range(10)]
    vs = result["arms"]["R1"]["vs_ab3_steps30"]
    assert vs["same_deployment_seed"]["values"] == pytest.approx(same) and vs["policy_mean"]["values"] == pytest.approx(pm)
    assert vs["same_deployment_seed"]["worse"] + vs["same_deployment_seed"]["better"] <= 10
    pol = [np.mean([arm[p + 10 * k] - ref[p + 10 * k] for k in range(3)]) for p in range(10)]
    ur = result["arms"]["R1"]["vs_untrained_ref"]
    assert ur["policy"]["n"] == 10 and ur["policy"]["values"] == pytest.approx(pol)
    assert ur["search"]["n"] == 30 and ur["search"]["mean"] == pytest.approx(np.mean([arm[s] - ref[s] for s in range(30)]))
    rev = common.by_seed(records["revin_runs"], ra.REVIN_ON_METHOD, table)
    r0 = common.by_seed(records["pilot"], R0, table)
    assert result["arms"]["R0"]["vs_revin_on_random"]["search"]["values"] == pytest.approx([r0[s] - rev[s] for s in range(30)])
    assert "vs_revin_on_random" not in result["arms"]["R1"]
    assert result["references"]["RevIN-on random"]["revin"]["share_off"] == 0.0
    grouped = [np.mean([ref[p + 10 * k] for k in range(3)]) for p in range(10)]
    assert result["references"]["ABL_P_ref_mps"]["auc_grouped_by_policy_seeds"]["mean"] == pytest.approx(np.mean(grouped))


def test_no_test_and_no_p_value_anywhere(result):
    text = json.dumps(result, default=common._plain)
    assert '"p"' not in text and "p_holm" not in text and "reject" not in text
    assert result["wording"] == ra.WORDING and "no p value" in result["label"]


# ---------------------------------------------------------------- training, effective beta, manipulation check

def test_updates_skips_and_window(result):
    t = result["arms"]["R1"]["training"]
    p0 = t["per_policy"][0]
    assert (p0["updates"], p0["skipped_tied"], p0["no_budget_steps"]) == (27, 2, 1)
    assert p0["kl_window"] == pytest.approx(1e-4 * np.mean([24, 25, 27, 28, 30]))   # the last five updates, skips excluded
    assert p0["kl_last"] == pytest.approx(3e-3) and p0["moved"]
    assert t["updates"] == {"n": 10, "mean": pytest.approx(29.7), "min": 27.0, "max": 30.0}
    assert t["moved"] == 10 and t["manipulation_check"] == "passed"


def test_effective_beta_is_beta_over_mean_abs_advantage(result):
    t = result["arms"]["R1"]["training"]
    assert [p["effective_beta_median"] for p in t["per_policy"]] == pytest.approx([0.04 / (0.05 * (p + 1)) for p in range(10)])
    assert t["effective_beta_range"] == pytest.approx([0.04 / 0.5, 0.04 / 0.05])
    assert t["advantage_abs_mean_median"] == pytest.approx(np.median([0.05 * (p + 1) for p in range(10)]))
    step = result["arms"]["R2"]["per_step"]["7"]
    assert step["effective_beta_median"] == pytest.approx(2.0) and step["advantage_abs_mean_median"] == pytest.approx(0.02)


def test_manipulation_check_fails_when_fewer_than_8_move(result):
    t = result["arms"]["R2"]["training"]
    assert t["moved"] == 7 and t["manipulation_check"] == "failed"
    assert [p["moved"] for p in t["per_policy"]] == [False] * 3 + [True] * 7


def test_threshold_is_inclusive(monkeypatch):
    monkeypatch.setattr(ra, "KL_THRESHOLD", 0.25)   # exactly representable, so the mean of the window equals it
    at = ra.policy_training(repaired_record("x", 100, lambda s: 0.25, 0.1), True)
    below = ra.policy_training(repaired_record("x", 100, lambda s: 0.25 if s < 30 else 0.125, 0.1), True)
    assert at["kl_window"] == 0.25 and at["moved"] and not below["moved"]
    none = ra.policy_training(repaired_record("x", 100, lambda s: 1.0, 0.1, skipped=tuple(range(1, 31))), True)
    assert none["updates"] == 0 and none["kl_window"] is None and not none["moved"] and none["effective_beta_median"] is None


def test_ab3_reference_uses_its_first_30_steps_and_a_floor(result):
    t = result["references"]["AB3 steps30"]["training"]
    assert t["policies"] == 10 and t["updates"]["mean"] == 29 and t["no_budget_steps"]["mean"] == 1   # step 13 had no budget
    assert t["advantage_abs_mean_median"] is None and t["effective_beta_floor"] == pytest.approx(0.04 / math.sqrt(1.5))
    assert t["advantage_abs_mean_ceiling"] == pytest.approx(math.sqrt(1.5))
    assert t["kl_window_median"] == pytest.approx(0.01) and t["manipulation_check"] == "passed"
    steps = result["references"]["AB3 steps30"]["per_step"]
    assert set(steps) == {str(s) for s in range(1, 31)} and steps["13"]["logged"] == 0 and steps["1"]["kl_median"] == pytest.approx(0.01)


def test_ab3_ceiling_bounds_the_std_normalised_advantage():
    """The floor rests on mean |A| <= sqrt((8 + r) / 8) for llm_mps.py's advantage; check it on random groups."""
    rng = np.random.default_rng(0)
    for r in (0, 1, 4):
        for _ in range(500):
            everyone = rng.normal(size=8 + r) * rng.uniform(0.001, 2)
            own = everyone[:8]
            a = (own - everyone.mean()) / (everyone.std() + 1e-6)
            assert np.abs(a).mean() <= ra.ceiling({"rivals": r}) + 1e-9


# ---------------------------------------------------------------- completeness and main

def test_completeness_and_stopped_policies(records):
    status = ra.completeness(records["pilot"], records["training"], [])
    assert all(s["complete"] for s in status.values()) and status["R0"]["searches"] == 30
    fewer = [r for r in records["pilot"] if not (r["method"] == R1 and r["seed"] == 13)]
    assert ra.completeness(fewer, records["training"], [])["R1"]["missing"] == ["policy 3: search seed 13"]
    stopped_name = "grpo_league_ETTh1_seed103_centered_tied"
    no_p3 = [r for r in fewer if not (r["method"] == R1 and r.get("policy") == 3)]
    training = [r for r in records["training"] if r["job"]["run_name"] != stopped_name]
    errors = [{"phase": "train", "error": "RuntimeError('sampled and scored log-probabilities differ by 0.06')", "run_names": [stopped_name]}]
    status = ra.completeness(no_p3, training, errors)
    assert status["R1"]["complete"] and status["R1"]["stopped"] == [stopped_name]
    other = [{"phase": "train", "error": "RuntimeError('MPS out of memory')", "run_names": [stopped_name]}]
    assert ra.completeness(no_p3, training, other)["R1"]["missing"] == ["policy 3: training", "policy 3: search seed 3",
                                                                       "policy 3: search seed 13", "policy 3: search seed 23"]


def _write_inputs(tmp_path, records, pilot):
    paths = {"PILOT": tmp_path / "mps" / "ABL_G_repair_mps" / "ILI_T24", "AB3": tmp_path / "mps" / "ABL_G_steps_mps" / "ILI_T24",
             "REF": tmp_path / "mps" / "ABL_P_ref_mps" / "ILI_T24", "REVIN_ON_RUNS": tmp_path / "revin-on-random" / "ILI_T24.jsonl",
             "RESULT": tmp_path / "LLM-repair.json"}
    for method in (R0, R1, R2):
        common.write_runs(paths["PILOT"] / f"{method}_runs.jsonl", [r for r in pilot if r["method"] == method])
    common.write_runs(paths["PILOT"] / "training.jsonl", records["training"])
    common.write_runs(paths["AB3"] / "grpo_league_from_ETTh1_steps30_mps_runs.jsonl", records["ab3_runs"])
    common.write_runs(paths["AB3"] / "training.jsonl", records["ab3_training"])
    common.write_runs(paths["REF"] / "qwen_prompted_mps_runs.jsonl", records["ref_runs"])
    common.write_runs(paths["REVIN_ON_RUNS"], records["revin_runs"])
    return paths


def _patch_main(monkeypatch, tmp_path, table, paths, seen):
    for name, path in paths.items():
        monkeypatch.setattr(ra, name, path)
    monkeypatch.setattr(ra, "ROOT", tmp_path)
    monkeypatch.setattr(ra, "code_hash", lambda: "0123abcd")
    monkeypatch.setattr(ra, "load_table", lambda dataset: (table, Space(table.ids)))
    monkeypatch.setattr(ra, "provenance", lambda script, inputs: seen.setdefault("p", {"script": "scripts/ablations/repair_analysis.py",
                                                                                       "git_hash": "a" * 40, "script_sha256": "b" * 64, "inputs": list(inputs)}))


def test_main_computes_nothing_while_the_pilot_is_incomplete(monkeypatch, tmp_path, records, table):
    partial = [r for r in records["pilot"] if r["method"] != R2]
    paths = _write_inputs(tmp_path, records, partial)
    _patch_main(monkeypatch, tmp_path, table, paths, {})
    monkeypatch.setattr(ra, "analyze", lambda *a, **k: pytest.fail("analyze ran on an incomplete pilot"))
    with pytest.raises(SystemExit, match="not complete .*R2"):
        ra.main()
    assert not paths["RESULT"].exists()


def test_main_writes_the_result_when_complete(monkeypatch, tmp_path, records, table):
    paths = _write_inputs(tmp_path, records, records["pilot"])
    seen: dict = {}
    _patch_main(monkeypatch, tmp_path, table, paths, seen)
    assert ra.main() == 0
    out = json.loads(paths["RESULT"].read_text())
    assert set(out["arms"]) == {"R0", "R1", "R2"} and out["arms"]["R0"]["revin"]["share_off"] == 0.0
    assert "results/ledger.jsonl" in seen["p"]["inputs"] and any("ABL_G_repair_mps" in p for p in seen["p"]["inputs"])
    assert any(p.endswith("revin-on-random/ILI_T24.jsonl") for p in seen["p"]["inputs"])


def test_main_refuses_a_dirty_tree(monkeypatch):
    monkeypatch.setattr(ra, "code_hash", lambda: "0123abcd-dirty")
    with pytest.raises(SystemExit, match="uncommitted"):
        ra.main()


# ---------------------------------------------------------------- the report section

def _report():
    spec = importlib.util.spec_from_file_location("ablations_report", ROOT / "scripts" / "ablations" / "report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_section_says_running_when_not_computed(monkeypatch):
    report = _report()
    monkeypatch.setattr(report, "load", lambda name: None)
    text = "\n".join(report.repair_section())
    assert text.startswith("### Repaired GRPO on the Mac") and "is running or its analysis has not been computed" in text
    assert "Nothing from it is shown" in text and "|" not in text


def test_section_renders_the_result(monkeypatch, result):
    report = _report()
    d = json.loads(json.dumps({**result, "provenance": {"script": "scripts/ablations/repair_analysis.py", "git_hash": "a" * 40,
                                                         "script_sha256": "b" * 64}}, default=common._plain))
    monkeypatch.setattr(report, "load", lambda name: d if name == "LLM-repair" else None)
    text = "\n".join(report.repair_section())
    assert ra.WORDING in text and "oracle diagnostic" in text and "0 by construction" in text
    assert "| R0 |" in text and "| R1 |" in text and "| R2 |" in text and "| AB3 steps30 |" in text and "| RevIN-on random |" in text
    assert "R1: 10 of 10 policies moved" in text and "the check passes" in text
    assert "R2: 7 of 10 policies moved" in text and "the check fails" in text and "held near the base model" in text
    assert "at least 0.033" in text and "not logged" in text and "effective beta" in text
    assert "AUC over policies (t 95%; the unit)" in text and "RevIN-on random, same seeds, per policy" in text
    assert "a critic reviews these outputs first" in text and "the policy is the unit (n = 10)" in text
    assert "permutation p" not in text and "Holm" not in text and "p value" in text and "no p value" in text
    assert "Not a claim under CLAUDE.md rule 6" in text and "is not the learning check" in text
    assert_tables_are_rectangular(text)


def assert_tables_are_rectangular(text):
    """Every markdown table has the same number of unescaped pipes in each row (|A| is escaped in headers)."""
    import re

    blocks, current = [], []
    for line in text.splitlines():
        if line.startswith("|"):
            current.append(len(re.findall(r"(?<!\\)\|", line)))
        elif current:
            blocks.append(current)
            current = []
    blocks += [current] if current else []
    assert len(blocks) == 4 and all(len(set(b)) == 1 for b in blocks), blocks


def test_section_without_the_revin_on_reference(monkeypatch, records, table):
    r = records
    res = ra.analyze(r["pilot"], r["training"], r["errors"], r["ab3_runs"], r["ab3_training"], r["ref_runs"], [], table)
    assert res["references"]["RevIN-on random"] is None and res["arms"]["R0"]["vs_revin_on_random"] is None
    report = _report()
    d = json.loads(json.dumps({**res, "provenance": {"script": "s", "git_hash": "a" * 40, "script_sha256": "b" * 64}}, default=common._plain))
    monkeypatch.setattr(report, "load", lambda name: d if name == "LLM-repair" else None)
    text = "\n".join(report.repair_section())
    assert "RevIN-on reference not run" in text and "| RevIN-on random | random search over the RevIN-on configs (CPU; R0's reference) | 0 | not run |" in text


def test_report_wires_the_section_after_the_mac_section():
    source = (ROOT / "scripts/ablations/report.py").read_text()
    assert "llm() + repair_section() + learned()" in source


# ---------------------------------------------------------------- the reading block (AB3 addendum 7: critic's and verifier's review)

PILOT_TRAINING = "results/ablations/mps/ABL_G_repair_mps/ILI_T24/training.jsonl"


def _as_file(res, inputs=None):
    return json.loads(json.dumps({**res, "provenance": {"script": "scripts/ablations/repair_analysis.py", "git_hash": "a" * 40, "script_sha256": "b" * 64,
                                                          **({"inputs_sha256": inputs} if inputs is not None else {})}}, default=common._plain))


def _render(monkeypatch, d, root=None):
    report = _report()
    monkeypatch.setattr(report, "load", lambda name: d if name == "LLM-repair" else None)
    if root is not None:
        monkeypatch.setattr(report, "ROOT", root)
    return report, "\n".join(report.repair_section())


def _write_training(tmp_path, training):
    import hashlib

    path = tmp_path / PILOT_TRAINING
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in training))
    return {PILOT_TRAINING: hashlib.sha256(path.read_bytes()).hexdigest()}


@pytest.fixture(scope="module")
def result_no_ties(records, table):
    """The same records with no tied skip in any policy (R1's policy 0 makes its steps 26 and 29 updates instead)."""
    r = records
    training = [repaired_record(t["job"]["run_name"], t["job"]["seed"], lambda s: 1e-4 * s, 0.05, (), (5,) if t["job"]["seed"] == 100 else ())
                if t["job"]["run_name"].endswith("_centered_tied") else t for t in r["training"]]
    return ra.analyze(r["pilot"], training, r["errors"], r["ab3_runs"], r["ab3_training"], r["ref_runs"], r["revin_runs"], table)


def test_skip_never_acted_only_when_no_policy_skipped(monkeypatch, result, result_no_ties):
    never = "No tied group occurred (0 skips in every policy), so the skip never acted"
    _, text = _render(monkeypatch, _as_file(result))   # R1's policy 0 skips two tied steps
    assert never not in text and "nothing here tests DAPO's dynamic sampling" not in text
    assert "Tied groups occurred: 1 of 20 trained policies skipped 2 steps in all (R1 2, R2 0), so the skip acted on those steps only." in text
    assert "| R1 | centered advantage, no update on tied groups, 30 steps |" in text           # R1 skipped: its definition is unchanged
    assert "| R2 | R1 with the exact forward KL, 30 steps; no tied group occurred |" in text   # R2 never did
    _, text = _render(monkeypatch, _as_file(result_no_ties))
    assert (never + ": R1 is in effect the centered advantage alone (with its effective KL weight), and nothing here tests DAPO's dynamic sampling.") in text
    assert "| R1 | centered advantage, no update on tied groups (none occurred), 30 steps |" in text and "Tied groups occurred" not in text
    assert "| R0 | AB3's 30-step adapters, RevIN-on decoding trie, no training (oracle diagnostic) |" in text   # untrained: untouched
    assert_tables_are_rectangular(text)


def test_r0_is_read_three_ways_and_r1_r2_name_the_matched_pairing(monkeypatch, result):
    report, text = _render(monkeypatch, _as_file(result))
    r0 = result["arms"]["R0"]
    assert "R0, read three ways (per policy, n = 10). Against AB3, whose policies these are: " + report.ci_signed(r0["vs_ab3_steps30"]["same_deployment_seed"]) in text
    assert report.ci_signed(r0["vs_ab3_steps30"]["policy_mean"]) + " on the policy-mean pairing, which compares 3 searches with 1" in text
    assert "Against the untrained model on the same seeds: " + report.ci_signed(r0["vs_untrained_ref"]["policy"]) in text
    assert "includes what the RevIN-on restriction buys" in text and "no untrained run restricted to RevIN-on exists" in text
    assert "Against RevIN-on random search, its matched reference: " + report.ci_signed(r0["vs_revin_on_random"]["policy"]) + "." in text
    for name in ("R1", "R2"):
        a = result["arms"][name]
        assert (f"Against AB3: {report.ci_signed(a['vs_ab3_steps30']['same_deployment_seed'])} on the per-policy seed-p pairing (same training seed, deployment seed p), "
                "the matched one, since AB3 has one search per policy; " + report.ci_signed(a["vs_ab3_steps30"]["policy_mean"])) in text
        assert f"Its gap to the untrained model on the same seeds is {report.ci_signed(a['vs_untrained_ref']['policy'])} per policy." in text
    assert "matches the untrained model" not in text and "significant" not in text


def test_effective_weight_is_an_upper_bound_with_its_per_step_range(monkeypatch, result):
    report, text = _render(monkeypatch, _as_file(result))
    floor = result["references"]["AB3 steps30"]["training"]["effective_beta_floor"]
    eff = result["arms"]["R1"]["training"]["effective_beta_median"]
    steps = [v["effective_beta_median"] for v in result["arms"]["R1"]["per_step"].values() if v["effective_beta_median"] is not None and v["updates"] >= 5]
    assert f"a median effective beta of {eff:.3f}, up to {eff / floor:.0f} times AB3's, whose effective weight is known only to be at least {floor:.3f}" in text
    assert f"per step its median over policies runs from {min(steps):.3f} to {max(steps):.3f}, over the steps resting on at least 5 policies" in text
    assert "against AB3's floor" not in text


def test_per_step_medians_name_their_policies_and_thin_rows_are_not_read(monkeypatch, result):
    d = _as_file(result)
    _, text = _render(monkeypatch, d)
    assert "| step | policies behind the medians (AB3, R1, R2) |" in text
    assert "| 5 | 10, 9, 10 |" in text    # R1's policy 0 had no budget at step 5
    assert "Every median shown rests on at least 5 policies." in text and "not to be read" not in text
    d["arms"]["R2"]["per_step"]["15"].update(updates=3, logged=3, effective_beta_median=99.0)
    report, text = _render(monkeypatch, d)
    assert "| 15 | 10, 10, 3 |" in text
    assert "A median resting on fewer than 5 policies is not to be read: step 15 (R2 3)." in text
    assert "99.000" in text.split("A median resting")[0]           # shown in the table ...
    assert "to 99.000" not in text and "from 99.000" not in text    # ... but not in the per-step range of the reading
    assert report.step_range(d["arms"]["R2"]["per_step"], "effective_beta_median")[1] < 99.0
    assert_tables_are_rectangular(text)


def test_moved_is_not_learned(monkeypatch, result):
    d = _as_file(result)
    _, text = _render(monkeypatch, d)
    # synthetic reward 1 + step / 100: every arm's policies change by +0.25 from their first 5 steps to their last 5
    assert "Moved is not learned. The ETTh1 reward's change from the first 5 to the last 5 steps" in text
    assert "is about the same in all three trained arms (AB3 +0.250, R1 +0.250, R2 +0.250), the drift AB-L's calibration shows for a model that does not learn" in text
    ab3 = result["references"]["AB3 steps30"]["training"]["kl_window_range"][0]
    lows = {n: min(p["kl_window"] for p in result["arms"][n]["training"]["per_policy"]) for n in ("R1", "R2")}
    below = {n: sum(p["kl_window"] < ab3 for p in result["arms"][n]["training"]["per_policy"]) for n in ("R1", "R2")}
    assert (f"and {below['R1']} of 10 R1 policies and {below['R2']} of 10 R2 policies have a mean KL over their last 5 updates below AB3's smallest "
            f"({ab3:.4f}; R1's smallest {lows['R1']:.4f}, R2's smallest {lows['R2']:.4f})") in text
    assert "not that it learned ETTh1" in text
    for p in d["arms"]["R2"]["training"]["per_policy"]:
        p["reward_mean_last5"] = p["reward_mean_first5"] + 1.0
    _, text = _render(monkeypatch, d)
    assert "about the same" not in text and "differs across the trained arms (AB3 +0.250, R1 +0.250, R2 +1.000)" in text


def test_kl_type_and_descriptive_intervals(monkeypatch, result, records, table):
    _, text = _render(monkeypatch, _as_file(result))
    assert "The pilot has no R2-vs-R1 paired row, so it says nothing about the KL type, and the KL type was swapped under the inflated weight" in text
    assert "(14 unadjusted descriptive intervals;" in text and "Intervals that exclude zero among the 14 in the paired table are descriptive, not findings" in text
    assert "R2 against R1 changes the KL type" not in text
    r = records
    res = ra.analyze(r["pilot"], r["training"], r["errors"], r["ab3_runs"], r["ab3_training"], r["ref_runs"], [], table)
    _, text = _render(monkeypatch, _as_file(res))
    assert "(12 unadjusted descriptive intervals;" in text and "RevIN-on random search, its matched reference, was not run." in text


def test_advantage_by_definition_takes_each_policys_median():
    report = _report()

    def rec(seed, rows):
        return {"job": {"run_name": f"grpo_league_ETTh1_seed{seed}_centered_tied", "seed": seed, "beta": 0.04}, "log": rows}

    def row(step, adv, repeat):
        return {**update_row(step, 0.01, adv, repeat=repeat), "invalid_rate": 0.0}

    records = [rec(100, [row(1, 0.2, 0.25), row(2, 0.02, 0.0), row(3, 0.02, 0.0), row(31, 9.0, 0.0)]),     # step 31 is past the window
               rec(101, [row(1, 0.2, 0.25), row(2, 0.2, 0.125), row(3, 0.02, 0.0), skipped_row(4)]),
               {"job": {"run_name": "grpo_league_ETTh1_seed100_centered_tied_fkl", "seed": 100}, "log": [row(1, 5.0, 0.0)]}]   # R2: not R1's
    s = report.advantage_by_definition(records, "R1")
    assert s["policies"] == 2 and s["median"] == pytest.approx(0.11) and s["range"] == pytest.approx([0.02, 0.2])   # medians 0.02 and 0.2; the means would be 0.08 and 0.14
    assert s["wasted"]["updates"] == 3 and s["wasted"]["median"] == pytest.approx(0.2) and s["wasted"]["effective_beta_median"] == pytest.approx(0.2)
    assert s["clean"]["updates"] == 3 and s["clean"]["median"] == pytest.approx(0.02) and s["clean"]["effective_beta_median"] == pytest.approx(2.0)
    assert report.advantage_by_definition(records, "R2")["median"] == pytest.approx(5.0)


def test_mean_abs_advantage_both_definitions_and_the_split_by_waste(monkeypatch, tmp_path, records, result):
    import copy

    training = copy.deepcopy(records["training"])
    for t in training:        # bimodal by waste: a wasted group's |A| is ten times a clean one's
        for row in t["log"]:
            if row.get("loss") is not None:
                row.update(repeat_rate=0.0, advantage_abs_mean=0.02) if row["step"] % 2 == 0 else row.update(repeat_rate=0.25, advantage_abs_mean=0.2)
    inputs = _write_training(tmp_path, training)
    _, text = _render(monkeypatch, _as_file(result, inputs), tmp_path)
    assert r"| mean \|A\|, registered script: median of per-policy means | mean \|A\|, addendum 6's definition: median of per-policy medians (range over policies) |" in text
    registered = result["arms"]["R1"]["training"]["advantage_abs_mean_median"]
    assert f"| {registered:.4f} | 0.1100 (0.0200 to 0.1100) |" in text    # policy 0: 13 odd and 14 even updates (median 0.02); the others 15 and 15 (median 0.11)
    assert "Mean |A| is shown twice." in text and "a deviation of the registered code from the registered text found by the verifier (addendum 7)" in text
    assert "|A| is bimodal by waste (the pilot's training.jsonl): R1's updates whose group had a repeated or invalid proposal have median |A| 0.200" in text
    assert "about 10 times larger on an update without waste (0.20 against 2.00)" in text
    assert_tables_are_rectangular(text)
    # the raw file differs from the one LLM-repair.json names: neither addendum 6's value nor the split is shown
    _, text = _render(monkeypatch, _as_file(result, {PILOT_TRAINING: "0" * 64}), tmp_path)
    assert "raw records not available" in text and "needs the pilot's training.jsonl" in text and "bimodal by waste" not in text
    assert_tables_are_rectangular(text)
