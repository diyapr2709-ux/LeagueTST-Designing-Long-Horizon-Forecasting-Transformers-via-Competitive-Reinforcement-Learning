"""scripts/rl4_gates.py with stub policies of known effect on small V surrogates."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import rl4_gates as G  # noqa: E402

from leaguetst.rl4.baselines import RandomSearch  # noqa: E402
from leaguetst.rl4.interfaces import StepOutput  # noqa: E402
from leaguetst.rl4.core import V_SEEDS, surrogate_seed  # noqa: E402
from leaguetst.rl4.objective import MAIN_V4  # noqa: E402
from leaguetst.rl4.tables import Space, SurrogatePrior  # noqa: E402

SPACE = Space.product({"a": [0, 1, 2, 3], "b": [0, 1, 2, 3], "c": [0, 1, 2], "d": [0, 1]})
PRESET = replace(MAIN_V4, reward=replace(MAIN_V4.reward, pick_budgets=(3.0, 6.0)))
SEEDS = list(range(4))


@pytest.fixture(scope="module")
def tables():
    return G.v_tables(3, SPACE, SurrogatePrior(seeds=(1, 2), epochs=(10, 30)))


class Oracle:
    """Proposes the k best unseen configs by the table's truth; with ``uses_feedback`` only once the observed values
    rank the evaluated configs as the truth does (Spearman above 0.5), else k random ones: a stub of known effect."""

    name = "oracle"

    def __init__(self, tables, uses_feedback=False):
        self.tables, self.uses_feedback = {t.table_id: t for t in tables}, uses_feedback

    def step(self, obs, k, rng_seed):
        table = self.tables[obs.table_id]
        truth = lambda c: table.true_value(table.space.to_id(c))  # noqa: E731
        seen = {repr(sorted(c.items())) for c, _, _ in obs.history}
        options = [c for c in obs.configs if repr(sorted(c.items())) not in seen]
        trusting = True
        if self.uses_feedback:
            shown = [v for _, v, _ in obs.history]
            real = [truth(c) for c, _, _ in obs.history]
            trusting = len(shown) >= 3 and np.corrcoef(np.argsort(np.argsort(shown)),
                                                       np.argsort(np.argsort(real)))[0, 1] > 0.5
        if trusting:
            return StepOutput(sorted(options, key=truth)[:k])
        rng = np.random.default_rng(rng_seed)
        return StepOutput([options[int(i)] for i in rng.choice(len(options), size=min(k, len(options)), replace=False)])


def returns(policy, tables, feedback=False, lookups=None):
    return G.search_returns(policy, tables, SEEDS, PRESET, feedback=feedback, lookups=lookups)


def test_v_tables_use_the_registered_v_seeds(tables):
    assert [surrogate_seed(t) for t in tables] == list(V_SEEDS[:3])
    with pytest.raises(ValueError):
        G.v_tables(101, SPACE)


def test_g_rl_passes_a_policy_that_beats_its_start_and_uses_feedback(tables):
    good, start = Oracle(tables, uses_feedback=True), RandomSearch()
    passed = G.gate_rl(returns(good, tables), returns(good, tables, feedback=True), returns(start, tables), 400)
    assert passed["passed"] and passed["p0_minus_s0"]["interval"][0] > 0
    same = G.gate_rl(returns(start, tables), returns(start, tables, feedback=True), returns(start, tables), 400)
    assert not same["passed"] and same["real_minus_permuted"]["interval"] == [0.0, 0.0]


def test_g_id_and_g_fp_are_three_level_with_policy_i_paired_with_student_i(tables):
    arm = {i: returns(Oracle(tables), tables) for i in range(3)}
    sft = {i: returns(RandomSearch(), tables) for i in range(3)}
    base = returns(RandomSearch(), tables)
    result = G.gate_id(arm, sft, base, "grpo_v3", 400)
    assert result["passed"] and set(result["minus_sft"]["policy_means"]) == {0, 1, 2}
    flat = G.gate_id(sft, sft, base, "grpo_v3", 400)
    assert not flat["passed"]
    with pytest.raises(ValueError, match="paired"):
        G.gate_id(arm, {0: sft[0]}, base, "grpo_v3", 400)
    looked = []
    real = {i: returns(Oracle(tables, uses_feedback=True), tables, lookups=looked) for i in range(2)}
    perm = {i: returns(Oracle(tables, uses_feedback=True), tables, feedback=True) for i in range(2)}
    assert G.gate_fp(real, perm, "grpo_v3", 400)["passed"]
    blind = {0: returns(RandomSearch(), tables)}
    assert not G.gate_fp(blind, {0: returns(RandomSearch(), tables, feedback=True)}, "base_v3", 400)["passed"]
    div = G.gate_div(looked, "grpo_v3")
    assert div["gate"] == "G-DIV" and "passed" in div


def test_three_level_interval_reflects_policy_spread():
    tight = {i: {"t0": np.full(4, 0.1), "t1": np.full(4, 0.1)} for i in range(3)}
    spread = {0: {"t0": np.full(4, -0.3), "t1": np.full(4, -0.3)}, 1: tight[1], 2: {"t0": np.full(4, 0.5),
                                                                                     "t1": np.full(4, 0.5)}}
    low, high = G.three_level(tight, 200)
    assert low == pytest.approx(0.1) and high == pytest.approx(0.1)
    low, high = G.three_level(spread, 400)
    assert low < 0 < high


def test_one_base_model_serves_every_adapter_and_v_uses_its_registered_seeds(tmp_path):
    pytest.importorskip("peft")
    from leaguetst.rl4.llm import artifacts, models
    from leaguetst.rl4.llm.policy import attach_adapter

    assert G.V_SEARCH_SEEDS == (900, 901, 902, 903) and {"sft_v3", "base_v3"} <= set(G.GATE_ARMS)
    paths = {}
    for i in range(2):
        tok, base = models.tiny(seed=i)
        peft = attach_adapter(base, models.get("tiny"), "policy", r=4, alpha=8)
        paths[f"arm/{i}"] = artifacts.save_adapter(peft, "policy", tmp_path / f"a{i}")
    loaded = models.tiny()
    policies = G.load_policies("tiny", {**paths, "base": None}, backend="hf", device="cpu", reasoning=6, loaded=loaded)
    backends = {id(p.generator.backend.model) for p in policies.values()}
    assert len(backends) == 1 and policies["base"].adapter is None
    model = policies["arm/0"].generator.backend.model
    assert {"arm/0", "arm/1"} <= set(model.peft_config)


def test_gates_read_one_search_set_per_policy_and_take_only_finished_policies(tmp_path, tables):
    from leaguetst.rl4.llm import artifacts

    calls = []

    class Counting(RandomSearch):
        def __init__(self, name):
            super().__init__()
            self.label = name

        def step(self, obs, k, rng_seed):
            calls.append(self.label)
            return super().step(obs, k, rng_seed)

    policies = {"sft_v3/0": Counting("sft"), "base_v3/0": Counting("base")}
    keys = {"sft_v3/0": "a" * 64, "base_v3/0": "base:tiny"}
    first = G.search_store(policies, tables, SEEDS, tmp_path / "s", PRESET, keys)
    n = len(calls)
    second = G.search_store(policies, tables, SEEDS, tmp_path / "s", PRESET, keys)
    assert len(calls) == n and first["sft_v3/0"]["real"] == second["sft_v3/0"]["real"]
    assert set(first["base_v3/0"]) == {"real", "permuted", "lookups"}
    # another adapter (or other seeds) is another set, never the stored one
    G.search_store({"sft_v3/0": Counting("sft")}, tables, SEEDS, tmp_path / "s", PRESET, {"sft_v3/0": "b" * 64})
    assert len(calls) > n
    stored = sorted((tmp_path / "s").glob("sft_v3_0-*.json"))
    assert len(stored) == 2 and not list((tmp_path / "s").glob(".*.tmp"))
    # the first writer wins: a second job's set does not replace the stored one
    assert G.publish(tmp_path / "s" / "x.json", "first") == "first"
    assert G.publish(tmp_path / "s" / "x.json", "second") == "first"
    key = G.store_key("sft_v3/0", "a" * 64, tables, SEEDS, PRESET)
    mine = tmp_path / "s" / f"sft_v3_0-{key[:16]}.json"
    mine.write_text(json.dumps({**json.loads(mine.read_text()), "key": "0" * 64}))
    with pytest.raises(ValueError, match="another policy"):
        G.search_store({"sft_v3/0": Counting("sft")}, tables, SEEDS, tmp_path / "s", PRESET, keys)
    root = tmp_path / "attempt4"
    for i, state in enumerate(("done", "failed", "running")):
        folder = artifacts.policy_dir(root, "grpo_v3", i)
        for u in (10, 20):
            ck = folder / "checkpoints" / f"update_{u:04d}" / "adapter"
            ck.mkdir(parents=True)
            (ck / "adapter_config.json").write_text("{}")
            files, combined = artifacts.tree_digests(ck)
            (ck.parent / "checkpoint.json").write_text(json.dumps({"files": files, "adapter_sha256": combined}))
        if state == "done":
            (folder / "DONE.json").write_text("{}")
            (folder / "summary.json").write_text(json.dumps({"updates": 20}))
        if state == "failed":
            (folder / "FAILED.json").write_text("{}")
    paths, status = G.adapter_paths(root, "grpo_v3")
    assert status == {0: "gated", 1: "failed", 2: "not finished", 3: "missing", 4: "missing"}
    assert paths[0].parent.name == "update_0020"
    paths, status = G.adapter_paths(root, "grpo_v3", update=10)
    assert set(paths) == {0, 2} and status[1] == "failed"
    # a firewall breach in the policy's last link (after which DONE.json was still written) keeps it out of the gates
    (root / "firewall.log").write_text("attempt4-grpo_v3-p0\topen\t/x/data/rows.csv\tpid 1\tjob 2\n")
    paths, status = G.adapter_paths(root, "grpo_v3")
    assert status[0] == "firewall breach" and 0 not in paths
