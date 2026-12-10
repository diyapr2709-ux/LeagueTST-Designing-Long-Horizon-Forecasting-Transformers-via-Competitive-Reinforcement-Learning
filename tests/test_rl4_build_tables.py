"""scripts/rl4_build_tables.py and its libraries (A42.23 CG15 to CG19, the training bundle) on synthetic files only:
no real benchmark file, no network, no Claude call."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import re
import math
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from leaguetst.rl4 import guard as G
from leaguetst.rl4 import tables as T
from tests.rl4_fixtures import fixture_allowlist, heldout_like

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("rl4_build_tables", ROOT / "scripts" / "rl4_build_tables.py")
BT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BT)
LCB_NAMES = ["num_layers", "max_units", "batch_size", "learning_rate", "momentum", "weight_decay", "max_dropout"]
LCB_TASKS = ["adult", "higgs"]
TEST_CE = 9.25


def _xy(rng, n, dims, onehot=0):
    X = rng.random((n, dims))
    if onehot:
        X[:, :onehot] = (rng.random((n, onehot)) < 0.5).astype(float)
    y = 0.6 + 0.3 * X[:, -1] - 0.2 * (X[:, -2] - 0.5) ** 2 + 0.01 * rng.normal(size=n)
    return {"X": X.tolist(), "y": y.reshape(-1, 1).tolist()}


def write_external(root: Path) -> Path:
    """Synthetic files in each benchmark's layout, and an external MANIFEST naming them (HPO-B's entry by name)."""
    rng = np.random.default_rng(0)
    entries = {"HPO-B meta-dataset (v1/v2/v3)": [], "lcbench_lw": [], "PD1": []}
    hp = root / BT.HPOB_DIR
    hp.mkdir(parents=True)
    bodies = {"pool": {"5970": {"31": _xy(rng, 500, 5, 1), "3": _xy(rng, 450, 5)}, "4796": {"31": _xy(rng, 300, 2)},
                       "7607": {"9983": _xy(rng, 450, 5)}},
              "v": {"5970": {"6": _xy(rng, 500, 5)}},
              "test": {"5970": {"9983": _xy(rng, 400, 5)}, "4796": {"10101": _xy(rng, 300, 2)}}}
    for side, rel in BT.HPOB_FILES.items():
        (root / rel).write_text(json.dumps(bodies[side]))
        entries["HPO-B meta-dataset (v1/v2/v3)"].append(rel)
    lcb = root / BT.LCBENCH_FILE
    lcb.parent.mkdir(parents=True)
    body = {}
    for task in LCB_TASKS:
        configs = {}
        for c in range(300):
            cfg = {"num_layers": int(rng.integers(1, 5)), "max_units": int(rng.integers(64, 1024)),
                   "batch_size": int(rng.integers(16, 512)), "learning_rate": float(10 ** rng.uniform(-4, -1)),
                   "momentum": float(rng.uniform(0.1, 0.99)), "weight_decay": float(rng.uniform(1e-5, 0.1)),
                   "max_dropout": float(rng.uniform(0, 1))}
            q = 0.2 + abs(math.log10(cfg["learning_rate"]) + 2.5) * 0.3 + rng.normal(0, 0.02)
            val = [q + 1.0 / (e + 1) for e in range(52)]
            configs[str(c)] = {"config": cfg, "log": {"epoch": list(range(52)), "Train/val_cross_entropy": val,
                                                      "Train/train_cross_entropy": [v - 0.1 for v in val],
                                                      "Train/test_cross_entropy": [TEST_CE] * 52},
                               "results": {"model_parameters": 1000 + c, "test_cross_entropy": TEST_CE}}
        body[task] = configs
    lcb.write_text(json.dumps(body))
    entries["lcbench_lw"].append(BT.LCBENCH_FILE)
    for rel in BT.PD1_FILES:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt") as f:
            for task in (("cifar10", "wide_resnet", 256), ("mnist", "simple_cnn", 2048)):
                for i in range(110):
                    lr = float(10 ** rng.uniform(-5, 1))
                    best = 0.1 + 0.05 * abs(math.log10(lr) + 2) + 0.01 * rng.random()
                    f.write(json.dumps({"dataset": task[0], "model": task[1], "hps.batch_size": task[2],
                                        "trial_dir": f"{rel}/{task[0]}/{i}", "hps.lr_hparams.initial_value": lr,
                                        "hps.opt_hparams.momentum": float(rng.uniform(0, 1)),
                                        "hps.lr_hparams.power": float(rng.uniform(0.1, 2)),
                                        "hps.lr_hparams.decay_steps_factor": float(rng.uniform(0.01, 0.99)),
                                        "best_valid/error_rate": best, "valid/error_rate": [best + 0.2, best],
                                        "test/error_rate": [0.5]}) + "\n")
        entries["PD1"].append(rel)
    manifest = {"lookup_benchmarks": [{"name": name, "folder": "raw/lookup/x",
                                       "files": {rel: {"sha256": BT.sha256_file(root / rel)} for rel in rels}}
                                      for name, rels in entries.items()]}
    (root / "MANIFEST.json").write_text(json.dumps(manifest))
    return root


@pytest.fixture(autouse=True)
def committed_fingerprints(monkeypatch):
    """A synthetic stand-in for the committed fingerprints (the full guard still runs through HeldOutGuard.default)."""
    monkeypatch.setattr(G, "load_fingerprints", lambda *a, **k: [G.build_fingerprint("ETTh1_T336", heldout_like())])


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    base = tmp_path_factory.mktemp("rl4build")
    ext = write_external(base / "external")
    out = base / "out"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(G, "load_fingerprints", lambda *a, **k: [G.build_fingerprint("ETTh1_T336", heldout_like())])
        body = BT.main(["tier-a", "--external", str(ext), "--out", str(out), "--lcbench-tasks", *LCB_TASKS,
                        "--lcbench-names", *LCB_NAMES])
    return ext, out, {r["id"]: r for r in body["tables"]}


# CG15: Tier A converters.

def test_hpob_converter_follows_the_split_files():
    lists = {"pool": {"5970": ["31", "3"], "7607": ["9983"]}, "v": {"5970": ["6"]}, "test": {"5970": ["9983"]}}
    assert BT.hpob_refusal("5970", "31", "pool", lists) is None
    assert "not listed" in BT.hpob_refusal("5970", "77", "pool", lists)
    assert "not listed" in BT.hpob_refusal("5970", "31", "v", lists)
    assert "meta-test pair" in BT.hpob_refusal("5970", "9983", "pool", {**lists, "pool": {"5970": ["9983"]}})
    assert BT.hpob_refusal("7607", "9983", "pool", lists) is None
    assert "another search space" in BT.hpob_refusal("7607", "9983", "pool", lists, rule="tasks")
    assert "RQ1-T" in BT.hpob_refusal("5970", "9983", "test", lists)
    rng = np.random.default_rng(1)
    xy = _xy(rng, 400, 4)
    table = BT.hpob_table("5970", "31", xy["X"], xy["y"], "pool", lists, {"path": "hpob.json", "sha256": "a" * 64})
    assert table.provenance.metric_split == "unstated" and table.params["pool_source"] == "hpob"
    assert sum(len(table.obs[c]) for c in table.space.ids) == 400 and len(table.space) >= 100
    assert all(len(table.space.domains[f]) <= 4 for f in table.space.fields)
    with pytest.raises(G.HeldOutTableError, match="not listed"):
        BT.hpob_table("5970", "77", xy["X"], xy["y"], "pool", lists, {"path": "hpob.json", "sha256": "a" * 64})
    hpob = G.ProvenanceAllowlist(sources=frozenset({"a" * 64}), unstated_sources=frozenset({"a" * 64}))
    assert G.BundleGuard(hpob, [table.content_digest()]).reason(table) is None
    assert "unstated" in G.BundleGuard(G.ProvenanceAllowlist(sources=frozenset({"a" * 64})),
                                       [table.content_digest()]).reason(table)


def test_hpob_split_lists_come_from_the_files_keys_only(tmp_path):
    path = tmp_path / "meta.json"
    path.write_text(json.dumps({"5970": {"31": {"X": [[0.1]], "y": [[0.5]]}, "3": {"X": [[0.2]], "y": [[0.4]]}},
                                "4796": {"10101": {"X": [[0.3]], "y": [[0.1]]}}}))
    assert BT.object_keys(path) == {"4796": ["10101"], "5970": ["3", "31"]}


def test_tier_a_stage_keeps_refuses_and_drops_by_a42_5(built):
    ext, out, rows = built
    for kept in ("hpob-5970-31", "hpob-5970-3", "hpob-7607-9983", "hpob-5970-6"):
        assert rows[kept]["status"] == "kept", rows[kept]
    assert rows["hpob-5970-6"]["side"] == "v" and rows["hpob-5970-31"]["side"] == "pool"
    assert rows["hpob-4796-31"]["status"] == "dropped" and "under 100" in rows["hpob-4796-31"]["reason"]
    assert not any("10101" in i for i in rows) and not any(r.get("side") == "test" for r in rows.values())
    for family in BT.REFUSED_FAMILIES:
        assert rows[f"{family}:*"]["status"] == "refused" and rows[f"{family}:*"]["opened"] is False
    for task in LCB_TASKS:
        row = rows[f"lcb-{task}"]
        assert row["status"] == "kept" and row["has_curves"] and row["metric_split"] == "validation"
        table = BT.load_table(out / row["file"])
        assert table.content_digest() == row["content_digest"] and table.full_run_epochs == BT.LCBENCH_EPOCHS
        draws = [o for c in table.space.ids for o in table.obs[c].values()]
        assert len(draws) == 300 and all(len(o.val_curve) == 50 and o.best == o.val_curve[-1] for o in draws)
        assert TEST_CE not in {round(v, 6) for o in draws for v in (*o.val_curve, o.best)}
    pd1 = [r for r in rows.values() if r["family"] == "pd1"]
    assert len(pd1) == 2 and all(r["status"] == "kept" and r["has_curves"] for r in pd1)
    guard = BT.full_guard(ext / "MANIFEST.json")
    for row in rows.values():
        if row["status"] == "kept":
            table = BT.load_table(out / row["file"])
            assert hashlib.sha256((out / row["file"]).read_bytes()).hexdigest() == row["file_sha256"]
            assert guard.reason(table) is None and len(table.space) >= BT.MIN_CELLS


def test_lcbench_waits_for_a41_s_items(tmp_path, monkeypatch):
    ext = write_external(tmp_path / "ext")
    (ext / BT.LCBENCH_FILE).write_text("TRIPWIRE: never parsed while A41's items are not committed")
    monkeypatch.setattr(BT, "lcbench_gate", lambda: {"passed": False})
    body = BT.main(["tier-a", "--external", str(ext), "--out", str(tmp_path / "out"), "--families", "lcbench"])
    assert [r["status"] for r in body["tables"]] == ["deferred"]


def test_the_a41_gate_reads_the_committed_items():
    gate = BT.lcbench_gate()
    assert gate["items"] == list(BT.A41_ITEMS) and gate["passed"] is (not gate["missing"] and not gate["changed"])
    assert gate["missing"] == []


# CG16: pool weighting by source.

def test_pool_draws_pick_a_source_uniformly_then_a_table_within_it():
    from leaguetst.rl4.core import TableSampler

    def tagged(seed, source):
        table = T.surrogate_table(T.Space.product({"a": [0, 1, 2], "b": [0, 1]}), seed, f"{source}-{seed}")
        table.params["pool_source"] = source
        return table

    pool = ([tagged(i, "hpob") for i in range(8)] + [tagged(10 + i, "lcbench") for i in range(2)]
            + [tagged(20, "pd1")] + [tagged(30 + i, "tier_c") for i in range(3)])
    sampler = TableSampler([pool[0].space], pool=pool, mixture={"pool": 1.0}, antithetic=False)
    drawn = sampler(4000, 0, np.random.default_rng(5))
    shares = {s: sum(t.params["pool_source"] == s for t in drawn) / len(drawn) for s in ("hpob", "lcbench", "pd1", "tier_c")}
    assert all(abs(v - 0.25) < 0.03 for v in shares.values()), shares
    hpob = [t.table_id for t in drawn if t.params["pool_source"] == "hpob"]
    assert all(abs(hpob.count(f"hpob-{i}") / len(hpob) - 1 / 8) < 0.04 for i in range(8))


# CG17: Tier C.

def _xt_rows(task, rng, n=BT.TIER_C_CONFIGS, item="XT"):
    space = T.patchtst_space()
    s296 = [c for c in space.ids if space.choices[c]["n_heads"] == 4 and space.choices[c]["dropout"] in (0.0, 0.2)]
    rows = []
    for cid in s296[:n]:
        v = float(0.3 + rng.random())
        rows.append({"item": item, "seed": BT.TIER_C_SEED, "dataset": task, "config_id": cid,
                     "model_config": dict(space.choices[cid]), "val_curve": [v + 0.1, v], "train_curve": [v + 0.2, v],
                     "best_val_mse": v, "epochs_run": 2})
    return rows


def _split():
    return json.loads((ROOT / "configs" / "external_tasks.json").read_text())["split"]


def test_tier_c_is_checked_by_the_split_digest_side_and_r8():
    split = _split()
    groups = split["groups"]
    train_task, held_task = groups[split["train"][0]][0], groups[split["held_out"][0]][0]
    rng = np.random.default_rng(3)
    manifest = {"content_check": {"threshold": 0.98, "worst": {"r": 0.61}}}
    table = BT.tier_c_table(train_task, _xt_rows(train_task, rng), manifest, split, "/x/ledger.jsonl")
    assert len(table.space) == 296 and table.provenance.tier == "C" and table.params["pool_source"] == "tier_c"
    allow = G.ProvenanceAllowlist(sources=frozenset({table.provenance.source_sha256}))
    assert G.BundleGuard(allow, [table.content_digest()]).reason(table) is None
    with pytest.raises(G.HeldOutTableError, match="held_out side"):
        BT.tier_c_table(held_task, _xt_rows(held_task, rng), manifest, split, "/x/ledger.jsonl")
    with pytest.raises(G.HeldOutTableError, match="ablation side"):
        BT.tier_c_table(split["ablation"][0], _xt_rows(split["ablation"][0], rng), manifest, split, "/x/ledger.jsonl")
    with pytest.raises(G.HeldOutTableError, match="digest"):
        BT.tier_c_table(train_task, _xt_rows(train_task, rng), manifest, {**split, "seed": 1}, "/x/ledger.jsonl")
    with pytest.raises(G.HeldOutTableError, match="not s296"):
        BT.tier_c_table(train_task, _xt_rows(train_task, rng, n=200), manifest, split, "/x/ledger.jsonl")
    with pytest.raises(G.HeldOutTableError, match="below 0.98"):
        BT.tier_c_table(train_task, _xt_rows(train_task, rng), {"content_check": {"worst": {"r": 0.985}}}, split,
                        "/x/ledger.jsonl")
    from leaguetst.external.rq3x_guard import RQ3XFirewall

    with pytest.raises(RQ3XFirewall):
        BT.tier_c_table(train_task, _xt_rows(train_task, rng) + _xt_rows(train_task, rng, 1, "RQ3X_S296"), manifest,
                        split, "/x/ledger.jsonl")
    with pytest.raises(RQ3XFirewall):
        BT.tier_c_table(train_task, _xt_rows(train_task, rng), manifest, split, str(ROOT / "results" / "rq3x" / "x.jsonl"))


def test_the_builder_and_its_libraries_never_load_the_later_module():
    code = ("import sys, importlib.util; sys.path.insert(0, '.');"
            "spec = importlib.util.spec_from_file_location('bt', 'scripts/rl4_build_tables.py');"
            "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m);"
            "import leaguetst.rl4.teachers, leaguetst.rl4.freeze, leaguetst.rl4.tablefile, leaguetst.rl4.core;"
            "assert 'leaguetst.external.later' not in sys.modules, 'later loaded'")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]


# CG18: the teacher runner.

def _teacher_core(pool=()):
    from leaguetst.rl4 import objective
    from leaguetst.rl4.core import Core, TableSampler

    space = T.Space.product({"a": [0, 1, 2, 3], "b": [0, 1, 2], "c": ["x", "y"]})
    return Core(TableSampler([space], pool=list(pool)), [], G.BundleGuard(fixture_allowlist()), objective.MAIN_V4,
                anonymise_share=0.5, seed=0)


def test_teacher_runner_runs_four_tpe_searches_at_k8_and_keeps_the_best_two(tmp_path, capsys):
    from leaguetst.rl4 import teachers as TE

    core = _teacher_core()
    tables = TE.teacher_tables(core, n=3)
    assert [t.table_id for t in tables] == [t.table_id for t in TE.teacher_tables(_teacher_core(), n=3)]
    body = TE.run_teachers(core, tmp_path / "t", tables=tables)
    assert capsys.readouterr().out == ""
    assert body["episodes"] == 12 and body["selected_episodes"] == 6 and body["k"] == 8 and body["budget"] == 50
    assert body["sampler_seed"] == 20261208 and body["search_seeds"] == [0, 1, 2, 3]
    records = [json.loads(x) for x in (tmp_path / "t" / "episodes.jsonl").read_text().splitlines()]
    from leaguetst.rl4.llm import sft

    sys.path.insert(0, str(ROOT / "scripts" / "rl4_launch"))
    try:
        import train
    finally:
        sys.path.remove(str(ROOT / "scripts" / "rl4_launch"))
    every = sft.load_rows(tmp_path / "t" / "teacher_rows.jsonl")
    rows = sft.select_episodes(every, train.SFT_REGISTERED["keep_fraction"])
    # F3: the SFT selects once, the best 2 of each table's 4, and R counts exactly what it trains on
    assert len(rows) == body["R"] and all(r["k"] == 8 for r in rows)
    per_table = {}
    for r in rows:
        per_table.setdefault(r["table_id"], set()).add(r["episode_id"])
    assert len(per_table) == 3 and all(len(e) == 2 for e in per_table.values())
    assert {r["episode_id"] for r in rows} == {r["episode_id"] for r in records if r["selected"]}
    assert not (tmp_path / "t" / "sft_rows.jsonl").exists()
    for i in range(3):
        mine = sorted((r for r in records if r["table_index"] == i), key=lambda r: (-r["terminal_return"], r["episode_id"]))
        assert [r["selected"] for r in mine] == [True, True, False, False] and {r["teacher"] for r in mine} == {"tpe"}
        assert sorted(r["search_seed"] for r in mine) == [0, 1, 2, 3]
    assert all(r["rows"][0]["observation"]["fields"] for r in records)
    with pytest.raises(ValueError, match="k = 8"):
        TE.run_teachers(core, tmp_path / "u", tables=tables, k=4)
    with pytest.raises(SystemExit, match="A42's commit"):
        BT.main(["teachers", "--out", str(tmp_path / "x")])


class _Recorder:
    """A ClaudePolicy that keeps the observation of its current step for the fake SDK."""

    def __init__(self, policy):
        self.policy, self.obs = policy, None
        original = policy.step

        def step(obs, k, rng_seed):
            self.obs = obs
            return original(obs, k, rng_seed)

        policy.step = step


def _fake_claude(tmp_path, stop_reason="end_turn"):
    from leaguetst.rl4.claude import budget
    from leaguetst.rl4.claude.client import ClaudeClient
    from leaguetst.rl4.claude.teacher import ClaudePolicy
    from leaguetst.rl4.llm.prompt import config_key, encode_answer

    holder = {}

    class SDK:
        messages = None

        def __init__(self):
            self.messages = self
            self.calls = 0

        def __call__(self, key):
            return self

        def create(self, **body):
            self.calls += 1
            obs = holder["rec"].obs
            names = list(obs.fields)
            seen = {config_key(c, names) for c, _, _ in obs.history}
            fresh = [c for c in obs.configs if config_key(c, names) not in seen][:8]
            return types.SimpleNamespace(
                content=[types.SimpleNamespace(type="text", text=encode_answer(fresh, obs.fields))],
                stop_reason=stop_reason, model=body["model"], _request_id=f"r{self.calls}",
                usage=types.SimpleNamespace(input_tokens=900, cache_creation_input_tokens=0, cache_read_input_tokens=0,
                                            output_tokens=150))

    tmp_path.mkdir(parents=True, exist_ok=True)
    key = tmp_path / "anthropic.env"
    key.write_text("ANTHROPIC_API_KEY=sk-ant-test-0123456789abcdef\n")
    spec = budget.PHASES["teacher"]
    sdk = SDK()
    client = ClaudeClient(budget.SONNET, spec.effort, spec.max_tokens, key_file=key, sdk_factory=sdk)
    policy = ClaudePolicy(client, spec)
    holder["rec"] = _Recorder(policy)
    return policy, sdk


def test_claude_replaces_tpe_table_by_table_while_four_whole_searches_fit(tmp_path):
    from leaguetst.rl4 import teachers as TE
    from leaguetst.rl4.claude.budget import BudgetGuard

    core = _teacher_core()
    tables = TE.teacher_tables(core, n=3)
    policy, sdk = _fake_claude(tmp_path)
    probe = TE.ClaudeTeacher(policy, BudgetGuard(tmp_path / "probe.jsonl"), tmp_path / "tx")
    TE.anonymise(core, tables[0], 0)
    amount = probe.amount(core, tables[0], 8)
    # the cap buys table 0's four whole-search reservations and nothing more once table 0 has spent anything
    guard = BudgetGuard(tmp_path / "spend.jsonl", cap=4 * amount + 1e-7)
    claude = TE.ClaudeTeacher(policy, guard, tmp_path / "tx")
    body = TE.run_teachers(core, tmp_path / "t", tables=tables, claude=claude)
    records = [json.loads(x) for x in (tmp_path / "t" / "episodes.jsonl").read_text().splitlines()]
    teachers = [{r["teacher"] for r in records if r["table_index"] == i} for i in range(3)]
    assert teachers == [{policy.client.model}, {"tpe"}, {"tpe"}]
    assert body["claude"]["tables_replaced"] == 1 and "table 1" in body["claude"]["stopped"]
    assert all(r["transcript_sha256"] for r in records if r["table_index"] == 0)
    assert 0 < guard.committed() <= 4 * amount
    assert records[0]["rows"][0]["observation"]["anonymised"] is True
    refusing, _ = _fake_claude(tmp_path / "r", stop_reason="refusal")
    claude = TE.ClaudeTeacher(refusing, BudgetGuard(tmp_path / "r" / "spend.jsonl"), tmp_path / "r" / "tx")
    TE.run_teachers(_teacher_core(), tmp_path / "r" / "t", tables=TE.teacher_tables(_teacher_core(), n=1), claude=claude)
    records = [json.loads(x) for x in (tmp_path / "r" / "t" / "episodes.jsonl").read_text().splitlines()]
    assert {r["teacher"] for r in records} == {"tpe"} and claude.results and claude.results[0]["status"] == "failed"


# CG19: XT-derived outputs and the freeze record.

def test_xt_derived_outputs_are_written_unseen_and_the_freeze_record_holds_hashes_only(tmp_path, capsys):
    from leaguetst.rl4 import freeze as F

    secret = ["p16s16l1h4d16f2r2n0i", "p24s12l2h4d64f4r0n1i"]
    files = {name: tmp_path / f"{name}.json" for name in F.XT_DERIVED}
    digests = {name: F.write_hidden(path, {"configs": secret, "returns": [0.123456, 0.654321]})
               for name, path in files.items()}
    assert capsys.readouterr().out == ""
    record = F.write_freeze_record(tmp_path / "freeze.json", {k: v for k, v in files.items()}, {"grpo_v3/p0": "b" * 64})
    text = (tmp_path / "freeze.json").read_text()
    assert record["xt_derived_sha256"] == digests and list(F.hashes_only(json.loads(text))) == []
    assert not any(s in text for s in secret) and "0.123456" not in text
    with pytest.raises(ValueError, match="hashes only"):
        F.write_freeze_record(tmp_path / "f2.json", {k: digests[k] for k in F.XT_DERIVED}, {"p": "not a digest"})
    with pytest.raises(ValueError, match="hashes only"):
        F.write_freeze_record(tmp_path / "f3.json", {**{k: digests[k] for k in F.XT_DERIVED},
                                                     "tpe_warm": json.dumps(secret)}, {})
    with pytest.raises(ValueError, match="missing"):
        F.write_freeze_record(tmp_path / "f4.json", {"tpe_warm": digests["tpe_warm"]}, {})


# The training bundle.

def test_the_bundle_chains_the_tables_teachers_record_and_manifest(built, tmp_path):
    from leaguetst.rl4 import teachers as TE
    from leaguetst.rl4.core import make_core
    from leaguetst.rl4.tablefile import bundle_pool, bundle_v

    ext, out, rows = built
    teachers = tmp_path / "teachers"
    TE.run_teachers(_teacher_core(), teachers, tables=TE.teacher_tables(_teacher_core(), n=1))
    bundle, manifest = tmp_path / "bundle", tmp_path / "training_bundle_manifest.json"
    body = BT.build_bundle(out, bundle, ext, manifest, teachers)
    kept = [r for r in rows.values() if r["status"] == "kept"]
    assert body["pool"] == sum(r["side"] == "pool" for r in kept) and body["v"] == sum(r["side"] == "v" for r in kept)
    assert body["recorded"] == len(kept)
    files = json.loads(manifest.read_text())["files"]
    assert {"guard_record.json", "pool.json", "v.json", "tier_b.json", "teacher_rows.jsonl", G.EXTERNAL_MANIFEST,
            G.TIER_C_SOURCES} <= set(files)
    pool, (v, _) = bundle_pool(bundle, manifest), bundle_v(bundle, manifest)
    assert {t.params["pool_source"] for t in pool} == {"hpob", "lcbench", "pd1"} and len(v) == 1
    core = make_core("MAIN_V4", validation=1, space={"a": [0, 1, 2], "b": [0, 1]}, bundle=str(bundle),
                     bundle_manifest=str(manifest))
    assert core.guard.record_sha256 and len(core.sampler.pool) == len(pool)
    core.guard.check(pool)
    drawn = core.training_tables(60, 0, np.random.default_rng(1))
    roots = {t.provenance.root_digest or t.content_digest() for t in drawn if t.provenance.tier == "A"}
    assert roots and roots <= {t.content_digest() for t in pool}
    assert {t.params.get("pool_source") for t in drawn if t.provenance.tier == "A"} <= {"hpob", "lcbench", "pd1"}
    with pytest.raises(SystemExit, match="not empty"):
        BT.build_bundle(out, bundle, ext, tmp_path / "again.json")


def test_outputs_inside_the_repository_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="inside the repository"):
        BT.main(["tier-a", "--out", str(ROOT / "results" / "x")])


def test_a_sparse_tier_a_space_is_relabelled_only_on_the_fields_it_allows():
    """A Tier A space holds only the cells its records reached, so a block relabelling over every field may not
    exist; the sampler relabels the fields that allow it and draws the table as it is when none does."""
    from leaguetst.rl4.anonymize import relabel_fields
    from leaguetst.rl4.core import TableSampler

    full = T.Space.product({"a": [0, 1], "b": [0, 1, 2]})
    assert relabel_fields(full) == ("a", "b")
    holes = T.Space(("a", "b"), {f"{a}{b}": {"a": a, "b": b} for a in (0, 1) for b in (0, 1, 2) if (a, b) != (1, 2)})
    assert relabel_fields(holes) == ()
    rows = T.Space(("a", "b"), {f"{a}{b}": {"a": a, "b": b} for a in (0, 1) for b in (0, 1)})
    assert relabel_fields(rows) == ("a", "b")
    rng = np.random.default_rng(2)
    records = [{"a": a, "b": b, "v": float(rng.random())} for a in (0, 1) for b in (0, 1, 2) if (a, b) != (1, 2)]
    sparse = T.from_records(records, ("a", "b"), "v", table_id="tierA", dataset="d", source="s",
                            source_sha256="a" * 64, metric="m", metric_split="validation")
    sparse.params["pool_source"] = "pd1"
    sampler = TableSampler([full], pool=[sparse], mixture={"relabelled": 0.5, "shuffled": 0.25, "subsample": 0.25},
                           antithetic=False)
    drawn = sampler(40, 0, np.random.default_rng(3))
    assert len(drawn) == 40
    assert {t.provenance.root_digest or t.content_digest() for t in drawn} == {sparse.content_digest()}


# The critic's Addendum 6 (C1, C2, note item 2) and the CG15-CG19 verifier's F3 to F5.

def test_c1_the_cross_space_overlap_is_counted_under_both_rules_and_a_tasks_manifest_is_refused(built, tmp_path):
    ext, out, rows = built
    assert rows["hpob-7607-9983"]["status"] == "kept" and rows["hpob-7607-9983"]["meta_test_task"]
    manifest = json.loads((out / "MANIFEST.json").read_text())["tier_a"]
    want = {"rule": "pairs", "pool_tables_on_meta_test_tasks": 1, "v_tables_on_meta_test_tasks": 0,
            "meta_test_pairs": 2, "meta_test_pairs_with_a_pool_table": 1, "meta_test_tasks_with_a_pool_table": 1}
    assert manifest["hpob_overlap"] == want and BT.a43_m(out / "MANIFEST.json") == 1
    strict = BT.main(["tier-a", "--external", str(ext), "--out", str(tmp_path / "strict"), "--families", "hpob",
                      "--hpob-rule", "tasks"])
    row = {r["id"]: r for r in strict["tables"]}["hpob-7607-9983"]
    assert row["status"] == "refused" and "another search space" in row["reason"] and row["passes"]
    assert not (tmp_path / "strict" / "tier_a" / "hpob" / "hpob-7607-9983.npz").exists()
    assert strict["hpob_overlap"] == {**want, "rule": "tasks"}
    with pytest.raises(SystemExit, match="registered rule is 'pairs'"):
        BT.build_bundle(tmp_path / "strict", tmp_path / "bundle", ext, tmp_path / "m.json")


def _sources_pool(hpob=4, lcbench=2, pd1=1, tier_c=2):
    def tagged(seed, source, tier="A"):
        space = T.Space.product({"a": list(range(2 + seed % 3)), "b": [0, 1]})
        table = T.surrogate_table(space, seed, f"{source}-{seed}")
        table.params["pool_source"] = source
        builder = "records.patchtst" if tier == "C" else "converter.from_records"
        table.provenance = T.Provenance(tier=tier, builder=builder, source=f"{source}.json", source_sha256="a" * 64,
                                        metric="m", metric_split="validation")
        return table

    return ([tagged(i, "hpob") for i in range(hpob)] + [tagged(100 + i, "lcbench") for i in range(lcbench)]
            + [tagged(200 + i, "pd1") for i in range(pd1)] + [tagged(300 + i, "tier_c", "C") for i in range(tier_c)])


def test_c2_a_surrogate_space_is_drawn_by_family_then_by_table():
    from leaguetst.rl4.core import TableSampler

    patchtst = T.Space.product({"p": [0, 1, 2], "q": [0, 1]})

    def shares(pool, n=20000):
        sampler = TableSampler([patchtst], pool=pool, mixture={"surrogate": 1.0}, antithetic=False)
        owner = {id(t.space): t.params["pool_source"] for t in pool if t.provenance.tier == "A"}
        rng = np.random.default_rng(11)
        drawn = [sampler.surrogate_space(rng) for _ in range(n)]
        families = ["patchtst" if s is patchtst else owner[id(s)] for s in drawn]
        return {f: families.count(f) / n for f in ("patchtst", "hpob", "lcbench", "pd1")}, families, sampler

    base, families, sampler = shares(_sources_pool())
    assert "tier_c" not in families and all(abs(v - 0.25) < 0.015 for v in base.values()), base
    grown, _, _ = shares(_sources_pool(hpob=40))
    assert abs(grown["patchtst"] - base["patchtst"]) < 0.015 and abs(grown["hpob"] - 0.25) < 0.015
    tables = sampler(30, 0, np.random.default_rng(4))
    allowed = {id(patchtst)} | {id(t.space) for t in sampler.pool if t.provenance.tier == "A"}
    assert all(id(t.space) in allowed for t in tables)
    from leaguetst.rl4 import core as C

    assert not hasattr(C, "surrogate_spaces")
    lone, _, _ = shares([])
    assert lone["patchtst"] == 1.0


def test_note_item_2_the_realised_draw_shares_come_from_the_logged_transforms():
    from leaguetst.rl4 import objective
    from leaguetst.rl4.core import Core, TableSampler, draw_kind, draw_shares

    assert draw_kind({"root_builder": "generator.surrogate", "transforms": []}) == ("surrogate", False)
    assert draw_kind({"root_builder": "converter.from_records", "transforms": []}) == ("pool", False)
    assert draw_kind({"root_builder": "converter.from_records",
                      "transforms": ["generator.relabel", "generator.antithetic"]}) == ("relabelled", True)
    assert draw_kind({"transforms": ["generator.relabel", "generator.partial_shuffle"]})[0] == "shuffled"
    assert draw_kind({"transforms": ["generator.subsample"]})[0] == "subsample"
    rng = np.random.default_rng(2)
    records = [{"a": a, "b": b, "v": float(rng.random())} for a in (0, 1) for b in (0, 1, 2) if (a, b) != (1, 2)]
    sparse = T.from_records(records, ("a", "b"), "v", table_id="tierA", dataset="d", source="s", source_sha256="a" * 64,
                            metric="m", metric_split="validation")
    sparse.params["pool_source"] = "pd1"
    full = _sources_pool(hpob=1, lcbench=0, pd1=0, tier_c=0)[0]
    allow = fixture_allowlist(sources=frozenset({"a" * 64}))
    for pool, kind in (([sparse], "pool"), ([full], "relabelled")):
        core = Core(TableSampler([full.space], pool=pool, mixture={"relabelled": 1.0}), [],
                    G.BundleGuard(allow, [sparse.content_digest(), full.content_digest()]), objective.MAIN_V4)
        core.training_tables(20, 0, np.random.default_rng(5))
        got = draw_shares(core.update_stats()["draws"])
        assert got["draws"] == 20 and got["shares"][kind] == 1.0
        assert (got["twin_share"] == 0.0) == (kind == "pool")


def test_f4_a_training_core_never_opens_v(built, tmp_path):
    """A42.5: V is never read by a training process. make_core with a bundle opens no V file and not v.json."""
    from leaguetst.rl4 import teachers as TE

    ext, out, rows = built
    teachers = tmp_path / "teachers"
    TE.run_teachers(_teacher_core(), teachers, tables=TE.teacher_tables(_teacher_core(), n=1))
    bundle, manifest = tmp_path / "bundle", tmp_path / "manifest.json"
    BT.build_bundle(out, bundle, ext, manifest, teachers)
    v_files = [str(bundle / r["file"]) for r in json.loads((bundle / "v.json").read_text())["tables"]]
    assert v_files
    code = ("import sys, json\n"
            f"watch = {json.dumps(v_files + [str(bundle / 'v.json')])}\n"
            "hits = []\n"
            "sys.addaudithook(lambda e, a: hits.append(str(a[0])) if e == 'open' and str(a[0]) in watch else None)\n"
            "from leaguetst.rl4.core import make_core\n"
            f"core = make_core('MAIN_V4', validation=1, space={{'a': [0, 1, 2], 'b': [0, 1]}}, bundle={str(bundle)!r}, "
            f"bundle_manifest={str(manifest)!r})\n"
            "assert core.sampler.pool\n"
            "print('HITS', len(hits))\n")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "HITS 0" in done.stdout
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import rl4_gates
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    v = rl4_gates.v_set(2, bundle, manifest)
    assert [t.table_id for t in v[:1]] == ["hpob-5970-6"] and len(v) == 3
    tier_c = json.loads((bundle / G.TIER_C_SOURCES).read_text())
    assert set(tier_c["held_out_tasks"]) == set(BT.held_out_tasks()) and tier_c["held_out_tasks"]


def test_f5_the_teacher_gate_takes_only_a42_s_registration_commit():
    assert BT.a42_commit_problem("aa6097b2") is None
    assert "does not add" in BT.a42_commit_problem("a5bff427")
    assert "names no commit" in BT.a42_commit_problem("0" * 40)
    assert "names no commit" in BT.a42_commit_problem(None)


def test_a43_s_held_out_and_ablation_tasks_are_refused_at_the_venue_by_name():
    split = _split()
    names = BT.held_out_tasks(split)
    held = split["groups"][split["held_out"][0]][0]
    assert held in names and set(split["ablation"]) <= set(names)
    rows = _xt_rows(held, np.random.default_rng(8))
    table = T.from_patchtst_records(rows, table_id=f"tierc-{held}", dataset=held, source="/x/ledger.jsonl#XT",
                                    source_sha256="d" * 64, tier="C",
                                    series_check={"passed": True, "checker": G.EXTERNAL_CONTENT_CHECK,
                                                  "threshold": 0.98, "max_r": 0.5})
    allow = G.ProvenanceAllowlist(sources=frozenset({"d" * 64}), held_out_tasks=frozenset(names))
    assert "held out of training" in G.BundleGuard(allow, [table.content_digest()]).reason(table)
    assert G.BundleGuard(G.ProvenanceAllowlist(sources=frozenset({"d" * 64})),
                         [table.content_digest()]).reason(table) is None


def test_pd1_provenance_names_every_source_file(built):
    ext, out, rows = built
    for row in (r for r in rows.values() if r["family"] == "pd1"):
        table = BT.load_table(out / row["file"])
        assert all(rel in table.provenance.source for rel in BT.PD1_FILES)
        assert [s["path"] for s in table.params["pd1_sources"]] == list(BT.PD1_FILES)


def test_n1_a_pool_table_drawn_again_gets_its_own_code_and_the_selections_agree(tmp_path):
    """Confirmation N1: a pool table repeats among the teacher's draws (as it is, and through a relabel that falls back
    to it). Each draw position gets its own opaque code, so R, the SFT's selection and the teacher's marks agree and
    keep 2 per position; the code reveals neither the table's id nor its source."""
    from leaguetst.rl4 import objective
    from leaguetst.rl4 import teachers as TE
    from leaguetst.rl4.core import Core, TableSampler
    from leaguetst.rl4.llm import sft
    from tests.rl4_fixtures import make_table

    rng = np.random.default_rng(6)
    full = T.Space.product({"a": [0, 1, 2], "b": [0, 1], "c": ["x", "y"]})
    shared = make_table(full, {c: [float(rng.random())] for c in full.ids}, table_id="hpob-5970-31",
                        dataset="openml-task-31")
    shared.params["pool_source"] = "hpob"
    records = [{"a": a, "b": b, "v": float(rng.random())} for a in (0, 1, 2) for b in (0, 1) if (a, b) != (2, 1)]
    sparse = T.from_records(records, ("a", "b"), "v", table_id="pd1-mnist-cnn-256", dataset="pd1", source="s",
                            source_sha256="a" * 64, metric="m", metric_split="validation")
    sparse.params["pool_source"] = "pd1"
    guard = G.BundleGuard(fixture_allowlist(sources=frozenset({"a" * 64})),
                          [shared.content_digest(), sparse.content_digest()])
    core = Core(TableSampler([full], pool=[shared, sparse], mixture={"pool": 0.5, "relabelled": 0.5}), [], guard,
                objective.MAIN_V4, anonymise_share=0.5, seed=0)
    tables = TE.teacher_tables(core, n=12)
    names = [t.table_id for t in tables]
    assert len(set(names)) < len(names)
    codes = [core.table_id(t) for t in tables]
    assert len(set(codes)) == len(tables)
    assert all(re.fullmatch(r"tab[0-9a-f]{12}", c) and "5970" not in c and "pd1" not in c for c in codes)
    body = TE.run_teachers(core, tmp_path / "t", tables=tables)
    every = sft.load_rows(tmp_path / "t" / "teacher_rows.jsonl")
    chosen = sft.select_episodes(every, 0.5)
    assert len(chosen) == body["R"]
    per_code: dict[str, set] = {}
    for row in chosen:
        per_code.setdefault(row["table_id"], set()).add(row["episode_id"])
    assert len(per_code) == len(tables) and all(len(e) == 2 for e in per_code.values())
    marks = [json.loads(x) for x in (tmp_path / "t" / "episodes.jsonl").read_text().splitlines()]
    assert {r["episode_id"] for r in marks if r["selected"]} == {r["episode_id"] for r in chosen}


def test_two_relabelled_draws_with_the_same_mapping_get_distinct_codes_and_the_selections_agree(tmp_path):
    """Every pool-derived draw carries its draw position: on a pool table with four relabellings, relabelled draws
    repeat a mapping (and so a table id), yet each draw position gets its own code, and the teacher's marks, R and
    the SFT's selection still agree at 2 per position."""
    from leaguetst.rl4 import objective
    from leaguetst.rl4 import teachers as TE
    from leaguetst.rl4.core import Core, TableSampler
    from leaguetst.rl4.llm import sft
    from tests.rl4_fixtures import make_table

    rng = np.random.default_rng(9)
    small = T.Space.product({"a": [0, 1], "b": ["x", "y"]})
    shared = make_table(small, {c: [float(rng.random())] for c in small.ids}, table_id="lcb-adult", dataset="lcb")
    shared.params["pool_source"] = "lcbench"
    guard = G.BundleGuard(fixture_allowlist(), [shared.content_digest()])
    core = Core(TableSampler([small], pool=[shared], mixture={"relabelled": 1.0}, antithetic=False), [], guard,
                objective.MAIN_V4, anonymise_share=0.5, seed=0)
    tables = TE.teacher_tables(core, n=10)
    assert all(t.provenance.builder == "generator.relabel" for t in tables)
    ids = [t.table_id for t in tables]
    assert len(set(ids)) < len(ids)
    codes = [core.table_id(t) for t in tables]
    assert len(set(codes)) == len(tables) and all("adult" not in c for c in codes)
    body = TE.run_teachers(core, tmp_path / "t", tables=tables)
    chosen = sft.select_episodes(sft.load_rows(tmp_path / "t" / "teacher_rows.jsonl"), 0.5)
    per_code: dict[str, set] = {}
    for row in chosen:
        per_code.setdefault(row["table_id"], set()).add(row["episode_id"])
    assert len(chosen) == body["R"] and len(per_code) == len(tables) and all(len(e) == 2 for e in per_code.values())
