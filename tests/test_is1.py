"""IS1 (docs/prereg_IS1.md): registration, pinned files, run names, in-sample plans, held-out copies, LQ, fresh values
from two pick items, the interim-look guard, the analysis and its gates on a synthetic repository, the cap reading
and the launch sheet."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from leaguetst.architect import e4b_plans, is1_plans  # noqa: E402
from leaguetst.architect.league2 import architecture_groups, relabel_table, relabelling  # noqa: E402
from leaguetst.search import configs_by_id, e4b_registry, is1_registry  # noqa: E402
from leaguetst.search.fresh import fresh_means  # noqa: E402
from leaguetst.search.replay import METHODS, Space, Table, run_method  # noqa: E402

import e4b_analysis  # noqa: E402
import is1_adopt  # noqa: E402
import is1_analysis  # noqa: E402
import is1_preflight  # noqa: E402
import is1_gates  # noqa: E402
import is1_run  # noqa: E402

HORIZON = {"ETTh1": 336, "ILI": 24}
OTHER = {"ETTh1": "ILI", "ILI": "ETTh1"}
BEFORE = datetime.fromisoformat("2026-12-05T09:00:00-05:00")
AFTER = datetime.fromisoformat("2026-12-08T09:00:00-05:00")
START = datetime.fromisoformat("2026-12-04T12:00:00-05:00").timestamp()
MIG = {"device": "cuda", "gpu": "NVIDIA A100-SXM4-40GB MIG 1g.5gb"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------- registration and code


def test_committed_registration_matches_its_builder():
    committed = json.loads((ROOT / "docs" / "is1_registration.json").read_text())
    assert committed == is1_registry.build()
    assert committed["families"] == {"IS1": 2} and [c["table"] for c in committed["claims"]] == ["ETTh1", "ETTh1"]
    assert {c["role"] for c in committed["claims"]} == {"IS", "MEM"} and committed["demoted"] == []
    assert committed["deadline"] == "2026-12-07T23:59:00-05:00" and committed["run_by"] == "login-a"
    assert committed["slurm_account"] == "msai635-class" and committed["accounts"] == {"login-a": "hpc:login-a", "login-b": "hpc:login-b"}
    assert committed["budget"]["su"] == 1000.0 and committed["su_plan"]["total"] <= 1000.0
    assert committed["fresh"]["items"] == ["PICK_E4B", "PICK_IS1"] and committed["fresh"]["device"] == MIG
    assert "not built" in committed["anti_arm"] and "merge of the registration commit" in committed["approval"]
    assert [(b["block"], b["seeds"], b["adopted"]) for b in committed["blocks"]] == [
        ("IS ETTh1", [0, 19], [0, 19]), ("MEM ETTh1", [0, 29], [0, 9]), ("IS ILI", [0, 19], [0, 19]), ("MEM ILI", [0, 19], [0, 9])]
    mem = [c for c in committed["claims"] if c["role"] == "MEM"][0]
    assert mem["seeds"] == list(range(30)) and mem["pair_sd"] == 1.366
    assert committed["adoption"]["e4b_commit"] == "e7d4e3f46caeb3d873cd10dad52fb735ba6a12a2"
    assert "new deployment of existing registered artefacts" in committed["adoption"]["rule"]


def test_no_pinned_file_changed():
    """E4b's pinned files keep their digests (docs/e4b.sha256; e4b_analysis.py at its addendum-4 digest recorded in
    docs/STATE.md) and docs/e4_current.sha256; docs/is1.sha256 lists every pinned file and IS1's own."""
    addendum_4 = "12b8f5fcd3557b00cd73b2866ac9b195c6445b0abda1791d998406e837d3a649"
    for listing in ("e4b.sha256", "e4_current.sha256", "is1.sha256"):
        for line in (ROOT / "docs" / listing).read_text().splitlines():
            expected, name = line.split(maxsplit=1)
            if listing == "e4b.sha256" and name.strip() == "scripts/e4b_analysis.py":
                expected = addendum_4
            assert sha(ROOT / name.strip()) == expected, f"{name} differs from docs/{listing}"
    listed = {line.split(maxsplit=1)[1].strip() for line in (ROOT / "docs" / "is1.sha256").read_text().splitlines()}
    pinned = {line.split(maxsplit=1)[1].strip() for f in ("e4b.sha256", "e4_current.sha256")
              for line in (ROOT / "docs" / f).read_text().splitlines()}
    assert pinned <= listed and "scripts/is1_analysis.py" in listed and "leaguetst/architect/is1_plans.py" in listed


def test_is1_run_names_never_collide_with_e4bs():
    is1_names = {is1_plans.run_name(a, t, s) for a in is1_plans.ARMS for t in HORIZON for s in range(20)}
    e4b_names = {e4b_plans.run_name(a, src, s) for a in e4b_plans.ARMS for src in HORIZON for s in range(20)}
    assert not is1_names & e4b_names and all(n.startswith("is1_") for n in is1_names)
    assert not any(e4b_analysis.TRAIN_NAME.match(n) for n in is1_names)  # E4b's analysis never reads them as its own
    reg = is1_registry.build()
    methods = {m for t in reg["tables"].values() for m, a in t["arms"].items() if a["kind"] == "is1"}
    assert all(m.startswith("is1_") for m in methods) and len(methods) == 16
    e4b_methods = {m for t in e4b_registry.build()["targets"].values() for m in t["arms"]}
    assert not methods & e4b_methods and is1_plans.ITEM == "IS1"
    for table in reg["tables"].values():
        for arm in table["arms"].values():
            assert arm["dir"] is None or not arm["dir"].startswith("results/is1") or arm["kind"] == "is1"


def plan(arms=("league2", "norelabel2"), prompted=True, seeds=(3, 4)):
    rows = [{"config_id": c, "seed": 2021, "val_curve": [1.0], "train_curve": [1.0], "best_val_mse": 1.0 + i * 1e-4,
             "epochs_run": 1, "model_config": {}} for i, c in enumerate(sorted(configs_by_id()))]
    return rows, is1_plans.target_plan("ETTh1", list(arms), list(seeds), prompted, adapters_root="/a", per_gpu=2,
                                       backend="hpc:login-b", device="cuda", rows=rows, noise=0.01)


def test_source_equals_target_plans():
    rows, p = plan()
    assert all(j["dataset"] == "ETTh1" and j["rows"] is rows and j["item"] == "IS1" for j in p["train_jobs"])
    assert [j["run_name"] for j in p["train_jobs"]] == ["is1_league2_ETTh1_seed103", "is1_norelabel2_ETTh1_seed103",
                                                        "is1_league2_ETTh1_seed104", "is1_norelabel2_ETTh1_seed104"]
    assert [j["relabel"] for j in p["train_jobs"][:2]] == [True, False]
    methods = {(j["method"], j["seeds"][0]) for j in p["search_jobs"]}
    expected = {is1_plans.method_name(a, "ETTh1", c) for a in ("league2", "norelabel2") for c in is1_plans.COPIES}
    expected |= {is1_plans.method_name("prompted", "ETTh1", c) for c in ("heldout", "heldtwin")}
    assert {m for m, _ in methods} == expected and len(p["search_jobs"]) == 2 * 8
    assert all(j["dataset"] == "ETTh1" and j["budget"] == 3000 for j in p["search_jobs"])
    assert len(p["copies"]) == 6 and all(len(c["sha256"]) == 64 for c in p["copies"])
    # The IS training job is E4b's version-2 training on the same table at the same policy seed (critic B4): only the
    # names, the output folder and the item differ. IS1 re-trains those policies; it does not reuse E4b's adapters.
    e4b = e4b_plans.target_plan("ILI", ["league2"], [3], False, adapters_root="/a", per_gpu=2, backend="hpc:login-b",
                                device="cuda", rows_source=rows, rows_target=rows, noise_source=0.01, noise_target=0.0)
    mine, theirs = p["train_jobs"][0], e4b["train_jobs"][0]
    differ = {k for k in set(mine) | set(theirs) if mine.get(k) != theirs.get(k)}
    assert differ == {"run_name", "out_dir", "item"}
    alone = is1_plans.target_plan("ILI", ["norelabel2"], [5], False, adapters_root="/a", per_gpu=2, backend="b",
                                  device="cuda", rows=rows, noise=0.0)
    assert {j["method"] for j in alone["search_jobs"]} == {f"is1_norelabel2_ILI{s}" for s in ("", "_heldout", "_heldtwin")}
    with pytest.raises(ValueError):
        is1_plans.target_plan("ILI", ["league_e4"], [0], False, adapters_root="/a", per_gpu=2, backend="b",
                              device="cuda", rows=rows, noise=0.0)


@pytest.fixture(scope="module")
def full_space() -> Space:
    return Space(sorted(configs_by_id()))


def first_training_mapping(space: Space, policy_seed: int) -> dict[str, str]:
    """llm2.train's first episode: rng = default_rng(seed), swap_start = rng.integers(2), episode 1."""
    rng = np.random.default_rng(policy_seed)
    swap_start = int(rng.integers(2))
    return relabelling(space, rng, swap_instance_norm=(1 + swap_start) % 2 == 0)


def test_heldout_copies_are_never_training_relabellings(full_space):
    space = full_space
    groups = architecture_groups(space)
    training = [first_training_mapping(space, 100 + s) for s in range(20)]
    for table in HORIZON:
        held = [is1_plans.heldout_mapping(space, table, s) for s in range(20)]
        arch_maps = [tuple(space.architecture(m[members[next(iter(members))]]) for members in groups.values()) for m in held]
        assert len(set(arch_maps)) == 20  # a different architecture permutation per seed
        for s, m in enumerate(held):
            assert m != {c: c for c in space.ids} and all(m != t for t in training)
            assert is1_plans.instance_norm_swapped(m, space) == bool(s % 2)
            twin = is1_plans.copy_mapping(space, table, s, "heldtwin")
            assert is1_plans.instance_norm_swapped(twin, space) != bool(s % 2)  # the pair carries both maps
            assert is1_plans.mapping_hash(m) == is1_plans.mapping_hash(is1_plans.heldout_mapping(space, table, s))
    # The streams differ by construction: a policy's generator is seeded with one integer, a copy's with three.
    assert np.random.SeedSequence(100).entropy != np.random.SeedSequence([is1_plans.HELDOUT_STREAM, 2, 0]).entropy


def test_copy_rows_match_relabel_table():
    rows = [{"config_id": c, "seed": 2021, "val_curve": [1.0 + i * 1e-3], "train_curve": [1.0], "best_val_mse": 1.0 + i * 1e-3,
             "epochs_run": 1 + i % 30, "model_config": {"i": i}} for i, c in enumerate(sorted(configs_by_id()))]
    copies = is1_plans.copies_of(rows, "ETTh1", 7)
    table = Table(rows)
    for copy in ("heldout", "heldtwin"):
        mine, theirs = Table(copies[copy]["rows"]), relabel_table(table, copies[copy]["mapping"])
        assert all(mine.obs[c] == theirs.obs[c] for c in table.ids) and mine.best_true == theirs.best_true


# ------------------------------------------------------------------------------------------------- synthetic repo


def subset_ids(n_arch: int = 8) -> list[str]:
    space = Space(sorted(configs_by_id()))
    groups = architecture_groups(space)
    return sorted(c for arch in sorted(groups)[:n_arch] for c in groups[arch].values())


def e1_rows(dataset: str, ids: list[str]) -> list[dict]:
    rng = np.random.default_rng(len(dataset))
    configs = configs_by_id()
    rows = []
    for cid in ids:
        config = configs[cid]
        quality = (1.0 if dataset == "ETTh1" else 0.2) + 0.02 * config.n_layers + 0.03 * config.instance_norm + rng.normal(0, 0.01)
        for seed in (2021, 2022, 2023):
            n = int(rng.integers(8, 31))
            curve = list(quality * (1 + np.exp(-np.arange(1, n + 1) / 3)) + rng.normal(0, 0.004, n))
            rows.append({"item": "E1", "dataset": dataset, "horizon": HORIZON[dataset], "config_id": cid, "seed": seed,
                         "val_curve": curve, "train_curve": [v * 0.8 for v in curve], "best_val_mse": min(curve),
                         "epochs_run": n, "epochs_charged": n, "model_config": config.to_dict()})
    return rows


def env(login: str) -> dict:
    return {"backend": is1_registry.ACCOUNTS[login], "host": f"gpu-{login}", "slurm_job_id": "77", "gpu_name": "NVIDIA A100",
            "git_hash": "b" * 40, "versions": {"torch": "2.15.0"}}


def search_record(method: str, seed: int, table: Table, stand_in: str, login: str | None) -> dict:
    oracle = run_method(METHODS[stand_in](), table, Space(table.ids), 3000, seed)
    record = {"method": method, "seed": seed, "spent": oracle.spent, "trace": oracle.trace, "invalid": 0, "code": "v2",
              "charges": [list(c) for c in oracle.charges], "proposals": len(oracle.charged)}
    if login:
        record["env"] = env(login)
    return record


def write_jsonl(path: Path, records: list[dict], mode: str = "w") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, mode) as handle:
        handle.write("".join(json.dumps(r) + "\n" for r in records))


def build_repo(root: Path, tables: tuple[str, ...] = ("ETTh1", "ILI")) -> None:
    ids = subset_ids()
    rows = {d: e1_rows(d, ids) for d in HORIZON}
    write_jsonl(root / "results" / "ledger.jsonl", rows["ETTh1"] + rows["ILI"])
    (root / "docs").mkdir(parents=True, exist_ok=True)
    reg = is1_registry.build(root / "docs" / "is1_registration.json")
    (root / "docs" / "is1_registration.json").write_text(json.dumps(reg, indent=1) + "\n")
    keep = is1_analysis.KEEP
    adopted = {"time": "2026-12-04T09:00:00-05:00", "e4b_commit": is1_registry.E4B_COMMIT, "rule": "synthetic",
               "entries": [{**c, "status": "retrain", "reason": "synthetic repository"} for c in is1_adopt.candidates()]}
    write_jsonl(root / "results" / "is1" / "adopted.json", [adopted])
    for d in HORIZON:
        table_rows = [{k: r[k] for k in keep} for r in rows[d]]
        table = Table(table_rows)
        setting = f"{d}_T{HORIZON[d]}"
        existing = [search_record("qwen_prompted_v2", s, table, "random", None) for s in range(20)]
        existing += [search_record(f"grpo_league2_from_{OTHER[d]}", s, table, "random", None) for s in range(20)]
        for method in ("qwen_prompted_v2", f"grpo_league2_from_{OTHER[d]}"):
            write_jsonl(root / "results" / "e4b" / "search" / setting / "s0-19" / f"{method}_runs.jsonl",
                        [r for r in existing if r["method"] == method])
        write_jsonl(root / "results" / "search" / "E3" / setting / "cpu_runs.jsonl",
                    [search_record("random", s, table, "random", None) for s in range(30)])
        if d not in tables:
            continue
        for block in reg["blocks"]:
            if block["table"] != d:
                continue
            login, (first, last) = reg["run_by"], block["seeds"]
            if True:
                for start in range(first, last + 1, 2):
                    seeds = list(range(start, min(start + 1, last) + 1))
                    folder = root / "results" / "is1" / "search" / setting / is1_run.folder_name(
                        [block["arm"]], block["prompted"], seeds)
                    runs, training, starts, copies_log = {}, [], [], []
                    for s in seeds:
                        copies = is1_plans.copies_of(table_rows, d, s)
                        copies_log += [{"table": d, "seed": s, "copy": c, "sha256": v["sha256"],
                                        "instance_norm_swapped": v["instance_norm_swapped"]} for c, v in copies.items()]
                        labels = [block["arm"]] + (["prompted"] if block["prompted"] else [])
                        for label in labels:
                            for copy in ("real", "heldout", "heldtwin"):
                                if label == "prompted" and copy == "real":
                                    continue
                                method = is1_plans.method_name(label, d, copy)
                                # IS replays RE everywhere; MEM replays RE on the real table (it knows it) and
                                # random search on the copies; the untrained model random search.
                                stand_in = "re" if label == "league2" or (label == "norelabel2" and copy == "real") else "random"
                                runs.setdefault(method, []).append(
                                    search_record(method, s, Table(copies[copy]["rows"]), stand_in, login))
                        name = is1_plans.run_name(block["arm"], d, s)
                        log = [{"invalid": 0, "onpolicy_mean": 0.004,
                                "relabelling": {"instance_norm": {"False": "True" if (s + e) % 2 else "False"}}}
                               for e in range(3)]
                        training.append({"job": {"run_name": name, "seed": 100 + s}, "log": log, "episodes": 3,
                                         "training_epochs": 4500, "env": env(login)})
                        starts.append({"kind": "train", "run_name": name, "time": START + s})
                    for method, records in runs.items():
                        write_jsonl(folder / f"{method}_runs.jsonl", records)
                    write_jsonl(folder / "training.jsonl", training)
                    write_jsonl(folder / "starts.jsonl", starts)
                    write_jsonl(folder / "copies.jsonl", copies_log)


def add_pick_rows(root: Path, item: str, configs_by_table: dict[str, set[str]], device: dict = MIG) -> None:
    rows = [json.loads(x) for x in (root / "results" / "ledger.jsonl").read_text().splitlines()]
    tables = {d: Table([r for r in rows if r["item"] == "E1" and r["dataset"] == d]) for d in HORIZON}
    new = [{"item": item, "dataset": d, "horizon": HORIZON[d], "config_id": c, "seed": seed,
            "best_val_mse": tables[d].true_value(c) + 0.001 * (seed - 4001), **device}
           for d, configs in configs_by_table.items() for c in sorted(configs) for seed in (4001, 4002)]
    write_jsonl(root / "results" / "ledger.jsonl", new, mode="a")


def existing_picks(root: Path) -> dict[str, set[str]]:
    """The picks of the reused E4b and E3 runs, which already have PICK_E4B rows in the real ledger."""
    reg = is1_analysis.registration()
    data = is1_analysis.Data(reg)
    out = {}
    for d in HORIZON:
        out[d] = set()
        for method in ("qwen_prompted_v2", f"grpo_league2_from_{OTHER[d]}", "random"):
            for run in data.runs(d, method).values():
                out[d] |= set(data.picks(run, d, "real"))
    return out


def point_at(root: Path, monkeypatch) -> None:
    import gates

    for module in (is1_analysis, gates, is1_gates):
        monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(is1_analysis, "OUT", root / "results" / "is1")
    monkeypatch.setattr(is1_analysis, "N_PERMUTATIONS", 2000)
    monkeypatch.setattr(gates, "LEDGER", root / "results" / "ledger.jsonl")


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("is1_template")
    saved = is1_registry.REPLAY_SEEDS
    is1_registry.REPLAY_SEEDS = 40  # a small replay keeps the synthetic analysis quick
    try:
        build_repo(root)
    finally:
        is1_registry.REPLAY_SEEDS = saved
    return root


def copy_repo(template: Path, tmp_path: Path, monkeypatch) -> Path:
    root = tmp_path / "repo"
    shutil.copytree(template, root)
    point_at(root, monkeypatch)
    add_pick_rows(root, "PICK_E4B", existing_picks(root))
    return root


def test_lq_on_a_tiny_table(tmp_path, monkeypatch):
    """LQ by hand: distinct full lookups within the budget, regret against the table's best, pooled seed SD units;
    ETTh1 on seed 2021, ILI on the seeds the run did not see."""
    ids = subset_ids(1)
    ett = [{"item": "E1", "dataset": "ETTh1", "horizon": 336, "config_id": c, "seed": 2021, "val_curve": [1.0 + 0.1 * i],
            "train_curve": [1.0], "best_val_mse": 1.0 + 0.1 * i, "epochs_run": 30, "epochs_charged": 30, "model_config": {}}
           for i, c in enumerate(ids)]
    multi = ids[-1]
    ett += [{**ett[-1], "seed": s, "best_val_mse": v, "val_curve": [v]} for s, v in ((2022, 4.25), (2023, 4.15))]
    ili = [{"item": "E1", "dataset": "ILI", "horizon": 24, "config_id": c, "seed": s, "val_curve": [v], "train_curve": [v],
            "best_val_mse": v, "epochs_run": 30, "epochs_charged": 30, "model_config": {}}
           for i, c in enumerate(ids) for s, v in ((2021, 0.2 + 0.01 * i), (2022, 0.21 + 0.01 * i), (2023, 0.25 + 0.01 * i))]
    write_jsonl(tmp_path / "results" / "ledger.jsonl", ett + ili)
    monkeypatch.setattr(is1_analysis, "ROOT", tmp_path)
    data = is1_analysis.Data({"random_replay": {"seeds": [0, 9]}, "tables": {}})
    a, b, c = ids[0], ids[1], ids[2]
    run = {"seed": 3, "charges": [[a, 2021, 30, "full", 30], [b, 2021, 30, "full", 30], [a, 2021, 0, "full", 30],
                                  [ids[5], 2021, 10, "rung", 10], [c, 2021, 30, "full", 30]]}
    sigma = data.sigma["ETTh1"]
    assert multi != a and sigma == pytest.approx(np.sqrt(np.var([4.25, 4.15], ddof=1)))  # seed 2021 left out (A20)
    assert data.lq(run, "ETTh1", "real", 60) == pytest.approx(np.mean([0.0, 0.1]) / sigma)
    assert data.lq(run, "ETTh1", "real", 100) == pytest.approx(np.mean([0.0, 0.1, 0.2]) / sigma)  # the rung is skipped
    table = data.tables["ILI"]
    held = {x: table.heldout_value(x, 3)[0] for x in table.ids}
    expected = np.mean([(held[x] - min(held.values())) / data.sigma["ILI"] for x in (a, b)])
    assert data.lq(run, "ILI", "real", 60) == pytest.approx(expected)
    assert held[a] != pytest.approx(table.true_value(a))  # held-out, not the three-seed mean


def test_collect_and_analyze_refuse_an_interim_look(template, tmp_path, monkeypatch):
    root = copy_repo(template, tmp_path, monkeypatch)
    shutil.rmtree(root / "results" / "is1" / "search" / "ILI_T24" / "norelabel2_s14-15")
    with pytest.raises(SystemExit, match="refused"):
        is1_analysis.collect(BEFORE)
    with pytest.raises(SystemExit, match="refused"):
        is1_analysis.analyze(BEFORE)
    is1_analysis.collect(BEFORE, table_only="ETTh1")  # a finished table may list its picks
    is1_analysis.collect(AFTER)  # after the deadline, what is missing counts as missing


def test_analysis_and_is1_gates_on_a_synthetic_repository(template, tmp_path, monkeypatch):
    root = copy_repo(template, tmp_path, monkeypatch)
    is1_analysis.collect(BEFORE)
    with pytest.raises(SystemExit, match="fresh seeds"):  # MEM's picks untrained: no analysis before the deadline
        is1_analysis.analyze(BEFORE)
    listed = {d: set((root / "results" / "is1" / "picks" / f"{d}_T{HORIZON[d]}_ids_1.txt").read_text().split()) for d in HORIZON}
    add_pick_rows(root, "PICK_IS1", listed)
    assert is1_analysis.analyze(BEFORE) == 0
    claims = json.loads((root / "results" / "is1" / "claims.json").read_text())["claims"]
    reg = is1_analysis.registration()
    assert [c["role"] for c in claims] == ["IS", "MEM"] and all(c["family"] == "IS1" for c in claims)
    assert is1_gates.registered_set(claims, reg) == []
    is_row, mem_row = claims
    assert is_row["design"] == "two_sample" and len(is_row["a_values"]) == 20 and len(is_row["b_values"]) == 40
    assert mem_row["design"] == "paired" and mem_row["seeds"] == list(range(30))
    for c in claims:
        assert c["reading"] and c["sign"] in "+-0" and "worst_case" in c
        assert c["in_predicted_direction"] is False or (c["rejected_after_holm"] and c["interval"]["high"] < 0)
    assert is_row["lq25"] and is_row["fresh_incumbent"]
    analysis = json.loads((root / "results" / "is1" / "analysis.json").read_text())
    assert len(analysis["descriptive"]) == 16 and set(analysis["decision"]) == {"manipulation_check_ETTh1", "IS", "MEM"}
    recency = [r for r in analysis["descriptive"] if "recency" in (r["role"] or "")]
    assert all(not r.get("not_run") and len(r["a_values"]) == 20 for r in recency)
    assert analysis["tables"]["ETTh1"]["provenance"]["problems"] == []
    assert analysis["tables"]["ILI"]["k_e4b_2_onpolicy_stops"]["league2"]["passes"]
    for gate in (is1_gates.g4, is1_gates.g5):
        ok, detail = gate()
        assert ok, detail
    edited = json.loads(json.dumps(claims))
    edited[0]["a_values"][0] += 0.01
    (root / "results" / "is1" / "claims.json").write_text(json.dumps({"claims": edited}))
    ok, detail = is1_gates.g4()
    assert not ok and "differ" in detail
    (root / "results" / "is1" / "claims.json").write_text(json.dumps({"claims": claims[:1]}))
    ok, detail = is1_gates.g4()
    assert not ok and "registration" in detail


def test_provenance_flags_a_seed_outside_its_logins_shard(template, tmp_path, monkeypatch):
    root = copy_repo(template, tmp_path, monkeypatch)
    path = root / "results" / "is1" / "search" / "ETTh1_T336" / "league2+prompted_s0-1" / "is1_league2_ETTh1_runs.jsonl"
    runs = [json.loads(x) for x in path.read_text().splitlines()]
    runs[0]["env"]["backend"] = "hpc:login-b"  # registered login, but not the running one
    runs[1]["env"]["backend"] = "hpc:login-c"  # not a registered login
    write_jsonl(path, runs)
    reg = is1_analysis.registration()
    problems = is1_analysis.provenance(is1_analysis.Data(reg), "ETTh1")["problems"]
    assert any("run from login-b, registered login-a" in p for p in problems)
    assert any("no registered login" in p for p in problems)
    assert is1_analysis.status() == 0


def test_fresh_values_are_the_union_of_two_items_and_e4b_is_unaffected(tmp_path):
    ledger = [{"item": "PICK_E4B", "dataset": "ETTh1", "horizon": 336, "config_id": "a", "seed": s, "best_val_mse": 1.0}
              for s in (4001, 4002)]
    ledger += [{"item": "PICK_IS1", "dataset": "ETTh1", "horizon": 336, "config_id": c, "seed": s, "best_val_mse": 2.0, **MIG}
               for c in ("a", "b") for s in (4001, 4002)]
    fresh = is1_analysis.fresh_union(ledger, "ETTh1", 336)
    assert fresh == {"a": 1.0, "b": 2.0}  # PICK_E4B kept where both items hold a (config, seed)
    # E4b's own view of its pick item is unchanged by PICK_IS1 rows: it filters on the item.
    e4b_rows = [r for r in ledger if r["item"] == "PICK_E4B"]
    assert fresh_means([r for r in ledger if r["item"] == e4b_analysis.PICK_ITEM]) == fresh_means(e4b_rows) == {"a": 1.0}
    assert json.loads((ROOT / "docs" / "e4b_registration.json").read_text()) == e4b_registry.build()
    wrong = ledger + [{"item": "PICK_IS1", "dataset": "ETTh1", "horizon": 336, "config_id": "c", "seed": 4001,
                       "best_val_mse": 1.0, "device": "cuda", "gpu": "NVIDIA A100-SXM4-40GB"}]
    with pytest.raises(SystemExit, match="refused"):
        is1_analysis.fresh_union(wrong, "ETTh1", 336)


def test_run_by_is_one_edit_in_the_registration(tmp_path):
    registered = tmp_path / "reg.json"
    assert is1_registry.build(registered)["run_by"] == "login-a"  # the default
    registered.write_text(json.dumps({**is1_registry.build(), "run_by": "login-b"}))
    reg = is1_registry.build(registered)
    assert reg["run_by"] == "login-b" and json.loads(registered.read_text()) == reg  # the one edit is the whole change
    assert all("--backend hpc:login-b" in b["command"] for b in is1_analysis.launch_blocks(reg))
    registered.write_text(json.dumps({"run_by": "login-c"}))  # not a registered login
    with pytest.raises(ValueError):
        is1_registry.build(registered)


def test_budget_stop_rule(tmp_path, monkeypatch):
    dump = ("JobID|Account|User|Elapsed|AllocTRES|State\n"
            "900_0|msai635-class|login-a|00:30:00|billing=48,cpu=16,gres/gpu:a100=1,mem=64G,node=1|COMPLETED\n"
            "900_0.batch|msai635-class||00:30:00|cpu=16,mem=64G,node=1|COMPLETED\n"
            "900_1|msai635-class|login-a|1-00:00:00|billing=48,cpu=16|COMPLETED\n")
    assert is1_analysis.sacct_su(dump) == pytest.approx(0.5 * 48 + 24 * 48)
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    (jobs / "login-a_900.sacct").write_text(dump)
    assert is1_analysis.budget("MEM ILI", jobs) == 1  # 1,176 SU measured: stop
    (jobs / "login-a_900.sacct").write_text(dump.splitlines()[0] + "\n" + dump.splitlines()[1] + "\n")
    assert is1_analysis.budget("MEM ILI", jobs) == 0


def test_power_file_agrees_with_the_registration():
    path = ROOT / "results" / "is1" / "power.json"
    if not path.exists():
        pytest.skip("results/is1/power.json is the output commit after the code")
    power = json.loads(path.read_text())
    assert power["predicted"] == is1_registry.PREDICTED and power["demoted"] == is1_registry.DEMOTED
    units = power["su_units_measured"]
    assert round(units["policy"], 2) == is1_registry.SU["policy"] and round(units["smoke"], 2) == is1_registry.SU["smoke"]
    assert {d: round(v, 3) for d, v in units["pick_training"].items()} == is1_registry.SU["pick_training"]
    assert power["su_registered"]["su_plan"]["total"] <= 1000.0
    mem = {r["table"]: r for r in power["rows"] if r["role"] == "MEM"}
    assert {d: round(r["pair_sd"], 3) for d, r in mem.items()} == is1_registry.MEM_PAIR_SD
    assert mem["ETTh1"]["n"] == 30 and mem["ETTh1"]["passes_rule_2"]


def test_random_replay_reproduces_e3s_random_runs():
    if not (ROOT / "results" / "search" / "E3").exists():
        pytest.skip("E3's runs are not in this checkout")
    data = is1_analysis.Data(is1_registry.build())
    for d in HORIZON:
        e3 = {r["seed"]: r for r in data.dir_runs(f"results/search/E3/{d}_T{HORIZON[d]}") if r["method"] == "random"}
        assert set(data.runs(d, "random")) == set(range(is1_registry.RANDOM_SEEDS[d]))
        replay = data.replay(d)
        assert len(replay) == 500
        for s in range(5):
            assert [list(x) for x in replay[s]["trace"]] == [list(x) for x in e3[s]["trace"]]


# ------------------------------------------------------------------------------------------------ smoke and launch


def test_smoke_check(tmp_path):
    folder = tmp_path / "smoke"
    record = {"job": {"run_name": "is1_league2_ETTh1_seed100"}, "log": [{"invalid": 0, "onpolicy_mean": 0.01}]}
    write_jsonl(folder / "training.jsonl", [record, {**record, "job": {"run_name": "is1_norelabel2_ETTh1_seed100"}}])
    methods = [is1_plans.method_name(a, "ETTh1", c) for a in is1_plans.ARMS for c in is1_plans.COPIES]
    methods += [is1_plans.method_name("prompted", "ETTh1", c) for c in ("heldout", "heldtwin")]
    for m in methods:
        write_jsonl(folder / f"{m}_runs.jsonl", [{"method": m, "seed": 0, "invalid": 0}])
    assert is1_analysis.smoke(folder) == 0
    record["log"][0]["onpolicy_mean"] = 0.06
    write_jsonl(folder / "training.jsonl", [record, {**record, "job": {"run_name": "is1_norelabel2_ETTh1_seed100"}}])
    assert is1_analysis.smoke(folder) == 1


def test_launch_sheet_and_sbatch_files_hold_every_command_and_shards_cover_the_seeds(tmp_path):
    reg = is1_registry.build()
    sheet = (ROOT / "docs" / "IS1_launch.md").read_text()
    blocks = is1_analysis.launch_blocks(reg)
    assert len(blocks) == 4 and all(b["login"] == "login-a" for b in blocks)
    for block in blocks:
        assert block["command"] in sheet
    for table in HORIZON:
        assert is1_analysis.smoke_command("login-a", reg, table) in sheet
    for d in HORIZON:
        assert is1_analysis.pick_command(d, 1) in sheet
    folders = [(b["table"], is1_run.folder_name([b["arm"]], b["prompted"], list(range(s, min(s + 1, b["seeds"][1]) + 1))))
               for b in reg["blocks"] for s in range(b["seeds"][0], b["seeds"][1] + 1, 2)]
    assert len(folders) == len(set(folders))
    # The committed ready-to-submit files equal the generator's output.
    is1_analysis.launch(str(tmp_path / "sbatch"))
    generated = {p.relative_to(tmp_path / "sbatch").as_posix(): p.read_text() for p in (tmp_path / "sbatch").rglob("*") if p.is_file()}
    committed = {p.relative_to(ROOT / "docs" / "is1_sbatch").as_posix(): p.read_text()
                 for p in (ROOT / "docs" / "is1_sbatch").rglob("*") if p.is_file()}
    assert generated == committed
    steps = ["00_adopt.sh", "01_smoke.sbatch", "02_IS-ETTh1.sbatch", "03_MEM-ETTh1.sbatch", "04_IS-ILI.sbatch",
             "05_MEM-ILI.sbatch", "06_picks-ETTh1.sbatch", "07_picks-ILI.sbatch"]
    assert sorted(generated) == sorted(f"{login}/{step}" for login in ("login-a", "login-b") for step in steps)
    assert all("--account=msai635-class" in text for name, text in generated.items() if name.endswith(".sbatch"))
    assert all('set +u; source "$IS1_SETUP"; set -u' in text for text in generated.values())
    assert all(re.search(r"#SBATCH --job-name=is1-[A-Za-z0-9-]*login-[ab]\n", text) or "picks" in name
               for name, text in generated.items() if name.endswith(".sbatch"))
    names = ("soumitra", "diya", "anirudh", "zaratan")  # no person's or cluster's name in a job file
    assert not any(n in text.lower() for text in generated.values() for n in names)


# ----------------------------------------------------------------------------------------------------- adoption


def e4b_record(name: str, seed: int, arm: str, git_hash: str = is1_registry.E4B_COMMIT) -> dict:
    from leaguetst.architect.runner import REVISION

    job = {"run_name": name, "seed": 100 + seed, "dataset": "ETTh1", "code": "v2", "relabel": arm == "league2",
           "rivals": "strength", "steps": 60, "episode_budget": 1500, "item": "E4b", "git_hash": git_hash,
           "revision": REVISION, "backend": "zaratan", "out_dir": f"/scratch/a/{name}"}
    return {"job": job, "adapter": f"/scratch/a/{name}/adapter", "log": [{"relabelling": {"instance_norm": {"False": "False"}}}],
            "episodes": 4, "training_epochs": 4000, "env": {"git_hash": git_hash, "backend": "zaratan"}}


def fake_adapter(source: Path, name: str) -> None:
    from leaguetst.architect.runner import REVISION

    folder = source / "rl-e4b-w1" / "task_0" / "out" / "adapters" / name
    (folder / "adapter").mkdir(parents=True)
    (folder / "adapter" / "adapter_config.json").write_text(json.dumps({"r": 16, "name": name}))
    (folder / "adapter" / "adapter_model.safetensors").write_bytes(name.encode() * 64)
    (folder / "provenance.json").write_text(json.dumps({"backend": "zaratan", "revision": REVISION}))


@pytest.fixture
def adoption(tmp_path, monkeypatch):
    root, source, scratch = tmp_path / "repo", tmp_path / "e4b_adapters", tmp_path / "scratch"
    records = [e4b_record("grpo_league2_ETTh1_seed100", 0, "league2"),
               e4b_record("grpo_league2_ETTh1_seed101", 1, "league2", git_hash="f" * 40)]  # a mismatched record
    write_jsonl(root / "results" / "e4b" / "search" / "ILI_T24" / "s0-1" / "training.jsonl", records)
    for name in ("grpo_league2_ETTh1_seed100", "grpo_league2_ETTh1_seed101"):
        fake_adapter(source, name)
    monkeypatch.setattr(is1_adopt, "ROOT", root)
    monkeypatch.setattr(is1_adopt, "OUT", root / "results" / "is1")
    return root, source, scratch


def test_adopt_records_matches_and_refuses_mismatches(adoption):
    root, source, scratch = adoption
    assert is1_adopt.record(source) == 0
    entries = {e["is1_run_name"]: e for e in json.loads((root / "results" / "is1" / "adopted.json").read_text())["entries"]}
    assert len(entries) == 20 + 10 + 20 + 10
    good, bad = entries["is1_league2_ETTh1_seed100"], entries["is1_league2_ETTh1_seed101"]
    assert good["status"] == "adopted" and len(good["adapter_sha256"]) == 64 and good["e4b_record"]["line"] == 1
    assert good["found_at"].startswith("rl-e4b-w1/") and "/scratch" not in good["found_at"]
    assert bad["status"] == "retrain" and "git_hash" in bad["reason"]
    assert entries["is1_league2_ETTh1_seed102"]["status"] == "retrain"  # no record and no adapter: retrained
    write_jsonl(root / "results" / "is1" / "search" / "ETTh1_T336" / "league2+prompted_s0-1" / "starts.jsonl",
                [{"kind": "search", "run_name": "x", "time": START}])
    with pytest.raises(SystemExit, match="must precede"):  # adopted.json is written before any IS1 deployment
        is1_adopt.record(source)


def test_the_runner_deploys_adopted_seeds_without_training(adoption):
    from leaguetst.architect import runner

    root, source, scratch = adoption
    rows, plan_ = plan(arms=("league2",), prompted=False, seeds=(0, 1))
    adopted_plan = is1_plans.target_plan("ETTh1", ["league2"], [0, 1], False, adapters_root=str(scratch), per_gpu=2,
                                         backend="hpc:login-a", device="cuda", rows=rows, noise=0.0)
    with pytest.raises(SystemExit, match="adopted.json is missing"):
        is1_adopt.check_plan(adopted_plan, root / "results" / "is1")
    is1_adopt.record(source)
    with pytest.raises(SystemExit, match="not exposed"):
        is1_adopt.check_plan(adopted_plan, root / "results" / "is1")
    with pytest.raises(SystemExit, match="inside the git tree"):
        is1_adopt.expose(source, "login-a", root / "adapters")
    assert is1_adopt.expose(source, "login-a", scratch) == 0
    assert is1_adopt.check_plan(adopted_plan, root / "results" / "is1") == ["is1_league2_ETTh1_seed100"]
    trained = []

    def execute(kind, batches):
        for batch in batches:
            if kind == "train":
                trained.extend(j["run_name"] for j in batch)
                yield [{"job": j, "adapter": f"{j['out_dir']}/adapter", "log": []} for j in batch]
            else:
                yield [[{"method": j["method"], "seed": j["seeds"][0], "adapter": j.get("adapter")}] for j in batch]

    out = runner.run_plan(adopted_plan, root / "results" / "is1" / "search" / "ETTh1_T336" / "league2_s0-1", execute)
    assert trained == ["is1_league2_ETTh1_seed101"]  # seed 0 adopted (deployed only), seed 1 retrained
    deployed = [json.loads(x) for p in sorted(out.glob("*_runs.jsonl")) for x in p.read_text().splitlines()]
    assert {r["adapter"] for r in deployed if r["seed"] == 0} == {str(scratch / "is1_league2_ETTh1_seed100" / "adapter")}


def test_preflight_wants_adapters_outside_the_git_tree(tmp_path):
    assert is1_preflight.adapters_problems(None)
    assert is1_preflight.adapters_problems(str(ROOT / "results" / "is1" / "adapters"))
    assert is1_preflight.adapters_problems(str(tmp_path / "scratch")) == []


def test_an_adapter_that_cannot_be_copied_is_retrained(adoption):
    root, source, scratch = adoption
    is1_adopt.record(source)
    adapter = source / "rl-e4b-w1" / "task_0" / "out" / "adapters" / "grpo_league2_ETTh1_seed100" / "adapter"
    (adapter / "adapter_model.safetensors").write_bytes(b"changed after record")  # the copy cannot match its sha256
    is1_adopt.expose(source, "login-a", scratch)
    entry = [e for e in json.loads((root / "results" / "is1" / "adopted.json").read_text())["entries"]
             if e["is1_run_name"] == "is1_league2_ETTh1_seed100"][0]
    assert entry["status"] == "retrain" and "not copied" in entry["reason"]
    assert not (scratch / "is1_league2_ETTh1_seed100").exists()


# Addendum 1 (docs/prereg_IS1.md, 3 Dec 2026): the pick preflight reads nvidia-smi -L's two-line MIG layout.
A100_MIG_SMI = ("GPU 0: NVIDIA A100-SXM4-40GB (UUID: GPU-00000000-0000-0000-0000-000000000000)\n"
                "  MIG 1g.5gb      Device  0: (UUID: MIG-00000000-0000-0000-0000-000000000000)")


def test_preflight_mig_name_is_the_registered_pick_device():
    assert is1_preflight.MIG == is1_registry.PICK_DEVICE["gpu"] == MIG["gpu"]


def test_preflight_accepts_a_1g5gb_slice_as_nvidia_smi_lists_it():
    assert is1_preflight.MIG not in A100_MIG_SMI  # why the registered one-line check stopped every pick task
    assert is1_preflight.smi_shows_mig(A100_MIG_SMI)
    assert is1_preflight.smi_shows_mig(A100_MIG_SMI.replace("      Device  ", " Device "))
    assert is1_preflight.mig_problems(A100_MIG_SMI, MIG["gpu"]) == []


def test_preflight_still_stops_picks_on_any_other_device():
    h100 = "GPU 0: NVIDIA H100 80GB HBM3 (UUID: GPU-1)"
    full_a100 = "GPU 0: NVIDIA A100-SXM4-40GB (UUID: GPU-1)"
    a100_80 = A100_MIG_SMI.replace("A100-SXM4-40GB", "A100-SXM4-80GB")
    bigger_slice = A100_MIG_SMI.replace("MIG 1g.5gb", "MIG 2g.10gb")
    for smi, gpu in [(h100, "NVIDIA H100 80GB HBM3"), (full_a100, "NVIDIA A100-SXM4-40GB"),
                     (a100_80, "NVIDIA A100-SXM4-80GB MIG 1g.10gb"), (bigger_slice, "NVIDIA A100-SXM4-40GB MIG 2g.10gb"),
                     (None, None), ("", "unavailable: no CUDA")]:
        assert is1_preflight.mig_problems(smi, gpu), (smi, gpu)
    assert is1_preflight.mig_problems(A100_MIG_SMI, "NVIDIA H100 80GB HBM3")  # torch must agree too
    assert is1_preflight.mig_problems(h100, MIG["gpu"])  # and nvidia-smi too
