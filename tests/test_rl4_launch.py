"""Zaratan launch templates (never submitted here), the CPU smoke script and the same-seed rerun comparison."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
LAUNCH = REPO / "scripts" / "rl4_launch"
SHELL = sorted(LAUNCH.glob("*.sh"))


def test_every_shell_template_parses():
    assert {p.name for p in SHELL} == {"zaratan.sh", "zaratan_job.sh", "zaratan_stage.sh", "prepare_checkout.sh"}
    assert not list(LAUNCH.glob("nexus_*"))
    for path in SHELL + [LAUNCH / "attempt4.sbatch"]:
        result = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
        assert result.returncode == 0, (path.name, result.stderr)
    checkout = (LAUNCH / "prepare_checkout.sh").read_text()
    assert "'!/results/' '!/data/' '!/leaguetst/rl4/heldout_fingerprints.json'" in checkout
    assert "checkout_problems" in checkout and "symlink_problems" in checkout and "chmod -R a-w" in checkout
    sbatch = (LAUNCH / "attempt4.sbatch").read_text()
    assert "--account=msai635-class" in sbatch and "rl4/code/$COMMIT" in sbatch and "zrun submit" not in sbatch and "data/trainval" not in sbatch


def run_zaratan(tmp_path, **env):
    tmp_path.mkdir(parents=True, exist_ok=True)
    fake = tmp_path / "zrun"
    fake.write_text('#!/bin/bash\nprintf "%s|" "$@" >> "$ZRUN_LOG"\necho >> "$ZRUN_LOG"\n')
    fake.chmod(0o755)
    base = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "ZRUN": str(fake), "ZRUN_LOG": str(tmp_path / "log"),
            "KILL_DATE": "2999-01-01", "VENUE_CAP_SU": "1000", "WORKTREE": str(REPO), "TASKS": "1",
            "TIME": "02:00:00", "GPU": "mig", "COMMAND": "python scripts/run_local.py --item PICK_V4 --device cuda"}
    base.update(env)
    result = subprocess.run(["bash", str(LAUNCH / "zaratan.sh")], env=base, capture_output=True, text=True)
    log = (tmp_path / "log").read_text() if (tmp_path / "log").exists() else ""
    return result, log


def test_zrun_template_runs_mig_jobs_and_refuses_every_8b_job(tmp_path):
    for gpu, rate in (("mig", 7), ("a100", 48), ("h100", 144)):
        result, log = run_zaratan(tmp_path / gpu, GPU=gpu)
        assert result.returncode == 0, result.stderr
        assert f"worst case {2 * rate:.2f} SU" in result.stdout and f"--gpu|{gpu}" in log and "--dry-run|--|" in log
    for env in ({"GPU": "v100"}, {"COMMAND": "python x.py --model qwen2.5-1.5b"},
                {"COMMAND": "bash scripts/rl4_launch/zaratan_job.sh scripts/rl4_launch/train.py grpo --arm grpo_v3"},
                {"COMMAND": "python scripts/rl4_launch/smoke.py --model qwen3-8b"},
                {"COMMAND": "python scripts/rl4_gates.py g-id"}, {"COMMAND": "python scripts/eval_test.py"},
                {"COMMAND": "cat results/final/x"}, {"TASK_FILE": "t.json"}, {"COMMAND": ""}):
        result, log = run_zaratan(tmp_path / "bad", **env)
        assert result.returncode == 2 and "refused" in result.stderr and log == "", env
    _, log = run_zaratan(tmp_path / "array", TASKS="5", COMMAND="", TASK_FILE="picks/tasks.json")
    assert "--array|5" in log and "--task-file|picks/tasks.json" in log


def launcher():
    sys.path.insert(0, str(LAUNCH))
    try:
        import zaratan_8b
    finally:
        sys.path.remove(str(LAUNCH))
    return zaratan_8b


SHA = "a" * 40
A42M = {"C_train": 5000.0, "cards": {"sft": "a100", "train": "h100", "gate": "a100"}}


def booking(name, su=48.0):
    return {"event": "external", "layout": "attempt4-sparse-checkout", "name": name, "worst_su": su}


def test_8b_jobs_run_from_the_sparse_checkout_and_book_through_zrun():
    Z = launcher()
    args = Z.parse(["smoke", "--card", "a100", "--commit", SHA])
    job = Z.plan(args, [], 0, 500.0, None)
    assert job["card"] == "a100" and job["worst_su"] == pytest.approx(72.0) and job["name"] == "attempt4-smoke-a100-l0"
    assert job["sbatch"][-1].endswith(f"rl4/code/{SHA}/scripts/rl4_launch/attempt4.sbatch")
    assert "--gres=gpu:a100:1" in job["sbatch"] and "--time=01:30:00" in job["sbatch"]
    assert job["book"][:2] == ["book", "--agent"] and "attempt4-sparse-checkout" in job["book"]
    export = next(x for x in job["sbatch"] if x.startswith("--export="))
    assert "STAGE=scripts/rl4_launch/smoke.py" in export and "GROUP_FREE_GB" not in export
    for bad, why in ((["smoke", "--card", "v100"], "bfloat16"), (["smoke", "--card", "a100", "--time", "02:00:00"], "01:30:00")):
        with pytest.raises(SystemExit, match=why):
            Z.plan(Z.parse(bad + ["--commit", SHA]), [], 0, 500.0, None)
    with pytest.raises(SystemExit, match="not positive"):
        Z.plan(args, [], 0, 0.0, None)


def test_8b_launcher_caps_jobs_at_c_train_four_at_once_in_w5_order_on_a42m_cards():
    Z = launcher()
    assert Z.start_order()[:6] == [("grpo_v3", 0), ("grpo_v3", 1), ("league_v3", 0), ("uniform_v3", 0),
                                   ("shuffled_v3", 0), ("grpo_v3", 2)]
    assert len(Z.start_order()) == 5 + 5 + 5 + 3 and len(Z.start_order(uniform=3, shuffled=0)) == 13

    def train(arm, i, card=None):
        argv = ["train", "--arm", arm, "--policy-index", str(i), "--time", "24:00:00", "--commit", SHA] + (["--card", card] if card else [])
        return Z.parse(argv)

    with pytest.raises(SystemExit, match="A42-M"):
        Z.plan(train("grpo_v3", 0), [], 0, None, None)
    job = Z.plan(train("grpo_v3", 0), [], 0, None, A42M)
    assert job["card"] == "h100" and job["worst_su"] == pytest.approx(144 * 24)
    writes = lambda j: next(x for x in j["sbatch"] if x.startswith("--export=")).split("WORST_WRITES_GB=")[1]
    assert writes(job) == "3.0"
    assert writes(Z.plan(train("grpo_v3", 0), [], 0, None, {**A42M, "worst_writes_gb": {"train": 7.5}})) == "7.5"
    with pytest.raises(SystemExit, match="A42-M fixed"):
        Z.plan(train("grpo_v3", 0, card="a100"), [], 0, None, A42M)
    with pytest.raises(SystemExit, match="start order"):
        Z.plan(train("league_v3", 0), [booking("attempt4-grpo_v3-p0-l0")], 0, None, A42M)
    with pytest.raises(SystemExit, match="G-RL"):
        Z.plan(train("grpo_v3", 1), [booking("attempt4-grpo_v3-p0-l0")], 0, None, {**A42M, "C_train": 1e6})
    order_ok = Z.plan(train("grpo_v3", 1), [booking("attempt4-grpo_v3-p0-l0")], 0, None, {**A42M, "C_train": 1e6},
                      grl={"passed": True})
    assert order_ok["name"] == "attempt4-grpo_v3-p1-l0"
    resumed = Z.plan(train("grpo_v3", 0), [booking("attempt4-grpo_v3-p0-l0")], 0, None, {**A42M, "C_train": 1e6})
    assert resumed["name"] == "attempt4-grpo_v3-p0-l1"
    with pytest.raises(SystemExit, match="at most 4"):
        Z.plan(train("grpo_v3", 0), [], 4, None, A42M)
    with pytest.raises(SystemExit, match="C_train"):
        Z.plan(train("grpo_v3", 0), [booking("attempt4-grpo_v3-p0-l0", 3456.0)], 0, None, {**A42M, "C_train": 5000.0})


def test_the_8b_job_pre_flight(tmp_path, monkeypatch):
    import hashlib

    from leaguetst.rl4.llm import models
    from leaguetst.rl4.llm import preflight as PF

    spec = models.get("qwen3-8b")
    folder = PF.snapshot_dir(tmp_path, spec)
    folder.mkdir(parents=True)
    (folder / "model.safetensors").write_bytes(b"weights")
    digest = hashlib.sha256(b"weights").hexdigest()
    PF.weights_manifest_path(tmp_path, spec).write_text(f"{digest}  model.safetensors\n")
    (folder / "model.safetensors").chmod(0o444)
    assert PF.weights_problems(tmp_path, "qwen3-8b") == []
    published = tmp_path / "weights_sha256.json"
    assert PF.published_problems(tmp_path, "qwen3-8b", published)[0].startswith("no published")
    published.write_text(json.dumps({f"{spec.hf_id}@{spec.revision}": {"model.safetensors": digest}}))
    assert PF.published_problems(tmp_path, "qwen3-8b", published) == []
    published.write_text(json.dumps({f"{spec.hf_id}@{spec.revision}": {"model.safetensors": "0" * 64}}))
    assert PF.published_problems(tmp_path, "qwen3-8b", published)
    hits = PF.forbidden_mentions(["--rows", "/scratch/x/leaguetst/data/trainval/a.csv", "--root", "/s/leaguetst/rl4/attempt4"],
                                 {"PYTHONPATH": "/s/leaguetst/rl4/code/abc", "BAD": "/s/leaguetst/runs/rl/job",
                                  "LEAGUETST_FIREWALL_ROOTS": "/s/leaguetst/data", "R": "../results/ledger.jsonl",
                                  "Z": "/s/leaguetst/code/branch-sha"}, later_roots=["/s/later"])
    assert hits == ["argument '/scratch/x/leaguetst/data/trainval/a.csv'", "environment BAD", "environment R",
                    "environment Z"]
    assert PF.forbidden_mentions(["/s/later/x"], {}, ["/s/later"])
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text("x = 1\n")
    for cmd in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "c"]):
        subprocess.run(["git", "-C", str(repo), *cmd], check=True, capture_output=True)
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert PF.clean_tree_problems(repo, head) == []
    (repo / "a.py").write_text("x = 2\n")
    assert PF.clean_tree_problems(repo, head) == ["the checkout has local changes"]
    assert PF.clean_tree_problems(repo, "f" * 40)[0].startswith("the checkout is not at")
    env = {"LEAGUETST_GIT_HASH": head}
    problems = PF.job_problems(["x.py"], env, str(tmp_path), "qwen3-8b", group_free_gb=6.0, worst_writes_gb=2.0,
                               root=repo)
    assert any("group quota" in p for p in problems) and any("published" in p for p in problems)


def test_requirements_pin_the_gpu_and_claude_stacks():
    gpu = (REPO / "requirements-rl4-gpu.txt").read_text()
    for pin in ("vllm==0.34.0", "torch==2.14.0", "transformers==5.22.2", "peft==0.22.0"):
        assert pin in gpu
    assert "anthropic==2.17.0" in (REPO / "requirements-claude.txt").read_text()


def smoke_module():
    sys.path.insert(0, str(LAUNCH))
    try:
        import smoke
    finally:
        sys.path.remove(str(LAUNCH))
    return smoke


def test_cpu_g_s_smoke_runs_every_part_and_writes_its_measure(tmp_path, monkeypatch):
    """The tiny random model never writes a valid answer, so its policy gets the integration test's fallback proposer
    (completions and log-probabilities stay the model's own) and the update pass runs."""
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    from test_rl4_integration import FallbackPolicy

    smoke = smoke_module()
    real_build = smoke.build

    def build(*a, **k):
        tok, model, policy = real_build(*a, **k)
        policy.__class__ = FallbackPolicy
        return tok, model, policy

    monkeypatch.setattr(smoke, "build", build)
    out = tmp_path / "attempt4" / "smoke" / "tiny"
    kwargs = {"space": {"a": [0, 1, 2], "b": [0, 1, 2], "c": [0, 1]}, "prior": {"seeds": [1, 2], "epochs": [10, 30]}}
    report = smoke.main(["--model", "tiny", "--backend", "hf", "--device", "cpu", "--group", "2", "--budget", "4",
                         "--reasoning", "6", "--cap", "30", "--sft-rows", "12", "--deploy-searches", "2",
                         "--v-searches", "2", "--h-searches", "1", "--h-lookups", "10",
                         "--core-kwargs", json.dumps(kwargs), "--out", str(out)])
    measure = (out / "measure.json").read_bytes()
    assert hashlib.sha256(measure).hexdigest() == report["measure_sha256"]
    body = json.loads(measure)
    for key in ("t_G_rollout2", "t_G_group", "t_L_rollout2", "t_L_group", "t_D", "t_V", "t_H", "t_F"):
        assert body[key] > 0, key
    assert body["dtype"] == "bfloat16" and body["bf16_supported"] is None and body["r"] is None
    assert body["league_pool"] == ["snap0000", "fresh1", "fresh2"] and body["sizes"]["tables"] == 2
    assert set(body["passed_parts"]) == {"a_every_part", "b_gap", "c_memory"} and body["passed"]
    assert "parse_failure_rate" in body["descriptive"]
    league = [json.loads(x) for x in (out / "league_v3" / "p0" / "league.jsonl").read_text().splitlines()]
    assert league[0]["snapshot"] == "snap0000"
    with pytest.raises(SystemExit):
        smoke.parse(["--model", "qwen3-8b", "--group", "2", "--out", "x"])


TINY_SMOKE = ["--model", "tiny", "--backend", "hf", "--device", "cpu", "--group", "2", "--budget", "4", "--reasoning",
              "6", "--cap", "30", "--sft-rows", "12", "--deploy-searches", "2", "--v-searches", "2", "--h-searches", "1",
              "--h-lookups", "10", "--core-kwargs",
              json.dumps({"space": {"a": [0, 1, 2], "b": [0, 1, 2], "c": [0, 1]},
                          "prior": {"seeds": [1, 2], "epochs": [10, 30]}})]


def tiny_smoke(monkeypatch):
    """The smoke module with the tiny model's policy swapped for the integration test's fallback proposer."""
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    from test_rl4_integration import FallbackPolicy

    smoke = smoke_module()
    real_build = smoke.build

    def build(*a, **k):
        tok, model, policy = real_build(*a, **k)
        policy.__class__ = FallbackPolicy
        return tok, model, policy

    monkeypatch.setattr(smoke, "build", build)
    return smoke


def test_smoke_records_a_gap_above_the_limit_as_b_failed(tmp_path, monkeypatch):
    """A42.13 row 2: a sampler/trainer gap above 0.05 (the trainer's MismatchStop) is criterion (b) failed in
    measure.json, so the card is not eligible; it is not a software error. The limit is pushed below the tiny model's
    measured gap."""
    from dataclasses import replace

    smoke = tiny_smoke(monkeypatch)
    real = smoke.TrainConfig.from_preset
    monkeypatch.setattr(smoke.TrainConfig, "from_preset", lambda *a, **k: replace(real(*a, **k), mismatch_limit=-1.0))
    out = tmp_path / "attempt4" / "smoke" / "tiny"
    report = smoke.main(TINY_SMOKE + ["--out", str(out)])
    body = json.loads((out / "measure.json").read_bytes())
    assert hashlib.sha256((out / "measure.json").read_bytes()).hexdigest() == report["measure_sha256"]
    assert body["failure"]["criterion"] == "b" and body["failure"]["part"] == "update grpo_v3"
    assert body["failure"]["gap"] is not None and body["failure"]["gap"] > -1.0
    assert body["passed_parts"] == {"a_every_part": False, "b_gap": False, "c_memory": True} and not body["passed"]


def test_smoke_records_a_device_out_of_memory_as_c_failed(tmp_path, monkeypatch):
    """A device out-of-memory error in a part is criterion (c) failed in measure.json; any other error is a software
    error and writes no measure.json."""
    import torch

    import leaguetst.rl4.arena as arena

    smoke = tiny_smoke(monkeypatch)

    def oom(*a, **k):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")

    monkeypatch.setattr(arena, "run_arena", oom)
    out = tmp_path / "attempt4" / "smoke" / "tiny"
    report = smoke.main(TINY_SMOKE + ["--out", str(out)])
    body = json.loads((out / "measure.json").read_bytes())
    assert report["measure_sha256"] == hashlib.sha256((out / "measure.json").read_bytes()).hexdigest()
    assert body["failure"]["criterion"] == "c" and body["failure"]["part"] == "t_D"
    assert body["passed_parts"] == {"a_every_part": False, "b_gap": True, "c_memory": False} and not body["passed"]
    assert smoke.out_of_memory(ValueError("No available memory for the cache blocks. Try increasing ..."))
    assert not smoke.out_of_memory(RuntimeError("shape mismatch"))

    def broken(*a, **k):
        raise KeyError("a software error")

    monkeypatch.setattr(arena, "run_arena", broken)
    with pytest.raises(KeyError):
        smoke.main(TINY_SMOKE + ["--out", str(tmp_path / "attempt4" / "broken")])
    assert not (tmp_path / "attempt4" / "broken" / "measure.json").exists()


def test_smoke_refuses_a_card_without_bfloat16_and_reads_the_billed_rate(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    smoke = smoke_module()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert smoke.bf16_supported("cuda") is False and smoke.bf16_supported("cpu") is None
    with pytest.raises(SystemExit, match="bfloat16"):
        smoke.main(["--model", "tiny", "--backend", "hf", "--device", "cuda", "--out", str(tmp_path / "attempt4")])
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "sacct").write_text("#!/bin/bash\necho 'billing=48,cpu=16,gres/gpu=1,mem=64G,node=1'\n")
    (fake / "sacct").chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    assert smoke.billed_rate("123") == 48.0
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    assert smoke.billed_rate() is None


def test_no_registered_launch_can_select_the_continuity_model():
    sys.path.insert(0, str(LAUNCH))
    try:
        import smoke
        import train
    finally:
        sys.path.remove(str(LAUNCH))
    from leaguetst.rl4.llm import models

    assert models.CONTINUITY not in models.REGISTERED and models.REGISTERED == (models.MAIN, models.FALLBACK)
    with pytest.raises(SystemExit):
        train.parse(["grpo", "--arm", "grpo_v3", "--policy-index", "0", "--root", "x", "--model", models.CONTINUITY])
    with pytest.raises(SystemExit):
        train.parse(["sft", "--student", "0", "--rows", "r", "--root", "x", "--model", models.CONTINUITY])
    with pytest.raises(SystemExit):
        smoke.parse(["--model", models.CONTINUITY, "--out", "x"])
    assert train.parse(["grpo", "--arm", "grpo_v3", "--policy-index", "0", "--root", "x"]).model == models.MAIN
    for path in SHELL:
        assert models.CONTINUITY not in path.read_text() or "refused" in path.read_text(), path.name


def test_train_resumes_by_flag():
    sys.path.insert(0, str(LAUNCH))
    try:
        import train
    finally:
        sys.path.remove(str(LAUNCH))
    args = train.parse(["grpo", "--arm", "uniform_v3", "--policy-index", "1", "--root", "x", "--resume"])
    assert args.resume and not train.parse(["grpo", "--arm", "grpo_v3", "--policy-index", "0", "--root", "x"]).resume


def test_rerun_comparison_reports_the_spread(tmp_path):
    sys.path.insert(0, str(LAUNCH))
    try:
        import train
    finally:
        sys.path.remove(str(LAUNCH))
    root = tmp_path / "attempt4"
    for folder, values, digest in (("p1", [0.5, 0.6], "aaa"), ("p1_rerun1", [0.52, 0.6], "aaa")):
        out = root / "grpo_v3" / folder
        (out / "checkpoints" / "update_0010").mkdir(parents=True)
        (out / "checkpoints" / "update_0010" / "checkpoint.json").write_text(json.dumps({"adapter_sha256": digest}))
        (out / "eval.jsonl").write_text("".join(json.dumps({"update": 10 * (i + 1), "validation_return": v}) + "\n"
                                                for i, v in enumerate(values)))
        (out / "updates.jsonl").write_text(json.dumps({"update": 0, "return_mean": values[0]}) + "\n")
    report = train.main(["compare", "--root", str(root), "--arm", "grpo_v3", "--policy-index", "1", "--tag", "rerun1"])
    assert report["evals_compared"] == 2 and report["validation_gap_max"] == pytest.approx(0.02)
    assert report["identical_adapters"] == {"update_0010": True}
    assert (root / "grpo_v3" / "p1" / "compare_rerun1.json").exists()


def test_train_entry_refuses_an_unregistered_update_count(tmp_path, monkeypatch):
    """B8 through train.py's own path: --updates rewrites the preset before the core is built, and the contract still
    compares with the arm's registered preset (150, or the ladder's 100)."""
    pytest.importorskip("peft")
    sys.path.insert(0, str(LAUNCH))
    try:
        import train
    finally:
        sys.path.remove(str(LAUNCH))
    from leaguetst.rl4.llm import artifacts, models
    from leaguetst.rl4.llm.policy import attach_adapter

    root = tmp_path / "attempt4"
    student = artifacts.sft_dir(root, 0)
    student.mkdir(parents=True)
    (student / "checkpoint.json").write_text(json.dumps({"adapter_sha256": "0" * 64}))
    monkeypatch.setattr(artifacts, "verify_checkpoint", lambda folder: True)

    def build(model_key, backend, device, prompt, decode, **kw):
        from leaguetst.rl4.llm.generate import Generator, HFBackend
        from leaguetst.rl4.llm.policy import LLMPolicy

        tok, base = models.tiny()
        model = attach_adapter(base, models.get("qwen3-8b"), "policy", r=32, alpha=64)
        policy = LLMPolicy("p", Generator(HFBackend(tok, model), decode), prompt, {}, "policy", kw.get("feasible"))
        return tok, model, policy

    import leaguetst.rl4.llm.stack as stack
    from leaguetst.rl4.llm.trainer import GRPOTrainer

    monkeypatch.setattr(stack, "build", build)
    monkeypatch.setattr(GRPOTrainer, "run", lambda self, resume=False: {"started": self.cfg.updates})
    bundle = training_bundle(tmp_path, monkeypatch)

    def argv(updates, *extra):
        return ["grpo", "--arm", "grpo_v3", "--policy-index", "0", "--root", str(root), "--device", "cpu",
                "--backend", "hf", "--updates", updates, *extra]

    with pytest.raises(ValueError, match="updates 37"):
        train.run_grpo(train.parse(argv("37", "--bundle", str(bundle))))
    assert train.run_grpo(train.parse(argv("100", "--bundle", str(bundle)))) == {"started": 100}
    with pytest.raises(SystemExit, match="--bundle"):
        train.run_grpo(train.parse(argv("100")))
    for flag in ("--core", "--core-kwargs", "--objective"):
        with pytest.raises(SystemExit):
            train.parse(argv("100", "--bundle", str(bundle), flag, "x"))
    import leaguetst.rl4.core as core_module

    real = core_module.make_core
    monkeypatch.setattr(core_module, "make_core", lambda preset, **k: real(preset, **{**k, "bundle": None}))
    with pytest.raises(ValueError, match="training bundle's guard record"):
        train.run_grpo(train.parse(argv("100", "--bundle", str(bundle))))


def training_bundle(tmp_path, monkeypatch):
    """A training bundle with a guard record written by the bundle builder and its committed manifest (the
    builder's fingerprints are a synthetic stand-in for the committed file's)."""
    sys.path.insert(0, str(REPO / "tests"))
    from rl4_fixtures import fixture_allowlist, heldout_like

    from leaguetst.rl4 import guard as G

    monkeypatch.setattr(G, "load_fingerprints", lambda *a, **k: [G.build_fingerprint("ETTh1_T336", heldout_like())])
    bundle = tmp_path / "bundle"
    G.build_bundle_record([], bundle, fixture_allowlist())
    manifest = tmp_path / "training_bundle_manifest.json"
    G.write_bundle_files_manifest(bundle, manifest)
    monkeypatch.setattr(G, "BUNDLE_MANIFEST", manifest)
    return bundle


def test_registered_launches_refuse_unregistered_sft_and_reasoning_settings():
    sys.path.insert(0, str(LAUNCH))
    try:
        import smoke
        import train
    finally:
        sys.path.remove(str(LAUNCH))
    with pytest.raises(SystemExit):
        smoke.parse(["--model", "qwen3-8b", "--reasoning", "64", "--out", "x"])
    for extra in (["--lr", "2e-4"], ["--epochs", "3"], ["--keep-fraction", "0.7"], ["--reasoning", "64"],
                  ["--encoding", "index"]):
        args = train.parse(["sft", "--student", "0", "--rows", "r", "--root", "x", *extra])
        with pytest.raises(SystemExit, match="A42.6"):
            train.run_sft(args)
    with pytest.raises(SystemExit, match="trains at seed 1"):
        train.run_sft(train.parse(["sft", "--student", "1", "--seed", "0", "--rows", "r", "--root", "x"]))
    stack_doc = (REPO / "leaguetst" / "rl4" / "llm" / "stack.py").read_text()
    assert "float16 on a card" not in stack_doc and "bfloat16" in stack_doc


def test_smoke_fails_without_an_update_pass_or_a_measured_gap():
    smoke = smoke_module()
    parts = {k: 1.0 for k in ("t_G_rollout2", "t_G_group", "t_L_rollout2", "t_L_group", "t_D", "t_V", "t_H", "t_F")}
    good = {"groups_kept": 2, "mismatch": {"mean": 0.01}}
    ok = smoke.criteria({"grpo_v3": good, "league_v3": good}, parts, {"peak_within_card": True})
    assert all(ok.values())
    flat = {"groups_kept": 0, "no_update": True}
    out = smoke.criteria({"grpo_v3": good, "league_v3": flat}, parts, {"peak_within_card": True})
    assert not out["a_every_part"] and not out["b_gap"]
    assert not smoke.criteria({"grpo_v3": good, "league_v3": good}, {**parts, "t_L_group": 0.0}, {})["a_every_part"]
    assert not smoke.criteria({"grpo_v3": good, "league_v3": {"groups_kept": 1, "mismatch": {"mean": 0.2}}}, parts,
                              {})["b_gap"]
    assert not smoke.criteria({"grpo_v3": good, "league_v3": good}, parts, {"peak_within_card": False})["c_memory"]


def test_bookings_count_smokes_once_and_finished_jobs_at_their_spend():
    Z = launcher()

    def smoke(card):
        return Z.parse(["smoke", "--card", card, "--commit", SHA])

    a100 = {"failed_b": True, "failed_c": False, "ladder": {"passed": False, "rows": []}}
    with pytest.raises(SystemExit, match="A100 smoke runs first"):
        Z.plan(smoke("h100"), [], 0, 1000.0, None, a100=a100)
    events = [booking("attempt4-smoke-a100-l0", 72.0)]
    with pytest.raises(SystemExit, match="could not be changed"):
        Z.plan(smoke("h100"), events, 0, 1000.0, None, a100={**a100, "failed_b": False,
                                                              "ladder": {"passed": True, "rows": [{"su_gpu": 900.0}]}})
    job = Z.plan(smoke("h100"), events, 0, 250.0, None, a100=a100)
    assert job["worst_su"] == pytest.approx(216.0) and job["booked_su"] == 0.0
    train = Z.parse(["train", "--arm", "grpo_v3", "--policy-index", "0", "--time", "24:00:00", "--commit", SHA])
    finished = events + [booking("attempt4-grpo_v3-p0-l0", 3456.0)]
    job = Z.plan(train, finished, 0, None, A42M, committed={"attempt4-grpo_v3-p0-l0": 1000.0})
    assert job["booked_su"] == pytest.approx(1000.0) and job["name"] == "attempt4-grpo_v3-p0-l1"
    export = next(x for x in job["sbatch"] if x.startswith("--export="))
    assert "LEAGUETST_FIREWALL_TAG=attempt4-grpo_v3-p0" in export


def test_the_grl_record_must_be_rl4_gates_output_committed_unchanged(tmp_path, monkeypatch):
    Z = launcher()
    good = {"gate": "G-RL", "p0_minus_s0": {"passed": True}, "real_minus_permuted": {"passed": True}, "passed": True,
            "git_hash": "a" * 40, "venue": "zaratan:a100", "tables": 16, "search_seeds": [900, 901, 902, 903]}
    path = tmp_path / "g-rl_grpo_v3.json"
    for bad, why in (({"passed": True}, "not a scripts/rl4_gates.py g-rl record"),
                     ({**good, "git_hash": "dirty"}, "not a scripts/rl4_gates.py g-rl record"),
                     ({**good, "real_minus_permuted": {"passed": False}}, "disagrees")):
        path.write_text(json.dumps(bad))
        with pytest.raises(SystemExit, match=why):
            Z.grl_record(path)
    path.write_text(json.dumps(good))
    with pytest.raises(SystemExit, match="committed"):
        Z.grl_record(path)
    monkeypatch.setattr(Z, "committed_unchanged", lambda p: True)
    assert Z.grl_record(path)["passed"] is True


def test_fetch_copies_verifies_and_only_then_deletes(tmp_path):
    import shutil

    sys.path.insert(0, str(LAUNCH))
    try:
        import fetch_checkpoints as F
    finally:
        sys.path.remove(str(LAUNCH))
    from leaguetst.rl4.llm import artifacts

    remote = tmp_path / "remote"
    policy = remote / "grpo_v3" / "p0"
    for u in (10, 20, 30, 40, 50):
        folder = policy / "checkpoints" / f"update_{u:04d}" / "adapter"
        folder.mkdir(parents=True)
        (folder / "adapter_config.json").write_text(json.dumps({"u": u}))
        files, combined = artifacts.tree_digests(folder)
        (folder.parent / "checkpoint.json").write_text(json.dumps({"files": files, "adapter_sha256": combined}))
    (policy / "summary.json").write_text(json.dumps({"updates": 50}))

    def ssh(command):
        return subprocess.run(command, shell=True, capture_output=True, text=True).stdout

    def copy(src, dst):
        shutil.copytree(src, dst)

    assert F.prunable("grpo_v3", 0, ["update_0010", "update_0040", "update_0050"], 50) == ["update_0010"]
    out = F.fetch("grpo_v3", 0, tmp_path / "mac", ssh, copy, delete=True, remote_root=str(remote), job_active=False)
    assert out["copied"] == out["deleted"] == ["update_0010", "update_0020", "update_0030"]
    assert sorted(p.name for p in (policy / "checkpoints").iterdir()) == ["update_0040", "update_0050"]
    bad = remote / "league_v3" / "p1" / "checkpoints" / "update_0010"
    (bad / "adapter").mkdir(parents=True)
    (bad / "adapter" / "adapter_config.json").write_text("{}")
    (bad / "checkpoint.json").write_text(json.dumps({"files": {"adapter_config.json": "0" * 64},
                                                     "adapter_sha256": "0" * 64}))
    (bad.parent / "update_0020" / "adapter").mkdir(parents=True)
    with pytest.raises(SystemExit, match="nothing deleted"):
        F.fetch("league_v3", 1, tmp_path / "mac2", ssh, copy, delete=True, remote_root=str(remote), job_active=False)
    assert bad.exists()


def test_fetch_keeps_a_snapshot_newer_than_the_logged_pool_and_waits_for_the_job(tmp_path):
    """Confirmation F1, the verifier's fake scratch: snapshots 0 to 100, league.jsonl's last row still the pool of 20
    to 90 (snapshot_0100 saved, its row not yet written). Only 0 and 10 go; nothing is fetched while the policy's job
    is queued or running, or when a deleting run cannot tell."""
    import shutil

    sys.path.insert(0, str(LAUNCH))
    try:
        import fetch_checkpoints as F
    finally:
        sys.path.remove(str(LAUNCH))
    from leaguetst.rl4.llm import artifacts

    policy = tmp_path / "remote" / "league_v3" / "p0"
    for u in range(0, 110, 10):
        folder = policy / "league" / f"snapshot_{u:04d}"
        folder.mkdir(parents=True)
        (folder / "adapter_config.json").write_text(json.dumps({"u": u}))
        artifacts.record_snapshot(folder)
    (policy / "league.jsonl").write_text(json.dumps({"update": 90, "pool": [f"snap{u:04d}" for u in range(20, 100, 10)]})
                                         + "\n")

    def ssh(command):
        return subprocess.run(command, shell=True, capture_output=True, text=True).stdout

    def copy(src, dst):
        shutil.copytree(src, dst)

    remote = str(tmp_path / "remote")
    for active in (True, None):
        with pytest.raises(SystemExit, match="queued or running"):
            F.fetch("league_v3", 0, tmp_path / "mac", ssh, copy, delete=True, remote_root=remote, job_active=active)
    assert len([p for p in (policy / "league").iterdir() if p.is_dir()]) == 11
    out = F.fetch("league_v3", 0, tmp_path / "mac", ssh, copy, delete=True, remote_root=remote, job_active=False)
    assert out["deleted"] == ["league/snapshot_0000", "league/snapshot_0010"]
    left = sorted(p.name for p in (policy / "league").iterdir() if p.is_dir())
    assert left == [f"snapshot_{u:04d}" for u in range(20, 110, 10)]
    assert F.dropped_snapshots(["snapshot_0000", "snapshot_0100"], ["fresh1"]) == []
    events = [{"event": "external", "name": "attempt4-league_v3-p0-l0"}, {"event": "external",
                                                                         "name": "attempt4-league_v3-p0-l1"},
              {"event": "external", "name": "attempt4-league_v3-p1-l0"}]
    assert F.policy_active("league_v3", 0, events, {"attempt4-league_v3-p0-l0": {"done": True}})
    assert not F.policy_active("league_v3", 0, events, {"attempt4-league_v3-p0-l0": {"done": True},
                                                         "attempt4-league_v3-p0-l1": {"done": True}})
    assert not F.policy_active("league_v3", 2, events, {})


def test_the_job_reads_the_group_quota_when_it_starts(tmp_path, monkeypatch):
    from leaguetst.rl4.llm import preflight as PF

    def fake(name, rows):
        path = tmp_path / name
        path.write_text("#!/bin/bash\n" + "".join(f"echo '{row}'\n" for row in rows))
        path.chmod(0o755)
        return str(path)

    head = ["      user/group     ||           size          ||    chunk files    ",
            "     name     |  id  ||    used    |    hard    ||  used   |  hard   ",
            "--------------|------||------------|------------||---------|---------"]
    report = fake("beegfs-ctl", head + ["    zt-msai635|  4321||   67.63 GiB|   93.13 GiB||   190000|  1200000"])
    free_gb, free_files = PF.group_quota(f"{report} --getquota --gid zt-msai635")
    assert free_gb == pytest.approx(25.5) and free_files == 1_010_000
    monkeypatch.setenv("LEAGUETST_QUOTA_CMD", report)
    assert PF.group_quota()[0] == pytest.approx(25.5)
    near = fake("near", head + ["    zt-msai635|  4321||  512.00 MiB|    1.00 TiB||   1195000|  1200000",
                                "zt-msai635-other|  1||    0 B|    1 GiB||  0|unlimited"])
    assert PF.group_quota(near) == (pytest.approx(1023.5), 5000)
    assert PF.group_quota(fake("open", head + ["zt-msai635|1||0 B|1 GiB||0|unlimited"]))[1] == float("inf")
    for name, rows in (("empty", ["nothing"]), ("other", head + ["zt-msml612|1||1 GiB|2 GiB||0|1"])):
        with pytest.raises(PF.PreflightError, match="no zt-msai635 line"):
            PF.group_quota(fake(name, rows))
    with pytest.raises(PF.PreflightError, match="failed"):
        PF.group_quota(str(tmp_path / "missing-command"))
    job = (LAUNCH / "zaratan_job.sh").read_text()
    assert "GROUP_FREE_GB" not in job and "--group-free-gb" not in job
    assert "--group-free-gb" not in (LAUNCH / "zaratan_8b.py").read_text()
