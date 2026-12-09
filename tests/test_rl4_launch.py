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
    assert {p.name for p in SHELL} == {"zaratan.sh", "zaratan_job.sh", "zaratan_stage.sh"}
    assert not list(LAUNCH.glob("nexus_*"))
    for path in SHELL:
        result = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
        assert result.returncode == 0, (path.name, result.stderr)


def run_zaratan(tmp_path, **env):
    tmp_path.mkdir(parents=True, exist_ok=True)
    fake = tmp_path / "zrun"
    fake.write_text('#!/bin/bash\nprintf "%s|" "$@" >> "$ZRUN_LOG"\necho >> "$ZRUN_LOG"\n')
    fake.chmod(0o755)
    base = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "ZRUN": str(fake), "ZRUN_LOG": str(tmp_path / "log"),
            "KILL_DATE": "2999-01-01", "VENUE_CAP_SU": "1000", "WORKTREE": str(REPO), "TASKS": "1",
            "TIME": "02:00:00", "GPU": "a100", "COMMAND": "bash scripts/rl4_launch/zaratan_job.sh x.py --model qwen3-8b"}
    base.update(env)
    result = subprocess.run(["bash", str(LAUNCH / "zaratan.sh")], env=base, capture_output=True, text=True)
    log = (tmp_path / "log").read_text() if (tmp_path / "log").exists() else ""
    return result, log


def test_zaratan_template_allows_every_zrun_gpu_and_refuses_only_what_is_still_forbidden(tmp_path):
    for gpu, rate in (("a100", 48), ("h100", 144), ("mig", 7)):
        result, log = run_zaratan(tmp_path / gpu, GPU=gpu)
        assert result.returncode == 0, result.stderr
        assert f"worst case {2 * rate:.2f} SU" in result.stdout
        args = log.strip().strip("|").split("|")
        assert args[:2] == ["submit", "--agent"] and f"--gpu|{gpu}" in log and "--dry-run|--|bash scripts" in log
    for env in ({"GPU": "v100"}, {"COMMAND": "python x.py --model qwen2.5-1.5b"},
                {"COMMAND": "python scripts/eval_test.py"}, {"COMMAND": "cat results/final/x"},
                {"TASK_FILE": "t.json"}, {"COMMAND": ""}):
        result, log = run_zaratan(tmp_path / "bad", **env)
        assert result.returncode == 2 and "refused" in result.stderr and log == "", env
    result, _ = run_zaratan(tmp_path / "nodate", KILL_DATE="")
    assert result.returncode != 0
    _, log = run_zaratan(tmp_path / "array", TASKS="5", COMMAND="", TASK_FILE="picks/tasks.json", GPU="mig")
    assert "--array|5" in log and "--task-file|picks/tasks.json" in log


def test_the_8b_stages_run_through_the_job_wrapper_with_resume_on_a_persistent_root():
    sys.path.insert(0, str(LAUNCH))
    try:
        import zaratan_8b as Z
    finally:
        sys.path.remove(str(LAUNCH))
    card, name, command = Z.stage(Z.parse(["train", "--arm", "uniform_v3", "--policy-index", "2", "--card", "h100",
                                           "--time", "24:00:00"]))
    assert (card, name) == ("h100", "attempt4-uniform_v3-p2")
    assert command.startswith("bash scripts/rl4_launch/zaratan_job.sh scripts/rl4_launch/train.py grpo")
    assert "--resume" in command and f"--root {Z.RUN_ROOT}" in command and "attempt4" in Z.RUN_ROOT.split("/")
    card, name, command = Z.stage(Z.parse(["smoke", "--card", "a100"]))
    assert (card, name) == ("a100", "attempt4-smoke-a100") and "--card a100" in command
    for flag in ("--group", "--k ", "--budget", "--dtype", "--arm", "--updates", "--tables"):
        assert flag not in command, flag
    with pytest.raises(SystemExit, match="bfloat16"):
        Z.stage(Z.parse(["smoke", "--card", "v100"]))
    with pytest.raises(SystemExit, match="bfloat16"):
        Z.stage(Z.parse(["train", "--arm", "grpo_v3", "--policy-index", "0", "--card", "v100", "--time", "1:00:00"]))
    assert Z.parse(["smoke", "--card", "h100"]).time == Z.SMOKE_TIME == "01:30:00"
    _, _, gate = Z.stage(Z.parse(["gates", "--gate", "g-rl", "--card", "a100", "--time", "02:00:00", "--tables", "16"]))
    assert "scripts/rl4_gates.py g-rl" in gate
    with pytest.raises(SystemExit):
        Z.parse(["train", "--arm", "grpo_v3", "--policy-index", "0", "--card", "a100", "--time", "1:00:00",
                 "--model", "qwen2.5-1.5b"])
    job = (LAUNCH / "zaratan_job.sh").read_text()
    assert "KILL_DATE" in job and "preflight job" in job and "HF_HUB_OFFLINE=1" in job


def test_staged_weights_are_checked_file_by_file(tmp_path):
    import hashlib

    from leaguetst.rl4.llm import models
    from leaguetst.rl4.llm.preflight import main, snapshot_dir, weights_manifest_path, weights_problems

    spec = models.get("qwen3-8b")
    folder = snapshot_dir(tmp_path, spec)
    folder.mkdir(parents=True)
    for name, body in (("config.json", b"{}"), ("model-00001.safetensors", b"weights")):
        (folder / name).write_bytes(body)
    lines = [f"{hashlib.sha256((folder / n).read_bytes()).hexdigest()}  {n}" for n in sorted(os.listdir(folder))]
    weights_manifest_path(tmp_path, spec).write_text("\n".join(lines) + "\n")
    assert weights_problems(tmp_path, "qwen3-8b") == ["config.json is writable", "model-00001.safetensors is writable"]
    for path in folder.iterdir():
        path.chmod(0o444)
    assert weights_problems(tmp_path, "qwen3-8b") == []
    assert main(["job", "--kill-date", "2999-01-01", "--hf-cache", str(tmp_path), "--model", "qwen3-8b"]) == 0
    (folder / "extra.bin").write_bytes(b"x")
    (folder / "extra.bin").chmod(0o444)
    assert weights_problems(tmp_path, "qwen3-8b") == ["unlisted extra.bin"]
    assert main(["job", "--kill-date", "2000-01-01", "--hf-cache", str(tmp_path), "--model", "qwen3-8b"]) == 2
    assert weights_problems(tmp_path / "none", "qwen3-8b")[0].startswith("no manifest")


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
