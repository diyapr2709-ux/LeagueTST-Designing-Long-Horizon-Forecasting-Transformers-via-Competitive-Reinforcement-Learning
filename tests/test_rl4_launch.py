"""Launch templates (never submitted here), the CPU smoke script and the same-seed rerun comparison."""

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
NEXUS = sorted(LAUNCH.glob("nexus_*.sbatch"))


def sbatch(path):
    return dict(re.findall(r"^#SBATCH --([a-z-]+)=(\S+)", path.read_text(), re.MULTILINE))


def test_every_shell_template_parses():
    for path in sorted(LAUNCH.glob("*.sh")) + NEXUS:
        result = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
        assert result.returncode == 0, (path.name, result.stderr)


def test_nexus_templates_use_the_approved_venue_and_at_most_four_gpus():
    assert {p.name for p in NEXUS} == {"nexus_env.sbatch", "nexus_smoke.sbatch", "nexus_sft.sbatch",
                                       "nexus_train.sbatch"}
    for path in NEXUS:
        opts = sbatch(path)
        assert opts["partition"] == "tron" and opts["account"] == "nexus" and opts["qos"] == "default", path.name
        assert opts["output"].startswith("/fs/nexus-scratch/diyapr/"), path.name
        gpus = int(opts["gres"].split(":")[-1])
        assert opts["gres"].split(":")[1] in ("rtxa6000", "rtxa5000") and gpus == 1, path.name
        if "array" in opts:
            assert int(opts["array"].split("%")[1]) * gpus <= 4, path.name
        text = path.read_text().lower()
        assert "h100" not in text and "a100" not in text and "zaratan" not in text, path.name
    assert sbatch(LAUNCH / "nexus_train.sbatch")["array"] == "0-4%4"
    assert sbatch(LAUNCH / "nexus_sft.sbatch")["array"] == "0-4%4"


def test_jobs_need_a_kill_date_a_cap_and_a_clean_checkout():
    common = (LAUNCH / "nexus_common.sh").read_text()
    for name in ("KILL_DATE", "VENUE_CAP_GPU_HOURS", "COMMIT", "GPUS", "JOB_HOURS"):
        assert f': "${{{name}:?' in common
    assert "preflight check --root" in common and "trap settle_usage EXIT" in common
    assert "LEAGUETST_GIT_HASH=$COMMIT" in common and "LEAGUETST_VENUE=" in common
    assert "HF_HUB_OFFLINE=1" in common and "OUT=$RL4/attempt4" in common
    for path in NEXUS[1:]:
        text = path.read_text()
        if path.name != "nexus_env.sbatch":
            assert "nexus_common.sh" in text and re.search(r"^JOB_HOURS=\d+", text, re.MULTILINE)
            hours = int(re.search(r"^JOB_HOURS=(\d+)", text, re.MULTILINE).group(1))
            limit = sbatch(path)["time"]
            days, _, clock = limit.rpartition("-")
            assert hours == int(days or 0) * 24 + int(clock.split(":")[0]), path.name
    checkout = (LAUNCH / "prepare_checkout.sh").read_text()
    assert "'!/results/' '!/data/'" in checkout and "checkout_problems" in checkout
    train = (LAUNCH / "nexus_train.sbatch").read_text()
    assert "RERUN_TAG" in train and "compare" in train and "results/search" not in train


def run_zaratan(tmp_path, **env):
    fake = tmp_path / "zrun"
    fake.write_text('#!/bin/bash\necho "zrun $*" >> "$ZRUN_LOG"\n')
    fake.chmod(0o755)
    base = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "ZRUN": str(fake), "ZRUN_LOG": str(tmp_path / "log"),
            "KILL_DATE": "2999-01-01", "VENUE_CAP_SU": "100", "WORKTREE": str(REPO), "TASK_FILE": "picks/tasks.json",
            "TASKS": "4", "TIME": "01:30:00"}
    base.update(env)
    result = subprocess.run(["bash", str(LAUNCH / "zaratan_mig.sh")], env=base, capture_output=True, text=True)
    log = (tmp_path / "log").read_text() if (tmp_path / "log").exists() else ""
    return result, log


def test_zaratan_template_is_mig_only_and_a_dry_run_by_default(tmp_path):
    result, log = run_zaratan(tmp_path)
    assert result.returncode == 0 and "worst case 42.00 SU" in result.stdout
    assert log.strip() == ("zrun submit --agent rl --worktree " + str(REPO) + " --gpu mig --time 01:30:00 "
                           "--task-file picks/tasks.json --name attempt4-mig --dry-run")
    for env in ({"GPU": "h100"}, {"GPU": "a100"}, {"TASK_FILE": "tasks/qwen3-8b.json"}, {"COMMAND": "vllm serve"}):
        result, _ = run_zaratan(tmp_path, **env)
        assert result.returncode == 2 and "refused" in result.stderr
    result, _ = run_zaratan(tmp_path, KILL_DATE="")
    assert result.returncode != 0


def test_requirements_pin_the_gpu_and_claude_stacks():
    gpu = (REPO / "requirements-rl4-gpu.txt").read_text()
    for pin in ("vllm==0.34.0", "torch==2.14.0", "transformers==5.22.2", "peft==0.22.0"):
        assert pin in gpu
    assert "anthropic==2.17.0" in (REPO / "requirements-claude.txt").read_text()


@pytest.mark.parametrize("core,arm", [("leaguetst.rl4.core:make_core", "grpo_v3"),
                                      ("leaguetst.rl4.core:make_core", "league_v3"),
                                      ("leaguetst.rl4.llm.synthetic:make_core", "grpo_v3")])
def test_cpu_smoke_script_writes_timings_and_checks(tmp_path, core, arm):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    sys.path.insert(0, str(LAUNCH))
    try:
        import smoke
    finally:
        sys.path.remove(str(LAUNCH))
    out = tmp_path / "attempt4" / "smoke" / "tiny"
    kwargs = ({"space": {"a": [0, 1, 2], "b": [0, 1, 2], "c": [0, 1]}, "validation": 1} if "rl4.core" in core
              else {"validation": 1, "n_fields": 4})
    report = smoke.main(["--model", "tiny", "--backend", "hf", "--device", "cpu", "--tables", "2", "--drawn", "2",
                         "--group", "2", "--budget", "4", "--reasoning", "6", "--cap", "30", "--updates", "2",
                         "--arm", arm, "--deploy-tables", "1", "--deploy-seeds", "1", "--core", core,
                         "--core-kwargs", json.dumps(kwargs), "--out", str(out)])
    saved = json.loads((out / "smoke.json").read_text())
    assert saved["seconds_per_update"] and saved["decode_tokens_per_s"] > 0
    assert set(saved["k_v3_1"]) == {"mismatch_within_0.05", "answers_parse", "spans_close", "peak_within_card"}
    assert saved["k_v3_1"]["peak_within_card"] is None and saved["memory"]["card"] is None
    assert saved["k_v3_1"]["mismatch_within_0.05"] and report["note"].startswith("timings")
    assert saved["sizes"]["answer"] == 30 - 6 - 8 and saved["sizes"]["k"] == 8 and saved["sizes"]["group"] == 2
    assert (out / "speed.jsonl").exists() and (out / arm / "p0" / "job.json").exists()
    measure = (out / "measure.json").read_bytes()
    assert hashlib.sha256(measure).hexdigest() == report["measure_sha256"]
    assert (out / "measure.json.sha256").read_text().split()[0] == report["measure_sha256"]
    body = json.loads(measure)
    assert body["kind"] == "MEASURE" and len(body["seconds_per_update"]) == 2 and body["git_hash"]
    if "rl4.core" in core:
        assert body["t_D"]["searches"] == 1 and body["t_D"]["seconds_per_search"] > 0
    else:
        assert body["t_D"]["seconds_per_search"] is None
    if arm == "league_v3":
        league = [json.loads(x) for x in (out / arm / "p0" / "league.jsonl").read_text().splitlines()]
        assert [r["snapshot"] for r in league] == ["snap0000", "snap0001", "snap0002"]


@pytest.mark.parametrize("card,total,peak,ok", [("NVIDIA RTX A6000", 48, 40.0, True), ("NVIDIA RTX A6000", 48, 46.5, False),
                                                 ("NVIDIA RTX A5000", 24, 20.0, True), ("NVIDIA RTX A5000", 24, 30.0, False)])
def test_smoke_checks_peak_memory_against_the_card_it_runs_on(monkeypatch, card, total, peak, ok):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    sys.path.insert(0, str(LAUNCH))
    try:
        import smoke
    finally:
        sys.path.remove(str(LAUNCH))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(name=card, total_memory=total * 2**30))
    check = smoke.memory_check(peak, "cuda")
    assert check["card"] == card and check["card_gb"] == total and check["peak_within_card"] is ok
    assert smoke.memory_check(peak, "cpu")["peak_within_card"] is None


def test_smoke_template_runs_the_registered_preset_on_the_rl_core():
    text = (LAUNCH / "nexus_smoke.sbatch").read_text()
    command = text[text.index("python scripts/rl4_launch/smoke.py"):]
    for flag in ("--group", "--k ", "--budget", "--cap", "--tables", "--drawn", "--answer", "--core", "synthetic"):
        assert flag not in command, flag
    assert "76" not in text and "48 GB" in text and "24 GB" in text
    sys.path.insert(0, str(LAUNCH))
    try:
        import smoke
    finally:
        sys.path.remove(str(LAUNCH))
    args = smoke.parse(["--out", "x"])
    assert args.core == "leaguetst.rl4.core:make_core" and args.group is None and args.k is None
    assert args.budget is None and args.tables is None and args.cap is None and args.reasoning == 96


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
    for path in NEXUS:
        assert models.CONTINUITY not in path.read_text(), path.name


def test_training_jobs_chain_and_resume():
    text = (LAUNCH / "nexus_train.sbatch").read_text()
    assert "EXTRA=(--resume)" in text and "afterany:${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" in text
    assert "CHAIN_LEFT - 1" in text and "jobs do not resume" not in text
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
