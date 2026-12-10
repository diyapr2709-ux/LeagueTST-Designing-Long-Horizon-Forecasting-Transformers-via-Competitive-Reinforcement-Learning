"""The 8B firewall (W6, CG28): opens under a forbidden root are refused and logged, directly, through a symlink, from a
subprocess and from a spawned worker (as vLLM's are); a tree holding such a symlink is refused. Each case runs in a
fresh interpreter, because an audit hook cannot be removed."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SITE = REPO / "leaguetst" / "rl4" / "llm" / "firewall_site"


def run(code: str, tmp: Path, roots: list[Path]) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": f"{SITE}{os.pathsep}{REPO}{os.pathsep}{tmp}",
           "LEAGUETST_FIREWALL_ROOTS": os.pathsep.join(map(str, roots)), "LEAGUETST_FIREWALL_LOG": str(tmp / "log")}
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120, cwd=tmp)


def fixture(tmp_path):
    data = tmp_path / "leaguetst" / "data"
    data.mkdir(parents=True)
    (data / "rows.csv").write_text("secret")
    (tmp_path / "ok.txt").write_text("fine")
    (tmp_path / "link").symlink_to(data / "rows.csv")
    (tmp_path / "worker_stub.py").write_text(
        "def read(path):\n    open(path).read()\n")
    return data


def test_direct_symlinked_subprocess_and_worker_opens_are_refused_and_logged(tmp_path):
    data = fixture(tmp_path)
    code = f"""
import multiprocessing as mp, subprocess, sys
results = []
for path in ({str(data / 'rows.csv')!r}, {str(tmp_path / 'link')!r}):
    try:
        open(path).read(); results.append('READ')
    except PermissionError:
        results.append('REFUSED')
results.append(open({str(tmp_path / 'ok.txt')!r}).read())
child_code = 'open(%r).read()' % {str(data / 'rows.csv')!r}
child = subprocess.run([sys.executable, '-c', child_code], capture_output=True, text=True)
results.append('CHILD_REFUSED' if child.returncode and 'FirewallBreach' in child.stderr else 'CHILD_READ')
import worker_stub
if __name__ == '__main__':
    p = mp.get_context('spawn').Process(target=worker_stub.read, args=({str(data / 'rows.csv')!r},))
    p.start(); p.join()
    results.append('WORKER_REFUSED' if p.exitcode else 'WORKER_READ')
try:
    subprocess.run(['cat', {str(data / 'rows.csv')!r}])
    results.append('CAT_RAN')
except PermissionError:
    results.append('CAT_REFUSED')
print(' '.join(results))
"""
    out = run(code, tmp_path, [data])
    assert out.stdout.split() == ["REFUSED", "REFUSED", "fine", "CHILD_REFUSED", "WORKER_REFUSED", "CAT_REFUSED"], \
        out.stderr[-2000:]
    log = (tmp_path / "log").read_text().splitlines()
    assert len(log) >= 5 and all("rows.csv" in line for line in log)


def test_without_roots_nothing_is_installed(tmp_path):
    data = fixture(tmp_path)
    out = run(f"print(open({str(data / 'rows.csv')!r}).read())", tmp_path, [])
    assert out.stdout.strip() == "secret"


def test_a_tree_holding_a_symlink_into_a_forbidden_root_is_refused(tmp_path, monkeypatch):
    from leaguetst.rl4.llm import preflight
    from leaguetst.rl4.llm.firewall import symlink_problems

    data = fixture(tmp_path)
    assert symlink_problems(tmp_path, [str(data)]) == ["link"]
    assert symlink_problems(tmp_path, [str(tmp_path / "elsewhere")]) == []
    problems = preflight.job_problems([], {"LEAGUETST_FIREWALL_ROOTS": str(data)}, str(tmp_path), "qwen3-8b", 100.0,
                                      1.0, root=tmp_path)
    assert "symlink link into a forbidden root" in problems
