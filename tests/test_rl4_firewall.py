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
# the path reaches the child only through its environment, so the child's own hook (sitecustomize) must refuse it
import os
child = subprocess.run([sys.executable, '-c', "import os; open(os.environ['READ_ME']).read()"], capture_output=True,
                       text=True, env={{**os.environ, 'READ_ME': {str(data / 'rows.csv')!r}}})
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


def test_shell_strings_sh_c_cwd_relative_spawn_and_zrun_code_copies_are_refused(tmp_path):
    data = fixture(tmp_path)
    code_copy = tmp_path / "leaguetst" / "code" / "branch-abc" / "results"
    code_copy.mkdir(parents=True)
    (code_copy / "ledger.jsonl").write_text("{}")
    target = data / "rows.csv"
    code = f"""
import os, subprocess
out = []
def attempt(name, fn):
    try:
        fn(); out.append(name + ':RAN')
    except PermissionError:
        out.append(name + ':REFUSED')
attempt('shell', lambda: subprocess.run('cat ' + {str(target)!r}, shell=True, capture_output=True))
attempt('sh_c', lambda: subprocess.run(['sh', '-c', 'cat ' + {str(target)!r}], capture_output=True))
attempt('cwd_forbidden', lambda: subprocess.run(['cat', 'rows.csv'], cwd={str(data)!r}, capture_output=True))
attempt('cwd_relative', lambda: subprocess.run(['cat', 'data/rows.csv'], cwd={str(tmp_path / 'leaguetst')!r},
                                               capture_output=True))
def spawn():
    # os.spawnv forks: the hook refuses the exec in the child, which then exits non-zero without running cat.
    if os.spawnv(os.P_WAIT, '/bin/cat', ['cat', {str(target)!r}]) != 0:
        raise PermissionError
attempt('spawn', spawn)
attempt('ledger', lambda: open({str(code_copy / 'ledger.jsonl')!r}).read())
attempt('fine', lambda: subprocess.run(['cat', {str(tmp_path / 'ok.txt')!r}], capture_output=True))
print(' '.join(out))
"""
    out = run(code, tmp_path, [data, tmp_path / "leaguetst" / "code"])
    assert out.stdout.split() == ["shell:REFUSED", "sh_c:REFUSED", "cwd_forbidden:REFUSED", "cwd_relative:REFUSED",
                                  "spawn:REFUSED", "ledger:REFUSED", "fine:RAN"], out.stderr[-2000:]
    job = (REPO / "scripts" / "rl4_launch" / "zaratan_job.sh").read_text()
    assert "$LEAGUETST/code:" in job


def test_redirections_variables_substitutions_and_globs_in_shell_strings_are_refused(tmp_path):
    """Round-3 residue: an attached redirection, $VAR and ${VAR} (from the process's or the subprocess's own
    environment), a command substitution and a glob all name the forbidden file, and are refused."""
    data = fixture(tmp_path)
    target = data / "rows.csv"
    code = f"""
import os, subprocess
os.environ['SECRET_DIR'] = {str(data)!r}
out = []
def attempt(name, fn):
    try:
        fn(); out.append(name + ':RAN')
    except PermissionError:
        out.append(name + ':REFUSED')
attempt('redirect', lambda: subprocess.run('cat <' + {str(target)!r}, shell=True, capture_output=True))
attempt('redirect_out', lambda: subprocess.run('echo x 2>' + {str(target)!r}, shell=True, capture_output=True))
attempt('separator', lambda: subprocess.run('true;cat<' + {str(target)!r}, shell=True, capture_output=True))
attempt('variable', lambda: subprocess.run('cat $SECRET_DIR/rows.csv', shell=True, capture_output=True))
attempt('braced', lambda: subprocess.run(['sh', '-c', 'cat ${{SECRET_DIR}}/rows.csv'], capture_output=True))
attempt('child_env', lambda: subprocess.run('cat $ONLY_CHILD/rows.csv', shell=True, capture_output=True,
                                            env={{**os.environ, 'ONLY_CHILD': {str(data)!r}}}))
attempt('substitution', lambda: subprocess.run('echo $(cat ' + {str(target)!r} + ')', shell=True,
                                               capture_output=True))
attempt('backquote', lambda: subprocess.run('echo `cat ' + {str(target)!r} + '`', shell=True, capture_output=True))
attempt('glob', lambda: subprocess.run('cat ' + {str(data.parent / 'dat?' / 'rows.csv')!r}, shell=True,
                                       capture_output=True))
attempt('glob_inside', lambda: subprocess.run(['sh', '-c', 'cat ' + {str(data / '*')!r}], capture_output=True))
attempt('fine', lambda: subprocess.run('cat <' + {str(tmp_path / 'ok.txt')!r} + ' $HOME_NOT_SET', shell=True,
                                       capture_output=True))
print(' '.join(out))
"""
    out = run(code, tmp_path, [data])
    assert out.stdout.split() == ["redirect:REFUSED", "redirect_out:REFUSED", "separator:REFUSED", "variable:REFUSED",
                                  "braced:REFUSED", "child_env:REFUSED", "substitution:REFUSED", "backquote:REFUSED",
                                  "glob:REFUSED", "glob_inside:REFUSED", "fine:RAN"], out.stderr[-2000:]


def test_breach_lines_carry_the_policy_tag_and_later_roots_are_not_self_refused(tmp_path):
    from leaguetst.rl4.llm import preflight
    from leaguetst.rl4.llm.firewall import breaches_of

    data = fixture(tmp_path)
    env_extra = {"LEAGUETST_FIREWALL_TAG": "attempt4-grpo_v3-p1"}
    import os as _os
    env = {**_os.environ, "PYTHONPATH": f"{SITE}{_os.pathsep}{REPO}", "LEAGUETST_FIREWALL_ROOTS": str(data),
           "LEAGUETST_FIREWALL_LOG": str(tmp_path / "log"), **env_extra}
    subprocess.run([sys.executable, "-c", f"open({str(data / 'rows.csv')!r})"], env=env, capture_output=True)
    assert len(breaches_of(tmp_path / "log", "attempt4-grpo_v3-p1")) == 1
    assert breaches_of(tmp_path / "log", "attempt4-grpo_v3-p0") == []
    assert preflight.forbidden_mentions([], {"LEAGUETST_LATER_ROOTS": "/s/later"}, ["/s/later"]) == []
