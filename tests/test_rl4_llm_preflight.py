"""Launch pre-flight: the training checkout, the calendar kill date and the venue cap ledger."""

from __future__ import annotations

import datetime as dt
import threading

import pytest

from leaguetst.rl4.llm import preflight
from leaguetst.rl4.llm.preflight import PreflightError


def checkout(tmp_path):
    root = tmp_path / "code"
    (root / "leaguetst" / "rl4").mkdir(parents=True)
    (root / "leaguetst" / "rl4" / "x.py").write_text("")
    (root / ".git").mkdir()
    (root / ".git" / "results").mkdir()
    return root


def test_clean_checkout_passes_and_each_forbidden_item_is_named(tmp_path):
    root = checkout(tmp_path)
    assert preflight.checkout_problems(root) == []
    (root / "results").mkdir()
    (root / "data").mkdir()
    (root / "scripts" / "runs" / "E1_perwindow").mkdir(parents=True)
    (root / "notes").mkdir()
    (root / "notes" / "ledger.jsonl").write_text("")
    problems = preflight.checkout_problems(root)
    assert "results/ is present" in problems and "data/ is present" in problems
    assert any("per-window" in p and "E1_perwindow" in p for p in problems)
    assert any("ledger file" in p for p in problems)


def test_kill_date():
    preflight.check_kill_date("2026-12-31", today=dt.date(2026, 12, 31))
    with pytest.raises(PreflightError):
        preflight.check_kill_date("2026-12-31", today=dt.date(2027, 1, 1))


def test_cap_counts_open_reservations_at_their_worst_case(tmp_path):
    ledger = tmp_path / "usage.jsonl"
    assert preflight.reserve(ledger, "j1", 6, 10, "gpu_hours") == 6
    with pytest.raises(PreflightError):
        preflight.reserve(ledger, "j2", 5, 10, "gpu_hours")
    preflight.settle(ledger, "j1", 2.5, "gpu_hours")
    assert preflight.committed(ledger, "gpu_hours") == 2.5
    assert preflight.reserve(ledger, "j2", 5, 10, "gpu_hours") == 7.5
    assert preflight.committed(ledger, "su") == 0.0


def test_parallel_reservations_cannot_pass_the_cap(tmp_path):
    ledger, results = tmp_path / "usage.jsonl", []

    def job(i):
        try:
            preflight.reserve(ledger, f"j{i}", 3, 10, "gpu_hours")
            results.append(True)
        except PreflightError:
            results.append(False)

    threads = [threading.Thread(target=job, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count(True) == 3 and preflight.committed(ledger, "gpu_hours") == 9


def test_cli_refuses_a_dirty_checkout_with_exit_2(tmp_path, capsys):
    root = checkout(tmp_path)
    args = ["check", "--root", str(root), "--kill-date", "2999-01-01", "--cap", "10", "--unit", "gpu_hours",
            "--usage-ledger", str(tmp_path / "u.jsonl"), "--job", "1", "--worst", "4"]
    assert preflight.main(args) == 0
    (root / "data").mkdir()
    assert preflight.main(args) == 2
    assert "data/ is present" in capsys.readouterr().err
    assert preflight.main(["reserve", "--kill-date", "2000-01-01", "--cap", "10", "--unit", "su", "--usage-ledger",
                           str(tmp_path / "z.jsonl"), "--job", "2", "--worst", "1"]) == 2
