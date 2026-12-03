"""scripts/e5_referee.py: which run files E5 scores (A24 addendum 2) and where it writes."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import e5_referee as e5  # noqa: E402

SETTING = "ETTh1_T336"


def make_shards(root: Path) -> tuple[Path, Path]:
    for shard in ("s0-1", "s2-3"):
        (root / SETTING / shard).mkdir(parents=True)
    a = root / SETTING / "s0-1" / "grpo_league2_from_ILI_runs.jsonl"
    b = root / SETTING / "s2-3" / "grpo_league2_from_ILI_runs.jsonl"
    for path in (a, b, root / SETTING / "s0-1" / "training.jsonl", root / SETTING / "s0-1" / "starts.jsonl",
                 root / SETTING / "s0-1" / "cpu_runs.jsonl", root / SETTING / "s0-1" / "transfer_from_ILI_runs.jsonl"):
        path.write_text("")
    return a, b


def test_only_extra_scores_the_shard_run_files_alone(tmp_path: Path) -> None:
    a, b = make_shards(tmp_path / "e4b")
    assert e5.run_files(SETTING, [tmp_path / "e4b"], True) == [a, b]


def test_extra_roots_follow_results_search(tmp_path: Path) -> None:
    a, b = make_shards(tmp_path / "e4b")
    both = e5.run_files(SETTING, [tmp_path / "e4b"], False)
    default = e5.run_files(SETTING, [], False)
    assert both == default + [a, b]
    assert default and all(p.is_relative_to(ROOT / "results" / "search") for p in default)
    assert all(p.name.endswith("_runs.jsonl") and not p.name.startswith("transfer_from_") for p in default)


def test_out_path_uses_the_tag() -> None:
    assert e5.out_path("ILI_T24", "") == ROOT / "results" / "e5" / "ILI_T24.json"
    assert e5.out_path("ILI_T24", "e4b") == ROOT / "results" / "e5" / "ILI_T24_e4b.json"
