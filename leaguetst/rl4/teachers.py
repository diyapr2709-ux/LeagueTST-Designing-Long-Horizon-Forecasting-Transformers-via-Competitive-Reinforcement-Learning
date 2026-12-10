"""Attempt 4's teacher episodes for the SFT students (A42.5, A42.23 CG18).

* Tables: 500 training tables drawn by the training sampler with its generator seeded 20261208, through
  core.Core.training_tables, so the same mixture, guard, antithetic pairs and anonymisation as training. Every
  episode runs on training-side tables only; the core's guard refuses anything else.
* Searches: per table, 4 TPE episodes (baselines.OptunaTPE, multivariate) at search seeds 0 to 3, budget 50 (the
  preset's search budget) and k = 8 at every step (eight asks before the tells: TPE proposes eight configs from the
  history, and their values reach it only at the next step), through Core.teacher_episode with MAIN_V4's reward.
* ReST-EM, applied once: teacher_rows.jsonl holds every episode's rows, and the SFT (train.py, sft.select_episodes
  at A42.6's keep fraction 0.5) keeps the best 2 of each table's 4 by terminal return, ties by episode id. R, the
  number of rows the SFT trains on (A42.14), is counted here by that same function on that same file; the records'
  "selected" marks agree with it.
* Claude replacement (only after a tier passes G-T): in the sampler's order, a table's 4 TPE episodes are replaced by
  4 anonymised Claude episodes when the teacher phase can still reserve 4 whole searches (claude.teacher.run_search's
  reservation) and all 4 complete; replacement stops at the first table whose 4 reservations would pass the $90
  teacher cap, and every later table keeps TPE's episodes. A table with a failed Claude search keeps TPE's.
* Nothing is printed per table: per-table returns on Tier C tables are XT-derived (A40, Order), so the outputs are
  written with freeze.write_hidden and only counts and sha256 digests are returned.

The runner may run only after A42's commit (A42's opening paragraph); nothing here starts it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from leaguetst.rl4.anonymize import anonymised_view
from leaguetst.rl4.tables import Table

TEACHER_TABLES = 500
TEACHER_SEED = 20261208
SEARCH_SEEDS = (0, 1, 2, 3)
KEEP = 2
K = 8
BUDGET = 50.0


def teacher_tables(core: Any, n: int = TEACHER_TABLES, seed: int = TEACHER_SEED) -> list[Table]:
    """The teacher's tables in the sampler's order (antithetic twins included, as training draws them)."""
    return list(core.training_tables(n, 0, np.random.default_rng(seed)))


@dataclass
class ClaudeTeacher:
    """The G-T tier that passed: a ClaudePolicy in the teacher phase, the spend guard and the transcript folder."""

    policy: Any
    guard: Any
    transcript_dir: Path
    stopped: str | None = None
    spent: float = 0.0
    results: list[dict] = field(default_factory=list)

    def amount(self, core: Any, table: Table, k: int) -> float:
        """One whole search's worst case, as claude.teacher.run_search reserves it."""
        from leaguetst.rl4.claude.budget import worst_case_call
        from leaguetst.rl4.claude.teacher import search_input_bound

        first = core.new_search(table, 0, 0).observation()
        lookups = math.ceil(first.budget_total - first.budget_used) + k
        bound = search_input_bound(first, k, self.policy.prompt_spec, lookups)
        return core.preset.max_steps * worst_case_call(self.policy.client.model, bound, self.policy.client.max_tokens)

    def fits(self, core: Any, table: Table, k: int, searches: int) -> bool:
        need = searches * self.amount(core, table, k)
        phase = self.policy.phase.name
        return (self.guard.committed(phase) + need <= self.guard.phase_cap(phase) + 1e-12
                and self.guard.committed(None) + need <= self.guard.cap + 1e-12)

    def search(self, core: Any, table: Table, seed: int, search_id: str, k: int):
        """One anonymised Claude search: (run_search's result, its Trajectory)."""
        from leaguetst.rl4.claude.teacher import run_search

        env = core.new_search(table, seed, seed)
        result = run_search(self.policy, self.guard, env, search_id, k, max_steps=core.preset.max_steps,
                            transcript_dir=self.transcript_dir, rng_seed=seed)
        self.spent += float(result["cost"])
        return result, core._trajectories([env], [])[0]


def anonymise(core: Any, table: Table, seed: int) -> None:
    """Give a table shown named an anonymised view (seeded): a Claude teacher sees anonymised tables only."""
    if not core.view_of(table).anonymised:
        rng = np.random.default_rng(seed)
        order = core.orders[int(rng.integers(len(core.orders)))]
        core._views[id(table)] = anonymised_view(table.space, order, int(rng.integers(2**31 - 1)))


def select(records: list[dict], keep: int = KEEP) -> None:
    """Mark the best ``keep`` episodes of each table by terminal return, ties by episode id."""
    by_table: dict[int, list[dict]] = {}
    for rec in records:
        by_table.setdefault(rec["table_index"], []).append(rec)
    for recs in by_table.values():
        for i, rec in enumerate(sorted(recs, key=lambda r: (-r["terminal_return"], r["episode_id"]))):
            rec["selected"] = i < keep


def run_teachers(core: Any, out: str | Path, tables: Sequence[Table] | None = None,
                 tpe: Callable[[], Any] | None = None, claude: ClaudeTeacher | None = None,
                 seeds: Sequence[int] = SEARCH_SEEDS, k: int = K, keep: int = KEEP) -> dict[str, Any]:
    """Every table's 4 TPE episodes (or, table by table, the Claude tier's) and the files: episodes.jsonl (every
    episode's record and rows), teacher_rows.jsonl (every episode's rows, the SFT's input, selected once there) and
    teachers.json (counts, R and digests). Returns teachers.json's body; nothing per table is printed."""
    from leaguetst.rl4.baselines import OptunaTPE
    from leaguetst.rl4.freeze import write_hidden
    from leaguetst.rl4.llm.sft import episode_rows, select_episodes

    if float(core.spec.search_budget) != BUDGET or int(k) != K or tuple(seeds) != SEARCH_SEEDS:
        raise ValueError(f"teacher episodes run at budget {BUDGET:g}, k = {K} and search seeds {SEARCH_SEEDS} (A42.5)")
    tables = teacher_tables(core) if tables is None else list(tables)
    tpe = tpe or OptunaTPE
    out = Path(out)
    records: list[dict] = []
    replaced = 0
    for i, table in enumerate(tables):
        teacher, episodes = "tpe", []
        for s in seeds:
            episodes.append((s, core.teacher_episode(table, tpe(), int(s), k), None))
        if claude is not None and claude.stopped is None:
            anonymise(core, table, i)
            if not claude.fits(core, table, k, len(seeds)):
                claude.stopped = f"table {i}: {len(seeds)} whole-search reservations would pass the teacher cap"
            else:
                runs = [(s, *claude.search(core, table, int(s), f"teacher-t{i:04d}-s{s}", k)) for s in seeds]
                claude.results += [r for _, r, _ in runs]
                if all(r["status"] != "failed" for _, r, _ in runs):
                    teacher, episodes, replaced = claude.policy.client.model, [(s, t, r) for s, r, t in runs], \
                        replaced + 1
        code = core.table_id(table)
        for s, traj, result in episodes:
            eid = f"t{i:04d}-{teacher}-s{s}"
            records.append({"table_index": i, "table": code, "teacher": teacher, "search_seed": int(s),
                            "episode_id": eid, "terminal_return": float(traj.terminal_reward),
                            "transcript_sha256": (result or {}).get("transcript_sha256"),
                            "rows": episode_rows(traj, teacher, eid)})
    select(records, keep)
    every = [row for rec in records for row in rec["rows"]]
    trained = select_episodes(every, keep / len(seeds))
    marked = {(r["table"], r["episode_id"]) for r in records if r["selected"]}
    if {(row["table_id"], row["episode_id"]) for row in trained} != marked:
        raise RuntimeError("the SFT's selection differs from the teacher's best-2 marks")
    digests = {"episodes.jsonl": write_hidden(out / "episodes.jsonl", records, lines=True),
               "teacher_rows.jsonl": write_hidden(out / "teacher_rows.jsonl", every, lines=True)}
    rows = trained
    body = {"tables": len(tables), "searches_per_table": len(seeds), "search_seeds": [int(s) for s in seeds],
            "k": int(k), "budget": float(core.spec.search_budget), "sampler_seed": TEACHER_SEED, "keep": keep,
            "episodes": len(records), "selected_episodes": sum(r["selected"] for r in records), "R": len(rows),
            "claude": None if claude is None else {"model": claude.policy.client.model, "tables_replaced": replaced,
                                                   "searches": len(claude.results), "spent": claude.spent,
                                                   "stopped": claude.stopped},
            "files": digests}
    digests["teachers.json"] = write_hidden(out / "teachers.json", body)
    return body
