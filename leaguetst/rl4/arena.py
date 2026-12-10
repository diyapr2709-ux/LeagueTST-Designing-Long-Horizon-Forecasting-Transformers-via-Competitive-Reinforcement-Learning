"""The paired deployment harness: every arm on the same tables, search seeds and first configuration, in one batch.

For each table and search seed, every arm runs one search through its own Episode (replay.Oracle), so arms share
the oracle's seed draws (common random numbers) and differ only by their proposals. A trained arm has several
policies (five per the critic); search seeds are split into equal contiguous blocks, one per policy, and the same
seed goes to the policy with the same index in every arm (the SFT student of the same policy seed, for instance).
An arm may run on an anonymised view ("anon_keep" for the co-condition copy, "anon_shuffle" or "anon_reverse"
descriptive); classical arms run identically on "anon_keep".

Deployment on a target (provenance tier "target") needs a committed deployment manifest: the sha256 of every
adapter, of the deployment and analysis scripts, and the list of arms. ``run_arena`` checks the manifest is
committed and unmodified, that every hash still matches, and that the arms it is given are exactly the manifest's
(every arm in one batch). Records carry the pick per budget, its raw validation MSE and its regret in raw MSE, in
pooled seed SDs and in a robust seed SD (ISSUES 24 Nov), and are written only under results/attempt4/.

``leave_one_family_out`` gives the descriptive transfer row (caveat C104): each family of training tables held
out in turn, the arms built from the rest and run on it.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from leaguetst.rl4.analysis import ArmValues, output_path, require_committed, sha256_path, write_json
from leaguetst.rl4.anonymize import make_view
from leaguetst.rl4.env import Episode, run_search, step_seed
from leaguetst.rl4.interfaces import SearchPolicy
from leaguetst.rl4.rewards import Truth
from leaguetst.rl4.tables import Table


KINDS = ("classical", "llm", "harness")


def step_rules(kind: str, preset: Any = None) -> dict[str, int | None]:
    """The registered step rules of a search by policy kind (A42.3, A42.9), from the preset (MAIN_V4 by default): an
    LLM search proposes llm_proposals_per_step configs at every step and ends after idle_limit steps without a charge or
    at Preset.max_steps steps; a classical search proposes classical_proposals_per_step and ends after
    classical_idle_limit idle steps, with no step cap. "harness" is for toy and signal-check runs only: classical idle
    rules and the arm's own k, never a registered arm."""
    from leaguetst.rl4.objective import MAIN_V4

    if kind not in KINDS:
        raise ValueError(f"unknown policy kind {kind}; kinds are {KINDS}")
    preset = preset or MAIN_V4
    t = preset.trainer
    if kind == "llm":
        return {"idle_limit": t.idle_limit, "max_steps": preset.max_steps, "k": t.llm_proposals_per_step}
    if kind == "harness":
        return {"idle_limit": t.classical_idle_limit, "max_steps": None, "k": None}
    return {"idle_limit": t.classical_idle_limit, "max_steps": None, "k": t.classical_proposals_per_step}


@dataclass
class Arm:
    name: str
    policies: Sequence[SearchPolicy]
    view: str = "named"
    k: int | None = None
    """Proposals per step: the kind's registered k when None; another value is refused (a harness arm names its own)."""
    adapters: Sequence[str] = ()
    """Adapter folders, one per policy, for the deployment manifest (LLM arms)."""
    kind: str = "classical"
    """"llm" or "classical": which step rules (step_rules) its searches run under."""


@dataclass
class RunRecord:
    arm: str
    policy: int
    table_id: str
    search_seed: int
    view: str
    picks: dict[str, str | None]
    spent: int
    steps: int
    statuses: dict[str, int]
    charged: list[str]
    first: str | None
    batch_id: str
    digest: str


@dataclass
class ArenaResult:
    batch_id: str
    arms: list[str]
    tables: list[str]
    search_seeds: list[int]
    pick_budgets: list[float]
    manifest_digest: str | None
    runs: list[RunRecord] = field(default_factory=list)


def assign_policy(index: int, n_seeds: int, n_policies: int) -> int:
    """Contiguous blocks: seed number ``index`` of ``n_seeds`` goes to policy index * n_policies // n_seeds."""
    return index * n_policies // n_seeds


def deployment_manifest(adapters: Mapping[str, Sequence[str | Path]], scripts: Sequence[str | Path],
                        repo: str | Path, note: str = "") -> dict[str, Any]:
    """The sha256 of every arm's adapters and of the scripts, and the arm list; commit it before any target lookup."""
    root = Path(repo).resolve()

    def rel(p: str | Path) -> str:
        return str(Path(p).resolve().relative_to(root)) if Path(p).resolve().is_relative_to(root) else str(Path(p).resolve())

    body = {"arms": sorted(adapters),
            "adapters": {arm: [{"path": rel(p), "sha256": sha256_path(p)} for p in paths] for arm, paths in sorted(adapters.items())},
            "scripts": {rel(p): sha256_path(p) for p in scripts}, "note": note}
    body["digest"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return body


def verify_manifest(manifest: Mapping[str, Any], repo: str | Path) -> None:
    """Every adapter and script still has its manifest sha256; raises otherwise."""
    root = Path(repo)
    entries = [(e["path"], e["sha256"]) for paths in manifest["adapters"].values() for e in paths]
    entries += list(manifest["scripts"].items())
    for path, digest in entries:
        p = Path(path) if Path(path).is_absolute() else root / path
        if sha256_path(p) != digest:
            raise ValueError(f"{path}: sha256 differs from the deployment manifest")
    body = {k: v for k, v in manifest.items() if k != "digest"}
    if hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != manifest["digest"]:
        raise ValueError("the deployment manifest's digest does not match its contents")


def _check_deployment(arms: Sequence[Arm], manifest_path: str | Path | None, repo: str | Path | None) -> dict[str, Any]:
    if manifest_path is None or repo is None:
        raise ValueError("a target deployment needs a committed deployment manifest and the repo path")
    require_committed(manifest_path, repo)
    manifest = json.loads(Path(manifest_path).read_text())
    verify_manifest(manifest, repo)
    if sorted(a.name for a in arms) != manifest["arms"]:
        raise ValueError("every registered arm is deployed in one batch: the arms differ from the manifest's")
    root = Path(repo).resolve()
    for arm in arms:
        listed = {e["sha256"] for e in manifest["adapters"].get(arm.name, [])}
        for path in arm.adapters:
            if sha256_path(Path(path) if Path(path).is_absolute() else root / path) not in listed:
                raise ValueError(f"arm {arm.name}: adapter {path} is not in the manifest")
    return manifest


def run_arena(arms: Sequence[Arm], tables: Sequence[Table], search_seeds: Sequence[int], pick_budgets: Sequence[float] = (25.0, 50.0),
              *, first: Mapping[str, Mapping[str, Any]] | None = None, guard=None, manifest_path: str | Path | None = None,
              repo: str | Path | None = None, view_seed: int = 0, preset: Any = None) -> ArenaResult:
    """Run every arm on every (table, search seed) to the largest pick budget; see the module docstring.

    ``first`` maps a table id to its registered common first configuration (in the table's labels). ``guard``,
    when given, checks every non-target table (validation tables used for checkpoint choice must pass it). Each
    arm's searches run under step_rules(arm.kind, preset).
    """
    targets = [t for t in tables if t.provenance.tier == "target"]
    manifest = _check_deployment(arms, manifest_path, repo) if targets else None
    if guard is not None:
        guard.check([t for t in tables if t.provenance.tier != "target"])
    budget = max(pick_budgets)
    key = {"arms": [a.name for a in arms], "tables": [t.table_id for t in tables], "seeds": list(map(int, search_seeds)),
           "budgets": list(map(float, pick_budgets)), "manifest": manifest["digest"] if manifest else None, "first": first}
    batch_id = hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:16]
    result = ArenaResult(batch_id, key["arms"], key["tables"], key["seeds"], key["budgets"], key["manifest"])
    for table in tables:
        start = (first or {}).get(table.table_id)
        for index, seed in enumerate(search_seeds):
            for arm in arms:
                p = assign_policy(index, len(search_seeds), len(arm.policies))
                rules = step_rules(arm.kind, preset)
                k = rules["k"] if rules["k"] is not None else arm.k
                if k is None or (arm.k is not None and arm.k != k):
                    raise ValueError(f"arm {arm.name}: k {arm.k} is not the registered {rules['k']} of a {arm.kind} arm")
                episode = Episode(table, budget, seed, make_view(arm.view, table.space, view_seed), first=start,
                                  idle_limit=rules["idle_limit"])
                trajectory = run_search(arm.policies[p], episode, k, step_seed(seed, 31_337),
                                        **({"max_steps": rules["max_steps"]} if rules["max_steps"] else {}))
                statuses: dict[str, int] = {}
                for record in episode.records:
                    for s in record.statuses:
                        statuses[s] = statuses.get(s, 0) + 1
                picks = {str(b): episode.pick(b) for b in pick_budgets}
                charged = [c for c, *_ in episode.charges]
                digest = hashlib.sha256(json.dumps([charged, picks, episode.spent]).encode()).hexdigest()
                result.runs.append(RunRecord(arm.name, p, table.table_id, int(seed), arm.view, picks, episode.spent,
                                             len(trajectory.steps), statuses, charged, episode.first, batch_id, digest))
    return result


def score_runs(result: ArenaResult, tables: Sequence[Table]) -> list[dict[str, Any]]:
    """One record per run and pick budget: the pick's raw validation MSE (multi-seed mean), its held-out-seed value
    and its regret in raw MSE, pooled seed SDs and the robust seed SD. For validation tables; a target's endpoint is
    the fresh-seed retraining of these picks."""
    by_id = {t.table_id: t for t in tables}
    out = []
    for run in result.runs:
        t = by_id[run.table_id]
        sd, robust = t.seed_sd(), t.robust_seed_sd()
        truth = Truth(t, run.search_seed)
        for budget, cid in run.picks.items():
            value = t.true_value(cid) if cid else float(np.mean(t.true_array()))
            regret = value - t.best_true
            out.append({**{k: v for k, v in asdict(run).items() if k != "charged"}, "budget": float(budget), "pick": cid,
                        "pick_val_mse": value, "pick_heldout_val_mse": truth.value(cid) if cid else value,
                        "regret_mse": regret, "regret_seed_sd": regret / sd if sd and math.isfinite(sd) else float("nan"),
                        "regret_robust_sd": regret / robust if robust and math.isfinite(robust) else float("nan"),
                        "seed_sd": sd, "robust_seed_sd": robust})
    return out


def write_records(result: ArenaResult, records: Sequence[Mapping[str, Any]], name: str, git_hash: str,
                  config: Mapping[str, Any], root: str | Path | None = None) -> Path:
    """Write one batch's run records under results/attempt4/<name>.json with the git hash and the configuration
    (rule 7); results/search/ is refused."""
    path = output_path(f"{name}.json") if root is None else output_path(f"{name}.json", root=root)
    body = {"batch_id": result.batch_id, "arms": result.arms, "tables": result.tables, "search_seeds": result.search_seeds,
            "pick_budgets": result.pick_budgets, "manifest_digest": result.manifest_digest, "git_hash": git_hash,
            "config": dict(config), "runs": [asdict(r) for r in result.runs], "records": list(records)}
    return write_json(path, body)


def arm_values(records: Sequence[Mapping[str, Any]], table_id: str, metric: str = "regret_seed_sd",
               view: str | None = None) -> dict[str, ArmValues]:
    """Per arm, the mean over pick budgets of ``metric`` per search seed on one table (lower is better)."""
    acc: dict[str, dict[int, list[float]]] = {}
    policy: dict[str, dict[int, int]] = {}
    for r in records:
        if r["table_id"] != table_id or (view is not None and r["view"] != view):
            continue
        acc.setdefault(r["arm"], {}).setdefault(r["search_seed"], []).append(float(r[metric]))
        policy.setdefault(r["arm"], {})[r["search_seed"]] = int(r["policy"])
    return {arm: ArmValues({s: float(np.mean(v)) for s, v in seeds.items()}, policy[arm]) for arm, seeds in acc.items()}


def leave_one_family_out(tables: Sequence[Table], family: Callable[[Table], str] = lambda t: t.dataset
                         ) -> list[tuple[str, list[Table], list[Table]]]:
    """(family, training tables, held-out tables) for every family; every table of a family is held out together."""
    names = sorted({family(t) for t in tables})
    return [(n, [t for t in tables if family(t) != n], [t for t in tables if family(t) == n]) for n in names]


def lofo_rows(tables: Sequence[Table], make_arms: Callable[[Sequence[Table]], Sequence[Arm]], search_seeds: Sequence[int],
              pick_budgets: Sequence[float] = (25.0, 50.0), family: Callable[[Table], str] = lambda t: t.dataset,
              metric: str = "regret_seed_sd") -> list[dict[str, Any]]:
    """The descriptive leave-one-family-out row: per held-out family and arm, the mean ``metric`` over its tables
    and seeds, with arms built only from the other families' tables."""
    rows = []
    for name, train, held in leave_one_family_out(tables, family):
        result = run_arena(make_arms(train), held, search_seeds, pick_budgets)
        records = score_runs(result, held)
        for arm in result.arms:
            values = [r[metric] for r in records if r["arm"] == arm]
            rows.append({"family": name, "arm": arm, "tables": len(held), metric: float(np.mean(values)),
                         "training_tables": len(train)})
    return rows
