"""Plans for E4b (docs/prereg_E4b.md), run by scripts/e4b_run.py on one CUDA GPU with runner.run_plan.

One plan per target table: the GRPO policies trained on the other table
(one per arm and search seed s, policy seed 100 + s, as E4), each deployed
frozen on the target at search seed s, plus the prompted base model under
the same decoding. Arms:

    league2     version 2 (leaguetst.architect.league2): relabelled episodes, unseen decoding,
                strength-weighted rivals in the reward, constant-scale rank advantages
    none2       version 2 without rivals
    norelabel2  version 2 without the relabelling (the source table as is; addendum 1)
    league_e4   E4's league arm re-run with E4's frozen code (leaguetst.architect.llm), as registered in
                docs/prereg_E4.md, on the same hardware as version 2
    prompted    qwen_prompted_v2: the base model, E4's prompt, unseen decoding, no training

Methods on the target are grpo_<arm>_from_<source> and qwen_prompted_v2; none of
them matches a method name of E3 or E4, and every record lands under
results/e4b/, never under results/search/ (scripts/picks.py and
scripts/e5_referee.py read all of results/search/).
"""

from __future__ import annotations

from typing import Any

from leaguetst.architect import runner
from leaguetst.architect.runner import HORIZON, MODEL, REVISION
from leaguetst.utils.githash import checked_git_hash

ITEM = "E4b"
V2_ARMS = ("league2", "none2", "norelabel2")
E4_ARM = "league_e4"
ARMS = (*V2_ARMS, E4_ARM)
PROMPTED = "qwen_prompted_v2"
RIVALS = {"league2": "strength", "none2": "none", "norelabel2": "strength"}
RELABEL = {"league2": True, "none2": True, "norelabel2": False}
V2_EPISODE_BUDGET = 1500  # 50 full-run equivalents per training episode (version 2)
E4_EPISODE_BUDGET = 3000  # E4's 100
DEPLOY_BUDGET = 3000  # 100 full-run equivalents, as E4
STEPS = 60


def git_hash() -> str:
    """The commit behind every E4b record (rule 7), checked (leaguetst.utils.githash; runner.git_hash is E4's, frozen)."""
    return checked_git_hash(runner.ROOT, ("leaguetst", "scripts"))


def other(dataset: str) -> str:
    return {"ILI": "ETTh1", "ETTh1": "ILI"}[dataset]


def run_name(arm: str, source: str, seed: int) -> str:
    return f"grpo_{arm}_{source}_seed{100 + seed}"


def method_name(arm: str, source: str) -> str:
    return PROMPTED if arm == "prompted" else f"grpo_{arm}_from_{source}"


def target_plan(target: str, arms: list[str], seeds: list[int], prompted: bool, *, adapters_root: str, per_gpu: int,
                backend: str, device: str, rows_source: list, rows_target: list, noise_source: float,
                noise_target: float, steps: int = STEPS, episode_budget: int | None = None,
                deploy_budget: int = DEPLOY_BUDGET, model: str = MODEL, revision: str = REVISION) -> dict[str, Any]:
    """Training on the other table and deployment on ``target`` for ``arms`` and ``seeds``; jobs ordered seed by seed.

    ``episode_budget`` and ``deploy_budget`` are changed only by the smoke run.
    """
    unknown = [a for a in arms if a not in ARMS]
    if unknown:
        raise ValueError(f"unknown arms {unknown}; known {ARMS}")
    source = other(target)
    common = {"model": model, "revision": revision, "git_hash": git_hash(), "per_gpu": per_gpu, "backend": backend,
              "device": device, "item": ITEM}
    train_jobs, search_jobs = [], []
    for s in seeds:
        for arm in arms:
            name = run_name(arm, source, s)
            job = {**common, "rows": rows_source, "dataset": source, "horizon": HORIZON[source], "seed": 100 + s,
                   "steps": steps, "lr": 1e-4, "beta": 0.04, "noise_sd": noise_source, "run_name": name,
                   "out_dir": f"{adapters_root}/{name}"}
            if arm == E4_ARM:
                # Exactly E4's training job (leaguetst.architect.runner.transfer_plan) plus the code tag.
                job.update({"code": "e4", "episode_budget": episode_budget or E4_EPISODE_BUDGET, "rivals": "league",
                            "constrained": True})
            else:
                job.update({"code": "v2", "episode_budget": episode_budget or V2_EPISODE_BUDGET, "rivals": RIVALS[arm],
                            "n_rivals": 4, "relabel": RELABEL[arm], "group": 8, "temperature": 1.0})
            train_jobs.append(job)
            search_jobs.append({**common, "rows": rows_target, "dataset": target, "horizon": HORIZON[target],
                                "budget": deploy_budget, "method": method_name(arm, source), "seeds": [s],
                                "constrained": True, "noise_sd": noise_target, "needs_adapter": name,
                                "code": "e4" if arm == E4_ARM else "v2", "group": 8, "temperature": 1.0})
        if prompted:
            search_jobs.append({**common, "rows": rows_target, "dataset": target, "horizon": HORIZON[target],
                                "budget": deploy_budget, "method": PROMPTED, "seeds": [s], "noise_sd": noise_target,
                                "code": "v2", "group": 8, "temperature": 1.0})
    return {"item": ITEM, "name": f"{target}_T{HORIZON[target]}", "per_gpu": per_gpu, "train": True,
            "train_jobs": train_jobs, "search_jobs": search_jobs}
