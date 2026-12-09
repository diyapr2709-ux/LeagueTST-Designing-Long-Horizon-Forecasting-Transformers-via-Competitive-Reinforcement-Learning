"""The attempt-4 compute projection and its cut ladder (A42.14 with the critic's E13), from measured inputs only.

GPU-hours per A42.14 (H_train, H_sft, H_gate, H_deploy, H_total = 2 x the sum), priced in Zaratan SU at the card
each stage was measured on (owner's decision of 8 Dec: Nexus dropped; A100 48, H100 144, V100 12 SU per GPU-hour).
The projection passes when the SU of every stage plus A43's tables (SU_tables) fit the SU cap and the GPU-hours over
the concurrent GPUs fit 0.8 of the hours to the window's end. While it fails, the ladder applies one step at a time:
(1) uniform_v3 5 to 3 policies, (2) train_fraction 0.5, (3) 8 searches per table, (4) 1 inner epoch, (5) 100 updates,
(6) 16 tables per update, (7) no shuffled_v3; past step 7 attempt 4 is "not run for compute". league_v3 and grpo_v3
keep 5 policies and sft_v3 5 students at every step. Training time per update splits into rollout (scales with
searches and tables) and train (also with train_fraction and inner epochs), both measured by the smoke.

The SU cut order for picks (applied after the pick count, from counts only) is ``su_cut_order``.

    python scripts/rl4_cost.py --measure measure.json --caps caps.json --out results/attempt4/cost.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping

SU_PER_GPU_HOUR = {"a100": 48.0, "h100": 144.0, "v100": 12.0}
LADDER = ("uniform_3_policies", "train_fraction_0.5", "searches_8", "inner_epochs_1", "updates_100", "tables_16",
          "no_shuffled_v3")
MEASURED = ("t_G_rollout", "t_G_train", "t_L_rollout", "t_L_train", "t_E", "t_F", "t_V", "t_D", "t_H", "H_smoke")
COUNTED = ("R", "n_V", "n_HPOB")
SU_ORDER = ("random_2x_pg_portfolio", "budget_10", "claude_fable", "ili", "fresh_seeds_4003_4004")


@dataclass(frozen=True)
class Plan:
    league: int = 5
    grpo: int = 5
    uniform: int = 5
    shuffled: int = 3
    sft: int = 5
    train_fraction: float = 1.0
    searches: int = 16
    inner_epochs: int = 2
    updates: int = 150
    tables: int = 32


PROTECTED = {"league": 5, "grpo": 5, "sft": 5}


def apply(plan: Plan, step: str) -> Plan:
    changes = {"uniform_3_policies": {"uniform": 3}, "train_fraction_0.5": {"train_fraction": 0.5},
               "searches_8": {"searches": 8}, "inner_epochs_1": {"inner_epochs": 1}, "updates_100": {"updates": 100},
               "tables_16": {"tables": 16}, "no_shuffled_v3": {"shuffled": 0}}
    return replace(plan, **changes[step])


def hours(m: Mapping[str, float], plan: Plan) -> dict[str, float]:
    """A42.14's GPU-hours under a plan."""
    roll = plan.searches / 16 * plan.tables / 32
    train = roll * plan.train_fraction * plan.inner_epochs / 2
    t_g = m["t_G_rollout"] * roll + m["t_G_train"] * train
    t_l = m["t_L_rollout"] * roll + m["t_L_train"] * train
    evals = plan.updates / 10
    h_train = ((plan.grpo + plan.shuffled) * (plan.updates * t_g + evals * m["t_E"])
               + (plan.league + plan.uniform) * (plan.updates * t_l + evals * m["t_E"])) / 3600
    h_sft = plan.sft * 2 * (m["R"] / 1000) * m["t_F"] / 3600
    p_llm = plan.league + plan.grpo + plan.uniform + plan.shuffled + plan.sft + 1
    h_gate = m["n_V"] * 4 * (3 + 2 * p_llm) * m["t_V"] / 3600
    h_deploy = ((2 * 100 * 14 + 20) * m["t_D"] + m["n_HPOB"] * 25 * 6 * m["t_H"] + 4 * 100 * 6 * m["t_D"]) / 3600
    stages = {"smoke": m["H_smoke"], "sft": h_sft, "train": h_train, "gate": h_gate, "deploy": h_deploy}
    return {**stages, "total": 2 * sum(stages.values())}


def project(m: Mapping[str, Any], caps: Mapping[str, Any], plan: Plan) -> dict[str, Any]:
    """SU of every stage at its measured card, plus A43's tables, against the SU cap and the calendar."""
    h = hours(m, plan)
    cards = m["cards"]
    su = {k: 2 * h[k] * SU_PER_GPU_HOUR[cards[k]] for k in ("smoke", "sft", "train", "gate", "deploy")}
    su_tables = 2 * sum(296 * c for c in caps["a43_table_su_per_config"])
    total_su = sum(su.values()) + su_tables
    wall = h["total"] / caps["concurrent_gpus"]
    fits_su = total_su <= caps["su_cap"]
    fits_time = wall <= 0.8 * caps["hours_to_window_end"]
    return {"plan": asdict(plan), "gpu_hours": h, "su": su, "su_tables": su_tables, "su_total": total_su,
            "wall_hours": wall, "fits_su": fits_su, "fits_time": fits_time, "passed": fits_su and fits_time}


def ladder(m: Mapping[str, Any], caps: Mapping[str, Any]) -> dict[str, Any]:
    """The projection, then one ladder step at a time while it fails; stops at the first passing step."""
    missing = [k for k in MEASURED + COUNTED + ("cards",) if k not in m]
    if missing:
        raise ValueError(f"measurements missing {missing}; every input is measured or counted, never assumed")
    plan, rows = Plan(), [project(m, caps, Plan())]
    applied: list[str] = []
    for step in LADDER:
        if rows[-1]["passed"]:
            break
        plan = apply(plan, step)
        applied.append(step)
        rows.append({"step": step, **project(m, caps, plan)})
        if any(getattr(plan, k) != v for k, v in PROTECTED.items()):
            raise AssertionError("a ladder step touched a protected value")
    passed = rows[-1]["passed"]
    return {"steps_applied": applied, "rows": rows, "passed": passed,
            "outcome": ("fits" if not applied else f"fits after step {len(applied)}") if passed
            else "not run for compute"}


def su_cut_order(counts: Mapping[str, Mapping[str, int]], c_pick: Mapping[str, float], cap: float) -> dict[str, Any]:
    """Pick SU from counts only: n_pick distinct (config, target) picks per category and target x fresh seeds x
    c_pick(target); categories cut in SU_ORDER while over the cap (the last step halves the fresh seeds for every
    arm); "core" is never cut."""
    seeds, cut = 4, []

    def total() -> float:
        return sum(n * seeds * c_pick[t] for cat, by_target in counts.items() if cat not in cut
                   for t, n in by_target.items())

    rows = [{"cut": [], "seeds": seeds, "su": total()}]
    for step in SU_ORDER:
        if rows[-1]["su"] <= cap:
            break
        if step == "fresh_seeds_4003_4004":
            seeds = 2
        else:
            cut.append(step)
        rows.append({"cut": list(cut), "seeds": seeds, "su": total()})
    passed = rows[-1]["su"] <= cap
    return {"rows": rows, "passed": passed, "outcome": "fits" if passed else "primary not run for budget"}


def main(argv=None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--measure", required=True, help="measured and counted inputs (JSON)")
    p.add_argument("--caps", required=True, help="su_cap, concurrent_gpus, hours_to_window_end, a43_table_su_per_config")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    result = ladder(json.loads(Path(args.measure).read_text()), json.loads(Path(args.caps).read_text()))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    return result


if __name__ == "__main__":
    main()
