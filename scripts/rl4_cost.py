"""Attempt 4's compute projection, cut ladder, training booking cap and SU order (A42.14 with the critic's W1).

Per eligible card type c the smoke measures (measure.json): the 2-table rollout time and the per-group update time of
a grpo-type and a league-type update, t_V, t_F, t_D, t_H and the billed rate r_c (sacct). Then t_G = rollout x 20 +
per-group update x 32 (t_L likewise) and t_E = 32 x t_V. Each stage (SFT, training, gates, deployment) runs on the
eligible card with the smallest r_c x its hours there. SU_GPU = 2 (sum over those stages of r_c x H) is checked
against C_train, and H_total = 2 (H_smoke + the stages' hours) over 4 concurrent jobs against 0.8 of the hours to the
window's end; A43's table SU is checked on its own against the 1,000 SU MIG booking. While the projection fails, the
ladder applies one step at a time: (1) uniform_v3 5 to 3 policies, (2) train_fraction 0.5, (3) 8 searches per table,
(4) 1 inner epoch, (5) 100 updates, (6) 16 tables (one draw of 20), (7) no shuffled_v3; past step 7, "not run for
compute". league_v3, grpo_v3 and sft_v3 keep 5 at every step. ``c_train`` computes the training booking cap from
zrun's registry before each smoke job; ``h100_smoke_needed`` is A42.13 row 2's rule for the second smoke.

    python scripts/rl4_cost.py --measure a100=measure_a100.json [h100=...] --inputs inputs.json --out cost.json
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping

LADDER = ("uniform_3_policies", "train_fraction_0.5", "searches_8", "inner_epochs_1", "updates_100", "tables_16",
          "no_shuffled_v3")
STAGES = ("sft", "train", "gate", "deploy")
CARD_MEASURED = ("t_G_rollout2", "t_G_group", "t_L_rollout2", "t_L_group", "t_V", "t_F", "t_D", "t_H", "r")
COUNTED = ("R", "n_V", "n_HPOB", "H_smoke", "C_train", "hours_to_window_end", "a43_table_su_per_config")
SU_ORDER = ("random_2x_pg_portfolio", "budget_10", "claude_fable", "ili", "fresh_seeds_4003_4004")
LEAGUETST_CAP, XT_APPROVAL, RQ3X_BOOKING, PICK_BOOKING, MIG_BOOKING = 4000.0, 1500.0, 500.0, 1000.0, 1000.0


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


def update_seconds(card: Mapping[str, float], kind: str, plan: Plan) -> float:
    """t_G or t_L under a plan: the 2-table rollout x (tables drawn / 2) and the per-group update x groups kept, the
    update scaled by searches per group, train_fraction and inner epochs; a league rollout's 3 LLM rivals per table do
    not shrink with the searches."""
    drawn = 40 if plan.tables == 32 else 20
    searches = plan.searches / 16 if kind == "G" else (plan.searches + 3) / (16 + 3)
    rollout = card[f"t_{kind}_rollout2"] * drawn / 2 * searches
    update = card[f"t_{kind}_group"] * plan.tables * plan.searches / 16 * plan.train_fraction * plan.inner_epochs / 2
    return rollout + update


def stage_hours(card: Mapping[str, float], m: Mapping[str, Any], plan: Plan) -> dict[str, float]:
    t_e = 32 * card["t_V"]
    evals = plan.updates / 10
    train = ((plan.grpo + plan.shuffled) * (plan.updates * update_seconds(card, "G", plan) + evals * t_e)
             + (plan.league + plan.uniform) * (plan.updates * update_seconds(card, "L", plan) + evals * t_e)) / 3600
    sft = plan.sft * 2 * (m["R"] / 1000) * card["t_F"] / 3600
    p_llm = plan.league + plan.grpo + plan.uniform + plan.shuffled + plan.sft + 1
    gate = m["n_V"] * 4 * (3 + 2 * p_llm) * card["t_V"] / 3600
    deploy = ((2 * 100 * 14 + 20) * card["t_D"] + m["n_HPOB"] * 25 * 6 * card["t_H"] + 4 * 100 * 6 * card["t_D"]) / 3600
    return {"sft": sft, "train": train, "gate": gate, "deploy": deploy}


def project(cards: Mapping[str, Mapping[str, float]], m: Mapping[str, Any], plan: Plan) -> dict[str, Any]:
    """SU_GPU against C_train and the wall time against the calendar, each stage on its cheapest eligible card."""
    hours = {c: stage_hours(v, m, plan) for c, v in cards.items()}
    chosen = {s: min(cards, key=lambda c: cards[c]["r"] * hours[c][s]) for s in STAGES}
    su_gpu = 2 * sum(cards[chosen[s]]["r"] * hours[chosen[s]][s] for s in STAGES)
    h_total = 2 * (m["H_smoke"] + sum(hours[chosen[s]][s] for s in STAGES))
    fits_su, fits_time = su_gpu <= m["C_train"], h_total / 4 <= 0.8 * m["hours_to_window_end"]
    return {"plan": asdict(plan), "cards": chosen, "su_gpu": su_gpu, "h_total": h_total, "fits_su": fits_su,
            "fits_time": fits_time, "passed": fits_su and fits_time}


def ladder(cards: Mapping[str, Mapping[str, float]], m: Mapping[str, Any]) -> dict[str, Any]:
    """The projection, then one ladder step at a time while it fails; plus A43's table SU against its own booking."""
    missing = [k for k in COUNTED if k not in m] + [f"{c}.{k}" for c, v in cards.items() for k in CARD_MEASURED
                                                    if k not in v]
    if missing:
        raise ValueError(f"inputs missing {missing}; every input is measured or counted, never assumed")
    if not cards:
        raise ValueError("no eligible card type")
    plan, rows, applied = Plan(), [project(cards, m, Plan())], []
    for step in LADDER:
        if rows[-1]["passed"]:
            break
        plan = apply(plan, step)
        applied.append(step)
        rows.append({"step": step, **project(cards, m, plan)})
        if any(getattr(plan, k) != v for k, v in PROTECTED.items()):
            raise AssertionError("a ladder step touched a protected value")
    passed = rows[-1]["passed"]
    su_tables = 2 * sum(296 * c for c in m["a43_table_su_per_config"])
    return {"steps_applied": applied, "rows": rows, "passed": passed, "C_train": m["C_train"],
            "outcome": ("fits" if not applied else f"fits after step {len(applied)}") if passed
            else "not run for compute",
            "su_tables": su_tables, "su_tables_fits": su_tables <= MIG_BOOKING}


def h100_smoke_needed(a100: Mapping[str, Any], c_train: float) -> bool:
    """A42.13 row 2 (W2): smoke H100 only if A100 failed (b) or (c); or A100's projection fails only on wall time; or
    A100's SU_GPU at ladder step 7 is at most 1.5 x C_train; or A100 passes at some step and its SU_GPU at the step
    before is at most 1.5 x C_train. ``a100`` holds failed_b, failed_c and A100's ladder result."""
    if a100["failed_b"] or a100["failed_c"]:
        return True
    rows = a100["ladder"]["rows"]
    if not a100["ladder"]["passed"]:
        last = rows[-1]
        return (last["fits_su"] and not last["fits_time"]) or last["su_gpu"] <= 1.5 * c_train
    return len(rows) > 1 and rows[-2]["su_gpu"] <= 1.5 * c_train


def c_train(registry: Iterable[Mapping[str, Any]], balance: float, xt_committed_outstanding: float | None = None,
            xt_pattern: str = r"(^|[-_])xt([-_]|$)", rq3x_pattern: str = r"rq3x") -> dict[str, Any]:
    """C_train = 4,000 - S_spent - B_XT - B_RQ3X - B_pick from zrun's registry (A42.14 with W1), never above the
    msai635-class balance: S_spent sums measured SU of fetched jobs and the worst case of jobs not yet fetched; B_XT is
    1,500 minus XT's spend until every XT spec is committed (then ``xt_committed_outstanding``); B_RQ3X is 500 minus
    RQ3X's spend; B_pick is 1,000."""
    submitted, used = {}, {}
    for row in registry:
        if row.get("event") in ("submit", "external"):
            submitted[row["name"]] = float(row.get("worst_su", 0.0))
        elif row.get("event") == "fetch" and "su_used" in row:
            used[row.get("name") or row.get("job")] = float(row["su_used"])
    spend = {name: used.get(name, worst) for name, worst in submitted.items()}
    spend.update({n: v for n, v in used.items() if n not in spend})
    s_spent = sum(spend.values())
    xt = sum(v for n, v in spend.items() if re.search(xt_pattern, str(n), re.IGNORECASE))
    rq3x = sum(v for n, v in spend.items() if re.search(rq3x_pattern, str(n), re.IGNORECASE))
    b_xt = max(XT_APPROVAL - xt, 0.0) if xt_committed_outstanding is None else xt_committed_outstanding
    b_rq3x = max(RQ3X_BOOKING - rq3x, 0.0)
    value = min(LEAGUETST_CAP - s_spent - b_xt - b_rq3x - PICK_BOOKING, balance)
    return {"C_train": value, "S_spent": s_spent, "B_XT": b_xt, "B_RQ3X": b_rq3x, "B_pick": PICK_BOOKING,
            "balance": balance, "outcome": "positive" if value > 0 else "not run for compute"}


def su_cut_order(counts: Mapping[str, Mapping[str, int]], c_pick: Mapping[str, float], cap: float) -> dict[str, Any]:
    """Pick SU from counts only: per category and target, (distinct picks x fresh seeds - reused PICK_E4B rows, which
    are seeds 4001 and 4002 only) x c_pick(target); categories cut in SU_ORDER while over the cap (the last step drops
    seeds 4003 and 4004 for every arm); "core" is never cut."""
    seeds, cut = 4, []

    def total() -> float:
        return sum((cell["configs"] * seeds - cell["reused_rows"]) * c_pick[t] for cat, by_target in counts.items()
                   if cat not in cut for t, cell in by_target.items())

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


def card_inputs(measure: Mapping[str, Any]) -> dict[str, float] | None:
    """A smoke's measure.json as one card's inputs; None when the card is not eligible (no bfloat16, a failure of
    (b) or (c), or stopped at its time limit)."""
    if not (measure.get("bf16_supported") and measure.get("passed")) or measure.get("stopped_at_limit"):
        return None
    return {k: float(measure[k]) for k in CARD_MEASURED}


def main(argv=None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--measure", nargs="+", required=True, help="card=measure.json, one per smoked card type")
    p.add_argument("--inputs", required=True, help="R, n_V, n_HPOB, H_smoke, C_train, hours_to_window_end, "
                                                   "a43_table_su_per_config")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    cards = {}
    for item in args.measure:
        card, path = item.split("=", 1)
        inputs = card_inputs(json.loads(Path(path).read_text()))
        if inputs is not None:
            cards[card] = inputs
    result = ladder(cards, json.loads(Path(args.inputs).read_text()))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    return result


if __name__ == "__main__":
    main()
