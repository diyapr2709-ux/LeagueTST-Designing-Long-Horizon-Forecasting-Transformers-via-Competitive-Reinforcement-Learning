"""Count the distinct (config, target) picks of the deployment records before any pick trains (A42.14): config ids only.

Each record is one arena run (arena.RunRecord as JSON: arm, table_id, picks by budget). Only those three fields are
read; any value the record carries is never opened. A pick's SU category comes from its arm, target and budget:
arms of the random_2x, pg and portfolio family, and Claude and Fable arms, carry their own category; every other
arm's budget-10 picks are "budget_10", its picks on the ILI target "ili", and the rest "core" (never cut). A config
picked under several categories counts once, in the category cut last (it is trained once and serves every arm), and
(config, target) pairs reused from PICK_E4B are subtracted. The output is rl4_cost.su_cut_order's input.

    python scripts/rl4_pick_count.py --records runs.jsonl --arms arms.json --reused reused.json --out counts.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

FIELDS = ("arm", "table_id", "picks")
ARM_FAMILIES = ("core", "random_2x_pg_portfolio", "claude_fable")
KEEP_ORDER = ("core", "ili", "claude_fable", "budget_10", "random_2x_pg_portfolio")
"""Category precedence: the one cut last first (rl4_cost.SU_ORDER reversed, "core" never cut)."""


def category(arm_family: str, target: str, budget: str) -> str:
    if arm_family not in ARM_FAMILIES:
        raise ValueError(f"unknown arm family {arm_family!r}")
    if arm_family != "core":
        return arm_family
    if float(budget) == 10.0:
        return "budget_10"
    if str(target).upper().startswith("ILI"):
        return "ili"
    return "core"


def count_picks(records: Iterable[Mapping[str, Any]], arm_family: Mapping[str, str],
                reused: Iterable[tuple[str, str]] = ()) -> dict[str, dict[str, int]]:
    """Distinct (config, target) per category and target, minus the reused PICK_E4B pairs."""
    skip = {(str(c), str(t)) for c, t in reused}
    owner: dict[tuple[str, str], str] = {}
    for record in records:
        arm, target, picks = (record[f] for f in FIELDS)
        for budget, config in picks.items():
            if config is None or (str(config), str(target)) in skip:
                continue
            cat = category(arm_family[arm], target, budget)
            key = (str(config), str(target))
            if key not in owner or KEEP_ORDER.index(cat) < KEEP_ORDER.index(owner[key]):
                owner[key] = cat
    out: dict[str, dict[str, int]] = {}
    for (_, target), cat in owner.items():
        out.setdefault(cat, {}).setdefault(target, 0)
        out[cat][target] += 1
    return out


def main(argv=None) -> dict[str, dict[str, int]]:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--records", required=True)
    p.add_argument("--arms", required=True, help="arm to family: core, random_2x_pg_portfolio or claude_fable")
    p.add_argument("--reused", default=None, help="[[config, target], ...] reused from PICK_E4B")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    lines = Path(args.records).read_text().splitlines()
    records = [{f: json.loads(line)[f] for f in FIELDS} for line in lines if line.strip()]
    reused = [tuple(x) for x in json.loads(Path(args.reused).read_text())] if args.reused else []
    counts = count_picks(records, json.loads(Path(args.arms).read_text()), reused)
    Path(args.out).write_text(json.dumps(counts, indent=1, sort_keys=True) + "\n")
    return counts


if __name__ == "__main__":
    main()
