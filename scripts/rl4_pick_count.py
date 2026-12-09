"""Count the distinct (config, target) picks of the deployment records before any pick trains (A42.14): config ids only.

Each record is one arena run (arena.RunRecord as JSON: arm, table_id, picks by budget). Only those three fields are
read; any value the record carries is never opened. ``categories`` maps each arm to its SU category (rl4_cost's
SU_ORDER or "core"); the output, per category and target, is the input of rl4_cost.su_cut_order.

    python scripts/rl4_pick_count.py --records runs.jsonl --categories categories.json --out counts.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

FIELDS = ("arm", "table_id", "picks")


def count_picks(records: Iterable[Mapping[str, Any]], categories: Mapping[str, str],
                budgets: Iterable[str] | None = None) -> dict[str, dict[str, int]]:
    """Distinct (config, target) per category and target; a config picked by arms of two categories counts in the
    first category it meets in the order core, then rl4_cost.SU_ORDER (it is trained once and serves both)."""
    from rl4_cost import SU_ORDER

    order = ("core",) + SU_ORDER
    wanted = None if budgets is None else {str(b) for b in budgets}
    owner: dict[tuple[str, str], str] = {}
    for record in records:
        arm, target, picks = (record[f] for f in FIELDS)
        category = categories[arm]
        if category not in order:
            raise ValueError(f"unknown category {category!r} for arm {arm}")
        for budget, config in picks.items():
            if config is None or (wanted is not None and str(budget) not in wanted):
                continue
            key = (str(config), str(target))
            if key not in owner or order.index(category) < order.index(owner[key]):
                owner[key] = category
    out: dict[str, dict[str, int]] = {}
    for (_, target), category in owner.items():
        out.setdefault(category, {}).setdefault(target, 0)
        out[category][target] += 1
    return out


def main(argv=None) -> dict[str, dict[str, int]]:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--records", required=True)
    p.add_argument("--categories", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    lines = Path(args.records).read_text().splitlines()
    records = [{f: json.loads(line)[f] for f in FIELDS} for line in lines if line.strip()]
    counts = count_picks(records, json.loads(Path(args.categories).read_text()))
    Path(args.out).write_text(json.dumps(counts, indent=1, sort_keys=True) + "\n")
    return counts


if __name__ == "__main__":
    main()
