"""Ledger reader that only parses rows of allowed items.

Every occurrence of "item": "<x>" in the raw line must be in ALLOWED, or the
line is skipped unparsed. Nothing about skipped lines is printed or counted.
"""
import json
import re

ALLOWED = {"E1", "E3b", "E6", "PICK"}
ITEM_RE = re.compile(r'"item":\s*"([^"]*)"')
LEDGER = ("/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-"
          "Reinforcement-Learning/.claude/worktrees/agent-a9239ab6172aeee2a/results/ledger.jsonl")


def rows(items):
    items = set(items)
    assert items <= ALLOWED
    with open(LEDGER) as fh:
        for line in fh:
            found = ITEM_RE.findall(line)
            if not found or any(f not in items for f in found):
                continue
            r = json.loads(line)
            if r.get("item") in items:
                yield r
