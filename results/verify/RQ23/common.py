"""Verifier helpers for the RQ23 re-score (A24 addendum 4, A37, A38, A39). Nothing here imports scripts/."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HEAD = "4c9602695e274d9c9f86e9fa9fbd85aa482744b8"


def read_ledger(path: Path | None = None) -> list[dict]:
    """Every row of results/ledger.jsonl in file order (own JSON-lines reader)."""
    path = path or ROOT / "results" / "ledger.jsonl"
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(a, b, tol: float) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    if isinstance(a, (list, tuple, dict)) or isinstance(b, (list, tuple, dict)):
        return a == b
    x, y = float(a), float(b)
    if math.isnan(x) or math.isnan(y):
        return math.isnan(x) and math.isnan(y)
    return abs(x - y) <= tol


class Comparer:
    """Collects the maximum absolute difference and every mismatch between a file's values and mine."""

    def __init__(self, tol: float = 1e-9):
        self.tol = tol
        self.max_diff = 0.0
        self.count = 0
        self.mismatches: list[str] = []

    def check(self, name: str, recorded, mine) -> None:
        self.count += 1
        if isinstance(recorded, (int, float)) and not isinstance(recorded, bool) and isinstance(mine, (int, float)) \
                and not isinstance(mine, bool) and math.isfinite(float(recorded)) and math.isfinite(float(mine)):
            self.max_diff = max(self.max_diff, abs(float(recorded) - float(mine)))
        if not close(recorded, mine, self.tol):
            self.mismatches.append(f"{name}: file {recorded!r}, verifier {mine!r}")

    def summary(self) -> dict:
        return {"values_compared": self.count, "max_abs_diff": self.max_diff, "mismatches": self.mismatches,
                "tolerance": self.tol}
