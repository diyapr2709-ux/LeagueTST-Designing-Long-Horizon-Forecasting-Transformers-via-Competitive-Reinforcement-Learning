"""XT-derived outputs without display, and the freeze record's hashes (A42.5's A40 Order, A42.23 CG19).

No attempt-4 output that is a function of XT s296 values (per-table training returns, the tpe_warm and portfolio
config lists, the leave-one-family-out rows, the first-proposal probe on Tier C tables) is shown to anyone before
RQ3X stage T has run or prereg/final_v2.json is committed; automated checks may read the files. ``write_hidden``
writes such an output to its file and returns only its sha256 (nothing is printed or logged), and
``write_freeze_record`` writes the freeze record, which carries the sha256 of each XT-derived output and of the
frozen adapters, never a value: every entry must be a 64-hex digest, or the record is refused.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

XT_DERIVED = ("per_table_returns", "tpe_warm", "portfolio", "leave_one_family_out", "first_proposal_probe")
"""A42.5's XT-derived outputs (A40, Order)."""
DIGEST = re.compile(r"[0-9a-f]{64}")


def write_hidden(path: str | Path, body: Any, lines: bool = False) -> str:
    """Write ``body`` as JSON (one line per item with ``lines``) and return the file's sha256; nothing is shown."""
    from leaguetst.rl4.tablefile import plain

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if lines:
        text = "".join(json.dumps(plain(row), sort_keys=True) + "\n" for row in body)
    else:
        text = json.dumps(plain(body), indent=1, sort_keys=True) + "\n"
    path.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def file_digest(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_freeze_record(path: str | Path, xt_derived: Mapping[str, str | Path], adapters: Mapping[str, str],
                        other: Mapping[str, str] | None = None) -> dict[str, Any]:
    """The freeze record: the sha256 of every XT-derived output (a file path is hashed here, a digest is taken as
    given), of every frozen adapter and of any other frozen file. Every value is a 64-hex digest; an unknown
    XT-derived name, a missing one or a non-digest value is refused."""
    unknown = sorted(set(xt_derived) - set(XT_DERIVED))
    missing = sorted(set(XT_DERIVED) - set(xt_derived))
    if unknown or missing:
        raise ValueError(f"the freeze record's XT-derived outputs are {XT_DERIVED}; unknown {unknown}, missing {missing}")

    def digest_of(value: str | Path) -> str:
        if isinstance(value, Path) or (isinstance(value, str) and not DIGEST.fullmatch(value)
                                       and Path(value).is_file()):
            return file_digest(value)
        return str(value)

    record = {"xt_derived_sha256": {k: digest_of(v) for k, v in sorted(xt_derived.items())},
              "adapters_sha256": dict(sorted(adapters.items())), "other_sha256": dict(sorted((other or {}).items()))}
    bad = [f"{section}.{k}" for section, entries in record.items() for k, v in entries.items()
           if not DIGEST.fullmatch(str(v))]
    if bad:
        raise ValueError(f"the freeze record carries hashes only; not a sha256: {bad}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    return record


def hashes_only(record: Mapping[str, Any]) -> Iterable[str]:
    """Every leaf of a freeze record that is not a 64-hex digest (empty for a valid record)."""
    for section, entries in record.items():
        for key, value in (entries.items() if isinstance(entries, Mapping) else [(section, entries)]):
            if not DIGEST.fullmatch(str(value)):
                yield f"{section}.{key}"
