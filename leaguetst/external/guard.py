"""Deny guard for external tasks: the held-out targets and their relatives never become a table.

Names are matched without regard to case, twice: as written, with word-boundary patterns (DENIED), and
with every character other than a letter or digit removed (COMPACT), so "ETT-h1", "ETT_h1", "ETTh1T336",
"nationalillness" and "transformer_oil_temperature" are caught too. Always refused: ETTh1 and ETTm1 (one
transformer at two resolutions, and its oil temperature target), ILI, ILITOTAL and national_illness, any
name containing "flu" (influenza, FluView, FluNet included), CDC ILINet, NREVSS, COVID-19, pneumonia and
other respiratory surveillance, and the skipped KDD Cup 2018 air-quality set (external README decisions 4
and 12). ETTh2 and ETTm2 (the sister transformer of ETTh1) are refused unless the caller passes the
ablation flag. A refusal raises :class:`DeniedSource`; nothing is written before the checks. Names are
only half of it: leaguetst.external.fingerprint refuses a renamed copy by its values.

The external MANIFEST.json is read as well: a dataset must have role ``main_training``, or
``ablation_only`` with the flag; its firewall decision must start with ALLOWED; an ablation-only or
ETTh2/ETTm2 entry must record a cut and a last kept timestamp before ``ETT_CUTOFF``. Only the entry's
``name`` may carry the exact phrase "no influenza" or "no flu" (Project Tycho's name); any other negation
("no ETTh1", "non ILI", "without covid") is not honoured, and every other field, every column and every
category value is matched as it is. Text is NFKC-normalised before matching. A file is read only when the manifest lists it, and
an archive (zip, tar) never is: its members are not the listed file.

A source file whose SHA-256 equals a file named in the repository's data/trainval/MANIFEST.json (the
trainval copies or the full files they were cut from), or the uncut original of a cut external file, is
refused too, so a renamed copy is caught by content as well as by name.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_TRAINVAL_MANIFEST = REPO_ROOT / "data" / "trainval" / "MANIFEST.json"

DENIED = (
    ("ETTh1 or ETTm1", re.compile(r"(?<![a-z])ett[hm]?1(?![0-9])")),
    ("ILI", re.compile(r"(?<![a-z])ili")),
    ("national_illness", re.compile(r"illness")),
    ("influenza", re.compile(r"influenza")),
    ("flu", re.compile(r"(?<![a-z])flu(?![a-z])")),
    ("FluView", re.compile(r"fluview")),
    ("FluNet", re.compile(r"flunet")),
    ("ILINet", re.compile(r"ilinet")),
    ("NREVSS", re.compile(r"nrevss")),
    ("COVID-19", re.compile(r"covid|sars[-_ ]?cov|coronavirus")),
    ("pneumonia", re.compile(r"pneumonia")),
    ("respiratory surveillance", re.compile(r"respiratory")),
    ("KDD Cup 2018", re.compile(r"kdd[-_ ]*cup[-_ ]*2018")),
)
COMPACT = (
    ("flu or influenza", re.compile(r"flu")),
    ("ILINet", re.compile(r"ilinet")),
    ("ILI", re.compile(r"ilitotal|weightedili")),
    ("national_illness", re.compile(r"illness")),
    ("COVID-19", re.compile(r"covid|sarscov|coronavirus")),
    ("ETTh1 or ETTm1", re.compile(r"ett[hm]?1(?![0-9])")),
    ("transformer oil temperature", re.compile(r"transformeroil|oiltemp")),
    ("NREVSS", re.compile(r"nrevss")),
    ("pneumonia", re.compile(r"pneumonia")),
    ("respiratory surveillance", re.compile(r"respiratory")),
    ("KDD Cup 2018", re.compile(r"kddcup2018")),
)
ETT2_LABEL = "ETTh2 or ETTm2"
ABLATION_ONLY = ((ETT2_LABEL, re.compile(r"(?<![a-z])ett[hm]?2(?![0-9])")),)
COMPACT_ABLATION_ONLY = ((ETT2_LABEL, re.compile(r"ett[hm]?2(?![0-9])")),)
SEPARATORS = re.compile(r"[^a-z0-9]+")
# Only the exact phrase "no influenza" or "no flu" is dropped, and only from a manifest entry's name field.
NEGATED_WORD = re.compile(r"(?<![a-z])no[-_ ]+(?:influenza|flu)(?![a-z])")
ARCHIVES = (".zip", ".tar", ".tgz", ".tar.gz", ".tar.bz2", ".tar.xz", ".7z", ".rar")

# Fields of an external MANIFEST.json entry that name the data. Free-text fields (cut reasons, firewall
# notes, warnings) mention ETTh1 and ILI on purpose and are not scanned.
IDENTIFYING_FIELDS = ("name", "folder", "source_url", "source_repo", "upstream", "variable_names",
                      "variables_detail", "diseases", "columns")
NEGATION_FIELDS = ("name",)

ROLES = ("main_training", "ablation_only")
# ETTh1's validation ends at row 11,520 of the hourly file that starts 2016-07-01 00:00
# (data/trainval/MANIFEST.json); every later timestamp of ETT's second transformer is held out.
ETT_CUTOFF = "2017-10-24 00:00:00"


class DeniedSource(ValueError):
    """Raised when a dataset, file, column or manifest entry names a held-out target or a relative."""


def match(text: str, allow_ett2: bool = False, negation: bool = False) -> str:
    """The label of the first denied pattern found in ``text`` as written or without separators, or "".

    With ``negation``, the phrase "no influenza" or "no flu" is removed first; no other negation is honoured.
    Text is NFKC-normalised first, so fullwidth or compatibility characters cannot hide a denied name.
    """
    low = unicodedata.normalize("NFKC", str(text)).lower()
    if negation:
        low = NEGATED_WORD.sub(" ", low)
    compact = SEPARATORS.sub("", low)
    for label, pattern in DENIED + (() if allow_ett2 else ABLATION_ONLY):
        if pattern.search(low):
            return label
    for label, pattern in COMPACT + (() if allow_ett2 else COMPACT_ABLATION_ONLY):
        if pattern.search(compact):
            return label
    return ""


def check_names(names: Iterable[Any], what: str, allow_ett2: bool = False, negation: bool = False) -> None:
    """Refuse when any of ``names`` matches the deny list."""
    for name in names:
        label = match(str(name), allow_ett2, negation)
        if label:
            hint = " (allowed only with the ETTh2/ETTm2 ablation flag)" if label == ETT2_LABEL else ""
            raise DeniedSource(f"{what} {str(name)!r} matches the deny list ({label}){hint}")


def _strings(value: Any) -> list[str]:
    """Every string in ``value``, dictionary keys included."""
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in [str(k), *_strings(v)]]
    if isinstance(value, (list, tuple)):
        return [s for v in value for s in _strings(v)]
    return [] if value is None else [str(value)]


def check_entry(entry: dict[str, Any], allow_ett2: bool = False) -> None:
    """Refuse an external MANIFEST.json entry whose identifying fields or file names match the deny list."""
    for field in IDENTIFYING_FIELDS:
        check_names(_strings(entry.get(field)), f"manifest field {field}", allow_ett2, field in NEGATION_FIELDS)
    check_names(list(entry.get("files") or {}), "manifest file", allow_ett2)


def is_ett2(entry: dict[str, Any]) -> bool:
    """Whether the entry's name, folder or files name ETTh2 or ETTm2."""
    texts = [entry.get("name", ""), entry.get("folder", ""), *(entry.get("files") or {})]
    return any(match(t) == ETT2_LABEL for t in texts)


def check_not_archive(path: str | Path) -> None:
    """Refuse an archive: its members, not the listed file, would be read."""
    if str(path).lower().endswith(ARCHIVES):
        raise DeniedSource(f"{path} is an archive; only extracted files the manifest lists are read")


def check_role(entry: dict[str, Any], allow_ett2: bool = False, cutoff: str = ETT_CUTOFF) -> str:
    """Refuse an entry whose role, firewall decision or cut does not allow a task; return its role."""
    name = entry.get("name", entry.get("folder", "?"))
    role = entry.get("role")
    if role not in ROLES:
        raise DeniedSource(f"dataset {name!r} has role {role!r}; a task needs one of {list(ROLES)}")
    if role == "ablation_only" and not allow_ett2:
        raise DeniedSource(f"dataset {name!r} is ablation_only; it needs the ETTh2/ETTm2 ablation flag")
    decision = str(entry.get("firewall_decision", ""))
    if not decision.upper().startswith("ALLOWED"):
        raise DeniedSource(f"dataset {name!r}: firewall decision {decision[:60]!r} does not start with ALLOWED")
    if role == "ablation_only" or is_ett2(entry):
        last = entry.get("last_timestamp_kept")
        if not entry.get("cut_applied") or not isinstance(last, str) or not last[:19] < cutoff:
            raise DeniedSource(f"dataset {name!r} is not recorded as cut before {cutoff} (last kept {last!r})")
    return role


def held_out_digests(manifest_path: str | Path = REPO_TRAINVAL_MANIFEST) -> set[str]:
    """SHA-256 values of the held-out trainval copies and their full source files."""
    path = Path(manifest_path)
    if not path.exists():
        return set()
    datasets = json.loads(path.read_text(encoding="utf-8")).get("datasets", {})
    return {entry[key] for entry in datasets.values() for key in ("sha256", "source_sha256") if entry.get(key)}


def check_digest(digest: str, manifest_path: str | Path = REPO_TRAINVAL_MANIFEST) -> None:
    """Refuse a file whose bytes equal a held-out file."""
    if digest in held_out_digests(manifest_path):
        raise DeniedSource(f"file SHA-256 {digest[:12]} equals a held-out file in {manifest_path}")


def uncut_digests(external_manifest: dict[str, Any]) -> set[str]:
    """SHA-256 values of the uncut originals the external manifest records for its cut files."""
    return {e["original_file"]["sha256"] for e in external_manifest.get("datasets", [])
            if isinstance(e.get("original_file"), dict) and e["original_file"].get("sha256")}


def check_uncut(digest: str, external_manifest: dict[str, Any]) -> None:
    """Refuse a file whose bytes equal the uncut original of a cut external file."""
    if digest in uncut_digests(external_manifest):
        raise DeniedSource(f"file SHA-256 {digest[:12]} equals the uncut original of a cut file")


def check_outside_repo(path: str | Path, what: str, repo_root: str | Path = REPO_ROOT) -> Path:
    """Resolve ``path`` and refuse it when it lies inside the repository."""
    resolved = Path(path).expanduser().resolve()
    root = Path(repo_root).resolve()
    if resolved == root or root in resolved.parents:
        raise DeniedSource(f"{what} {resolved} is inside the repository; external data lives outside it")
    return resolved
