"""Check whether commit hashes exist in the repo's object store by reading .git files directly (no git command).

Parses loose objects and pack .idx (v2) files; for packed non-delta commits, inflates the object to read the
committer time. Read-only.
"""
from __future__ import annotations

import struct
import sys
import zlib
from pathlib import Path

REPO = Path("/Users/diyap/Desktop/LeagueTST-Designing-Long-Horizon-Forecasting-Transformers-via-Competitive-Reinforcement-Learning")
OBJ = REPO / ".git" / "objects"


def idx_entries(idx: Path) -> dict[str, int]:
    data = idx.read_bytes()
    assert data[:4] == b"\xfftOc" and struct.unpack(">I", data[4:8])[0] == 2, idx
    n = struct.unpack(">I", data[8 + 255 * 4: 8 + 256 * 4])[0]
    sha_off = 8 + 256 * 4
    crc_off = sha_off + 20 * n
    off_off = crc_off + 4 * n
    big_off = off_off + 4 * n
    out = {}
    for i in range(n):
        sha = data[sha_off + 20 * i: sha_off + 20 * (i + 1)].hex()
        o = struct.unpack(">I", data[off_off + 4 * i: off_off + 4 * (i + 1)])[0]
        if o & 0x80000000:
            j = o & 0x7FFFFFFF
            o = struct.unpack(">Q", data[big_off + 8 * j: big_off + 8 * (j + 1)])[0]
        out[sha] = o
    return out


def read_packed(pack: Path, offset: int) -> tuple[int, bytes] | None:
    with open(pack, "rb") as f:
        f.seek(offset)
        b = f.read(1)[0]
        typ = (b >> 4) & 7
        while b & 0x80:
            b = f.read(1)[0]
        if typ not in (1, 2, 3, 4):
            return typ, b""  # delta object, not resolved here
        d = zlib.decompressobj()
        out = b""
        while not d.eof:
            chunk = f.read(4096)
            if not chunk:
                break
            out += d.decompress(chunk)
        return typ, out


def lookup(sha: str) -> dict:
    loose = OBJ / sha[:2] / sha[2:]
    if loose.exists():
        raw = zlib.decompress(loose.read_bytes())
        header, body = raw.split(b"\0", 1)
        return {"where": "loose", "type": header.split()[0].decode(), "body": body.decode(errors="replace")}
    for idx in sorted((OBJ / "pack").glob("*.idx")):
        entries = idx_entries(idx)
        if sha in entries:
            got = read_packed(idx.with_suffix(".pack"), entries[sha])
            names = {1: "commit", 2: "tree", 3: "blob", 4: "tag", 6: "ofs_delta", 7: "ref_delta"}
            typ, body = got
            return {"where": idx.name, "type": names.get(typ, str(typ)), "body": body.decode(errors="replace")}
    return {"where": None}


if __name__ == "__main__":
    for sha in sys.argv[1:]:
        r = lookup(sha)
        print(sha, r.get("where"), r.get("type"))
        if r.get("body"):
            for line in r["body"].splitlines()[:8]:
                print("   ", line)
