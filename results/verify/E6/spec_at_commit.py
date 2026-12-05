"""Was each E6 spec file (results/e6/*.json) at the run's recorded git commit identical to the file on disk now?
Walks commit -> tree objects by reading .git files directly (no git command); resolves pack deltas."""
import hashlib, json, struct, sys, zlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gitobj import OBJ, REPO, idx_entries

PACKS = [(idx.with_suffix(".pack"), idx_entries(idx)) for idx in sorted((OBJ / "pack").glob("*.idx"))]

def _read_varint_header(f):
    b = f.read(1)[0]; typ = (b >> 4) & 7; size = b & 15; shift = 4
    while b & 0x80:
        b = f.read(1)[0]; size |= (b & 0x7F) << shift; shift += 7
    return typ, size

def _inflate(f):
    d = zlib.decompressobj(); out = b""
    while not d.eof:
        c = f.read(4096)
        if not c: break
        out += d.decompress(c)
    return out

def _apply_delta(base, delta):
    i = 0
    def varint():
        nonlocal i
        v = 0; s = 0
        while True:
            b = delta[i]; i += 1; v |= (b & 0x7F) << s; s += 7
            if not b & 0x80: return v
    varint(); varint()
    out = bytearray()
    while i < len(delta):
        op = delta[i]; i += 1
        if op & 0x80:
            off = size = 0
            for k in range(4):
                if op & (1 << k): off |= delta[i] << (8 * k); i += 1
            for k in range(3):
                if op & (1 << (4 + k)): size |= delta[i] << (8 * k); i += 1
            size = size or 0x10000
            out += base[off:off + size]
        else:
            out += delta[i:i + op]; i += op
    return bytes(out)

def _packed(pack, offset):
    with open(pack, "rb") as f:
        f.seek(offset); typ, _ = _read_varint_header(f)
        if typ == 6:
            b = f.read(1)[0]; neg = b & 0x7F
            while b & 0x80:
                b = f.read(1)[0]; neg = ((neg + 1) << 7) | (b & 0x7F)
            delta = _inflate(f)
            btyp, base = _packed(pack, offset - neg)
            return btyp, _apply_delta(base, delta)
        if typ == 7:
            base_sha = f.read(20).hex(); delta = _inflate(f)
            btyp, base = obj(base_sha)
            return btyp, _apply_delta(base, delta)
        return {1: "commit", 2: "tree", 3: "blob", 4: "tag"}[typ], _inflate(f)

def obj(sha):
    loose = OBJ / sha[:2] / sha[2:]
    if loose.exists():
        raw = zlib.decompress(loose.read_bytes()); h, body = raw.split(b"\0", 1)
        return h.split()[0].decode(), body
    for pack, entries in PACKS:
        if sha in entries:
            return _packed(pack, entries[sha])
    raise KeyError(sha)

def tree_entries(sha):
    t, body = obj(sha); assert t == "tree"
    out = {}; i = 0
    while i < len(body):
        sp = body.index(b" ", i); nul = body.index(b"\0", sp)
        name = body[sp + 1:nul].decode(); out[name] = body[nul + 1:nul + 21].hex(); i = nul + 21
    return out

def blob_at(commit, path):
    t, body = obj(commit); assert t == "commit"
    tree = body.split(b"\n")[0].split()[1].decode()
    for part in path.split("/"):
        e = tree_entries(tree)
        if part not in e: return None
        tree = e[part]
    return tree

def git_blob_sha(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()

if __name__ == "__main__":
    checks = [("140c1d20f6ea2916e83b921842b75cd2de2a84ca", "results/e6/ETTh1_spec_patchtst42.json"),
              ("5a356822d8179a7a429fea3f56d9ee030ce1c1d3", "results/e6/ETTh1_spec_table_best.json"),
              ("9319fb3e8cd174a5e19b40b1b91133214c83304e", "results/e6/ILI_spec_baselines.json"),
              ("5a356822d8179a7a429fea3f56d9ee030ce1c1d3", "results/e6/ILI_spec_table_best_more_seeds.json"),
              ("140c1d20f6ea2916e83b921842b75cd2de2a84ca", "configs/patchtst42_etth1.yaml"),
              ("5a356822d8179a7a429fea3f56d9ee030ce1c1d3", "configs/patchtst42_etth1.yaml"),
              ("9319fb3e8cd174a5e19b40b1b91133214c83304e", "configs/patchtst42_ili.yaml"),
              ("5a356822d8179a7a429fea3f56d9ee030ce1c1d3", "configs/patchtst42_ili.yaml"),
              ("140c1d20f6ea2916e83b921842b75cd2de2a84ca", "leaguetst/table.py"),
              ("5a356822d8179a7a429fea3f56d9ee030ce1c1d3", "leaguetst/table.py"),
              ("9319fb3e8cd174a5e19b40b1b91133214c83304e", "leaguetst/table.py"),
              ("140c1d20f6ea2916e83b921842b75cd2de2a84ca", "leaguetst/models/patchtst.py"),
              ("5a356822d8179a7a429fea3f56d9ee030ce1c1d3", "leaguetst/models/patchtst.py"),
              ("9319fb3e8cd174a5e19b40b1b91133214c83304e", "leaguetst/models/patchtst.py")]
    lines = []
    for c, p in checks:
        then = blob_at(c, p)
        now = git_blob_sha((REPO / p).read_bytes())
        lines.append(f"{c[:10]} {p}: present at commit {then is not None}; identical to file on disk now {then == now}")
        if then and then != now and p.endswith(".json"):
            _, data = obj(then)
            a = json.loads(data); b = json.loads((REPO / p).read_text())
            lines.append(f"    parsed JSON equal: {a == b}")
    Path("spec_at_commit.txt").write_text("\n".join(lines) + "\n"); print("\n".join(lines))
