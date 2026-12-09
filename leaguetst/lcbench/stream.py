"""Streaming reader for LCBench's two JSON files, with test fields dropped at parse time.

Both files are one JSON object of the form {task: {config_id: object, ...}, ...}. data_2k_lw.json is about
1 GB and bench_full.json (inside bench_full.zip) about 6 GB, so neither is loaded whole: the reader walks the
two outer levels itself and decodes one config object at a time with json.JSONDecoder.raw_decode.

Test fields (A41, critic 3.1.7(d), configs/rq2lcb.json fields.test_field_rule): every key that contains the
substring "test" in any case is dropped by the decoder's object_pairs_hook as the object is built, at every depth,
so no test value is ever kept in a returned object. A task or config key containing "test" at the two outer levels
is skipped the same way (its object is decoded and discarded, never yielded).
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any, Callable, Iterator

from json.decoder import JSONDecodeError, scanstring

CHUNK = 1 << 22
MAX_OBJECT = 1 << 28  # a malformed object would otherwise pull the rest of a 6 GB file into memory
_WS = re.compile(r"[ \t\n\r]*")


def is_test_key(key: str) -> bool:
    """A41's test-field rule: the key contains "test" in any case."""
    return "test" in key.lower()


def drop_test_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """object_pairs_hook: build the object without any test key."""
    return {k: v for k, v in pairs if not is_test_key(k)}


def decoder(hook: Callable[[list[tuple[str, Any]]], Any] | None = None) -> json.JSONDecoder:
    """A decoder whose objects never hold a test key; ``hook`` (optional) then maps the remaining pairs."""
    if hook is None:
        return json.JSONDecoder(object_pairs_hook=drop_test_pairs)
    return json.JSONDecoder(object_pairs_hook=lambda pairs: hook([(k, v) for k, v in pairs if not is_test_key(k)]))


class StructureError(ValueError):
    """The file does not have the expected {task: {config_id: object}} structure."""


class _Buffer:
    """A text window over a stream, compacted on each refill."""

    def __init__(self, stream: io.TextIOBase, chunk: int):
        self.stream, self.chunk = stream, chunk
        self.text, self.pos, self.eof = "", 0, False

    def fill(self) -> bool:
        if self.eof:
            return False
        more = self.stream.read(self.chunk)
        if not more:
            self.eof = True
            return False
        self.text = self.text[self.pos:] + more
        self.pos = 0
        return True

    def skip_ws(self) -> None:
        while True:
            self.pos = _WS.match(self.text, self.pos).end()
            if self.pos < len(self.text):
                return
            if not self.fill():
                raise StructureError("unexpected end of file")

    def char(self) -> str:
        """The next non-space character, consumed."""
        self.skip_ws()
        ch = self.text[self.pos]
        self.pos += 1
        return ch

    def peek(self) -> str:
        self.skip_ws()
        return self.text[self.pos]

    def expect(self, ch: str) -> None:
        got = self.char()
        if got != ch:
            raise StructureError(f"expected {ch!r}, found {got!r}")

    def string(self) -> str:
        self.expect('"')
        while True:
            try:
                value, end = scanstring(self.text, self.pos)
            except JSONDecodeError:
                if not self.fill():
                    raise StructureError("unterminated key at end of file") from None
                continue
            self.pos = end
            return value

    def value(self, dec: json.JSONDecoder) -> Any:
        self.skip_ws()
        while True:
            try:
                value, end = dec.raw_decode(self.text, self.pos)
            except JSONDecodeError:
                if len(self.text) - self.pos > MAX_OBJECT:
                    raise StructureError(f"a config object is malformed or longer than {MAX_OBJECT} characters") from None
                if not self.fill():
                    raise StructureError("a config object does not end before the end of file") from None
                continue
            if not isinstance(value, dict):
                raise StructureError(f"a config entry is a {type(value).__name__}, not an object")
            self.pos = end
            return value

    def finish(self) -> None:
        while True:
            self.pos = _WS.match(self.text, self.pos).end()
            if self.pos < len(self.text):
                raise StructureError("text after the outer object")
            if not self.fill():
                return


def iter_configs(stream: io.TextIOBase, dec: json.JSONDecoder | None = None,
                 chunk: int = CHUNK) -> Iterator[tuple[str, str, dict[str, Any]]]:
    """Yield (task, config_id, object) in file order; test keys are dropped at every depth.

    A repeated task or a repeated config id within a task raises StructureError (JSON would keep the last).
    """
    dec = dec or decoder()
    buf = _Buffer(stream, chunk)
    buf.expect("{")
    seen_tasks: set[str] = set()
    if buf.peek() == "}":
        buf.pos += 1
        buf.finish()
        return
    while True:
        task = buf.string()
        if task in seen_tasks:
            raise StructureError(f"task {task!r} appears twice")
        seen_tasks.add(task)
        buf.expect(":")
        buf.expect("{")
        seen_ids: set[str] = set()
        if buf.peek() == "}":
            buf.pos += 1
        else:
            while True:
                cid = buf.string()
                if cid in seen_ids:
                    raise StructureError(f"config id {cid!r} appears twice in task {task!r}")
                seen_ids.add(cid)
                buf.expect(":")
                obj = buf.value(dec)
                if not is_test_key(task) and not is_test_key(cid):
                    yield task, cid, obj
                sep = buf.char()
                if sep == "}":
                    break
                if sep != ",":
                    raise StructureError(f"expected ',' or '}}' after a config object, found {sep!r}")
        sep = buf.char()
        if sep == "}":
            break
        if sep != ",":
            raise StructureError(f"expected ',' or '}}' after a task, found {sep!r}")
    buf.finish()


def open_lw(path: Path) -> io.TextIOBase:
    """data_2k_lw.json as text."""
    return open(path, encoding="utf-8")


def open_zip_member(path: Path, member: str) -> io.TextIOBase:
    """One member of a zip, streamed as text, never extracted."""
    archive = zipfile.ZipFile(path)
    names = archive.namelist()
    if member not in names:
        archive.close()
        raise StructureError(f"{path.name} has no member {member!r}")
    return io.TextIOWrapper(archive.open(member), encoding="utf-8")
