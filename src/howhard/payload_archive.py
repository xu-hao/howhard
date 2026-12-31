"""Lossless physical packing of frozen request and receipt history."""

from hashlib import sha256
import json
import re
import sqlite3

import zstandard as zstd

from .context import canonical
from .validation import FrozenReferenceError, HowHardError

MARKER = b"howhard-archive-v1\0"
LEGACY_REQUEST = re.compile(r"howhard-agent-request-v[1-8]\Z")
SLOTS = {
    "runs": (("read_state", "raw_rows"), "run"),
    "authored": (("read_state", "memory", "memories"), "memory"),
    "snapshot": (("snapshot", "memories"), "memory"),
    "receipt": (("semantic", "memories"), "memory"),
}


def _section(document, slot):
    path, kind = SLOTS[slot]
    holder = document
    for key in path[:-1]:
        if not isinstance(holder, dict):
            break
        holder = holder.get(key)
    return holder, path[-1], kind


def pack(kind, document, remember, compressor):
    """Replace complete history sections by ordered references to immutable entries."""
    if kind == "requests":
        fmt = document.get("format")
        if not isinstance(fmt, str) or not LEGACY_REQUEST.fullmatch(fmt):
            return None
        candidates = ("runs", "authored", "snapshot")
    else:
        candidates = ("receipt",)

    slots = []
    for slot in candidates:
        holder, field, entry_kind = _section(document, slot)
        entries = holder.get(field) if isinstance(holder, dict) else None
        if not isinstance(entries, list) or not entries or not all(
                isinstance(entry, dict) and isinstance(entry.get("id"), str)
                and (entry_kind == "run" or type(entry.get("version")) is int) for entry in entries):
            continue
        references = []
        for entry in entries:
            raw = canonical(entry)
            key = sha256(raw).hexdigest()
            ref = {"digest": key, "id": entry["id"]}
            if entry_kind == "memory":
                ref["version"] = entry["version"]
            remember(key, raw, entry_kind, ref)
            references.append(ref)
        holder[field] = references
        slots.append(slot)
    if not slots:
        return None
    return MARKER + compressor.compress(canonical({"document": document, "slots": slots}))


def read_entry(db, key, kind, ref, decompressor):
    identifier, version = ref["id"], ref.get("version")
    try:
        row = db.execute("SELECT payload FROM archived_history WHERE digest = ?", (key,)).fetchone()
        if row is None:
            raise FrozenReferenceError(kind, identifier, "missing", version=version)
        raw = decompressor.decompress(row[0])
    except (sqlite3.Error, zstd.ZstdError, TypeError) as exc:
        raise FrozenReferenceError(kind, identifier, "unreadable", version=version) from exc
    if sha256(raw).hexdigest() != key:
        raise FrozenReferenceError(kind, identifier, "changed", version=version)
    return raw


def decode(db, blob):
    """Recover the original JSON bytes from a plain or physically packed payload."""
    decompressor = zstd.ZstdDecompressor()
    if not isinstance(blob, bytes):
        raise HowHardError("payload store: expected a binary payload")
    if not blob.startswith(MARKER):
        return decompressor.decompress(blob)
    try:
        packed = json.loads(decompressor.decompress(blob[len(MARKER):]))
        document = packed["document"]
        for slot in packed["slots"]:
            holder, field, kind = _section(document, slot)
            holder[field] = [json.loads(read_entry(db, ref["digest"], kind, ref, decompressor))
                             for ref in holder[field]]
        return canonical(document) + b"\n"
    except FrozenReferenceError:
        raise
    except (KeyError, IndexError, TypeError, ValueError, zstd.ZstdError) as exc:
        raise HowHardError("payload store: corrupt archived payload") from exc


def entry_writer(db, compressor, *, has_archive=True, write=True):
    """Share verified archive values across every packed document in this operation."""
    decompressor = zstd.ZstdDecompressor()
    seen = set()

    def remember(key, raw, kind, ref):
        if key in seen:
            return None
        seen.add(key)
        if has_archive and db.execute("SELECT 1 FROM archived_history WHERE digest = ?", (key,)).fetchone():
            read_entry(db, key, kind, ref, decompressor)
            return None
        compressed = compressor.compress(raw)
        if write:
            db.execute("INSERT INTO archived_history VALUES (?, ?)", (key, compressed))
        return len(compressed)

    return remember
