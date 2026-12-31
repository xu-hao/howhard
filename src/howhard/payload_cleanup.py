"""User-invoked, lossless compaction of historical payloads."""

from contextlib import closing
from hashlib import sha256
import shutil
import sqlite3

import zstandard as zstd

from . import _os_compat, payload_archive, payload_store, storage
from .validation import HowHardError
from .writes import WriteDependencyError


def _scan(db, *, apply=False):
    """Read one payload at a time, retaining just the archive keys seen so far."""
    counts = dict(requests=0, decisions=0, variants=0, byte_variants_kept=0,
                  archive_entries=0, archive_bytes=0, replaced_bytes=0, replacement_bytes=0)
    tables = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    compressor = zstd.ZstdCompressor(level=3)
    decompressor = zstd.ZstdDecompressor()
    record = payload_archive.entry_writer(db, compressor, has_archive="archived_history" in tables, write=apply)

    def remember(key, raw, kind, ref):
        size = record(key, raw, kind, ref)
        if size is not None:
            counts["archive_entries"] += 1
            counts["archive_bytes"] += size

    def compact(table, row_id, kind, identifier, variant=None):
        blob, = db.execute(f"SELECT payload FROM {table} WHERE rowid = ?", (row_id,)).fetchone()
        if not isinstance(blob, bytes):
            raise HowHardError(f"{kind}: expected a binary payload for {identifier}")
        if blob.startswith(payload_archive.MARKER):
            return
        try:
            raw = decompressor.decompress(blob)
        except (TypeError, zstd.ZstdError) as exc:
            raise HowHardError(f"{kind}: cannot read payload {identifier} for cleanup") from exc
        value, encoded = payload_store._validate_payload(kind, identifier, raw)
        if variant is not None and sha256(raw).hexdigest() != variant:
            raise HowHardError(f"{kind}: byte variant of {identifier} does not match its digest")
        if len(raw) != len(encoded) + 1 or not raw.endswith(b"\n") or not raw.startswith(encoded):
            counts["byte_variants_kept"] += 1
            return
        del raw, encoded
        packed = payload_archive.pack(kind, value, remember, compressor)
        if packed is None:
            return
        counts["variants" if variant is not None else kind] += 1
        counts["replaced_bytes"] += len(blob)
        counts["replacement_bytes"] += len(packed)
        if apply:
            db.execute(f"UPDATE {table} SET payload = ? WHERE rowid = ?", (packed, row_id))

    for kind in ("requests", "decisions"):
        if kind in tables:
            rows = db.execute(f"SELECT rowid, {kind[:-1]}_id FROM {kind} ORDER BY rowid").fetchall()
            for row_id, identifier in rows:
                compact(kind, row_id, kind, identifier)
    if "payload_variants" in tables:
        rows = db.execute("SELECT rowid, kind, payload_id, raw_sha256 FROM payload_variants ORDER BY rowid").fetchall()
        for row_id, kind, identifier, variant in rows:
            compact("payload_variants", row_id, kind, identifier, variant)
    return counts


def cleanup(config, *, dry_run=False):
    """Plan or explicitly compact copies, preserving payload IDs and exact JSON bytes."""
    path = payload_store._path(config)
    if _os_compat.is_link_or_junction(path):
        raise HowHardError(f"payload store: refusing symlink or junction at {path}")
    result = dict(dry_run=dry_run, requests=0, decisions=0, variants=0, byte_variants_kept=0,
                  archive_entries=0, payload_bytes_reclaimed=0, estimated_file_bytes_reclaimed=0,
                  file_bytes_reclaimed=0, required_free_bytes=0, available_free_bytes=0)
    if not path.exists():
        return result
    if not path.is_file():
        raise HowHardError("payload cleanup: expected a regular payload database file")
    if not (config.state_root / "store.json").is_file():
        raise HowHardError("payload cleanup: store has no project claim")

    boundary = storage.reading(config) if dry_run else storage.locked(config, operation="payload cleanup")
    try:
        with boundary:
            before = path.stat().st_size
            with closing(payload_store._connect(config)) as db:
                db.execute("BEGIN")
                page_size, = db.execute("PRAGMA page_size").fetchone()
                page_count, = db.execute("PRAGMA page_count").fetchone()
                free_pages, = db.execute("PRAGMA freelist_count").fetchone()
                plan = _scan(db)
            written = plan["replacement_bytes"] + plan["archive_bytes"]
            saved = plan["replaced_bytes"] - written
            if saved > 0:
                for key in ("requests", "decisions", "variants", "archive_entries"):
                    result[key] = plan[key]
                result["payload_bytes_reclaimed"] = saved
            result["byte_variants_kept"] = plan["byte_variants_kept"]
            result["estimated_file_bytes_reclaimed"] = free_pages * page_size + max(0, saved)
            result["available_free_bytes"] = shutil.disk_usage(path.parent).free
            if saved <= 0 and not free_pages:
                return result
            # Allow an expanded database during repacking, then SQLite's two-copy VACUUM
            # budget. The page allowance covers new rows, B-tree cells, and overflow pages.
            growth = 0
            if saved > 0:
                rows_written = sum(result[k] for k in ("requests", "decisions", "variants", "archive_entries"))
                growth = written + 4 * page_size * rows_written
            required = 2 * (max(before, page_count * page_size) + growth)
            result["required_free_bytes"] = required
            if dry_run:
                return result
            if result["available_free_bytes"] < required:
                raise HowHardError(f"payload cleanup: needs {required} free bytes; "
                                   f"{result['available_free_bytes']} available")
            with closing(payload_store._connect(config, write=True)) as db:
                if saved > 0:
                    with db:
                        db.execute("BEGIN IMMEDIATE")
                        _scan(db, apply=True)
                db.execute("VACUUM")
            result["file_bytes_reclaimed"] = before - path.stat().st_size
            return result
    except sqlite3.Error as exc:
        raise WriteDependencyError(config.state_root, "payload cleanup", str(exc)) from exc
