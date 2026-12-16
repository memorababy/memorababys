"""Portable, validated SQLite state handoff for MEMORA's stateless API."""

from __future__ import annotations

import base64
import binascii
import hashlib
import sqlite3
from contextlib import contextmanager
from collections.abc import Iterator

from memora.config import Settings
from memora.storage.db import connect
from memora.storage.integrity import check_database
from memora.storage.migrator import MigrationError, apply_migrations

# Keep base64 state small enough to fit inside the API's 5 MiB JSON request cap.
MAX_DATABASE_STATE_BYTES = 3 * 1024 * 1024
MAX_DATABASE_STATE_BASE64_CHARS = 4 * ((MAX_DATABASE_STATE_BYTES + 2) // 3)
_SQLITE_HEADER = b"SQLite format 3\x00"


class DatabaseStateError(ValueError):
    """Raised when a portable MEMORA database state is absent or invalid."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def initialize_database_state(connection: sqlite3.Connection) -> None:
    """Create a fresh MEMORA schema inside an already-open in-memory connection."""
    try:
        apply_migrations(connection)
        report = check_database(connection)
    except (sqlite3.DatabaseError, MigrationError) as exc:
        raise DatabaseStateError("database_state_initialization_failed") from exc
    if not report.ok:
        raise DatabaseStateError("database_state_integrity_failed")


def restore_database_state(connection: sqlite3.Connection, encoded_state: str) -> bytes:
    """Restore a bounded base64 SQLite image and validate MEMORA's schema/invariants."""
    if not isinstance(encoded_state, str) or not encoded_state.strip():
        raise DatabaseStateError("database_state_required")
    if len(encoded_state) > MAX_DATABASE_STATE_BASE64_CHARS:
        raise DatabaseStateError("database_state_too_large")
    try:
        raw = base64.b64decode(encoded_state.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error, ValueError):
        raise DatabaseStateError("database_state_invalid_encoding") from None
    if not raw or len(raw) > MAX_DATABASE_STATE_BYTES or not raw.startswith(_SQLITE_HEADER):
        raise DatabaseStateError("database_state_invalid")
    if not hasattr(connection, "deserialize"):
        raise DatabaseStateError("sqlite_state_transfer_unavailable")
    try:
        connection.deserialize(raw)
        # Connection-local protections are applied again after replacing main.
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA recursive_triggers = ON")
        connection.execute("PRAGMA secure_delete = ON")
        apply_migrations(connection)
        report = check_database(connection)
    except (sqlite3.DatabaseError, MigrationError) as exc:
        raise DatabaseStateError("database_state_invalid") from exc
    if not report.ok:
        raise DatabaseStateError("database_state_integrity_failed")
    return raw


def encode_database_state(connection: sqlite3.Connection) -> tuple[str, str, int]:
    """Serialize a consistent SQLite image as base64 plus its digest and byte size."""
    if connection.in_transaction:
        raise DatabaseStateError("database_state_transaction_open")
    try:
        raw = connection.serialize()
    except (AttributeError, sqlite3.DatabaseError) as exc:
        raise DatabaseStateError("database_state_serialization_failed") from exc
    if len(raw) > MAX_DATABASE_STATE_BYTES:
        raise DatabaseStateError("database_state_too_large")
    if not raw.startswith(_SQLITE_HEADER):
        raise DatabaseStateError("database_state_serialization_failed")
    encoded = base64.b64encode(raw).decode("ascii")
    return encoded, hashlib.sha256(raw).hexdigest(), len(raw)


def database_has_memories(connection: sqlite3.Connection, namespace: str) -> bool:
    """Return whether the selected namespace contains at least one source episode."""
    row = connection.execute(
        "SELECT EXISTS(SELECT 1 FROM episodes WHERE namespace = ? LIMIT 1)",
        (namespace,),
    ).fetchone()
    return bool(row[0])


@contextmanager
def database_state_connection(
    settings: Settings,
    encoded_state: str | None = None,
) -> Iterator[sqlite3.Connection]:
    """Open an isolated in-memory MEMORA database from state, or create a new one."""
    with connect(":memory:", settings) as connection:
        if encoded_state is None:
            initialize_database_state(connection)
        else:
            restore_database_state(connection, encoded_state)
        yield connection
