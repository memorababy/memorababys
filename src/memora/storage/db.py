"""SQLite connection setup and runtime capability checks."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from memora.config import Settings

MIN_SQLITE_VERSION = (3, 37, 0)


class DatabaseCapabilityError(RuntimeError):
    """Raised when the Python SQLite build lacks a required capability."""


def check_sqlite_capabilities() -> None:
    version = sqlite3.sqlite_version_info
    if version < MIN_SQLITE_VERSION:
        required = ".".join(map(str, MIN_SQLITE_VERSION))
        actual = ".".join(map(str, version))
        raise DatabaseCapabilityError(f"SQLite {required}+ is required; found {actual}")

    probe = sqlite3.connect(":memory:")
    try:
        probe.execute("CREATE VIRTUAL TABLE memora_fts5_probe USING fts5(content)")
        probe.execute("DROP TABLE memora_fts5_probe")
    except sqlite3.DatabaseError as exc:
        raise DatabaseCapabilityError("SQLite was built without the required FTS5 module") from exc
    finally:
        probe.close()


def connect(database_path: str | Path, settings: Settings | None = None) -> sqlite3.Connection:
    """Open one configured connection. Each request should own its connection."""
    active = settings or Settings(database_path=Path(database_path))
    active.validate()
    is_memory = str(database_path) == ":memory:"
    path = Path(database_path)
    if not is_memory:
        path = path.expanduser()
        path.resolve().parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(
        ":memory:" if is_memory else str(path),
        timeout=active.busy_timeout_ms / 1000,
        isolation_level=None,
    )
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA recursive_triggers = ON")
    connection.execute("PRAGMA secure_delete = ON")
    connection.execute(f"PRAGMA busy_timeout = {active.busy_timeout_ms}")
    connection.execute(f"PRAGMA cache_size = -{active.sqlite_cache_kib}")
    connection.execute("PRAGMA mmap_size = 0")
    if str(database_path) != ":memory:":
        connection.execute("PRAGMA journal_mode = WAL")
    return connection
