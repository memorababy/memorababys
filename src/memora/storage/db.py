"""SQLite connection setup and runtime capability checks."""

from __future__ import annotations

import os
import sqlite3
import stat
from pathlib import Path
from types import TracebackType
from typing import Literal

from memora.config import Settings

MIN_SQLITE_VERSION = (3, 37, 0)
_PRIVATE_FILE_MODE = 0o600
_PRIVATE_DIRECTORY_MODE = 0o700


class DatabaseCapabilityError(RuntimeError):
    """Raised when the Python SQLite build lacks a required capability."""


class _ClosingConnection(sqlite3.Connection):
    """Give ``with connect(...)`` deterministic close semantics."""

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> Literal[False]:
        try:
            super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()
        return False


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


def _create_private_parents(parent: Path) -> None:
    """Create missing database directories with owner-only access."""
    missing: list[Path] = []
    current = parent
    while not current.exists():
        missing.append(current)
        if current.parent == current:
            break
        current = current.parent
    for directory in reversed(missing):
        try:
            directory.mkdir(mode=_PRIVATE_DIRECTORY_MODE)
        except FileExistsError as exc:
            if directory.is_symlink() or not directory.is_dir():
                raise DatabaseCapabilityError("database parent path is not a directory") from exc


def _secure_regular_file(path: Path, *, create: bool) -> None:
    """Reject symlinks/non-files and ensure an existing SQLite file is private."""
    if path.is_symlink():
        raise DatabaseCapabilityError("SQLite database and sidecar paths must not be symlinks")

    if not path.exists() and create:
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        flags |= getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(path, flags, _PRIVATE_FILE_MODE)
        except FileExistsError:
            pass
        else:
            os.close(descriptor)

    if not path.exists():
        return
    if path.is_symlink() or not path.is_file():
        raise DatabaseCapabilityError("SQLite database and sidecar paths must be regular files")
    try:
        os.chmod(path, _PRIVATE_FILE_MODE)
    except OSError as exc:
        raise DatabaseCapabilityError("could not restrict SQLite file permissions") from exc


def _secure_sqlite_paths(database_path: Path, *, create_database: bool = False) -> None:
    _secure_regular_file(database_path, create=create_database)
    for suffix in ("-wal", "-shm", "-journal"):
        _secure_regular_file(Path(f"{database_path}{suffix}"), create=False)


def connect(database_path: str | Path, settings: Settings | None = None) -> sqlite3.Connection:
    """Open one configured connection with owner-only database and sidecar files."""
    active = settings or Settings(database_path=Path(database_path))
    active.validate()
    is_memory = str(database_path) == ":memory:"
    path = Path(database_path)
    if not is_memory:
        path = path.expanduser()
        parent = path.parent.resolve()
        _create_private_parents(parent)
        if os.name != "nt" and stat.S_IMODE(parent.stat().st_mode) & 0o022:
            raise DatabaseCapabilityError("database parent directory must not be group/world writable")
        path = parent / path.name
        _secure_sqlite_paths(path, create_database=True)

    connection = sqlite3.connect(
        ":memory:" if is_memory else str(path),
        timeout=active.busy_timeout_ms / 1000,
        isolation_level=None,
        factory=_ClosingConnection,
    )
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA recursive_triggers = ON")
        connection.execute("PRAGMA secure_delete = ON")
        connection.execute(f"PRAGMA busy_timeout = {active.busy_timeout_ms}")
        connection.execute(f"PRAGMA cache_size = -{active.sqlite_cache_kib}")
        connection.execute("PRAGMA mmap_size = 0")
        if not is_memory:
            journal_mode = str(connection.execute("PRAGMA journal_mode = WAL").fetchone()[0]).lower()
            if journal_mode != "wal":
                raise DatabaseCapabilityError("SQLite WAL journal mode could not be enabled")
            _secure_sqlite_paths(path)
        return connection
    except Exception:
        connection.close()
        raise
