"""Verified SQLite snapshot creation, restoration, and retention pruning."""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import sqlite3
import stat
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from memora.config import Settings
from memora.storage.db import connect
from memora.storage.integrity import IntegrityReport, check_database

_BACKUP_NAME = re.compile(r"^memora-backup-\d{8}T\d{6}Z-[0-9a-f]{8}\.sqlite3$")
_PRIVATE_FILE_MODE = 0o600
_PRIVATE_DIRECTORY_MODE = 0o700


class BackupError(ValueError):
    """A backup, restore, verification, or retention operation was rejected."""


@dataclass(frozen=True, slots=True)
class BackupReport:
    path: str
    size_bytes: int
    sha256: str
    integrity: IntegrityReport


@dataclass(frozen=True, slots=True)
class BackupPruneReport:
    directory: str
    retention_days: int
    examined: int
    removed: tuple[str, ...]
    preserved: int


def _prepare_parent(path: Path) -> Path:
    expanded = path.expanduser()
    if expanded.parent.is_symlink():
        raise BackupError("backup_output_parent_must_not_be_a_symlink")
    parent = expanded.parent.resolve()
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
                raise BackupError("backup_output_parent_is_not_a_directory") from exc
    if not parent.is_dir():
        raise BackupError("backup_output_parent_is_not_a_directory")
    if os.name != "nt" and stat.S_IMODE(parent.stat().st_mode) & 0o077:
        raise BackupError("backup_output_directory_permissions_are_too_open")
    return parent


def _validate_new_destination(path: Path) -> None:
    if path.is_symlink():
        raise BackupError("backup_output_must_not_be_a_symlink")
    if path.exists():
        raise BackupError("backup_output_already_exists")


def _reject_backup_sidecars(path: Path) -> None:
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = Path(f"{path}{suffix}")
        if sidecar.is_symlink():
            raise BackupError("backup_sqlite_sidecar_must_not_be_a_symlink")
        if sidecar.exists():
            raise BackupError("backup_must_be_a_standalone_sqlite_file_without_sidecars")


def _validate_backup_file(path: Path) -> Path:
    candidate = path.expanduser()
    if candidate.is_symlink() or not candidate.is_file():
        raise BackupError("backup_input_must_be_a_regular_file")
    parent = candidate.parent.resolve()
    if os.name != "nt" and stat.S_IMODE(parent.stat().st_mode) & 0o022:
        raise BackupError("backup_input_directory_must_not_be_group_world_writable")
    candidate = parent / candidate.name
    _reject_backup_sidecars(candidate)
    if os.name != "nt" and stat.S_IMODE(candidate.stat().st_mode) & 0o077:
        raise BackupError("backup_file_permissions_are_too_open")
    return candidate.resolve()


def _readonly_connection(path: Path) -> sqlite3.Connection:
    uri = path.as_uri() + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA query_only = ON")
    return connection


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_connection(connection: sqlite3.Connection) -> IntegrityReport:
    report = check_database(connection)
    if not report.ok:
        raise BackupError("backup_integrity_check_failed:" + ",".join(report.problems))
    return report


def _publish_snapshot(source: sqlite3.Connection, destination: Path) -> BackupReport:
    parent = _prepare_parent(destination)
    output_path = parent / destination.name
    _validate_new_destination(output_path)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=parent,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    target: sqlite3.Connection | None = None
    try:
        os.chmod(temporary_path, _PRIVATE_FILE_MODE)
        target = sqlite3.connect(temporary_path)
        target.row_factory = sqlite3.Row
        target.execute("PRAGMA foreign_keys = ON")
        source.backup(target)
        journal_mode = str(target.execute("PRAGMA journal_mode = DELETE").fetchone()[0]).lower()
        if journal_mode != "delete":
            raise BackupError("backup_snapshot_could_not_leave_wal_mode")
        integrity = _validate_connection(target)
        target.close()
        target = None
        _reject_backup_sidecars(temporary_path)

        with temporary_path.open("rb") as snapshot:
            os.fsync(snapshot.fileno())
        try:
            os.link(temporary_path, output_path)
        except FileExistsError as exc:
            raise BackupError("backup_output_already_exists") from exc
        temporary_path.unlink()
        try:
            directory_fd = os.open(parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            # Some platforms/filesystems do not support directory fsync.
            pass

        digest = _file_sha256(output_path)
        return BackupReport(
            path=str(output_path),
            size_bytes=output_path.stat().st_size,
            sha256=digest,
            integrity=integrity,
        )
    finally:
        if target is not None:
            target.close()
        temporary_path.unlink(missing_ok=True)


def create_backup(
    database_path: str | Path,
    backup_directory: str | Path,
    settings: Settings,
) -> BackupReport:
    """Create a consistent, verified SQLite snapshot with no-clobber publication."""
    settings.validate()
    source_path = Path(database_path).expanduser()
    if not source_path.is_file() or source_path.is_symlink():
        raise BackupError("source_database_must_be_a_regular_file")
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    filename = f"memora-backup-{timestamp}-{secrets.token_hex(4)}.sqlite3"
    destination = Path(backup_directory).expanduser() / filename
    if destination.resolve() == source_path.resolve():
        raise BackupError("backup_output_must_differ_from_source_database")
    source = connect(source_path, settings)
    try:
        _validate_connection(source)
        return _publish_snapshot(source, destination)
    finally:
        source.close()


def verify_backup(backup_path: str | Path) -> BackupReport:
    """Verify SQLite and MEMORA invariants without modifying the backup."""
    path = _validate_backup_file(Path(backup_path))
    connection: sqlite3.Connection | None = None
    try:
        connection = _readonly_connection(path)
        journal_mode = str(connection.execute("PRAGMA journal_mode").fetchone()[0]).lower()
        if journal_mode != "delete":
            raise BackupError("backup_must_use_standalone_delete_journal_mode")
        integrity = _validate_connection(connection)
    except sqlite3.DatabaseError as exc:
        raise BackupError("backup_is_not_a_valid_MEMORA_database") from exc
    finally:
        if connection is not None:
            connection.close()
    return BackupReport(
        path=str(path),
        size_bytes=path.stat().st_size,
        sha256=_file_sha256(path),
        integrity=integrity,
    )


def restore_backup(
    backup_path: str | Path,
    destination_path: str | Path,
) -> BackupReport:
    """Restore a verified backup into a new database file; never replace a live path."""
    verified = verify_backup(backup_path)
    destination = Path(destination_path).expanduser()
    parent = _prepare_parent(destination)
    output_path = parent / destination.name
    _validate_new_destination(output_path)
    if output_path.resolve() == Path(verified.path).resolve():
        raise BackupError("restore_output_must_differ_from_backup")

    source = _readonly_connection(Path(verified.path))
    try:
        return _publish_snapshot(source, output_path)
    finally:
        source.close()


def prune_backups(
    backup_directory: str | Path,
    *,
    retention_days: int,
    now: datetime | None = None,
) -> BackupPruneReport:
    """Remove only MEMORA-generated backup files older than the retention window."""
    if (
        isinstance(retention_days, bool)
        or not isinstance(retention_days, int)
        or not 1 <= retention_days <= 36_500
    ):
        raise BackupError("retention_days_must_be_between_1_and_36500")
    directory = Path(backup_directory).expanduser()
    if directory.is_symlink():
        raise BackupError("backup_directory_must_not_be_a_symlink")
    if not directory.exists():
        return BackupPruneReport(str(directory), retention_days, 0, (), 0)
    if not directory.is_dir():
        raise BackupError("backup_directory_is_not_a_directory")
    directory = directory.resolve()
    if os.name != "nt" and stat.S_IMODE(directory.stat().st_mode) & 0o077:
        raise BackupError("backup_directory_permissions_are_too_open")
    if now is not None and (now.tzinfo is None or now.utcoffset() is None):
        raise BackupError("now_must_be_timezone_aware")

    cutoff = (now or datetime.now(UTC)) - timedelta(days=retention_days)
    removed: list[str] = []
    examined = 0
    preserved = 0
    for candidate in directory.iterdir():
        if not _BACKUP_NAME.fullmatch(candidate.name):
            continue
        examined += 1
        if candidate.is_symlink() or not candidate.is_file():
            preserved += 1
            continue
        modified = datetime.fromtimestamp(candidate.stat().st_mtime, UTC)
        if modified < cutoff:
            candidate.unlink()
            removed.append(candidate.name)
        else:
            preserved += 1
    if removed:
        try:
            directory_fd = os.open(directory, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            pass
    return BackupPruneReport(
        directory=str(directory),
        retention_days=retention_days,
        examined=examined,
        removed=tuple(sorted(removed)),
        preserved=preserved,
    )
