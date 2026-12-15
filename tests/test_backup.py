from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from memora.backup import BackupError, create_backup, prune_backups, restore_backup, verify_backup
from memora.config import Settings
from memora.ingest import ingest_text
from memora.startup import initialize
from memora.storage.db import connect
from memora.storage.integrity import check_database


def _database_with_episode(tmp_path: Path) -> tuple[Path, Settings]:
    database_path = tmp_path / "source.sqlite3"
    settings = Settings(database_path=database_path)
    initialize(database_path, settings)
    with connect(database_path, settings) as connection:
        ingest_text(connection, settings, "A synthetic backup fixture.")
    return database_path, settings


def test_backup_create_verify_and_restore_round_trip(tmp_path):
    database_path, settings = _database_with_episode(tmp_path)
    backup_directory = tmp_path / "private-backups"

    created = create_backup(database_path, backup_directory, settings)
    assert Path(created.path).is_file()
    assert Path(created.path).parent == backup_directory
    assert not Path(f"{created.path}-wal").exists()
    assert not Path(f"{created.path}-shm").exists()
    assert not Path(f"{created.path}-journal").exists()
    assert created.size_bytes > 0
    assert len(created.sha256) == 64
    assert created.integrity.ok

    verified = verify_backup(created.path)
    assert verified.sha256 == created.sha256
    assert verified.integrity.ok

    restored_path = tmp_path / "restored.sqlite3"
    restored = restore_backup(created.path, restored_path)
    assert restored.integrity.ok
    with connect(restored_path, settings) as connection:
        row = connection.execute("SELECT content FROM episodes").fetchone()
        assert row["content"] == "A synthetic backup fixture."
        assert check_database(connection).ok


def test_backup_restore_never_overwrites_existing_destination(tmp_path):
    database_path, settings = _database_with_episode(tmp_path)
    backup = create_backup(database_path, tmp_path / "backups", settings)
    destination = tmp_path / "existing.sqlite3"
    original = b"preserve existing destination"
    destination.write_bytes(original)

    with pytest.raises(BackupError, match="already_exists"):
        restore_backup(backup.path, destination)

    assert destination.read_bytes() == original


def test_corrupt_backup_is_rejected_before_restore_creates_output(tmp_path):
    corrupt = tmp_path / "corrupt.sqlite3"
    corrupt.write_bytes(b"not a SQLite database")
    if os.name != "nt":
        corrupt.chmod(0o600)
    destination = tmp_path / "restored.sqlite3"

    with pytest.raises(BackupError):
        verify_backup(corrupt)
    with pytest.raises(BackupError):
        restore_backup(corrupt, destination)
    assert not destination.exists()


def test_backup_verification_rejects_world_readable_files(tmp_path):
    if os.name == "nt":
        pytest.skip("POSIX permission bits are not enforced by Windows chmod")
    database_path, settings = _database_with_episode(tmp_path)
    backup = create_backup(database_path, tmp_path / "backups", settings)
    Path(backup.path).chmod(0o644)

    with pytest.raises(BackupError, match="permissions_are_too_open"):
        verify_backup(backup.path)


def test_backup_pruning_only_removes_expired_memora_backup_files(tmp_path):
    directory = tmp_path / "backups"
    directory.mkdir(mode=0o700)
    now = datetime(2026, 12, 14, tzinfo=UTC)
    old_backup = directory / "memora-backup-20260101T000000Z-deadbeef.sqlite3"
    recent_backup = directory / "memora-backup-20261213T000000Z-cafebabe.sqlite3"
    unrelated = directory / "important.sqlite3"
    for path in (old_backup, recent_backup, unrelated):
        path.write_text("synthetic test file", encoding="utf-8")
    old_timestamp = (now - timedelta(days=45)).timestamp()
    os.utime(old_backup, (old_timestamp, old_timestamp))
    recent_timestamp = (now - timedelta(days=1)).timestamp()
    os.utime(recent_backup, (recent_timestamp, recent_timestamp))
    symlink = directory / "memora-backup-20260101T000000Z-abcdef01.sqlite3"
    if os.name != "nt":
        symlink.symlink_to(unrelated)

    result = prune_backups(directory, retention_days=30, now=now)

    assert result.examined == (3 if os.name != "nt" else 2)
    assert result.removed == (old_backup.name,)
    assert not old_backup.exists()
    assert recent_backup.exists()
    assert unrelated.exists()
    if os.name != "nt":
        assert symlink.is_symlink()


def test_backup_pruning_validates_retention_and_directory(tmp_path):
    with pytest.raises(BackupError, match="retention_days"):
        prune_backups(tmp_path, retention_days=0)
    not_directory = tmp_path / "file"
    not_directory.write_text("not a directory", encoding="utf-8")
    with pytest.raises(BackupError, match="not_a_directory"):
        prune_backups(not_directory, retention_days=30)


def test_backup_pruning_rejects_world_accessible_directory(tmp_path):
    if os.name == "nt":
        pytest.skip("POSIX permission bits are not enforced by Windows chmod")
    directory = tmp_path / "open-backups"
    directory.mkdir(mode=0o755)
    directory.chmod(0o755)

    with pytest.raises(BackupError, match="permissions_are_too_open"):
        prune_backups(directory, retention_days=30)


def test_backup_pruning_rejects_naive_clock_and_boolean_retention(tmp_path):
    directory = tmp_path / "private-backups"
    directory.mkdir(mode=0o700)

    with pytest.raises(BackupError, match="timezone_aware"):
        prune_backups(directory, retention_days=30, now=datetime(2026, 12, 14))
    with pytest.raises(BackupError, match="retention_days"):
        prune_backups(directory, retention_days=True)


def test_backup_verification_and_restore_reject_sqlite_sidecars(tmp_path):
    database_path, settings = _database_with_episode(tmp_path)
    backup = create_backup(database_path, tmp_path / "backups", settings)
    sidecar = Path(f"{backup.path}-wal")
    sidecar.write_bytes(b"untrusted sidecar")
    if os.name != "nt":
        sidecar.chmod(0o600)
    destination = tmp_path / "restored-with-sidecar.sqlite3"

    with pytest.raises(BackupError, match="standalone_sqlite_file"):
        verify_backup(backup.path)
    with pytest.raises(BackupError, match="standalone_sqlite_file"):
        restore_backup(backup.path, destination)
    assert not destination.exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlink semantics differ on Windows")
def test_backup_verification_rejects_sidecar_symlinks(tmp_path):
    database_path, settings = _database_with_episode(tmp_path)
    backup = create_backup(database_path, tmp_path / "backups", settings)
    target = tmp_path / "outside-sidecar"
    target.write_text("untrusted sidecar target", encoding="utf-8")
    Path(f"{backup.path}-journal").symlink_to(target)

    with pytest.raises(BackupError, match="sidecar_must_not_be_a_symlink"):
        verify_backup(backup.path)


@pytest.mark.skipif(os.name == "nt", reason="POSIX directory permissions are not enforced on Windows")
def test_backup_verification_rejects_group_world_writable_parent(tmp_path):
    database_path, settings = _database_with_episode(tmp_path)
    backup = create_backup(database_path, tmp_path / "private-backups", settings)
    open_directory = tmp_path / "shared-backups"
    open_directory.mkdir(mode=0o777)
    open_directory.chmod(0o777)
    moved_backup = open_directory / Path(backup.path).name
    Path(backup.path).replace(moved_backup)

    with pytest.raises(BackupError, match="input_directory_must_not_be_group_world_writable"):
        verify_backup(moved_backup)
