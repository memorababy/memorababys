from __future__ import annotations

import hashlib
import sqlite3

import pytest

from memora.storage.migrator import MigrationError, apply_migrations


def test_migration_checksums_are_recorded_and_repeatable():
    connection = sqlite3.connect(":memory:", isolation_level=None)
    try:
        applied = apply_migrations(connection)
        rows = connection.execute(
            "SELECT version, name, checksum_sha256 FROM schema_migrations ORDER BY version"
        ).fetchall()

        assert len(applied) == 6
        assert len(rows) == 6
        assert all(len(row[2]) == 64 for row in rows)
        assert apply_migrations(connection) == []
    finally:
        connection.close()


def test_changed_applied_migration_is_rejected(monkeypatch):
    connection = sqlite3.connect(":memory:", isolation_level=None)
    first_sql = "CREATE TABLE checksum_probe (value TEXT);"
    monkeypatch.setattr(
        "memora.storage.migrator._migration_files",
        lambda: [(1, "0001_checksum_probe.sql", first_sql)],
    )
    try:
        assert apply_migrations(connection) == ["0001_checksum_probe.sql"]
        monkeypatch.setattr(
            "memora.storage.migrator._migration_files",
            lambda: [(1, "0001_checksum_probe.sql", first_sql + "\n-- changed")],
        )
        with pytest.raises(MigrationError, match="checksum mismatch"):
            apply_migrations(connection)
    finally:
        connection.close()


def test_unknown_recorded_migration_version_is_rejected(monkeypatch):
    connection = sqlite3.connect(":memory:", isolation_level=None)
    connection.execute(
        """CREATE TABLE schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TEXT NOT NULL
        ) STRICT"""
    )
    connection.execute(
        "INSERT INTO schema_migrations(version, name, applied_at) VALUES (9, '0009_missing.sql', 'now')"
    )
    monkeypatch.setattr(
        "memora.storage.migrator._migration_files",
        lambda: [(1, "0001_checksum_probe.sql", "CREATE TABLE checksum_probe (value TEXT);")],
    )
    try:
        with pytest.raises(MigrationError, match="missing from this package"):
            apply_migrations(connection)
    finally:
        connection.close()


def test_nonconsecutive_database_migration_history_is_rejected(monkeypatch):
    connection = sqlite3.connect(":memory:", isolation_level=None)
    connection.execute(
        """CREATE TABLE schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            checksum_sha256 TEXT NOT NULL,
            applied_at TEXT NOT NULL
        ) STRICT"""
    )
    connection.executemany(
        "INSERT INTO schema_migrations(version, name, checksum_sha256, applied_at) VALUES (?, ?, ?, 'now')",
        [(1, "0001_one.sql", "a" * 64), (3, "0003_three.sql", "c" * 64)],
    )
    monkeypatch.setattr(
        "memora.storage.migrator._migration_files",
        lambda: [
            (1, "0001_one.sql", "SELECT 1;"),
            (2, "0002_two.sql", "SELECT 2;"),
            (3, "0003_three.sql", "SELECT 3;"),
        ],
    )
    try:
        with pytest.raises(MigrationError, match="consecutive prefix"):
            apply_migrations(connection)
    finally:
        connection.close()


def test_legacy_migration_history_is_backfilled_with_current_checksums(monkeypatch):
    connection = sqlite3.connect(":memory:", isolation_level=None)
    connection.execute(
        """CREATE TABLE schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TEXT NOT NULL
        ) STRICT"""
    )
    sql = "CREATE TABLE checksum_probe (value TEXT);"
    connection.execute("CREATE TABLE checksum_probe (value TEXT)")
    connection.execute(
        "INSERT INTO schema_migrations(version, name, applied_at) VALUES (1, ?, 'now')",
        ("0001_checksum_probe.sql",),
    )
    monkeypatch.setattr(
        "memora.storage.migrator._migration_files",
        lambda: [(1, "0001_checksum_probe.sql", sql)],
    )
    try:
        assert apply_migrations(connection) == []
        checksum = connection.execute(
            "SELECT checksum_sha256 FROM schema_migrations WHERE version = 1"
        ).fetchone()[0]
        assert checksum == hashlib.sha256(sql.encode("utf-8")).hexdigest()
        assert connection.execute("SELECT COUNT(*) FROM checksum_probe").fetchone()[0] == 0
    finally:
        connection.close()
