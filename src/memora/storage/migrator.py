"""Transactional, numbered SQL migrations with immutable checksums."""

from __future__ import annotations

import hashlib
import re
import sqlite3
from importlib.resources import files

_MIGRATION_NAME = re.compile(r"^(\d{4})_[a-z0-9_]+\.sql$")


class MigrationError(RuntimeError):
    """Raised when migrations are missing, invalid or fail to apply."""


def _migration_files() -> list[tuple[int, str, str]]:
    directory = files("memora").joinpath("storage", "migrations")
    found: list[tuple[int, str, str]] = []
    for resource in directory.iterdir():
        match = _MIGRATION_NAME.match(resource.name)
        if match and resource.is_file():
            found.append((int(match.group(1)), resource.name, resource.read_text(encoding="utf-8")))
    found.sort(key=lambda item: item[0])
    versions = [item[0] for item in found]
    if len(versions) != len(set(versions)):
        raise MigrationError("duplicate migration version")
    if versions and versions != list(range(1, max(versions) + 1)):
        raise MigrationError("migration versions must be consecutive, starting at 0001")
    return found


def apply_migrations(connection: sqlite3.Connection) -> list[str]:
    """Apply each unapplied migration atomically and verify the applied history."""
    connection.execute(
        """CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            checksum_sha256 TEXT NOT NULL,
            applied_at TEXT NOT NULL
        ) STRICT"""
    )
    columns = {
        str(row[1]) for row in connection.execute("PRAGMA table_info(schema_migrations)")
    }
    if "checksum_sha256" not in columns:
        # Existing installations predate migration checksums. Backfill the
        # current package hashes once, then enforce immutability on later boots.
        connection.execute(
            "ALTER TABLE schema_migrations ADD COLUMN checksum_sha256 TEXT NOT NULL DEFAULT ''"
        )

    migration_files = _migration_files()
    available = {
        version: (name, hashlib.sha256(sql.encode("utf-8")).hexdigest())
        for version, name, sql in migration_files
    }
    existing_rows = connection.execute(
        "SELECT version, name, checksum_sha256 FROM schema_migrations ORDER BY version"
    ).fetchall()
    existing = {
        int(row[0]): (str(row[1]), str(row[2]))
        for row in existing_rows
    }

    unknown_versions = sorted(set(existing) - set(available))
    if unknown_versions:
        versions = ", ".join(f"{version:04d}" for version in unknown_versions)
        raise MigrationError(f"database records migrations missing from this package: {versions}")
    if existing:
        expected_prefix = set(range(1, max(existing) + 1))
        if set(existing) != expected_prefix:
            raise MigrationError("database migration history is not a consecutive prefix")

    for version, (name, checksum) in available.items():
        if version not in existing:
            continue
        existing_name, existing_checksum = existing[version]
        if existing_name != name:
            raise MigrationError(f"migration {version:04d} was recorded under a different name")
        if existing_checksum and existing_checksum != checksum:
            raise MigrationError(f"migration {version:04d} checksum mismatch")
        if not existing_checksum:
            connection.execute(
                "UPDATE schema_migrations SET checksum_sha256 = ? WHERE version = ?",
                (checksum, version),
            )

    applied: list[str] = []
    for version, name, sql in migration_files:
        if version in existing:
            continue
        checksum = available[version][1]
        timestamp = "strftime('%Y-%m-%dT%H:%M:%fZ','now')"
        script = (
            "BEGIN IMMEDIATE;\n"
            + sql
            + f"\nINSERT INTO schema_migrations(version, name, checksum_sha256, applied_at) "
              f"VALUES ({version}, '{name}', '{checksum}', {timestamp});\nCOMMIT;"
        )
        try:
            connection.executescript(script)
        except sqlite3.DatabaseError as exc:
            if connection.in_transaction:
                connection.rollback()
            raise MigrationError(f"failed to apply {name}: {type(exc).__name__}") from exc
        applied.append(name)
    return applied
