"""Transactional, numbered SQL migrations."""

from __future__ import annotations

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
    """Apply each unapplied migration atomically and return applied names."""
    connection.execute(
        """CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TEXT NOT NULL
        ) STRICT"""
    )
    existing = {
        int(row[0]): str(row[1])
        for row in connection.execute("SELECT version, name FROM schema_migrations")
    }
    applied: list[str] = []
    for version, name, sql in _migration_files():
        if version in existing:
            if existing[version] != name:
                raise MigrationError(f"migration {version:04d} was recorded under a different name")
            continue
        timestamp = "strftime('%Y-%m-%dT%H:%M:%fZ','now')"
        script = (
            "BEGIN IMMEDIATE;\n"
            + sql
            + f"\nINSERT INTO schema_migrations(version, name, applied_at) "
              f"VALUES ({version}, '{name}', {timestamp});\nCOMMIT;"
        )
        try:
            connection.executescript(script)
        except sqlite3.DatabaseError as exc:
            if connection.in_transaction:
                connection.rollback()
            raise MigrationError(f"failed to apply {name}: {type(exc).__name__}") from exc
        applied.append(name)
    return applied
