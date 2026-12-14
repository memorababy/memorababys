"""Startup sequence: validate SQLite, migrate, then check invariants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from memora.config import Settings
from memora.storage.db import check_sqlite_capabilities, connect
from memora.storage.integrity import IntegrityReport, check_database
from memora.storage.migrator import apply_migrations


@dataclass(frozen=True, slots=True)
class StartupReport:
    applied_migrations: tuple[str, ...]
    integrity: IntegrityReport
    database_path: str


def initialize(database_path: str | Path | None = None, settings: Settings | None = None) -> StartupReport:
    active = settings or Settings(database_path=Path(database_path or "data/memora.sqlite3"))
    active.validate()
    check_sqlite_capabilities()
    with connect(database_path or active.database_path, active) as connection:
        migrations = apply_migrations(connection)
        report = check_database(connection)
    if not report.ok:
        raise RuntimeError("MEMORA database integrity check failed: " + ", ".join(report.problems))
    return StartupReport(tuple(migrations), report, str(database_path or active.database_path))
