"""Small command-line entry point for the foundation milestone."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from memora.config import Settings
from memora.startup import initialize
from memora.storage.db import connect
from memora.storage.integrity import check_database


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="memora", description="MEMORA memory engine tools")
    parser.add_argument("--database", type=Path, default=None, help="SQLite database path")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("init-db", help="check SQLite, apply migrations and initialize the database")
    subparsers.add_parser("check", help="run SQLite and MEMORA integrity checks")
    subparsers.add_parser("version", help="print the MEMORA version")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "version":
        from memora import __version__

        print(__version__)
        return 0

    settings = Settings.from_env()
    database_path = args.database or settings.database_path
    try:
        if args.command == "init-db":
            report = initialize(database_path, settings)
            print(json.dumps({
                "status": "ok",
                "database": report.database_path,
                "applied_migrations": list(report.applied_migrations),
                "integrity": {"ok": report.integrity.ok, "problems": list(report.integrity.problems)},
            }, indent=2))
            return 0

        with connect(database_path, settings) as connection:
            integrity_report = check_database(connection)
        print(json.dumps(
            {"ok": integrity_report.ok, "problems": list(integrity_report.problems)},
            indent=2,
        ))
        return 0 if integrity_report.ok else 1
    except Exception as exc:  # CLI boundary: avoid printing SQL or user data.
        print(json.dumps({"status": "error", "code": type(exc).__name__}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
