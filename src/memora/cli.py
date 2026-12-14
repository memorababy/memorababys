"""MEMORA command-line tools."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from memora.config import Settings
from memora.redaction import (
    RedactionError,
    execute_redaction,
    plan_redaction,
    replay_redaction_ledger,
    write_redaction_ledger,
)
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

    plan = subparsers.add_parser("redaction-plan", help="create a non-destructive redaction plan")
    plan.add_argument("--target-kind", choices=("episode", "source", "origin", "entity"), required=True)
    plan.add_argument("--target-id", required=True)
    plan.add_argument("--reason-code", choices=("subject_request", "entered_in_error", "legal", "retention"), required=True)
    plan.add_argument("--requested-by", required=True)

    execute = subparsers.add_parser("redaction-execute", help="execute an exact approved redaction plan")
    execute.add_argument("--redaction-id", required=True)
    execute.add_argument("--expected-plan-sha256", required=True)
    execute.add_argument("--approved-by", required=True)

    export = subparsers.add_parser("redaction-export-ledger", help="export a privacy-minimized redaction ledger")
    export.add_argument("--output", type=Path, required=True)

    replay = subparsers.add_parser("redaction-replay-ledger", help="replay a validated redaction ledger")
    replay.add_argument("--ledger", type=Path, required=True)
    replay.add_argument("--replayed-by", required=True)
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

        if args.command in {
            "redaction-plan", "redaction-execute", "redaction-export-ledger", "redaction-replay-ledger"
        }:
            initialize(database_path, settings)
            with connect(database_path, settings) as connection:
                if args.command == "redaction-plan":
                    plan_result = plan_redaction(
                        connection,
                        settings,
                        args.target_kind,
                        args.target_id,
                        args.reason_code,
                        args.requested_by,
                    )
                    print(json.dumps({
                        "redaction_id": plan_result.redaction_id,
                        "target_kind": plan_result.target_kind,
                        "target_id": plan_result.target_id,
                        "plan_sha256": plan_result.plan_sha256,
                        "status": plan_result.status,
                        "item_counts": plan_result.item_counts,
                        "total_items": plan_result.total_items,
                    }, indent=2))
                    return 0
                if args.command == "redaction-execute":
                    execution_result = execute_redaction(
                        connection,
                        settings,
                        args.redaction_id,
                        args.expected_plan_sha256,
                        args.approved_by,
                    )
                    print(json.dumps({
                        "redaction_id": execution_result.redaction_id,
                        "status": execution_result.status,
                        "deleted_counts": execution_result.deleted_counts,
                        "updated_counts": execution_result.updated_counts,
                        "completed_at": execution_result.completed_at,
                    }, indent=2))
                    return 0
                if args.command == "redaction-export-ledger":
                    count = write_redaction_ledger(connection, settings, args.output)
                    print(json.dumps({"status": "ok", "entries": count, "output": str(args.output)}, indent=2))
                    return 0
                ledger_text = args.ledger.read_text(encoding="utf-8")
                replay_result = replay_redaction_ledger(connection, settings, ledger_text, args.replayed_by)
                print(json.dumps({
                    "entries": replay_result.entries,
                    "replayed": replay_result.replayed,
                    "already_present": replay_result.already_present,
                    "target_absent": replay_result.target_absent,
                    "redaction_ids": list(replay_result.redaction_ids),
                }, indent=2))
                return 0

        with connect(database_path, settings) as connection:
            integrity_report = check_database(connection)
        print(json.dumps(
            {"ok": integrity_report.ok, "problems": list(integrity_report.problems)},
            indent=2,
        ))
        return 0 if integrity_report.ok else 1
    except (RedactionError, ValueError, OSError) as exc:
        print(json.dumps({"status": "error", "code": type(exc).__name__}), file=sys.stderr)
        return 2
    except Exception as exc:  # CLI boundary: avoid printing SQL or user data.
        print(json.dumps({"status": "error", "code": type(exc).__name__}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
