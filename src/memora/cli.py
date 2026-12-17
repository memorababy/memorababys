"""MEMORA command-line tools."""
from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from memora.backup import BackupReport, create_backup, prune_backups, restore_backup, verify_backup
from memora.claim_student import (
    claim_student_model_from_json,
    claim_student_model_to_json,
    evaluate_claim_student,
    evaluate_claim_student_end_to_end,
    train_claim_student,
)
from memora.clock import utc_timestamp
from memora.config import Settings
from memora.evaluation import evaluate_teacher_predictions
from memora.redaction import (
    RedactionError,
    execute_redaction,
    finalize_redaction_scrub,
    plan_redaction,
    replay_redaction_ledger,
    write_redaction_ledger,
)
from memora.startup import initialize
from memora.storage.db import connect
from memora.storage.integrity import check_database
from memora.student import evaluate_entity_student, student_model_from_json, student_model_to_json, train_entity_student
from memora.teacher_dataset import (
    export_accepted_teacher_data_jsonl,
    export_teacher_supervision_jsonl,
    reviewer_id_for_token,
    reviewer_tokens_from_env,
    sign_teacher_dataset_record,
    split_jsonl_lines,
    validate_teacher_dataset_jsonl,
)
from memora.teacher_pipeline import (
    build_teacher_prompt_manifest,
    import_teacher_proposals_jsonl,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="memora", description="MEMORA memory engine tools")
    parser.add_argument("--database", type=Path, default=None, help="SQLite database path")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("init-db", help="check SQLite, apply migrations and initialize the database")
    subparsers.add_parser("check", help="run SQLite and MEMORA integrity checks")
    subparsers.add_parser("version", help="print the MEMORA version")

    backup_create = subparsers.add_parser("backup-create", help="create a verified SQLite snapshot")
    backup_create.add_argument("--directory", type=Path, default=Path("data/backups"))

    backup_verify = subparsers.add_parser("backup-verify", help="verify a SQLite backup without modifying it")
    backup_verify.add_argument("--input", type=Path, required=True)

    backup_restore = subparsers.add_parser("backup-restore", help="restore a verified backup into a new database file")
    backup_restore.add_argument("--input", type=Path, required=True)
    backup_restore.add_argument("--output", type=Path, required=True)

    backup_prune = subparsers.add_parser("backup-prune", help="prune expired MEMORA backups")
    backup_prune.add_argument("--directory", type=Path, default=Path("data/backups"))
    backup_prune.add_argument("--retention-days", type=int)

    teacher = subparsers.add_parser("teacher-data-validate", help="validate a synthetic teacher dataset JSONL file")
    teacher.add_argument("--input", type=Path, required=True)

    review = subparsers.add_parser("teacher-data-review", help="interactively approve or reject teacher-proposed labels")
    review.add_argument("--input", type=Path, required=True)
    review.add_argument("--output", type=Path, required=True)
    review.add_argument("--split", choices=("train", "validation", "test"))
    review.add_argument("--limit", type=int, help="maximum number of proposals to present in this session")

    export = subparsers.add_parser("teacher-data-export", help="export only signed accepted records for one split")
    export.add_argument("--input", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--split", choices=("train", "validation", "test"), required=True)

    teacher_export = subparsers.add_parser(
        "teacher-data-export-candidates",
        help="export GPT-6 teacher-generated targets with explicit non-human provenance",
    )
    teacher_export.add_argument("--input", type=Path, required=True)
    teacher_export.add_argument("--output", type=Path, required=True)
    teacher_export.add_argument("--split", choices=("train", "validation", "test"), required=True)

    evaluate = subparsers.add_parser(
        "teacher-data-evaluate",
        help="evaluate student predictions against signed accepted validation/test labels",
    )
    evaluate.add_argument("--dataset", type=Path, required=True)
    evaluate.add_argument("--predictions", type=Path, required=True)
    evaluate.add_argument("--split", choices=("validation", "test"), required=True)

    prompt = subparsers.add_parser(
        "teacher-data-prompt",
        help="create a source-only GPT prompt pack for one synthetic dataset split",
    )
    prompt.add_argument("--input", type=Path, required=True)
    prompt.add_argument("--output", type=Path, required=True)
    prompt.add_argument("--split", choices=("train", "validation", "test"), required=True)
    prompt.add_argument("--limit", type=int, default=10)
    prompt.add_argument("--offset", type=int, default=0, help="number of pending proposals to skip in this split")

    teacher_import = subparsers.add_parser(
        "teacher-data-import",
        help="validate and import GPT-generated proposals without approving them",
    )
    teacher_import.add_argument("--input", type=Path, required=True, help="current canonical proposal dataset")
    teacher_import.add_argument("--manifest", type=Path, required=True, help="unchanged prompt manifest sent to GPT")
    teacher_import.add_argument("--candidates", type=Path, required=True, help="GPT's JSONL-only response")
    teacher_import.add_argument("--output", type=Path, required=True, help="new proposal dataset; never overwritten")

    student_train = subparsers.add_parser(
        "student-train",
        help="train the CPU-only entity-span student and report teacher agreement on validation",
    )
    student_train.add_argument("--train", type=Path, required=True)
    student_train.add_argument("--validation", type=Path, required=True)
    student_train.add_argument("--model-output", type=Path, required=True)
    student_train.add_argument("--validation-predictions", type=Path, required=True)
    student_train.add_argument("--validation-report", type=Path, required=True)
    student_train.add_argument("--epochs", type=int, default=20)
    student_train.add_argument("--seed", type=int, default=13)

    student_evaluate = subparsers.add_parser(
        "student-evaluate",
        help="evaluate a frozen entity-span student against GPT teacher validation/test references",
    )
    student_evaluate.add_argument("--model", type=Path, required=True)
    student_evaluate.add_argument("--dataset", type=Path, required=True)
    student_evaluate.add_argument("--split", choices=("validation", "test"), required=True)
    student_evaluate.add_argument("--predictions", type=Path, required=True)
    student_evaluate.add_argument("--report", type=Path, required=True)

    claim_student_train = subparsers.add_parser(
        "claim-student-train",
        help="train the conservative Phase 3B relation student and evaluate only on validation",
    )
    claim_student_train.add_argument("--train", type=Path, required=True)
    claim_student_train.add_argument("--validation", type=Path, required=True)
    claim_student_train.add_argument("--model-output", type=Path, required=True)
    claim_student_train.add_argument("--validation-predictions", type=Path, required=True)
    claim_student_train.add_argument("--validation-report", type=Path, required=True)

    claim_student_evaluate = subparsers.add_parser(
        "claim-student-evaluate",
        help="evaluate a frozen Phase 3B relation student against teacher validation references only",
    )
    claim_student_evaluate.add_argument("--model", type=Path, required=True)
    claim_student_evaluate.add_argument("--dataset", type=Path, required=True)
    claim_student_evaluate.add_argument("--split", choices=("validation",), required=True)
    claim_student_evaluate.add_argument("--predictions", type=Path, required=True)
    claim_student_evaluate.add_argument("--report", type=Path, required=True)

    claim_student_end_to_end = subparsers.add_parser(
        "claim-student-evaluate-end-to-end",
        help="evaluate the Phase 3A+3B local provider pipeline against teacher validation references only",
    )
    claim_student_end_to_end.add_argument("--entity-model", type=Path, required=True)
    claim_student_end_to_end.add_argument("--model", type=Path, required=True)
    claim_student_end_to_end.add_argument("--dataset", type=Path, required=True)
    claim_student_end_to_end.add_argument("--split", choices=("validation",), required=True)
    claim_student_end_to_end.add_argument("--predictions", type=Path, required=True)
    claim_student_end_to_end.add_argument("--report", type=Path, required=True)

    semantic_index = subparsers.add_parser(
        "semantic-index",
        help="download/warm MiniLM and index existing episode segments and claim renderings",
    )
    semantic_index.add_argument("--limit", type=int, default=1_000, help="maximum episodes to scan (1-20000)")

    plan = subparsers.add_parser("redaction-plan", help="create a non-destructive redaction plan")
    plan.add_argument("--target-kind", choices=("episode", "source", "origin", "entity"), required=True)
    plan.add_argument("--target-id", required=True)
    plan.add_argument("--reason-code", choices=("subject_request", "entered_in_error", "legal", "retention"), required=True)

    execute = subparsers.add_parser("redaction-execute", help="execute an exact approved redaction plan")
    execute.add_argument("--redaction-id", required=True)
    execute.add_argument("--expected-plan-sha256", required=True)

    finalize_scrub = subparsers.add_parser(
        "redaction-finalize-scrub", help="retry WAL truncation for a completed redaction"
    )
    finalize_scrub.add_argument("--redaction-id", required=True)

    export = subparsers.add_parser("redaction-export-ledger", help="export a privacy-minimized redaction ledger")
    export.add_argument("--output", type=Path, required=True)

    replay = subparsers.add_parser("redaction-replay-ledger", help="replay a validated redaction ledger")
    replay.add_argument("--ledger", type=Path, required=True)
    return parser



def _publish_new_file(temporary_path: Path, output_path: Path, *, conflict_error: str) -> None:
    """Atomically publish a completed file without ever replacing an existing path.

    The temporary file is created in the destination directory, so the hard link
    is on the same filesystem and creation fails atomically if the destination
    already exists (including when another process wins the race).
    """
    try:
        os.link(temporary_path, output_path)
    except FileExistsError as exc:
        raise ValueError(conflict_error) from exc
    temporary_path.unlink()


def _publish_student_outputs(outputs: dict[Path, str]) -> None:
    """Publish new model/report files without overwriting existing paths."""
    paths = list(outputs)
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("student_output_paths_must_be_distinct")
    if any(path.exists() for path in paths):
        raise ValueError("student_output_already_exists")
    temporaries: list[tuple[Path, Path]] = []
    published: list[Path] = []
    try:
        for output_path, content in outputs.items():
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=output_path.parent,
                prefix=f".{output_path.name}.", suffix=".tmp", delete=False,
            ) as handle:
                temporary_path = Path(handle.name)
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            temporaries.append((temporary_path, output_path))
        for temporary_path, output_path in temporaries:
            _publish_new_file(
                temporary_path, output_path, conflict_error="student_output_already_exists"
            )
            published.append(output_path)
    except (OSError, ValueError):
        for output_path in published:
            output_path.unlink(missing_ok=True)
        for temporary_path, _ in temporaries:
            temporary_path.unlink(missing_ok=True)
        raise


def _backup_report_payload(report: BackupReport) -> dict[str, object]:
    payload = asdict(report)
    payload["integrity"] = {
        "ok": report.integrity.ok,
        "problems": list(report.integrity.problems),
    }
    return payload


def _prompt_redaction_operator(settings: Settings) -> str:
    """Read a bearer secret without echoing it and return its trusted identity."""
    if not settings.redaction_operator_tokens:
        raise RedactionError("redaction operations are disabled until operator tokens are configured")
    token = getpass.getpass("MEMORA redaction operator token: ")
    operator = settings.operator_for_redaction_token(token)
    if operator is None:
        raise RedactionError("redaction operator credentials are invalid")
    return operator


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "version":
        from memora import __version__

        print(__version__)
        return 0

    if args.command == "teacher-data-validate":
        try:
            dataset_report = validate_teacher_dataset_jsonl(
                args.input.read_text(encoding="utf-8"),
                reviewer_tokens_from_env(),
            )
        except (ValueError, OSError) as exc:
            print(
                json.dumps({"status": "error", "code": "dataset_validation_failed", "detail": str(exc)}),
                file=sys.stderr,
            )
            return 2
        print(json.dumps(asdict(dataset_report), indent=2))
        return 0



    if args.command == "teacher-data-export":
        export_temporary_path: Path | None = None
        try:
            if args.input.resolve() == args.output.resolve():
                raise ValueError("export_output_must_not_overwrite_input")
            if args.output.exists():
                raise ValueError("export_output_already_exists")
            tokens = reviewer_tokens_from_env()
            output_content = export_accepted_teacher_data_jsonl(
                args.input.read_text(encoding="utf-8"),
                split=args.split,
                reviewer_tokens=tokens,
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=args.output.parent,
                prefix=f".{args.output.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                export_temporary_path = Path(temporary_file.name)
                temporary_file.write(output_content)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            _publish_new_file(export_temporary_path, args.output, conflict_error="export_output_already_exists")
            print(json.dumps({
                "status": "ok",
                "split": args.split,
                "records": sum(bool(line.strip()) for line in split_jsonl_lines(output_content)),
                "output": str(args.output),
            }, indent=2))
            return 0
        except (ValueError, OSError) as exc:
            if export_temporary_path is not None:
                export_temporary_path.unlink(missing_ok=True)
            print(
                json.dumps({"status": "error", "code": "dataset_export_failed", "detail": str(exc)}),
                file=sys.stderr,
            )
            return 2

    if args.command == "teacher-data-export-candidates":
        teacher_export_temporary_path: Path | None = None
        try:
            if args.input.resolve() == args.output.resolve():
                raise ValueError("teacher_export_output_must_not_overwrite_input")
            if args.output.exists():
                raise ValueError("teacher_export_output_already_exists")
            output_content = export_teacher_supervision_jsonl(
                args.input.read_text(encoding="utf-8"),
                split=args.split,
                reviewer_tokens=reviewer_tokens_from_env(),
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=args.output.parent,
                prefix=f".{args.output.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                teacher_export_temporary_path = Path(temporary_file.name)
                temporary_file.write(output_content)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            _publish_new_file(
                teacher_export_temporary_path,
                args.output,
                conflict_error="teacher_export_output_already_exists",
            )
            print(json.dumps({
                "status": "ok",
                "split": args.split,
                "records": sum(bool(line.strip()) for line in split_jsonl_lines(output_content)),
                "supervision_source": "teacher_generated",
                "teacher_id": "gpt-6",
                "teacher_version": "gpt-6-prompt-v1",
                "output": str(args.output),
            }, indent=2))
            return 0
        except (ValueError, OSError) as exc:
            if teacher_export_temporary_path is not None:
                teacher_export_temporary_path.unlink(missing_ok=True)
            print(
                json.dumps({"status": "error", "code": "teacher_candidate_export_failed", "detail": str(exc)}),
                file=sys.stderr,
            )
            return 2

    if args.command == "teacher-data-prompt":
        prompt_temporary_path: Path | None = None
        try:
            if args.input.resolve() == args.output.resolve():
                raise ValueError("teacher_prompt_output_must_not_overwrite_input")
            if args.output.exists():
                raise ValueError("teacher_prompt_output_already_exists")
            prompt_content = build_teacher_prompt_manifest(
                args.input.read_text(encoding="utf-8"),
                split=args.split,
                limit=args.limit,
                offset=args.offset,
                reviewer_tokens=reviewer_tokens_from_env(),
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=args.output.parent,
                prefix=f".{args.output.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                prompt_temporary_path = Path(temporary_file.name)
                temporary_file.write(prompt_content)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            _publish_new_file(prompt_temporary_path, args.output, conflict_error="teacher_prompt_output_already_exists")
            manifest = json.loads(prompt_content)
            print(json.dumps({
                "status": "ok",
                "split": args.split,
                "offset": args.offset,
                "tasks": len(manifest["tasks"]),
                "output": str(args.output),
                "bytes": len(prompt_content.encode("utf-8")),
            }, indent=2))
            return 0
        except (ValueError, OSError) as exc:
            if prompt_temporary_path is not None:
                prompt_temporary_path.unlink(missing_ok=True)
            print(
                json.dumps({"status": "error", "code": "teacher_prompt_failed", "detail": str(exc)}),
                file=sys.stderr,
            )
            return 2

    if args.command == "teacher-data-import":
        import_temporary_path: Path | None = None
        try:
            if args.input.resolve() == args.output.resolve():
                raise ValueError("teacher_import_output_must_not_overwrite_input")
            if args.output.exists():
                raise ValueError("teacher_import_output_already_exists")
            output_content, summary = import_teacher_proposals_jsonl(
                args.input.read_text(encoding="utf-8"),
                args.manifest.read_text(encoding="utf-8"),
                args.candidates.read_text(encoding="utf-8"),
                reviewer_tokens=reviewer_tokens_from_env(),
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=args.output.parent,
                prefix=f".{args.output.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                import_temporary_path = Path(temporary_file.name)
                temporary_file.write(output_content)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            _publish_new_file(import_temporary_path, args.output, conflict_error="teacher_import_output_already_exists")
            print(json.dumps({**summary, "output": str(args.output)}, indent=2))
            return 0
        except (ValueError, OSError) as exc:
            if import_temporary_path is not None:
                import_temporary_path.unlink(missing_ok=True)
            print(
                json.dumps({"status": "error", "code": "teacher_import_failed", "detail": str(exc)}),
                file=sys.stderr,
            )
            return 2

    if args.command == "teacher-data-evaluate":
        try:
            evaluation_report = evaluate_teacher_predictions(
                args.dataset.read_text(encoding="utf-8"),
                args.predictions.read_text(encoding="utf-8"),
                split=args.split,
                reviewer_tokens=reviewer_tokens_from_env(),
            )
        except (ValueError, OSError) as exc:
            print(
                json.dumps({"status": "error", "code": "teacher_evaluation_failed", "detail": str(exc)}),
                file=sys.stderr,
            )
            return 2
        print(json.dumps(asdict(evaluation_report), indent=2))
        return 0

    if args.command == "teacher-data-review":
        temporary_path: Path | None = None
        try:
            tokens = reviewer_tokens_from_env()
            if not tokens:
                raise ValueError("no_dataset_reviewer_credentials_configured")
            reviewer_token = getpass.getpass("MEMORA dataset reviewer token: ")
            reviewer_id = reviewer_id_for_token(tokens, reviewer_token)
            if reviewer_id is None:
                raise ValueError("invalid_dataset_reviewer_credentials")

            if args.input.resolve() == args.output.resolve():
                raise ValueError("review_output_must_not_overwrite_input")
            if args.output.exists():
                raise ValueError("review_output_already_exists")
            if args.limit is not None and args.limit < 1:
                raise ValueError("review_limit_must_be_positive")

            original = args.input.read_text(encoding="utf-8")
            validate_teacher_dataset_jsonl(original, tokens)
            records = [json.loads(line) for line in split_jsonl_lines(original) if line.strip()]
            reviewed = 0
            presented = 0

            for record in records:
                if record["annotation_status"] != "proposed":
                    continue
                if args.split is not None and record["split"] != args.split:
                    continue
                if args.limit is not None and presented >= args.limit:
                    break
                presented += 1
                print()
                print(f"EXAMPLE: {record['example_id']} | split={record['split']} | teacher={record['teacher_id']}")
                print("SOURCE TEXT:")
                print(record["source_text"])
                print("PROPOSED EXTRACTION:")
                print(json.dumps(record["extraction"], ensure_ascii=False, indent=2))
                decision = ""
                while decision not in {"a", "r", "s"}:
                    decision = input("Accept [a], reject [r], or skip [s]? ").strip().lower()
                if decision == "s":
                    continue
                status: Literal["accepted", "rejected"] = "accepted" if decision == "a" else "rejected"
                signed = sign_teacher_dataset_record(
                    record,
                    reviewer_id=reviewer_id,
                    reviewer_token=reviewer_token,
                    decision=status,
                )
                record.clear()
                record.update(signed)
                reviewed += 1

            output_content = "".join(
                json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
                for record in records
            )
            review_report = validate_teacher_dataset_jsonl(output_content, tokens)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=args.output.parent,
                prefix=f".{args.output.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                temporary_file.write(output_content)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            _publish_new_file(temporary_path, args.output, conflict_error="review_output_already_exists")
            print(
                json.dumps(
                    {
                        "reviewed_this_session": reviewed,
                        "presented_this_session": presented,
                        "split_filter": args.split,
                        "limit": args.limit,
                        **asdict(review_report),
                    },
                    indent=2,
                )
            )
            return 0
        except (ValueError, OSError, EOFError) as exc:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            print(
                json.dumps({"status": "error", "code": "dataset_review_failed", "detail": str(exc)}),
                file=sys.stderr,
            )
            return 2

    if args.command == "student-train":
        try:
            result = train_entity_student(
                args.train.read_text(encoding="utf-8"),
                args.validation.read_text(encoding="utf-8"),
                epochs=args.epochs,
                seed=args.seed,
            )
            _publish_student_outputs({
                args.model_output: student_model_to_json(result.model),
                args.validation_predictions: result.validation_predictions_jsonl,
                args.validation_report: json.dumps(result.validation_report, ensure_ascii=False, indent=2) + "\n",
            })
            print(json.dumps({
                "status": "ok",
                "algorithm": result.model.algorithm,
                "training_examples": len(result.model.training_example_ids),
                "validation_examples": result.validation_report["examples"],
                "model": str(args.model_output),
                "validation_report": str(args.validation_report),
            }, indent=2))
            return 0
        except (ValueError, OSError) as exc:
            print(json.dumps({
                "status": "error", "code": "student_training_failed", "detail": str(exc)
            }), file=sys.stderr)
            return 2

    if args.command == "student-evaluate":
        try:
            model = student_model_from_json(args.model.read_text(encoding="utf-8"))
            report, predictions = evaluate_entity_student(
                model, args.dataset.read_text(encoding="utf-8"), expected_split=args.split
            )
            _publish_student_outputs({
                args.predictions: predictions,
                args.report: json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            })
            print(json.dumps({
                "status": "ok", "split": args.split, "examples": report["examples"],
                "report": str(args.report), "predictions": str(args.predictions),
            }, indent=2))
            return 0
        except (ValueError, OSError) as exc:
            print(json.dumps({
                "status": "error", "code": "student_evaluation_failed", "detail": str(exc)
            }), file=sys.stderr)
            return 2

    if args.command == "claim-student-train":
        try:
            claim_result = train_claim_student(
                args.train.read_text(encoding="utf-8"),
                args.validation.read_text(encoding="utf-8"),
            )
            _publish_student_outputs({
                args.model_output: claim_student_model_to_json(claim_result.model),
                args.validation_predictions: claim_result.validation_predictions_jsonl,
                args.validation_report: json.dumps(claim_result.validation_report, ensure_ascii=False, indent=2) + "\n",
            })
            print(json.dumps({
                "status": "ok",
                "algorithm": claim_result.model.algorithm,
                "training_examples": len(claim_result.model.training_example_ids),
                "training_templates": len(claim_result.model.templates),
                "validation_examples": claim_result.validation_report["examples"],
                "validation_report": str(args.validation_report),
            }, indent=2))
            return 0
        except (ValueError, OSError) as exc:
            print(json.dumps({
                "status": "error", "code": "claim_student_training_failed", "detail": str(exc)
            }), file=sys.stderr)
            return 2

    if args.command == "claim-student-evaluate":
        try:
            claim_model = claim_student_model_from_json(args.model.read_text(encoding="utf-8"))
            report, predictions = evaluate_claim_student(
                claim_model, args.dataset.read_text(encoding="utf-8"), expected_split=args.split
            )
            _publish_student_outputs({
                args.predictions: predictions,
                args.report: json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            })
            print(json.dumps({
                "status": "ok", "split": args.split, "examples": report["examples"],
                "report": str(args.report), "predictions": str(args.predictions),
            }, indent=2))
            return 0
        except (ValueError, OSError) as exc:
            print(json.dumps({
                "status": "error", "code": "claim_student_evaluation_failed", "detail": str(exc)
            }), file=sys.stderr)
            return 2

    if args.command == "claim-student-evaluate-end-to-end":
        try:
            entity_model = student_model_from_json(args.entity_model.read_text(encoding="utf-8"))
            claim_model = claim_student_model_from_json(args.model.read_text(encoding="utf-8"))
            report, predictions = evaluate_claim_student_end_to_end(
                entity_model,
                claim_model,
                args.dataset.read_text(encoding="utf-8"),
                expected_split=args.split,
            )
            _publish_student_outputs({
                args.predictions: predictions,
                args.report: json.dumps(report, ensure_ascii=False, indent=2) + "\\n",
            })
            print(json.dumps({
                "status": "ok",
                "split": args.split,
                "examples": report["examples"],
                "report": str(args.report),
                "predictions": str(args.predictions),
            }, indent=2))
            return 0
        except (ValueError, OSError) as exc:
            print(json.dumps({
                "status": "error",
                "code": "claim_student_end_to_end_evaluation_failed",
                "detail": str(exc),
            }), file=sys.stderr)
            return 2

    settings = Settings.from_env()
    database_path = args.database or settings.database_path
    try:
        if args.command == "semantic-index":
            from memora.semantic import MiniLMOnnxEmbedder, index_all_missing_embeddings

            initialize(database_path, settings)
            embedder = MiniLMOnnxEmbedder(intra_op_threads=2)
            with connect(database_path, settings) as connection:
                index_report = index_all_missing_embeddings(
                    connection,
                    settings,
                    embedder,
                    created_at=utc_timestamp(),
                    episode_limit=args.limit,
                )
                integrity_report = check_database(connection)
            print(json.dumps({
                "status": "ok" if integrity_report.ok else "integrity_failed",
                "model_id": embedder.model_id,
                "index": index_report,
                "integrity": {"ok": integrity_report.ok, "problems": list(integrity_report.problems)},
            }, indent=2))
            return 0 if integrity_report.ok else 1

        if args.command == "backup-create":
            initialize(database_path, settings)
            backup_report = create_backup(database_path, args.directory, settings)
            print(json.dumps(_backup_report_payload(backup_report), indent=2))
            return 0

        if args.command == "backup-verify":
            verification_report = verify_backup(args.input)
            print(json.dumps(_backup_report_payload(verification_report), indent=2))
            return 0

        if args.command == "backup-restore":
            restore_report = restore_backup(args.input, args.output)
            print(json.dumps(_backup_report_payload(restore_report), indent=2))
            return 0

        if args.command == "backup-prune":
            retention_days = settings.backup_retention_days if args.retention_days is None else args.retention_days
            prune_report = prune_backups(args.directory, retention_days=retention_days)
            print(json.dumps(asdict(prune_report), indent=2))
            return 0
        if args.command == "init-db":
            startup_report = initialize(database_path, settings)
            print(json.dumps({
                "status": "ok",
                "database": startup_report.database_path,
                "applied_migrations": list(startup_report.applied_migrations),
                "integrity": {"ok": startup_report.integrity.ok, "problems": list(startup_report.integrity.problems)},
            }, indent=2))
            return 0

        if args.command in {
            "redaction-plan", "redaction-execute", "redaction-finalize-scrub",
            "redaction-export-ledger", "redaction-replay-ledger"
        }:
            initialize(database_path, settings)
            with connect(database_path, settings) as connection:
                if args.command == "redaction-plan":
                    operator = _prompt_redaction_operator(settings)
                    plan_result = plan_redaction(
                        connection,
                        settings,
                        args.target_kind,
                        args.target_id,
                        args.reason_code,
                        operator,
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
                    operator = _prompt_redaction_operator(settings)
                    execution_result = execute_redaction(
                        connection,
                        settings,
                        args.redaction_id,
                        args.expected_plan_sha256,
                        operator,
                    )
                    print(json.dumps({
                        "redaction_id": execution_result.redaction_id,
                        "status": execution_result.status,
                        "deleted_counts": execution_result.deleted_counts,
                        "updated_counts": execution_result.updated_counts,
                        "completed_at": execution_result.completed_at,
                        "scrubbed_at": execution_result.scrubbed_at,
                        "scrub_pending": execution_result.scrub_pending,
                    }, indent=2))
                    return 0
                if args.command == "redaction-finalize-scrub":
                    operator = _prompt_redaction_operator(settings)
                    scrubbed_at = finalize_redaction_scrub(
                        connection, settings, args.redaction_id
                    )
                    print(json.dumps({
                        "redaction_id": args.redaction_id,
                        "scrubbed_at": scrubbed_at,
                        "scrub_pending": scrubbed_at is None,
                        "operator": operator,
                    }, indent=2))
                    return 0
                if args.command == "redaction-export-ledger":
                    _prompt_redaction_operator(settings)
                    count = write_redaction_ledger(connection, settings, args.output)
                    print(json.dumps({"status": "ok", "entries": count, "output": str(args.output)}, indent=2))
                    return 0

                operator = _prompt_redaction_operator(settings)
                ledger_text = args.ledger.read_text(encoding="utf-8")
                replay_result = replay_redaction_ledger(connection, settings, ledger_text, operator)
                print(json.dumps({
                    "entries": replay_result.entries,
                    "replayed": replay_result.replayed,
                    "already_present": replay_result.already_present,
                    "target_absent": replay_result.target_absent,
                    "redaction_ids": list(replay_result.redaction_ids),
                    "scrub_pending": list(replay_result.scrub_pending),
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
