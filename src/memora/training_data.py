"""Validation and export rules for MEMORA's synthetic teacher dataset.

Teacher-generated labels are candidates, not automatically trusted training data.
Only explicitly reviewed examples are exported to the training JSONL format.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from memora.claims import ClaimInput, ExtractionPayload

_SCHEMA_VERSION = 1
_MAX_DATASET_BYTES = 32 * 1024 * 1024
_MAX_RECORDS = 10_000
_MAX_LINE_BYTES = 5 * 1024 * 1024
_EXAMPLE_ID = re.compile(r"^[a-z0-9][a-z0-9._:-]{0,63}$")
_SUPPORTED_PREDICATES = {
    "lives_in",
    "works_for",
    "located_in",
    "member_of",
    "participated_in",
    "related_to",
    "has_attribute",
}
_RECORD_KEYS = {"schema_version", "example_id", "source_text", "target", "provenance", "review"}
_TARGET_KEYS = {"entities", "claims"}
_PROVENANCE_KEYS = {"data_class", "generated_by", "batch_id"}
_REVIEW_KEYS = {"status", "reviewer_id", "reviewed_at", "notes"}


@dataclass(frozen=True, slots=True)
class TrainingDataIssue:
    line_number: int
    example_id: str | None
    code: str


@dataclass(frozen=True, slots=True)
class TrainingDataReport:
    total_records: int
    valid_records: int
    pending_records: int
    approved_records: int
    rejected_records: int
    training_eligible_records: int
    issues: tuple[TrainingDataIssue, ...]
    approved_examples: tuple[dict[str, Any], ...]

    @property
    def ok(self) -> bool:
        return not self.issues


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant: {value}")


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _has_exact_keys(value: Mapping[str, Any], expected: set[str]) -> bool:
    return set(value.keys()) == expected


def _aware_timestamp(value: object) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() is not None


def _record_issues(record: object) -> tuple[str | None, list[str], bool]:
    issues: list[str] = []
    if not isinstance(record, dict):
        return None, ["record_not_object"], False

    raw_id = record.get("example_id")
    example_id = raw_id if isinstance(raw_id, str) else None
    if not _has_exact_keys(record, _RECORD_KEYS):
        issues.append("record_keys_invalid")
    if type(record.get("schema_version")) is not int or record.get("schema_version") != _SCHEMA_VERSION:
        issues.append("schema_version_unsupported")
    if example_id is None or not _EXAMPLE_ID.fullmatch(example_id):
        issues.append("example_id_invalid")

    source_text = record.get("source_text")
    if not isinstance(source_text, str) or not source_text.strip() or len(source_text) > 100_000:
        issues.append("source_text_invalid")
        source = ""
    else:
        source = source_text

    provenance = record.get("provenance")
    if not isinstance(provenance, dict) or not _has_exact_keys(provenance, _PROVENANCE_KEYS):
        issues.append("provenance_invalid")
    else:
        if provenance.get("data_class") != "synthetic":
            issues.append("non_synthetic_record")
        for key in ("generated_by", "batch_id"):
            value = provenance.get(key)
            if not isinstance(value, str) or not value.strip() or len(value) > 128:
                issues.append("provenance_invalid")

    review = record.get("review")
    status: str | None = None
    if not isinstance(review, dict) or not _has_exact_keys(review, _REVIEW_KEYS):
        issues.append("review_invalid")
    else:
        status_value = review.get("status")
        if not isinstance(status_value, str) or status_value not in {"pending", "approved", "rejected"}:
            issues.append("review_status_invalid")
        else:
            status = status_value
        reviewer = review.get("reviewer_id")
        reviewed_at = review.get("reviewed_at")
        notes = review.get("notes")
        if reviewer is not None and (
            not isinstance(reviewer, str) or not reviewer.strip() or len(reviewer) > 128
        ):
            issues.append("reviewer_invalid")
        if notes is not None and (not isinstance(notes, str) or len(notes) > 2_000):
            issues.append("review_notes_invalid")
        if status == "pending":
            if reviewer is not None or reviewed_at is not None:
                issues.append("pending_review_must_not_name_reviewer")
        elif status in {"approved", "rejected"}:
            if not isinstance(reviewer, str) or not reviewer.strip() or not _aware_timestamp(reviewed_at):
                issues.append("completed_review_requires_reviewer_and_timestamp")

    target = record.get("target")
    if not isinstance(target, dict) or not _has_exact_keys(target, _TARGET_KEYS):
        issues.append("target_invalid")
        return example_id, issues, False

    entities = target.get("entities")
    claims = target.get("claims")
    if not isinstance(entities, list) or not isinstance(claims, list):
        issues.append("target_invalid")
        return example_id, issues, False

    try:
        parsed_payload = ExtractionPayload.model_validate({
            "extractor_name": "training-data.validator",
            "extractor_version": "1",
            "entities": entities,
            "claims": claims,
        })
    except ValidationError:
        issues.append("target_schema_invalid")
        return example_id, issues, False

    entity_refs = {entity.ref for entity in parsed_payload.entities}
    for entity in parsed_payload.entities:
        for mention in entity.mentions:
            if mention.start_char >= mention.end_char or mention.end_char > len(source):
                issues.append("mention_span_invalid")
                continue
            if not source[mention.start_char:mention.end_char].strip():
                issues.append("mention_span_empty")

    for index, raw_claim in enumerate(parsed_payload.claims):
        try:
            claim = ClaimInput.model_validate(raw_claim)
        except ValidationError:
            issues.append(f"claim_{index}_schema_invalid")
            continue
        if claim.predicate_id not in _SUPPORTED_PREDICATES:
            issues.append(f"claim_{index}_predicate_unsupported")
        if claim.subject_ref not in entity_refs:
            issues.append(f"claim_{index}_subject_unknown")
        if claim.object_entity_ref is not None and claim.object_entity_ref not in entity_refs:
            issues.append(f"claim_{index}_object_unknown")
        for evidence in claim.evidence:
            if evidence.start_char >= evidence.end_char or evidence.end_char > len(source):
                issues.append(f"claim_{index}_evidence_span_invalid")
                continue
            if source[evidence.start_char:evidence.end_char] != evidence.quote:
                issues.append(f"claim_{index}_evidence_quote_mismatch")
            for attribution in evidence.attributions:
                if attribution.entity_ref is not None and attribution.entity_ref not in entity_refs:
                    issues.append(f"claim_{index}_attribution_unknown")

    eligible = status == "approved" and not issues
    return example_id, issues, eligible


def validate_training_jsonl(contents: str) -> TrainingDataReport:
    """Validate a JSONL dataset and calculate its reviewed training-eligible subset."""
    try:
        encoded = contents.encode("utf-8")
    except UnicodeEncodeError:
        issue = TrainingDataIssue(0, None, "dataset_not_valid_utf8")
        return TrainingDataReport(0, 0, 0, 0, 0, 0, (issue,), ())
    if len(encoded) > _MAX_DATASET_BYTES:
        issue = TrainingDataIssue(0, None, "dataset_too_large")
        return TrainingDataReport(0, 0, 0, 0, 0, 0, (issue,), ())

    lines = contents.splitlines()
    if not lines:
        issue = TrainingDataIssue(0, None, "empty_dataset")
        return TrainingDataReport(0, 0, 0, 0, 0, 0, (issue,), ())
    if len(lines) > _MAX_RECORDS:
        issue = TrainingDataIssue(0, None, "too_many_records")
        return TrainingDataReport(0, 0, 0, 0, 0, 0, (issue,), ())

    issues: list[TrainingDataIssue] = []
    seen_ids: set[str] = set()
    valid_records = pending_records = approved_records = rejected_records = 0
    approved_examples: list[dict[str, Any]] = []

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            issues.append(TrainingDataIssue(line_number, None, "blank_line"))
            continue
        if len(line.encode("utf-8")) > _MAX_LINE_BYTES:
            issues.append(TrainingDataIssue(line_number, None, "record_too_large"))
            continue
        try:
            record = json.loads(
                line,
                object_pairs_hook=_object_without_duplicate_keys,
                parse_constant=_reject_constant,
            )
        except (json.JSONDecodeError, ValueError):
            issues.append(TrainingDataIssue(line_number, None, "invalid_json"))
            continue

        example_id, record_errors, eligible = _record_issues(record)
        if example_id is not None:
            if example_id in seen_ids:
                record_errors.append("duplicate_example_id")
            seen_ids.add(example_id)

        status_value: object = (
            record.get("review", {}).get("status")
            if isinstance(record, dict) and isinstance(record.get("review"), dict)
            else None
        )
        if status_value == "pending":
            pending_records += 1
        elif status_value == "approved":
            approved_records += 1
        elif status_value == "rejected":
            rejected_records += 1

        if record_errors:
            issues.extend(
                TrainingDataIssue(line_number, example_id, code)
                for code in sorted(set(record_errors))
            )
            continue

        valid_records += 1
        if eligible and isinstance(record, dict):
            approved_examples.append(record)

    return TrainingDataReport(
        total_records=len(lines),
        valid_records=valid_records,
        pending_records=pending_records,
        approved_records=approved_records,
        rejected_records=rejected_records,
        training_eligible_records=len(approved_examples),
        issues=tuple(issues),
        approved_examples=tuple(approved_examples),
    )


def export_approved_training_jsonl(contents: str) -> str:
    """Export only valid, explicitly approved examples as source/target JSONL."""
    report = validate_training_jsonl(contents)
    if not report.ok:
        raise ValueError("training dataset validation failed")
    rows = [
        {
            "example_id": record["example_id"],
            "source_text": record["source_text"],
            "target": record["target"],
        }
        for record in report.approved_examples
    ]
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for row in rows
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate MEMORA's synthetic teacher dataset.")
    parser.add_argument("input", type=Path, help="UTF-8 JSONL dataset file")
    parser.add_argument(
        "--approved-output",
        type=Path,
        help="optional output JSONL path containing only approved source/target pairs",
    )
    args = parser.parse_args(argv)

    try:
        contents = args.input.read_text(encoding="utf-8")
        report = validate_training_jsonl(contents)
        output_path: str | None = None
        exported = 0
        if report.ok and args.approved_output is not None:
            output = export_approved_training_jsonl(contents)
            if args.approved_output.resolve() == args.input.resolve():
                raise ValueError("approved output must not overwrite the source dataset")
            args.approved_output.parent.mkdir(parents=True, exist_ok=True)
            args.approved_output.write_text(output, encoding="utf-8")
            output_path = str(args.approved_output)
            exported = len(output.splitlines()) if output else 0
        payload = {
            "ok": report.ok,
            "total_records": report.total_records,
            "valid_records": report.valid_records,
            "pending_records": report.pending_records,
            "approved_records": report.approved_records,
            "rejected_records": report.rejected_records,
            "training_eligible_records": report.training_eligible_records,
            "exported_records": exported,
            "approved_output": output_path,
            "issues": [asdict(issue) for issue in report.issues],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if report.ok else 2
    except (OSError, UnicodeError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": type(exc).__name__}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
