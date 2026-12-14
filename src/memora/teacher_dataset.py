"""Strict validation for synthetic teacher-proposed training examples.

A valid record is not automatically a correct annotation. Proposed labels remain
ineligible for training until a human reviewer explicitly accepts them.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from memora.claims import ClaimInput, ExtractionPayload

_HEX_SHA256 = r"^[0-9a-f]{64}$"
_ID_PATTERN = r"^[A-Za-z0-9_.:-]{1,64}$"
_MAX_DATASET_BYTES = 64 * 1024 * 1024


class DatasetInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HumanReview(DatasetInput):
    reviewer_id: str = Field(min_length=1, max_length=128)
    reviewed_at: AwareDatetime
    note: str | None = Field(default=None, max_length=2_000)


class TeacherDatasetRecord(DatasetInput):
    """One synthetic source episode and its proposed structured annotation."""

    schema_version: Literal[1]
    example_id: str = Field(pattern=_ID_PATTERN)
    group_id: str = Field(pattern=_ID_PATTERN)
    split: Literal["train", "validation", "test"]
    synthetic: Literal[True]
    source_text: str = Field(min_length=1, max_length=100_000)
    source_sha256: str = Field(pattern=_HEX_SHA256)
    teacher_id: str = Field(min_length=1, max_length=128)
    teacher_version: str = Field(min_length=1, max_length=64)
    annotation_status: Literal["proposed", "accepted", "rejected"] = "proposed"
    review: HumanReview | None = None
    extraction: ExtractionPayload

    @model_validator(mode="after")
    def validate_record(self) -> TeacherDatasetRecord:
        actual_hash = hashlib.sha256(self.source_text.encode("utf-8")).hexdigest()
        if actual_hash != self.source_sha256:
            raise ValueError("source_sha256 does not match source_text")

        needs_review = self.annotation_status in {"accepted", "rejected"}
        if needs_review and self.review is None:
            raise ValueError("accepted or rejected annotations require human review metadata")
        if not needs_review and self.review is not None:
            raise ValueError("proposed annotations must not include human review metadata")

        _validate_extraction(self.source_text, self.extraction)
        return self


@dataclass(frozen=True, slots=True)
class TeacherDatasetReport:
    records: int
    proposed: int
    accepted: int
    rejected: int
    train: int
    validation: int
    test: int
    training_eligible: int
    evaluation_eligible: int
    unique_groups: int


def _validate_extraction(source_text: str, extraction: ExtractionPayload) -> None:
    entity_refs = {entity.ref for entity in extraction.entities}

    for entity in extraction.entities:
        for mention_index, mention in enumerate(entity.mentions):
            if mention.end_char <= mention.start_char or mention.end_char > len(source_text):
                raise ValueError(f"entity_{entity.ref}_mention_{mention_index}_span_out_of_bounds")
            if not source_text[mention.start_char:mention.end_char].strip():
                raise ValueError(f"entity_{entity.ref}_mention_{mention_index}_is_empty")

    for claim_index, raw_claim in enumerate(extraction.claims):
        try:
            claim = ClaimInput.model_validate(raw_claim)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"claim_{claim_index}_invalid_schema") from exc

        if claim.subject_ref not in entity_refs:
            raise ValueError(f"claim_{claim_index}_unknown_subject_ref")
        if claim.object_entity_ref is not None and claim.object_entity_ref not in entity_refs:
            raise ValueError(f"claim_{claim_index}_unknown_object_ref")

        for evidence_index, evidence in enumerate(claim.evidence):
            if evidence.end_char > len(source_text):
                raise ValueError(f"claim_{claim_index}_evidence_{evidence_index}_span_out_of_bounds")
            actual_quote = source_text[evidence.start_char:evidence.end_char]
            if actual_quote != evidence.quote:
                raise ValueError(f"claim_{claim_index}_evidence_{evidence_index}_quote_mismatch")
            for attribution in evidence.attributions:
                if attribution.entity_ref is not None and attribution.entity_ref not in entity_refs:
                    raise ValueError(f"claim_{claim_index}_unknown_attribution_ref")


def validate_teacher_dataset_jsonl(content: str) -> TeacherDatasetReport:
    """Validate JSONL records, source hashes, exact spans, and leakage-safe splits.

    This validates structure and evidence offsets. It does not certify that an
    interpretation is factually correct; proposed annotations need human review.
    """
    if not isinstance(content, str):
        raise ValueError("dataset_content_must_be_text")
    try:
        encoded = content.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("dataset_content_must_be_utf8") from exc
    if len(encoded) > _MAX_DATASET_BYTES:
        raise ValueError("dataset_exceeds_64_mib_limit")

    records: list[TeacherDatasetRecord] = []
    seen_example_ids: set[str] = set()
    seen_source_hashes: set[str] = set()
    group_splits: dict[str, str] = {}

    for line_number, line in enumerate(content.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw: Any = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line_{line_number}_invalid_json") from exc
        try:
            record = TeacherDatasetRecord.model_validate(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"line_{line_number}_invalid_record") from exc

        if record.example_id in seen_example_ids:
            raise ValueError(f"line_{line_number}_duplicate_example_id")
        if record.source_sha256 in seen_source_hashes:
            raise ValueError(f"line_{line_number}_duplicate_source_text")
        previous_split = group_splits.get(record.group_id)
        if previous_split is not None and previous_split != record.split:
            raise ValueError(f"line_{line_number}_group_leaks_across_splits")

        seen_example_ids.add(record.example_id)
        seen_source_hashes.add(record.source_sha256)
        group_splits[record.group_id] = record.split
        records.append(record)

    if not records:
        raise ValueError("dataset_contains_no_records")

    statuses = Counter(record.annotation_status for record in records)
    splits = Counter(record.split for record in records)
    training_eligible = sum(
        record.annotation_status == "accepted" and record.split == "train"
        for record in records
    )
    evaluation_eligible = sum(
        record.annotation_status == "accepted" and record.split in {"validation", "test"}
        for record in records
    )
    return TeacherDatasetReport(
        records=len(records),
        proposed=statuses["proposed"],
        accepted=statuses["accepted"],
        rejected=statuses["rejected"],
        train=splits["train"],
        validation=splits["validation"],
        test=splits["test"],
        training_eligible=training_eligible,
        evaluation_eligible=evaluation_eligible,
        unique_groups=len(group_splits),
    )
