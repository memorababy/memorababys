"""Strict validation and signed review for synthetic teacher-proposed examples."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal
from urllib.error import URLError
from urllib.request import Request, urlopen

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from memora.claims import ClaimInput, ExtractionPayload

_HEX_SHA256 = r"^[0-9a-f]{64}$"
_ID_PATTERN = r"^[A-Za-z0-9_.:-]{1,64}$"
_MAX_DATASET_BYTES = 64 * 1024 * 1024
_MAX_DATASET_LINES = 10_000
_MAX_DATASET_LINE_BYTES = 5 * 1024 * 1024


def split_jsonl_lines(content: str) -> list[str]:
    """Split physical LF/CRLF JSONL records without treating Unicode separators as delimiters."""
    lines = content.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [line[:-1] if line.endswith("\r") else line for line in lines]


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_json_object_key")
        result[key] = value
    return result


def _reject_nonstandard_json_constant(value: str) -> None:
    raise ValueError(f"nonstandard_json_constant:{value}")


class DatasetInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HumanReview(DatasetInput):
    reviewer_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.:-]{1,128}$")
    reviewed_at: AwareDatetime
    note: str | None = Field(default=None, max_length=2_000)
    signature: str = Field(pattern=_HEX_SHA256)
    method: Literal["hmac-sha256", "github-comment"] = "hmac-sha256"
    github_repository: str | None = Field(default=None, max_length=256)
    github_pull_request: int | None = Field(default=None, ge=1)
    github_comment_id: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_review_method(self) -> HumanReview:
        github_fields = (self.github_repository, self.github_pull_request, self.github_comment_id)
        if self.method == "hmac-sha256" and any(value is not None for value in github_fields):
            raise ValueError("hmac_review_must_not_include_github_attestation_fields")
        if self.method == "github-comment":
            if self.reviewer_id != "memorababy":
                raise ValueError("github_review_reviewer_not_trusted")
            if self.github_repository != "memorababy/memorababys" or self.github_pull_request != 61:
                raise ValueError("github_review_repository_or_pull_request_not_trusted")
            if self.github_comment_id is None:
                raise ValueError("github_review_comment_id_required")
        return self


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
        if not self.source_text.strip():
            raise ValueError("source_text_must_not_be_blank")
        if "\x00" in self.source_text:
            raise ValueError("source_text_must_not_contain_nul")
        actual_hash = hashlib.sha256(self.source_text.encode("utf-8")).hexdigest()
        if actual_hash != self.source_sha256:
            raise ValueError("source_sha256 does not match source_text")

        needs_review = self.annotation_status in {"accepted", "rejected"}
        if needs_review and self.review is None:
            raise ValueError("accepted or rejected annotations require signed review metadata")
        if not needs_review and self.review is not None:
            raise ValueError("proposed annotations must not include review metadata")

        validate_extraction_payload(self.source_text, self.extraction)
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


def validate_extraction_payload(source_text: str, extraction: ExtractionPayload) -> None:
    """Validate extraction references and exact source evidence for a payload."""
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


def validate_reviewer_tokens(tokens: Mapping[str, str]) -> dict[str, str]:
    """Validate and copy trusted reviewer credentials; tokens stay outside dataset files."""
    if not isinstance(tokens, Mapping):
        raise ValueError("reviewer_tokens_must_be_a_mapping")
    clean: dict[str, str] = {}
    seen_secrets: set[str] = set()
    for reviewer_id, token in tokens.items():
        if not isinstance(reviewer_id, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", reviewer_id):
            raise ValueError("invalid_reviewer_id")
        if not isinstance(token, str) or not 32 <= len(token) <= 512:
            raise ValueError("reviewer_tokens_must_contain_between_32_and_512_characters")
        try:
            token.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("reviewer_tokens_must_be_valid_utf8") from exc
        if token in seen_secrets or reviewer_id in clean:
            raise ValueError("reviewer_ids_and_tokens_must_be_unique")
        clean[reviewer_id] = token
        seen_secrets.add(token)
    return clean


def reviewer_tokens_from_env() -> dict[str, str]:
    """Load reviewer secrets from a local environment variable."""
    raw = os.getenv("MEMORA_DATASET_REVIEWER_TOKENS", "{}")
    try:
        parsed = json.loads(
            raw,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_nonstandard_json_constant,
        )
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError("MEMORA_DATASET_REVIEWER_TOKENS_must_be_a_strict_JSON_object") from exc
    if not isinstance(parsed, dict):
        raise ValueError("MEMORA_DATASET_REVIEWER_TOKENS_must_be_a_JSON_object")
    return validate_reviewer_tokens(parsed)


def reviewer_id_for_token(tokens: Mapping[str, str], token: str) -> str | None:
    """Resolve a reviewer identity from a secret using constant-time byte comparisons."""
    if not isinstance(token, str):
        raise ValueError("reviewer_token_must_be_text")
    try:
        candidate = token.encode("utf-8")
    except UnicodeEncodeError:
        return None
    matched: str | None = None
    for reviewer_id, configured_token in validate_reviewer_tokens(tokens).items():
        if hmac.compare_digest(candidate, configured_token.encode("utf-8")):
            matched = reviewer_id
    return matched


def _review_message(record: TeacherDatasetRecord) -> bytes:
    if record.review is None:
        raise ValueError("review_metadata_required")
    signed_record = record.model_dump(mode="json", exclude={"review"})
    signed_review = record.review.model_dump(mode="json", exclude={"signature"})
    if record.review.method == "hmac-sha256":
        # Preserve the original HMAC message format for existing signed datasets.
        for key in ("method", "github_repository", "github_pull_request", "github_comment_id"):
            signed_review.pop(key, None)
    payload = {"record": signed_record, "review": signed_review}
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sign_teacher_dataset_record_github_comment(
    record_data: Mapping[str, Any],
    *,
    reviewer_id: str,
    github_comment_id: int,
    reviewed_at: datetime,
    note: str,
) -> dict[str, Any]:
    """Bind an accepted decision to an owner-authored GitHub approval comment.

    The returned digest is not a standalone signature: validation also checks
    the public GitHub comment's author and exact record-digest attestation.
    """
    if reviewer_id != "memorababy":
        raise ValueError("github_review_reviewer_not_trusted")
    draft = dict(record_data)
    draft["annotation_status"] = "accepted"
    draft["review"] = {
        "reviewer_id": reviewer_id,
        "reviewed_at": reviewed_at.isoformat(),
        "note": note,
        "signature": "0" * 64,
        "method": "github-comment",
        "github_repository": "memorababy/memorababys",
        "github_pull_request": 61,
        "github_comment_id": github_comment_id,
    }
    record = TeacherDatasetRecord.model_validate(draft)
    signature = hashlib.sha256(_review_message(record)).hexdigest()
    signed = record.model_dump(mode="json")
    assert signed["review"] is not None
    signed["review"]["signature"] = signature
    return signed


def sign_teacher_dataset_record(
    record_data: Mapping[str, Any],
    *,
    reviewer_id: str,
    reviewer_token: str,
    decision: Literal["accepted", "rejected"],
    note: str | None = None,
    reviewed_at: datetime | None = None,
) -> dict[str, Any]:
    """Create a signed decision bound to the exact source, split and annotation."""
    if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", reviewer_id):
        raise ValueError("invalid_reviewer_id")
    if not isinstance(reviewer_token, str) or not 32 <= len(reviewer_token) <= 512:
        raise ValueError("reviewer_token_must_contain_between_32_and_512_characters")
    try:
        reviewer_token_bytes = reviewer_token.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("reviewer_token_must_be_valid_utf8") from exc
    timestamp = reviewed_at or datetime.now(UTC)
    draft = dict(record_data)
    draft["annotation_status"] = decision
    draft["review"] = {
        "reviewer_id": reviewer_id,
        "reviewed_at": timestamp.isoformat(),
        "note": note,
        "signature": "0" * 64,
    }
    record = TeacherDatasetRecord.model_validate(draft)
    signature = hmac.new(reviewer_token_bytes, _review_message(record), hashlib.sha256).hexdigest()
    signed = record.model_dump(mode="json")
    assert signed["review"] is not None
    signed["review"]["signature"] = signature
    return signed


def _fetch_github_approval_comment(comment_id: int) -> dict[str, Any] | None:
    """Fetch a public GitHub PR comment used as an owner approval attestation."""
    url = f"https://api.github.com/repos/memorabababy/memorababys/issues/comments/{comment_id}"
    request = Request(url, headers={
        "Accept": "application/vnd.github+json",
        "User-Agent": "MEMORA-teacher-dataset-review",
        "X-GitHub-Api-Version": "2022-11-28",
    })
    try:
        with urlopen(request, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, URLError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _github_approval_block(comment_body: str) -> dict[str, Any] | None:
    marker = "<!-- MEMORA-DATASET-APPROVAL-V1\n"
    end_marker = "\n-->"
    start = comment_body.find(marker)
    if start < 0:
        return None
    start += len(marker)
    end = comment_body.find(end_marker, start)
    if end < 0:
        return None
    try:
        payload = json.loads(
            comment_body[start:end],
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_nonstandard_json_constant,
        )
    except (json.JSONDecodeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _verify_github_comment_review(
    record: TeacherDatasetRecord,
    comment: Mapping[str, Any] | None,
) -> bool:
    review = record.review
    if review is None or comment is None or review.github_comment_id is None:
        return False
    expected_digest = hashlib.sha256(_review_message(record)).hexdigest()
    if not hmac.compare_digest(expected_digest, review.signature):
        return False
    if comment.get("id") != review.github_comment_id:
        return False
    user = comment.get("user")
    if not isinstance(user, Mapping) or user.get("login") != review.reviewer_id:
        return False
    expected_url = (
        f"https://github.com/{review.github_repository}/pull/{review.github_pull_request}"
        f"#issuecomment-{review.github_comment_id}"
    )
    if comment.get("html_url") != expected_url:
        return False
    try:
        comment_time = datetime.fromisoformat(str(comment.get("created_at", "")).replace("Z", "+00:00"))
    except ValueError:
        return False
    if comment_time != review.reviewed_at:
        return False
    body = comment.get("body")
    if not isinstance(body, str):
        return False
    approval = _github_approval_block(body)
    if approval is None:
        return False
    digests = approval.get("record_digests")
    return (
        approval.get("repository") == review.github_repository
        and approval.get("pull_request") == review.github_pull_request
        and approval.get("decision") == "accept"
        and approval.get("reviewer_id") == review.reviewer_id
        and isinstance(digests, dict)
        and digests.get(record.example_id) == review.signature
    )


def _verify_review_signature(
    record: TeacherDatasetRecord,
    tokens: Mapping[str, str],
    github_approval_comments: Mapping[int, Mapping[str, Any]] | None = None,
) -> bool:
    if record.review is None:
        return False
    if record.review.method == "github-comment":
        comment_id = record.review.github_comment_id
        if comment_id is None:
            return False
        comment = None if github_approval_comments is None else github_approval_comments.get(comment_id)
        if comment is None:
            comment = _fetch_github_approval_comment(comment_id)
        return _verify_github_comment_review(record, comment)
    token = tokens.get(record.review.reviewer_id)
    if token is None:
        return False
    expected = hmac.new(token.encode("utf-8"), _review_message(record), hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, record.review.signature)


def review_teacher_dataset_from_github_comment(
    dataset_content: str,
    *,
    github_comment_id: int,
) -> tuple[str, dict[str, int | str]]:
    """Accept only pending records explicitly covered by the repository owner's PR comment."""
    comment = _fetch_github_approval_comment(github_comment_id)
    if comment is None:
        raise ValueError("github_approval_comment_unavailable")
    user = comment.get("user")
    if not isinstance(user, Mapping) or user.get("login") != "memorababy":
        raise ValueError("github_approval_comment_author_not_trusted")
    body = comment.get("body")
    if not isinstance(body, str):
        raise ValueError("github_approval_comment_body_invalid")
    approval = _github_approval_block(body)
    if approval is None:
        raise ValueError("github_approval_attestation_missing")
    digests = approval.get("record_digests")
    if (
        approval.get("repository") != "memorababy/memorababys"
        or approval.get("pull_request") != 61
        or approval.get("reviewer_id") != "memorababy"
        or approval.get("decision") != "accept"
        or not isinstance(digests, dict)
        or not digests
        or any(not isinstance(key, str) or not isinstance(value, str) or not re.fullmatch(_HEX_SHA256, value)
               for key, value in digests.items())
    ):
        raise ValueError("github_approval_attestation_invalid")
    try:
        reviewed_at = datetime.fromisoformat(str(comment.get("created_at", "")).replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("github_approval_comment_timestamp_invalid") from exc
    note = approval.get("note")
    if not isinstance(note, str) or not note.strip() or len(note) > 2_000:
        raise ValueError("github_approval_note_invalid")

    tokens: dict[str, str] = {}
    validate_teacher_dataset_jsonl(dataset_content, tokens)
    rows: list[dict[str, Any]] = []
    records_by_id: dict[str, dict[str, Any]] = {}
    for line in split_jsonl_lines(dataset_content):
        if not line.strip():
            continue
        raw = _strict_dataset_json_object(line)
        rows.append(raw)
        records_by_id[str(raw["example_id"])] = raw

    unknown = sorted(set(digests) - set(records_by_id))
    if unknown:
        raise ValueError("github_approval_unknown_examples:" + ",".join(unknown))
    approved: list[str] = []
    for example_id, expected_digest in digests.items():
        raw = records_by_id[example_id]
        if raw.get("annotation_status") != "proposed" or raw.get("review") is not None:
            raise ValueError(f"github_approval_record_not_pending:{example_id}")
        signed = sign_teacher_dataset_record_github_comment(
            raw,
            reviewer_id="memorababy",
            github_comment_id=github_comment_id,
            reviewed_at=reviewed_at,
            note=note,
        )
        actual_digest = signed["review"]["signature"]
        if not hmac.compare_digest(actual_digest, expected_digest):
            raise ValueError(f"github_approval_record_digest_mismatch:{example_id}")
        records_by_id[example_id] = signed
        approved.append(example_id)

    output = "".join(
        json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\\n"
        for record in rows
    )
    final_report = validate_teacher_dataset_jsonl(
        output,
        tokens,
        github_approval_comments={github_comment_id: comment},
    )
    summary: dict[str, int | str] = {
        "status": "ok",
        "accepted_from_github_comment": len(approved),
        "records": final_report.records,
        "proposed": final_report.proposed,
        "accepted": final_report.accepted,
        "rejected": final_report.rejected,
        "training_eligible": final_report.training_eligible,
        "evaluation_eligible": final_report.evaluation_eligible,
        "github_comment_id": github_comment_id,
        "reviewer_id": "memorababy",
    }
    return output, summary


def _strict_dataset_json_object(line: str) -> dict[str, Any]:
    try:
        payload = json.loads(
            line,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_nonstandard_json_constant,
        )
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError("dataset_invalid_json") from exc
    if not isinstance(payload, dict):
        raise ValueError("dataset_invalid_json")
    return payload


def export_accepted_teacher_data_jsonl(
    content: str,
    *,
    split: Literal["train", "validation", "test"],
    reviewer_tokens: Mapping[str, str] | None = None,
    github_approval_comments: Mapping[int, Mapping[str, Any]] | None = None,
) -> str:
    """Export only signed accepted records for one explicit dataset split.

    Output is provider/model neutral: each line contains the exact source text
    and structured extraction target, with non-training identifiers for audit.
    """
    if split not in {"train", "validation", "test"}:
        raise ValueError("invalid_dataset_split")
    tokens = validate_reviewer_tokens({} if reviewer_tokens is None else reviewer_tokens)
    validate_teacher_dataset_jsonl(content, tokens, github_approval_comments)

    exported: list[str] = []
    for line in split_jsonl_lines(content):
        if not line.strip():
            continue
        raw: Any = json.loads(line)
        record = TeacherDatasetRecord.model_validate(raw)
        if record.split != split or record.annotation_status != "accepted":
            continue
        row = {
            "schema_version": 1,
            "example_id": record.example_id,
            "group_id": record.group_id,
            "split": record.split,
            "input_text": record.source_text,
            "target": record.extraction.model_dump(mode="json", include={"entities", "claims"}),
        }
        exported.append(
            json.dumps(
                row,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        )

    if not exported:
        raise ValueError(f"no_signed_accepted_examples_in_{split}_split")
    return "\n".join(exported) + "\n"


def validate_teacher_dataset_jsonl(
    content: str,
    reviewer_tokens: Mapping[str, str] | None = None,
    github_approval_comments: Mapping[int, Mapping[str, Any]] | None = None,
) -> TeacherDatasetReport:
    """Validate structure, provenance, signed reviews and leakage-safe splits.

    A signature proves use of a configured reviewer secret, not that an
    interpretation is objectively correct. A person must still inspect it.
    """
    tokens = validate_reviewer_tokens({} if reviewer_tokens is None else reviewer_tokens)
    if not isinstance(content, str):
        raise ValueError("dataset_content_must_be_text")
    try:
        encoded = content.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("dataset_content_must_be_utf8") from exc
    if len(encoded) > _MAX_DATASET_BYTES:
        raise ValueError("dataset_exceeds_64_mib_limit")

    lines = split_jsonl_lines(content)
    if len(lines) > _MAX_DATASET_LINES:
        raise ValueError("dataset_exceeds_10000_lines")

    records: list[TeacherDatasetRecord] = []
    seen_example_ids: set[str] = set()
    seen_source_hashes: set[str] = set()
    group_splits: dict[str, str] = {}

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        if len(line.encode("utf-8")) > _MAX_DATASET_LINE_BYTES:
            raise ValueError(f"line_{line_number}_exceeds_5_mib_limit")
        try:
            raw: Any = json.loads(
                line,
                object_pairs_hook=_reject_duplicate_json_keys,
                parse_constant=_reject_nonstandard_json_constant,
            )
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"line_{line_number}_invalid_json") from exc
        try:
            record = TeacherDatasetRecord.model_validate(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"line_{line_number}_invalid_record") from exc

        if record.review is not None and not _verify_review_signature(record, tokens, github_approval_comments):
            raise ValueError(f"line_{line_number}_invalid_review_signature")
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
