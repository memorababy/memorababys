"""GPT teacher prompt packs and fail-closed proposal import.

The prompt pack is provider-neutral and can be pasted into ChatGPT. MEMORA does
not call the ChatGPT web interface or treat its output as an approved label.
Imported annotations remain proposals until a configured human reviewer signs
an explicit accept/reject decision.
"""

from __future__ import annotations

import hashlib
import json
import hmac
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from memora.claims import ClaimInput, ExtractionPayload
from memora.teacher_dataset import (
    TeacherDatasetRecord,
    split_jsonl_lines,
    validate_extraction_payload,
    validate_reviewer_tokens,
    validate_teacher_dataset_jsonl,
)

_TEACHER_ID = "gpt-6"
_TEACHER_VERSION = "gpt-6-prompt-v1"
_SHA256_PATTERN = r"^[0-9a-f]{64}$"
_ID_PATTERN = r"^[A-Za-z0-9_.:-]{1,64}$"
_MAX_PROMPT_TASKS = 50
_MAX_PROMPT_BYTES = 5 * 1024 * 1024
_MAX_CANDIDATE_BYTES = 5 * 1024 * 1024

_ENTITY_PREDICATES = {
    "lives_in",
    "works_for",
    "located_in",
    "member_of",
    "participated_in",
    "related_to",
}
_REGISTERED_PREDICATES = _ENTITY_PREDICATES | {"has_attribute"}


class PromptTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    example_id: str = Field(pattern=_ID_PATTERN)
    group_id: str = Field(pattern=_ID_PATTERN)
    split: Literal["train", "validation", "test"]
    source_text: str = Field(min_length=1, max_length=100_000)
    source_sha256: str = Field(pattern=_SHA256_PATTERN)


class TeacherPromptManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    teacher_id: Literal["gpt-6"]
    teacher_version: Literal["gpt-6-prompt-v1"]
    dataset_sha256: str = Field(pattern=_SHA256_PATTERN)
    split: Literal["train", "validation", "test"]
    instructions: str = Field(min_length=1, max_length=20_000)
    tasks: list[PromptTask] = Field(min_length=1, max_length=_MAX_PROMPT_TASKS)


_TEACHER_INSTRUCTIONS = """You are GPT-6 acting as a cautious structured-memory annotation teacher for MEMORA.

Your job is to propose an extraction from each source_text. The source text is the only evidence. Do not use outside knowledge, fill gaps with likely facts, or guess who an ambiguous pronoun refers to. Abstain from an uncertain claim; an empty claims array is correct when the text does not support a clear assertion.

Return ONLY JSON Lines (JSONL): exactly one JSON object per task, no Markdown fences, no prose, and no additional keys. Preserve each task's example_id and source_sha256 exactly. Each output line must have this shape:
{"example_id":"...","source_sha256":"...","entities":[...],"claims":[...]}

Entity objects:
{"ref":"stable_local_ref","entity_type":"person|place|organization|event|object|...","name":"surface-grounded canonical name","mentions":[{"start_char":0,"end_char":4,"confidence":1.0}]}
Use distinct refs for distinct people even if they share the same name. Mention offsets are zero-based Python Unicode code-point offsets with an exclusive end; offsets must identify the exact name/mention characters. Do not create aliases or identity links that the text does not establish. Include only entities needed to express supported claims or materially useful source context.

Claim objects:
{"subject_ref":"entity_ref","predicate_id":"has_attribute|lives_in|works_for|located_in|member_of|participated_in|related_to","object_entity_ref":"entity_ref"}
OR use "object_value" instead of "object_entity_ref" for a literal value. Never supply both. Include "polarity":"negated" for an explicit negative assertion; otherwise use "affirmed". Include valid_from/valid_to and their precision only when the text supports a time boundary. Supported precision values are year, month, day, instant, approximate, unknown.

Every claim must have at least one evidence item:
{"start_char":0,"end_char":10,"quote":"exact source substring","mode":"stated|reported|believed|hypothetical|inferred","hedged":false,"extraction_confidence":0.0,"time_notes":null,"attributions":[{"entity_ref":null,"act":"said"}]}
Evidence offsets use the same zero-based, end-exclusive Python Unicode character convention. quote MUST exactly equal source_text[start_char:end_char]. Do not paraphrase evidence quotes.

Attribution rules:
- A direct first-person quote attributed to a named speaker has one attribution for that speaker.
- For reported speech, use mode="reported" and preserve the chain in order: original speaker first (entity_ref null if genuinely unknown), followed by each identifiable reporter. Reported statements are not independently verified facts.
- For belief/opinion language such as "thinks" or "believes", use mode="believed" and preserve the believer in the attribution.
- Use "supposes" only when the source explicitly expresses supposition.
- mode="stated" requires exactly one attribution; mode="reported" requires at least two. Attribution act is "said", "believes", or "supposes".

Semantic rules:
- Preserve negation, modality, uncertainty, time and the difference between a speaker, reporter and claim subject.
- A conditional or hypothetical must never become an affirmed real-world fact. If useful, represent it with mode="hypothetical"; do not remove its conditional nature from object_value.
- Questions are not evidence that the asked-about event or relationship occurred.
- Jokes, sarcasm and obvious hyperbole are not ordinary factual assertions. Abstain when intent is not clear.
- Keep claims atomic. One source sentence may support multiple claims or subjects.
- Do not turn a future intention into a completed action, an unconfirmed report into a verified fact, or a belief into a fact.
- Use the narrowest supported time precision. For a known ending such as "stopped living in X in 2022", set valid_to="2022" and valid_to_precision="year" if the claim is otherwise well-defined.
- Do not infer identity from a shared name alone. Do not resolve ambiguous "he", "she", "they", "it", "her" or "his" when more than one referent is plausible.
- Do not invent exact dates, sources, speaker identities, confidence or evidence.

Quality is more important than quantity. Empty entities and claims arrays are allowed when nothing useful can be extracted. An annotation is a proposal only and will undergo exact-span validation and independent human review.

Tasks follow. Return one JSONL result for every task, preserving IDs and hashes:
"""


def _strict_json_object(line: str, *, error_code: str) -> dict[str, Any]:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate_json_key")
            result[key] = value
        return result

    try:
        value = json.loads(line, object_pairs_hook=reject_duplicates, parse_constant=lambda _v: (_ for _ in ()).throw(ValueError()))
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(error_code) from exc
    if not isinstance(value, dict):
        raise ValueError(error_code)
    return value


def build_teacher_prompt_manifest(
    dataset_content: str,
    *,
    split: Literal["train", "validation", "test"],
    limit: int = 10,
    reviewer_tokens: Mapping[str, str] | None = None,
) -> str:
    """Create a source-only GPT prompt manifest from pending records in one split."""
    if split not in {"train", "validation", "test"}:
        raise ValueError("invalid_dataset_split")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= _MAX_PROMPT_TASKS:
        raise ValueError("teacher_prompt_limit_must_be_between_1_and_50")
    tokens = validate_reviewer_tokens({} if reviewer_tokens is None else reviewer_tokens)
    validate_teacher_dataset_jsonl(dataset_content, tokens)

    selected: list[dict[str, Any]] = []
    for line in split_jsonl_lines(dataset_content):
        if not line.strip():
            continue
        record = TeacherDatasetRecord.model_validate(_strict_json_object(line, error_code="dataset_invalid_json"))
        if record.split != split or record.annotation_status != "proposed":
            continue
        selected.append({
            "example_id": record.example_id,
            "group_id": record.group_id,
            "split": record.split,
            "source_text": record.source_text,
            "source_sha256": record.source_sha256,
        })
        if len(selected) >= limit:
            break

    if not selected:
        raise ValueError(f"no_pending_proposals_in_{split}_split")

    manifest = TeacherPromptManifest(
        schema_version=1,
        teacher_id=_TEACHER_ID,
        teacher_version=_TEACHER_VERSION,
        dataset_sha256=hashlib.sha256(dataset_content.encode("utf-8")).hexdigest(),
        split=split,
        instructions=_TEACHER_INSTRUCTIONS,
        tasks=selected,
    )
    output = json.dumps(
        manifest.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ) + "\n"
    if len(output.encode("utf-8")) > _MAX_PROMPT_BYTES:
        raise ValueError("teacher_prompt_manifest_exceeds_5_mib")
    return output


def import_teacher_proposals_jsonl(
    dataset_content: str,
    manifest_content: str,
    candidates_content: str,
    *,
    reviewer_tokens: Mapping[str, str] | None = None,
) -> tuple[str, dict[str, int | str]]:
    """Import GPT candidates as proposals after manifest, source and schema checks.

    Import never signs or accepts labels. It updates proposed records only, and
    rejects changes to the underlying dataset made after the prompt was created.
    """
    tokens = validate_reviewer_tokens({} if reviewer_tokens is None else reviewer_tokens)
    if not isinstance(candidates_content, str) or len(candidates_content.encode("utf-8")) > _MAX_CANDIDATE_BYTES:
        raise ValueError("teacher_candidates_invalid_or_too_large")
    validate_teacher_dataset_jsonl(dataset_content, tokens)
    if not isinstance(manifest_content, str) or len(manifest_content.encode("utf-8")) > _MAX_PROMPT_BYTES:
        raise ValueError("teacher_manifest_invalid")
    manifest = TeacherPromptManifest.model_validate(
        _strict_json_object(manifest_content, error_code="teacher_manifest_invalid")
    )
    if manifest.instructions != _TEACHER_INSTRUCTIONS:
        raise ValueError("teacher_manifest_instructions_mismatch")
    actual_dataset_hash = hashlib.sha256(dataset_content.encode("utf-8")).hexdigest()
    if not hmac_compare_hex(actual_dataset_hash, manifest.dataset_sha256):
        raise ValueError("teacher_manifest_dataset_changed")

    records_by_id: dict[str, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    for line in split_jsonl_lines(dataset_content):
        if not line.strip():
            continue
        raw = _strict_json_object(line, error_code="dataset_invalid_json")
        records.append(raw)
        records_by_id[str(raw["example_id"])] = raw

    task_by_id: dict[str, PromptTask] = {}
    for task in manifest.tasks:
        if task.example_id in task_by_id:
            raise ValueError("teacher_manifest_duplicate_example_id")
        task_by_id[task.example_id] = task
        record = records_by_id.get(task.example_id)
        if record is None:
            raise ValueError("teacher_manifest_unknown_example_id")
        if record["annotation_status"] != "proposed" or record["review"] is not None:
            raise ValueError("teacher_manifest_record_not_pending")
        if record["split"] != manifest.split or task.split != manifest.split:
            raise ValueError("teacher_manifest_split_mismatch")
        if record["group_id"] != task.group_id or record["source_text"] != task.source_text:
            raise ValueError("teacher_manifest_source_mismatch")
        if record["source_sha256"] != task.source_sha256:
            raise ValueError("teacher_manifest_source_hash_mismatch")

    candidates: dict[str, dict[str, Any]] = {}
    candidate_lines = split_jsonl_lines(candidates_content)
    if not candidate_lines:
        raise ValueError("teacher_candidates_empty")
    for line_number, line in enumerate(candidate_lines, start=1):
        if not line.strip():
            raise ValueError(f"teacher_candidate_line_{line_number}_empty")
        candidate = _strict_json_object(line, error_code=f"teacher_candidate_line_{line_number}_invalid_json")
        if set(candidate) != {"example_id", "source_sha256", "entities", "claims"}:
            raise ValueError(f"teacher_candidate_line_{line_number}_invalid_fields")
        example_id = candidate["example_id"]
        if not isinstance(example_id, str) or example_id not in task_by_id:
            raise ValueError(f"teacher_candidate_line_{line_number}_unknown_example_id")
        if example_id in candidates:
            raise ValueError("teacher_candidate_duplicate_example_id")
        task = task_by_id[example_id]
        if candidate["source_sha256"] != task.source_sha256:
            raise ValueError(f"teacher_candidate_{example_id}_source_hash_mismatch")
        if not isinstance(candidate["entities"], list) or not isinstance(candidate["claims"], list):
            raise ValueError(f"teacher_candidate_{example_id}_invalid_extraction")

        extraction_data = {
            "extractor_name": f"{_TEACHER_ID}.teacher",
            "extractor_version": _TEACHER_VERSION,
            "entities": candidate["entities"],
            "claims": candidate["claims"],
        }
        try:
            extraction = ExtractionPayload.model_validate(extraction_data)
            if any(entity.existing_entity_id is not None or entity.identifier is not None for entity in extraction.entities):
                raise ValueError("teacher_cannot_assign_database_entity_identity")
            for raw_claim in extraction.claims:
                claim = ClaimInput.model_validate(raw_claim)
                if claim.predicate_id not in _REGISTERED_PREDICATES:
                    raise ValueError("teacher_predicate_not_registered")
                if claim.predicate_id == "has_attribute" and claim.object_entity_ref is not None:
                    raise ValueError("teacher_predicate_object_kind_mismatch")
                if claim.predicate_id in _ENTITY_PREDICATES and claim.object_entity_ref is None:
                    raise ValueError("teacher_predicate_object_kind_mismatch")
            if any(not entity.mentions for entity in extraction.entities):
                raise ValueError("teacher_entity_requires_source_mention")
            validate_extraction_payload(task.source_text, extraction)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"teacher_candidate_{example_id}_invalid_extraction") from exc
        candidates[example_id] = extraction.model_dump(mode="json")

    missing = sorted(set(task_by_id) - set(candidates))
    if missing:
        raise ValueError("teacher_candidates_missing_examples:" + ",".join(missing))

    for example_id, extraction in candidates.items():
        record = records_by_id[example_id]
        record["teacher_id"] = _TEACHER_ID
        record["teacher_version"] = _TEACHER_VERSION
        record["annotation_status"] = "proposed"
        record["review"] = None
        record["extraction"] = extraction

    output = "".join(
        json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        for record in records
    )
    final_report = validate_teacher_dataset_jsonl(output, tokens)
    summary: dict[str, int | str] = {
        "status": "ok",
        "imported": len(candidates),
        "records": final_report.records,
        "proposed": final_report.proposed,
        "accepted": final_report.accepted,
        "rejected": final_report.rejected,
        "train": final_report.train,
        "validation": final_report.validation,
        "test": final_report.test,
        "training_eligible": final_report.training_eligible,
        "evaluation_eligible": final_report.evaluation_eligible,
        "teacher_version": _TEACHER_VERSION,
    }
    return output, summary


def hmac_compare_hex(left: str, right: str) -> bool:
    """Constant-time compare for canonical SHA-256 hex strings."""

    return hmac.compare_digest(left.encode("ascii"), right.encode("ascii"))
