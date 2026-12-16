"""Validated, provenance-preserving storage for caller-supplied claim extractions.

The caller (for example, an external model) proposes entities and claims.
MEMORA validates references and exact evidence spans; it does not infer them.
"""
from __future__ import annotations

import calendar
import hashlib
import json
import re
import sqlite3
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from memora.associations import associate_claims_for_run
from memora.clock import Clock, utc_timestamp
from memora.config import Settings
from memora.ids import new_id

_REF_PATTERN = r"^[A-Za-z0-9_.:-]{1,64}$"
_TYPE_PATTERN = r"^[a-z][a-z0-9_.:-]{0,63}$"
_PRECISIONS = {"year", "month", "day", "instant", "approximate", "unknown"}


class InputModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class IdentifierInput(InputModel):
    scheme: str = Field(min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_.:-]*$")
    value: str = Field(min_length=1, max_length=512)

    @model_validator(mode="after")
    def non_blank_value(self) -> IdentifierInput:
        if not self.value.strip():
            raise ValueError("identifier value must not be whitespace")
        return self


class MentionInput(InputModel):
    start_char: int = Field(ge=0, strict=True)
    end_char: int = Field(gt=0, strict=True)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("confidence", mode="before")
    @classmethod
    def reject_boolean_confidence(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("confidence must be numeric, not boolean")
        return value


class EntityInput(InputModel):
    ref: str = Field(pattern=_REF_PATTERN)
    entity_type: str = Field(pattern=_TYPE_PATTERN)
    name: str = Field(min_length=1, max_length=256)
    existing_entity_id: str | None = Field(default=None, min_length=1, max_length=128)
    identifier: IdentifierInput | None = None
    mentions: list[MentionInput] = Field(default_factory=list, max_length=16)

    @model_validator(mode="after")
    def one_identity_route(self) -> EntityInput:
        if self.existing_entity_id is not None and self.identifier is not None:
            raise ValueError("provide existing_entity_id or identifier, not both")
        if not self.name.strip():
            raise ValueError("entity name must not be whitespace")
        return self


class AttributionInput(InputModel):
    entity_ref: str | None = Field(default=None, pattern=_REF_PATTERN)
    act: Literal["said", "believes", "supposes"]


class EvidenceInput(InputModel):
    start_char: int = Field(ge=0, strict=True)
    end_char: int = Field(gt=0, strict=True)
    quote: str = Field(min_length=1, max_length=4_096)
    mode: Literal["stated", "reported", "believed", "hypothetical", "inferred"]
    hedged: bool = Field(default=False, strict=True)
    extraction_confidence: float = Field(ge=0.0, le=1.0)
    time_notes: dict[str, Any] | None = None
    attributions: list[AttributionInput] = Field(min_length=1, max_length=4)

    @field_validator("extraction_confidence", mode="before")
    @classmethod
    def reject_boolean_extraction_confidence(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("extraction_confidence must be numeric, not boolean")
        return value

    @model_validator(mode="after")
    def valid_attribution_chain(self) -> EvidenceInput:
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be greater than start_char")
        if self.mode == "stated" and len(self.attributions) != 1:
            raise ValueError("stated evidence requires exactly one attribution")
        if self.mode == "reported" and len(self.attributions) < 2:
            raise ValueError("reported evidence requires at least two attributions")
        if self.time_notes is not None:
            encoded_notes = json.dumps(
                self.time_notes, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
            )
            if len(encoded_notes.encode("utf-8")) > 4_096:
                raise ValueError("time_notes exceeds the size limit")
        return self


class ClaimInput(InputModel):
    subject_ref: str = Field(pattern=_REF_PATTERN)
    predicate_id: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9_]+$")
    object_entity_ref: str | None = Field(default=None, pattern=_REF_PATTERN)
    object_value: Any = None
    polarity: Literal["affirmed", "negated"] = "affirmed"
    valid_from: str | None = Field(default=None, max_length=64)
    valid_from_precision: str | None = None
    valid_to: str | None = Field(default=None, max_length=64)
    valid_to_precision: str | None = None
    evidence: list[EvidenceInput] = Field(min_length=1, max_length=4)

    @model_validator(mode="after")
    def exactly_one_object(self) -> ClaimInput:
        has_entity = self.object_entity_ref is not None
        has_literal = "object_value" in self.model_fields_set and self.object_value is not None
        if has_entity == has_literal:
            raise ValueError("provide exactly one non-null object_entity_ref or object_value")
        for value in (self.valid_from_precision, self.valid_to_precision):
            if value is not None and value not in _PRECISIONS:
                raise ValueError("unsupported time precision")
        if has_literal:
            encoded_value = json.dumps(
                self.object_value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
            )
            if len(encoded_value.encode("utf-8")) > 4_096:
                raise ValueError("literal object exceeds the size limit")
        return self


class ExtractionPayload(InputModel):
    extractor_name: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.:/-]+$")
    extractor_version: str = Field(min_length=1, max_length=64)
    entities: list[EntityInput] = Field(default_factory=list, max_length=256)
    # Keep individual claim objects unparsed here so one malformed claim can be rejected
    # independently without discarding valid claims in the same extraction result.
    claims: list[dict[str, Any]] = Field(default_factory=list, max_length=256)

    @model_validator(mode="after")
    def unique_entity_refs(self) -> ExtractionPayload:
        refs = [entity.ref for entity in self.entities]
        if len(refs) != len(set(refs)):
            raise ValueError("entity refs must be unique within one extraction")
        encoded_payload = json.dumps(
            self.model_dump(mode="json"),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        if len(encoded_payload.encode("utf-8")) > 4 * 1024 * 1024:
            raise ValueError("extraction payload exceeds the 4 MiB limit")
        if not self.extractor_name.strip() or not self.extractor_version.strip():
            raise ValueError("extractor name and version must not be whitespace")
        return self


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    extraction_run_id: str
    created: bool
    stats: dict[str, Any]


class ClaimRejected(ValueError):
    """A single claim was invalid; other claims in the payload may still commit."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("payload contains a non-JSON value") from exc


def _normal_name(value: str) -> str:
    return unicodedata.normalize("NFKC", value).strip().casefold()


def _validate_time_value(value: str | None) -> None:
    if value is None:
        return
    if re.fullmatch(r"\d{4}", value):
        return
    if re.fullmatch(r"\d{4}-\d{2}", value):
        month = int(value[5:7])
        if not 1 <= month <= 12:
            raise ValueError("validity dates must be ISO-8601 values")
        return
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        try:
            datetime.strptime(value, "%Y-%m-%d")
        except ValueError as exc:
            raise ValueError("validity dates must be ISO-8601 values") from exc
        return
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("validity times must be ISO-8601 values") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("validity datetimes must include a timezone")


def _validity_interval(
    value: str | None,
    precision: str | None,
) -> tuple[datetime, datetime] | None:
    """Return conservative UTC bounds for exact temporal precision values."""
    _validate_time_value(value)
    if value is None or precision in {"approximate", "unknown"}:
        return None

    inferred_precision: str
    if re.fullmatch(r"\d{4}", value):
        year = int(value)
        start = datetime(year, 1, 1, tzinfo=UTC)
        end = datetime(year, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)
        inferred_precision = "year"
    elif re.fullmatch(r"\d{4}-\d{2}", value):
        year, month = (int(part) for part in value.split("-"))
        last_day = calendar.monthrange(year, month)[1]
        start = datetime(year, month, 1, tzinfo=UTC)
        end = datetime(year, month, last_day, 23, 59, 59, 999999, tzinfo=UTC)
        inferred_precision = "month"
    elif re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        date_value = datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=UTC)
        start = date_value
        end = date_value.replace(hour=23, minute=59, second=59, microsecond=999999)
        inferred_precision = "day"
    else:
        instant = datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)
        start = instant
        end = instant
        inferred_precision = "instant"

    if precision is not None and precision != inferred_precision:
        raise ValueError("validity precision does not match its ISO-8601 value")
    return start, end


def _as_payload(value: ExtractionPayload | Mapping[str, Any]) -> ExtractionPayload:
    return value if isinstance(value, ExtractionPayload) else ExtractionPayload.model_validate(value)


def _resolve_entities(
    connection: sqlite3.Connection,
    settings: Settings,
    episode_id: str,
    run_id: str,
    text: str,
    payload: ExtractionPayload,
    recorded_at: str,
) -> tuple[dict[str, str], dict[str, str], int, int, list[dict[str, Any]]]:
    entity_ids: dict[str, str] = {}
    entity_names: dict[str, str] = {}
    created_count = 0
    mention_count = 0
    rejected_mentions: list[dict[str, Any]] = []

    for entity in payload.entities:
        method: str
        entity_id: str | None = None

        if entity.existing_entity_id is not None:
            row = connection.execute(
                "SELECT id, type FROM entities WHERE id = ? AND namespace = ?",
                (entity.existing_entity_id, settings.namespace),
            ).fetchone()
            if row is None:
                raise ValueError("existing_entity_not_found")
            if row["type"] != entity.entity_type:
                raise ValueError("existing_entity_type_mismatch")
            entity_id = str(row["id"])
            method = "caller_entity_id"
        elif entity.identifier is not None:
            matches = connection.execute(
                """SELECT DISTINCT e.id, e.type FROM entity_identifiers i
                   JOIN entities e ON e.id = i.entity_id
                   WHERE i.namespace = ? AND i.scheme = ? AND i.value = ?""",
                (settings.namespace, entity.identifier.scheme, entity.identifier.value),
            ).fetchall()
            if len(matches) > 1:
                raise ValueError("ambiguous_entity_identifier")
            if matches:
                if matches[0]["type"] != entity.entity_type:
                    raise ValueError("identifier_entity_type_mismatch")
                entity_id = str(matches[0]["id"])
                method = "caller_identifier"
            else:
                method = "new_entity"
        else:
            method = "new_entity"

        if entity_id is None:
            entity_id = new_id("ent")
            connection.execute(
                """INSERT INTO entities (id, namespace, type, created_run_id, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (entity_id, settings.namespace, entity.entity_type, run_id, recorded_at),
            )
            created_count += 1

        entity_ids[entity.ref] = entity_id
        entity_names[entity.ref] = entity.name.strip()
        connection.execute(
            """INSERT OR IGNORE INTO entity_names
               (id, entity_id, episode_id, name, name_norm)
               VALUES (?, ?, ?, ?, ?)""",
            (new_id("nam"), entity_id, episode_id, entity.name.strip(), _normal_name(entity.name)),
        )

        if entity.identifier is not None:
            owner_rows = connection.execute(
                """SELECT DISTINCT entity_id FROM entity_identifiers
                   WHERE namespace = ? AND scheme = ? AND value = ?""",
                (settings.namespace, entity.identifier.scheme, entity.identifier.value),
            ).fetchall()
            if any(str(row["entity_id"]) != entity_id for row in owner_rows):
                raise ValueError("entity_identifier_conflict")
            already_for_episode = connection.execute(
                """SELECT 1 FROM entity_identifiers
                   WHERE namespace = ? AND scheme = ? AND value = ? AND entity_id = ? AND episode_id = ?""",
                (settings.namespace, entity.identifier.scheme, entity.identifier.value, entity_id, episode_id),
            ).fetchone()
            if already_for_episode is None:
                connection.execute(
                    """INSERT INTO entity_identifiers
                       (id, namespace, scheme, value, entity_id, episode_id)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (new_id("eid"), settings.namespace, entity.identifier.scheme,
                     entity.identifier.value, entity_id, episode_id),
                )

        for mention_index, mention in enumerate(entity.mentions):
            if mention.end_char <= mention.start_char or mention.end_char > len(text):
                rejected_mentions.append({"entity_ref": entity.ref, "index": mention_index, "code": "mention_span_out_of_bounds"})
                continue
            surface = text[mention.start_char:mention.end_char]
            if not surface or not surface.strip():
                rejected_mentions.append({"entity_ref": entity.ref, "index": mention_index, "code": "empty_mention_span"})
                continue
            connection.execute(
                """INSERT INTO mentions
                   (id, episode_id, run_id, start_char, end_char, surface, entity_id,
                    resolution_method, extraction_confidence)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (new_id("men"), episode_id, run_id, mention.start_char, mention.end_char,
                 surface, entity_id, method, mention.confidence),
            )
            mention_count += 1

    return entity_ids, entity_names, created_count, mention_count, rejected_mentions


def _render_claim(
    subject_name: str,
    predicate_label: str,
    object_display: str,
    polarity: str,
) -> str:
    negation = " not" if polarity == "negated" else ""
    return f"{subject_name}{negation} {predicate_label} {object_display}"


def _store_one_claim(
    connection: sqlite3.Connection,
    settings: Settings,
    episode_id: str,
    run_id: str,
    origin_id: str,
    source_reliability: str,
    text: str,
    claim: ClaimInput,
    entity_ids: dict[str, str],
    entity_names: dict[str, str],
    recorded_at: str,
) -> tuple[bool, int]:
    subject_id = entity_ids.get(claim.subject_ref)
    if subject_id is None:
        raise ClaimRejected("unknown_subject_ref")

    predicate = connection.execute(
        "SELECT id, label, object_kind, registered FROM predicates WHERE id = ?",
        (claim.predicate_id,),
    ).fetchone()
    if predicate is None or int(predicate["registered"]) != 1:
        raise ClaimRejected("unknown_predicate")

    object_entity_id: str | None = None
    object_literal_json: str | None = None
    if claim.object_entity_ref is not None:
        if predicate["object_kind"] != "entity":
            raise ClaimRejected("predicate_requires_literal")
        object_entity_id = entity_ids.get(claim.object_entity_ref)
        if object_entity_id is None:
            raise ClaimRejected("unknown_object_ref")
        object_display = entity_names[claim.object_entity_ref]
    else:
        if predicate["object_kind"] != "literal":
            raise ClaimRejected("predicate_requires_entity")
        try:
            object_literal_json = _canonical_json(claim.object_value)
        except ValueError as exc:
            raise ClaimRejected("invalid_literal_value") from exc
        object_display = (
            claim.object_value if isinstance(claim.object_value, str)
            else object_literal_json
        )

    try:
        valid_from_bounds = _validity_interval(claim.valid_from, claim.valid_from_precision)
        valid_to_bounds = _validity_interval(claim.valid_to, claim.valid_to_precision)
        if (
            valid_from_bounds is not None
            and valid_to_bounds is not None
            and valid_from_bounds[0] > valid_to_bounds[1]
        ):
            raise ValueError("valid_from is later than valid_to")
    except ValueError as exc:
        raise ClaimRejected("invalid_validity_time") from exc

    claim_identity = {
        "subject_id": subject_id,
        "predicate_id": claim.predicate_id,
        "object_entity_id": object_entity_id,
        "object_literal_json": object_literal_json,
        "polarity": claim.polarity,
        "valid_from": claim.valid_from,
        "valid_from_precision": claim.valid_from_precision,
        "valid_to": claim.valid_to,
        "valid_to_precision": claim.valid_to_precision,
    }
    claim_key = hashlib.sha256(_canonical_json(claim_identity).encode("utf-8")).hexdigest()
    existing = connection.execute(
        """SELECT id, subject_id, predicate_id, object_entity_id, object_literal_json,
                  polarity, valid_from, valid_from_precision, valid_to, valid_to_precision
           FROM claims WHERE namespace = ? AND claim_key = ?""",
        (settings.namespace, claim_key),
    ).fetchone()
    created = existing is None
    if created:
        claim_id = new_id("clm")
        connection.execute(
            """INSERT INTO claims
               (id, namespace, subject_id, predicate_id, object_entity_id, object_literal_json,
                polarity, valid_from, valid_from_precision, valid_to, valid_to_precision,
                claim_key, created_run_id, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (claim_id, settings.namespace, subject_id, claim.predicate_id,
             object_entity_id, object_literal_json, claim.polarity,
             claim.valid_from, claim.valid_from_precision, claim.valid_to,
             claim.valid_to_precision, claim_key, run_id, recorded_at),
        )
        rendering = _render_claim(
            entity_names[claim.subject_ref], str(predicate["label"]), str(object_display), claim.polarity
        )
        connection.execute(
            "INSERT INTO claims_fts (rendering, claim_id, namespace) VALUES (?, ?, ?)",
            (rendering, claim_id, settings.namespace),
        )
    else:
        claim_id = str(existing["id"])
        actual = tuple(existing[key] for key in (
            "subject_id", "predicate_id", "object_entity_id", "object_literal_json",
            "polarity", "valid_from", "valid_from_precision", "valid_to", "valid_to_precision",
        ))
        expected = (
            subject_id, claim.predicate_id, object_entity_id, object_literal_json,
            claim.polarity, claim.valid_from, claim.valid_from_precision,
            claim.valid_to, claim.valid_to_precision,
        )
        if actual != expected:
            raise RuntimeError("claim identity hash collision")

    evidence_count = 0
    for evidence in claim.evidence:
        if evidence.end_char <= evidence.start_char or evidence.end_char > len(text):
            raise ClaimRejected("evidence_span_out_of_bounds")
        if text[evidence.start_char:evidence.end_char] != evidence.quote:
            raise ClaimRejected("evidence_quote_mismatch")
        if evidence.mode == "stated" and len(evidence.attributions) != 1:
            raise ClaimRejected("stated_evidence_requires_one_attribution")
        if evidence.mode == "reported" and len(evidence.attributions) < 2:
            raise ClaimRejected("reported_evidence_requires_attribution_chain")

        evidence_id = new_id("evd")
        time_notes_json = _canonical_json(evidence.time_notes) if evidence.time_notes is not None else None
        connection.execute(
            """INSERT INTO claim_evidence
               (id, claim_id, episode_id, run_id, origin_id, start_char, end_char, quote,
                mode, hedged, source_reliability, extraction_confidence, time_notes_json, recorded_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (evidence_id, claim_id, episode_id, run_id, origin_id,
             evidence.start_char, evidence.end_char, evidence.quote, evidence.mode,
             int(evidence.hedged), source_reliability, evidence.extraction_confidence,
             time_notes_json, recorded_at),
        )
        for position, attribution in enumerate(evidence.attributions):
            attribution_entity_id = None
            if attribution.entity_ref is not None:
                attribution_entity_id = entity_ids.get(attribution.entity_ref)
                if attribution_entity_id is None:
                    raise ClaimRejected("unknown_attribution_ref")
            connection.execute(
                """INSERT INTO evidence_attributions (evidence_id, position, entity_id, act)
                   VALUES (?, ?, ?, ?)""",
                (evidence_id, position, attribution_entity_id, attribution.act),
            )
        evidence_count += 1

    return created, evidence_count


def store_extraction(
    connection: sqlite3.Connection,
    settings: Settings,
    episode_id: str,
    payload: ExtractionPayload | Mapping[str, Any],
    *,
    clock: Clock | None = None,
) -> ExtractionResult:
    """Validate and append claims/evidence produced by a caller-supplied extractor.

    The text episode remains immutable. A malformed claim is rejected in its own
    savepoint; valid claims in the same extraction can still be committed.
    """
    settings.validate()
    extraction = _as_payload(payload)
    payload_json = _canonical_json(extraction.model_dump(mode="json"))
    payload_hash = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
    recorded_at = utc_timestamp(clock)

    if connection.in_transaction:
        raise RuntimeError("store_extraction requires a connection with no open transaction")

    connection.execute("BEGIN IMMEDIATE")
    try:
        episode = connection.execute(
            """SELECT e.id, e.content, e.origin_id, s.reliability
               FROM episodes e JOIN sources s ON s.id = e.source_id
               WHERE e.id = ? AND e.namespace = ? AND e.redaction_id IS NULL""",
            (episode_id, settings.namespace),
        ).fetchone()
        if episode is None or episode["content"] is None:
            raise ValueError("episode_not_found")
        text = str(episode["content"])

        replay = connection.execute(
            """SELECT id, stats_json FROM extraction_runs
               WHERE episode_id = ? AND extractor_name = ? AND extractor_version = ?
                 AND payload_sha256 = ?""",
            (episode_id, extraction.extractor_name, extraction.extractor_version, payload_hash),
        ).fetchone()
        if replay is not None:
            stats = json.loads(str(replay["stats_json"]))
            connection.commit()
            return ExtractionResult(str(replay["id"]), False, stats)

        run_id = new_id("run")
        connection.execute(
            """INSERT INTO extraction_runs
               (id, episode_id, extractor_name, extractor_version, origin, status,
                created_at, finished_at, stats_json, payload_sha256)
               VALUES (?, ?, ?, ?, 'client', 'queued', ?, NULL, '{}', ?)""",
            (run_id, episode_id, extraction.extractor_name, extraction.extractor_version,
             recorded_at, payload_hash),
        )

        entity_ids, entity_names, created_entities, created_mentions, rejected_mentions = _resolve_entities(
            connection, settings, episode_id, run_id, text, extraction, recorded_at
        )

        created_claims = 0
        created_evidence = 0
        rejected_claims: list[dict[str, Any]] = []
        for index, raw_claim in enumerate(extraction.claims):
            savepoint = f"claim_{index}"
            connection.execute(f"SAVEPOINT {savepoint}")
            try:
                claim = ClaimInput.model_validate(raw_claim)
                created, evidence_count = _store_one_claim(
                    connection, settings, episode_id, run_id, str(episode["origin_id"]),
                    str(episode["reliability"]), text, claim, entity_ids, entity_names, recorded_at,
                )
                created_claims += int(created)
                created_evidence += evidence_count
                connection.execute(f"RELEASE SAVEPOINT {savepoint}")
            except ValidationError:
                connection.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                connection.execute(f"RELEASE SAVEPOINT {savepoint}")
                rejected_claims.append({"index": index, "code": "invalid_claim_schema"})
            except ClaimRejected as exc:
                connection.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                connection.execute(f"RELEASE SAVEPOINT {savepoint}")
                rejected_claims.append({"index": index, "code": exc.code})

        pending_rows = connection.execute(
            """SELECT id FROM extraction_runs
               WHERE episode_id = ? AND extractor_name = 'pending' AND status = 'queued'""",
            (episode_id,),
        ).fetchall()
        for row in pending_rows:
            connection.execute(
                """UPDATE extraction_runs
                   SET status = 'skipped', finished_at = ?, stats_json = ?,
                       error_code = 'client_extractor_used'
                   WHERE id = ?""",
                (recorded_at, _canonical_json({"reason": "client_extractor_used"}), row["id"]),
            )

        # The graph edges are deterministic contextual associations, never identity merges.
        associate_claims_for_run(connection, settings, run_id, recorded_at)

        stats = {
            "entities_created": created_entities,
            "mentions_created": created_mentions,
            "mentions_rejected": rejected_mentions,
            "claims_created": created_claims,
            "evidence_created": created_evidence,
            "claims_rejected": rejected_claims,
        }
        connection.execute(
            """UPDATE extraction_runs
               SET status = 'completed', finished_at = ?, stats_json = ?
               WHERE id = ?""",
            (recorded_at, _canonical_json(stats), run_id),
        )
        connection.commit()
        return ExtractionResult(run_id, True, stats)
    except Exception:
        if connection.in_transaction:
            connection.rollback()
        raise
