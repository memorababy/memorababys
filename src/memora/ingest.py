"""Deterministic text storage for MEMORA's first ingest milestone.

This module stores caller-provided text. It does not attempt to interpret or
extract facts from that text; extraction is a later, separate capability.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from memora.clock import Clock, utc_timestamp
from memora.config import Settings
from memora.ids import new_id

_SOURCE_KIND = re.compile(r"^[a-z0-9_-]{1,64}$")
_ALLOWED_RELIABILITY = {"unknown", "low", "medium", "high"}


class IngestConflict(ValueError):
    """Raised when an idempotency key or source identity conflicts."""


@dataclass(frozen=True, slots=True)
class TextSegment:
    index: int
    start_char: int
    end_char: int
    text: str


@dataclass(frozen=True, slots=True)
class IngestResult:
    episode_id: str
    extraction_run_id: str
    ingested_at: str
    segment_count: int
    created: bool


@dataclass(frozen=True, slots=True)
class EpisodeDetail:
    episode_id: str
    text: str
    ingested_at: str
    occurred_at: str | None
    language: str | None
    segments: tuple[TextSegment, ...]


def split_text(text: str, max_chars: int = 1_200) -> tuple[TextSegment, ...]:
    """Split text into contiguous slices without losing or changing a character."""
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise ValueError("max_chars must be a positive integer")
    if not text:
        return ()

    segments: list[TextSegment] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            lower_bound = start + max(1, max_chars // 2)
            split_at = next(
                (index for index in range(end - 1, lower_bound - 1, -1) if text[index].isspace()),
                None,
            )
            if split_at is not None:
                end = split_at + 1
        if end <= start:
            end = min(start + max_chars, len(text))
        segments.append(TextSegment(
            index=len(segments),
            start_char=start,
            end_char=end,
            text=text[start:end],
        ))
        start = end

    return tuple(segments)


def _require_utf8(value: str, field_name: str) -> None:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"{field_name} must contain valid Unicode text") from None


def _canonical_json(value: Mapping[str, Any]) -> str:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ValueError("metadata must be a JSON object with string keys")
    try:
        encoded = json.dumps(
            dict(value),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        encoded_bytes = encoded.encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise ValueError("metadata must contain valid UTF-8 JSON-compatible values") from None
    if len(encoded_bytes) > 64 * 1024:
        raise ValueError("metadata exceeds the 64 KiB limit")
    return encoded


def _timestamp(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("occurred_at must include a timezone")
    return value.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _existing_result(connection: sqlite3.Connection, row: sqlite3.Row) -> IngestResult:
    run = connection.execute(
        """SELECT id FROM extraction_runs
           WHERE episode_id = ? ORDER BY created_at DESC, id DESC LIMIT 1""",
        (row["episode_id"],),
    ).fetchone()
    segment_count = connection.execute(
        "SELECT COUNT(*) FROM segments WHERE episode_id = ?", (row["episode_id"],)
    ).fetchone()[0]
    if run is None:
        raise RuntimeError("stored episode is missing its extraction run")
    return IngestResult(
        episode_id=str(row["episode_id"]),
        extraction_run_id=str(run["id"]),
        ingested_at=str(row["ingested_at"]),
        segment_count=int(segment_count),
        created=False,
    )


def ingest_text(
    connection: sqlite3.Connection,
    settings: Settings,
    text: str,
    *,
    source_kind: str = "text",
    source_external_ref: str | None = None,
    source_name: str | None = None,
    source_reliability: str = "unknown",
    origin_external_ref: str | None = None,
    caller_id: str = "api_client",
    idempotency_key: str | None = None,
    occurred_at: datetime | None = None,
    language: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    clock: Clock | None = None,
    max_segment_chars: int = 1_200,
) -> IngestResult:
    """Store one synthetic text episode and queue a future extraction run.

    The database connection must be created by memora.storage.db.connect().
    Replaying an identical request with the same idempotency key returns the
    original IDs. Reusing that key for a different payload raises IngestConflict.
    """
    settings.validate()
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must contain at least one non-whitespace character")
    if "\x00" in text:
        raise ValueError("text must not contain a NUL character")
    _require_utf8(text, "text")
    if len(text) > settings.max_text_chars:
        raise ValueError("text exceeds the configured character limit")
    if not isinstance(source_kind, str) or not _SOURCE_KIND.fullmatch(source_kind):
        raise ValueError("source_kind must use lowercase letters, numbers, underscores or hyphens")
    if not isinstance(source_reliability, str) or source_reliability not in _ALLOWED_RELIABILITY:
        raise ValueError("source_reliability is not supported")
    if not isinstance(caller_id, str) or not caller_id.strip() or len(caller_id) > 128:
        raise ValueError("caller_id must contain 1 to 128 characters")
    _require_utf8(caller_id, "caller_id")
    for name, value in (
        ("source_external_ref", source_external_ref),
        ("source_name", source_name),
        ("origin_external_ref", origin_external_ref),
        ("language", language),
    ):
        if value is not None:
            if not isinstance(value, str):
                raise ValueError(f"{name} must be text")
            _require_utf8(value, name)
            if len(value) > 512:
                raise ValueError(f"{name} is too long")
            if name in {"source_external_ref", "source_name", "origin_external_ref"} and not value.strip():
                raise ValueError(f"{name} must not be blank")
    if idempotency_key is not None:
        if not isinstance(idempotency_key, str) or not idempotency_key.strip() or len(idempotency_key) > 256:
            raise ValueError("idempotency_key must contain 1 to 256 non-whitespace characters")
        _require_utf8(idempotency_key, "idempotency_key")
    if isinstance(max_segment_chars, bool) or not isinstance(max_segment_chars, int) or max_segment_chars < 1:
        raise ValueError("max_segment_chars must be a positive integer")

    metadata_json = _canonical_json(metadata if metadata is not None else {})
    occurred_at_value = _timestamp(occurred_at)
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    key_hash = (
        hashlib.sha256(idempotency_key.strip().encode("utf-8")).hexdigest()
        if idempotency_key is not None else None
    )
    segments = split_text(text, max_segment_chars)
    ingested_at = utc_timestamp(clock)

    if connection.in_transaction:
        raise RuntimeError("ingest_text requires a connection with no open transaction")

    connection.execute("BEGIN IMMEDIATE")
    try:
        if key_hash is not None:
            existing = connection.execute(
                """SELECT e.id AS episode_id, e.content_sha256, e.ingested_at,
                          e.occurred_at, e.language, e.metadata_json,
                          s.kind AS source_kind, s.external_ref AS source_external_ref,
                          s.name AS source_name, s.reliability AS source_reliability,
                          o.external_ref AS origin_external_ref
                   FROM episodes e
                   JOIN sources s ON s.id = e.source_id
                   JOIN origins o ON o.id = e.origin_id
                   WHERE e.namespace = ? AND e.idempotency_key_sha256 = ?""",
                (settings.namespace, key_hash),
            ).fetchone()
            if existing is not None:
                expected = (
                    content_hash, occurred_at_value, language, metadata_json,
                    source_kind, source_external_ref, source_name, source_reliability,
                    origin_external_ref,
                )
                actual = (
                    existing["content_sha256"], existing["occurred_at"], existing["language"],
                    existing["metadata_json"], existing["source_kind"],
                    existing["source_external_ref"], existing["source_name"],
                    existing["source_reliability"], existing["origin_external_ref"],
                )
                if actual != expected:
                    raise IngestConflict("idempotency key was already used for a different payload")
                result = _existing_result(connection, existing)
                connection.commit()
                return result

        source_row = None
        if source_external_ref is not None:
            source_row = connection.execute(
                """SELECT id, name, reliability, redaction_id FROM sources
                   WHERE namespace = ? AND kind = ? AND external_ref = ?""",
                (settings.namespace, source_kind, source_external_ref),
            ).fetchone()
        if source_row is not None:
            if source_row["redaction_id"] is not None:
                raise IngestConflict("source has been redacted and cannot be reused")
            if source_row["name"] != source_name or source_row["reliability"] != source_reliability:
                raise IngestConflict("source reference already exists with different metadata")
            source_id = str(source_row["id"])
        else:
            source_id = new_id("src")
            connection.execute(
                """INSERT INTO sources
                   (id, namespace, kind, external_ref, name, reliability, metadata_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, '{}', ?)""",
                (source_id, settings.namespace, source_kind, source_external_ref,
                 source_name, source_reliability, ingested_at),
            )

        origin_row = None
        if origin_external_ref is not None:
            origin_row = connection.execute(
                """SELECT id, redaction_id FROM origins
                   WHERE namespace = ? AND external_ref = ?""",
                (settings.namespace, origin_external_ref),
            ).fetchone()
        if origin_row is not None:
            if origin_row["redaction_id"] is not None:
                raise IngestConflict("origin has been redacted and cannot be reused")
            origin_id = str(origin_row["id"])
        else:
            origin_id = new_id("ori")
            connection.execute(
                """INSERT INTO origins (id, namespace, external_ref, created_at)
                   VALUES (?, ?, ?, ?)""",
                (origin_id, settings.namespace, origin_external_ref, ingested_at),
            )
            connection.execute(
                """INSERT INTO origin_decisions
                   (id, origin_id, independence, decided_by, basis, created_at)
                   VALUES (?, ?, 'unconfirmed', ?, 'caller_assertion', ?)""",
                (new_id("ode"), origin_id, caller_id, ingested_at),
            )

        episode_id = new_id("ep")
        run_id = new_id("run")
        connection.execute(
            """INSERT INTO episodes
               (id, namespace, source_id, origin_id, content, content_sha256,
                language, data_class, occurred_at, ingested_at,
                idempotency_key_sha256, metadata_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, 'synthetic', ?, ?, ?, ?)""",
            (episode_id, settings.namespace, source_id, origin_id, text, content_hash,
             language, occurred_at_value, ingested_at, key_hash, metadata_json),
        )

        connection.execute(
            """INSERT INTO extraction_runs
               (id, episode_id, extractor_name, extractor_version, origin, status, created_at)
               VALUES (?, ?, 'pending', '0', 'client', 'queued', ?)""",
            (run_id, episode_id, ingested_at),
        )

        for segment in segments:
            segment_id = new_id("seg")
            connection.execute(
                """INSERT INTO segments
                   (id, episode_id, idx, start_char, end_char, text)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (segment_id, episode_id, segment.index, segment.start_char,
                 segment.end_char, segment.text),
            )
            connection.execute(
                """INSERT INTO segments_fts (text, segment_id, namespace)
                   VALUES (?, ?, ?)""",
                (segment.text, segment_id, settings.namespace),
            )

        connection.commit()
        return IngestResult(
            episode_id=episode_id,
            extraction_run_id=run_id,
            ingested_at=ingested_at,
            segment_count=len(segments),
            created=True,
        )
    except Exception:
        if connection.in_transaction:
            connection.rollback()
        raise


def fetch_episode(
    connection: sqlite3.Connection,
    settings: Settings,
    episode_id: str,
) -> EpisodeDetail | None:
    """Fetch one episode and its exact stored segments inside the caller's namespace."""
    row = connection.execute(
        """SELECT id, content, ingested_at, occurred_at, language
           FROM episodes WHERE namespace = ? AND id = ? AND redaction_id IS NULL""",
        (settings.namespace, episode_id),
    ).fetchone()
    if row is None or row["content"] is None:
        return None
    segment_rows = connection.execute(
        """SELECT idx, start_char, end_char, text FROM segments
           WHERE episode_id = ? ORDER BY idx""",
        (episode_id,),
    ).fetchall()
    return EpisodeDetail(
        episode_id=str(row["id"]),
        text=str(row["content"]),
        ingested_at=str(row["ingested_at"]),
        occurred_at=str(row["occurred_at"]) if row["occurred_at"] is not None else None,
        language=str(row["language"]) if row["language"] is not None else None,
        segments=tuple(
            TextSegment(int(item["idx"]), int(item["start_char"]),
                        int(item["end_char"]), str(item["text"]))
            for item in segment_rows
        ),
    )
