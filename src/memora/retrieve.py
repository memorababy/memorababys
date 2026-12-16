"""Deterministic lexical and graph-assisted retrieval for MEMORA.

Search scores are retrieval scores, not factual confidence or memory strength.
Graph traversal follows only explicit identity/claim links and is strictly bounded.
"""
from __future__ import annotations

import json
import re
import sqlite3
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from memora.config import Settings
from memora.semantic import semantic_candidates

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_RRF_K = 60
_MAX_QUERY_CHARS = 100_000
_MAX_QUERY_TERMS = 64
_MAX_TERM_CHARS = 64
_MAX_EXPANDED_ENTITIES = 100
_MAX_EXPANDED_CLAIMS = 200
_MAX_CLAIMS_PER_ENTITY = 40
_MAX_LINKS_PER_CLAIM = 40
_MAX_EVIDENCE_PER_CLAIM = 5
_MAX_SEGMENTS_PER_EPISODE = 3
_MAX_EXCERPT_CHARS = 3_000
_MAX_DIRECT_CANDIDATES = 200


@dataclass(frozen=True, slots=True)
class SegmentMatch:
    index: int
    start_char: int
    end_char: int
    text: str


@dataclass(frozen=True, slots=True)
class AttributionMatch:
    position: int
    entity_id: str | None
    entity_name: str | None
    act: str


@dataclass(frozen=True, slots=True)
class EvidenceMatch:
    evidence_id: str
    episode_id: str
    occurred_at: str | None
    recorded_at: str
    quote: str
    start_char: int
    end_char: int
    mode: str
    hedged: bool
    source_reliability: str
    extraction_confidence: float
    time_notes: dict[str, Any] | None
    source_id: str
    source_kind: str
    source_name: str | None
    origin_id: str
    origin_independence: str | None
    origin_independence_decided_by: str | None
    origin_independence_basis: str | None
    attributions: tuple[AttributionMatch, ...]


@dataclass(frozen=True, slots=True)
class ClaimMatch:
    claim_id: str
    retrieval_score: float
    rank_sources: tuple[str, ...]
    graph_hops: int
    subject_id: str
    subject_name: str | None
    predicate_id: str
    predicate_label: str
    object_entity_id: str | None
    object_entity_name: str | None
    object_value: Any
    polarity: str
    valid_from: str | None
    valid_from_precision: str | None
    valid_to: str | None
    valid_to_precision: str | None
    evidence: tuple[EvidenceMatch, ...]
    evidence_truncated: bool


@dataclass(frozen=True, slots=True)
class EpisodeMatch:
    episode_id: str
    retrieval_score: float
    rank_sources: tuple[str, ...]
    graph_hops: int
    occurred_at: str | None
    ingested_at: str
    language: str | None
    text_excerpt: str
    excerpt_kind: str
    matched_segments: tuple[SegmentMatch, ...]


@dataclass(frozen=True, slots=True)
class EntityMatch:
    entity_id: str
    name: str | None
    entity_type: str
    retrieval_score: float
    rank_sources: tuple[str, ...]
    graph_hops: int


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    query: str
    query_tokens: tuple[str, ...]
    max_hops: int
    episodes: tuple[EpisodeMatch, ...]
    claims: tuple[ClaimMatch, ...]
    entities: tuple[EntityMatch, ...]
    expansion_truncated: bool


def _fts_expression(query: str) -> tuple[str, tuple[str, ...]]:
    if not isinstance(query, str) or len(query) > _MAX_QUERY_CHARS:
        raise ValueError(f"query must be a string of at most {_MAX_QUERY_CHARS} characters")
    tokens: list[str] = []
    seen: set[str] = set()
    for raw in _TOKEN_RE.findall(query):
        token = raw.casefold()
        if not token or len(token) > _MAX_TERM_CHARS or token in seen:
            continue
        seen.add(token)
        tokens.append(token)
        if len(tokens) >= _MAX_QUERY_TERMS:
            break
    # Empty lexical queries are allowed when a semantic vector channel is supplied.
    expression = " OR ".join(f'"{token}"' for token in tokens)
    return expression, tuple(tokens)


def _utc_bound(value: datetime | None, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, datetime):
        raise ValueError(f"{field_name} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must include a timezone")
    return value.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _rrf(rank: int) -> float:
    return 1.0 / (_RRF_K + rank)


def _add_candidate(
    scores: dict[str, float],
    channels: dict[str, dict[str, float]],
    hops: dict[str, int],
    item_id: str,
    score: float,
    channel: str,
    graph_hops: int,
) -> None:
    channel_scores = channels.setdefault(item_id, {})
    previous_score = channel_scores.get(channel)
    if previous_score is None:
        channel_scores[channel] = score
        scores[item_id] = scores.get(item_id, 0.0) + score
    elif score > previous_score:
        channel_scores[channel] = score
        scores[item_id] += score - previous_score
    previous_hops = hops.get(item_id)
    hops[item_id] = graph_hops if previous_hops is None else min(previous_hops, graph_hops)


def _placeholders(values: Iterable[str]) -> tuple[str, tuple[str, ...]]:
    items = tuple(dict.fromkeys(values))
    return ",".join("?" for _ in items), items


def _time_bounds(
    occurred_after: datetime | None,
    occurred_before: datetime | None,
) -> tuple[str | None, str | None]:
    after = _utc_bound(occurred_after, "occurred_after")
    before = _utc_bound(occurred_before, "occurred_before")
    if after is not None and before is not None and after > before:
        raise ValueError("occurred_after must not be later than occurred_before")
    return after, before


def _episode_time_clause(after: str | None, before: str | None, alias: str = "ep") -> tuple[str, tuple[str, ...]]:
    clauses: list[str] = []
    parameters: list[str] = []
    if after is not None:
        clauses.append(f"{alias}.occurred_at >= ?")
        parameters.append(after)
    if before is not None:
        clauses.append(f"{alias}.occurred_at <= ?")
        parameters.append(before)
    return (" AND " + " AND ".join(clauses) if clauses else ""), tuple(parameters)


def _latest_entity_name(connection: sqlite3.Connection, entity_id: str, namespace: str) -> str | None:
    row = connection.execute(
        """SELECT n.name
           FROM entity_names n
           JOIN episodes ep ON ep.id = n.episode_id
           WHERE n.entity_id = ? AND ep.namespace = ? AND ep.redaction_id IS NULL
           ORDER BY ep.ingested_at DESC, n.id DESC
           LIMIT 1""",
        (entity_id, namespace),
    ).fetchone()
    return str(row["name"]) if row is not None else None


def _claim_endpoints(
    connection: sqlite3.Connection,
    settings: Settings,
    claim_ids: Iterable[str],
) -> dict[str, tuple[str, ...]]:
    placeholders, ids = _placeholders(claim_ids)
    if not ids:
        return {}
    rows = connection.execute(
        f"""SELECT id, subject_id, object_entity_id
            FROM claims
            WHERE namespace = ? AND id IN ({placeholders})""",
        (settings.namespace, *ids),
    ).fetchall()
    result: dict[str, tuple[str, ...]] = {}
    for row in rows:
        endpoints = [str(row["subject_id"])]
        if row["object_entity_id"] is not None:
            endpoints.append(str(row["object_entity_id"]))
        result[str(row["id"])] = tuple(dict.fromkeys(endpoints))
    return result


def _expand_same_as(
    connection: sqlite3.Connection,
    settings: Settings,
    entity_id: str,
) -> tuple[tuple[str, ...], bool]:
    rows = connection.execute(
        """SELECT CASE WHEN link.entity_a = ? THEN link.entity_b ELSE link.entity_a END AS other_id
           FROM entity_links link
           JOIN entities left_entity ON left_entity.id = link.entity_a
           JOIN entities right_entity ON right_entity.id = link.entity_b
           WHERE link.kind = 'same_as'
             AND (link.entity_a = ? OR link.entity_b = ?)
             AND left_entity.namespace = ? AND right_entity.namespace = ?
           ORDER BY link.created_at DESC, link.id DESC
           LIMIT ?""",
        (entity_id, entity_id, entity_id, settings.namespace, settings.namespace, _MAX_EXPANDED_ENTITIES + 1),
    ).fetchall()
    return (
        tuple(str(row["other_id"]) for row in rows[:_MAX_EXPANDED_ENTITIES]),
        len(rows) > _MAX_EXPANDED_ENTITIES,
    )


def _expand_entity_claims(
    connection: sqlite3.Connection,
    settings: Settings,
    entity_id: str,
) -> tuple[tuple[str, ...], bool]:
    rows = connection.execute(
        """SELECT id
           FROM claims
           WHERE namespace = ? AND (subject_id = ? OR object_entity_id = ?)
           ORDER BY created_at DESC, id DESC
           LIMIT ?""",
        (settings.namespace, entity_id, entity_id, _MAX_CLAIMS_PER_ENTITY + 1),
    ).fetchall()
    return (
        tuple(str(row["id"]) for row in rows[:_MAX_CLAIMS_PER_ENTITY]),
        len(rows) > _MAX_CLAIMS_PER_ENTITY,
    )


def _expand_claim_links(
    connection: sqlite3.Connection,
    settings: Settings,
    claim_id: str,
) -> tuple[tuple[str, ...], bool]:
    rows = connection.execute(
        """SELECT other_id FROM (
               SELECT CASE WHEN link.from_claim_id = ? THEN link.to_claim_id ELSE link.from_claim_id END AS other_id,
                      link.created_at AS created_at, link.id AS id
               FROM claim_links link
               JOIN claims from_claim ON from_claim.id = link.from_claim_id
               JOIN claims to_claim ON to_claim.id = link.to_claim_id
               WHERE (link.from_claim_id = ? OR link.to_claim_id = ?)
                 AND from_claim.namespace = ? AND to_claim.namespace = ?
               UNION ALL
               SELECT CASE WHEN association.claim_a = ? THEN association.claim_b ELSE association.claim_a END AS other_id,
                      association.created_at AS created_at, association.id AS id
               FROM memory_associations association
               WHERE (association.claim_a = ? OR association.claim_b = ?)
                 AND association.namespace = ?
           )
           ORDER BY created_at DESC, id DESC
           LIMIT ?""",
        (
            claim_id, claim_id, claim_id, settings.namespace, settings.namespace,
            claim_id, claim_id, claim_id, settings.namespace, _MAX_LINKS_PER_CLAIM + 1,
        ),
    ).fetchall()
    return (
        tuple(str(row["other_id"]) for row in rows[:_MAX_LINKS_PER_CLAIM]),
        len(rows) > _MAX_LINKS_PER_CLAIM,
    )


def _load_entity_matches(
    connection: sqlite3.Connection,
    settings: Settings,
    scores: dict[str, float],
    channels: dict[str, dict[str, float]],
    hops: dict[str, int],
    limit: int,
) -> tuple[EntityMatch, ...]:
    entity_ids = sorted(scores, key=lambda item: (-scores[item], item))[:limit]
    placeholders, ids = _placeholders(entity_ids)
    if not ids:
        return ()
    rows = connection.execute(
        f"""SELECT id, type
            FROM entities
            WHERE namespace = ? AND id IN ({placeholders})""",
        (settings.namespace, *ids),
    ).fetchall()
    found = {
        str(row["id"]): (str(row["type"]), _latest_entity_name(connection, str(row["id"]), settings.namespace))
        for row in rows
    }
    results = [
        EntityMatch(
            entity_id=entity_id,
            name=found[entity_id][1],
            entity_type=found[entity_id][0],
            retrieval_score=scores[entity_id],
            rank_sources=tuple(sorted(channels.get(entity_id, {}))),
            graph_hops=hops.get(entity_id, 0),
        )
        for entity_id in entity_ids
        if entity_id in found
    ]
    return tuple(results)


def _load_claim_matches(
    connection: sqlite3.Connection,
    settings: Settings,
    claim_scores: dict[str, float],
    claim_channels: dict[str, dict[str, float]],
    claim_hops: dict[str, int],
    limit: int,
    after: str | None,
    before: str | None,
) -> tuple[tuple[ClaimMatch, ...], dict[str, tuple[str, ...]], dict[str, float]]:
    ordered_ids = sorted(claim_scores, key=lambda item: (-claim_scores[item], item))[:limit]
    placeholders, ids = _placeholders(ordered_ids)
    if not ids:
        return (), {}, {}

    rows = connection.execute(
        f"""SELECT c.id, c.subject_id, c.predicate_id, c.object_entity_id,
                   c.object_literal_json, c.polarity, c.valid_from,
                   c.valid_from_precision, c.valid_to, c.valid_to_precision,
                   p.label AS predicate_label,
                   (SELECT n.name
                    FROM entity_names n JOIN episodes name_ep ON name_ep.id = n.episode_id
                    WHERE n.entity_id = c.subject_id AND name_ep.namespace = c.namespace
                      AND name_ep.redaction_id IS NULL
                    ORDER BY name_ep.ingested_at DESC, n.id DESC LIMIT 1) AS subject_name,
                   (SELECT n.name
                    FROM entity_names n JOIN episodes name_ep ON name_ep.id = n.episode_id
                    WHERE n.entity_id = c.object_entity_id AND name_ep.namespace = c.namespace
                      AND name_ep.redaction_id IS NULL
                    ORDER BY name_ep.ingested_at DESC, n.id DESC LIMIT 1) AS object_entity_name
            FROM claims c
            JOIN predicates p ON p.id = c.predicate_id
            WHERE c.namespace = ? AND c.id IN ({placeholders})""",
        (settings.namespace, *ids),
    ).fetchall()

    time_clause, time_params = _episode_time_clause(after, before)
    results: list[ClaimMatch] = []
    evidence_episode_scores: dict[str, float] = {}

    for row in rows:
        claim_id = str(row["id"])
        evidence_rows = connection.execute(
            f"""SELECT ce.id, ce.episode_id, ce.start_char, ce.end_char, ce.quote,
                       ce.mode, ce.hedged, ce.source_reliability, ce.extraction_confidence,
                       ce.time_notes_json, ce.recorded_at,
                       ep.occurred_at, ep.source_id, ep.origin_id, ep.ingested_at,
                       s.kind AS source_kind, s.name AS source_name,
                       coi.independence AS origin_independence,
                       coi.decided_by AS origin_independence_decided_by,
                       coi.basis AS origin_independence_basis
                FROM claim_evidence ce
                JOIN episodes ep ON ep.id = ce.episode_id
                JOIN sources s ON s.id = ep.source_id
                JOIN origins o ON o.id = ep.origin_id
                LEFT JOIN current_origin_independence coi ON coi.origin_id = o.id
                WHERE ce.claim_id = ? AND ep.namespace = ? AND ep.content IS NOT NULL
                  AND ep.redaction_id IS NULL AND s.redaction_id IS NULL AND o.redaction_id IS NULL
                  {time_clause}
                ORDER BY ce.recorded_at DESC, ce.id DESC
                LIMIT ?""",
            (claim_id, settings.namespace, *time_params, _MAX_EVIDENCE_PER_CLAIM + 1),
        ).fetchall()
        if not evidence_rows:
            continue

        evidence: list[EvidenceMatch] = []
        for evidence_row in evidence_rows[:_MAX_EVIDENCE_PER_CLAIM]:
            evidence_id = str(evidence_row["id"])
            attribution_rows = connection.execute(
                """SELECT a.position, a.entity_id, a.act,
                          (SELECT n.name
                           FROM entity_names n
                           JOIN episodes name_ep ON name_ep.id = n.episode_id
                           WHERE n.entity_id = a.entity_id
                             AND name_ep.namespace = ?
                             AND name_ep.redaction_id IS NULL
                           ORDER BY name_ep.ingested_at DESC, n.id DESC LIMIT 1) AS entity_name
                   FROM evidence_attributions a
                   WHERE a.evidence_id = ?
                   ORDER BY a.position""",
                (settings.namespace, evidence_id),
            ).fetchall()
            attributions = tuple(
                AttributionMatch(
                    position=int(item["position"]),
                    entity_id=str(item["entity_id"]) if item["entity_id"] is not None else None,
                    entity_name=str(item["entity_name"]) if item["entity_name"] is not None else None,
                    act=str(item["act"]),
                )
                for item in attribution_rows
            )
            notes = (
                json.loads(str(evidence_row["time_notes_json"]))
                if evidence_row["time_notes_json"] is not None
                else None
            )
            episode_id = str(evidence_row["episode_id"])
            evidence_episode_scores[episode_id] = max(
                evidence_episode_scores.get(episode_id, 0.0),
                claim_scores[claim_id] * 0.65,
            )
            evidence.append(
                EvidenceMatch(
                    evidence_id=evidence_id,
                    episode_id=episode_id,
                    occurred_at=str(evidence_row["occurred_at"]) if evidence_row["occurred_at"] is not None else None,
                    recorded_at=str(evidence_row["recorded_at"]),
                    quote=str(evidence_row["quote"]),
                    start_char=int(evidence_row["start_char"]),
                    end_char=int(evidence_row["end_char"]),
                    mode=str(evidence_row["mode"]),
                    hedged=bool(evidence_row["hedged"]),
                    source_reliability=str(evidence_row["source_reliability"]),
                    extraction_confidence=float(evidence_row["extraction_confidence"]),
                    time_notes=notes,
                    source_id=str(evidence_row["source_id"]),
                    source_kind=str(evidence_row["source_kind"]),
                    source_name=str(evidence_row["source_name"]) if evidence_row["source_name"] is not None else None,
                    origin_id=str(evidence_row["origin_id"]),
                    origin_independence=(
                        str(evidence_row["origin_independence"])
                        if evidence_row["origin_independence"] is not None else None
                    ),
                    origin_independence_decided_by=(
                        str(evidence_row["origin_independence_decided_by"])
                        if evidence_row["origin_independence_decided_by"] is not None else None
                    ),
                    origin_independence_basis=(
                        str(evidence_row["origin_independence_basis"])
                        if evidence_row["origin_independence_basis"] is not None else None
                    ),
                    attributions=attributions,
                )
            )

        try:
            object_value = (
                json.loads(str(row["object_literal_json"]))
                if row["object_literal_json"] is not None
                else None
            )
        except json.JSONDecodeError:
            object_value = None

        results.append(
            ClaimMatch(
                claim_id=claim_id,
                retrieval_score=claim_scores[claim_id],
                rank_sources=tuple(sorted(claim_channels.get(claim_id, {}))),
                graph_hops=claim_hops.get(claim_id, 0),
                subject_id=str(row["subject_id"]),
                subject_name=str(row["subject_name"]) if row["subject_name"] is not None else None,
                predicate_id=str(row["predicate_id"]),
                predicate_label=str(row["predicate_label"]),
                object_entity_id=str(row["object_entity_id"]) if row["object_entity_id"] is not None else None,
                object_entity_name=(
                    str(row["object_entity_name"]) if row["object_entity_name"] is not None else None
                ),
                object_value=object_value,
                polarity=str(row["polarity"]),
                valid_from=str(row["valid_from"]) if row["valid_from"] is not None else None,
                valid_from_precision=(
                    str(row["valid_from_precision"]) if row["valid_from_precision"] is not None else None
                ),
                valid_to=str(row["valid_to"]) if row["valid_to"] is not None else None,
                valid_to_precision=(
                    str(row["valid_to_precision"]) if row["valid_to_precision"] is not None else None
                ),
                evidence=tuple(evidence),
                evidence_truncated=len(evidence_rows) > _MAX_EVIDENCE_PER_CLAIM,
            )
        )
    return tuple(results), {}, evidence_episode_scores


def retrieve_text(
    connection: sqlite3.Connection,
    settings: Settings,
    query: str,
    *,
    limit: int = 10,
    max_hops: int = 1,
    occurred_after: datetime | None = None,
    occurred_before: datetime | None = None,
    query_embedding: Sequence[float] | None = None,
    query_embeddings: Sequence[Sequence[float]] | None = None,
    embedding_model_id: str | None = None,
) -> RetrievalResult:
    """Search text, claims and entity names; expand only explicitly stored graph links.

    FTS5, optional model-versioned semantic vectors, and explicit graph links are
    fused deterministically. Semantic lookup uses bounded locality-sensitive hash
    candidates followed by exact cosine reranking; graph expansion is capped at two hops.
    """
    settings.validate()
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 50:
        raise ValueError("limit must be an integer between 1 and 50")
    if isinstance(max_hops, bool) or not isinstance(max_hops, int) or not 0 <= max_hops <= 2:
        raise ValueError("max_hops must be an integer between 0 and 2")
    if query_embedding is not None and query_embeddings is not None:
        raise ValueError("provide query_embedding or query_embeddings, not both")
    vectors: Sequence[Sequence[float]] | None = query_embeddings
    if query_embedding is not None:
        vectors = (query_embedding,)
    if (vectors is None) != (embedding_model_id is None):
        raise ValueError("query embeddings and embedding_model_id must be provided together")
    if vectors is not None and (not vectors or len(vectors) > 8):
        raise ValueError("query_embeddings must contain between 1 and 8 vectors")
    if not _TOKEN_RE.findall(query) and vectors is None:
        raise ValueError("query must contain searchable words unless semantic embeddings are supplied")
    fts_expression, query_tokens = _fts_expression(query)
    if not fts_expression:
        # Valid no-op lexical expression for semantic-only punctuation/emoji queries.
        fts_expression = '"__memora_semantic_only__"'
    after, before = _time_bounds(occurred_after, occurred_before)
    candidate_limit = min(_MAX_DIRECT_CANDIDATES, max(20, limit * 4))
    episode_time_clause, episode_time_params = _episode_time_clause(after, before)

    # Channel 1: rank distinct episodes, not raw segment rows. A long episode
    # can match many segments and must not consume the candidate budget.
    ranked_episode_rows = connection.execute(
        f"""SELECT s.episode_id, MIN(f.rank) AS rank_score
            FROM segments_fts f
            JOIN segments s ON s.id = f.segment_id
            JOIN episodes ep ON ep.id = s.episode_id
            WHERE segments_fts MATCH ? AND f.namespace = ? AND ep.namespace = ?
              AND ep.content IS NOT NULL AND ep.redaction_id IS NULL
              {episode_time_clause}
            GROUP BY s.episode_id
            ORDER BY rank_score, s.episode_id
            LIMIT ?""",
        (fts_expression, settings.namespace, settings.namespace, *episode_time_params, candidate_limit + 1),
    ).fetchall()

    episode_scores: dict[str, float] = {}
    episode_channels: dict[str, dict[str, float]] = {}
    episode_hops: dict[str, int] = {}
    episode_segments: dict[str, list[SegmentMatch]] = {}
    episode_candidates_truncated = len(ranked_episode_rows) > candidate_limit
    ranked_episode_ids = tuple(
        str(row["episode_id"]) for row in ranked_episode_rows[:candidate_limit]
    )
    for rank, episode_id in enumerate(ranked_episode_ids, start=1):
        score = _rrf(rank)
        episode_scores[episode_id] = score
        episode_channels[episode_id] = {"segments_fts": score}
        episode_hops[episode_id] = 0
        episode_segments[episode_id] = []

    if ranked_episode_ids:
        placeholders, ids = _placeholders(ranked_episode_ids)
        segment_rows = connection.execute(
            f"""SELECT segment_id, episode_id, idx, start_char, end_char, text
                FROM (
                    SELECT f.segment_id, s.episode_id, s.idx, s.start_char, s.end_char, s.text,
                           ROW_NUMBER() OVER (
                               PARTITION BY s.episode_id
                               ORDER BY f.rank, s.idx
                           ) AS segment_rank
                    FROM segments_fts f
                    JOIN segments s ON s.id = f.segment_id
                    JOIN episodes ep ON ep.id = s.episode_id
                    WHERE segments_fts MATCH ? AND f.namespace = ? AND ep.namespace = ?
                      AND s.episode_id IN ({placeholders})
                      AND ep.content IS NOT NULL AND ep.redaction_id IS NULL
                      {episode_time_clause}
                )
                WHERE segment_rank <= ?
                ORDER BY episode_id, segment_rank""",
            (
                fts_expression, settings.namespace, settings.namespace, *ids,
                *episode_time_params, _MAX_SEGMENTS_PER_EPISODE,
            ),
        ).fetchall()
        for row in segment_rows:
            episode_id = str(row["episode_id"])
            episode_segments[episode_id].append(
                SegmentMatch(
                    index=int(row["idx"]),
                    start_char=int(row["start_char"]),
                    end_char=int(row["end_char"]),
                    text=str(row["text"]),
                )
            )

    semantic_candidates_truncated = False
    semantic_segment_candidates: list[tuple[str, float]] = []
    semantic_claim_candidates: list[tuple[str, float]] = []
    semantic_segment_scores: dict[str, float] = {}
    semantic_claim_scores: dict[str, float] = {}
    if vectors is not None and embedding_model_id is not None:
        per_query_limit = min(200, max(40, limit * 4))
        for vector in vectors:
            segment_candidates, claim_candidates, was_truncated = semantic_candidates(
                connection,
                namespace=settings.namespace,
                model_id=embedding_model_id,
                query_vector=vector,
                candidate_limit=per_query_limit,
            )
            semantic_candidates_truncated = semantic_candidates_truncated or was_truncated
            for item_id, similarity in segment_candidates:
                semantic_segment_scores[item_id] = max(semantic_segment_scores.get(item_id, -1.0), similarity)
            for item_id, similarity in claim_candidates:
                semantic_claim_scores[item_id] = max(semantic_claim_scores.get(item_id, -1.0), similarity)

        semantic_segment_candidates = sorted(
            semantic_segment_scores.items(), key=lambda item: (-item[1], item[0])
        )[:_MAX_DIRECT_CANDIDATES]
        semantic_claim_candidates = sorted(
            semantic_claim_scores.items(), key=lambda item: (-item[1], item[0])
        )[:_MAX_DIRECT_CANDIDATES]
        if len(semantic_segment_scores) > _MAX_DIRECT_CANDIDATES or len(semantic_claim_scores) > _MAX_DIRECT_CANDIDATES:
            semantic_candidates_truncated = True

        segment_ids = tuple(segment_id for segment_id, _ in semantic_segment_candidates)
        if segment_ids:
            placeholders, ids = _placeholders(segment_ids)
            semantic_rows = connection.execute(
                f"""SELECT s.id, s.episode_id, s.idx, s.start_char, s.end_char, s.text
                    FROM segments s
                    JOIN episodes ep ON ep.id = s.episode_id
                    WHERE s.id IN ({placeholders})
                      AND ep.namespace = ? AND ep.content IS NOT NULL AND ep.redaction_id IS NULL""",
                (*ids, settings.namespace),
            ).fetchall()
            by_segment_id = {str(row["id"]): row for row in semantic_rows}
            semantic_rank = 0
            for segment_id, _similarity in semantic_segment_candidates:
                row = by_segment_id.get(segment_id)
                if row is None:
                    continue
                semantic_rank += 1
                episode_id = str(row["episode_id"])
                score = _rrf(semantic_rank)
                _add_candidate(
                    episode_scores, episode_channels, episode_hops,
                    episode_id, score, "segments_semantic", 0,
                )
                matched = episode_segments.setdefault(episode_id, [])
                if len(matched) < _MAX_SEGMENTS_PER_EPISODE and not any(
                    segment.index == int(row["idx"]) for segment in matched
                ):
                    matched.append(
                        SegmentMatch(
                            index=int(row["idx"]),
                            start_char=int(row["start_char"]),
                            end_char=int(row["end_char"]),
                            text=str(row["text"]),
                        )
                    )

    # Channel 2: claims rendered from their structured subject/predicate/object.
    direct_claim_rows = connection.execute(
        """SELECT f.claim_id
           FROM claims_fts f
           JOIN claims c ON c.id = f.claim_id
           WHERE claims_fts MATCH ? AND f.namespace = ? AND c.namespace = ?
           ORDER BY bm25(claims_fts), f.claim_id
           LIMIT ?""",
        (fts_expression, settings.namespace, settings.namespace, candidate_limit + 1),
    ).fetchall()
    direct_claims_truncated = len(direct_claim_rows) > candidate_limit
    direct_claim_rows = direct_claim_rows[:candidate_limit]
    claim_scores: dict[str, float] = {}
    claim_channels: dict[str, dict[str, float]] = {}
    claim_hops: dict[str, int] = {}
    direct_claim_ids: list[str] = []
    for rank, row in enumerate(direct_claim_rows, start=1):
        claim_id = str(row["claim_id"])
        if claim_id in claim_scores:
            continue
        direct_claim_ids.append(claim_id)
        _add_candidate(claim_scores, claim_channels, claim_hops, claim_id, _rrf(rank), "claims_fts", 0)

    for rank, (claim_id, _similarity) in enumerate(semantic_claim_candidates, start=1):
        if claim_id not in claim_scores:
            direct_claim_ids.append(claim_id)
        _add_candidate(
            claim_scores, claim_channels, claim_hops,
            claim_id, _rrf(rank), "claims_semantic", 0,
        )

    # Channel 3: entity names and aliases, maintained by migration triggers.
    name_rows = connection.execute(
        """SELECT f.entity_id, MIN(f.rank) AS rank_score
           FROM entity_names_fts f
           JOIN entity_names n ON n.rowid = f.rowid
           JOIN entities e ON e.id = n.entity_id
           JOIN episodes name_episode ON name_episode.id = n.episode_id
           WHERE entity_names_fts MATCH ? AND f.namespace = ? AND e.namespace = ?
             AND name_episode.namespace = ? AND name_episode.redaction_id IS NULL
           GROUP BY f.entity_id
           ORDER BY rank_score, f.entity_id
           LIMIT ?""",
        (fts_expression, settings.namespace, settings.namespace, settings.namespace, candidate_limit + 1),
    ).fetchall()
    direct_entity_names_truncated = len(name_rows) > candidate_limit
    name_rows = name_rows[:candidate_limit]
    entity_scores: dict[str, float] = {}
    entity_channels: dict[str, dict[str, float]] = {}
    entity_hops: dict[str, int] = {}
    for rank, row in enumerate(name_rows, start=1):
        entity_id = str(row["entity_id"])
        _add_candidate(entity_scores, entity_channels, entity_hops, entity_id, _rrf(rank), "entity_names_fts", 0)

    # Mentions in matched episodes give the graph a deterministic bridge even
    # when a caller-provided extractor did not index the name as an alias.
    direct_episode_ids = tuple(episode_scores)
    mention_seeds_truncated = False
    if direct_episode_ids:
        placeholders, ids = _placeholders(direct_episode_ids)
        mention_rows = connection.execute(
            f"""SELECT DISTINCT m.entity_id
                FROM mentions m
                JOIN episodes ep ON ep.id = m.episode_id
                JOIN entities ent ON ent.id = m.entity_id
                WHERE m.episode_id IN ({placeholders})
                  AND ep.namespace = ? AND ent.namespace = ?
                  AND m.entity_id IS NOT NULL AND ep.redaction_id IS NULL
                ORDER BY m.entity_id
                LIMIT ?""",
            (*ids, settings.namespace, settings.namespace, _MAX_EXPANDED_ENTITIES + 1),
        ).fetchall()
        mention_seeds_truncated = len(mention_rows) > _MAX_EXPANDED_ENTITIES
        for row in mention_rows[:_MAX_EXPANDED_ENTITIES]:
            entity_id = str(row["entity_id"])
            _add_candidate(
                entity_scores, entity_channels, entity_hops, entity_id,
                max(episode_scores.values()) * 0.5, "episode_mentions", 0,
            )

    # A directly matching claim also seeds both of its explicitly stored endpoints.
    direct_endpoints = _claim_endpoints(connection, settings, direct_claim_ids)
    for claim_id, endpoints in direct_endpoints.items():
        for entity_id in endpoints:
            _add_candidate(
                entity_scores, entity_channels, entity_hops, entity_id,
                claim_scores[claim_id] * 0.75,
                "direct_claim_endpoint",
                0,
            )

    # Bounded breadth-first expansion. Name similarity never creates an edge:
    # only explicit same_as entity links and claim_links are followed.
    frontier_entities = set(sorted(entity_scores, key=lambda item: (-entity_scores[item], item))[:_MAX_EXPANDED_ENTITIES])
    frontier_claims = set(sorted(direct_claim_ids, key=lambda item: (-claim_scores[item], item))[:_MAX_EXPANDED_CLAIMS])
    visited_entities = set(frontier_entities)
    visited_claims = set(frontier_claims)
    expansion_truncated = (
        episode_candidates_truncated
        or semantic_candidates_truncated
        or direct_claims_truncated
        or direct_entity_names_truncated
        or mention_seeds_truncated
        or len(entity_scores) > _MAX_EXPANDED_ENTITIES
        or len(direct_claim_ids) > _MAX_EXPANDED_CLAIMS
    )
    entity_capacity_exhausted = False
    claim_capacity_exhausted = False

    for hop in range(1, max_hops + 1):
        next_entities: set[str] = set()
        next_claims: set[str] = set()

        for entity_id in sorted(frontier_entities):
            base_score = entity_scores.get(entity_id, 0.0)
            if not entity_capacity_exhausted:
                linked_entities, entity_links_truncated = _expand_same_as(connection, settings, entity_id)
                expansion_truncated = expansion_truncated or entity_links_truncated
                for linked_entity_id in linked_entities:
                    if linked_entity_id in visited_entities:
                        continue
                    if len(visited_entities) >= _MAX_EXPANDED_ENTITIES:
                        expansion_truncated = True
                        entity_capacity_exhausted = True
                        break
                    visited_entities.add(linked_entity_id)
                    next_entities.add(linked_entity_id)
                    _add_candidate(
                        entity_scores, entity_channels, entity_hops,
                        linked_entity_id, base_score * (0.55**hop), "explicit_same_as", hop,
                    )
            if not claim_capacity_exhausted:
                linked_claims, entity_claims_truncated = _expand_entity_claims(connection, settings, entity_id)
                expansion_truncated = expansion_truncated or entity_claims_truncated
                for linked_claim_id in linked_claims:
                    if linked_claim_id in visited_claims:
                        continue
                    if len(visited_claims) >= _MAX_EXPANDED_CLAIMS:
                        expansion_truncated = True
                        claim_capacity_exhausted = True
                        break
                    visited_claims.add(linked_claim_id)
                    next_claims.add(linked_claim_id)
                    _add_candidate(
                        claim_scores, claim_channels, claim_hops,
                        linked_claim_id, base_score * (0.60**hop), "entity_claim_expansion", hop,
                    )

        if not claim_capacity_exhausted:
            for claim_id in sorted(frontier_claims):
                base_score = claim_scores.get(claim_id, 0.0)
                linked_claims, claim_links_truncated = _expand_claim_links(connection, settings, claim_id)
                expansion_truncated = expansion_truncated or claim_links_truncated
                for linked_claim_id in linked_claims:
                    if linked_claim_id in visited_claims:
                        continue
                    if len(visited_claims) >= _MAX_EXPANDED_CLAIMS:
                        expansion_truncated = True
                        claim_capacity_exhausted = True
                        break
                    visited_claims.add(linked_claim_id)
                    next_claims.add(linked_claim_id)
                    _add_candidate(
                        claim_scores, claim_channels, claim_hops,
                        linked_claim_id, base_score * (0.60**hop), "explicit_claim_link", hop,
                    )
                if claim_capacity_exhausted:
                    break

        # Endpoints of newly discovered claims become the next BFS frontier.
        if not entity_capacity_exhausted:
            endpoints_by_claim = _claim_endpoints(connection, settings, next_claims)
            for endpoints in endpoints_by_claim.values():
                for entity_id in endpoints:
                    if entity_id in visited_entities:
                        continue
                    if len(visited_entities) >= _MAX_EXPANDED_ENTITIES:
                        expansion_truncated = True
                        entity_capacity_exhausted = True
                        break
                    visited_entities.add(entity_id)
                    next_entities.add(entity_id)
                    source_claim_score = max(
                        (claim_scores.get(claim_id, 0.0) for claim_id in next_claims),
                        default=0.0,
                    )
                    _add_candidate(
                        entity_scores, entity_channels, entity_hops,
                        entity_id, source_claim_score * 0.75, "expanded_claim_endpoint", hop,
                    )
                if entity_capacity_exhausted:
                    break

        frontier_entities = next_entities
        frontier_claims = next_claims
        if not frontier_entities and not frontier_claims:
            break

    claim_results, _unused_evidence_episode_map, evidence_episode_scores = _load_claim_matches(
        connection, settings, claim_scores, claim_channels, claim_hops,
        limit, after, before,
    )

    # Claims can point to episodes that were not themselves a lexical text hit.
    # Add those episodes with a lower score and return exact quotes, not invented summaries.
    for episode_id, score in evidence_episode_scores.items():
        _add_candidate(
            episode_scores, episode_channels, episode_hops,
            episode_id, score, "claim_evidence", 0,
        )

    # Load only active, same-namespace episodes. If a time filter is present,
    # unknown timestamps are excluded instead of being guessed into the range.
    ordered_episode_ids = sorted(episode_scores, key=lambda item: (-episode_scores[item], item))[:candidate_limit]
    episode_rows: dict[str, sqlite3.Row] = {}
    if ordered_episode_ids:
        placeholders, ids = _placeholders(ordered_episode_ids)
        filter_unknown = " AND ep.occurred_at IS NOT NULL" if after is not None or before is not None else ""
        rows = connection.execute(
            f"""SELECT ep.id, ep.content, ep.occurred_at, ep.ingested_at, ep.language
                FROM episodes ep
                WHERE ep.namespace = ? AND ep.id IN ({placeholders})
                  AND ep.content IS NOT NULL AND ep.redaction_id IS NULL
                  {filter_unknown}{episode_time_clause}
                ORDER BY ep.id""",
            (settings.namespace, *ids, *episode_time_params),
        ).fetchall()
        episode_rows = {str(row["id"]): row for row in rows}

    # Evidence excerpts are grouped per episode to make retrieval useful to the
    # caller AI without returning an entire potentially large conversation.
    evidence_quotes_by_episode: dict[str, list[str]] = defaultdict(list)
    for claim in claim_results:
        for evidence in claim.evidence:
            quotes = evidence_quotes_by_episode[evidence.episode_id]
            if evidence.quote not in quotes and len(quotes) < _MAX_SEGMENTS_PER_EPISODE:
                quotes.append(evidence.quote)

    episode_results: list[EpisodeMatch] = []
    for episode_id in ordered_episode_ids:
        row = episode_rows.get(episode_id)
        if row is None:
            continue
        segments = tuple(episode_segments.get(episode_id, []))
        if segments:
            excerpt = " … ".join(segment.text for segment in segments)
            excerpt_kind = "matched_segments"
        else:
            excerpt = " … ".join(evidence_quotes_by_episode.get(episode_id, []))
            excerpt_kind = "claim_evidence"
        if len(excerpt) > _MAX_EXCERPT_CHARS:
            excerpt = excerpt[:_MAX_EXCERPT_CHARS]
        episode_results.append(
            EpisodeMatch(
                episode_id=episode_id,
                retrieval_score=episode_scores[episode_id],
                rank_sources=tuple(sorted(episode_channels.get(episode_id, {}))),
                graph_hops=episode_hops.get(episode_id, 0),
                occurred_at=str(row["occurred_at"]) if row["occurred_at"] is not None else None,
                ingested_at=str(row["ingested_at"]),
                language=str(row["language"]) if row["language"] is not None else None,
                text_excerpt=excerpt,
                excerpt_kind=excerpt_kind,
                matched_segments=segments,
            )
        )

    entity_results = _load_entity_matches(
        connection, settings, entity_scores, entity_channels, entity_hops, limit,
    )

    return RetrievalResult(
        query=query,
        query_tokens=query_tokens,
        max_hops=max_hops,
        episodes=tuple(episode_results[:limit]),
        claims=tuple(claim_results[:limit]),
        entities=entity_results,
        expansion_truncated=expansion_truncated,
    )
