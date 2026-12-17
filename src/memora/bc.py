"""Combined MEMORA operation: retrieve related context, then persist the new episode."""
from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

from memora.claims import ExtractionPayload, store_extraction
from memora.clock import utc_timestamp
from memora.config import Settings
from memora.extractors import (
    ExtractionProvider,
    run_provider_extraction,
)
from memora.ingest import IngestResult, ingest_text
from memora.retrieve import RetrievalResult, retrieve_text
from memora.semantic import (
    EmbeddingProvider,
    index_episode_claim_embeddings,
    index_episode_embeddings,
    semantic_query_chunks,
)


@dataclass(frozen=True, slots=True)
class BCResult:
    operation: str
    episode_id: str | None
    stored: bool
    semantic_enabled: bool
    semantic_model_id: str | None
    semantic_index_status: str
    extraction_status: str
    extraction_run_id: str | None
    extraction_stats: dict[str, Any] | None
    related: tuple[dict[str, Any], ...]
    retrieval: RetrievalResult
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _related_items(result: RetrievalResult, limit: int) -> tuple[dict[str, Any], ...]:
    candidates: list[dict[str, Any]] = []
    for claim in result.claims:
        candidates.append({
            "memory_type": "claim",
            "memory_id": claim.claim_id,
            "retrieval_score": claim.retrieval_score,
            "rank_sources": list(claim.rank_sources),
            "graph_hops": claim.graph_hops,
            "content": {
                "subject": claim.subject_name,
                "predicate": claim.predicate_label,
                "object": claim.object_entity_name if claim.object_entity_id is not None else claim.object_value,
                "polarity": claim.polarity,
                "valid_from": claim.valid_from,
                "valid_to": claim.valid_to,
            },
            "evidence": [
                {
                    "episode_id": evidence.episode_id,
                    "quote": evidence.quote,
                    "mode": evidence.mode,
                    "hedged": evidence.hedged,
                    "source_reliability": evidence.source_reliability,
                    "extraction_confidence": evidence.extraction_confidence,
                    "occurred_at": evidence.occurred_at,
                }
                for evidence in claim.evidence
            ],
        })
    for episode in result.episodes:
        candidates.append({
            "memory_type": "episode",
            "memory_id": episode.episode_id,
            "retrieval_score": episode.retrieval_score,
            "rank_sources": list(episode.rank_sources),
            "graph_hops": episode.graph_hops,
            "occurred_at": episode.occurred_at,
            "content": episode.text_excerpt,
            "excerpt_kind": episode.excerpt_kind,
        })
    for entity in result.entities:
        candidates.append({
            "memory_type": "entity",
            "memory_id": entity.entity_id,
            "retrieval_score": entity.retrieval_score,
            "rank_sources": list(entity.rank_sources),
            "graph_hops": entity.graph_hops,
            "content": {"name": entity.name, "entity_type": entity.entity_type},
        })

    maximum = max((float(candidate["retrieval_score"]) for candidate in candidates), default=0.0)
    for candidate in candidates:
        score = float(candidate["retrieval_score"])
        candidate["relevance"] = round(score / maximum, 6) if maximum > 0 else 0.0
        candidate["relevance_scale"] = "relative_to_top_returned_item"
    candidates.sort(
        key=lambda candidate: (
            -float(candidate["relevance"]),
            str(candidate["memory_type"]),
            str(candidate["memory_id"]),
        )
    )
    for rank, candidate in enumerate(candidates[:limit], start=1):
        candidate["rank"] = rank
    return tuple(candidates[:limit])

def bc_text(
    connection: Any,
    settings: Settings,
    text: str,
    *,
    embedder: EmbeddingProvider | None = None,
    extraction_provider: ExtractionProvider | None = None,
    extraction: ExtractionPayload | Mapping[str, Any] | None = None,
    run_extraction: bool = False,
    store_input: bool = True,
    limit: int = 10,
    max_hops: int = 2,
    idempotency_key: str | None = None,
    caller_id: str = "api_client",
    occurred_at: datetime | None = None,
    clock: Any = None,
) -> BCResult:
    """Store a paragraph, then find memories related to it.

    Retrieval happens after persistence, so the current request may match itself.
    External extraction is opt-in because remote model inference is not compatible with
    a strict low-latency path. A supplied structured extraction can be validated inline.
    """
    started = time.perf_counter()
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must contain at least one non-whitespace character")

    ingest_result: IngestResult | None = None
    extraction_run_id: str | None = None
    extraction_stats: dict[str, Any] | None = None
    extraction_status = "not_requested"
    indexing_status = "not_enabled"
    semantic_active = embedder is not None

    # Store first. BC is a write-then-read operation: the paragraph that was
    # just ingested is part of the memory state being searched.
    if store_input:
        ingest_result = ingest_text(
            connection,
            settings,
            text,
            occurred_at=occurred_at,
            idempotency_key=idempotency_key,
            caller_id=caller_id,
            clock=clock,
        )
        if embedder is not None:
            try:
                indexed = index_episode_embeddings(
                    connection,
                    settings,
                    ingest_result.episode_id,
                    embedder,
                    created_at=utc_timestamp(clock),
                )
                indexing_status = "indexed" if indexed else "already_indexed"
            except Exception:
                # Vectors are derived data and can be rebuilt; never lose the
                # canonical episode because optional indexing failed.
                indexing_status = "failed_rebuildable"

        if extraction is not None:
            stored = store_extraction(connection, settings, ingest_result.episode_id, extraction, clock=clock)
            extraction_run_id = stored.extraction_run_id
            extraction_stats = dict(stored.stats)
            extraction_status = "provided_payload_validated"
        elif run_extraction:
            if extraction_provider is None:
                extraction_status = "extractor_not_configured"
            else:
                extracted = run_provider_extraction(
                    connection,
                    settings,
                    ingest_result.episode_id,
                    extraction_provider,
                )
                extraction_run_id = extracted.extraction.extraction_run_id
                extraction_stats = dict(extracted.extraction.stats)
                extraction_status = "provider_extraction_completed"

        extraction_completed = extraction_status in {
            "provided_payload_validated",
            "provider_extraction_completed",
        }
        if embedder is not None and extraction_completed:
            try:
                index_episode_claim_embeddings(
                    connection,
                    settings,
                    ingest_result.episode_id,
                    embedder,
                    created_at=utc_timestamp(clock),
                )
            except Exception:
                indexing_status = "partial_rebuildable" if indexing_status.startswith("indexed") else "failed_rebuildable"

    # Query embeddings are computed after ingest/indexing so semantic retrieval
    # can consider the newly stored episode, just like lexical retrieval does.
    query_embeddings = None
    if embedder is not None:
        try:
            query_chunks = semantic_query_chunks(text)
            query_embeddings = embedder.embed(query_chunks)
            if len(query_embeddings) != len(query_chunks):
                raise ValueError("embedding provider returned the wrong number of query vectors")
        except Exception:
            # Preserve the lexical/graph fallback if optional inference is unavailable.
            semantic_active = False
            query_embeddings = None

    retrieval = retrieve_text(
        connection,
        settings,
        text,
        limit=limit,
        max_hops=max_hops,
        query_embeddings=query_embeddings,
        embedding_model_id=embedder.model_id if semantic_active and embedder is not None else None,
    )

    related = _related_items(retrieval, limit)
    return BCResult(
        operation="bc",
        episode_id=ingest_result.episode_id if ingest_result is not None else None,
        stored=ingest_result is not None,
        semantic_enabled=semantic_active,
        semantic_model_id=embedder.model_id if semantic_active and embedder is not None else None,
        semantic_index_status=indexing_status,
        extraction_status=extraction_status,
        extraction_run_id=extraction_run_id,
        extraction_stats=extraction_stats,
        related=related,
        retrieval=retrieval,
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
    )
