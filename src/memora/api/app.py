"""Small FastAPI wrapper around MEMORA's deterministic storage operations."""
import json
import os
import sqlite3
import time
from collections.abc import AsyncIterator, Generator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from threading import BoundedSemaphore
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Response
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from memora.bc import bc_text
from memora.claims import ExtractionPayload, store_extraction
from memora.clock import utc_timestamp
from memora.config import Settings
from memora.database_state import (
    MAX_DATABASE_STATE_BASE64_CHARS,
    DatabaseStateError,
    database_has_memories,
    database_state_connection,
    encode_database_state,
)
from memora.extractors import (
    ExtractionProvider,
    ExtractionProviderError,
    deepseek_provider_from_env,
    run_provider_extraction_with_connections,
)
from memora.ingest import IngestConflict, fetch_episode, ingest_text
from memora.redaction import RedactionError, execute_redaction, finalize_redaction_scrub, plan_redaction
from memora.retrieve import retrieve_text
from memora.semantic import (
    EmbeddingProvider,
    MiniLMOnnxEmbedder,
    index_episode_claim_embeddings,
    index_episode_embeddings,
    semantic_query_chunks,
)
from memora.startup import initialize
from memora.storage.db import connect
from memora.storage.integrity import check_database
from memora.student import LocalEntityStudentProvider, student_model_from_json

MAX_REQUEST_BODY_BYTES = 5 * 1024 * 1024


def _related_context_text(items: tuple[dict[str, Any], ...]) -> str:
    """Render returned related memories as compact context for a calling model."""
    lines: list[str] = []
    for item in items:
        memory_type = item.get("memory_type")
        body = item.get("content")
        if memory_type == "claim" and isinstance(body, dict):
            statement = " ".join(
                str(body.get(key, "")).strip()
                for key in ("subject", "predicate", "object")
                if body.get(key) is not None
            )
            if body.get("polarity") == "negative":
                statement = "NOT " + statement
            lines.append(f"[CLAIM] {statement}")
            for evidence in item.get("evidence", []):
                quote = evidence.get("quote") if isinstance(evidence, dict) else None
                if quote:
                    lines.append(f'  Evidence: "{quote}"')
        elif memory_type == "episode":
            lines.append(f"[EPISODE] {str(body or '').strip()}")
        elif memory_type == "entity" and isinstance(body, dict):
            lines.append(f"[ENTITY] {body.get('name', '')} ({body.get('entity_type', 'unknown')})")
    return "\n".join(lines)


class RequestBodyLimitMiddleware:
    """Bound request buffering before authentication and Pydantic validation."""

    def __init__(self, app: ASGIApp, *, max_bytes: int, max_concurrent: int) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.buffer_slots = BoundedSemaphore(max_concurrent)

    async def _reject(self, send: Send, status: int, code: str) -> None:
        body = json.dumps({"detail": {"code": code}}).encode("utf-8")
        await send({
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        })
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        if not self.buffer_slots.acquire(blocking=False):
            await self._reject(send, 503, "request_capacity_exceeded")
            return
        try:
            content_lengths = [
                value for key, value in scope.get("headers", []) if key.lower() == b"content-length"
            ]
            transfer_encodings = [
                value for key, value in scope.get("headers", []) if key.lower() == b"transfer-encoding"
            ]
            if len(content_lengths) > 1 or (content_lengths and transfer_encodings):
                await self._reject(send, 400, "invalid_content_length")
                return
            raw_length = content_lengths[0] if content_lengths else None
            if raw_length is not None:
                if not raw_length.isdigit():
                    await self._reject(send, 400, "invalid_content_length")
                    return
                try:
                    declared_length = int(raw_length)
                except ValueError:
                    await self._reject(send, 400, "invalid_content_length")
                    return
                if declared_length < 0:
                    await self._reject(send, 400, "invalid_content_length")
                    return
                if declared_length > self.max_bytes:
                    await self._reject(send, 413, "request_body_too_large")
                    return

            chunks: list[bytes] = []
            total_bytes = 0
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                if message["type"] != "http.request":
                    continue
                chunk = message.get("body", b"")
                total_bytes += len(chunk)
                if total_bytes > self.max_bytes:
                    await self._reject(send, 413, "request_body_too_large")
                    return
                chunks.append(chunk)
                if not message.get("more_body", False):
                    break

            body = b"".join(chunks)
            replayed = False

            async def replay_receive() -> Message:
                nonlocal replayed
                if not replayed:
                    replayed = True
                    return {"type": "http.request", "body": body, "more_body": False}
                return await receive()

            await self.app(scope, replay_receive, send)
        finally:
            self.buffer_slots.release()


class IngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=100_000)
    source_kind: str = Field(default="text", min_length=1, max_length=64)
    source_external_ref: str | None = Field(default=None, max_length=512)
    source_name: str | None = Field(default=None, max_length=512)
    source_reliability: Literal["unknown", "low", "medium", "high"] = "unknown"
    origin_external_ref: str | None = Field(default=None, max_length=512)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=256)
    occurred_at: AwareDatetime | None = None
    language: str | None = Field(default=None, max_length=512)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrieveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=100_000)
    limit: int = Field(default=10, ge=1, le=50, strict=True)
    max_hops: int = Field(default=1, ge=0, le=2, strict=True)
    occurred_after: AwareDatetime | None = None
    occurred_before: AwareDatetime | None = None


class BCRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=100_000)
    store_input: Literal[True] = True
    run_extraction: bool = False
    extraction: ExtractionPayload | None = None
    limit: int = Field(default=10, ge=1, le=50, strict=True)
    max_hops: int = Field(default=2, ge=0, le=2, strict=True)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=256)


class StateIngestRequest(BaseModel):
    """Ingest into caller-owned SQLite state, creating a database when omitted."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=100_000)
    database_state: str | None = Field(default=None, max_length=MAX_DATABASE_STATE_BASE64_CHARS)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=256)
    occurred_at: AwareDatetime | None = None
    language: str | None = Field(default=None, max_length=512)
    metadata: dict[str, Any] = Field(default_factory=dict)


class StateRetrieveRequest(BaseModel):
    """Retrieve from an explicitly supplied, non-empty MEMORA SQLite state."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=100_000)
    database_state: str = Field(min_length=1, max_length=MAX_DATABASE_STATE_BASE64_CHARS)
    limit: int = Field(default=10, ge=1, le=50, strict=True)
    max_hops: int = Field(default=2, ge=0, le=2, strict=True)
    occurred_after: AwareDatetime | None = None
    occurred_before: AwareDatetime | None = None


class StateBCRequest(BaseModel):
    """Ingest-only when no state is supplied; ingest-then-retrieve when it is."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=100_000)
    database_state: str | None = Field(default=None, max_length=MAX_DATABASE_STATE_BASE64_CHARS)
    extraction: ExtractionPayload | None = None
    limit: int = Field(default=10, ge=1, le=50, strict=True)
    max_hops: int = Field(default=2, ge=0, le=2, strict=True)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=256)


class RedactionPlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_kind: Literal["episode", "source", "origin", "entity"]
    target_id: str = Field(min_length=1, max_length=128)
    reason_code: Literal["subject_request", "entered_in_error", "legal", "retention"]


class RedactionExecuteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ExtractionResponse(BaseModel):
    extraction_run_id: str
    created: bool
    stats: dict[str, Any]


class ProviderExtractionResponse(ExtractionResponse):
    extractor_name: str
    extractor_version: str


class IngestResponse(BaseModel):
    episode_id: str
    extraction_run_id: str
    ingested_at: str
    segment_count: int
    created: bool


class SegmentResponse(BaseModel):
    index: int
    start_char: int
    end_char: int
    text: str


class EpisodeResponse(BaseModel):
    episode_id: str
    text: str
    ingested_at: str
    occurred_at: str | None
    language: str | None
    segments: list[SegmentResponse]


def _authenticated_redaction_operator(settings: Settings, authorization: str | None) -> str:
    """Resolve a redaction operator from a configured bearer token.

    Operator identities are derived from trusted server configuration, never
    from request JSON. No credentials configured means destructive API routes
    are disabled rather than silently running without authentication.
    """
    if not settings.redaction_operator_tokens:
        raise HTTPException(status_code=503, detail={"code": "redaction_api_disabled"})

    scheme, separator, token = (authorization or "").partition(" ")
    if not separator or scheme.lower() != "bearer" or not token:
        raise HTTPException(
            status_code=401,
            detail={"code": "redaction_auth_required"},
            headers={"WWW-Authenticate": "Bearer"},
        )

    operator = settings.operator_for_redaction_token(token)
    if operator is None:
        raise HTTPException(
            status_code=401,
            detail={"code": "invalid_redaction_credentials"},
            headers={"WWW-Authenticate": "Bearer"},
        )
    return operator


def create_app(
    settings: Settings | None = None,
    extraction_provider: ExtractionProvider | None = None,
    embedding_provider: EmbeddingProvider | None = None,
) -> FastAPI:
    active = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        initialize(active.database_path, active)
        yield

    in_flight = BoundedSemaphore(active.max_in_flight)
    provider_in_flight = BoundedSemaphore(active.max_in_flight)

    def api_access_dependency(api_key: Annotated[str | None, Header(alias="X-Memora-API-Key")] = None) -> str:
        if not active.api_access_tokens:
            raise HTTPException(status_code=503, detail={"code": "api_auth_not_configured"})
        client_id = active.client_for_api_token(api_key) if api_key is not None else None
        if client_id is None:
            raise HTTPException(
                status_code=401,
                detail={"code": "api_auth_required"},
                headers={"WWW-Authenticate": "Memora"},
            )
        return client_id

    ApiAccess = Annotated[str, Depends(api_access_dependency)]

    @contextmanager
    def managed_connection() -> Iterator[sqlite3.Connection]:
        if not in_flight.acquire(blocking=False):
            raise HTTPException(status_code=503, detail={"code": "capacity_exceeded"})
        try:
            with connect(active.database_path, active) as connection:
                yield connection
        finally:
            in_flight.release()

    @contextmanager
    def portable_connection(encoded_state: str | None = None) -> Iterator[sqlite3.Connection]:
        """Run one operation against an isolated, caller-owned SQLite snapshot."""
        if not in_flight.acquire(blocking=False):
            raise HTTPException(status_code=503, detail={"code": "capacity_exceeded"})
        try:
            with database_state_connection(active, encoded_state) as connection:
                yield connection
        finally:
            in_flight.release()

    def connection_dependency() -> Generator[sqlite3.Connection, None, None]:
        with managed_connection() as connection:
            yield connection

    ConnectionDependency = Annotated[sqlite3.Connection, Depends(connection_dependency)]
    app = FastAPI(
        title="MEMORA",
        version="0.1.0",
        description=(
            "A provenance-first memory component. It stores synthetic text, validates caller-supplied "
            "claims and can call an injected external extraction provider."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(
        RequestBodyLimitMiddleware,
        max_bytes=MAX_REQUEST_BODY_BYTES,
        max_concurrent=active.max_in_flight * 2,
    )

    @app.get("/health")
    def health(connection: ConnectionDependency) -> dict[str, str]:
        report = check_database(connection)
        if not report.ok:
            raise HTTPException(status_code=503, detail={"code": "database_integrity_failed"})
        return {"status": "ok"}

    @app.post("/v1/ingest", response_model=IngestResponse, status_code=201)
    def ingest_endpoint(request: IngestRequest, _api_client_id: ApiAccess, connection: ConnectionDependency) -> IngestResponse:
        try:
            result = ingest_text(
                connection,
                active,
                request.text,
                source_kind=request.source_kind,
                source_external_ref=request.source_external_ref,
                source_name=request.source_name,
                source_reliability=request.source_reliability,
                origin_external_ref=request.origin_external_ref,
                caller_id=_api_client_id,
                idempotency_key=request.idempotency_key,
                occurred_at=request.occurred_at,
                language=request.language,
                metadata=request.metadata,
            )
            if embedding_provider is not None:
                try:
                    index_episode_embeddings(
                        connection, active, result.episode_id, embedding_provider, created_at=utc_timestamp()
                    )
                except Exception:
                    # Optional vectors can be rebuilt with the semantic-index CLI.
                    pass
        except IngestConflict as exc:
            raise HTTPException(status_code=409, detail={"code": "ingest_conflict"}) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail={"code": "invalid_ingest_request"}) from exc
        return IngestResponse(
            episode_id=result.episode_id,
            extraction_run_id=result.extraction_run_id,
            ingested_at=result.ingested_at,
            segment_count=result.segment_count,
            created=result.created,
        )

    @app.post("/v1/episodes/{episode_id}/extractions", response_model=ExtractionResponse)
    def extract_episode_endpoint(
        episode_id: str,
        request: ExtractionPayload,
        response: Response,
        _api_access: ApiAccess,
        connection: ConnectionDependency,
    ) -> ExtractionResponse:
        try:
            result = store_extraction(connection, active, episode_id, request)
        except ValueError as exc:
            if str(exc) == "episode_not_found":
                raise HTTPException(status_code=404, detail={"code": "episode_not_found"}) from exc
            raise HTTPException(status_code=422, detail={"code": "invalid_extraction_request"}) from exc
        if embedding_provider is not None:
            try:
                index_episode_embeddings(
                    connection, active, episode_id, embedding_provider, created_at=utc_timestamp()
                )
                index_episode_claim_embeddings(
                    connection, active, episode_id, embedding_provider, created_at=utc_timestamp()
                )
            except Exception:
                # The original extraction is already safely committed; the derived index can be rebuilt.
                pass
        response.status_code = 201 if result.created else 200
        return ExtractionResponse(
            extraction_run_id=result.extraction_run_id,
            created=result.created,
            stats=result.stats,
        )

    @app.post(
        "/v1/episodes/{episode_id}/extract",
        response_model=ProviderExtractionResponse,
    )
    def provider_extract_endpoint(
        episode_id: str,
        response: Response,
        _api_access: ApiAccess,
    ) -> ProviderExtractionResponse:
        if extraction_provider is None:
            raise HTTPException(status_code=503, detail={"code": "extractor_not_configured"})
        if not provider_in_flight.acquire(blocking=False):
            raise HTTPException(status_code=503, detail={"code": "provider_capacity_exceeded"})
        try:
            try:
                result = run_provider_extraction_with_connections(
                    managed_connection,
                    active,
                    episode_id,
                    extraction_provider,
                )
            except ExtractionProviderError as exc:
                if exc.code == "episode_not_found":
                    raise HTTPException(status_code=404, detail={"code": exc.code}) from exc
                if exc.code == "provider_call_failed":
                    raise HTTPException(status_code=502, detail={"code": exc.code}) from exc
                raise HTTPException(status_code=422, detail={"code": exc.code}) from exc
        finally:
            provider_in_flight.release()
        if embedding_provider is not None:
            try:
                with connect(active.database_path, active) as index_connection:
                    index_episode_embeddings(
                        index_connection, active, episode_id, embedding_provider, created_at=utc_timestamp()
                    )
                    index_episode_claim_embeddings(
                        index_connection, active, episode_id, embedding_provider, created_at=utc_timestamp()
                    )
            except Exception:
                # Semantic indexes are rebuildable and must not invalidate stored source evidence.
                pass
        response.status_code = 201 if result.extraction.created else 200
        return ProviderExtractionResponse(
            extraction_run_id=result.extraction.extraction_run_id,
            created=result.extraction.created,
            stats=result.extraction.stats,
            extractor_name=result.extractor_name,
            extractor_version=result.extractor_version,
        )

    @app.post("/v1/retrieve")
    def retrieve_endpoint(
        request: RetrieveRequest,
        _api_access: ApiAccess,
        connection: ConnectionDependency,
    ) -> dict[str, Any]:
        if not database_has_memories(connection, active.namespace):
            raise HTTPException(status_code=409, detail={"code": "database_empty"})
        try:
            query_embeddings = None
            if embedding_provider is not None:
                try:
                    query_chunks = semantic_query_chunks(request.query)
                    query_embeddings = embedding_provider.embed(query_chunks)
                    if len(query_embeddings) != len(query_chunks):
                        raise ValueError("embedding provider returned the wrong number of query vectors")
                except Exception:
                    # Semantic search is optional; lexical/graph recall remains available.
                    query_embeddings = None
            result = retrieve_text(
                connection,
                active,
                request.query,
                limit=request.limit,
                max_hops=request.max_hops,
                occurred_after=request.occurred_after,
                occurred_before=request.occurred_before,
                query_embeddings=query_embeddings,
                embedding_model_id=(
                    embedding_provider.model_id if query_embeddings is not None and embedding_provider is not None else None
                ),
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail={"code": "invalid_retrieval_request"}) from exc
        return asdict(result)

    @app.post("/v1/bc")
    def bc_endpoint(
        request: BCRequest,
        _api_access: ApiAccess,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        defer_provider = (
            request.store_input
            and request.run_extraction
            and request.extraction is None
            and extraction_provider is not None
        )
        try:
            # Release the ingestion/retrieval connection before any provider cooldown or
            # remote inference. The provider helper opens short-lived read/write handles.
            with managed_connection() as connection:
                result = bc_text(
                    connection,
                    active,
                    request.text,
                    embedder=embedding_provider,
                    caller_id=_api_access,
                    extraction_provider=None if defer_provider else extraction_provider,
                    extraction=request.extraction,
                    run_extraction=False if defer_provider else request.run_extraction,
                    store_input=request.store_input,
                    limit=request.limit,
                    max_hops=request.max_hops,
                    idempotency_key=request.idempotency_key,
                )

            if defer_provider and extraction_provider is not None:
                if result.episode_id is None:
                    raise HTTPException(
                        status_code=422,
                        detail={"code": "bc_extraction_requires_stored_input"},
                    )
                if not provider_in_flight.acquire(blocking=False):
                    raise HTTPException(
                        status_code=503,
                        detail={"code": "provider_capacity_exceeded"},
                    )
                try:
                    provider_result = run_provider_extraction_with_connections(
                        managed_connection,
                        active,
                        result.episode_id,
                        extraction_provider,
                    )
                finally:
                    provider_in_flight.release()

                index_status = result.semantic_index_status
                if embedding_provider is not None and result.semantic_enabled:
                    try:
                        with managed_connection() as index_connection:
                            index_episode_claim_embeddings(
                                index_connection,
                                active,
                                result.episode_id,
                                embedding_provider,
                                created_at=utc_timestamp(),
                            )
                    except Exception:
                        index_status = (
                            "partial_rebuildable"
                            if index_status.startswith("indexed")
                            else "failed_rebuildable"
                        )
                result = replace(
                    result,
                    extraction_status="provider_extraction_completed",
                    extraction_run_id=provider_result.extraction.extraction_run_id,
                    extraction_stats=dict(provider_result.extraction.stats),
                    semantic_index_status=index_status,
                    elapsed_ms=(time.perf_counter() - started) * 1000.0,
                )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail={"code": "invalid_bc_request"}) from exc
        except ExtractionProviderError as exc:
            if exc.code == "episode_not_found":
                raise HTTPException(status_code=404, detail={"code": exc.code}) from exc
            if exc.code == "provider_call_failed":
                raise HTTPException(status_code=502, detail={"code": exc.code}) from exc
            raise HTTPException(status_code=422, detail={"code": exc.code}) from exc
        payload = result.to_dict()
        payload["related_text"] = _related_context_text(result.related)
        return payload

    @app.post("/v1/state/ingest")
    def state_ingest_endpoint(
        request: StateIngestRequest,
        _api_access: ApiAccess,
    ) -> dict[str, Any]:
        try:
            with portable_connection(request.database_state) as connection:
                result = ingest_text(
                    connection,
                    active,
                    request.text,
                    caller_id=_api_access,
                    idempotency_key=request.idempotency_key,
                    occurred_at=request.occurred_at,
                    language=request.language,
                    metadata=request.metadata,
                )
                if embedding_provider is not None:
                    try:
                        index_episode_embeddings(
                            connection,
                            active,
                            result.episode_id,
                            embedding_provider,
                            created_at=utc_timestamp(),
                        )
                    except Exception:
                        # The original episode is canonical; vectors are rebuildable.
                        pass
                encoded, digest, size_bytes = encode_database_state(connection)
        except DatabaseStateError as exc:
            status = 413 if exc.code == "database_state_too_large" else 422
            raise HTTPException(status_code=status, detail={"code": exc.code}) from exc
        except (IngestConflict, ValueError) as exc:
            code = "ingest_conflict" if isinstance(exc, IngestConflict) else "invalid_ingest_request"
            status = 409 if isinstance(exc, IngestConflict) else 422
            raise HTTPException(status_code=status, detail={"code": code}) from exc
        return {
            "operation": "ingest",
            "episode_id": result.episode_id,
            "created": result.created,
            "segment_count": result.segment_count,
            "database_state": encoded,
            "database_state_sha256": digest,
            "database_state_bytes": size_bytes,
        }

    @app.post("/v1/state/retrieve")
    def state_retrieve_endpoint(
        request: StateRetrieveRequest,
        _api_access: ApiAccess,
    ) -> dict[str, Any]:
        try:
            with portable_connection(request.database_state) as connection:
                if not database_has_memories(connection, active.namespace):
                    raise HTTPException(status_code=409, detail={"code": "database_empty"})
                query_embeddings = None
                if embedding_provider is not None:
                    try:
                        query_chunks = semantic_query_chunks(request.text)
                        query_embeddings = embedding_provider.embed(query_chunks)
                        if len(query_embeddings) != len(query_chunks):
                            raise ValueError("embedding provider returned the wrong number of query vectors")
                    except Exception:
                        # Semantic retrieval is optional; lexical/graph retrieval remains available.
                        query_embeddings = None
                result = retrieve_text(
                    connection,
                    active,
                    request.text,
                    limit=request.limit,
                    max_hops=request.max_hops,
                    occurred_after=request.occurred_after,
                    occurred_before=request.occurred_before,
                    query_embeddings=query_embeddings,
                    embedding_model_id=(
                        embedding_provider.model_id
                        if query_embeddings is not None and embedding_provider is not None
                        else None
                    ),
                )
        except DatabaseStateError as exc:
            status = 413 if exc.code == "database_state_too_large" else 422
            raise HTTPException(status_code=status, detail={"code": exc.code}) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail={"code": "invalid_retrieval_request"}) from exc
        return {"operation": "retrieve", "retrieval": asdict(result)}

    @app.post("/v1/state/wrapped")
    @app.post("/v1/state/bc")
    def state_bc_endpoint(
        request: StateBCRequest,
        _api_access: ApiAccess,
    ) -> dict[str, Any]:
        try:
            with portable_connection(request.database_state) as connection:
                if request.database_state is None:
                    # With text only, create a new state and ingest; there is no
                    # earlier memory corpus to retrieve from.
                    ingested = ingest_text(
                        connection,
                        active,
                        request.text,
                        caller_id=_api_access,
                        idempotency_key=request.idempotency_key,
                    )
                    extraction_run_id: str | None = None
                    extraction_stats: dict[str, Any] | None = None
                    extraction_status = "not_requested"
                    if request.extraction is not None:
                        extraction_result = store_extraction(
                            connection, active, ingested.episode_id, request.extraction
                        )
                        extraction_run_id = extraction_result.extraction_run_id
                        extraction_stats = dict(extraction_result.stats)
                        extraction_status = "provided_payload_validated"
                    if embedding_provider is not None:
                        try:
                            index_episode_embeddings(
                                connection, active, ingested.episode_id, embedding_provider, created_at=utc_timestamp()
                            )
                            if extraction_status == "provided_payload_validated":
                                index_episode_claim_embeddings(
                                    connection, active, ingested.episode_id, embedding_provider, created_at=utc_timestamp()
                                )
                        except Exception:
                            # Embeddings are derived and can be rebuilt later.
                            pass
                    encoded, digest, size_bytes = encode_database_state(connection)
                    return {
                        "operation": "bc",
                        "mode": "ingest_only",
                        "episode_id": ingested.episode_id,
                        "stored": True,
                        "extraction_status": extraction_status,
                        "extraction_run_id": extraction_run_id,
                        "extraction_stats": extraction_stats,
                        "related": [],
                        "related_text": "",
                        "retrieval": None,
                        "database_state": encoded,
                        "database_state_sha256": digest,
                        "database_state_bytes": size_bytes,
                    }

                # A supplied state means BC is write-then-read: ingest first,
                # then retrieve using the updated database, including this item.
                result = bc_text(
                    connection,
                    active,
                    request.text,
                    embedder=embedding_provider,
                    caller_id=_api_access,
                    extraction=request.extraction,
                    store_input=True,
                    limit=request.limit,
                    max_hops=request.max_hops,
                    idempotency_key=request.idempotency_key,
                )
                encoded, digest, size_bytes = encode_database_state(connection)
                related_text = _related_context_text(result.related)
                return {
                    **result.to_dict(),
                    "mode": "ingest_and_retrieve",
                    "related_text": related_text,
                    "database_state": encoded,
                    "database_state_sha256": digest,
                    "database_state_bytes": size_bytes,
                }
        except HTTPException:
            raise
        except DatabaseStateError as exc:
            status = 413 if exc.code == "database_state_too_large" else 422
            raise HTTPException(status_code=status, detail={"code": exc.code}) from exc
        except (IngestConflict, ValueError) as exc:
            code = "ingest_conflict" if isinstance(exc, IngestConflict) else "invalid_bc_request"
            status = 409 if isinstance(exc, IngestConflict) else 422
            raise HTTPException(status_code=status, detail={"code": code}) from exc

    @app.post("/v1/redactions")
    def create_redaction_plan(
        request: RedactionPlanRequest,
        _api_access: ApiAccess,
        connection: ConnectionDependency,
        authorization: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        operator = _authenticated_redaction_operator(active, authorization)
        try:
            result = plan_redaction(
                connection,
                active,
                request.target_kind,
                request.target_id,
                request.reason_code,
                operator,
            )
        except RedactionError as exc:
            raise HTTPException(status_code=404, detail={"code": "redaction_target_not_found_or_invalid"}) from exc
        return asdict(result)

    @app.post("/v1/redactions/{redaction_id}/execute")
    def execute_redaction_plan(
        redaction_id: str,
        request: RedactionExecuteRequest,
        _api_access: ApiAccess,
        connection: ConnectionDependency,
        authorization: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        operator = _authenticated_redaction_operator(active, authorization)
        try:
            result = execute_redaction(
                connection,
                active,
                redaction_id,
                request.expected_plan_sha256,
                operator,
            )
        except RedactionError as exc:
            raise HTTPException(status_code=409, detail={"code": "redaction_plan_rejected"}) from exc
        return asdict(result)

    @app.post("/v1/redactions/{redaction_id}/finalize-scrub")
    def finalize_redaction_plan_scrub(
        redaction_id: str,
        _api_access: ApiAccess,
        connection: ConnectionDependency,
        authorization: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        _authenticated_redaction_operator(active, authorization)
        try:
            scrubbed_at = finalize_redaction_scrub(connection, active, redaction_id)
        except RedactionError as exc:
            raise HTTPException(status_code=409, detail={"code": "redaction_scrub_rejected"}) from exc
        return {
            "redaction_id": redaction_id,
            "scrubbed_at": scrubbed_at,
            "scrub_pending": scrubbed_at is None,
        }

    @app.get("/v1/episodes/{episode_id}", response_model=EpisodeResponse)
    def get_episode_endpoint(episode_id: str, _api_access: ApiAccess, connection: ConnectionDependency) -> EpisodeResponse:
        episode = fetch_episode(connection, active, episode_id)
        if episode is None:
            raise HTTPException(status_code=404, detail={"code": "episode_not_found"})
        return EpisodeResponse(
            episode_id=episode.episode_id,
            text=episode.text,
            ingested_at=episode.ingested_at,
            occurred_at=episode.occurred_at,
            language=episode.language,
            segments=[
                SegmentResponse(
                    index=segment.index,
                    start_char=segment.start_char,
                    end_char=segment.end_char,
                    text=segment.text,
                )
                for segment in episode.segments
            ],
        )

    return app


def _default_extraction_provider() -> ExtractionProvider | None:
    student_path = os.environ.get("MEMORA_STUDENT_MODEL_PATH", "").strip()
    if student_path:
        try:
            model = student_model_from_json(Path(student_path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise RuntimeError("local_student_model_configuration_invalid") from None
        return LocalEntityStudentProvider(model)
    return deepseek_provider_from_env()


def _default_embedding_provider() -> EmbeddingProvider | None:
    if os.environ.get("MEMORA_SEMANTIC_ENABLED", "0").strip() != "1":
        return None
    # Load and warm the pinned local ONNX model before the server starts accepting requests.
    return MiniLMOnnxEmbedder(intra_op_threads=2)


app = create_app(
    extraction_provider=_default_extraction_provider(),
    embedding_provider=_default_embedding_provider(),
)
