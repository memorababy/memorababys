"""Small FastAPI wrapper around MEMORA's deterministic storage operations."""
from __future__ import annotations

import hmac
import sqlite3
from collections.abc import AsyncIterator, Generator
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Response
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from memora.claims import ExtractionPayload, store_extraction
from memora.config import Settings
from memora.ingest import IngestConflict, fetch_episode, ingest_text
from memora.redaction import RedactionError, execute_redaction, plan_redaction
from memora.retrieve import retrieve_text
from memora.startup import initialize
from memora.storage.db import connect
from memora.storage.integrity import check_database


class IngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    source_kind: str = Field(default="text", min_length=1, max_length=64)
    source_external_ref: str | None = Field(default=None, max_length=512)
    source_name: str | None = Field(default=None, max_length=512)
    source_reliability: Literal["unknown", "low", "medium", "high"] = "unknown"
    origin_external_ref: str | None = Field(default=None, max_length=512)
    caller_id: str = Field(default="api_client", min_length=1, max_length=128)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=256)
    occurred_at: AwareDatetime | None = None
    language: str | None = Field(default=None, max_length=512)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrieveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2_000)
    limit: int = Field(default=10, ge=1, le=50)
    max_hops: int = Field(default=1, ge=0, le=2)
    occurred_after: AwareDatetime | None = None
    occurred_before: AwareDatetime | None = None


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

    matched_operator: str | None = None
    for operator, configured_token in settings.redaction_operator_tokens:
        if hmac.compare_digest(token, configured_token):
            matched_operator = operator

    if matched_operator is None:
        raise HTTPException(
            status_code=401,
            detail={"code": "invalid_redaction_credentials"},
            headers={"WWW-Authenticate": "Bearer"},
        )
    return matched_operator


def create_app(settings: Settings | None = None) -> FastAPI:
    active = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        initialize(active.database_path, active)
        yield

    def connection_dependency() -> Generator[sqlite3.Connection, None, None]:
        connection = connect(active.database_path, active)
        try:
            yield connection
        finally:
            connection.close()

    ConnectionDependency = Annotated[sqlite3.Connection, Depends(connection_dependency)]
    app = FastAPI(
        title="MEMORA",
        version="0.1.0",
        description=(
            "A provenance-first memory component. It stores synthetic text and validates "
            "caller-supplied claims; it does not infer facts from raw text."
        ),
        lifespan=lifespan,
    )

    @app.get("/health")
    def health(connection: ConnectionDependency) -> dict[str, str]:
        report = check_database(connection)
        if not report.ok:
            raise HTTPException(status_code=503, detail={"code": "database_integrity_failed"})
        return {"status": "ok"}

    @app.post("/v1/ingest", response_model=IngestResponse, status_code=201)
    def ingest_endpoint(request: IngestRequest, connection: ConnectionDependency) -> IngestResponse:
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
                caller_id=request.caller_id,
                idempotency_key=request.idempotency_key,
                occurred_at=request.occurred_at,
                language=request.language,
                metadata=request.metadata,
            )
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
        connection: ConnectionDependency,
    ) -> ExtractionResponse:
        try:
            result = store_extraction(connection, active, episode_id, request)
        except ValueError as exc:
            if str(exc) == "episode_not_found":
                raise HTTPException(status_code=404, detail={"code": "episode_not_found"}) from exc
            raise HTTPException(status_code=422, detail={"code": "invalid_extraction_request"}) from exc
        response.status_code = 201 if result.created else 200
        return ExtractionResponse(
            extraction_run_id=result.extraction_run_id,
            created=result.created,
            stats=result.stats,
        )

    @app.post("/v1/retrieve")
    def retrieve_endpoint(
        request: RetrieveRequest,
        connection: ConnectionDependency,
    ) -> dict[str, Any]:
        try:
            result = retrieve_text(
                connection,
                active,
                request.query,
                limit=request.limit,
                max_hops=request.max_hops,
                occurred_after=request.occurred_after,
                occurred_before=request.occurred_before,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail={"code": "invalid_retrieval_request"}) from exc
        return asdict(result)

    @app.post("/v1/redactions")
    def create_redaction_plan(
        request: RedactionPlanRequest,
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

    @app.get("/v1/episodes/{episode_id}", response_model=EpisodeResponse)
    def get_episode_endpoint(episode_id: str, connection: ConnectionDependency) -> EpisodeResponse:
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


app = create_app()
