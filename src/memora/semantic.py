"""Optional, bounded semantic indexing for MEMORA.

The core remains usable without ML dependencies. The optional MiniLM adapter uses
a quantized ONNX model, and semantic vectors are derived/rebuildable SQLite data.
"""
from __future__ import annotations

import hashlib
import math
import platform
import random
import re
import struct
import threading
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from memora.config import Settings
from memora.ids import new_id

MINILM_REPOSITORY = "sentence-transformers/all-MiniLM-L6-v2"
MINILM_REVISION = "5641a7880f40ebf4035d05e60c5f9b7a9c272c84"
MINILM_X86_ONNX_FILE = "onnx/model_quint8_avx2.onnx"
MINILM_ARM64_ONNX_FILE = "onnx/model_qint8_arm64.onnx"
MINILM_X86_MODEL_ID = "all-MiniLM-L6-v2:int8-avx2:5641a78"
MINILM_ARM64_MODEL_ID = "all-MiniLM-L6-v2:int8-arm64:5641a78"
MINILM_MODEL_SHA256 = {
    "x86_64": "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
    "aarch64": "4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474",
}
MINILM_MAX_FILE_BYTES = 30 * 1024 * 1024
EMBEDDING_DIMENSIONS = 384
MAX_QUERY_CHUNKS = 8
MAX_QUERY_CHUNK_CHARS = 512
MAX_SYNC_SEGMENTS_PER_EPISODE = 8
MAX_SYNC_CLAIMS_PER_EPISODE = 8
MAX_EMBEDDING_TEXT_CHARS = 100_000
MAX_EMBEDDING_BATCH = 16
_BUCKET_TABLES = 8
_BUCKET_BITS = 8


class EmbeddingProvider(Protocol):
    """Minimal protocol for interchangeable local embedding implementations."""

    @property
    def model_id(self) -> str:
        """Stable model/version identifier stored beside every vector."""

    def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        """Return one normalized embedding per input text."""


class SemanticUnavailable(RuntimeError):
    """Raised when optional semantic dependencies or model assets are unavailable."""


def semantic_query_chunks(text: str) -> tuple[str, ...]:
    """Split a noisy paragraph into independently searchable fragments."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("semantic query must be non-empty text")
    fragments: list[str] = []

    def add_unquoted_region(region: str) -> None:
        fragments.extend(
            part.strip()
            for part in re.split(r"(?<=[.!?;])\s+|[\r\n]+", region)
            if part.strip()
        )

    cursor = 0
    for quoted in re.finditer(r'"([^"\r\n]{1,2048})"', text):
        add_unquoted_region(text[cursor:quoted.start()])
        fragments.append(quoted.group(1).strip())
        cursor = quoted.end()
    add_unquoted_region(text[cursor:])

    chunks: list[str] = []
    for fragment in fragments:
        if len(fragment) <= MAX_QUERY_CHUNK_CHARS:
            chunks.append(fragment)
            continue
        words = fragment.split()
        current = ""
        for word in words:
            if len(word) > MAX_QUERY_CHUNK_CHARS:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.extend(
                    word[offset : offset + MAX_QUERY_CHUNK_CHARS]
                    for offset in range(0, len(word), MAX_QUERY_CHUNK_CHARS)
                )
            elif current and len(current) + len(word) + 1 > MAX_QUERY_CHUNK_CHARS:
                chunks.append(current)
                current = word
            else:
                current = f"{current} {word}".strip()
        if current:
            chunks.append(current)
    if not chunks:
        chunks = [text[:MAX_QUERY_CHUNK_CHARS]]
    if len(chunks) > MAX_QUERY_CHUNKS:
        chunks = chunks[: MAX_QUERY_CHUNKS - 1] + [" ".join(chunks[MAX_QUERY_CHUNKS - 1 :])[:MAX_QUERY_CHUNK_CHARS]]
    return tuple(chunks)


def normalize_vector(vector: Sequence[float]) -> tuple[float, ...]:
    if not vector or len(vector) > 4096:
        raise ValueError("embedding vector has an unsupported dimension")
    values: list[float] = []
    norm_squared = 0.0
    for value in vector:
        if isinstance(value, bool):
            raise ValueError("embedding values must be finite numbers")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError("embedding values must be finite numbers")
        values.append(numeric)
        norm_squared += numeric * numeric
    norm = math.sqrt(norm_squared)
    if norm <= 1e-12:
        raise ValueError("embedding vector must have a non-zero norm")
    return tuple(value / norm for value in values)


@lru_cache(maxsize=8)
def _hyperplanes(model_id: str, dimensions: int) -> tuple[tuple[float, ...], ...]:
    seed = int.from_bytes(hashlib.sha256(f"memora-lsh-v1:{model_id}:{dimensions}".encode()).digest()[:8], "big")
    generator = random.Random(seed)
    return tuple(
        tuple(generator.gauss(0.0, 1.0) for _ in range(dimensions))
        for _ in range(_BUCKET_TABLES * _BUCKET_BITS)
    )


def embedding_bucket_keys(vector: Sequence[float], model_id: str) -> tuple[tuple[int, int], ...]:
    """Build eight 8-bit random-projection buckets for bounded ANN candidate lookup."""
    values = normalize_vector(vector)
    planes = _hyperplanes(model_id, len(values))
    keys: list[tuple[int, int]] = []
    for table_id in range(_BUCKET_TABLES):
        bucket = 0
        base = table_id * _BUCKET_BITS
        for bit in range(_BUCKET_BITS):
            plane = planes[base + bit]
            projection = sum(value * weight for value, weight in zip(values, plane, strict=True))
            if projection >= 0.0:
                bucket |= 1 << bit
        keys.append((table_id, bucket))
    return tuple(keys)


def _pack_vector(vector: Sequence[float]) -> bytes:
    values = normalize_vector(vector)
    return struct.pack(f"<{len(values)}f", *values)


def _unpack_vector(payload: bytes, dimensions: int) -> tuple[float, ...]:
    if len(payload) != dimensions * 4:
        raise ValueError("stored embedding has an invalid byte length")
    return struct.unpack(f"<{dimensions}f", payload)


def store_embedding(
    connection: Any,
    *,
    namespace: str,
    model_id: str,
    segment_id: str | None,
    claim_id: str | None,
    vector: Sequence[float],
    created_at: str,
) -> str:
    """Insert or replace a segment/claim vector and its LSH buckets."""
    if (segment_id is None) == (claim_id is None):
        raise ValueError("exactly one of segment_id or claim_id is required")
    normalized = normalize_vector(vector)
    payload = struct.pack(f"<{len(normalized)}f", *normalized)
    if segment_id is not None:
        row = connection.execute(
            "SELECT id FROM memory_embeddings WHERE segment_id = ? AND model_id = ?",
            (segment_id, model_id),
        ).fetchone()
    else:
        row = connection.execute(
            "SELECT id FROM memory_embeddings WHERE claim_id = ? AND model_id = ?",
            (claim_id, model_id),
        ).fetchone()

    if row is None:
        embedding_id = new_id("emb")
        connection.execute(
            """INSERT INTO memory_embeddings
               (id, namespace, model_id, segment_id, claim_id, dimensions, vector, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (embedding_id, namespace, model_id, segment_id, claim_id, len(normalized), payload, created_at),
        )
    else:
        embedding_id = str(row["id"])
        connection.execute(
            """UPDATE memory_embeddings
               SET namespace = ?, dimensions = ?, vector = ?, created_at = ?
               WHERE id = ?""",
            (namespace, len(normalized), payload, created_at, embedding_id),
        )
        connection.execute("DELETE FROM memory_embedding_buckets WHERE embedding_id = ?", (embedding_id,))

    for table_id, bucket in embedding_bucket_keys(normalized, model_id):
        connection.execute(
            """INSERT INTO memory_embedding_buckets
               (embedding_id, namespace, model_id, table_id, bucket)
               VALUES (?, ?, ?, ?, ?)""",
            (embedding_id, namespace, model_id, table_id, bucket),
        )
    return embedding_id


def _model_artifact_for_arch(machine: str | None = None) -> tuple[str, str, str]:
    architecture = (machine or platform.machine()).lower()
    if architecture in {"x86_64", "amd64"}:
        return MINILM_X86_ONNX_FILE, MINILM_X86_MODEL_ID, MINILM_MODEL_SHA256["x86_64"]
    if architecture in {"aarch64", "arm64"}:
        return MINILM_ARM64_ONNX_FILE, MINILM_ARM64_MODEL_ID, MINILM_MODEL_SHA256["aarch64"]
    raise SemanticUnavailable("MiniLM supports x86-64 AVX2 and ARM64 CPUs")


def _download_assets(
    cache_dir: str | Path | None = None,
    *,
    model_file: str,
    expected_sha256: str,
) -> tuple[Path, Path]:
    try:
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SemanticUnavailable("install MEMORA's semantic extra to download the MiniLM model") from exc

    common: dict[str, Any] = {
        "repo_id": MINILM_REPOSITORY,
        "revision": MINILM_REVISION,
    }
    if cache_dir is not None:
        common["cache_dir"] = str(cache_dir)
    try:
        model_path = Path(hf_hub_download(filename=model_file, **common))
        tokenizer_path = Path(hf_hub_download(filename="tokenizer.json", **common))
    except Exception:
        raise SemanticUnavailable("MiniLM model assets could not be downloaded from Hugging Face") from None
    if not model_path.is_file() or model_path.stat().st_size > MINILM_MAX_FILE_BYTES:
        raise SemanticUnavailable("downloaded MiniLM ONNX file is missing or exceeds the 30 MiB limit")
    digest = hashlib.sha256()
    with model_path.open("rb") as model_handle:
        for chunk in iter(lambda: model_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_sha256:
        raise SemanticUnavailable("downloaded MiniLM ONNX file failed SHA-256 verification")
    if not tokenizer_path.is_file() or tokenizer_path.stat().st_size > 10 * 1024 * 1024:
        raise SemanticUnavailable("downloaded MiniLM tokenizer is missing or exceeds the 10 MiB limit")
    return model_path, tokenizer_path


def download_minilm_assets(cache_dir: str | Path | None = None) -> dict[str, str]:
    """Download the platform-specific pinned 23 MB quantized ONNX graph."""
    model_file, model_id, expected_sha256 = _model_artifact_for_arch()
    model_path, tokenizer_path = _download_assets(
        cache_dir, model_file=model_file, expected_sha256=expected_sha256
    )
    return {"model": str(model_path), "tokenizer": str(tokenizer_path), "model_id": model_id}


class MiniLMOnnxEmbedder:
    """CPU-only MiniLM encoder with a small quantized ONNX graph.

    The encoder is intentionally loaded at construction time so callers can
    warm it during process startup rather than paying a cold-load penalty on BC.
    """

    def __init__(
        self,
        *,
        cache_dir: str | Path | None = None,
        max_batch_size: int = 8,
        intra_op_threads: int = 2,
    ) -> None:
        if not 1 <= max_batch_size <= MAX_EMBEDDING_BATCH:
            raise ValueError("max_batch_size must be between 1 and 16")
        if not 1 <= intra_op_threads <= 4:
            raise ValueError("intra_op_threads must be between 1 and 4")
        model_file, model_id, expected_sha256 = _model_artifact_for_arch()
        try:
            import numpy as np  # type: ignore[import-not-found]
            import onnxruntime as ort  # type: ignore[import-not-found]
            from tokenizers import Tokenizer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise SemanticUnavailable("install MEMORA's semantic extra before loading MiniLM") from exc

        model_path, tokenizer_path = _download_assets(
            cache_dir, model_file=model_file, expected_sha256=expected_sha256
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = intra_op_threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_mem_pattern = True
        options.enable_cpu_mem_arena = True
        try:
            session = ort.InferenceSession(
                str(model_path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            tokenizer = Tokenizer.from_file(str(tokenizer_path))
            tokenizer.enable_truncation(max_length=256)
            tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        except Exception:
            raise SemanticUnavailable("MiniLM ONNX runtime initialization failed") from None

        self._np = np
        self._session = session
        self._tokenizer = tokenizer
        self._max_batch_size = max_batch_size
        self._model_id = model_id
        self._lock = threading.Lock()

    @property
    def model_id(self) -> str:
        return self._model_id

    def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        if not texts:
            return []
        if len(texts) > MAX_EMBEDDING_BATCH * 16:
            raise ValueError("embedding request contains too many texts")
        if any(not isinstance(text, str) or not text.strip() or len(text) > MAX_EMBEDDING_TEXT_CHARS for text in texts):
            raise ValueError("embedding texts must be non-empty strings of at most 100000 characters")

        results: list[tuple[float, ...]] = []
        np = self._np
        for start in range(0, len(texts), self._max_batch_size):
            batch = texts[start : start + self._max_batch_size]
            with self._lock:
                encoded = self._tokenizer.encode_batch(list(batch))
                input_ids = np.asarray([item.ids for item in encoded], dtype=np.int64)
                attention_mask = np.asarray([item.attention_mask for item in encoded], dtype=np.int64)
                token_type_ids = np.zeros_like(input_ids)
                hidden = self._session.run(
                    None,
                    {
                        "input_ids": input_ids,
                        "attention_mask": attention_mask,
                        "token_type_ids": token_type_ids,
                    },
                )[0]
            weights = attention_mask[..., None].astype(np.float32)
            pooled = (hidden * weights).sum(axis=1) / np.clip(weights.sum(axis=1), 1e-9, None)
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            normalized = pooled / np.clip(norms, 1e-12, None)
            for vector in normalized:
                results.append(normalize_vector(vector.tolist()))
        return results


def index_episode_embeddings(
    connection: Any,
    settings: Settings,
    episode_id: str,
    embedder: EmbeddingProvider,
    *,
    created_at: str,
    max_segments: int | None = MAX_SYNC_SEGMENTS_PER_EPISODE,
) -> int:
    """Index bounded missing segment vectors; parent deletion cascades the vectors."""
    if connection.in_transaction:
        raise RuntimeError("index_episode_embeddings requires a connection without an open transaction")
    if max_segments is not None and not 1 <= max_segments <= 256:
        raise ValueError("max_segments must be between 1 and 256 or None")
    limit_clause = " LIMIT ?" if max_segments is not None else ""
    parameters: tuple[Any, ...] = (embedder.model_id, episode_id, settings.namespace)
    if max_segments is not None:
        parameters += (max_segments,)
    rows = connection.execute(
        f"""SELECT s.id, s.text
            FROM segments s JOIN episodes ep ON ep.id = s.episode_id
            LEFT JOIN memory_embeddings emb
              ON emb.segment_id = s.id AND emb.model_id = ?
            WHERE s.episode_id = ? AND ep.namespace = ?
              AND ep.content IS NOT NULL AND ep.redaction_id IS NULL AND emb.id IS NULL
            ORDER BY s.idx{limit_clause}""",
        parameters,
    ).fetchall()
    if not rows:
        return 0
    vectors = embedder.embed([str(row["text"]) for row in rows])
    if len(vectors) != len(rows):
        raise ValueError("embedding provider returned the wrong number of vectors")
    connection.execute("BEGIN IMMEDIATE")
    try:
        for row, vector in zip(rows, vectors, strict=True):
            store_embedding(
                connection,
                namespace=settings.namespace,
                model_id=embedder.model_id,
                segment_id=str(row["id"]),
                claim_id=None,
                vector=vector,
                created_at=created_at,
            )
        connection.commit()
    except Exception:
        if connection.in_transaction:
            connection.rollback()
        raise
    return len(rows)


def index_episode_claim_embeddings(
    connection: Any,
    settings: Settings,
    episode_id: str,
    embedder: EmbeddingProvider,
    *,
    created_at: str,
    max_claims: int | None = MAX_SYNC_CLAIMS_PER_EPISODE,
) -> int:
    """Index bounded claim renderings supported by an episode."""
    if connection.in_transaction:
        raise RuntimeError("index_episode_claim_embeddings requires a connection without an open transaction")
    if max_claims is not None and not 1 <= max_claims <= 256:
        raise ValueError("max_claims must be between 1 and 256 or None")
    limit_clause = " LIMIT ?" if max_claims is not None else ""
    parameters: tuple[Any, ...] = (
        embedder.model_id, episode_id, settings.namespace, settings.namespace
    )
    if max_claims is not None:
        parameters += (max_claims,)
    rows = connection.execute(
        f"""SELECT DISTINCT c.id, f.rendering
            FROM claims c
            JOIN claim_evidence ce ON ce.claim_id = c.id
            JOIN claims_fts f ON f.claim_id = c.id
            JOIN episodes ep ON ep.id = ce.episode_id
            LEFT JOIN memory_embeddings emb
              ON emb.claim_id = c.id AND emb.model_id = ?
            WHERE ce.episode_id = ? AND c.namespace = ? AND ep.namespace = ?
              AND ep.content IS NOT NULL AND ep.redaction_id IS NULL AND emb.id IS NULL
            ORDER BY c.id{limit_clause}""",
        parameters,
    ).fetchall()
    if not rows:
        return 0
    vectors = embedder.embed([str(row["rendering"]) for row in rows])
    if len(vectors) != len(rows):
        raise ValueError("embedding provider returned the wrong number of vectors")
    connection.execute("BEGIN IMMEDIATE")
    try:
        for row, vector in zip(rows, vectors, strict=True):
            store_embedding(
                connection,
                namespace=settings.namespace,
                model_id=embedder.model_id,
                segment_id=None,
                claim_id=str(row["id"]),
                vector=vector,
                created_at=created_at,
            )
        connection.commit()
    except Exception:
        if connection.in_transaction:
            connection.rollback()
        raise
    return len(rows)


def index_all_missing_embeddings(
    connection: Any,
    settings: Settings,
    embedder: EmbeddingProvider,
    *,
    created_at: str,
    episode_limit: int = 1_000,
) -> dict[str, int]:
    if isinstance(episode_limit, bool) or not 1 <= episode_limit <= 20_000:
        raise ValueError("episode_limit must be between 1 and 20000")
    rows = connection.execute(
        """SELECT DISTINCT ep.id
           FROM episodes ep JOIN segments s ON s.episode_id = ep.id
           WHERE ep.namespace = ? AND ep.content IS NOT NULL AND ep.redaction_id IS NULL
           ORDER BY ep.ingested_at, ep.id LIMIT ?""",
        (settings.namespace, episode_limit),
    ).fetchall()
    segments = 0
    claims = 0
    for row in rows:
        episode_id = str(row["id"])
        segments += index_episode_embeddings(
            connection, settings, episode_id, embedder, created_at=created_at,
            max_segments=None,
        )
        claims += index_episode_claim_embeddings(
            connection, settings, episode_id, embedder, created_at=created_at,
            max_claims=None,
        )
    return {"episodes_scanned": len(rows), "segments_indexed": segments, "claims_indexed": claims}


def semantic_candidates(
    connection: Any,
    *,
    namespace: str,
    model_id: str,
    query_vector: Sequence[float],
    candidate_limit: int = 300,
) -> tuple[list[tuple[str, float]], list[tuple[str, float]], bool]:
    """Find bounded LSH candidates and exact-rerank them by cosine similarity."""
    query = normalize_vector(query_vector)
    keys = embedding_bucket_keys(query, model_id)
    # Probe the exact 8-bit signature and its 8 one-bit neighbors per table.
    # This materially improves recall for near vectors while keeping candidates bounded.
    predicates = " OR ".join("(b.table_id = ? AND b.bucket = ?)" for _ in range(_BUCKET_TABLES * 9))
    parameters: list[Any] = [namespace, model_id]
    for table_id, bucket in keys:
        probes = (bucket, *(bucket ^ (1 << bit) for bit in range(_BUCKET_BITS)))
        for probe in probes:
            parameters.extend((table_id, probe))
    parameters.append(candidate_limit + 1)
    rows = connection.execute(
        f"""SELECT e.id, e.segment_id, e.claim_id, e.dimensions, e.vector,
                   COUNT(*) AS matched_buckets
            FROM memory_embeddings e
            JOIN memory_embedding_buckets b ON b.embedding_id = e.id
            WHERE e.namespace = ? AND e.model_id = ? AND ({predicates})
            GROUP BY e.id, e.segment_id, e.claim_id, e.dimensions, e.vector
            ORDER BY matched_buckets DESC, e.id LIMIT ?""",
        tuple(parameters),
    ).fetchall()
    truncated = len(rows) > candidate_limit
    segment_scores: list[tuple[str, float]] = []
    claim_scores: list[tuple[str, float]] = []
    for row in rows[:candidate_limit]:
        dimensions = int(row["dimensions"])
        if dimensions != len(query):
            continue
        vector = _unpack_vector(bytes(row["vector"]), dimensions)
        similarity = sum(left * right for left, right in zip(query, vector, strict=True))
        score = max(-1.0, min(1.0, similarity))
        if row["segment_id"] is not None:
            segment_scores.append((str(row["segment_id"]), score))
        elif row["claim_id"] is not None:
            claim_scores.append((str(row["claim_id"]), score))
    segment_scores.sort(key=lambda item: (-item[1], item[0]))
    claim_scores.sort(key=lambda item: (-item[1], item[0]))
    return segment_scores[:candidate_limit], claim_scores[:candidate_limit], truncated
