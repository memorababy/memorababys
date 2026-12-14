#!/usr/bin/env python3
"""Reproducible synthetic ingest/extraction/retrieval benchmark for MEMORA.

This benchmark never uses an external model or real user data. It measures the
storage/retrieval foundation with caller-supplied synthetic structured claims.
Run from the repository root:
    python benchmarks/bench_pipeline.py --episodes 1000 --queries 100
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from benchmarks.bench_memory import process_memory_metrics_mb  # noqa: E402
from memora import __version__  # noqa: E402
from memora.claims import store_extraction  # noqa: E402
from memora.config import Settings  # noqa: E402
from memora.ingest import ingest_text  # noqa: E402
from memora.retrieve import retrieve_text  # noqa: E402
from memora.startup import initialize  # noqa: E402
from memora.storage.db import connect  # noqa: E402
from memora.storage.integrity import check_database  # noqa: E402


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def make_episode(index: int) -> tuple[str, dict[str, object], str]:
    subject_name = f"Subject {index:05d}"
    organisation_index = index % 20
    organisation_name = f"Org {organisation_index:02d}"
    preference = f"item{index % 37:02d}"
    text = f"{subject_name} works for {organisation_name} and prefers {preference}."

    subject_start = text.index(subject_name)
    organisation_start = text.index(organisation_name)
    payload: dict[str, object] = {
        "extractor_name": "synthetic-benchmark",
        "extractor_version": "1",
        "entities": [
            {
                "ref": "subject",
                "entity_type": "person",
                "name": subject_name,
                "identifier": {"scheme": "benchmark.subject", "value": f"subject-{index:05d}"},
                "mentions": [{
                    "start_char": subject_start,
                    "end_char": subject_start + len(subject_name),
                    "confidence": 1.0,
                }],
            },
            {
                "ref": "organisation",
                "entity_type": "organisation",
                "name": organisation_name,
                "identifier": {
                    "scheme": "benchmark.organisation",
                    "value": f"organisation-{organisation_index:02d}",
                },
                "mentions": [{
                    "start_char": organisation_start,
                    "end_char": organisation_start + len(organisation_name),
                    "confidence": 1.0,
                }],
            },
        ],
        "claims": [{
            "subject_ref": "subject",
            "predicate_id": "works_for",
            "object_entity_ref": "organisation",
            "evidence": [{
                "start_char": 0,
                "end_char": len(text),
                "quote": text,
                "mode": "stated",
                "extraction_confidence": 1.0,
                "attributions": [{"entity_ref": "subject", "act": "said"}],
            }],
        }],
    }
    return text, payload, subject_name


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MEMORA synthetic pipeline benchmark")
    parser.add_argument("--episodes", type=int, default=1_000)
    parser.add_argument("--queries", type=int, default=100)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not 1 <= args.episodes <= 20_000:
        raise SystemExit("--episodes must be between 1 and 20000")
    if not 1 <= args.queries <= 5_000:
        raise SystemExit("--queries must be between 1 and 5000")

    rss_before, peak_before = process_memory_metrics_mb()
    with tempfile.TemporaryDirectory(prefix="memora-benchmark-") as temp_dir:
        db_path = Path(temp_dir) / "benchmark.sqlite3"
        settings = Settings(database_path=db_path)
        initialize(db_path, settings)

        ingest_started = time.perf_counter()
        extraction_seconds = 0.0
        episode_ids: list[str] = []
        with connect(db_path, settings) as connection:
            for index in range(args.episodes):
                text, payload, _ = make_episode(index)
                ingested = ingest_text(
                    connection,
                    settings,
                    text,
                    source_kind="benchmark",
                    source_external_ref="synthetic-benchmark-source",
                    source_name="Synthetic benchmark",
                    origin_external_ref="synthetic-benchmark-origin",
                    caller_id="benchmark",
                    idempotency_key=f"synthetic-benchmark-{index:05d}",
                )
                episode_ids.append(ingested.episode_id)
                extraction_started = time.perf_counter()
                store_extraction(connection, settings, ingested.episode_id, payload)
                extraction_seconds += time.perf_counter() - extraction_started
            ingest_seconds = time.perf_counter() - ingest_started

            query_seconds: list[float] = []
            for query_index in range(args.queries):
                episode_index = (query_index * 997) % args.episodes
                _, _, subject_name = make_episode(episode_index)
                started = time.perf_counter()
                result = retrieve_text(connection, settings, subject_name, limit=5, max_hops=1)
                query_seconds.append(time.perf_counter() - started)
                if episode_ids[episode_index] not in {item.episode_id for item in result.episodes}:
                    raise RuntimeError("retrieval benchmark failed to find its expected episode")

            integrity = check_database(connection)
            checkpoint = connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            if not integrity.ok:
                raise RuntimeError("database integrity failed: " + ",".join(integrity.problems))

        rss_after, peak_after = process_memory_metrics_mb()
        database_bytes = db_path.stat().st_size
        ingest_rate = args.episodes / ingest_seconds if ingest_seconds else 0.0
        extraction_rate = args.episodes / extraction_seconds if extraction_seconds else 0.0
        output = {
            "benchmark": "synthetic_ingest_claims_retrieval",
            "memora_version": __version__,
            "python": sys.version.split()[0],
            "episodes": args.episodes,
            "queries": args.queries,
            "ingest_seconds": round(ingest_seconds, 4),
            "episodes_per_second": round(ingest_rate, 2),
            "claim_extraction_store_seconds": round(extraction_seconds, 4),
            "claim_extractions_per_second": round(extraction_rate, 2),
            "retrieval_p50_ms": round(percentile(query_seconds, 0.50) * 1000, 3),
            "retrieval_p95_ms": round(percentile(query_seconds, 0.95) * 1000, 3),
            "database_bytes": database_bytes,
            "rss_before_mb": round(rss_before, 2),
            "rss_after_mb": round(rss_after, 2),
            "peak_rss_mb": round(max(peak_before, peak_after), 2),
            "integrity_ok": integrity.ok,
            "wal_checkpoint": list(checkpoint) if checkpoint is not None else None,
            "note": "Synthetic-only, hardware-specific benchmark; compare results on the target machine.",
        }
        print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
