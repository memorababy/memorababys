# MEMORA architecture baseline

**Baseline:** Revision 3, dated 14 December 2026, plus two implementation clarifications adopted for Milestone 1.

## Purpose

MEMORA is a standalone memory component for other AI systems. The intended external operations are:

- `INGEST`: preserve an incoming item and, when an extractor is available, store the claims it supplies with evidence and provenance.
- `RETRIEVE`: return relevant episodes and connected claims with source context, attribution, time and uncertainty.

The long-term goal is independent extraction from arbitrary text. The first release is deliberately only the storage and retrieval foundation; it does not pretend to understand text by itself.

## Core memory records

- **Source:** where MEMORA received an item (chat, document, note, and so on).
- **Origin:** where the information first came from. Copies can share one origin.
- **Episode:** original text preserved exactly as received.
- **Segment:** a text slice used for search.
- **Entity:** a person, place, organisation, event or other thing.
- **Mention:** a span in an episode that names an entity.
- **Claim:** a structured statement about a subject, predicate and object, with polarity and validity time.
- **Evidence:** the exact source span supporting a claim, with extractor, attribution and assertion mode.
- **Links:** explicit history or derivation connections between claims, plus explicit identity and origin decisions.

## Non-negotiable rules

1. Claims and evidence retain exact provenance. A quote must match the original text at its character offsets; spans are rejected, never repaired.
2. Historical claims are not overwritten. A replacement is a new claim with an explicit `supersedes` link supported by evidence.
3. Speaker, reporter chain, subject and assertion mode are separate. For multi-speaker text, the caller supplies the speaker for each evidence item; MEMORA does not guess it in v0.
4. Names alone never merge entities. Reuse requires a caller-provided entity ID, a unique identifier, or an explicit identity decision.
5. Origin independence is **caller-confirmed and unverified by MEMORA**. Repeated copies do not create independent support automatically.
6. Extraction confidence, evidence strength and uncertainty remain separate signals.
7. Unknown time remains unknown. It is not silently filled from nearby claims.
8. Unexpected ingest failures roll back the entire request. A malformed individual claim may be rejected while the original episode and other valid claims are committed.
9. Real data is refused until redaction is implemented, tested and explicitly approved.
10. Logs and error messages contain codes and IDs, not submitted text, names or quotes.

## Storage and search

- Python 3.11+ and SQLite 3.37+ with FTS5.
- One database file with namespace isolation.
- Standard-library `sqlite3` and numbered SQL migrations.
- SQLite full-text search over segments, claim renderings and entity aliases. Search channels are fused with deterministic Reciprocal Rank Fusion; graph expansion follows only explicit `same_as`, `derived_from` and `supersedes` links, with a hard depth/candidate limit.
- The lexical retriever is not semantic search. Neural embeddings and extraction adapters remain replaceable and deferred.
- Embeddings and neural adapters are deferred until benchmarks demonstrate a need.
- SQLite is embedded in the MEMORA process; there is no separate database service.

## Decisions added after Revision 3

### Origin decision history

The current origin-independence status must be derived from an append-only `origin_decisions` history, not a mutable field on `origins`. Every decision records the caller/operator and time. A later decision can correct an earlier one without erasing it. The latest decision is the current caller assertion; it is not a fact independently verified by MEMORA.

### Source redaction guards

The `sources` table can contain sensitive names, external references and metadata. Those fields may only be cleared during an explicitly approved redaction. Direct source updates and deletes are rejected by SQLite triggers. The source row remains as a minimal tombstone for referential integrity.

## Resource targets

- Total MEMORA process peak RSS: at most 1,000 MB, including any future in-process model runtime, tokenizer, weights and inference buffers. The synthetic pipeline benchmark reports observed RSS; acceptance must be repeated on the target laptop.
- Milestone 1 foundation target: at most 200 MB, measured rather than assumed.
- One server worker and at most four in-flight database requests per process are initial constraints. The API enforces this with a non-blocking admission semaphore and returns HTTP 503 with a stable capacity error when saturated.
- OS memory and the caller's separate AI process are outside MEMORA's 1 GB accounting boundary.

## Milestones

1. **Foundation:** skeleton, config, IDs, clock, guarded migrations, startup/integrity checks and an initial RAM baseline.
2. **Store text:** episode ingestion, segmentation, idempotency, queued extraction runs and initial API routes.
3. **Claims on ingest:** caller-supplied claims, attribution, conservative identity, origins and evidence. The initial implementation validates structured outputs supplied by a client; it does not infer them from text.
4. **Retrieve:** lexical indexed search, entity-name lookup, bounded explicit-link expansion, rank fusion, evidence return and occurrence-time filters.
5. **Redaction:** two-phase plan/approval, dependency-aware scrubbing, integrity verification and external hash-chained backup-ledger replay. Real data remains blocked until a separate privacy/operations review.
6. **Measure and harden:** bounded API concurrency, metadata/memory limits, synthetic load benchmarks, regression checks and release documentation.
7. **External extractor adapter:** provider-neutral model contract, exact-span validation, per-instance cooldown pool and configurable provider injection. Neural model selection/training remains separate.
8. **Evaluate / distill:** synthetic gold set, extraction metrics, teacher-output validation, and a compact-student evaluation harness before selecting model weights.

Only synthetic invented data may be used until the real-data gate is signed off.
