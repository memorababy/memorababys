# MEMORA architecture baseline

**Baseline:** Revision 3, dated 14 December 2026, plus two implementation clarifications adopted for Milestone 1.

## Purpose

MEMORA is a standalone memory component for other AI systems. The intended external operations are:

- `INGEST`: preserve an incoming item and, when an extractor is available, store the claims it supplies with evidence and provenance.
- `RETRIEVE`: return relevant episodes and connected claims with source context, attribution, time and uncertainty.

The long-term goal is independent extraction from arbitrary text. The current release provides the storage, retrieval, validation and provider-integration foundation plus experimental CPU-only student baselines for entity spans (Phase 3A) and source-template relations (Phase 3B). These are feasibility baselines, not production extractors. Structured proposals remain provenance-bound and are not treated as model-independent facts.

## Core memory records

- **Source:** where MEMORA received an item (chat, document, note, and so on).
- **Origin:** where the information first came from. Copies can share one origin.
- **Episode:** original text preserved exactly as received.
- **Segment:** a text slice used for search.
- **Entity:** a person, place, organisation, event or other thing.
- **Mention:** a span in an episode that names an entity.
- **Claim:** a structured statement about a subject, predicate and object, with polarity and validity time.
- **Evidence:** the exact source span supporting a claim, with extractor, attribution and assertion mode.
- **Links:** explicit history/derivation connections, deterministic contextual claim associations, identity decisions and origin decisions.
- **Embeddings:** optional model-versioned vectors attached to segments and claims. They are derived data and cascade with their source records.

## Non-negotiable rules

1. Claims and evidence retain exact provenance. A quote must match the original text at its character offsets; spans are rejected, never repaired.
2. Historical claims are not overwritten. A replacement is a new claim with an explicit `supersedes` link supported by evidence.
3. Speaker, reporter chain, subject and assertion mode are separate. For multi-speaker text, the caller supplies the speaker for each evidence item; MEMORA does not guess it in v0.
4. Names alone never merge entities. Reuse requires a caller-provided entity ID, a unique identifier, or an explicit identity decision.
5. Origin independence is **caller-confirmed and unverified by MEMORA**. Repeated copies do not create independent support automatically.
6. Extraction confidence, evidence strength and uncertainty remain separate signals.
7. Unknown time remains unknown. It is not silently filled from nearby claims.
8. Unexpected ingest failures roll back the entire request. A malformed individual claim may be rejected while the original episode and other valid claims are committed.
9. Real data remains refused until the privacy/operations gate is explicitly approved. Redaction and backup-ledger replay are implemented, but the runtime remains synthetic-only.
10. Logs and error messages contain codes and IDs, not submitted text, names or quotes.

## Storage and search

- Python 3.11+ and SQLite 3.37+ with FTS5.
- One database file with namespace isolation.
- Standard-library `sqlite3`, WAL mode, private database/sidecar paths, and numbered SQL migrations whose applied SQL is SHA-256 checked for drift.
- SQLite full-text search over segments, claim renderings and entity aliases. Search channels are fused with deterministic Reciprocal Rank Fusion.
- Optional semantic search uses a quantized 384-dimensional MiniLM ONNX encoder, eight indexed random-projection buckets per vector, neighbor-bucket probing and cosine reranking of bounded candidates.
- Paragraph queries are split into at most eight sentence/quote fragments and embedded independently before candidates are combined.
- Typed associations connect claims sharing resolved entity IDs. They are contextual edges, not identity merges.
- Semantic vectors are replaceable derived data; SQLite remains the source of truth. Lexical retrieval works without the model.
- SQLite is embedded in the MEMORA process; there is no separate database service.
- The HTTP API rejects bodies larger than 5 MiB, counts streamed bodies, and bounds concurrent request buffering. Provider inference uses separate bounded capacity and does not hold a database connection while a provider waits or runs.

## Implementation status

The foundation milestones below are implemented in `main` and covered by the Python 3.11–3.14 CI matrix plus the synthetic pipeline benchmark:

- Storage, migrations, startup checks, text ingestion, idempotency and provenance.
- Structured claim/evidence validation, exact offsets, attribution, temporal precision and interval ordering.
- Hybrid lexical retrieval, optional semantic retrieval, typed association expansion, evidence return and occurrence-time filters.
- Combined `BC` operation persists the new paragraph first, then retrieves related memories from the updated state, with optional extraction and bounded semantic indexing.
- Two-person redaction planning/approval, SQLite secure deletion, WAL truncation finalization, and hash-chained ledger replay for backups.
- Verified no-clobber backups/restores, retention pruning, strict API authentication, request-size/concurrency limits, and provider-neutral extraction adapters.
- Signed teacher review, accepted-only train/validation/test export, leakage checks and student-evaluation metrics.

The GPT teacher prompt/import workflow is implemented. The prompt builder supports bounded `--offset` pagination and skips tasks already imported by the same teacher version, allowing a cumulative import. Five GPT-6 candidate batches in `training/teacher_runs/batch-001/` through `batch-005/` cover all 50 synthetic records (30 train, 10 validation, 10 test). The sequential import script and integration tests verify exact manifest/task binding, source hashes and evidence spans, and that imports preserve all 50 records as `proposed`. The `teacher-data-export-candidates` command exports only imported GPT-6 targets with `supervision_source=teacher_generated` and explicit teacher identity/version. This is a separate distillation-data lane, not human-signed gold data; validation scores measure teacher agreement rather than objective factual accuracy. The teacher prompt/import path does not call a remote model API. CI builds the five-batch dataset, exports all three teacher splits and publishes `gpt6-teacher-distillation-data`. Separate CI jobs train the Phase 3A entity student and Phase 3B cue/template relation/claim student on the 30 train rows; Phase 3B evaluates both relation-isolated and end-to-end Phase 3A+3B predictions on the 10 validation rows. Neither job reads the 10-record test export.

Phase 3A now provides a CPU-only averaged-perceptron entity-span student (`src/memora/student.py`) and a local `ExtractionProvider` adapter. It trains on the 30 GPT-6 train exports, reports exact-span and typed-span agreement on the 10 validation exports, and leaves the 10 test examples untouched. The model emits entities only and abstains on claims, predicates, attribution, polarity, evidence and time. Training validates source hashes and teacher provenance and rejects train/validation group leakage. The CI job publishes the model and validation report as `gpt6-entity-student-phase3a`. These numbers describe teacher agreement only; there are still zero human-signed accepted labels and no independently verified ground truth. Phase 3B now adds a separate conservative relation/claim baseline, described below; it does not replace the Phase 3A fallback.

Phase 3B adds a source-anchored relation/claim student in `src/memora/claim_student.py`. It combines train-derived cue-family heads for registered entity-object predicates with an exact normalized-template fallback. It also uses bounded source-cue mention proposals for explicit participation objects, locative arguments, possessive objects and reported document/agent roles; it does not resolve pronouns or merge same-name entities. Literal `has_attribute` values are source-extractive and preserve modal wording and negation. Predicate/object kind, assertion mode, polarity, hedging, attribution roles and temporal fields remain separate decisions. Conflicting mandatory heads suppress a claim; ambiguous time heads suppress only uncertain time. Exact quote spans are checked against the original source before storage. Questions and ambiguous pronouns abstain rather than being resolved by guesswork.

Phase 3B evaluation is validation-only and reports both relation-isolated metrics (teacher entity spans supplied only to isolate the relation heads) and end-to-end local-provider metrics (Phase 3A entity predictions followed by Phase 3B). For end-to-end scoring, teacher refs are used only after prediction and only align through unique exact source-span matches; unmatched refs count as errors. The test export is not loaded by the trainer, evaluator or Phase 3B CI. On the 10 teacher-generated validation examples, end-to-end entity mention span F1 is 1.00 (23 TP, 0 FP, 0 FN), typed-span F1 is 0.9565 (22 TP, 1 FP, 1 FN), entity-object relation F1 is 1.00 (2 TP, 0 FP, 0 FN), literal claim-core F1 is 1.00 (4 TP, 0 FP, 0 FN), and literal full-value structure F1 is 0.75 (3 TP, 1 FP, 1 FN). Exact literal text matched 3 of 4 because the student preserves source wording rather than resolving one pronoun paraphrase. All six emitted claims passed exact source-quote checks; three ambiguous-pronoun and two question examples abstained. The fixed extraction-confidence field remains uncalibrated. `LocalRelationStudentProvider` is explicit opt-in and not selected by the default API; the Phase 3A fallback and configured DeepSeek path remain unchanged. All 50 annotations are unsigned GPT-generated proposals, so scores are teacher agreement, not human-gold or factual accuracy. Human-signed accepted labels remain zero.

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

1. **Foundation — complete:** configuration, IDs, clock, guarded/checksummed migrations, startup/integrity checks and measured RAM baseline.
2. **Store text — complete:** episode ingestion, segmentation, idempotency, queued extraction runs and authenticated API routes.
3. **Claims on ingest — complete:** caller-supplied claims, attribution, conservative identity, origins and exact evidence. Structured proposals are validated; no bundled model infers them.
4. **Retrieve — complete:** lexical indexed search, entity-name lookup, bounded explicit-link expansion, deterministic rank fusion, evidence return and occurrence-time filters.
5. **Redaction — implemented:** two-phase plan/approval, dependency-aware scrubbing, secure-delete/WAL finalization, integrity verification and external hash-chained backup-ledger replay. Real data remains blocked pending explicit approval.
6. **Measure and harden — implemented:** bounded API concurrency and request bodies, metadata/memory limits, synthetic load benchmarks, regression checks, backups, recovery and release documentation.
7. **External extractor adapter — implemented:** provider-neutral contract, strict JSON validation, exact-span validation, per-instance cooldown pool and configurable provider injection.
8. **Associative/semantic retrieval — implemented in this feature:** deterministic claim associations, model-versioned vector storage, indexed LSH candidate generation and optional quantized MiniLM.
9. **Combined BC operation — implemented in this feature:** ingest-first, paragraph-level retrieval over the updated memory state, with optional extraction. The just-ingested episode is eligible for retrieval. The extractor and learned retrieval ranker still require model/data work.

## Portable state and operation contract

The caller-owned state API is exposed separately from the server-managed database routes:

- `retrieve(text, database_state)` requires a supplied, valid SQLite state containing at least one episode in the selected namespace. Missing state or an empty memory database is an error; MEMORA does not invent a search corpus.
- `ingest(text, database_state?)` restores the supplied state when present. When omitted, MEMORA creates a fresh database. It stores the text and returns the updated state.
- `wrapped(text, database_state?)` (`POST /v1/state/wrapped`, also aliased as `/v1/state/bc`) with text only creates a database, ingests and returns the database state. When state is supplied, it ingests first, then retrieves from the updated database and returns the updated state plus related context.

The transfer representation is an opaque base64-encoded SQLite database image, not raw SQL. MEMORA validates SQLite integrity, migration checksums and application invariants before operating on a supplied image. The portable image is size-bounded and contains the full database contents, so it must be handled as sensitive memory data. The separate `/v1/*` endpoints continue to use the service's configured persistent database.

Only synthetic invented data may be used until the real-data gate is signed off.
