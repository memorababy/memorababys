# Decision 0003: text ingest boundary

**Status:** accepted for Milestone 2.

## Decision

The first ingest service stores text supplied by the caller; it does not infer facts, entities or relationships. It preserves the original episode exactly, creates contiguous segments with exact character offsets, and records one queued extraction run for a future extractor.

The initial HTTP surface is:

- `POST /v1/ingest`: store a synthetic text episode.
- `GET /v1/episodes/{episode_id}`: fetch an episode and its stored segments inside the active namespace.
- `GET /health`: check the database integrity state.

## Safety and consistency

- Only synthetic examples are accepted. The existing SQLite trigger remains authoritative.
- Every write is one `BEGIN IMMEDIATE` transaction. A failure rolls back the episode, source, origin, segments, FTS rows and extraction run together.
- An optional idempotency key is stored only as a SHA-256 hash. Repeating the same payload returns the original episode; reusing the key with a different payload returns a conflict.
- Source and origin reuse requires explicit external references. A matching name alone is never used to merge identities.
- New origins begin with caller-asserted `unconfirmed` independence.
- Segment offsets are half-open character ranges `[start_char, end_char)`; concatenating segments reproduces the exact original text.
- The API does not accept a caller-selected data class. Episodes are stored as synthetic, and the database also rejects real records.

## Deliberately deferred

This decision does not implement language understanding, claim extraction, embeddings, semantic retrieval, redaction execution or real-data support.
