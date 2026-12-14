# MEMORA

**MEMORA is a lightweight, provenance-first memory engine for AI applications.** Its intended public interface has two operations: `INGEST` and `RETRIEVE`. The long-term goal is to understand incoming text, preserve what was said and by whom, connect related memories, and return relevant context with source evidence and uncertainty.

## Current status

The **Milestone 1 foundation** has been merged into `main`.

Milestone 2 has been merged: synthetic text can be stored and read back. The first part of **Milestone 3: Claims on ingest** is being developed on a separate branch. It adds:

- A deterministic text-ingest library function.
- Exact, contiguous text segments with character offsets.
- SHA-256 content and idempotency-key hashes.
- A queued extraction-run record for future model or caller output.
- Initial HTTP routes for ingesting and reading back synthetic episodes.
- Tests for transaction safety, idempotency, namespace isolation and exact text preservation.

The claims endpoint accepts structured extraction supplied by the caller and validates evidence offsets, attribution chains and entity references. A first deterministic retrieval endpoint combines lexical full-text search, Reciprocal Rank Fusion and bounded traversal of explicit entity/claim links. It is not semantic search and does **not** understand arbitrary text or include a neural model.

## Requirements

- Python 3.11 or newer.
- SQLite 3.37 or newer with FTS5 enabled.

## Setup

```bash
python -m venv .venv
```

Activate the environment, then install the project:

```bash
# Windows PowerShell
.venv\\Scripts\\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -e ".[dev]"
```

Initialize a local database (it creates `data/memora.sqlite3`):

```bash
memora init-db
```

Run the integrity checker and tests:

```bash
memora check
pytest
```

Start the local HTTP API:

```bash
uvicorn memora.api.app:app --reload
```

The initial routes are:

- `GET /health` — database integrity status.
- `POST /v1/ingest` — store one synthetic text episode.
- `GET /v1/episodes/{episode_id}` — return the original episode and its segments.
- `POST /v1/episodes/{episode_id}/extractions` — validate and store caller-supplied entities, claims and evidence.
- `POST /v1/retrieve` — return lexical episode/claim matches with source evidence and bounded explicit-link expansion.

## Safety during development

- Use invented **synthetic** examples only. The database rejects records labelled `real`.
- Never put API keys, WebSocket addresses containing credentials, private conversations, or personal memory databases in this public repository.
- Local databases, environment files, model weights and generated datasets are excluded by `.gitignore`.
- Do not remove the synthetic-only database guard until redaction is implemented, tested and explicitly reviewed.

## Architecture

See [the architecture baseline](docs/architecture.md). The original text is preserved as an episode; later extracted claims must retain exact evidence spans, attribution, origin and time. New claims extend history rather than overwriting it. Search and neural capabilities are replaceable adapters.
