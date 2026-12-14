# MEMORA

**MEMORA is a lightweight, provenance-first memory engine for AI applications.** Its intended public interface has two operations: `INGEST` and `RETRIEVE`. The long-term goal is to understand incoming text, preserve what was said and by whom, connect related memories, and return relevant context with source evidence and uncertainty.

## Current status

Milestones 1–4 have been merged into `main`: the foundation, synthetic text storage, validated caller-supplied claims/evidence, and bounded lexical retrieval.

Milestone 5 redaction is merged: plans are reviewed and hash-bound, a different operator approves execution, and a privacy-minimized ledger can replay deletions to backups. Milestone 6 is hardening the runtime and adding repeatable synthetic performance benchmarks. The existing ingest and claim APIs still accept synthetic test data only; no neural extraction or semantic embedding model is included yet.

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
python benchmarks/bench_pipeline.py --episodes 1000 --queries 100
```

Start the local HTTP API:

```bash
uvicorn memora.api.app:app --reload
```

The current HTTP routes are:

- `GET /health` — database integrity status.
- `POST /v1/ingest` — store one synthetic text episode.
- `GET /v1/episodes/{episode_id}` — return the original episode and its segments.
- `POST /v1/episodes/{episode_id}/extractions` — validate and store caller-supplied entities, claims and evidence.
- `POST /v1/episodes/{episode_id}/extract` — call an injected provider adapter; returns 503 if no provider is configured.

See [the synthetic extractor evaluation guide](docs/extraction-evaluation.md) for the golden set and quality metrics.
- `POST /v1/retrieve` — return lexical episode/claim matches with source evidence and bounded explicit-link expansion.
- `POST /v1/redactions` — create a non-destructive redaction plan and return its review hash/counts.
- `POST /v1/redactions/{redaction_id}/execute` — execute only the exact approved plan, approved by a different operator than the requester.

## Safety during development

- Use invented **synthetic** examples only. The database rejects records labelled `real`.
- Never put API keys, WebSocket addresses containing credentials, private conversations, or personal memory databases in this public repository.
- Local databases, environment files, model weights and generated datasets are excluded by `.gitignore`.
- The public HTTP API limits each process to at most four concurrent database requests by default. A saturated process returns HTTP 503 rather than queuing unlimited work.
- Text episodes are capped at 100,000 characters; source metadata is capped at 64 KiB; structured extraction payloads are capped at 4 MiB.
- Do not remove the synthetic-only database guard until redaction, real-backup replay, extraction coverage and retention operations have been separately reviewed and approved.

## Architecture

See [the architecture baseline](docs/architecture.md). The original text is preserved as an episode; later extracted claims must retain exact evidence spans, attribution, origin and time. New claims extend history rather than overwriting it. Search and neural capabilities are replaceable adapters.

## Redaction operations

The first executable redaction release supports episode, source, origin and entity targets. It is deliberately two-step:

1. Create and review a plan. The response includes affected-row counts and a SHA-256 plan digest, but never source text.
2. Approve execution by sending the exact digest and an opaque approver ID. If underlying rows changed after planning, execution refuses and the plan must be recreated.

The CLI supports `redaction-export-ledger` and `redaction-replay-ledger`. The JSONL ledger contains opaque IDs, reason codes, timestamps and hashes, not memory text, evidence quotes or names. Its hash chain detects accidental corruption but is not a digital signature; keep the ledger in separately protected storage and backups. Replay validates the full ledger before changing data.

**Important:** this repository still accepts synthetic data only. Entity redaction follows explicit `same_as` edges and recorded mention/name/identifier/claim/attribution references; it cannot discover mentions that an extractor never recorded. Do not use real personal data until the redaction workflow, coverage assumptions, backup-retention policy and restore/replay process have been separately reviewed.
