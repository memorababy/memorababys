# MEMORA

**MEMORA is a lightweight, provenance-first memory engine for AI applications.** Its intended public interface has two operations: `INGEST` and `RETRIEVE`. The long-term goal is to understand incoming text, preserve what was said and by whom, connect related memories, and return relevant context with source evidence and uncertainty.

## Current status

Milestones 1–5 are merged into `main`: the foundation, synthetic text storage, validated caller-supplied claims/evidence, bounded lexical retrieval, and two-phase redaction with a privacy-minimized replay ledger.

The current system still accepts synthetic data only. It includes no neural extraction or semantic embedding model. The current hardening branch adds authenticated operator identities to the destructive redaction API and CLI.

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

The current HTTP routes are:

- `GET /health` — database integrity status.
- `POST /v1/ingest` — store one synthetic text episode.
- `GET /v1/episodes/{episode_id}` — return the original episode and its segments.
- `POST /v1/episodes/{episode_id}/extractions` — validate and store caller-supplied entities, claims and evidence.
- `POST /v1/retrieve` — return lexical episode/claim matches with source evidence and bounded explicit-link expansion.
- `POST /v1/redactions` — create a non-destructive redaction plan. The requester identity is derived from an operator bearer token.
- `POST /v1/redactions/{redaction_id}/execute` — execute only the exact approved plan, authenticated as a different configured operator.

## Safety during development

- Use invented **synthetic** examples only. The database rejects records labelled `real`.
- Never put API keys, WebSocket addresses containing credentials, private conversations, or personal memory databases in this public repository.
- Local databases, environment files, model weights and generated datasets are excluded by `.gitignore`.
- Do not remove the synthetic-only database guard until redaction is implemented, tested and explicitly reviewed.

## Architecture

See [the architecture baseline](docs/architecture.md). The original text is preserved as an episode; later extracted claims must retain exact evidence spans, attribution, origin and time. New claims extend history rather than overwriting them. Search and neural capabilities are replaceable adapters.

## Redaction operations

The two-step redaction process is:

1. Create and review a plan. The response includes affected-row counts and a SHA-256 plan digest, but never source text.
2. Approve execution using the exact digest and a different authenticated operator. Operator identities come from server-side token configuration, not values submitted in JSON.

Configure at least two independently controlled operator credentials through the `MEMORA_REDACTION_OPERATOR_TOKENS` environment variable. Its value is a JSON object mapping opaque operator IDs to long, unique bearer tokens (at least 32 characters), for example:

```bash
export MEMORA_REDACTION_OPERATOR_TOKENS='{"operator-a":"replace-with-a-long-random-secret-a","operator-b":"replace-with-a-long-random-secret-b"}'
```

Send the relevant token in the HTTP `Authorization: Bearer <token>` header. With no tokens configured, both redaction API routes return `503` and remain disabled. A token is mapped to exactly one operator identity; the request body cannot choose or impersonate that identity. Store the two credentials separately and restrict access to the process environment and deployment host. If one person can read both secrets, the application cannot guarantee independent human approval.

The local CLI also prompts for the operator token without echoing it. It derives the same trusted identity from the configured token map; operator names cannot be supplied as command-line arguments. Protect shell access, database files, backups and the host. The API bearer-token gate does not authenticate ordinary ingest/retrieval routes, and local system administrators can access configured secrets; do not expose this development service to an untrusted network.

The JSONL ledger contains opaque IDs, reason codes, timestamps and hashes, not memory text, evidence quotes or names. Its hash chain detects accidental corruption but is not a digital signature; keep the ledger in separately protected storage and backups. Replay validates the complete ledger's structure and hash chain before applying entries.

**Important:** this repository still accepts synthetic data only. Entity redaction follows explicit `same_as` edges and recorded mention/name/identifier/claim/attribution references; it cannot discover mentions that an extractor never recorded. Do not use real personal data until the redaction workflow, coverage assumptions, backup-retention policy, API authentication and restore/replay process have been separately reviewed.
