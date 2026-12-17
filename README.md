# MEMORA

**MEMORA is a lightweight, provenance-first memory engine for AI applications.** Its intended public interface has two operations: `INGEST` and `RETRIEVE`. The long-term goal is to understand incoming text, preserve what was said and by whom, connect related memories, and return relevant context with source evidence and uncertainty.

## Current status

The storage/retrieval foundation, authenticated redaction, provider-neutral extraction, signed teacher-data review, accepted-only split export, and leakage-safe student evaluation are in `main`. This feature adds optional quantized MiniLM ONNX embeddings, model-versioned vector storage, bounded semantic candidate retrieval, deterministic claim associations and a combined `POST /v1/bc` operation. The canonical seed corpus has 50 synthetic proposals (30 train, 10 validation, 10 test). Five source-only GPT-6 candidate batches now cover all 50 examples under `training/teacher_runs/batch-001/` through `batch-005/`. They remain explicitly teacher-generated, not human-signed gold labels; `teacher-data-export-candidates` produces provenance-labelled distillation targets by split. Phase 3A now adds a CPU-only averaged-perceptron entity-span student, trained on the 30 GPT-6 train examples and evaluated on the 10-example validation split. It predicts entity mentions and types only and abstains on claims; the 10-example test split remains held out. Validation measures GPT-6 agreement, not human-gold accuracy. MiniLM remains an embedding encoder, not a fact-extraction model. Phase 3B adds a CPU-only source-anchored cue/template relation and claim student. It learns registered relation cue families from the 30 teacher-generated train rows, supports source-extractive literal attributes, preserves polarity, assertion mode, hedging, attribution and temporal notes, and abstains on questions and ambiguous pronouns. CI evaluates both relation-isolated and end-to-end Phase 3A+3B predictions on the 10 validation rows. End-to-end teacher agreement is: entity span F1 1.00, typed-span F1 0.9565, entity-object relation F1 1.00, literal claim-core F1 1.00 and literal full-value F1 0.75 (3/4 exact object values). All six predicted claims have exact source evidence. GPT targets remain unsigned proposals, not human gold; the 10-record test split remains untouched. The Phase 3B provider is opt-in and is not selected by the default API.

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

# Optional local semantic retrieval encoder
pip install -e ".[semantic]"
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

Configure at least one independent API client token before starting the HTTP API. Tokens must be unique random secrets of at least 32 characters and are supplied as a JSON object mapping client IDs to secrets:

```bash
export MEMORA_API_ACCESS_TOKENS='{"my-ai-client":"replace-with-a-long-random-api-secret"}'
uvicorn memora.api.app:app --reload
```

That command is for local development only. For a local production service, run one worker without auto-reload and bind to loopback behind a TLS-terminating reverse proxy:

```bash
uvicorn memora.api.app:app --host 127.0.0.1 --port 8000 --workers 1
```

Keep one worker per database file: the admission semaphores and memory limits are process-local, so multiple workers multiply the configured concurrency and memory envelope. The reverse proxy or service manager must enforce TLS, request/read timeouts, connection limits and rate limits. Do not expose the development server directly to an untrusted network.

Every memory/data endpoint requires this token in the `X-Memora-API-Key` header. The configured client ID is recorded as the trusted ingest caller; clients cannot spoof it in request JSON. With no API token configured, data routes fail closed with HTTP 503; missing or invalid tokens return HTTP 401. The public `/health` route exposes only database integrity status. API client tokens are separate from redaction operator credentials and are never stored in SQLite or the repository.

All configured API clients in one process have identical full read/write access to that process's configured namespace. Client IDs are provenance labels only; they are not permission scopes or tenant-isolation boundaries. Do not issue these tokens to untrusted clients. Use a separate process and database file for each security boundary; a database backup contains every namespace stored in that file.

The current HTTP routes are:

- `GET /health` — database integrity status.
- `POST /v1/ingest` — store one synthetic text episode.
- `GET /v1/episodes/{episode_id}` — return the original episode and its segments.
- `POST /v1/episodes/{episode_id}/extractions` — validate and store caller-supplied entities, claims and evidence.
- `POST /v1/episodes/{episode_id}/extract` — call the configured DeepSeek provider pool or an injected adapter; returns 503 if extraction is not configured.
- `POST /v1/retrieve` — return lexical matches plus optional semantic matches and bounded relationship expansion.
- `POST /v1/bc` — store the paragraph, then retrieve related context from the updated database; accepts optional validated extraction JSON or explicitly requested configured extraction.
- `POST /v1/state/ingest`, `/v1/state/retrieve`, and `/v1/state/bc` (also available as `/v1/state/wrapped`) — caller-owned SQLite state operations described below.
- `POST /v1/redactions` — create a non-destructive redaction plan. The requester identity is derived from an operator bearer token.
- `POST /v1/redactions/{redaction_id}/execute` — execute only the exact approved plan, authenticated as a different configured operator.

## Portable SQLite state handoff

The `/v1/state/*` routes implement the caller-owned database contract. The caller passes the returned `database_state` value to the next operation; these routes do not silently fall back to the server's configured database.

- `POST /v1/state/retrieve` requires both `text` and a non-empty `database_state`. Missing state is rejected; a valid SQLite database with no episodes in the selected namespace returns `409 database_empty`.
- `POST /v1/state/ingest` accepts `text` and an optional `database_state`. Without state, MEMORA creates and initializes a new SQLite database. With state, it restores that database. Both paths ingest the text and return the updated `database_state`.
- `POST /v1/state/bc` (alias `/v1/state/wrapped`) with only `text` creates a database, ingests the text and returns the database without retrieval. With `text` plus `database_state`, it ingests first, retrieves from the updated database (so the new episode can be returned), and returns both the updated database and related context as `related` plus `related_text`.

**State format:** `database_state` is an opaque base64 encoding of a SQLite database image produced by MEMORA. It is not a SQL script and MEMORA never executes caller-supplied SQL statements. The image is capped at 3 MiB before base64 encoding, then checked for SQLite integrity, migration compatibility and MEMORA invariants before use. The API request-body limit remains 5 MiB.

A state image contains the database's complete memory corpus: original episode text, metadata, claims, evidence and any derived indexes/embeddings. Treat it as sensitive as the underlying database. The portable routes are intended for caller-managed handoff; use the existing server-managed `/v1/ingest`, `/v1/retrieve` and `/v1/bc` routes when the service should retain one configured database between calls. All current data routes remain synthetic-only.


The ASGI layer caps request bodies at 5 MiB before authentication and JSON validation, counts streamed/chunked bodies, rejects ambiguous Content-Length framing, and bounds concurrent body buffering to twice the configured database in-flight limit. This is a payload and memory bound, not a substitute for reverse-proxy rate limiting, TLS, request timeouts, or network-level denial-of-service protection.

## Safety during development

- Use invented **synthetic** examples only. The database rejects records labelled `real`.
- Never put API keys, WebSocket addresses containing credentials, private conversations, or personal memory databases in this public repository.
- Local databases, environment files, model weights and generated datasets are excluded by `.gitignore`.
- The public HTTP API limits each process to at most four concurrent database requests by default. A saturated process returns HTTP 503 rather than queuing unlimited work.
- On POSIX systems, MEMORA creates missing database directories with owner-only permissions, rejects database parent directories writable by group/others, requires WAL mode, and restricts the SQLite database plus WAL, shared-memory and rollback-journal sidecars to mode `0600`. Database and sidecar symlink paths are rejected. Backup snapshots must be standalone DELETE-journal files with no sidecars. On Windows, configure restrictive NTFS ACLs for the database directory because `chmod` does not provide equivalent ACL enforcement.
- Text episodes are capped at 100,000 characters; source metadata is capped at 64 KiB; structured extraction payloads are capped at 4 MiB.
- Do not remove the synthetic-only database guard until redaction, real-backup replay, extraction coverage and retention operations have been separately reviewed and approved.

## Architecture

See [the architecture baseline](docs/architecture.md). The original text is preserved as an episode; later extracted claims must retain exact evidence spans, attribution, origin and time. New claims extend history rather than overwriting it. Search and neural capabilities are replaceable adapters.

Retrieval combines SQLite FTS5, optional MiniLM semantic vectors and bounded explicit relationship expansion. `BC` stores its incoming paragraph before retrieval, so the new episode is eligible to appear in the returned context. It independently embeds up to eight sentence/quoted fragments to handle multi-topic and run-on input. Its relevance values are relative rank scores, not probabilities or factual confidence. See [model setup](models/README.md) and [the performance budget](docs/performance-budget.md).

Provider adapters implement the provider-neutral `ExtractionProvider` protocol. MEMORA includes an optional standard-library DeepSeek Chat Completions adapter. Configure `MEMORA_DEEPSEEK_API_KEYS` as a JSON object mapping opaque provider IDs to API keys; the default model is `deepseek-flash`, and `MEMORA_DEEPSEEK_MODEL`, `MEMORA_DEEPSEEK_BASE_URL`, `MEMORA_DEEPSEEK_TIMEOUT_SECONDS`, `MEMORA_DEEPSEEK_MAX_TOKENS` and `MEMORA_DEEPSEEK_COOLDOWN_SECONDS` can override its defaults. The default API app leaves extraction disabled when no key map is configured. Store these values in the process environment or a secret manager, never in Git or SQLite. **Privacy boundary:** when extraction is explicitly requested, the complete source episode text is sent to the configured DeepSeek endpoint. Do not enable this for confidential or personal content unless that external processing is approved for the data. `ProviderPool` rotates across up to 32 uniquely identified instances and enforces a per-instance cooldown (60 seconds by default). The HTTP extraction and BC routes open short-lived database connections before and after inference, so provider network latency and cooldown waits do not occupy database concurrency slots. DeepSeek JSON mode is followed by MEMORA's own strict schema/evidence validation; valid JSON alone does not establish factual correctness.

Example for a process with two independent provider instances:

```bash
export MEMORA_DEEPSEEK_API_KEYS='{"instance-a":"replace-with-secret-a","instance-b":"replace-with-secret-b"}'
export MEMORA_DEEPSEEK_MODEL=deepseek-flash
export MEMORA_DEEPSEEK_TIMEOUT_SECONDS=60
export MEMORA_DEEPSEEK_COOLDOWN_SECONDS=60
```

The app reads this configuration at import/startup time. Each configured instance is rotated independently; the API keys are not persisted to MEMORA or logged.

A redaction is reported as logically completed immediately after its database transaction commits. It is marked physically scrubbed only after a successful `PRAGMA wal_checkpoint(TRUNCATE)`. If an active reader prevents truncation, the result includes `scrub_pending: true`; close long-running readers and retry:

```bash
memora --database data/memora.sqlite3 redaction-finalize-scrub --redaction-id <redaction-id>
memora --database data/memora.sqlite3 redaction-export-ledger --output data/redactions.jsonl
```

Ledger export independently requires a successful WAL checkpoint. This protects the active SQLite database and WAL; it cannot erase copies in backups, filesystem snapshots, SSD remapping layers, or external exports. Replay the redaction ledger against every backup before restoring it to service, and use host-level encrypted storage for database and backup files.

## Backups and recovery

Create a consistent SQLite online backup. MEMORA verifies SQLite integrity, foreign keys and application invariants before publishing the snapshot. The output is a new, private file; existing files are never overwritten.

```bash
memora backup-create --directory data/backups
memora backup-verify --input data/backups/memora-backup-<timestamp>-<suffix>.sqlite3
```

Restore a verified backup to a new database path, then run the normal integrity check before switching the service to it:

```bash
memora backup-restore --input data/backups/<backup-file>.sqlite3 --output data/restored.sqlite3
memora --database data/restored.sqlite3 check
```

Restore never overwrites an existing database. Stop the service before manually replacing its active database path. Backups may contain text that was later redacted; after a restore, replay the corresponding redaction ledger before making restored data available:

```bash
memora --database data/restored.sqlite3 redaction-replay-ledger --ledger data/redactions.jsonl
```

Prune only MEMORA-generated backup filenames older than the configured retention period (30 days by default):

```bash
memora backup-prune --directory data/backups
memora backup-prune --directory data/backups --retention-days 14
```

Pruning never removes unrelated files or follows backup symlinks. Schedule backup creation and pruning with the host's scheduler; MEMORA does not start a background scheduler. Keep backups and redaction ledgers in separately protected storage. On POSIX, newly created backup directories and files use owner-only permissions; on Windows, enforce restrictive NTFS ACLs.

Backup pruning also requires the backup directory to be private (POSIX mode 0700 or stricter). Pruning unlinks expired files; it is not a secure-erasure guarantee for SSDs, snapshots, or filesystem journals. Keep backup storage encrypted and apply retention controls to every off-host copy.

## Redaction operations

The two-step redaction process is:

1. Create and review a plan. The response includes affected-row counts and a SHA-256 plan digest, but never source text.
2. Approve execution using the exact digest and a different authenticated operator. Operator identities come from server-side token configuration, not values submitted in JSON.

Configure at least two independently controlled operator credentials through the `MEMORA_REDACTION_OPERATOR_TOKENS` environment variable. Its value is a JSON object mapping opaque operator IDs to long, unique bearer tokens (at least 32 characters), for example:

```bash
export MEMORA_REDACTION_OPERATOR_TOKENS='{"operator-a":"replace-with-a-long-random-secret-a","operator-b":"replace-with-a-long-random-secret-b"}'
```

Send the relevant token in the HTTP `Authorization: Bearer <token>` header. With no tokens configured, both redaction API routes return `503` and remain disabled. Missing or invalid credentials return `401`. A token is mapped to exactly one operator identity; the request body cannot choose or impersonate that identity. Store the two credentials separately and restrict access to the process environment and deployment host. If one person can read both secrets, the application cannot guarantee independent human approval.

The local CLI also prompts for the operator token without echoing it. It derives the same trusted identity from the configured token map; operator names cannot be supplied as command-line arguments. Protect shell access, database files, backups and the host. The API client-token gate protects ingest, extraction, retrieval, episode reads and redaction routes; redaction operations additionally require a separate operator bearer token and two distinct operators. Use HTTPS and a trusted reverse proxy for remote deployments. Local system administrators can access configured secrets and database files; keep host access restricted.

The JSONL ledger contains opaque IDs, reason codes, timestamps and hashes, not memory text, evidence quotes or names. Its hash chain detects accidental corruption but is not a digital signature; keep the ledger in separately protected storage and backups. Replay validates the complete ledger's structure and hash chain, then applies all entries in one SQLite transaction: if any entry fails, the full replay is rolled back.


## Teacher dataset curation

The canonical synthetic corpus is `training/seed/proposed.jsonl`: 50 fictional proposals split into 30 train, 10 validation and 10 test examples. The GPT-6 teacher run set covers all 50 source examples. Human-signed accepted labels remain at zero; teacher-generated distillation exports are a distinct, explicitly attributed supervision source. Phase 3A entity-span and Phase 3B cue/template relation-and-claim student baselines are trained in CI from explicitly teacher-generated, unsigned targets. Their validation metrics measure agreement with GPT-6, not human-gold accuracy; Phase 3B remains an experimental opt-in provider.

Configure `MEMORA_DATASET_REVIEWER_TOKENS` locally with a private JSON mapping of reviewer IDs to unique 32–512-character secrets. Never commit or share those secrets. Review each partition into a new output file (existing outputs are never overwritten):

```bash
memora teacher-data-review --input training/seed/proposed.jsonl --output artifacts/review-validation.jsonl --split validation
memora teacher-data-review --input artifacts/review-validation.jsonl --output artifacts/review-train.jsonl --split train
memora teacher-data-review --input artifacts/review-train.jsonl --output artifacts/review-test.jsonl --split test
memora teacher-data-validate --input artifacts/review-test.jsonl
```

Each review decision is signed against the exact annotation. A signature proves possession of the configured secret, not objective correctness; the reviewer must compare the extraction with its source. Export only signed accepted records, one split at a time. Keep validation for model selection and test untouched until final evaluation. See [training/README.md](training/README.md) for the complete procedure and evaluator contract.


**Important:** this repository still accepts synthetic data only. Entity redaction follows explicit `same_as` edges and recorded mention/name/identifier/claim/attribution references; it cannot discover mentions that an extractor never recorded. Do not use real personal data until the redaction workflow, coverage assumptions, backup-retention policy, API authentication and restore/replay process have been separately reviewed.
