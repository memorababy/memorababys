# MEMORA

**MEMORA is a lightweight, provenance-first memory engine for AI applications.** Its intended public interface has two operations: `INGEST` and `RETRIEVE`. The long-term goal is to understand incoming text, preserve what was said and by whom, connect related memories, and return relevant context with source evidence and uncertainty.

## Current status

This repository is implementing **Milestone 1: Foundation** only. It currently provides:

- Python package skeleton and configuration.
- Time-sortable IDs and UTC clock helpers.
- SQLite startup checks, numbered migrations and database integrity checks.
- The initial schema, including synthetic-only protection, append-only origin decisions and guarded source redaction.
- Automated tests and a process-RAM baseline script.

It does **not** yet implement the INGEST/RETRIEVE services, HTTP API, text extraction, semantic search, or neural models. Those arrive in later milestones after this foundation is reviewed.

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
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -e ".[dev]"
```

Initialize a local database (it creates `data/memora.sqlite3`):

```bash
memora init-db
```

Run the integrity checker:

```bash
memora check
```

Run the tests:

```bash
pytest
```

Measure the current foundation process memory:

```bash
python benchmarks/bench_memory.py
```

## Safety during development

- Use invented **synthetic** examples only. The database rejects records labelled `real`.
- Never put API keys, WebSocket addresses containing credentials, private conversations, or personal memory databases in this public repository.
- Local databases, environment files, model weights and generated datasets are excluded by `.gitignore`.
- Do not remove the synthetic-only database guard until redaction is implemented, tested and explicitly reviewed.

## Architecture

See [the architecture baseline](docs/architecture.md). The original text is intended to be preserved as an episode; extracted claims retain exact evidence spans, attribution, origin and time. New claims extend history rather than overwriting it. Search and neural capabilities are replaceable adapters.
