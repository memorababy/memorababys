# 0007 — Authenticated redaction operators and atomic ledger replay

**Status:** Implemented on `milestone-6-security-hardening-current`; awaiting full CI and review.

## Context

The original redaction API accepted `requested_by` and `approved_by` as ordinary JSON fields. The database correctly rejected identical strings, but the API did not prove that either string belonged to the caller. A caller could therefore choose two different names without presenting two different credentials.

The ledger replay path validated the entire JSONL shape and hash chain before processing entries, but each plan and execution committed independently. A semantic conflict in a later entry could leave earlier entries applied.

## Decisions

1. Configure a mapping from opaque operator IDs to unique bearer secrets using `MEMORA_REDACTION_OPERATOR_TOKENS`. At least two operator credentials are required when the feature is enabled; each token must be at least 32 characters.
2. Resolve the operator identity on the server using constant-time token comparison. Redaction request bodies cannot supply requester or approver identities.
3. Disable both redaction HTTP routes with HTTP 503 when no operator credentials are configured. Missing or invalid credentials receive HTTP 401.
4. Use the same token-to-identity mapping in the CLI. The CLI prompts with a non-echoing password prompt rather than accepting operator IDs or tokens as command-line arguments.
5. Execute a complete ledger replay inside one SQLite write transaction. Individual plan and execute operations use savepoints when nested, so any later failure rolls back all changes from that replay invocation.

## Security boundaries

A bearer token proves possession of a configured secret, not a person's legal identity. The deployment must distribute the two operator secrets independently and restrict access to the process environment, deployment host and database. A person who can read both secrets can impersonate both configured operators.

The operator-token gate covers redaction API operations; it does not authenticate the ingest, extraction, retrieval or episode-read routes. The repository therefore remains synthetic-only. The gate is not approval to ingest real personal data.

The local CLI is a trusted-host administrative surface. Anyone with sufficient operating-system privileges to read the secrets or modify the database can bypass application-level operator separation.

## Validation

The test suite covers disabled API routes, absent and invalid credentials, request-body identity spoofing, same-operator rejection, distinct-operator approval, CLI token prompting, and rollback when a later ledger entry conflicts. GitHub Actions must pass pytest, Ruff and strict mypy on Python 3.11, 3.12 and 3.13 before this branch is eligible for merge.
