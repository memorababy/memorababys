# Decision 0006: two-phase redaction and external replay ledger

**Status:** accepted for the first executable redaction release.

## Plan and approval

- A plan is created in one immediate transaction, without mutating source data.
- The plan records the namespace, target, reason, target identity component (when applicable), and every row that execution will delete or scrub.
- Its SHA-256 digest is calculated over a canonical, sorted manifest. A caller must present that exact digest and an approving operator ID distinct from the requester. SQLite enforces the separation-of-duties rule as well as the Python API.
- Execution re-computes the dependency manifest while holding a write lock. If any row or linked identity changed after planning, execution fails closed and requires a new plan.
- Operator IDs are constrained opaque identifiers. API responses and errors never include submitted source text.

## Dependency rules

- Episode redaction scrubs that episode and deletes its segments, mentions, names, identifiers, evidence, attribution rows, extraction runs and unsupported claims.
- A claim with evidence from another episode survives. If its creating extraction run is removed, its `created_run_id` is cleared.
- Entities that still have references from surviving episodes, claims, attributions or links survive. A retained entity whose creating run is removed has `created_run_id` cleared.
- Source redaction scrubs every active episode for that source and leaves a minimal source tombstone.
- Origin redaction scrubs every active episode for that origin, deletes its origin-decision/link history and leaves a minimal origin tombstone.
- Entity redaction follows only explicit transitive `same_as` links in the active namespace, not `different_from`. It scrubs episodes that explicitly reference the identity through speaker, mention, alias, identifier, claim endpoint or evidence attribution. Supporting episodes for claims about that entity are included so those claims can be removed completely.
- Entity redaction does not infer unrecorded mentions from arbitrary raw text. Extraction coverage must be evaluated before real-data use.

## Execution and ledger

- The SQLite transaction deletes dependent rows in FK-safe order, removes FTS rows, scrubs episode content/hash/metadata/timestamps/idempotency key, and tombstones source/origin fields where relevant.
- A database-wide integrity check must pass before the transaction commits. Any error rolls back the complete operation.
- A JSONL ledger contains opaque target IDs, reason codes, timestamps and hashes only—never source text, evidence quotes, names or metadata. Replay validates timestamp ordering, target IDs, hashes and distinct requester/approver digests before applying any entry.
- Entries form a SHA-256 hash chain. The chain detects accidental corruption and partial edits; it is not a digital signature or proof against an attacker able to rewrite and re-hash the entire file. Protect and back up the ledger separately.
- Replay validates the complete file before applying any entries, is resumable/idempotent, and skips targets already absent from an older backup.

## Real-data gate

The SQLite synthetic-only guard remains enabled. Removing it requires additional privacy review, tests of all target types and ledger replay against real backup/restore workflows, operational backup-retention rules, and explicit approval.
