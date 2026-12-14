# Decision 0007: provider-neutral external extraction

**Status:** accepted for the first external-provider integration layer.

## Provider seam

- The MEMORA core depends on a small synchronous `ExtractionProvider` protocol, not on a vendor SDK or HTTP client.
- Each provider returns adapter-owned extractor identity/version plus a structured JSON object containing exactly `entities` and `claims`.
- Raw model reasoning, credentials, request headers and arbitrary response metadata are not persisted.
- Provider errors are mapped to safe codes; remote exception messages are not exposed to API callers.

## Validation and commit

- MEMORA fetches the episode first and calls the provider without an open SQLite write transaction.
- Model output is capped at 4 MiB, parsed as strict JSON, checked against the Pydantic extraction envelope, then passed through the same `store_extraction` implementation as caller-supplied structured data.
- Every evidence quote must still match the exact original source slice. A syntactically valid model response is not automatically accepted as a fact.
- If the source episode is redacted while inference is running, the final write fails because the episode is no longer available.
- Output is not stored as raw text or unvalidated model JSON.

## Pooling and rate limits

- `ProviderPool` rotates between up to 32 uniquely identified provider instances.
- It enforces a configurable cooldown separately per instance. The initial default is 60 seconds, reflecting the described DeepSeek quota, and failed calls still consume the cooldown.
- The first implementation is synchronous and may occupy one API worker while waiting for a provider slot. A queued/async implementation is deferred until the user's actual client sample and service semantics are known.
- The rate limiter counts a request when a slot is reserved, before the remote call begins. A failed call still consumes that slot, avoiding accidental quota overruns.

## Deliberately deferred

No DeepSeek SDK, endpoint, authentication scheme, URL or credential is assumed. The public repository contains an adapter template only. The user's working sample will determine how to implement the actual request/response wrapper. No neural weights or real data are included.
