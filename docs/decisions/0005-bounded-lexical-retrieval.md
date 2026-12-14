# Decision 0005: bounded lexical retrieval

**Status:** accepted for the first retrieval release.

## Search strategy

- Search original text segments, rendered structured claims and entity aliases with SQLite FTS5.
- Convert user query text into at most 16 quoted Unicode word tokens. Punctuation and FTS operators in user input are never passed through as query syntax.
- Fuse direct result lists using deterministic Reciprocal Rank Fusion with a fixed constant.
- Keep the retrieval score separate from extraction confidence, source reliability, origin independence and factual assessment.

## Graph expansion

- Expand only explicit entity `same_as` links and claim `derived_from` / `supersedes` links, plus claims that explicitly refer to a matched entity.
- Never traverse `different_from` links as identity.
- Default depth is one hop, caller maximum is two hops.
- Bound the search to a maximum number of entities, claims and linked records. Expansion scores decay by hop and results report their graph depth and retrieval channels.
- Every join is restricted to the active namespace. A cross-namespace link is never followed.

## Evidence and time

- A returned claim includes exact evidence quote and source offsets, assertion mode, hedging, ordered attributions, extraction confidence, source reliability, source reference, origin reference and the latest caller-recorded origin-independence decision.
- Origin independence is still a caller assertion, not verified by MEMORA.
- Occurrence-time filters use the source episode's `occurred_at`; unknown dates are excluded when a time bound is supplied and remain unknown otherwise.
- Episode results return matched text segments or exact claim-evidence quotes, not generated summaries.

## Deliberately deferred

This is lexical retrieval, not semantic retrieval. It will not reliably find paraphrases without shared vocabulary until a measured embedding/semantic adapter is introduced. It does not yet assess contradictions, calculate adaptive memory strength, or perform multi-hop inference beyond the explicit links described above.
