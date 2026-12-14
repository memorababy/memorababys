# Decision 0004: caller-supplied claims and evidence

**Status:** accepted for the first slice of Milestone 3.

## Decision

MEMORA accepts a structured extraction payload for an already stored episode. It validates the payload and stores entities, mentions, claims, evidence and attribution rows. The model or caller that produced the extraction remains explicitly identified by extractor name and version.

## Identity policy

- Existing entities may be reused by a MEMORA entity ID or by a caller-supplied unique identifier (scheme and value).
- A name is never an identity key. Without an explicit ID or identifier match, MEMORA creates a new entity even when the name matches another entity.
- Entity identifiers that already belong to a different entity in the namespace are rejected.
- Entity aliases in one request are local references only; they do not become global identifiers.

## Evidence policy

- Every evidence quote must exactly equal the episode substring at the supplied half-open character offsets.
- Speaker/reporting attribution is an ordered chain supplied by the caller. Position 0 is the outer/source narrator; later positions move inward toward the original attributed speaker. MEMORA does not infer speakers or reporters.
- Stated evidence requires one attribution; reported evidence requires at least two. Other evidence modes still require at least one attribution row, which may use a null entity to represent an unknown actor.
- Source reliability is copied from the stored source record rather than trusted from the extraction payload.
- Claim identity is deterministic over subject, predicate, object, polarity and validity time. Repeated claims may share one claim row while retaining separate evidence records.

## Failure and replay policy

- Extraction payloads are bounded to 4 MiB, with bounded entity, mention, claim, evidence, quote and attribution counts. The extraction payload is hashed. Replaying the identical payload for the same episode, extractor and version returns the original extraction run.
- Each claim is saved inside a SQL savepoint. A malformed claim is rejected with a code while valid claims in that payload may still commit.
- Invalid top-level entity declarations reject the full extraction transaction.
- The original episode and prior claims are never rewritten.
- The original pending placeholder extraction run is marked skipped when caller-supplied extraction is recorded.

## Deliberately deferred

This is not a neural extractor. MEMORA does not derive claims from raw text, decide factual confidence, assess source independence, or perform graph reasoning in this milestone.
