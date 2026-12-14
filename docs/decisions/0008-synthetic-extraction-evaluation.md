# Decision 0008: synthetic extraction evaluation

**Status:** accepted for the first model quality gate.

## Gold set

- Keep a small, version-controlled JSONL reference set containing only invented synthetic episodes and manually reviewed structured targets.
- Each example contains exact original text plus entities and claims. The provider receives the source text and returns the same `entities` / `claims` envelope.
- The loader enforces file, line and example-count limits and verifies that all gold mention/evidence offsets match the source.

## Metrics

- Compare entities, mentions, claims, exact evidence and ordered attributions separately using multiset precision, recall and F1.
- Do not treat a JSON parse success as a quality success.
- Invalid predicted claims are counted and excluded from the correct-claim set because MEMORA rejects those claims at storage time.
- Extraction confidence is not used as the correctness metric; it remains a separate signal.

## Deliberately deferred

The starter corpus is not large enough to support a general quality claim or train the final student model. Teacher-generated examples require validation before they can be added to gold data. No neural training framework or model weights are selected in this milestone.
