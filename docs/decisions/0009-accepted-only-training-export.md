# 0009 — Export only signed accepted dataset examples

**Status:** Implemented on `milestone-10-training-export`; awaiting CI and review.

## Context

The curated JSONL corpus mixes proposals, rejected annotations, accepted training examples and accepted evaluation examples. A training loader must not accidentally include proposed labels or leak validation/test records into training.

## Decisions

1. Require an explicit split selection: `train`, `validation`, or `test`.
2. Validate the complete input dataset, including HMAC review signatures, source hashes, evidence spans, attribution references and group-level split boundaries, before export.
3. Export only signed `accepted` records in the requested split. Never export `proposed` or `rejected` records.
4. Fail when the selected split has no accepted records rather than silently creating an empty or proposal-filled training file.
5. Emit a provider/model-neutral JSONL row containing the exact input text, structured extraction target and audit identifiers. Do not include reviewer secrets or signatures in model examples.
6. Keep each split in a separate export file; the test split remains reserved for final evaluation.

## Validation

Tests prove that train export excludes proposals, rejected labels and validation examples; validation export contains only accepted validation examples; and a split with no accepted records is rejected. CI must pass pytest, Ruff, strict mypy and benchmark checks on Python 3.11, 3.12 and 3.13.
