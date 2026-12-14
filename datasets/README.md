# MEMORA synthetic teacher dataset

This directory contains invented examples for developing and testing the memory-extraction contract. It contains no real conversations and no personal memory data.

## Files

- `synthetic/seed.jsonl` — initial teacher-proposed extraction examples.
- The JSONL records are **pending review**. They are useful as schema fixtures and discussion material, but they are not approved training labels.

## Record format

Each line is one independent JSON object:

- `schema_version`: dataset record schema version.
- `example_id`: stable unique synthetic example ID.
- `source_text`: exact original text shown to the extractor.
- `target.entities`: proposed entities and exact mention offsets.
- `target.claims`: proposed claims, evidence spans, polarity, assertion mode, hedging and attribution chain.
- `provenance`: must say `data_class: synthetic`, and records how the candidate was generated.
- `review`: `pending`, `approved`, or `rejected`. Approval requires a reviewer ID and timezone-aware timestamp.

Offsets are zero-based **Python Unicode character offsets**; the ending offset is exclusive. Evidence quotes must match the exact source slice. Do not calculate offsets in UTF-8 bytes or JavaScript UTF-16 code units.

## Trust and training rules

A model-generated answer is a proposal, not ground truth. The validator checks schema, references, span boundaries and exact quotes, but it cannot decide whether the interpretation is semantically correct. A joke, nickname, hypothetical, question or reported statement must not silently become a stable fact.

Only a record marked `approved` by a reviewer may be exported for training. The initial seed batch is intentionally pending, so its training-eligible count is zero. The reviewer must compare every entity, claim, polarity, quote, attribution and uncertainty label against its source text before approval. Approval is a review workflow convention: the validator checks that reviewer metadata exists, but does not authenticate the reviewer.

## Validate

From the repository root after installing MEMORA:

```bash
python -m memora.training_data datasets/synthetic/seed.jsonl
```

Export only approved examples:

```bash
python -m memora.training_data datasets/synthetic/seed.jsonl --approved-output artifacts/training/approved.jsonl
```

The export includes only `example_id`, `source_text` and `target`. Pending or rejected records are never exported. A dataset with any validation error cannot be exported.

This is a data-contract and quality-control milestone, not a model-training run. We will not use DeepSeek calls until a concrete need for them is demonstrated. No neural model weights have been selected or downloaded yet.
