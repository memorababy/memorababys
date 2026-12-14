# 0011 — Leakage-safe student evaluation

**Status:** Implemented on `main` (PR #19); evidence-level scoring refined in PR #22.

## Context

A future MEMORA student must be measured against reviewed labels, not against teacher proposals or its own generated outputs. Evaluation must preserve the train/validation/test boundary and distinguish extraction failures from errors in polarity, time, evidence and attribution.

## Decisions

1. Evaluation gold records must be cryptographically signed, accepted records from the requested `validation` or `test` split. The training split is never accepted by the evaluator.
2. Student prediction JSONL contains exactly an `example_id` and an `extraction` object with exactly `entities` and `claims`. Adapter identity, reviewer credentials and signatures are not student output fields.
3. Every prediction is schema-validated and checked against its exact source text. Invalid evidence offsets, mismatched quotes, duplicate IDs and unknown IDs fail closed.
4. Missing predictions count as empty extractions. This makes abstention measurable without treating missing output as a successful prediction on claim-bearing examples.
5. Report micro-precision/recall/F1 for entity mention spans, claim cores and exact evidence spans. Separately report accuracy for polarity, temporal values, assertion mode, hedging and attribution chains.
6. Entity references are aligned across models using the first mention span as the identity anchor; all mention spans are scored independently. This avoids letting a missing secondary mention automatically turn an otherwise correct claim into a false negative.
7. Evidence mode, hedging and attribution are scored against the exact matching source span, not merely against the surrounding claim. Use validation metrics for model selection. The test split is reserved for final reporting and must not influence prompt, threshold or weight tuning.

## Limits

The evaluator measures agreement with reviewed annotations; it does not prove that the annotations are objectively true or that the model is safe in production. It does not train a model. The current seed corpus still contains proposals only, so evaluation remains unavailable until accepted validation/test records exist.
