# Extraction evaluation and synthetic gold set

## Why this exists

A model returning valid JSON is not evidence that it extracted the right memories. This evaluation measures whether proposed entities, mentions, claims, exact evidence spans and ordered attribution chains match a reviewed synthetic reference set.

The starter set is deliberately small and synthetic. It includes direct statements, reported and nested attribution, negation, hedging, temporal qualifiers, repeated names, ambiguous pronouns and quoted phrases that must not become stable facts. It is a regression baseline, not a complete benchmark of natural language.

## Metrics

Precision, recall and F1 are reported separately for entities, mentions, claims, evidence and attribution.

- **Entities:** entity type and normalized name, counted as a multiset so duplicate names are not collapsed.
- **Mentions:** entity identity plus exact character offsets and exact surface span.
- **Claims:** subject, registered predicate, object, polarity and validity interval.
- **Evidence:** claim plus exact quote, character offsets, assertion mode, hedging and time notes.
- **Attribution:** claim plus exact evidence span and ordered actor/action chain.

The report also includes exact-example matches, invalid model claims, invalid mention spans, provider failures and safe error codes. Extraction confidence is not treated as correctness; it remains a separate signal.

Multiset counts ensure duplicate predictions count as false positives. If both reference and prediction are empty for a metric, its score is 1.0. An absent prediction against a non-empty reference scores 0.

## Run the test provider

`load_golden_jsonl()` loads and validates the bounded JSONL corpus. `evaluate_provider(provider, examples)` invokes an injected adapter and computes metrics without writing to the memory database.

The public example `examples/evaluate_provider_template.py` shows the integration point. Add your DeepSeek adapter callback there once its actual request/response code is known. The evaluator emits metrics and error codes only; it never prints source text or raw model responses.

## How to interpret results

Use the gold set as a quality gate, not as a claim of general language understanding. A good release candidate should have high exact-span and attribution scores as well as claim F1. Review false positives separately: invented facts and incorrectly merged identities are more serious than a missed low-value claim.

Expand the gold set with manually checked synthetic examples before training a student model. Teacher-generated examples are not automatically gold; DeepSeek outputs must first be checked against references or independently reviewed.
