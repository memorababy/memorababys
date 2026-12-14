"""Deterministic evaluation for external entity/claim extraction providers."""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from memora.claims import ClaimInput, ExtractionPayload
from memora.extractors import ExtractionProvider, ExtractionProviderError, normalize_provider_output

_MAX_GOLDEN_FILE_BYTES = 64 * 1024 * 1024
_MAX_GOLDEN_EXAMPLES = 10_000
_EXAMPLE_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,96}$")
_ENTITY_PREDICATES = {
    "lives_in", "works_for", "located_in", "member_of", "participated_in", "related_to",
}
_PREDICATE_OBJECT_KIND = {**dict.fromkeys(_ENTITY_PREDICATES, "entity"), "has_attribute": "literal"}

EntitySignature = tuple[str, str]
MentionSignature = tuple[EntitySignature, int, int, str]
ClaimSignature = tuple[object, ...]
EvidenceSignature = tuple[object, ...]
AttributionSignature = tuple[object, ...]


@dataclass(frozen=True, slots=True)
class GoldenExample:
    example_id: str
    text: str
    expected: ExtractionPayload


@dataclass(frozen=True, slots=True)
class MetricScore:
    true_positive: int
    false_positive: int
    false_negative: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    total_examples: int
    successful_examples: int
    failed_examples: int
    exact_examples: int
    invalid_claims: int
    invalid_mentions: int
    entity: MetricScore
    mention: MetricScore
    claim: MetricScore
    evidence: MetricScore
    attribution: MetricScore
    errors_by_code: dict[str, int]


@dataclass(frozen=True, slots=True)
class _Signatures:
    entities: Counter[EntitySignature]
    mentions: Counter[MentionSignature]
    claims: Counter[ClaimSignature]
    evidence: Counter[EvidenceSignature]
    attributions: Counter[AttributionSignature]
    invalid_claims: int
    invalid_mentions: int


def _normal_name(value: str) -> str:
    return unicodedata.normalize("NFKC", value).strip().casefold()


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _counter_signatures(payload: ExtractionPayload, text: str) -> _Signatures:
    entity_by_ref: dict[str, EntitySignature] = {}
    entities: Counter[EntitySignature] = Counter()
    mentions: Counter[MentionSignature] = Counter()
    invalid_mentions = 0

    for entity in payload.entities:
        signature = (entity.entity_type, _normal_name(entity.name))
        entity_by_ref[entity.ref] = signature
        entities[signature] += 1
        for mention in entity.mentions:
            start, end = mention.start_char, mention.end_char
            if start < 0 or end <= start or end > len(text):
                invalid_mentions += 1
                continue
            surface = text[start:end]
            if not surface.strip():
                invalid_mentions += 1
                continue
            mentions[(signature, start, end, surface)] += 1

    claims: Counter[ClaimSignature] = Counter()
    evidence: Counter[EvidenceSignature] = Counter()
    attributions: Counter[AttributionSignature] = Counter()
    invalid_claims = 0

    for raw_claim in payload.claims:
        try:
            claim = ClaimInput.model_validate(raw_claim)
        except ValidationError:
            invalid_claims += 1
            continue

        subject = entity_by_ref.get(claim.subject_ref)
        if subject is None:
            invalid_claims += 1
            continue

        if claim.object_entity_ref is not None:
            object_entity = entity_by_ref.get(claim.object_entity_ref)
            if object_entity is None:
                invalid_claims += 1
                continue
            object_signature: object = ("entity", object_entity)
            object_kind = "entity"
        else:
            object_signature = ("literal", _canonical(claim.object_value))
            object_kind = "literal"

        expected_kind = _PREDICATE_OBJECT_KIND.get(claim.predicate_id)
        if expected_kind is None or expected_kind != object_kind:
            invalid_claims += 1
            continue

        claim_signature: ClaimSignature = (
            subject, claim.predicate_id, object_signature, claim.polarity,
            claim.valid_from, claim.valid_from_precision, claim.valid_to, claim.valid_to_precision,
        )
        claim_is_valid = True
        evidence_items: list[EvidenceSignature] = []
        attribution_items: list[AttributionSignature] = []

        for item in claim.evidence:
            start, end = item.start_char, item.end_char
            if start < 0 or end <= start or end > len(text) or text[start:end] != item.quote:
                claim_is_valid = False
                break
            actor_chain: list[tuple[EntitySignature | None, str]] = []
            for attribution in item.attributions:
                if attribution.entity_ref is None:
                    actor_chain.append((None, attribution.act))
                else:
                    actor = entity_by_ref.get(attribution.entity_ref)
                    if actor is None:
                        claim_is_valid = False
                        break
                    actor_chain.append((actor, attribution.act))
            if not claim_is_valid:
                break
            notes = _canonical(item.time_notes) if item.time_notes is not None else None
            evidence_items.append((
                claim_signature, start, end, item.quote, item.mode, item.hedged, notes,
            ))
            attribution_items.append((
                claim_signature, start, end, item.quote, tuple(actor_chain),
            ))

        if not claim_is_valid:
            invalid_claims += 1
            continue
        claims[claim_signature] += 1
        evidence.update(evidence_items)
        attributions.update(attribution_items)

    return _Signatures(entities, mentions, claims, evidence, attributions, invalid_claims, invalid_mentions)


def _metric(expected: Counter[Any], predicted: Counter[Any]) -> MetricScore:
    tp = sum((expected & predicted).values())
    fp = sum((predicted - expected).values())
    fn = sum((expected - predicted).values())
    precision = tp / (tp + fp) if tp + fp else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if tp + fn else (1.0 if fp == 0 else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return MetricScore(tp, fp, fn, round(precision, 6), round(recall, 6), round(f1, 6))


def load_golden_jsonl(path: str | Path) -> tuple[GoldenExample, ...]:
    """Load and validate a bounded JSONL set of synthetic gold examples."""
    source_path = Path(path)
    if source_path.stat().st_size > _MAX_GOLDEN_FILE_BYTES:
        raise ValueError("golden dataset exceeds the 64 MiB limit")
    examples: list[GoldenExample] = []
    seen_ids: set[str] = set()
    with source_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if len(line.encode("utf-8")) > 1_048_576:
                raise ValueError(f"golden dataset line {line_number} exceeds the 1 MiB limit")
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"golden dataset line {line_number} is invalid JSON") from exc
            if not isinstance(row, dict) or set(row) != {"example_id", "text", "expected"}:
                raise ValueError(f"golden dataset line {line_number} has an invalid shape")
            example_id, text, expected = row["example_id"], row["text"], row["expected"]
            if not isinstance(example_id, str) or not _EXAMPLE_ID.fullmatch(example_id):
                raise ValueError(f"golden dataset line {line_number} has an invalid example_id")
            if example_id in seen_ids:
                raise ValueError(f"golden dataset contains duplicate example_id: {example_id}")
            if not isinstance(text, str) or not text.strip() or len(text) > 100_000:
                raise ValueError(f"golden dataset line {line_number} has invalid source text")
            if not isinstance(expected, dict) or set(expected) != {"entities", "claims"}:
                raise ValueError(f"golden dataset line {line_number} has an invalid expected payload")
            try:
                payload = ExtractionPayload.model_validate({
                    "extractor_name": "golden.reference",
                    "extractor_version": "1",
                    "entities": expected["entities"],
                    "claims": expected["claims"],
                })
            except ValidationError as exc:
                raise ValueError(f"golden dataset line {line_number} has an invalid reference schema") from exc
            signatures = _counter_signatures(payload, text)
            if signatures.invalid_claims or signatures.invalid_mentions:
                raise ValueError(f"golden dataset line {line_number} contains invalid source references")
            seen_ids.add(example_id)
            examples.append(GoldenExample(example_id, text, payload))
            if len(examples) > _MAX_GOLDEN_EXAMPLES:
                raise ValueError("golden dataset exceeds the 10000-example limit")
    if not examples:
        raise ValueError("golden dataset contains no examples")
    return tuple(examples)


def evaluate_provider(provider: ExtractionProvider, examples: Sequence[GoldenExample]) -> EvaluationReport:
    """Run a provider over the golden set and compute exact structured metrics."""
    if not examples:
        raise ValueError("at least one golden example is required")
    if len(examples) > _MAX_GOLDEN_EXAMPLES:
        raise ValueError("evaluation supports at most 10000 examples")

    gold_entities: Counter[EntitySignature] = Counter()
    predicted_entities: Counter[EntitySignature] = Counter()
    gold_mentions: Counter[MentionSignature] = Counter()
    predicted_mentions: Counter[MentionSignature] = Counter()
    gold_claims: Counter[ClaimSignature] = Counter()
    predicted_claims: Counter[ClaimSignature] = Counter()
    gold_evidence: Counter[EvidenceSignature] = Counter()
    predicted_evidence: Counter[EvidenceSignature] = Counter()
    gold_attributions: Counter[AttributionSignature] = Counter()
    predicted_attributions: Counter[AttributionSignature] = Counter()
    errors: Counter[str] = Counter()
    successful = failed = exact = invalid_claims = invalid_mentions = 0

    for example in examples:
        gold = _counter_signatures(example.expected, example.text)
        gold_entities.update(gold.entities)
        gold_mentions.update(gold.mentions)
        gold_claims.update(gold.claims)
        gold_evidence.update(gold.evidence)
        gold_attributions.update(gold.attributions)

        try:
            raw_output = provider.extract(example.text)
            predicted = normalize_provider_output(raw_output)
        except ExtractionProviderError as exc:
            errors[exc.code] += 1
            failed += 1
            continue
        except Exception:
            errors["provider_call_failed"] += 1
            failed += 1
            continue

        actual = _counter_signatures(predicted, example.text)
        successful += 1
        invalid_claims += actual.invalid_claims
        invalid_mentions += actual.invalid_mentions
        predicted_entities.update(actual.entities)
        predicted_mentions.update(actual.mentions)
        predicted_claims.update(actual.claims)
        predicted_evidence.update(actual.evidence)
        predicted_attributions.update(actual.attributions)
        if (
            gold.entities == actual.entities
            and gold.mentions == actual.mentions
            and gold.claims == actual.claims
            and gold.evidence == actual.evidence
            and gold.attributions == actual.attributions
            and actual.invalid_claims == 0
            and actual.invalid_mentions == 0
        ):
            exact += 1

    return EvaluationReport(
        total_examples=len(examples),
        successful_examples=successful,
        failed_examples=failed,
        exact_examples=exact,
        invalid_claims=invalid_claims,
        invalid_mentions=invalid_mentions,
        entity=_metric(gold_entities, predicted_entities),
        mention=_metric(gold_mentions, predicted_mentions),
        claim=_metric(gold_claims, predicted_claims),
        evidence=_metric(gold_evidence, predicted_evidence),
        attribution=_metric(gold_attributions, predicted_attributions),
        errors_by_code=dict(sorted(errors.items())),
    )
