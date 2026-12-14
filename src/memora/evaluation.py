"""Leakage-safe evaluation of student extraction predictions against signed labels."""

from __future__ import annotations

import json
import unicodedata
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import ValidationError

from memora.claims import ClaimInput, ExtractionPayload
from memora.teacher_dataset import (
    TeacherDatasetRecord,
    validate_extraction_payload,
    validate_teacher_dataset_jsonl,
)

_MAX_PREDICTION_BYTES = 64 * 1024 * 1024
_MAX_PREDICTION_LINES = 10_000
_MAX_PREDICTION_LINE_BYTES = 5 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class CountMetric:
    true_positive: int
    false_positive: int
    false_negative: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True, slots=True)
class AccuracyMetric:
    correct: int
    total: int
    accuracy: float | None


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    split: str
    examples: int
    predictions: int
    missing_predictions: int
    entity_mentions: CountMetric
    claims: CountMetric
    evidence_spans: CountMetric
    polarity: AccuracyMetric
    temporal: AccuracyMetric
    assertion_mode: AccuracyMetric
    hedging: AccuracyMetric
    attribution_chain: AccuracyMetric


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_json_object_key")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"nonstandard_json_constant:{value}")


def _metric(gold: Counter[Any], predicted: Counter[Any]) -> CountMetric:
    common = gold & predicted
    true_positive = sum(common.values())
    false_positive = sum(predicted.values()) - true_positive
    false_negative = sum(gold.values()) - true_positive
    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    precision = (
        true_positive / precision_denominator
        if precision_denominator
        else (1.0 if false_negative == 0 else 0.0)
    )
    recall = (
        true_positive / recall_denominator
        if recall_denominator
        else (1.0 if false_positive == 0 else 0.0)
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return CountMetric(
        true_positive=true_positive,
        false_positive=false_positive,
        false_negative=false_negative,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def _accuracy(gold: Counter[Any], predicted: Counter[Any], denominator: int) -> AccuracyMetric:
    correct = sum((gold & predicted).values())
    return AccuracyMetric(
        correct=correct,
        total=denominator,
        accuracy=correct / denominator if denominator else None,
    )


def _entity_identity(entity: Any) -> tuple[Any, ...]:
    mentions = tuple(sorted((item.start_char, item.end_char) for item in entity.mentions))
    if mentions:
        # Anchor claim identity on the first mention; score every mention separately.
        return ("span", entity.entity_type, mentions[0])
    normalized_name = unicodedata.normalize("NFKC", entity.name).strip().casefold()
    return ("name", entity.entity_type, normalized_name)


def _normalized_extraction(
    payload: ExtractionPayload,
) -> tuple[
    Counter[tuple[Any, ...]],
    Counter[tuple[Any, ...]],
    Counter[tuple[Any, ...]],
    Counter[tuple[Any, ...]],
    Counter[tuple[Any, ...]],
    Counter[tuple[Any, ...]],
    Counter[tuple[Any, ...]],
    Counter[tuple[Any, ...]],
    Counter[tuple[Any, ...]],
]:
    entities = {entity.ref: _entity_identity(entity) for entity in payload.entities}
    mentions: Counter[tuple[Any, ...]] = Counter()
    for entity in payload.entities:
        for mention in entity.mentions:
            mentions[(entity.entity_type, mention.start_char, mention.end_char)] += 1

    claim_cores: Counter[tuple[Any, ...]] = Counter()
    evidence_spans: Counter[tuple[Any, ...]] = Counter()
    polarity: Counter[tuple[Any, ...]] = Counter()
    temporal: Counter[tuple[Any, ...]] = Counter()
    assertion_mode: Counter[tuple[Any, ...]] = Counter()
    hedging: Counter[tuple[Any, ...]] = Counter()
    attribution_chain: Counter[tuple[Any, ...]] = Counter()
    evidence_counts_by_claim: Counter[tuple[Any, ...]] = Counter()

    for raw_claim in payload.claims:
        claim = ClaimInput.model_validate(raw_claim)
        subject = entities[claim.subject_ref]
        if claim.object_entity_ref is not None:
            object_key: tuple[Any, ...] = ("entity", entities[claim.object_entity_ref])
        else:
            object_json = json.dumps(
                claim.object_value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            object_key = ("literal", object_json)
        core = (subject, claim.predicate_id, object_key)
        claim_cores[core] += 1
        polarity[(core, claim.polarity)] += 1
        temporal_value = (
            claim.valid_from,
            claim.valid_from_precision,
            claim.valid_to,
            claim.valid_to_precision,
        )
        temporal[(core, temporal_value)] += 1

        for evidence in claim.evidence:
            evidence_counts_by_claim[core] += 1
            evidence_spans[(core, evidence.start_char, evidence.end_char, evidence.quote)] += 1
            assertion_mode[(core, evidence.mode)] += 1
            hedging[(core, evidence.hedged)] += 1
            attribution = tuple(
                (entities[item.entity_ref] if item.entity_ref is not None else None, item.act)
                for item in evidence.attributions
            )
            attribution_chain[(core, attribution)] += 1

    return (
        mentions,
        claim_cores,
        evidence_spans,
        polarity,
        temporal,
        assertion_mode,
        hedging,
        attribution_chain,
        evidence_counts_by_claim,
    )


def _matched_instances(gold: Counter[Any], predicted: Counter[Any]) -> int:
    return sum((gold & predicted).values())


def evaluate_teacher_predictions(
    dataset_content: str,
    prediction_content: str,
    *,
    split: Literal["validation", "test"],
    reviewer_tokens: Mapping[str, str] | None = None,
) -> EvaluationReport:
    """Score predictions only against signed accepted validation/test examples.

    Prediction JSONL records contain exactly example_id and extraction. Each
    extraction contains exactly entities and claims. Missing predictions count
    as empty extractions; unknown or duplicate IDs fail closed.
    """
    if split not in {"validation", "test"}:
        raise ValueError("evaluation_split_must_be_validation_or_test")
    validate_teacher_dataset_jsonl(dataset_content, reviewer_tokens)
    if not isinstance(prediction_content, str):
        raise ValueError("prediction_content_must_be_text")
    try:
        prediction_bytes = prediction_content.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("prediction_content_must_be_utf8") from exc
    if len(prediction_bytes) > _MAX_PREDICTION_BYTES:
        raise ValueError("prediction_dataset_exceeds_64_mib_limit")

    gold_records: dict[str, TeacherDatasetRecord] = {}
    for line in dataset_content.splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        record = TeacherDatasetRecord.model_validate(raw)
        if record.split == split and record.annotation_status == "accepted":
            gold_records[record.example_id] = record
    if not gold_records:
        raise ValueError(f"no_signed_accepted_examples_in_{split}_split")

    prediction_lines = prediction_content.splitlines()
    if len(prediction_lines) > _MAX_PREDICTION_LINES:
        raise ValueError("prediction_dataset_exceeds_10000_lines")
    predictions: dict[str, ExtractionPayload] = {}
    for line_number, line in enumerate(prediction_lines, start=1):
        if not line.strip():
            raise ValueError(f"prediction_line_{line_number}_blank")
        if len(line.encode("utf-8")) > _MAX_PREDICTION_LINE_BYTES:
            raise ValueError(f"prediction_line_{line_number}_exceeds_5_mib_limit")
        try:
            raw_prediction = json.loads(
                line,
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_constant,
            )
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"prediction_line_{line_number}_invalid_json") from exc
        if not isinstance(raw_prediction, dict) or set(raw_prediction) != {"example_id", "extraction"}:
            raise ValueError(f"prediction_line_{line_number}_invalid_record_keys")
        example_id = raw_prediction.get("example_id")
        if not isinstance(example_id, str) or not example_id:
            raise ValueError(f"prediction_line_{line_number}_invalid_example_id")
        if example_id not in gold_records:
            raise ValueError(f"prediction_line_{line_number}_unknown_example_id")
        if example_id in predictions:
            raise ValueError(f"prediction_line_{line_number}_duplicate_example_id")
        extraction = raw_prediction.get("extraction")
        if not isinstance(extraction, dict) or set(extraction) != {"entities", "claims"}:
            raise ValueError(f"prediction_line_{line_number}_invalid_extraction_keys")
        try:
            payload = ExtractionPayload.model_validate({
                "extractor_name": "student.evaluation",
                "extractor_version": "1",
                "entities": extraction["entities"],
                "claims": extraction["claims"],
            })
            validate_extraction_payload(gold_records[example_id].source_text, payload)
        except (TypeError, ValueError, ValidationError) as exc:
            raise ValueError(f"prediction_line_{line_number}_invalid_extraction") from exc
        predictions[example_id] = payload

    gold_mentions: Counter[Any] = Counter()
    predicted_mentions: Counter[Any] = Counter()
    gold_claims: Counter[Any] = Counter()
    predicted_claims: Counter[Any] = Counter()
    gold_evidence: Counter[Any] = Counter()
    predicted_evidence: Counter[Any] = Counter()
    gold_polarity: Counter[Any] = Counter()
    predicted_polarity: Counter[Any] = Counter()
    gold_temporal: Counter[Any] = Counter()
    predicted_temporal: Counter[Any] = Counter()
    gold_modes: Counter[Any] = Counter()
    predicted_modes: Counter[Any] = Counter()
    gold_hedging: Counter[Any] = Counter()
    predicted_hedging: Counter[Any] = Counter()
    gold_attributions: Counter[Any] = Counter()
    predicted_attributions: Counter[Any] = Counter()
    gold_evidence_by_claim: Counter[Any] = Counter()
    predicted_evidence_by_claim: Counter[Any] = Counter()

    empty_payload = ExtractionPayload.model_validate({
        "extractor_name": "student.evaluation",
        "extractor_version": "1",
        "entities": [],
        "claims": [],
    })
    for example_id, gold_record in gold_records.items():
        gold_values = _normalized_extraction(gold_record.extraction)
        predicted_payload = predictions.get(example_id, empty_payload)
        predicted_values = _normalized_extraction(predicted_payload)
        for target, values in zip(
            (
                gold_mentions, gold_claims, gold_evidence, gold_polarity, gold_temporal,
                gold_modes, gold_hedging, gold_attributions, gold_evidence_by_claim,
            ),
            gold_values,
            strict=True,
        ):
            target.update(values)
        for target, values in zip(
            (
                predicted_mentions, predicted_claims, predicted_evidence, predicted_polarity,
                predicted_temporal, predicted_modes, predicted_hedging, predicted_attributions,
                predicted_evidence_by_claim,
            ),
            predicted_values,
            strict=True,
        ):
            target.update(values)

    matched_claims = _matched_instances(gold_claims, predicted_claims)
    matched_evidence = _matched_instances(gold_evidence_by_claim, predicted_evidence_by_claim)
    return EvaluationReport(
        split=split,
        examples=len(gold_records),
        predictions=len(predictions),
        missing_predictions=len(gold_records) - len(predictions),
        entity_mentions=_metric(gold_mentions, predicted_mentions),
        claims=_metric(gold_claims, predicted_claims),
        evidence_spans=_metric(gold_evidence, predicted_evidence),
        polarity=_accuracy(gold_polarity, predicted_polarity, matched_claims),
        temporal=_accuracy(gold_temporal, predicted_temporal, matched_claims),
        assertion_mode=_accuracy(gold_modes, predicted_modes, matched_evidence),
        hedging=_accuracy(gold_hedging, predicted_hedging, matched_evidence),
        attribution_chain=_accuracy(gold_attributions, predicted_attributions, matched_evidence),
    )
