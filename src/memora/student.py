"""CPU-only teacher-distilled entity-span student for MEMORA.

This first student learns entity mention boundaries and coarse types only.
It deliberately abstains on claims, relations, attribution, polarity and time.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from memora.claims import ExtractionPayload
from memora.extractors import ProviderOutput
from memora.teacher_dataset import split_jsonl_lines, validate_extraction_payload

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MAX_DATASET_BYTES = 64 * 1024 * 1024
_MAX_DATASET_LINES = 10_000
_MAX_LINE_BYTES = 5 * 1024 * 1024
_MAX_MODEL_BYTES = 10 * 1024 * 1024
_EXPORT_KEYS = {
    "schema_version", "example_id", "group_id", "split", "input_text",
    "source_sha256", "target", "supervision_source", "teacher_id", "teacher_version",
}
_MODEL_ALGORITHM = "averaged-perceptron-entity-bio-v1"


@dataclass(frozen=True, slots=True)
class _Token:
    text: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class TeacherExample:
    example_id: str
    group_id: str
    input_text: str
    target: dict[str, Any]


@dataclass(frozen=True, slots=True)
class EntityStudentModel:
    schema_version: int
    algorithm: str
    epochs: int
    seed: int
    teacher_id: str
    teacher_version: str
    train_digest_sha256: str
    training_example_ids: tuple[str, ...]
    boundary_weights: dict[str, dict[str, float]]
    type_weights: dict[str, dict[str, float]]


@dataclass(frozen=True, slots=True)
class StudentTrainingResult:
    model: EntityStudentModel
    validation_report: dict[str, Any]
    validation_predictions_jsonl: str


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_json_object_key")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"nonstandard_json_constant:{value}")


def load_teacher_supervision_jsonl(content: str, *, expected_split: str) -> list[TeacherExample]:
    """Fail closed on stale, untrusted, cross-split or source-mismatched exports."""
    if expected_split not in {"train", "validation", "test"}:
        raise ValueError("invalid_student_dataset_split")
    if not isinstance(content, str):
        raise ValueError("student_dataset_must_be_text")
    try:
        encoded = content.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("student_dataset_must_be_utf8") from exc
    if len(encoded) > _MAX_DATASET_BYTES:
        raise ValueError("student_dataset_exceeds_64_mib")
    lines = split_jsonl_lines(content)
    if len(lines) > _MAX_DATASET_LINES:
        raise ValueError("student_dataset_exceeds_10000_lines")

    examples: list[TeacherExample] = []
    example_ids: set[str] = set()
    source_hashes: set[str] = set()
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        if len(line.encode("utf-8")) > _MAX_LINE_BYTES:
            raise ValueError(f"student_line_{line_number}_exceeds_5_mib")
        try:
            row = json.loads(
                line,
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_constant,
            )
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"student_line_{line_number}_invalid_json") from exc
        if not isinstance(row, dict) or set(row) != _EXPORT_KEYS:
            raise ValueError(f"student_line_{line_number}_invalid_export_keys")
        if isinstance(row["schema_version"], bool) or row["schema_version"] != 1:
            raise ValueError(f"student_line_{line_number}_unsupported_schema")
        if row["split"] != expected_split:
            raise ValueError(f"student_line_{line_number}_wrong_split")
        if row["supervision_source"] != "teacher_generated":
            raise ValueError(f"student_line_{line_number}_not_teacher_supervision")
        if row["teacher_id"] != "gpt-6" or row["teacher_version"] != "gpt-6-prompt-v1":
            raise ValueError(f"student_line_{line_number}_unexpected_teacher")

        example_id, group_id, source = row["example_id"], row["group_id"], row["input_text"]
        source_hash = row["source_sha256"]
        if not isinstance(example_id, str) or not example_id or example_id in example_ids:
            raise ValueError(f"student_line_{line_number}_invalid_or_duplicate_example_id")
        if not isinstance(group_id, str) or not group_id:
            raise ValueError(f"student_line_{line_number}_invalid_group_id")
        if not isinstance(source, str) or not source.strip() or len(source) > 100_000 or "\x00" in source:
            raise ValueError(f"student_line_{line_number}_invalid_source_text")
        if not isinstance(source_hash, str) or not _SHA256_RE.fullmatch(source_hash):
            raise ValueError(f"student_line_{line_number}_source_hash_invalid")
        actual_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
        if actual_hash != source_hash:
            raise ValueError(f"student_line_{line_number}_source_hash_mismatch")
        if source_hash in source_hashes:
            raise ValueError(f"student_line_{line_number}_duplicate_source_hash")

        target = row["target"]
        if not isinstance(target, dict) or set(target) != {"entities", "claims"}:
            raise ValueError(f"student_line_{line_number}_invalid_target_shape")
        try:
            payload = ExtractionPayload.model_validate({
                "extractor_name": "gpt6.teacher",
                "extractor_version": "gpt-6-prompt-v1",
                "entities": target["entities"],
                "claims": target["claims"],
            })
            validate_extraction_payload(source, payload)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"student_line_{line_number}_invalid_teacher_target") from exc

        example_ids.add(example_id)
        source_hashes.add(source_hash)
        examples.append(TeacherExample(
            example_id=example_id,
            group_id=group_id,
            input_text=source,
            target=payload.model_dump(mode="json", include={"entities", "claims"}),
        ))
    if not examples:
        raise ValueError(f"student_{expected_split}_dataset_empty")
    return examples


def _tokenize(text: str) -> list[_Token]:
    return [_Token(match.group(0), match.start(), match.end()) for match in _TOKEN_RE.finditer(text)]


def _shape(value: str) -> str:
    pieces: list[str] = []
    for char in value:
        marker = "X" if char.isupper() else "x" if char.islower() else "d" if char.isdigit() else char
        if not pieces or pieces[-1] != marker:
            pieces.append(marker)
    return "".join(pieces)[:16]


def _token_features(tokens: list[_Token], index: int) -> dict[str, float]:
    token = tokens[index].text
    previous = tokens[index - 1].text if index else "<BOS>"
    following = tokens[index + 1].text if index + 1 < len(tokens) else "<EOS>"
    previous2 = tokens[index - 2].text if index > 1 else "<BOS2>"
    following2 = tokens[index + 2].text if index + 2 < len(tokens) else "<EOS2>"
    lower = token.casefold()
    features: dict[str, float] = {
        "bias": 1.0,
        f"w0={lower}": 1.0,
        f"w-1={previous.casefold()}": 1.0,
        f"w+1={following.casefold()}": 1.0,
        f"w-2={previous2.casefold()}": 1.0,
        f"w+2={following2.casefold()}": 1.0,
        f"shape={_shape(token)}": 1.0,
        f"length={min(len(token), 16)}": 1.0,
        f"prev_pair={previous.casefold()}|{lower}": 1.0,
        f"next_pair={lower}|{following.casefold()}": 1.0,
    }
    for size in range(1, min(4, len(lower)) + 1):
        features[f"prefix{size}={lower[:size]}"] = 1.0
        features[f"suffix{size}={lower[-size:]}"] = 1.0
    if token.istitle():
        features["is_title"] = 1.0
    if token.isupper():
        features["is_upper"] = 1.0
    if any(char.isdigit() for char in token):
        features["has_digit"] = 1.0
    if index == 0:
        features["at_start"] = 1.0
    if index > 0 and previous in {".", "!", "?"}:
        features["after_sentence_end"] = 1.0
    return features


def _span_features(tokens: list[_Token], first: int, last: int) -> dict[str, float]:
    words = [token.text.casefold() for token in tokens[first:last + 1]]
    surface = " ".join(words)
    before = tokens[first - 1].text.casefold() if first else "<BOS>"
    after = tokens[last + 1].text.casefold() if last + 1 < len(tokens) else "<EOS>"
    return {
        "bias": 1.0,
        f"surface={unicodedata.normalize('NFKC', surface).casefold()}": 1.0,
        f"first={words[0]}": 1.0,
        f"last={words[-1]}": 1.0,
        f"before={before}": 1.0,
        f"after={after}": 1.0,
        f"length_tokens={min(len(words), 8)}": 1.0,
        f"shape={_shape(surface)}": 1.0,
        f"initial_capital={int(tokens[first].text.istitle())}": 1.0,
        f"final_capital={int(tokens[last].text.istitle())}": 1.0,
    }


def _predict_label(weights: Mapping[str, Mapping[str, float]], features: Mapping[str, float]) -> str:
    scores = {
        label: sum(values.get(feature, 0.0) * value for feature, value in features.items())
        for label, values in weights.items()
    }
    if not scores:
        raise ValueError("student_model_has_no_labels")
    return min(scores, key=lambda label: (-scores[label], 0 if label == "O" else 1, label))


def _fit_averaged_perceptron(
    samples: list[tuple[dict[str, float], str]],
    *,
    epochs: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    labels = sorted({label for _, label in samples})
    if not labels or not samples:
        raise ValueError("student_training_samples_empty")
    weights: dict[str, dict[str, float]] = {label: {} for label in labels}
    totals: dict[tuple[str, str], float] = defaultdict(float)
    timestamps: dict[tuple[str, str], int] = {}
    steps = 0
    rng = random.Random(seed)
    order = list(range(len(samples)))
    for _ in range(epochs):
        rng.shuffle(order)
        for sample_index in order:
            features, gold = samples[sample_index]
            predicted = _predict_label(weights, features)
            steps += 1
            if predicted == gold:
                continue
            for label, direction in ((gold, 1.0), (predicted, -1.0)):
                label_weights = weights[label]
                for feature, value in features.items():
                    key = (label, feature)
                    previous_step = timestamps.get(key, 0)
                    totals[key] += (steps - previous_step) * label_weights.get(feature, 0.0)
                    timestamps[key] = steps
                    updated = label_weights.get(feature, 0.0) + direction * value
                    if updated:
                        label_weights[feature] = updated
                    else:
                        label_weights.pop(feature, None)
    averaged: dict[str, dict[str, float]] = {label: {} for label in labels}
    for label, label_weights in weights.items():
        for feature, current_weight in label_weights.items():
            key = (label, feature)
            total = totals[key] + (steps - timestamps.get(key, 0)) * current_weight
            average = total / max(1, steps)
            if average:
                averaged[label][feature] = average
    return averaged


def train_entity_student(
    train_content: str,
    validation_content: str,
    *,
    epochs: int = 20,
    seed: int = 13,
) -> StudentTrainingResult:
    """Train only on train; select/report only on the disjoint validation split."""
    if isinstance(epochs, bool) or not isinstance(epochs, int) or not 1 <= epochs <= 200:
        raise ValueError("student_epochs_must_be_between_1_and_200")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**31 - 1:
        raise ValueError("student_seed_out_of_range")
    train = load_teacher_supervision_jsonl(train_content, expected_split="train")
    validation = load_teacher_supervision_jsonl(validation_content, expected_split="validation")
    train_ids = {item.example_id for item in train}
    train_groups = {item.group_id for item in train}
    if train_ids & {item.example_id for item in validation}:
        raise ValueError("student_example_leakage_across_train_validation")
    if train_groups & {item.group_id for item in validation}:
        raise ValueError("student_group_leakage_across_train_validation")

    boundary_samples: list[tuple[dict[str, float], str]] = []
    type_samples: list[tuple[dict[str, float], str]] = []
    for example in train:
        tokens = _tokenize(example.input_text)
        token_labels = ["O"] * len(tokens)
        for entity in example.target["entities"]:
            entity_type = entity["entity_type"]
            for mention in entity["mentions"]:
                start, end = mention["start_char"], mention["end_char"]
                token_indices = [
                    index for index, token in enumerate(tokens)
                    if token.start >= start and token.end <= end
                ]
                if (
                    not token_indices
                    or tokens[token_indices[0]].start != start
                    or tokens[token_indices[-1]].end != end
                    or token_indices != list(range(token_indices[0], token_indices[-1] + 1))
                ):
                    raise ValueError(f"{example.example_id}:mention_not_token_aligned")
                if any(token_labels[index] != "O" for index in token_indices):
                    raise ValueError(f"{example.example_id}:overlapping_entity_mentions")
                token_labels[token_indices[0]] = "B"
                for token_index in token_indices[1:]:
                    token_labels[token_index] = "I"
                type_samples.append((_span_features(tokens, token_indices[0], token_indices[-1]), entity_type))
        boundary_samples.extend(
            (_token_features(tokens, index), label)
            for index, label in enumerate(token_labels)
        )

    boundary_weights = _fit_averaged_perceptron(boundary_samples, epochs=epochs, seed=seed)
    type_weights = _fit_averaged_perceptron(type_samples, epochs=epochs, seed=seed + 1)
    model = EntityStudentModel(
        schema_version=1,
        algorithm=_MODEL_ALGORITHM,
        epochs=epochs,
        seed=seed,
        teacher_id="gpt-6",
        teacher_version="gpt-6-prompt-v1",
        train_digest_sha256=hashlib.sha256(train_content.encode("utf-8")).hexdigest(),
        training_example_ids=tuple(item.example_id for item in train),
        boundary_weights=boundary_weights,
        type_weights=type_weights,
    )
    report, predictions = evaluate_entity_student(model, validation_content, expected_split="validation")
    return StudentTrainingResult(model, report, predictions)


def predict_entity_mentions(text: str, model: EntityStudentModel) -> list[dict[str, Any]]:
    """Predict source-extractive mention spans and coarse types."""
    if not isinstance(text, str) or not text.strip() or len(text) > 100_000 or "\x00" in text:
        raise ValueError("student_source_text_invalid")
    tokens = _tokenize(text)
    if not tokens:
        return []
    labels = [_predict_label(model.boundary_weights, _token_features(tokens, i)) for i in range(len(tokens))]
    spans: list[tuple[int, int]] = []
    start: int | None = None
    last: int | None = None
    for index, label in enumerate(labels):
        if label == "O":
            if start is not None and last is not None:
                spans.append((start, last))
            start = None
            last = None
        elif label == "B":
            if start is not None and last is not None:
                spans.append((start, last))
            start = index
            last = index
        elif label == "I":
            if start is None:
                start = index
            last = index
        else:
            raise ValueError("student_model_unknown_boundary_label")
    if start is not None and last is not None:
        spans.append((start, last))

    entities: list[dict[str, Any]] = []
    for number, (first, final) in enumerate(spans, start=1):
        start_char, end_char = tokens[first].start, tokens[final].end
        surface = text[start_char:end_char]
        if not surface.strip():
            continue
        entity_type = _predict_label(model.type_weights, _span_features(tokens, first, final))
        entities.append({
            "ref": f"student-entity-{number:04d}",
            "entity_type": entity_type,
            "name": surface,
            # Fixed and uncalibrated; this is not a probability.
            "mentions": [{"start_char": start_char, "end_char": end_char, "confidence": 0.5}],
        })
    return entities


def predict_student_extraction(text: str, model: EntityStudentModel) -> dict[str, Any]:
    """Return MEMORA's two-key extraction contract while abstaining on claims."""
    return {"entities": predict_entity_mentions(text, model), "claims": []}


def evaluate_entity_student(
    model: EntityStudentModel,
    dataset_content: str,
    *,
    expected_split: str,
) -> tuple[dict[str, Any], str]:
    """Measure exact span and typed-span agreement with GPT-6, never human-gold accuracy."""
    if expected_split not in {"validation", "test"}:
        raise ValueError("student_evaluation_split_must_be_validation_or_test")
    examples = load_teacher_supervision_jsonl(dataset_content, expected_split=expected_split)
    span_tp = span_fp = span_fn = typed_tp = typed_fp = typed_fn = teacher_claims = 0
    predictions: list[str] = []
    for example in examples:
        predicted = predict_entity_mentions(example.input_text, model)
        gold_spans = {
            (mention["start_char"], mention["end_char"])
            for entity in example.target["entities"] for mention in entity["mentions"]
        }
        predicted_spans = {
            (mention["start_char"], mention["end_char"])
            for entity in predicted for mention in entity["mentions"]
        }
        gold_typed = {
            (entity["entity_type"], mention["start_char"], mention["end_char"])
            for entity in example.target["entities"] for mention in entity["mentions"]
        }
        predicted_typed = {
            (entity["entity_type"], mention["start_char"], mention["end_char"])
            for entity in predicted for mention in entity["mentions"]
        }
        span_tp += len(gold_spans & predicted_spans)
        span_fp += len(predicted_spans - gold_spans)
        span_fn += len(gold_spans - predicted_spans)
        typed_tp += len(gold_typed & predicted_typed)
        typed_fp += len(predicted_typed - gold_typed)
        typed_fn += len(gold_typed - predicted_typed)
        teacher_claims += len(example.target["claims"])
        predictions.append(json.dumps({
            "example_id": example.example_id,
            "extraction": {"entities": predicted, "claims": []},
        }, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False))

    def metric(tp: int, fp: int, fn: int) -> dict[str, Any]:
        precision = tp / (tp + fp) if tp + fp else (1.0 if fn == 0 else 0.0)
        recall = tp / (tp + fn) if tp + fn else (1.0 if fp == 0 else 0.0)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "true_positive": tp, "false_positive": fp, "false_negative": fn,
            "precision": precision, "recall": recall, "f1": f1,
        }

    report = {
        "split": expected_split,
        "examples": len(examples),
        "predictions": len(examples),
        "supervision_source": "teacher_generated",
        "teacher_id": model.teacher_id,
        "teacher_version": model.teacher_version,
        "entity_mentions_by_span": metric(span_tp, span_fp, span_fn),
        "entity_mentions_by_type_and_span": metric(typed_tp, typed_fp, typed_fn),
        "teacher_claims": teacher_claims,
        "student_claims": 0,
        "claim_prediction_coverage": 0.0 if teacher_claims else None,
        "interpretation": (
            "Teacher agreement only. This entity-only student deliberately abstains on claims, "
            "relations, attribution, polarity and time. GPT-generated references are not "
            "human-verified ground truth."
        ),
    }
    return report, "\n".join(predictions) + "\n"


def student_model_to_json(model: EntityStudentModel) -> str:
    payload = {
        "schema_version": model.schema_version,
        "algorithm": model.algorithm,
        "epochs": model.epochs,
        "seed": model.seed,
        "teacher_id": model.teacher_id,
        "teacher_version": model.teacher_version,
        "train_digest_sha256": model.train_digest_sha256,
        "training_example_ids": list(model.training_example_ids),
        "boundary_weights": model.boundary_weights,
        "type_weights": model.type_weights,
    }
    try:
        content = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise ValueError("student_model_not_serializable") from exc
    if len(content.encode("utf-8")) > _MAX_MODEL_BYTES:
        raise ValueError("student_model_exceeds_10_mib")
    return content


def student_model_from_json(content: str) -> EntityStudentModel:
    if not isinstance(content, str):
        raise ValueError("student_model_must_be_text")
    try:
        encoded = content.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("student_model_must_be_utf8") from exc
    if len(encoded) > _MAX_MODEL_BYTES:
        raise ValueError("student_model_exceeds_10_mib")
    try:
        payload = json.loads(content, object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError("student_model_invalid_json") from exc
    required = {
        "schema_version", "algorithm", "epochs", "seed", "teacher_id", "teacher_version",
        "train_digest_sha256", "training_example_ids", "boundary_weights", "type_weights",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("student_model_invalid_shape")
    if (
        isinstance(payload["schema_version"], bool)
        or payload["schema_version"] != 1
        or payload["algorithm"] != _MODEL_ALGORITHM
    ):
        raise ValueError("student_model_unsupported_version")
    if payload["teacher_id"] != "gpt-6" or payload["teacher_version"] != "gpt-6-prompt-v1":
        raise ValueError("student_model_untrusted_teacher")
    if isinstance(payload["epochs"], bool) or not isinstance(payload["epochs"], int) or not 1 <= payload["epochs"] <= 200:
        raise ValueError("student_model_epochs_invalid")
    if isinstance(payload["seed"], bool) or not isinstance(payload["seed"], int) or not 0 <= payload["seed"] <= 2**31 - 1:
        raise ValueError("student_model_seed_invalid")
    if (
        not isinstance(payload["training_example_ids"], list)
        or not payload["training_example_ids"]
        or any(not isinstance(item, str) or not item for item in payload["training_example_ids"])
        or len(payload["training_example_ids"]) != len(set(payload["training_example_ids"]))
    ):
        raise ValueError("student_model_training_examples_missing")
    if not isinstance(payload["train_digest_sha256"], str) or not _SHA256_RE.fullmatch(payload["train_digest_sha256"]):
        raise ValueError("student_model_training_digest_invalid")

    clean_weights: dict[str, dict[str, dict[str, float]]] = {}
    for field in ("boundary_weights", "type_weights"):
        weights = payload[field]
        if not isinstance(weights, dict) or not weights:
            raise ValueError(f"student_model_{field}_invalid")
        clean: dict[str, dict[str, float]] = {}
        for label, features in weights.items():
            if not isinstance(label, str) or not isinstance(features, dict):
                raise ValueError(f"student_model_{field}_invalid")
            clean_features: dict[str, float] = {}
            for feature, value in features.items():
                if (
                    not isinstance(feature, str) or isinstance(value, bool)
                    or not isinstance(value, (int, float)) or not math.isfinite(value)
                ):
                    raise ValueError(f"student_model_{field}_invalid_weight")
                clean_features[feature] = float(value)
            clean[label] = clean_features
        clean_weights[field] = clean
    if set(clean_weights["boundary_weights"]) != {"B", "I", "O"}:
        raise ValueError("student_model_boundary_labels_invalid")
    return EntityStudentModel(
        schema_version=1,
        algorithm=_MODEL_ALGORITHM,
        epochs=payload["epochs"],
        seed=payload["seed"],
        teacher_id="gpt-6",
        teacher_version="gpt-6-prompt-v1",
        train_digest_sha256=payload["train_digest_sha256"],
        training_example_ids=tuple(payload["training_example_ids"]),
        boundary_weights=clean_weights["boundary_weights"],
        type_weights=clean_weights["type_weights"],
    )


class LocalEntityStudentProvider:
    """Local offline ExtractionProvider adapter; predictions contain no claims."""

    @property
    def provider_id(self) -> str:
        return "local-entity-student"

    def __init__(self, model: EntityStudentModel) -> None:
        self._model = model

    def extract(self, text: str) -> ProviderOutput:
        return ProviderOutput(
            extractor_name="memora.student.entity",
            extractor_version="entity-span-v1",
            structured_output=predict_student_extraction(text, self._model),
        )
