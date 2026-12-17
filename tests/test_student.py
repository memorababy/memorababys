from __future__ import annotations

import hashlib
import json

import pytest

from memora.extractors import ProviderOutput
from memora.student import (
    LocalEntityStudentProvider,
    evaluate_entity_student,
    load_teacher_supervision_jsonl,
    predict_student_extraction,
    student_model_from_json,
    student_model_to_json,
    train_entity_student,
)


def _row(example_id: str, group_id: str, split: str, text: str, entities: list[tuple[str, str, str]]) -> dict:
    entity_rows = []
    for ref, entity_type, surface in entities:
        start = text.index(surface)
        entity_rows.append({
            "ref": ref,
            "entity_type": entity_type,
            "name": surface,
            "existing_entity_id": None,
            "identifier": None,
            "mentions": [{"start_char": start, "end_char": start + len(surface), "confidence": 1.0}],
        })
    return {
        "schema_version": 1,
        "example_id": example_id,
        "group_id": group_id,
        "split": split,
        "input_text": text,
        "source_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "target": {"entities": entity_rows, "claims": []},
        "supervision_source": "teacher_generated",
        "teacher_id": "gpt-6",
        "teacher_version": "gpt-6-prompt-v1",
    }


def _jsonl(*rows: dict) -> str:
    return "\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows) + "\n"


def _datasets() -> tuple[str, str]:
    train = _jsonl(
        _row("tr-1", "g-1", "train", "Ada Lovelace visits Oslo.", [
            ("ada", "person", "Ada Lovelace"), ("oslo", "place", "Oslo")]),
        _row("tr-2", "g-2", "train", "Northstar Labs hired Ben.", [
            ("northstar", "organization", "Northstar Labs"), ("ben", "person", "Ben")]),
        _row("tr-3", "g-3", "train", "Mara visited Bern yesterday.", [
            ("mara", "person", "Mara"), ("bern", "place", "Bern")]),
        _row("tr-4", "g-4", "train", "The robotics club met in Paris.", [
            ("club", "organization", "robotics club"), ("paris", "place", "Paris")]),
    )
    validation = _jsonl(_row(
        "va-1", "g-5", "validation", "Ada Lovelace moved to Oslo.", [
            ("ada", "person", "Ada Lovelace"), ("oslo", "place", "Oslo")]))
    return train, validation


def test_student_trains_and_reports_teacher_agreement_without_claiming_gold():
    train, validation = _datasets()
    result = train_entity_student(train, validation, epochs=20, seed=13)
    assert result.model.training_example_ids == ("tr-1", "tr-2", "tr-3", "tr-4")
    assert result.validation_report["supervision_source"] == "teacher_generated"
    assert result.validation_report["examples"] == 1
    assert result.validation_report["teacher_claims"] == 0
    assert result.validation_report["student_claims"] == 0
    assert "not human-verified" in result.validation_report["interpretation"]
    prediction = json.loads(result.validation_predictions_jsonl)
    assert set(prediction) == {"example_id", "extraction"}
    assert prediction["extraction"]["claims"] == []


def test_student_model_serialization_round_trip_is_stable():
    train, validation = _datasets()
    model = train_entity_student(train, validation).model
    encoded = student_model_to_json(model)
    restored = student_model_from_json(encoded)
    assert student_model_to_json(restored) == encoded
    text = "Ada Lovelace visited Oslo."
    assert predict_student_extraction(text, model) == predict_student_extraction(text, restored)


def test_local_provider_returns_provider_contract_and_explicit_claim_abstention():
    train, validation = _datasets()
    model = train_entity_student(train, validation).model
    output = LocalEntityStudentProvider(model).extract("Ada Lovelace visited Oslo.")
    assert isinstance(output, ProviderOutput)
    assert output.extractor_name == "memora.student.entity"
    assert output.structured_output["claims"] == []
    assert output.structured_output["entities"]


def test_teacher_loader_rejects_hash_tampering_and_wrong_provenance():
    train, _ = _datasets()
    row = json.loads(train.splitlines()[0])
    row["input_text"] += " altered"
    with pytest.raises(ValueError, match="source_hash_mismatch"):
        load_teacher_supervision_jsonl(_jsonl(row), expected_split="train")
    row = json.loads(train.splitlines()[0])
    row["supervision_source"] = "human_gold"
    with pytest.raises(ValueError, match="not_teacher_supervision"):
        load_teacher_supervision_jsonl(_jsonl(row), expected_split="train")


def test_student_training_rejects_group_leakage():
    train, validation = _datasets()
    row = json.loads(validation.splitlines()[0])
    row["group_id"] = "g-1"
    with pytest.raises(ValueError, match="group_leakage"):
        train_entity_student(train, _jsonl(row))


def test_student_loader_rejects_wrong_partition():
    train, _ = _datasets()
    with pytest.raises(ValueError, match="wrong_split"):
        load_teacher_supervision_jsonl(train, expected_split="validation")


def test_student_evaluator_refuses_train_split():
    train, validation = _datasets()
    model = train_entity_student(train, validation).model
    with pytest.raises(ValueError, match="validation_or_test"):
        evaluate_entity_student(model, train, expected_split="train")
