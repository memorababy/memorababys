from __future__ import annotations

import json

import pytest

from memora.training_readiness import assess_training_readiness


def _dataset(*records: dict) -> str:
    return "".join(json.dumps(record) + "\n" for record in records)


def _record(example_id: str, split: str, status: str) -> dict:
    return {
        "example_id": example_id,
        "split": split,
        "annotation_status": status,
    }


def test_readiness_reports_missing_signed_accepted_splits(monkeypatch):
    monkeypatch.setattr(
        "memora.training_readiness.validate_teacher_dataset_jsonl",
        lambda content, tokens: None,
    )
    report = assess_training_readiness(
        _dataset(
            _record("a", "train", "accepted"),
            _record("b", "validation", "proposed"),
            _record("c", "test", "rejected"),
        )
    )
    assert report.records == 3
    assert report.accepted_train == 1
    assert report.accepted_validation == 0
    assert report.accepted_test == 0
    assert report.blockers == (
        "no_signed_accepted_validation_examples",
        "no_signed_accepted_test_examples",
    )
    assert report.ready_for_model_integration is False


def test_readiness_passes_minimum_technical_gate_for_all_splits(monkeypatch):
    monkeypatch.setattr(
        "memora.training_readiness.validate_teacher_dataset_jsonl",
        lambda content, tokens: None,
    )
    report = assess_training_readiness(
        _dataset(
            _record("a", "train", "accepted"),
            _record("b", "validation", "accepted"),
            _record("c", "test", "accepted"),
            _record("d", "train", "rejected"),
        )
    )
    assert report.blockers == ()
    assert report.ready_for_model_integration is True
    assert report.rejected == 1


def test_readiness_does_not_bypass_dataset_signature_validation(monkeypatch):
    def reject(content, tokens):
        raise ValueError("invalid_review_signature")

    monkeypatch.setattr("memora.training_readiness.validate_teacher_dataset_jsonl", reject)
    with pytest.raises(ValueError, match="invalid_review_signature"):
        assess_training_readiness("{}\n")
