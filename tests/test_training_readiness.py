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



def test_readiness_checks_real_seed_dataset_and_reports_all_three_missing_splits():
    from pathlib import Path

    seed_path = Path(__file__).resolve().parents[1] / "training" / "seed" / "proposed.jsonl"
    report = assess_training_readiness(seed_path.read_text(encoding="utf-8"))

    assert report.records == 50
    assert report.proposed == 50
    assert report.accepted_train == 0
    assert report.accepted_validation == 0
    assert report.accepted_test == 0
    assert report.blockers == (
        "no_signed_accepted_train_examples",
        "no_signed_accepted_validation_examples",
        "no_signed_accepted_test_examples",
    )
    assert report.ready_for_model_integration is False


def test_readiness_accepts_only_records_with_valid_human_signatures():
    from pathlib import Path

    from memora.teacher_dataset import sign_teacher_dataset_record

    seed_path = Path(__file__).resolve().parents[1] / "training" / "seed" / "proposed.jsonl"
    records = [json.loads(line) for line in seed_path.read_text(encoding="utf-8").splitlines()]
    token = "readiness-test-secret-" + "s" * 40
    tokens = {"reviewer-test": token}
    signed_splits: set[str] = set()

    for record in records:
        if record["split"] in signed_splits:
            continue
        signed = sign_teacher_dataset_record(
            record,
            reviewer_id="reviewer-test",
            reviewer_token=token,
            decision="accepted",
        )
        record.clear()
        record.update(signed)
        signed_splits.add(record["split"])

    report = assess_training_readiness(_dataset(*records), tokens)

    assert report.accepted_train == 1
    assert report.accepted_validation == 1
    assert report.accepted_test == 1
    assert report.proposed == 47
    assert report.blockers == ()
    assert report.ready_for_model_integration is True
