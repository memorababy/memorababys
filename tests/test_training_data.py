from __future__ import annotations

# ruff: noqa: I001

import json
import pathlib

import memora.training_data as training_data


DATASET_PATH = pathlib.Path(__file__).parents[1] / "datasets" / "synthetic" / "seed.jsonl"


def _read_seed() -> list[dict]:
    return [json.loads(line) for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()]


def test_seed_dataset_is_valid_but_not_yet_training_eligible():
    report = training_data.validate_training_jsonl(DATASET_PATH.read_text(encoding="utf-8"))
    assert report.ok
    assert report.total_records == 10
    assert report.valid_records == 10
    assert report.pending_records == 10
    assert report.approved_records == 0
    assert report.training_eligible_records == 0


def test_only_approved_records_are_exported():
    records = _read_seed()
    records[0]["review"] = {
        "status": "approved",
        "reviewer_id": "reviewer-01",
        "reviewed_at": "2026-12-14T12:00:00Z",
        "notes": "Checked source, speaker chain and exact quote.",
    }
    contents = "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n"
    report = training_data.validate_training_jsonl(contents)
    assert report.ok
    assert report.training_eligible_records == 1

    exported = training_data.export_approved_training_jsonl(contents).splitlines()
    assert len(exported) == 1
    row = json.loads(exported[0])
    assert row["example_id"] == "memora-syn-0001"
    assert set(row) == {"example_id", "source_text", "target"}


def test_bad_evidence_quote_is_rejected():
    records = _read_seed()
    records[0]["target"]["claims"][0]["evidence"][0]["quote"] = "not in source"
    report = training_data.validate_training_jsonl(json.dumps(records[0], ensure_ascii=False))
    assert not report.ok
    assert "claim_0_evidence_quote_mismatch" in {issue.code for issue in report.issues}


def test_unknown_claim_entity_reference_is_rejected():
    records = _read_seed()
    records[1]["target"]["claims"][0]["subject_ref"] = "unknown_person"
    report = training_data.validate_training_jsonl(json.dumps(records[1], ensure_ascii=False))
    assert not report.ok
    assert "claim_0_subject_unknown" in {issue.code for issue in report.issues}


def test_non_synthetic_record_is_rejected():
    records = _read_seed()
    records[0]["provenance"]["data_class"] = "real"
    report = training_data.validate_training_jsonl(json.dumps(records[0], ensure_ascii=False))
    assert not report.ok
    assert "non_synthetic_record" in {issue.code for issue in report.issues}


def test_duplicate_example_ids_are_rejected():
    record = _read_seed()[0]
    contents = "\n".join(
        [json.dumps(record, ensure_ascii=False), json.dumps(record, ensure_ascii=False)]
    )
    report = training_data.validate_training_jsonl(contents)
    assert not report.ok
    assert "duplicate_example_id" in {issue.code for issue in report.issues}


def test_pending_record_cannot_claim_a_reviewer():
    record = _read_seed()[0]
    record["review"]["reviewer_id"] = "someone"
    report = training_data.validate_training_jsonl(json.dumps(record, ensure_ascii=False))
    assert not report.ok
    assert "pending_review_must_not_name_reviewer" in {issue.code for issue in report.issues}


def test_approval_requires_a_reviewer_and_timezone_aware_timestamp():
    record = _read_seed()[0]
    record["review"] = {
        "status": "approved",
        "reviewer_id": "reviewer-01",
        "reviewed_at": "2026-12-14T12:00:00",
        "notes": None,
    }
    report = training_data.validate_training_jsonl(json.dumps(record, ensure_ascii=False))
    assert not report.ok
    assert "completed_review_requires_reviewer_and_timestamp" in {issue.code for issue in report.issues}


def test_unicode_offsets_are_python_character_offsets():
    text = '😀 Linus said "I eat cakes."'
    linus_start = len(text[:text.index("Linus")])
    quote_start = len(text[:text.index("I eat cakes")])
    record = _read_seed()[0]
    record["example_id"] = "unicode-offset-test"
    record["source_text"] = text
    record["target"]["entities"][0]["mentions"] = [{
        "start_char": linus_start,
        "end_char": linus_start + len("Linus"),
        "confidence": 1.0,
    }]
    record["target"]["claims"][0]["evidence"][0] = {
        "start_char": quote_start,
        "end_char": quote_start + len("I eat cakes"),
        "quote": "I eat cakes",
        "mode": "reported",
        "hedged": False,
        "extraction_confidence": 0.95,
        "attributions": [
            {"entity_ref": None, "act": "said"},
            {"entity_ref": "linus", "act": "said"},
        ],
    }
    report = training_data.validate_training_jsonl(json.dumps(record, ensure_ascii=False))
    assert report.ok


def test_malformed_json_line_fails_closed():
    report = training_data.validate_training_jsonl('{"example_id":"ok"}\nnot-json')
    assert not report.ok
    assert "invalid_json" in {issue.code for issue in report.issues}


def test_blank_lines_and_duplicate_json_keys_are_rejected():
    blank_report = training_data.validate_training_jsonl("\n")
    assert "blank_line" in {issue.code for issue in blank_report.issues}

    duplicate_key = '{"schema_version":1,"schema_version":1}'
    duplicate_report = training_data.validate_training_jsonl(duplicate_key)
    assert "invalid_json" in {issue.code for issue in duplicate_report.issues}


def test_unhashable_review_status_is_rejected_without_crashing():
    record = _read_seed()[0]
    record["review"]["status"] = ["approved"]
    report = training_data.validate_training_jsonl(json.dumps(record, ensure_ascii=False))
    assert not report.ok
    assert "review_status_invalid" in {issue.code for issue in report.issues}


def test_export_refuses_any_dataset_with_validation_errors():
    records = _read_seed()
    records[0]["target"]["claims"][0]["evidence"][0]["quote"] = "bad"
    contents = json.dumps(records[0], ensure_ascii=False)
    try:
        training_data.export_approved_training_jsonl(contents)
    except ValueError as exc:
        assert str(exc) == "training dataset validation failed"
    else:
        raise AssertionError("invalid data was exported")


def test_cli_validates_and_exports_only_approved_records(tmp_path, capsys):
    records = _read_seed()
    records[0]["review"] = {
        "status": "approved",
        "reviewer_id": "reviewer-01",
        "reviewed_at": "2026-12-14T12:00:00Z",
        "notes": "Independently reviewed.",
    }
    input_path = tmp_path / "reviewed.jsonl"
    output_path = tmp_path / "approved.jsonl"
    input_path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )
    assert training_data.main([str(input_path), "--approved-output", str(output_path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["training_eligible_records"] == 1
    assert result["exported_records"] == 1
    assert len(output_path.read_text(encoding="utf-8").splitlines()) == 1


def test_empty_dataset_is_rejected():
    report = training_data.validate_training_jsonl("")
    assert not report.ok
    assert {issue.code for issue in report.issues} == {"empty_dataset"}
