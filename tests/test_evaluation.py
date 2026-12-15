from __future__ import annotations

import hashlib
import json

import pytest

from memora.evaluation import evaluate_teacher_predictions
from memora.teacher_dataset import sign_teacher_dataset_record


def _accepted_test_record(token: str, *, source_text: str | None = None) -> dict:
    source = source_text if source_text is not None else 'Ada said, "I like pears."'
    quote = "I like pears"
    quote_start = source.index(quote)
    record = {
        "schema_version": 1,
        "example_id": "evaluation-example-1",
        "group_id": "evaluation-story-1",
        "split": "test",
        "synthetic": True,
        "source_text": source,
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "teacher_id": "gpt-6",
        "teacher_version": "proposal-v1",
        "annotation_status": "proposed",
        "review": None,
        "extraction": {
            "extractor_name": "gpt-6.teacher",
            "extractor_version": "proposal-v1",
            "entities": [{
                "ref": "ada",
                "entity_type": "person",
                "name": "Ada",
                "mentions": [{
                    "start_char": 0,
                    "end_char": 3,
                    "confidence": 1.0,
                }],
            }],
            "claims": [{
                "subject_ref": "ada",
                "predicate_id": "has_attribute",
                "object_value": "likes pears",
                "evidence": [{
                    "start_char": quote_start,
                    "end_char": quote_start + len(quote),
                    "quote": quote,
                    "mode": "stated",
                    "hedged": False,
                    "extraction_confidence": 0.9,
                    "attributions": [{"entity_ref": "ada", "act": "said"}],
                }],
            }],
        },
    }
    return sign_teacher_dataset_record(
        record,
        reviewer_id="reviewer-one",
        reviewer_token=token,
        decision="accepted",
    )


def _prediction(*, polarity: str = "affirmed", object_value: str = "likes pears") -> dict:
    source = 'Ada said, "I like pears."'
    quote = "I like pears"
    quote_start = source.index(quote)
    return {
        "example_id": "evaluation-example-1",
        "extraction": {
            "entities": [{
                "ref": "student_person_1",
                "entity_type": "person",
                "name": "Ada",
                "mentions": [{
                    "start_char": 0,
                    "end_char": 3,
                    "confidence": 0.99,
                }],
            }],
            "claims": [{
                "subject_ref": "student_person_1",
                "predicate_id": "has_attribute",
                "object_value": object_value,
                "polarity": polarity,
                "evidence": [{
                    "start_char": quote_start,
                    "end_char": quote_start + len(quote),
                    "quote": quote,
                    "mode": "stated",
                    "hedged": False,
                    "extraction_confidence": 0.95,
                    "attributions": [{"entity_ref": "student_person_1", "act": "said"}],
                }],
            }],
        },
    }


def _jsonl(*records: dict) -> str:
    return "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n"


@pytest.mark.parametrize("separator", ["\\u2028", "\\u2029", "\\u0085"])
def test_evaluator_preserves_unicode_line_separators_in_gold_and_predictions(separator):
    token = "evaluation-secret-" + "e" * 40
    source = f'Ada said, "I like pears."{separator}A second sentence.'
    gold = _accepted_test_record(token, source_text=source)
    prediction = _prediction()
    prediction["extraction"]["entities"][0]["name"] = f"Ada{separator}Lovelace"

    report = evaluate_teacher_predictions(
        _jsonl(gold),
        _jsonl(prediction),
        split="test",
        reviewer_tokens={"reviewer-one": token},
    )

    assert report.examples == 1
    assert report.predictions == 1
    assert report.claims.f1 == 1.0


def test_evaluator_accepts_crlf_jsonl_records():
    token = "evaluation-secret-" + "e" * 40
    gold = _accepted_test_record(token)
    prediction = _prediction()
    report = evaluate_teacher_predictions(
        _jsonl(gold).replace("\\n", "\\r\\n"),
        _jsonl(prediction).replace("\\n", "\\r\\n"),
        split="test",
        reviewer_tokens={"reviewer-one": token},
    )
    assert report.predictions == 1


def test_evaluator_scores_exact_student_output_independent_of_entity_ref_names():
    token = "evaluation-secret-" + "e" * 40
    gold = _accepted_test_record(token)
    predictions = _jsonl(_prediction())

    report = evaluate_teacher_predictions(
        _jsonl(gold),
        predictions,
        split="test",
        reviewer_tokens={"reviewer-one": token},
    )

    assert report.examples == 1
    assert report.predictions == 1
    assert report.missing_predictions == 0
    assert report.entity_mentions.f1 == 1.0
    assert report.claims.f1 == 1.0
    assert report.evidence_spans.f1 == 1.0
    assert report.polarity.accuracy == 1.0
    assert report.temporal.accuracy == 1.0
    assert report.assertion_mode.accuracy == 1.0
    assert report.hedging.accuracy == 1.0
    assert report.attribution_chain.accuracy == 1.0


def test_evaluator_separates_claim_detection_from_polarity_accuracy():
    token = "evaluation-secret-" + "e" * 40
    gold = _accepted_test_record(token)
    predictions = _jsonl(_prediction(polarity="negated"))

    report = evaluate_teacher_predictions(
        _jsonl(gold),
        predictions,
        split="test",
        reviewer_tokens={"reviewer-one": token},
    )

    assert report.claims.f1 == 1.0
    assert report.polarity.accuracy == 0.0


def test_evaluator_counts_missing_predictions_as_abstentions():
    token = "evaluation-secret-" + "e" * 40
    gold = _accepted_test_record(token)

    report = evaluate_teacher_predictions(
        _jsonl(gold),
        "",
        split="test",
        reviewer_tokens={"reviewer-one": token},
    )

    assert report.predictions == 0
    assert report.missing_predictions == 1
    assert report.entity_mentions.false_negative == 1
    assert report.claims.false_negative == 1
    assert report.polarity.accuracy is None


def test_evaluator_rejects_unreviewed_or_unsigned_gold_records():
    token = "evaluation-secret-" + "e" * 40
    record = _accepted_test_record(token)
    record["review"]["signature"] = "0" * 64
    with pytest.raises(ValueError, match="invalid_review_signature"):
        evaluate_teacher_predictions(
            _jsonl(record),
            _jsonl(_prediction()),
            split="test",
            reviewer_tokens={"reviewer-one": token},
        )


def test_evaluator_rejects_unknown_and_duplicate_prediction_ids():
    token = "evaluation-secret-" + "e" * 40
    gold = _accepted_test_record(token)
    unknown = _prediction()
    unknown["example_id"] = "not-in-gold"
    with pytest.raises(ValueError, match="unknown_example_id"):
        evaluate_teacher_predictions(
            _jsonl(gold),
            _jsonl(unknown),
            split="test",
            reviewer_tokens={"reviewer-one": token},
        )

    prediction = _prediction()
    with pytest.raises(ValueError, match="duplicate_example_id"):
        evaluate_teacher_predictions(
            _jsonl(gold),
            _jsonl(prediction, prediction),
            split="test",
            reviewer_tokens={"reviewer-one": token},
        )


def test_evaluator_rejects_invalid_prediction_evidence_and_adapter_metadata():
    token = "evaluation-secret-" + "e" * 40
    gold = _accepted_test_record(token)
    invalid = _prediction()
    invalid["extraction"]["claims"][0]["evidence"][0]["quote"] = "not source text"
    with pytest.raises(ValueError, match="invalid_extraction"):
        evaluate_teacher_predictions(
            _jsonl(gold),
            _jsonl(invalid),
            split="test",
            reviewer_tokens={"reviewer-one": token},
        )

    invalid = _prediction()
    invalid["extraction"]["extractor_name"] = "student"
    with pytest.raises(ValueError, match="invalid_extraction_keys"):
        evaluate_teacher_predictions(
            _jsonl(gold),
            _jsonl(invalid),
            split="test",
            reviewer_tokens={"reviewer-one": token},
        )


def test_evaluator_refuses_training_split_and_empty_gold_split():
    token = "evaluation-secret-" + "e" * 40
    gold = _accepted_test_record(token)
    with pytest.raises(ValueError, match="evaluation_split_must_be_validation_or_test"):
        evaluate_teacher_predictions(
            _jsonl(gold),
            _jsonl(_prediction()),
            split="train",  # type: ignore[arg-type]
            reviewer_tokens={"reviewer-one": token},
        )

    with pytest.raises(ValueError, match="no_signed_accepted_examples_in_validation_split"):
        evaluate_teacher_predictions(
            _jsonl(gold),
            _jsonl(_prediction()),
            split="validation",
            reviewer_tokens={"reviewer-one": token},
        )



def test_claim_scoring_uses_first_mention_anchor_while_mention_recall_is_separate():
    token = "evaluation-secret-" + "e" * 40
    gold = _accepted_test_record(token)
    source = gold["source_text"] + " Ada repeated it."
    gold["source_text"] = source
    gold["source_sha256"] = hashlib.sha256(source.encode("utf-8")).hexdigest()
    second_start = source.rindex("Ada")
    gold["extraction"]["entities"][0]["mentions"].append({
        "start_char": second_start,
        "end_char": second_start + 3,
        "confidence": 1.0,
    })
    gold = sign_teacher_dataset_record(
        gold,
        reviewer_id="reviewer-one",
        reviewer_token=token,
        decision="accepted",
    )

    report = evaluate_teacher_predictions(
        _jsonl(gold),
        _jsonl(_prediction()),
        split="test",
        reviewer_tokens={"reviewer-one": token},
    )

    assert report.entity_mentions.recall == 0.5
    assert report.claims.f1 == 1.0
    assert report.attribution_chain.accuracy == 1.0



def test_evidence_attributes_are_matched_to_their_exact_source_spans():
    token = "evaluation-secret-" + "e" * 40
    gold = _accepted_test_record(token)
    source = 'Ada said, "I like pears." Later, Ada believes she likes pears.'
    gold["source_text"] = source
    gold["source_sha256"] = hashlib.sha256(source.encode("utf-8")).hexdigest()
    second_start = source.index("Ada believes she likes pears")
    gold["extraction"]["entities"][0]["mentions"].append({
        "start_char": second_start,
        "end_char": second_start + 3,
        "confidence": 1.0,
    })
    first_evidence = gold["extraction"]["claims"][0]["evidence"][0]
    second_quote = "Ada believes she likes pears"
    second_evidence = {
        "start_char": second_start,
        "end_char": second_start + len(second_quote),
        "quote": second_quote,
        "mode": "believed",
        "hedged": True,
        "extraction_confidence": 0.9,
        "attributions": [
            {"entity_ref": None, "act": "said"},
            {"entity_ref": "ada", "act": "believes"},
        ],
    }
    gold["extraction"]["claims"][0]["evidence"] = [first_evidence, second_evidence]
    gold = sign_teacher_dataset_record(
        gold,
        reviewer_id="reviewer-one",
        reviewer_token=token,
        decision="accepted",
    )

    prediction = _prediction()
    predicted_claim = prediction["extraction"]["claims"][0]
    predicted_claim["evidence"][0].update({
        "mode": "believed",
        "hedged": True,
        "attributions": [
            {"entity_ref": None, "act": "said"},
            {"entity_ref": "student_person_1", "act": "believes"},
        ],
    })
    predicted_claim["evidence"].append({
        "start_char": second_start,
        "end_char": second_start + len(second_quote),
        "quote": second_quote,
        "mode": "stated",
        "hedged": False,
        "extraction_confidence": 0.9,
        "attributions": [{"entity_ref": "student_person_1", "act": "said"}],
    })

    report = evaluate_teacher_predictions(
        _jsonl(gold),
        _jsonl(prediction),
        split="test",
        reviewer_tokens={"reviewer-one": token},
    )

    assert report.claims.f1 == 1.0
    assert report.evidence_spans.f1 == 1.0
    assert report.assertion_mode.accuracy == 0.0
    assert report.hedging.accuracy == 0.0
    assert report.attribution_chain.accuracy == 0.0
