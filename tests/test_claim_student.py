import hashlib
import json

import pytest
from pydantic import ValidationError

from memora.claim_student import (
    LocalRelationStudentProvider,
    claim_student_model_from_json,
    claim_student_model_to_json,
    predict_relation_claims,
    train_claim_student,
)
from memora.student import train_entity_student


def _entity(
    text: str,
    ref: str,
    entity_type: str,
    surface: str,
    *,
    start_at: int = 0,
) -> dict:
    start = text.index(surface, start_at)
    return {
        "ref": ref,
        "entity_type": entity_type,
        "name": surface,
        "mentions": [{
            "start_char": start,
            "end_char": start + len(surface),
            "confidence": 1.0,
        }],
    }


def _entities(text: str, *specs: tuple) -> list[dict]:
    return [
        _entity(text, ref, entity_type, surface, start_at=start_at)
        for ref, entity_type, surface, start_at in specs
    ]


def _claim(
    text: str,
    *,
    subject_ref: str,
    predicate_id: str,
    object_entity_ref: str | None = None,
    object_value: str | None = None,
    polarity: str = "affirmed",
    mode: str = "stated",
    hedged: bool = False,
    attributions: list[dict] | None = None,
    valid_from: str | None = None,
    valid_to: str | None = None,
    time_notes: dict | None = None,
) -> dict:
    evidence = {
        "start_char": 0,
        "end_char": len(text),
        "quote": text,
        "mode": mode,
        "hedged": hedged,
        "extraction_confidence": 0.96,
        "attributions": attributions if attributions is not None else [{"entity_ref": None, "act": "said"}],
    }
    if time_notes is not None:
        evidence["time_notes"] = time_notes
    result = {
        "subject_ref": subject_ref,
        "predicate_id": predicate_id,
        "polarity": polarity,
        "evidence": [evidence],
    }
    if object_entity_ref is not None:
        result["object_entity_ref"] = object_entity_ref
    if object_value is not None:
        result["object_value"] = object_value
    if valid_from is not None:
        result["valid_from"] = valid_from
        result["valid_from_precision"] = "year"
    if valid_to is not None:
        result["valid_to"] = valid_to
        result["valid_to_precision"] = "year"
    return result


def _row(
    example_id: str,
    group_id: str,
    split: str,
    text: str,
    entities: list[dict],
    claims: list[dict],
) -> dict:
    return {
        "schema_version": 1,
        "example_id": example_id,
        "group_id": group_id,
        "split": split,
        "input_text": text,
        "source_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "target": {"entities": entities, "claims": claims},
        "supervision_source": "teacher_generated",
        "teacher_id": "gpt-6",
        "teacher_version": "gpt-6-prompt-v1",
    }


def _jsonl(*rows: dict) -> str:
    return "\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows) + "\n"


def _train_and_validation(
    train_text: str,
    train_entities: list[dict],
    train_claims: list[dict],
    validation_text: str,
    validation_entities: list[dict],
    validation_claims: list[dict],
):
    train = _jsonl(_row("tr-1", "group-train", "train", train_text, train_entities, train_claims))
    validation = _jsonl(_row("va-1", "group-validation", "validation", validation_text, validation_entities, validation_claims))
    return train_claim_student(train, validation), train, validation


def test_relation_student_learns_entity_relation_and_exact_evidence():
    train_text = "Ada works for Acme Labs."
    train_entities = _entities(
        train_text, ("ada", "person", "Ada", 0), ("acme", "organization", "Acme Labs", 0)
    )
    train_claims = [_claim(
        train_text, subject_ref="ada", predicate_id="works_for", object_entity_ref="acme"
    )]
    validation_text = "Mira works for Nova Labs."
    validation_entities = _entities(
        validation_text, ("mira", "person", "Mira", 0), ("nova", "organization", "Nova Labs", 0)
    )
    validation_claims = [_claim(
        validation_text, subject_ref="mira", predicate_id="works_for", object_entity_ref="nova"
    )]

    result, _, _ = _train_and_validation(
        train_text, train_entities, train_claims,
        validation_text, validation_entities, validation_claims,
    )
    prediction = json.loads(result.validation_predictions_jsonl)["extraction"]
    assert prediction["claims"][0]["predicate_id"] == "works_for"
    assert prediction["claims"][0]["subject_ref"] == "mira"
    assert prediction["claims"][0]["object_entity_ref"] == "nova"
    evidence = prediction["claims"][0]["evidence"][0]
    assert validation_text[evidence["start_char"]:evidence["end_char"]] == evidence["quote"]
    assert result.validation_report["claim_structure"]["true_positive"] == 1
    assert result.validation_report["claim_structure"]["f1"] == 1.0


def test_relation_student_preserves_negation_and_temporal_updates():
    train_text = "In 2020, Drew did not work for Redwood Systems."
    train_entities = _entities(
        train_text, ("drew", "person", "Drew", 0), ("redwood", "organization", "Redwood Systems", 0)
    )
    train_claims = [_claim(
        train_text, subject_ref="drew", predicate_id="works_for", object_entity_ref="redwood",
        polarity="negated", valid_from="2020",
    )]
    validation_text = "In 2024, Sana did not work for Cedar Systems."
    validation_entities = _entities(
        validation_text, ("sana", "person", "Sana", 0), ("cedar", "organization", "Cedar Systems", 0)
    )
    validation_claims = [_claim(
        validation_text, subject_ref="sana", predicate_id="works_for", object_entity_ref="cedar",
        polarity="negated", valid_from="2024",
    )]

    result, _, _ = _train_and_validation(
        train_text, train_entities, train_claims,
        validation_text, validation_entities, validation_claims,
    )
    predicted = json.loads(result.validation_predictions_jsonl)["extraction"]["claims"][0]
    assert predicted["polarity"] == "negated"
    assert predicted["valid_from"] == "2024"
    assert predicted["valid_from_precision"] == "year"


def test_relation_student_preserves_reported_speaker_hedging_and_relative_time():
    train_text = "Mara says Theo may join the Alpine Robotics Club next year."
    train_entities = _entities(
        train_text,
        ("mara", "person", "Mara", 0),
        ("theo", "person", "Theo", 0),
        ("club", "organization", "Alpine Robotics Club", 0),
    )
    train_claims = [_claim(
        train_text,
        subject_ref="theo",
        predicate_id="member_of",
        object_entity_ref="club",
        mode="reported",
        hedged=True,
        attributions=[
            {"entity_ref": None, "act": "said"},
            {"entity_ref": "mara", "act": "said"},
        ],
        time_notes={"relative_time": "next year"},
    )]
    validation_text = "Nora says Ravi may join the Coastal Robotics Club next year."
    validation_entities = _entities(
        validation_text,
        ("nora", "person", "Nora", 0),
        ("ravi", "person", "Ravi", 0),
        ("coastal", "organization", "Coastal Robotics Club", 0),
    )
    validation_claims = [_claim(
        validation_text,
        subject_ref="ravi",
        predicate_id="member_of",
        object_entity_ref="coastal",
        mode="reported",
        hedged=True,
        attributions=[
            {"entity_ref": None, "act": "said"},
            {"entity_ref": "nora", "act": "said"},
        ],
        time_notes={"relative_time": "next year"},
    )]

    result, _, _ = _train_and_validation(
        train_text, train_entities, train_claims,
        validation_text, validation_entities, validation_claims,
    )
    predicted = json.loads(result.validation_predictions_jsonl)["extraction"]["claims"][0]
    evidence = predicted["evidence"][0]
    assert evidence["mode"] == "reported"
    assert evidence["hedged"] is True
    assert evidence["attributions"] == [
        {"entity_ref": None, "act": "said"},
        {"entity_ref": "nora", "act": "said"},
    ]
    assert evidence["time_notes"] == {"relative_time": "next year"}


def test_hypothetical_relation_remains_marked_as_hypothetical():
    train_text = "If Noor accepts, she will join the Coastal Robotics Club."
    train_entities = _entities(
        train_text, ("noor", "person", "Noor", 0), ("club", "organization", "Coastal Robotics Club", 0)
    )
    train_claims = [_claim(
        train_text,
        subject_ref="noor",
        predicate_id="member_of",
        object_entity_ref="club",
        mode="hypothetical",
        attributions=[{"entity_ref": None, "act": "supposes"}],
    )]
    validation_text = "If Mina accepts, she will join the Alpine Robotics Club."
    validation_entities = _entities(
        validation_text, ("mina", "person", "Mina", 0), ("alpine", "organization", "Alpine Robotics Club", 0)
    )
    validation_claims = [_claim(
        validation_text,
        subject_ref="mina",
        predicate_id="member_of",
        object_entity_ref="alpine",
        mode="hypothetical",
        attributions=[{"entity_ref": None, "act": "supposes"}],
    )]

    result, _, _ = _train_and_validation(
        train_text, train_entities, train_claims,
        validation_text, validation_entities, validation_claims,
    )
    predicted = json.loads(result.validation_predictions_jsonl)["extraction"]["claims"][0]
    assert predicted["evidence"][0]["mode"] == "hypothetical"
    assert predicted["evidence"][0]["attributions"] == [{"entity_ref": None, "act": "supposes"}]


def test_question_and_literal_object_are_explicit_abstentions():
    train_text = "Ada likes pears."
    train_entities = _entities(train_text, ("ada", "person", "Ada", 0))
    train_claims = [_claim(
        train_text, subject_ref="ada", predicate_id="has_attribute", object_value="likes pears"
    )]
    validation_text = "Mira likes pears?"
    validation_entities = _entities(validation_text, ("mira", "person", "Mira", 0))
    validation = _row("va-1", "group-validation", "validation", validation_text, validation_entities, [])
    train = _jsonl(_row("tr-1", "group-train", "train", train_text, train_entities, train_claims))
    result = train_claim_student(train, _jsonl(validation))
    predictions = json.loads(result.validation_predictions_jsonl)["extraction"]["claims"]
    assert predictions == []
    assert result.validation_report["abstentions"]["question_sentence"] == 1

    non_question_text = "Mira likes pears."
    non_question_entities = _entities(non_question_text, ("mira", "person", "Mira", 0))
    model = result.model
    claims, _ = predict_relation_claims(non_question_text, non_question_entities, model)
    assert len(claims) == 1
    assert claims[0]["predicate_id"] == "has_attribute"
    assert claims[0]["object_value"] == "likes pears"
    evidence = claims[0]["evidence"][0]
    assert non_question_text[evidence["start_char"]:evidence["end_char"]] == evidence["quote"]


def test_same_name_entities_keep_distinct_local_references_and_unicode_offsets():
    train_text = "Ada relates to Ben."
    train_entities = _entities(
        train_text, ("ada", "person", "Ada", 0), ("ben", "person", "Ben", 0)
    )
    train_claims = [_claim(
        train_text, subject_ref="ada", predicate_id="related_to", object_entity_ref="ben"
    )]
    validation_text = "Jordan relates to Jordan."
    second_jordan = validation_text.index("Jordan", 1)
    validation_entities = [
        _entity(validation_text, "jordan-first", "person", "Jordan"),
        _entity(validation_text, "jordan-second", "person", "Jordan", start_at=second_jordan),
    ]
    validation_claims = [_claim(
        validation_text, subject_ref="jordan-first", predicate_id="related_to",
        object_entity_ref="jordan-second",
    )]
    result, _, _ = _train_and_validation(
        train_text, train_entities, train_claims,
        validation_text, validation_entities, validation_claims,
    )
    predicted = json.loads(result.validation_predictions_jsonl)["extraction"]["claims"][0]
    assert predicted["subject_ref"] == "jordan-first"
    assert predicted["object_entity_ref"] == "jordan-second"

    unicode_text = "Élodie works for Société."
    unicode_entities = _entities(
        unicode_text, ("elodie", "person", "Élodie", 0), ("societe", "organization", "Société", 0)
    )
    claims, _ = predict_relation_claims(unicode_text, unicode_entities, result.model)
    # This is a different relation template, so the student abstains without corrupting offsets.
    assert claims == []


def test_unicode_source_offsets_are_python_character_offsets():
    train_text = "Ada works for Acme Labs."
    train_entities = _entities(
        train_text, ("ada", "person", "Ada", 0), ("acme", "organization", "Acme Labs", 0)
    )
    train_claim = _claim(
        train_text, subject_ref="ada", predicate_id="works_for", object_entity_ref="acme"
    )
    unicode_text = "Élodie works for Société."
    unicode_entities = _entities(
        unicode_text, ("elodie", "person", "Élodie", 0), ("societe", "organization", "Société", 0)
    )
    unicode_claim = _claim(
        unicode_text, subject_ref="elodie", predicate_id="works_for", object_entity_ref="societe"
    )
    result, _, _ = _train_and_validation(
        train_text, train_entities, [train_claim],
        unicode_text, unicode_entities, [unicode_claim],
    )
    predicted = json.loads(result.validation_predictions_jsonl)["extraction"]["claims"][0]
    evidence = predicted["evidence"][0]
    assert evidence["start_char"] == 0
    assert evidence["end_char"] == len(unicode_text)
    assert unicode_text[evidence["start_char"]:evidence["end_char"]] == evidence["quote"]


def test_source_polarity_is_used_instead_of_conflicting_teacher_head():
    train_text_a = "Ada works for Acme Labs."
    train_entities_a = _entities(
        train_text_a, ("ada", "person", "Ada", 0), ("acme", "organization", "Acme Labs", 0)
    )
    train_claim_a = _claim(
        train_text_a, subject_ref="ada", predicate_id="works_for",
        object_entity_ref="acme", polarity="affirmed",
    )
    train_text_b = "Mira works for Nova Labs."
    train_entities_b = _entities(
        train_text_b, ("mira", "person", "Mira", 0), ("nova", "organization", "Nova Labs", 0)
    )
    # This deliberately inconsistent teacher label tests source-first polarity handling.
    train_claim_b = _claim(
        train_text_b, subject_ref="mira", predicate_id="works_for",
        object_entity_ref="nova", polarity="negated",
    )
    train = _jsonl(
        _row("tr-1", "g-1", "train", train_text_a, train_entities_a, [train_claim_a]),
        _row("tr-2", "g-2", "train", train_text_b, train_entities_b, [train_claim_b]),
    )
    validation_text = "Kai works for Cedar Group."
    validation_entities = _entities(
        validation_text, ("kai", "person", "Kai", 0), ("cedar", "organization", "Cedar Group", 0)
    )
    validation = _jsonl(_row(
        "va-1", "g-validation", "validation", validation_text, validation_entities, []
    ))
    model = train_claim_student(train, validation).model
    claims, _ = predict_relation_claims(validation_text, validation_entities, model)
    assert len(claims) == 1
    assert claims[0]["polarity"] == "affirmed"


def test_ambiguous_temporal_head_abstains_without_dropping_relation():
    first_text = "In 2020, Alex moved to Oslo."
    first_entities = _entities(
        first_text, ("alex", "person", "Alex", 0), ("oslo", "place", "Oslo", 0)
    )
    first_claim = _claim(
        first_text, subject_ref="alex", predicate_id="lives_in",
        object_entity_ref="oslo", valid_from="2020",
    )
    second_text = "In 2020, Ben moved to Paris."
    second_entities = _entities(
        second_text, ("ben", "person", "Ben", 0), ("paris", "place", "Paris", 0)
    )
    second_claim = _claim(
        second_text, subject_ref="ben", predicate_id="lives_in", object_entity_ref="paris"
    )
    train = _jsonl(
        _row("tr-1", "g-1", "train", first_text, first_entities, [first_claim]),
        _row("tr-2", "g-2", "train", second_text, second_entities, [second_claim]),
    )
    validation_text = "In 2024, Mira moved to Berlin."
    validation_entities = _entities(
        validation_text, ("mira", "person", "Mira", 0), ("berlin", "place", "Berlin", 0)
    )
    validation = _jsonl(_row(
        "va-1", "g-validation", "validation", validation_text, validation_entities, []
    ))
    model = train_claim_student(train, validation).model
    claims, abstentions = predict_relation_claims(validation_text, validation_entities, model)
    assert len(claims) == 1
    assert claims[0]["predicate_id"] == "lives_in"
    assert claims[0]["valid_from"] == "2024"
    assert claims[0]["valid_from_precision"] == "year"
    assert abstentions["unresolved_temporal_value"] == 0


def test_oversized_evidence_and_entity_inputs_abstain_or_fail_closed():
    train_text = "Ada works for Acme Labs."
    train_entities = _entities(
        train_text, ("ada", "person", "Ada", 0), ("acme", "organization", "Acme Labs", 0)
    )
    train_claim = _claim(
        train_text, subject_ref="ada", predicate_id="works_for", object_entity_ref="acme"
    )
    validation_text = "Mira works for Nova Labs."
    validation_entities = _entities(
        validation_text, ("mira", "person", "Mira", 0), ("nova", "organization", "Nova Labs", 0)
    )
    validation_claim = _claim(
        validation_text, subject_ref="mira", predicate_id="works_for", object_entity_ref="nova"
    )
    result, _, _ = _train_and_validation(
        train_text, train_entities, [train_claim],
        validation_text, validation_entities, [validation_claim],
    )

    long_text = "Kai works for Cedar Group " + ("x" * 4_100) + "."
    long_entities = _entities(
        long_text, ("kai", "person", "Kai", 0), ("cedar", "organization", "Cedar Group", 0)
    )
    predictions, abstentions = predict_relation_claims(long_text, long_entities, result.model)
    assert predictions == []
    assert abstentions["evidence_sentence_too_large"] == 1

    with pytest.raises(ValueError, match="entity_count_exceeds_schema_limit"):
        predict_relation_claims(validation_text, validation_entities * 129, result.model)


def test_model_serialization_and_malformed_entity_refs_fail_closed():
    text = "Ada works for Acme Labs."
    entities = _entities(text, ("ada", "person", "Ada", 0), ("acme", "organization", "Acme Labs", 0))
    claim = _claim(text, subject_ref="ada", predicate_id="works_for", object_entity_ref="acme")
    validation_text = "Mira works for Nova Labs."
    validation_entities = _entities(
        validation_text, ("mira", "person", "Mira", 0), ("nova", "organization", "Nova Labs", 0)
    )
    validation_claim = _claim(
        validation_text, subject_ref="mira", predicate_id="works_for", object_entity_ref="nova"
    )
    result, _, _ = _train_and_validation(
        text, entities, [claim],
        validation_text, validation_entities, [validation_claim],
    )
    encoded = claim_student_model_to_json(result.model)
    restored = claim_student_model_from_json(encoded)
    assert claim_student_model_to_json(restored) == encoded

    duplicated = [*validation_entities, dict(validation_entities[0])]
    with pytest.raises(ValidationError):
        predict_relation_claims(validation_text, duplicated, restored)


def test_claim_student_refuses_split_or_group_leakage_and_test_evaluation():
    text = "Ada works for Acme Labs."
    entities = _entities(text, ("ada", "person", "Ada", 0), ("acme", "organization", "Acme Labs", 0))
    claim = _claim(text, subject_ref="ada", predicate_id="works_for", object_entity_ref="acme")
    train = _jsonl(_row("tr-1", "shared-group", "train", text, entities, [claim]))
    validation = _jsonl(_row("va-1", "shared-group", "validation", text, entities, [claim]))
    with pytest.raises(ValueError, match="group_leakage"):
        train_claim_student(train, validation)

    non_leaking_validation = _jsonl(_row("va-2", "separate-group", "validation", text, entities, [claim]))
    from memora.claim_student import evaluate_claim_student

    model = train_claim_student(train, non_leaking_validation).model
    with pytest.raises(ValueError, match="validation_only"):
        evaluate_claim_student(model, non_leaking_validation.replace('"validation"', '"test"'), expected_split="test")


def test_provider_uses_relation_student_only_when_explicitly_instantiated():
    text = "Ada works for Acme Labs."
    entity_rows = _entities(text, ("ada", "person", "Ada", 0), ("acme", "organization", "Acme Labs", 0))
    claim = _claim(text, subject_ref="ada", predicate_id="works_for", object_entity_ref="acme")
    train_row = _row("tr-1", "g-train", "train", text, entity_rows, [claim])
    val_text = "Mira works for Nova Labs."
    val_entities = _entities(val_text, ("mira", "person", "Mira", 0), ("nova", "organization", "Nova Labs", 0))
    val_claim = _claim(val_text, subject_ref="mira", predicate_id="works_for", object_entity_ref="nova")
    validation_row = _row("va-1", "g-val", "validation", val_text, val_entities, [val_claim])

    # The relation provider remains an explicit adapter; the existing default API selection is unchanged.
    entity_export = _jsonl(
        _row("tr-1", "g-train", "train", text, entity_rows, []),
    )
    entity_validation = _jsonl(_row("va-1", "g-val", "validation", val_text, val_entities, []))
    entity_model = train_entity_student(entity_export, entity_validation).model
    relation_model = train_claim_student(_jsonl(train_row), _jsonl(validation_row)).model
    provider = LocalRelationStudentProvider(entity_model, relation_model)
    assert provider.provider_id == "local-relation-student"
    output = provider.extract("Ada works for Acme Labs.")
    assert output.extractor_name == "memora.student.relation"
    assert isinstance(output.structured_output, dict)
    assert set(output.structured_output) == {"entities", "claims"}
