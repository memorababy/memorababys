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


def test_complete_teacher_validation_fixture_generalizes_relations_and_literals():
    train_rows = []

    participation_text = "Sofia participated in the 2024 Open Data Summit."
    participation_entities = _entities(
        participation_text,
        ("sofia", "person", "Sofia", 0),
        ("summit", "event", "2024 Open Data Summit", 0),
    )
    participation_claim = _claim(
        participation_text,
        subject_ref="sofia",
        predicate_id="participated_in",
        object_entity_ref="summit",
        valid_from="2024",
    )
    train_rows.append(_row(
        "tr-participation", "g-participation", "train",
        participation_text, participation_entities, [participation_claim],
    ))

    location_text = "The workshop was held in Bergen."
    location_entities = _entities(
        location_text,
        ("workshop", "event", "workshop", 0),
        ("bergen", "place", "Bergen", 0),
    )
    location_claim = _claim(
        location_text,
        subject_ref="workshop",
        predicate_id="located_in",
        object_entity_ref="bergen",
    )
    train_rows.append(_row(
        "tr-location", "g-location", "train",
        location_text, location_entities, [location_claim],
    ))

    literal_text = "Ada likes pears."
    literal_entities = _entities(literal_text, ("ada", "person", "Ada", 0))
    literal_claim = _claim(
        literal_text,
        subject_ref="ada",
        predicate_id="has_attribute",
        object_value="likes pears",
    )
    train_rows.append(_row(
        "tr-literal", "g-literal", "train",
        literal_text, literal_entities, [literal_claim],
    ))

    validation_rows = []

    def add_validation(
        example_id: str,
        source: str,
        entities: list[dict],
        claims: list[dict] | None = None,
    ) -> None:
        validation_rows.append(_row(
            example_id, "g-" + example_id, "validation", source, entities, claims or []
        ))

    source = "Maya told Zoe that she won the prize."
    add_validation("seed-004", source, _entities(
        source, ("maya", "person", "Maya", 0), ("zoe", "person", "Zoe", 0)
    ))

    source = "On Monday, Kai attended the product launch."
    entities = _entities(
        source, ("kai", "person", "Kai", 0), ("launch", "event", "product launch", 0)
    )
    claim = _claim(
        source,
        subject_ref="kai",
        predicate_id="participated_in",
        object_entity_ref="launch",
        time_notes={"expression": "On Monday", "resolved": False},
    )
    add_validation("seed-009", source, entities, [claim])

    source = "Did Hana work at Silverline?"
    add_validation("seed-017", source, _entities(
        source, ("hana", "person", "Hana", 0), ("silverline", "organization", "Silverline", 0)
    ))

    source = "When Ava called Beth, she said the contract was signed."
    add_validation("seed-018", source, _entities(
        source, ("ava", "person", "Ava", 0), ("beth", "person", "Beth", 0)
    ))

    source = "Is Farah still a member of the River Choir?"
    add_validation("seed-029", source, _entities(
        source, ("farah", "person", "Farah", 0), ("choir", "organization", "River Choir", 0)
    ))

    source = "When Nina met Zoe, she shared the notes."
    add_validation("seed-031", source, _entities(
        source, ("nina", "person", "Nina", 0), ("zoe", "person", "Zoe", 0)
    ))

    source = "Mara has two cats named Pixel and Comet."
    entities = _entities(
        source,
        ("mara", "person", "Mara", 0),
        ("pixel", "animal", "Pixel", 0),
        ("comet", "animal", "Comet", 0),
    )
    claim = _claim(
        source,
        subject_ref="mara",
        predicate_id="has_attribute",
        object_value="has two cats named Pixel and Comet",
    )
    add_validation("seed-035", source, entities, [claim])

    source = "Asha's passport expires in July 2028."
    entities = _entities(
        source,
        ("asha", "person", "Asha", 0),
        ("passport", "object", "passport", 0),
    )
    claim = _claim(
        source,
        subject_ref="passport",
        predicate_id="has_attribute",
        object_value="expires in July 2028",
        time_notes={"month": "2028-07"},
    )
    add_validation("seed-037", source, entities, [claim])

    source = "The archive is located beneath the old library."
    entities = _entities(
        source,
        ("archive", "facility", "archive", 0),
        ("library", "place", "old library", 0),
    )
    claim = _claim(
        source,
        subject_ref="archive",
        predicate_id="located_in",
        object_entity_ref="library",
    )
    add_validation("seed-038", source, entities, [claim])

    source = (
        "According to the meeting minutes, the board approved the plan, "
        "but the chair has not confirmed it."
    )
    entities = _entities(
        source,
        ("minutes", "document", "meeting minutes", 0),
        ("board", "organization", "board", 0),
        ("plan", "project", "plan", 0),
        ("chair", "person", "chair", 0),
    )
    board_quote = "the board approved the plan"
    board_claim = _claim(
        source,
        subject_ref="board",
        predicate_id="has_attribute",
        object_value="approved the plan",
        mode="reported",
        attributions=[
            {"entity_ref": None, "act": "said"},
            {"entity_ref": "minutes", "act": "said"},
        ],
    )
    board_start = source.index(board_quote)
    board_claim["evidence"][0].update({
        "start_char": board_start,
        "end_char": board_start + len(board_quote),
        "quote": board_quote,
    })
    chair_quote = "the chair has not confirmed it"
    chair_claim = _claim(
        source,
        subject_ref="chair",
        predicate_id="has_attribute",
        object_value="confirmed the board's approval of the plan",
        polarity="negated",
    )
    chair_start = source.index(chair_quote)
    chair_claim["evidence"][0].update({
        "start_char": chair_start,
        "end_char": chair_start + len(chair_quote),
        "quote": chair_quote,
    })
    add_validation("seed-039", source, entities, [board_claim, chair_claim])

    train_content = _jsonl(*train_rows)
    validation_content = _jsonl(*validation_rows)
    result = train_claim_student(train_content, validation_content)

    assert len(result.model.training_example_ids) == 3
    assert set(result.model.training_example_ids) == {"tr-participation", "tr-location", "tr-literal"}
    report = result.validation_report
    assert report["examples"] == 10
    assert report["claim_structure"]["true_positive"] == 2
    assert report["claim_structure"]["false_positive"] == 0
    assert report["claim_structure"]["false_negative"] == 0
    assert report["claim_structure"]["f1"] == 1.0
    assert report["literal_claim_core"]["true_positive"] == 4
    assert report["literal_claim_core"]["false_positive"] == 0
    assert report["literal_claim_core"]["false_negative"] == 0
    assert report["literal_object_value_exact_matches"] == 3
    assert report["source_quote_exact_match_checks"] == 6

    predictions = {
        row["example_id"]: row["extraction"]["claims"]
        for row in (json.loads(line) for line in result.validation_predictions_jsonl.splitlines())
    }
    assert len(predictions["seed-009"]) == 1
    assert predictions["seed-009"][0]["predicate_id"] == "participated_in"
    assert predictions["seed-009"][0]["evidence"][0]["time_notes"] == {
        "expression": "On Monday", "resolved": False
    }
    assert len(predictions["seed-038"]) == 1
    assert predictions["seed-038"][0]["predicate_id"] == "located_in"
    assert len(predictions["seed-035"]) == 1
    assert predictions["seed-035"][0]["object_value"] == "has two cats named Pixel and Comet"
    assert len(predictions["seed-037"]) == 1
    assert predictions["seed-037"][0]["object_value"] == "expires in July 2028"
    assert len(predictions["seed-039"]) == 2
    board = next(item for item in predictions["seed-039"] if item["subject_ref"] == "board")
    chair = next(item for item in predictions["seed-039"] if item["subject_ref"] == "chair")
    assert board["object_value"] == "approved the plan"
    assert board["evidence"][0]["mode"] == "reported"
    assert board["evidence"][0]["attributions"] == [
        {"entity_ref": None, "act": "said"},
        {"entity_ref": "minutes", "act": "said"},
    ]
    assert chair["object_value"] == "confirmed it"
    assert chair["polarity"] == "negated"
    for example_id in ("seed-004", "seed-017", "seed-018", "seed-029", "seed-031"):
        assert predictions[example_id] == []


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


def test_literal_student_preserves_reported_belief_and_modal_wording():
    train_text = "Ada likes pears."
    train_entities = _entities(train_text, ("ada", "person", "Ada", 0))
    train_claim = _claim(
        train_text, subject_ref="ada", predicate_id="has_attribute", object_value="likes pears"
    )
    validation_text = "Rafi thinks Lila may be training for a marathon."
    validation_entities = _entities(
        validation_text,
        ("rafi", "person", "Rafi", 0),
        ("lila", "person", "Lila", 0),
    )
    validation_claim = _claim(
        validation_text,
        subject_ref="lila",
        predicate_id="has_attribute",
        object_value="may be training for a marathon",
        mode="believed",
        hedged=True,
        attributions=[
            {"entity_ref": None, "act": "said"},
            {"entity_ref": "rafi", "act": "believes"},
        ],
    )
    result, _, _ = _train_and_validation(
        train_text, train_entities, [train_claim],
        validation_text, validation_entities, [validation_claim],
    )
    predicted = json.loads(result.validation_predictions_jsonl)["extraction"]["claims"][0]
    assert predicted["object_value"] == "may be training for a marathon"
    evidence = predicted["evidence"][0]
    assert evidence["mode"] == "believed"
    assert evidence["hedged"] is True
    assert evidence["attributions"] == [
        {"entity_ref": None, "act": "said"},
        {"entity_ref": "rafi", "act": "believes"},
    ]


def test_literal_student_preserves_reported_future_modal_and_relative_time():
    train_text = "Ada likes pears."
    train_entities = _entities(train_text, ("ada", "person", "Ada", 0))
    train_claim = _claim(
        train_text, subject_ref="ada", predicate_id="has_attribute", object_value="likes pears"
    )
    validation_text = "Iris said the shipment might arrive tomorrow."
    validation_entities = _entities(
        validation_text,
        ("iris", "person", "Iris", 0),
        ("shipment", "object", "shipment", 0),
    )
    validation_claim = _claim(
        validation_text,
        subject_ref="shipment",
        predicate_id="has_attribute",
        object_value="might arrive tomorrow",
        mode="reported",
        hedged=True,
        attributions=[
            {"entity_ref": None, "act": "said"},
            {"entity_ref": "iris", "act": "said"},
        ],
        time_notes={"relative_time": "tomorrow"},
    )
    result, _, _ = _train_and_validation(
        train_text, train_entities, [train_claim],
        validation_text, validation_entities, [validation_claim],
    )
    predicted = json.loads(result.validation_predictions_jsonl)["extraction"]["claims"][0]
    assert predicted["object_value"] == "might arrive tomorrow"
    evidence = predicted["evidence"][0]
    assert evidence["mode"] == "reported"
    assert evidence["hedged"] is True
    assert evidence["time_notes"] == {"relative_time": "tomorrow"}
    assert evidence["attributions"] == [
        {"entity_ref": None, "act": "said"},
        {"entity_ref": "iris", "act": "said"},
    ]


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


def test_end_to_end_evaluator_uses_entity_student_and_exact_span_ref_alignment():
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
    train_content = _jsonl(_row(
        "tr-1", "g-train", "train", train_text, train_entities, [train_claim]
    ))
    validation_content = _jsonl(_row(
        "va-1", "g-validation", "validation", validation_text, validation_entities, [validation_claim]
    ))
    entity_result = train_entity_student(train_content, validation_content)
    claim_result = train_claim_student(train_content, validation_content)

    from memora.claim_student import evaluate_claim_student_end_to_end

    report, predictions = evaluate_claim_student_end_to_end(
        entity_result.model, claim_result.model, validation_content, expected_split="validation"
    )
    assert report["entity_input"] == "local_entity_student_predictions"
    assert report["examples"] == 1
    assert report["entity_mentions_by_span"]["true_positive"] >= 0
    assert "entity_object_claim_structure" in report
    assert "literal_claim_structure" in report
    assert report["entity_reference_alignment"]["method"] == "unique_exact_source_span"
    output = json.loads(predictions)
    assert set(output) == {"example_id", "extraction"}
    assert set(output["extraction"]) == {"entities", "claims"}
    for claim in output["extraction"]["claims"]:
        evidence = claim["evidence"][0]
        assert validation_text[evidence["start_char"]:evidence["end_char"]] == evidence["quote"]


def test_end_to_end_evaluator_refuses_test_or_mismatched_training_provenance():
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
    train_content = _jsonl(_row(
        "tr-1", "g-train", "train", train_text, train_entities, [train_claim]
    ))
    validation_content = _jsonl(_row(
        "va-1", "g-validation", "validation", validation_text, validation_entities, [validation_claim]
    ))
    entity_model = train_entity_student(train_content, validation_content).model
    claim_model = train_claim_student(train_content, validation_content).model
    from memora.claim_student import evaluate_claim_student_end_to_end

    with pytest.raises(ValueError, match="validation_only"):
        evaluate_claim_student_end_to_end(entity_model, claim_model, validation_content, expected_split="test")

    other_train = _jsonl(_row(
        "tr-other", "g-other", "train", "Rita works for Delta Labs.",
        _entities("Rita works for Delta Labs.", ("rita", "person", "Rita", 0),
                  ("delta", "organization", "Delta Labs", 0)),
        [_claim("Rita works for Delta Labs.", subject_ref="rita", predicate_id="works_for", object_entity_ref="delta")],
    ))
    mismatched_entity_model = train_entity_student(other_train, validation_content).model
    with pytest.raises(ValueError, match="training_provenance_mismatch"):
        evaluate_claim_student_end_to_end(mismatched_entity_model, claim_model, validation_content, expected_split="validation")


def test_relation_cue_entity_arguments_are_source_extractable_and_typed():
    from memora.claim_student import add_source_cue_entities

    participation = "On Monday, Kai attended the product launch."
    entities = [
        _entity(participation, "monday", "person", "Monday"),
        _entity(participation, "kai", "person", "Kai"),
    ]
    augmented = add_source_cue_entities(participation, entities)
    surfaces = {
        participation[item["mentions"][0]["start_char"]:item["mentions"][0]["end_char"]]
        for item in augmented
    }
    assert "Monday" not in surfaces
    assert "Kai" in surfaces
    assert "product launch" in surfaces
    assert any(
        item["entity_type"] == "event"
        and participation[item["mentions"][0]["start_char"]:item["mentions"][0]["end_char"]] == "product launch"
        for item in augmented
    )

    location = "The archive is located beneath the old library."
    augmented = add_source_cue_entities(location, [])
    assert any(
        item["entity_type"] == "facility"
        and location[item["mentions"][0]["start_char"]:item["mentions"][0]["end_char"]] == "archive"
        for item in augmented
    )
    assert any(
        item["entity_type"] == "place"
        and location[item["mentions"][0]["start_char"]:item["mentions"][0]["end_char"]] == "old library"
        for item in augmented
    )

    question = "Did Kai attend the product launch?"
    assert add_source_cue_entities(question, []) == []

    passport = "Asha's passport expires in July 2028."
    predicted = [_entity(passport, "asha", "person", "Asha"),
                 _entity(passport, "july", "place", "July")]
    augmented = add_source_cue_entities(passport, predicted)
    surfaces = {
        passport[item["mentions"][0]["start_char"]:item["mentions"][0]["end_char"]]
        for item in augmented
    }
    assert "July" not in surfaces
    assert "passport" in surfaces
    assert any(item["entity_type"] == "object" and item["name"] == "passport" for item in augmented)


def test_reported_document_and_approval_agent_source_entities_are_added():
    from memora.claim_student import add_source_cue_entities

    source = (
        "According to the meeting minutes, the board approved the plan, "
        "but the chair has not confirmed it."
    )
    augmented = add_source_cue_entities(source, [])
    spans = {
        source[item["mentions"][0]["start_char"]:item["mentions"][0]["end_char"]]:
        item["entity_type"]
        for item in augmented
    }
    assert spans["meeting minutes"] == "document"
    assert spans["board"] == "organization"
    assert spans["plan"] == "project"
    assert spans["chair"] == "person"


def test_named_pets_use_animal_type_for_each_conjoined_mention():
    from memora.claim_student import add_source_cue_entities

    source = "Mara has two cats named Pixel and Comet."
    entities = [
        _entity(source, "pixel", "person", "Pixel"),
        _entity(source, "comet", "place", "Comet"),
    ]
    augmented = add_source_cue_entities(source, entities)
    types = {
        source[item["mentions"][0]["start_char"]:item["mentions"][0]["end_char"]]:
        item["entity_type"]
        for item in augmented
    }
    assert types["Pixel"] == "animal"
    assert types["Comet"] == "animal"


def test_end_to_end_evaluator_runs_local_entity_and_relation_students():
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
    train = _jsonl(_row(
        "tr-1", "g-train", "train", train_text, train_entities, [train_claim]
    ))
    validation = _jsonl(_row(
        "va-1", "g-validation", "validation", validation_text, validation_entities, [validation_claim]
    ))
    entity_model = train_entity_student(train, validation).model
    claim_model = train_claim_student(train, validation).model

    from memora.claim_student import evaluate_claim_student_end_to_end

    report, predictions = evaluate_claim_student_end_to_end(
        entity_model, claim_model, validation, expected_split="validation"
    )
    assert report["entity_input"] == "local_entity_student_predictions"
    assert report["examples"] == 1
    assert report["training_examples"] == 1
    assert report["training_digest_sha256"] == hashlib.sha256(train.encode("utf-8")).hexdigest()
    assert report["entity_reference_alignment"]["method"] == "unique_exact_source_span"
    assert "entity_mentions_by_span" in report
    assert "entity_object_claim_structure" in report
    assert "literal_claim_structure" in report

    row = json.loads(predictions)
    assert row["example_id"] == "va-1"
    assert set(row["extraction"]) == {"entities", "claims"}
    for entity in row["extraction"]["entities"]:
        for mention in entity["mentions"]:
            assert validation_text[mention["start_char"]:mention["end_char"]] == entity["name"]
    for claim in row["extraction"]["claims"]:
        evidence = claim["evidence"][0]
        assert validation_text[evidence["start_char"]:evidence["end_char"]] == evidence["quote"]


def test_end_to_end_evaluator_refuses_test_split_and_mismatched_training_models():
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
    train = _jsonl(_row(
        "tr-1", "g-train", "train", train_text, train_entities, [train_claim]
    ))
    validation = _jsonl(_row(
        "va-1", "g-validation", "validation", validation_text, validation_entities, [validation_claim]
    ))
    entity_model = train_entity_student(train, validation).model
    claim_model = train_claim_student(train, validation).model

    from memora.claim_student import evaluate_claim_student_end_to_end

    with pytest.raises(ValueError, match="validation_only"):
        evaluate_claim_student_end_to_end(entity_model, claim_model, validation, expected_split="test")

    other_text = "Rita works for Delta Labs."
    other_entities = _entities(
        other_text, ("rita", "person", "Rita", 0), ("delta", "organization", "Delta Labs", 0)
    )
    other_claim = _claim(
        other_text, subject_ref="rita", predicate_id="works_for", object_entity_ref="delta"
    )
    other_train = _jsonl(_row(
        "tr-1", "g-train", "train", other_text, other_entities, [other_claim]
    ))
    mismatched_entity_model = train_entity_student(other_train, validation).model
    with pytest.raises(ValueError, match="training_provenance_mismatch"):
        evaluate_claim_student_end_to_end(
            mismatched_entity_model, claim_model, validation, expected_split="validation"
        )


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
