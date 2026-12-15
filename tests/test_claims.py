from __future__ import annotations

import pytest
from pydantic import ValidationError

from memora.claims import EvidenceInput, MentionInput, store_extraction
from memora.config import Settings
from memora.ingest import ingest_text
from memora.storage.integrity import check_database


def _payload(text: str, *, identifier: bool = False, quote: str = "I eat cakes") -> dict:
    start = text.index("I eat cakes")
    entity = {
        "ref": "linus",
        "entity_type": "person",
        "name": "Linus",
        "mentions": [{"start_char": 0, "end_char": 5, "confidence": 0.99}],
    }
    if identifier:
        entity["identifier"] = {"scheme": "test.person", "value": "linus-001"}
    return {
        "extractor_name": "synthetic-test-extractor",
        "extractor_version": "1",
        "entities": [entity],
        "claims": [{
            "subject_ref": "linus",
            "predicate_id": "has_attribute",
            "object_value": "eats cakes",
            "evidence": [{
                "start_char": start,
                "end_char": start + len(quote),
                "quote": quote,
                "mode": "stated",
                "extraction_confidence": 0.91,
                "attributions": [{"entity_ref": "linus", "act": "said"}],
            }],
        }],
    }


def _episode(database, text: str = 'Linus said: "I eat cakes."', namespace: str = "default"):
    result = ingest_text(database, Settings(namespace=namespace), text)
    return result.episode_id


@pytest.mark.parametrize(
    ("model", "payload"),
    [
        (MentionInput, {"start_char": True, "end_char": 5}),
        (MentionInput, {"start_char": 0, "end_char": True}),
        (MentionInput, {"start_char": 0, "end_char": 5, "confidence": True}),
        (EvidenceInput, {
            "start_char": True, "end_char": 5, "quote": "text", "mode": "stated",
            "extraction_confidence": 0.9, "attributions": [{"entity_ref": "speaker", "act": "said"}],
        }),
        (EvidenceInput, {
            "start_char": 0, "end_char": True, "quote": "text", "mode": "stated",
            "extraction_confidence": 0.9, "attributions": [{"entity_ref": "speaker", "act": "said"}],
        }),
        (EvidenceInput, {
            "start_char": 0, "end_char": 4, "quote": "text", "mode": "stated",
            "extraction_confidence": True, "attributions": [{"entity_ref": "speaker", "act": "said"}],
        }),
        (EvidenceInput, {
            "start_char": 0, "end_char": 4, "quote": "text", "mode": "stated",
            "extraction_confidence": 0.9, "hedged": 1,
            "attributions": [{"entity_ref": "speaker", "act": "said"}],
        }),
    ],
)
def test_claim_span_and_confidence_fields_reject_booleans(model, payload):
    with pytest.raises(ValidationError):
        model.model_validate(payload)


def test_claim_confidence_accepts_integer_numbers_but_not_booleans():
    mention = MentionInput.model_validate({"start_char": 0, "end_char": 5, "confidence": 1})
    evidence = EvidenceInput.model_validate({
        "start_char": 0,
        "end_char": 4,
        "quote": "text",
        "mode": "stated",
        "extraction_confidence": 1,
        "attributions": [{"entity_ref": "speaker", "act": "said"}],
    })
    assert mention.confidence == 1.0
    assert evidence.extraction_confidence == 1.0


def test_store_claims_entities_mentions_evidence_and_attribution(database):
    settings = Settings()
    text = 'Linus said: "I eat cakes."'
    episode_id = _episode(database, text)
    result = store_extraction(database, settings, episode_id, _payload(text))

    assert result.created is True
    assert result.stats["entities_created"] == 1
    assert result.stats["mentions_created"] == 1
    assert result.stats["claims_created"] == 1
    assert result.stats["evidence_created"] == 1
    assert result.stats["claims_rejected"] == []

    claim = database.execute(
        """SELECT c.polarity, p.id, c.object_literal_json
           FROM claims c JOIN predicates p ON p.id = c.predicate_id"""
    ).fetchone()
    assert tuple(claim) == ("affirmed", "has_attribute", '"eats cakes"')

    evidence = database.execute(
        "SELECT quote, start_char, end_char, source_reliability FROM claim_evidence"
    ).fetchone()
    assert tuple(evidence) == ("I eat cakes", text.index("I eat cakes"), text.index("I eat cakes") + 11, "unknown")

    attribution = database.execute(
        """SELECT a.act, e.type FROM evidence_attributions a
           JOIN entities e ON e.id = a.entity_id"""
    ).fetchone()
    assert tuple(attribution) == ("said", "person")
    assert database.execute("SELECT COUNT(*) FROM claims_fts").fetchone()[0] == 1

    runs = database.execute(
        "SELECT extractor_name, status FROM extraction_runs WHERE episode_id = ? ORDER BY created_at, id",
        (episode_id,),
    ).fetchall()
    assert ("pending", "skipped") in [tuple(row) for row in runs]
    assert ("synthetic-test-extractor", "completed") in [tuple(row) for row in runs]
    assert check_database(database).ok


def test_bad_claim_is_rejected_without_discarding_valid_claim(database):
    settings = Settings()
    text = 'Linus said: "I eat cakes."'
    episode_id = _episode(database, text)
    valid = _payload(text)["claims"][0]
    invalid = {
        **valid,
        "evidence": [{
            **valid["evidence"][0],
            "quote": "this is not the source text",
        }],
    }
    payload = {
        **_payload(text),
        "claims": [invalid, valid],
    }
    result = store_extraction(database, settings, episode_id, payload)

    assert result.stats["claims_created"] == 1
    assert result.stats["evidence_created"] == 1
    assert result.stats["claims_rejected"] == [{"index": 0, "code": "evidence_quote_mismatch"}]
    assert database.execute("SELECT COUNT(*) FROM claims").fetchone()[0] == 1
    assert database.execute("SELECT COUNT(*) FROM claim_evidence").fetchone()[0] == 1
    assert check_database(database).ok


def test_malformed_claim_schema_is_rejected_individually(database):
    settings = Settings()
    text = 'Linus said: "I eat cakes."'
    episode_id = _episode(database, text)
    malformed = {"subject_ref": "linus", "predicate_id": "has_attribute"}
    valid = _payload(text)["claims"][0]
    payload = {**_payload(text), "claims": [malformed, valid]}
    result = store_extraction(database, settings, episode_id, payload)

    assert result.stats["claims_rejected"] == [{"index": 0, "code": "invalid_claim_schema"}]
    assert result.stats["claims_created"] == 1
    assert database.execute("SELECT COUNT(*) FROM claims").fetchone()[0] == 1


def test_extraction_replay_does_not_duplicate_any_rows(database):
    settings = Settings()
    text = 'Linus said: "I eat cakes."'
    episode_id = _episode(database, text)
    payload = _payload(text)
    first = store_extraction(database, settings, episode_id, payload)
    second = store_extraction(database, settings, episode_id, payload)

    assert first.created is True
    assert second.created is False
    assert first.extraction_run_id == second.extraction_run_id
    for table in ("entities", "mentions", "claims", "claim_evidence", "extraction_runs"):
        assert database.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == (
            2 if table == "extraction_runs" else 1
        )


def test_same_name_alone_never_merges_entities(database):
    settings = Settings()
    text = 'Linus said: "I eat cakes."'
    first_episode = _episode(database, text)
    second_episode = _episode(database, text)
    first = store_extraction(database, settings, first_episode, _payload(text))
    second = store_extraction(database, settings, second_episode, _payload(text))

    first_subject = database.execute(
        "SELECT subject_id FROM claims WHERE created_run_id = ?",
        (first.extraction_run_id,),
    ).fetchone()[0]
    second_subject = database.execute(
        "SELECT subject_id FROM claims WHERE created_run_id = ?",
        (second.extraction_run_id,),
    ).fetchone()[0]
    assert first_subject != second_subject
    assert database.execute("SELECT COUNT(*) FROM entities").fetchone()[0] == 2


def test_unique_identifier_reuses_entity_and_adds_independent_evidence(database):
    settings = Settings()
    text = 'Linus said: "I eat cakes."'
    first_episode = _episode(database, text)
    second_episode = _episode(database, text)
    first = store_extraction(database, settings, first_episode, _payload(text, identifier=True))
    second = store_extraction(database, settings, second_episode, _payload(text, identifier=True))

    assert second.stats["entities_created"] == 0
    assert database.execute("SELECT COUNT(*) FROM entities").fetchone()[0] == 1
    assert database.execute("SELECT COUNT(*) FROM claims").fetchone()[0] == 1
    assert database.execute("SELECT COUNT(*) FROM claim_evidence").fetchone()[0] == 2
    assert first.extraction_run_id != second.extraction_run_id
    assert check_database(database).ok


def test_invalid_predicate_object_kind_is_rejected(database):
    text = 'Linus said: "I eat cakes."'
    episode_id = _episode(database, text)
    claim = {
        "subject_ref": "linus",
        "predicate_id": "lives_in",
        "object_value": "Zürich",
        "evidence": [{
            "start_char": text.index("I eat cakes"),
            "end_char": text.index("I eat cakes") + 11,
            "quote": "I eat cakes",
            "mode": "stated",
            "extraction_confidence": 0.8,
            "attributions": [{"entity_ref": "linus", "act": "said"}],
        }],
    }
    result = store_extraction(
        database, Settings(), episode_id,
        {**_payload(text), "claims": [claim]},
    )
    assert result.stats["claims_rejected"] == [{"index": 0, "code": "predicate_requires_entity"}]
    assert database.execute("SELECT COUNT(*) FROM claims").fetchone()[0] == 0


def test_reported_evidence_keeps_ordered_attribution_chain(database):
    settings = Settings()
    text = 'A says B told him "I eat cakes."'
    episode_id = _episode(database, text)
    payload = {
        "extractor_name": "synthetic-test-extractor",
        "extractor_version": "1",
        "entities": [
            {"ref": "a", "entity_type": "person", "name": "A"},
            {"ref": "b", "entity_type": "person", "name": "B"},
        ],
        "claims": [{
            "subject_ref": "b",
            "predicate_id": "has_attribute",
            "object_value": "eats cakes",
            "evidence": [{
                "start_char": text.index("I eat cakes"),
                "end_char": text.index("I eat cakes") + 11,
                "quote": "I eat cakes",
                "mode": "reported",
                "extraction_confidence": 0.7,
                "attributions": [
                    {"entity_ref": "a", "act": "said"},
                    {"entity_ref": "b", "act": "said"},
                ],
            }],
        }],
    }
    result = store_extraction(database, settings, episode_id, payload)
    assert result.stats["claims_created"] == 1
    chain = database.execute(
        """SELECT e.type, a.act FROM evidence_attributions a
           LEFT JOIN entities e ON e.id = a.entity_id
           ORDER BY a.position"""
    ).fetchall()
    assert len(chain) == 2
    assert [row["act"] for row in chain] == ["said", "said"]


def test_existing_entity_must_belong_to_active_namespace(database):
    text = 'Linus said: "I eat cakes."'
    episode_one = _episode(database, text, namespace="one")
    episode_two = _episode(database, text, namespace="two")
    first = store_extraction(database, Settings(namespace="one"), episode_one, _payload(text))
    existing_id = database.execute(
        "SELECT subject_id FROM claims WHERE created_run_id = ?",
        (first.extraction_run_id,),
    ).fetchone()[0]

    payload = _payload(text)
    payload["entities"][0].pop("mentions")
    payload["entities"][0]["existing_entity_id"] = existing_id
    try:
        store_extraction(database, Settings(namespace="two"), episode_two, payload)
    except ValueError as exc:
        assert str(exc) == "existing_entity_not_found"
    else:
        raise AssertionError("cross-namespace entity reuse was not rejected")
    assert database.execute("SELECT COUNT(*) FROM claims").fetchone()[0] == 1


def test_invalid_evidence_time_is_rejected_per_claim(database):
    text = 'Linus said: "I eat cakes."'
    episode_id = _episode(database, text)
    claim = _payload(text)["claims"][0]
    claim["valid_from"] = "2026-13"
    result = store_extraction(database, Settings(), episode_id, {**_payload(text), "claims": [claim]})
    assert result.stats["claims_rejected"] == [{"index": 0, "code": "invalid_validity_time"}]
    assert database.execute("SELECT COUNT(*) FROM claims").fetchone()[0] == 0


def test_mentions_with_bad_offsets_are_rejected_without_fake_surface(database):
    text = 'Linus said: "I eat cakes."'
    episode_id = _episode(database, text)
    payload = _payload(text)
    payload["entities"][0]["mentions"] = [{"start_char": 0, "end_char": 999, "confidence": 1.0}]
    result = store_extraction(database, Settings(), episode_id, payload)
    assert result.stats["mentions_created"] == 0
    assert result.stats["mentions_rejected"] == [{
        "entity_ref": "linus", "index": 0, "code": "mention_span_out_of_bounds"
    }]
    assert check_database(database).ok



def test_unicode_offsets_are_preserved_exactly(database):
    text = '😀 Linus said: "I eat cakes."'
    episode_id = _episode(database, text)
    payload = _payload(text)
    payload["entities"][0]["mentions"] = [{
        "start_char": text.index("Linus"),
        "end_char": text.index("Linus") + len("Linus"),
    }]
    result = store_extraction(database, Settings(), episode_id, payload)
    assert result.stats["claims_created"] == 1
    mention = database.execute("SELECT surface FROM mentions").fetchone()[0]
    assert mention == "Linus"
    assert check_database(database).ok


def test_oversized_literal_is_rejected_without_partial_claim(database):
    text = 'Linus said: "I eat cakes."'
    episode_id = _episode(database, text)
    claim = _payload(text)["claims"][0]
    claim["object_value"] = "x" * 4_097
    result = store_extraction(database, Settings(), episode_id, {**_payload(text), "claims": [claim]})
    assert result.stats["claims_rejected"] == [{"index": 0, "code": "invalid_claim_schema"}]
    assert database.execute("SELECT COUNT(*) FROM claims").fetchone()[0] == 0



def test_invalid_top_level_entity_rolls_back_the_full_extraction(database):
    text = 'Linus said: "I eat cakes."'
    episode_id = _episode(database, text)
    payload = _payload(text)
    payload["entities"][0].pop("mentions")
    payload["entities"][0]["existing_entity_id"] = "ent_does_not_exist"

    before_runs = database.execute(
        "SELECT COUNT(*) FROM extraction_runs WHERE episode_id = ?", (episode_id,)
    ).fetchone()[0]
    try:
        store_extraction(database, Settings(), episode_id, payload)
    except ValueError as exc:
        assert str(exc) == "existing_entity_not_found"
    else:
        raise AssertionError("missing entity ID was accepted")

    after_runs = database.execute(
        "SELECT COUNT(*) FROM extraction_runs WHERE episode_id = ?", (episode_id,)
    ).fetchone()[0]
    placeholder = database.execute(
        "SELECT status FROM extraction_runs WHERE episode_id = ? AND extractor_name = 'pending'",
        (episode_id,),
    ).fetchone()[0]
    assert after_runs == before_runs
    assert placeholder == "queued"
    assert database.execute("SELECT COUNT(*) FROM entities").fetchone()[0] == 0
    assert database.execute("SELECT COUNT(*) FROM claims").fetchone()[0] == 0


def test_reversed_claim_validity_interval_is_rejected(database):
    text = 'Linus said: "I eat cakes."'
    episode_id = _episode(database, text)
    claim = _payload(text)["claims"][0]
    claim.update(
        valid_from="2025-01-01",
        valid_from_precision="day",
        valid_to="2024-12-31",
        valid_to_precision="day",
    )

    result = store_extraction(
        database, Settings(), episode_id, {**_payload(text), "claims": [claim]}
    )

    assert result.stats["claims_rejected"] == [
        {"index": 0, "code": "invalid_validity_time"}
    ]
    assert database.execute("SELECT COUNT(*) FROM claims").fetchone()[0] == 0


def test_coarse_valid_to_precision_covers_its_entire_period(database):
    text = 'Linus said: "I eat cakes."'
    episode_id = _episode(database, text)
    claim = _payload(text)["claims"][0]
    claim.update(
        valid_from="2024-02-28",
        valid_from_precision="day",
        valid_to="2024-02",
        valid_to_precision="month",
    )

    result = store_extraction(
        database, Settings(), episode_id, {**_payload(text), "claims": [claim]}
    )

    assert result.stats["claims_created"] == 1
    assert result.stats["claims_rejected"] == []


def test_claim_validity_precision_must_match_value_granularity(database):
    text = 'Linus said: "I eat cakes."'
    episode_id = _episode(database, text)
    claim = _payload(text)["claims"][0]
    claim.update(valid_from="2024-02", valid_from_precision="day")

    result = store_extraction(
        database, Settings(), episode_id, {**_payload(text), "claims": [claim]}
    )

    assert result.stats["claims_rejected"] == [
        {"index": 0, "code": "invalid_validity_time"}
    ]
    assert database.execute("SELECT COUNT(*) FROM claims").fetchone()[0] == 0
