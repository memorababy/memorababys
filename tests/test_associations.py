from __future__ import annotations

from memora.claims import store_extraction
from memora.config import Settings
from memora.ingest import ingest_text


def test_extraction_builds_typed_contextual_associations(database):
    settings = Settings()
    first_text = "Alice works for Acme."
    first_episode = ingest_text(database, settings, first_text).episode_id
    first = store_extraction(database, settings, first_episode, {
        "extractor_name": "association-test",
        "extractor_version": "1",
        "entities": [
            {
                "ref": "alice",
                "entity_type": "person",
                "name": "Alice",
                "mentions": [{
                    "start_char": 0,
                    "end_char": 5,
                }],
            },
            {
                "ref": "acme",
                "entity_type": "organisation",
                "name": "Acme",
            },
        ],
        "claims": [{
            "subject_ref": "alice",
            "predicate_id": "works_for",
            "object_entity_ref": "acme",
            "evidence": [{
                "start_char": 0,
                "end_char": len(first_text),
                "quote": first_text,
                "mode": "stated",
                "extraction_confidence": 0.9,
                "attributions": [{"entity_ref": "alice", "act": "said"}],
            }],
        }],
    })
    alice_id = database.execute(
        "SELECT subject_id FROM claims WHERE created_run_id = ?",
        (first.extraction_run_id,),
    ).fetchone()[0]

    second_text = "Alice enjoys robotics."
    second_episode = ingest_text(database, settings, second_text).episode_id
    store_extraction(database, settings, second_episode, {
        "extractor_name": "association-test",
        "extractor_version": "1",
        "entities": [{
            "ref": "alice",
            "entity_type": "person",
            "name": "Alice",
            "existing_entity_id": alice_id,
            "mentions": [{
                "start_char": 0,
                "end_char": 5,
            }],
        }],
        "claims": [{
            "subject_ref": "alice",
            "predicate_id": "has_attribute",
            "object_value": "enjoys robotics",
            "evidence": [{
                "start_char": 0,
                "end_char": len(second_text),
                "quote": second_text,
                "mode": "stated",
                "extraction_confidence": 0.85,
                "attributions": [{"entity_ref": "alice", "act": "said"}],
            }],
        }],
    })

    row = database.execute(
        """SELECT kind, confidence, basis
           FROM memory_associations
           WHERE namespace = ?""",
        (settings.namespace,),
    ).fetchone()
    assert row is not None
    assert tuple(row) == ("shared_subject", 0.62, "same_subject")
    assert database.execute(
        """SELECT COUNT(*) FROM memory_associations
           WHERE claim_a <> claim_b"""
    ).fetchone()[0] == 1
