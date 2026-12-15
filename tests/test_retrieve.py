from __future__ import annotations

from datetime import UTC, datetime

import pytest

from memora.claims import store_extraction
from memora.config import Settings
from memora.ingest import ingest_text
from memora.retrieve import _add_candidate, retrieve_text
from memora.storage.integrity import check_database


def _add_episode(
    database,
    text: str,
    *,
    namespace: str = "default",
    occurred_at: datetime | None = None,
    reliability: str = "unknown",
) -> str:
    result = ingest_text(
        database,
        Settings(namespace=namespace),
        text,
        source_kind="synthetic_test",
        source_name="Synthetic retrieval fixture",
        source_reliability=reliability,
        occurred_at=occurred_at,
    )
    return result.episode_id


def _store_work_graph(database) -> tuple[str, str, str, str]:
    settings = Settings()
    first_text = "Linus works for Acme."
    first_episode = _add_episode(
        database,
        first_text,
        occurred_at=datetime(2026, 1, 10, 12, 0, tzinfo=UTC),
        reliability="high",
    )
    first_payload = {
        "extractor_name": "retrieval-fixture",
        "extractor_version": "1",
        "entities": [
            {"ref": "linus", "entity_type": "person", "name": "Linus"},
            {
                "ref": "acme",
                "entity_type": "organisation",
                "name": "Acme",
                "identifier": {"scheme": "test.organisation", "value": "acme-001"},
            },
        ],
        "claims": [{
            "subject_ref": "linus",
            "predicate_id": "works_for",
            "object_entity_ref": "acme",
            "evidence": [{
                "start_char": 0,
                "end_char": len(first_text),
                "quote": first_text,
                "mode": "stated",
                "extraction_confidence": 0.93,
                "attributions": [{"entity_ref": "linus", "act": "said"}],
            }],
        }],
    }
    store_extraction(database, settings, first_episode, first_payload)

    first_claim_id = str(database.execute(
        "SELECT id FROM claims WHERE predicate_id = 'works_for'"
    ).fetchone()["id"])
    second_text = "Acme is located in Zurich."
    second_episode = _add_episode(
        database,
        second_text,
        occurred_at=datetime(2025, 2, 3, 9, 30, tzinfo=UTC),
        reliability="medium",
    )
    second_payload = {
        "extractor_name": "retrieval-fixture",
        "extractor_version": "1",
        "entities": [
            {
                "ref": "acme",
                "entity_type": "organisation",
                "name": "Acme",
                "identifier": {"scheme": "test.organisation", "value": "acme-001"},
            },
            {"ref": "zurich", "entity_type": "place", "name": "Zurich"},
        ],
        "claims": [{
            "subject_ref": "acme",
            "predicate_id": "located_in",
            "object_entity_ref": "zurich",
            "evidence": [{
                "start_char": 0,
                "end_char": len(second_text),
                "quote": second_text,
                "mode": "stated",
                "extraction_confidence": 0.87,
                "attributions": [{"entity_ref": "acme", "act": "said"}],
            }],
        }],
    }
    store_extraction(database, settings, second_episode, second_payload)
    second_claim_id = str(database.execute(
        "SELECT id FROM claims WHERE predicate_id = 'located_in'"
    ).fetchone()["id"])
    return first_episode, second_episode, first_claim_id, second_claim_id


def test_lexical_retrieval_returns_exact_original_segment(database):
    text = "Synthetic note: Linus prefers lemon cakes."
    episode_id = _add_episode(database, text)
    result = retrieve_text(database, Settings(), "Linus")

    assert result.query_tokens == ("linus",)
    assert len(result.episodes) == 1
    episode = result.episodes[0]
    assert episode.episode_id == episode_id
    assert episode.text_excerpt == text
    assert episode.matched_segments[0].text == text
    assert text[episode.matched_segments[0].start_char:episode.matched_segments[0].end_char] == text
    assert "segments_fts" in episode.rank_sources


def test_direct_episode_candidate_cap_reports_truncation(database):
    for index in range(21):
        _add_episode(database, f"Target memory number {index}.")

    result = retrieve_text(database, Settings(), "target", limit=1, max_hops=0)

    assert len(result.episodes) == 1
    assert result.expansion_truncated is True


def test_direct_claim_candidate_cap_reports_truncation(database):
    text = "A synthetic note describes one subject."
    episode_id = _add_episode(database, text)
    payload = {
        "extractor_name": "direct-claim-cap-fixture",
        "extractor_version": "1",
        "entities": [{"ref": "subject", "entity_type": "person", "name": "Subject"}],
        "claims": [
            {
                "subject_ref": "subject",
                "predicate_id": "has_attribute",
                "object_value": f"target-fact-{index}",
                "evidence": [{
                    "start_char": 0,
                    "end_char": len(text),
                    "quote": text,
                    "mode": "stated",
                    "extraction_confidence": 0.9,
                    "attributions": [{"entity_ref": "subject", "act": "said"}],
                }],
            }
            for index in range(21)
        ],
    }
    store_extraction(database, Settings(), episode_id, payload)

    result = retrieve_text(database, Settings(), "target", limit=1, max_hops=0)

    assert len(result.claims) == 1
    assert result.expansion_truncated is True


def test_direct_entity_name_candidate_cap_reports_truncation(database):
    text = "An unrelated synthetic note."
    episode_id = _add_episode(database, text)
    entities = [
        {"ref": f"target-{index}", "entity_type": "organisation", "name": f"Target Entity {index}"}
        for index in range(21)
    ]
    store_extraction(database, Settings(), episode_id, {
        "extractor_name": "direct-entity-cap-fixture",
        "extractor_version": "1",
        "entities": entities,
        "claims": [],
    })

    result = retrieve_text(database, Settings(), "target", limit=1, max_hops=0)

    assert len(result.entities) == 1
    assert result.expansion_truncated is True


def test_duplicate_entity_alias_rows_do_not_starve_other_entities(database):
    settings = Settings()
    shared_identifier = {"scheme": "test.organisation", "value": "shared-target"}
    for index in range(41):
        episode_id = _add_episode(database, f"Unrelated synthetic memory {index}.")
        store_extraction(database, settings, episode_id, {
            "extractor_name": "repeated-alias-fixture",
            "extractor_version": "1",
            "entities": [{
                "ref": "target",
                "entity_type": "organisation",
                "name": "Target",
                "identifier": shared_identifier,
            }],
            "claims": [],
        })
    competitor_episode = _add_episode(database, "Another unrelated synthetic memory.")
    store_extraction(database, settings, competitor_episode, {
        "extractor_name": "repeated-alias-fixture",
        "extractor_version": "1",
        "entities": [{
            "ref": "competitor",
            "entity_type": "organisation",
            "name": "Target Competitor",
        }],
        "claims": [],
    })

    result = retrieve_text(database, settings, "target", limit=10, max_hops=0)

    names = {entity.name for entity in result.entities}
    assert "Target" in names
    assert "Target Competitor" in names
    assert result.expansion_truncated is False


def test_episode_mention_seed_cap_reports_truncation(database):
    names = [f"Entity{index}" for index in range(101)]
    text = "marker " + " ".join(names)
    episode_id = _add_episode(database, text)
    entities = []
    for name in names:
        start = text.index(name)
        entities.append({
            "ref": name.lower(),
            "entity_type": "organisation",
            "name": name,
            "mentions": [{"start_char": start, "end_char": start + len(name)}],
        })
    store_extraction(database, Settings(), episode_id, {
        "extractor_name": "mention-seed-cap-fixture",
        "extractor_version": "1",
        "entities": entities,
        "claims": [],
    })

    result = retrieve_text(database, Settings(), "marker", limit=1, max_hops=0)

    assert len(result.episodes) == 1
    assert result.expansion_truncated is True


def test_long_matching_episodes_do_not_consume_segment_candidate_budget(database):
    text = "needle " * 14_285
    episode_ids = {
        _add_episode(database, text)
        for _ in range(13)
    }
    assert len(episode_ids) == 13

    result = retrieve_text(database, Settings(), "needle", limit=50)

    assert {episode.episode_id for episode in result.episodes} == episode_ids
    assert all(len(episode.matched_segments) == 3 for episode in result.episodes)


def test_retrieval_fuses_claim_and_entity_name_channels(database):
    _, _, works_for_id, _ = _store_work_graph(database)
    result = retrieve_text(database, Settings(), "Linus")

    assert works_for_id in {claim.claim_id for claim in result.claims}
    assert any("claims_fts" in claim.rank_sources for claim in result.claims)
    assert any(entity.name == "Linus" and "entity_names_fts" in entity.rank_sources for entity in result.entities)


def test_bounded_graph_expansion_finds_related_claim_and_preserves_evidence(database):
    first_episode, second_episode, works_for_id, located_in_id = _store_work_graph(database)

    direct = retrieve_text(database, Settings(), "Linus", max_hops=0)
    assert works_for_id in {claim.claim_id for claim in direct.claims}
    assert located_in_id not in {claim.claim_id for claim in direct.claims}

    expanded = retrieve_text(database, Settings(), "Linus", max_hops=1)
    related = next(claim for claim in expanded.claims if claim.claim_id == located_in_id)
    assert related.graph_hops == 1
    assert "entity_claim_expansion" in related.rank_sources
    assert related.object_entity_name == "Zurich"
    assert related.evidence[0].quote == "Acme is located in Zurich."
    assert related.evidence[0].episode_id == second_episode
    assert related.evidence[0].source_reliability == "medium"
    assert related.evidence[0].extraction_confidence == pytest.approx(0.87)
    assert related.evidence[0].origin_independence == "unconfirmed"
    assert related.evidence[0].attributions[0].entity_name == "Acme"
    assert {episode.episode_id for episode in expanded.episodes} >= {first_episode, second_episode}
    assert check_database(database).ok


def test_per_entity_same_as_expansion_reports_truncation(database):
    text = "A synthetic note mentions Hub."
    episode_id = _add_episode(database, text)
    entities = [{
        "ref": "hub", "entity_type": "organisation", "name": "Hub",
        "mentions": [{"start_char": text.index("Hub"), "end_char": text.index("Hub") + 3}],
    }]
    entities.extend(
        {"ref": f"alias-{index}", "entity_type": "organisation", "name": f"Alias {index}"}
        for index in range(101)
    )
    store_extraction(database, Settings(), episode_id, {
        "extractor_name": "retrieval-same-as-truncation-fixture",
        "extractor_version": "1",
        "entities": entities,
        "claims": [],
    })
    hub_id = str(database.execute("SELECT entity_id FROM entity_names WHERE name = 'Hub'").fetchone()[0])
    alias_ids = [
        str(row[0]) for row in database.execute(
            "SELECT entity_id FROM entity_names WHERE name LIKE 'Alias %' ORDER BY name"
        ).fetchall()
    ]
    assert len(alias_ids) == 101
    for index, alias_id in enumerate(alias_ids):
        database.execute(
            """INSERT INTO entity_links (id, entity_a, entity_b, kind, decided_by, created_at)
               VALUES (?, ?, ?, 'same_as', 'synthetic-test', '2026-01-01T00:00:00Z')""",
            (f"same-as-truncation-{index}", hub_id, alias_id),
        )

    result = retrieve_text(database, Settings(), "synthetic", max_hops=1)

    assert result.expansion_truncated is True
    assert any(entity.name == "Hub" for entity in result.entities)


def test_per_entity_claim_expansion_reports_truncation(database):
    text = "The archive note mentions Hub as its owner."
    episode_id = _add_episode(database, text)
    payload = {
        "extractor_name": "retrieval-truncation-fixture",
        "extractor_version": "1",
        "entities": [{
            "ref": "hub", "entity_type": "organisation", "name": "Hub",
            "mentions": [{"start_char": text.index("Hub"), "end_char": text.index("Hub") + 3}],
        }],
        "claims": [
            {
                "subject_ref": "hub",
                "predicate_id": "has_attribute",
                "object_value": f"fact-{index}",
                "evidence": [{
                    "start_char": 0,
                    "end_char": len(text),
                    "quote": text,
                    "mode": "stated",
                    "extraction_confidence": 0.9,
                    "attributions": [{"entity_ref": "hub", "act": "said"}],
                }],
            }
            for index in range(41)
        ],
    }
    store_extraction(database, Settings(), episode_id, payload)

    result = retrieve_text(database, Settings(), "archive", max_hops=1, limit=50)

    assert result.expansion_truncated is True
    assert len(result.claims) == 40


def test_per_claim_link_expansion_reports_truncation(database):
    text = "The archive note mentions Hub as its owner."
    episode_id = _add_episode(database, text)
    entities = [{
        "ref": "hub", "entity_type": "organisation", "name": "Hub",
        "mentions": [{"start_char": text.index("Hub"), "end_char": text.index("Hub") + 3}],
    }]
    entities.extend(
        {"ref": f"alias-{index}", "entity_type": "person", "name": f"Alias {index}"}
        for index in range(41)
    )
    claims = []
    for index in range(42):
        ref = "hub" if index == 0 else f"alias-{index - 1}"
        claims.append({
            "subject_ref": ref,
            "predicate_id": "has_attribute",
            "object_value": f"fact-{index}",
            "evidence": [{
                "start_char": 0,
                "end_char": len(text),
                "quote": text,
                "mode": "stated",
                "extraction_confidence": 0.9,
                "attributions": [{"entity_ref": ref, "act": "said"}],
            }],
        })
    store_extraction(database, Settings(), episode_id, {
        "extractor_name": "retrieval-claim-link-truncation-fixture",
        "extractor_version": "1",
        "entities": entities,
        "claims": claims,
    })
    claim_ids = {
        str(row["object_literal_json"]): str(row["id"])
        for row in database.execute("SELECT id, object_literal_json FROM claims").fetchall()
    }
    primary_claim = claim_ids['"fact-0"']
    for index in range(1, 42):
        database.execute(
            """INSERT INTO claim_links (id, from_claim_id, to_claim_id, kind, basis, created_at)
               VALUES (?, ?, ?, 'derived_from', 'synthetic truncation test', '2026-01-01T00:00:00Z')""",
            (f"claim-link-truncation-{index}", primary_claim, claim_ids[f'"fact-{index}"']),
        )

    result = retrieve_text(database, Settings(), "fact-0", max_hops=1, limit=50)

    assert result.expansion_truncated is True
    assert any(claim.claim_id == primary_claim for claim in result.claims)


def test_time_filter_excludes_unknown_and_out_of_window_evidence(database):
    _, second_episode, _, located_in_id = _store_work_graph(database)
    unknown_episode = _add_episode(database, "A Linus note with unknown date.")

    without_filter = retrieve_text(database, Settings(), "Linus", max_hops=1)
    assert unknown_episode in {episode.episode_id for episode in without_filter.episodes}

    filtered = retrieve_text(
        database,
        Settings(),
        "Linus",
        max_hops=1,
        occurred_after=datetime(2025, 6, 1, tzinfo=UTC),
    )
    assert second_episode not in {episode.episode_id for episode in filtered.episodes}
    assert located_in_id not in {claim.claim_id for claim in filtered.claims}
    assert unknown_episode not in {episode.episode_id for episode in filtered.episodes}


def test_query_operators_are_treated_as_words_not_fts_syntax(database):
    _add_episode(database, "A synthetic note mentions Linus.")
    result = retrieve_text(database, Settings(), 'Linus" OR * NEAR()')
    assert result.query_tokens == ("linus", "or", "near")
    assert result.episodes


def test_invalid_query_and_expansion_parameters_are_rejected(database):
    with pytest.raises(ValueError, match="searchable word"):
        retrieve_text(database, Settings(), " -- !!! ")
    with pytest.raises(ValueError, match="max_hops"):
        retrieve_text(database, Settings(), "Linus", max_hops=3)
    with pytest.raises(ValueError, match="limit must be an integer"):
        retrieve_text(database, Settings(), "Linus", limit=True)
    with pytest.raises(ValueError, match="max_hops must be an integer"):
        retrieve_text(database, Settings(), "Linus", max_hops=True)
    with pytest.raises(ValueError, match="occurred_after must be a datetime"):
        retrieve_text(database, Settings(), "Linus", occurred_after="yesterday")
    with pytest.raises(ValueError, match="occurred_after"):
        retrieve_text(
            database,
            Settings(),
            "Linus",
            occurred_after=datetime(2026, 1, 1),
        )
    with pytest.raises(ValueError, match="must not be later"):
        retrieve_text(
            database,
            Settings(),
            "Linus",
            occurred_after=datetime(2026, 2, 1, tzinfo=UTC),
            occurred_before=datetime(2026, 1, 1, tzinfo=UTC),
        )


def test_namespace_isolation_applies_to_all_search_channels(database):
    _add_episode(database, "Linus lives in private namespace one.", namespace="one")
    _add_episode(database, "Linus lives in private namespace two.", namespace="two")

    one = retrieve_text(database, Settings(namespace="one"), "Linus")
    two = retrieve_text(database, Settings(namespace="two"), "Linus")

    assert len(one.episodes) == 1
    assert len(two.episodes) == 1
    assert one.episodes[0].episode_id != two.episodes[0].episode_id


def test_same_as_is_followed_but_different_from_is_not(database):
    settings = Settings()
    linus_text = "Linus appears in this synthetic episode."
    linus_episode = _add_episode(database, linus_text)
    store_extraction(database, settings, linus_episode, {
        "extractor_name": "identity-fixture",
        "extractor_version": "1",
        "entities": [{"ref": "linus", "entity_type": "person", "name": "Linus"}],
        "claims": [],
    })
    linus_id = str(database.execute(
        "SELECT entity_id FROM entity_names WHERE name = 'Linus'"
    ).fetchone()["entity_id"])

    alias_text = "Alias likes tea."
    alias_episode = _add_episode(database, alias_text)
    store_extraction(database, settings, alias_episode, {
        "extractor_name": "identity-fixture",
        "extractor_version": "1",
        "entities": [{"ref": "alias", "entity_type": "person", "name": "Alias"}],
        "claims": [{
            "subject_ref": "alias",
            "predicate_id": "has_attribute",
            "object_value": "likes tea",
            "evidence": [{
                "start_char": 0,
                "end_char": len(alias_text),
                "quote": alias_text,
                "mode": "stated",
                "extraction_confidence": 0.8,
                "attributions": [{"entity_ref": "alias", "act": "said"}],
            }],
        }],
    })
    alias_id = str(database.execute(
        "SELECT entity_id FROM entity_names WHERE name = 'Alias'"
    ).fetchone()["entity_id"])

    other_text = "Otherperson likes coffee."
    other_episode = _add_episode(database, other_text)
    store_extraction(database, settings, other_episode, {
        "extractor_name": "identity-fixture",
        "extractor_version": "1",
        "entities": [{"ref": "other", "entity_type": "person", "name": "Otherperson"}],
        "claims": [{
            "subject_ref": "other",
            "predicate_id": "has_attribute",
            "object_value": "likes coffee",
            "evidence": [{
                "start_char": 0,
                "end_char": len(other_text),
                "quote": other_text,
                "mode": "stated",
                "extraction_confidence": 0.8,
                "attributions": [{"entity_ref": "other", "act": "said"}],
            }],
        }],
    })
    other_id = str(database.execute(
        "SELECT entity_id FROM entity_names WHERE name = 'Otherperson'"
    ).fetchone()["entity_id"])

    database.execute(
        """INSERT INTO entity_links (id, entity_a, entity_b, kind, decided_by, created_at)
           VALUES ('lnk_same', ?, ?, 'same_as', 'test', '2026-01-01T00:00:00Z')""",
        (linus_id, alias_id),
    )
    database.execute(
        """INSERT INTO entity_links (id, entity_a, entity_b, kind, decided_by, created_at)
           VALUES ('lnk_different', ?, ?, 'different_from', 'test', '2026-01-01T00:00:00Z')""",
        (linus_id, other_id),
    )

    result = retrieve_text(database, settings, "Linus", max_hops=2)
    found_claim_subjects = {claim.subject_id for claim in result.claims}
    assert alias_id in found_claim_subjects
    assert other_id not in found_claim_subjects
    assert check_database(database).ok


def test_explicit_claim_link_is_followed_without_name_guessing(database):
    settings = Settings()
    first_text = "A note says Linus likes tea."
    first_episode = _add_episode(database, first_text)
    store_extraction(database, settings, first_episode, {
        "extractor_name": "link-fixture",
        "extractor_version": "1",
        "entities": [{"ref": "linus", "entity_type": "person", "name": "Linus"}],
        "claims": [{
            "subject_ref": "linus",
            "predicate_id": "has_attribute",
            "object_value": "likes tea",
            "evidence": [{
                "start_char": 0,
                "end_char": len(first_text),
                "quote": first_text,
                "mode": "stated",
                "extraction_confidence": 0.9,
                "attributions": [{"entity_ref": "linus", "act": "said"}],
            }],
        }],
    })

    second_text = "A different note concerns a person called Alias."
    second_episode = _add_episode(database, second_text)
    store_extraction(database, settings, second_episode, {
        "extractor_name": "link-fixture",
        "extractor_version": "1",
        "entities": [{"ref": "alias", "entity_type": "person", "name": "Alias"}],
        "claims": [{
            "subject_ref": "alias",
            "predicate_id": "has_attribute",
            "object_value": "likes coffee",
            "evidence": [{
                "start_char": 0,
                "end_char": len(second_text),
                "quote": second_text,
                "mode": "stated",
                "extraction_confidence": 0.7,
                "attributions": [{"entity_ref": "alias", "act": "said"}],
            }],
        }],
    })

    first_claim = str(database.execute(
        "SELECT id FROM claims WHERE object_literal_json = ?", ('"likes tea"',)
    ).fetchone()["id"])
    second_claim = str(database.execute(
        "SELECT id FROM claims WHERE object_literal_json = ?", ('"likes coffee"',)
    ).fetchone()["id"])
    database.execute(
        """INSERT INTO claim_links (id, from_claim_id, to_claim_id, kind, basis, created_at)
           VALUES ('claim_link_test', ?, ?, 'derived_from', 'explicit synthetic test link', '2026-01-02T00:00:00Z')""",
        (first_claim, second_claim),
    )

    result = retrieve_text(database, settings, "Linus", max_hops=1)
    linked = next(claim for claim in result.claims if claim.claim_id == second_claim)
    assert linked.graph_hops == 1
    assert "explicit_claim_link" in linked.rank_sources
    assert linked.evidence[0].episode_id == second_episode


def test_entity_name_fts_index_is_kept_in_sync(database):
    text = "A short note mentions Linus."
    episode_id = _add_episode(database, text)
    store_extraction(database, Settings(), episode_id, {
        "extractor_name": "fts-fixture",
        "extractor_version": "1",
        "entities": [{"ref": "linus", "entity_type": "person", "name": "Linus"}],
        "claims": [],
    })
    result = retrieve_text(database, Settings(), "Linus")
    assert any(entity.name == "Linus" for entity in result.entities)
    assert check_database(database).ok


def test_rrf_accumulates_distinct_channels_and_keeps_best_rank_per_channel():
    scores: dict[str, float] = {}
    channels: dict[str, dict[str, float]] = {}
    hops: dict[str, int] = {}

    _add_candidate(scores, channels, hops, "entity-1", 0.10, "name_fts", 0)
    _add_candidate(scores, channels, hops, "entity-1", 0.20, "name_fts", 1)
    _add_candidate(scores, channels, hops, "entity-1", 0.30, "claim_endpoint", 2)
    _add_candidate(scores, channels, hops, "entity-1", 0.25, "claim_endpoint", 1)
    _add_candidate(scores, channels, hops, "entity-1", 0.40, "same_as", 2)

    assert scores["entity-1"] == pytest.approx(0.90)
    assert channels["entity-1"] == {
        "name_fts": 0.20,
        "claim_endpoint": 0.30,
        "same_as": 0.40,
    }
    assert hops["entity-1"] == 0
