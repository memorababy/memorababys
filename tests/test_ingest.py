from __future__ import annotations

from datetime import datetime

import pytest
from hypothesis import given
from hypothesis import strategies as st

from memora.config import Settings
from memora.ingest import IngestConflict, fetch_episode, ingest_text, split_text


def test_split_text_preserves_every_character_and_offsets():
    text = ("A short sentence. " * 20) + "End."
    segments = split_text(text, max_chars=32)
    assert "".join(segment.text for segment in segments) == text
    assert segments[0].start_char == 0
    assert segments[-1].end_char == len(text)
    for previous, current in zip(segments, segments[1:], strict=False):
        assert previous.end_char == current.start_char
    for segment in segments:
        assert text[segment.start_char:segment.end_char] == segment.text


def test_split_text_rejects_invalid_chunk_size():
    with pytest.raises(ValueError, match="max_chars"):
        split_text("text", 0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"source_kind": None}, "source_kind"),
        ({"source_reliability": []}, "source_reliability"),
        ({"caller_id": None}, "caller_id"),
        ({"source_external_ref": 7}, "source_external_ref"),
        ({"source_name": ""}, "source_name"),
        ({"origin_external_ref": ""}, "origin_external_ref"),
        ({"idempotency_key": 7}, "idempotency_key"),
        ({"metadata": []}, "metadata must be a JSON object"),
        ({"metadata": {1: "not-a-string-key"}}, "metadata must be a JSON object"),
        ({"max_segment_chars": True}, "max_segment_chars"),
    ],
)
def test_ingest_rejects_malformed_direct_argument_types(database, kwargs, message):
    with pytest.raises(ValueError, match=message):
        ingest_text(database, Settings(), "Synthetic argument validation test.", **kwargs)


def test_split_text_rejects_boolean_chunk_size():
    with pytest.raises(ValueError, match="positive integer"):
        split_text("text", max_chars=True)


def test_ingest_stores_episode_segments_fts_and_queued_run(database):
    settings = Settings()
    text = "Synthetic memory about Linus. " * 80
    result = ingest_text(
        database,
        settings,
        text,
        source_kind="chat",
        source_name="Synthetic chat",
        idempotency_key="request-1",
        language="en",
    )
    assert result.created is True
    assert result.segment_count > 1

    episode = fetch_episode(database, settings, result.episode_id)
    assert episode is not None
    assert episode.text == text
    assert "".join(segment.text for segment in episode.segments) == text

    run = database.execute(
        "SELECT status, extractor_name FROM extraction_runs WHERE id = ?",
        (result.extraction_run_id,),
    ).fetchone()
    assert tuple(run) == ("queued", "pending")
    assert database.execute(
        "SELECT COUNT(*) FROM segments_fts WHERE segments_fts MATCH 'Linus'"
    ).fetchone()[0] > 0


def test_idempotent_replay_returns_original_ids_without_duplicate_rows(database):
    settings = Settings()
    kwargs = {
        "source_kind": "chat",
        "source_name": "Synthetic chat",
        "source_external_ref": "chat-1",
        "origin_external_ref": "origin-1",
        "caller_id": "test-caller",
        "idempotency_key": "request-2",
        "metadata": {"topic": "demo"},
    }
    first = ingest_text(database, settings, "Synthetic note.", **kwargs)
    second = ingest_text(database, settings, "Synthetic note.", **kwargs)

    assert first.created is True
    assert second.created is False
    assert second.episode_id == first.episode_id
    assert second.extraction_run_id == first.extraction_run_id
    assert database.execute("SELECT COUNT(*) FROM episodes").fetchone()[0] == 1
    assert database.execute("SELECT COUNT(*) FROM segments").fetchone()[0] == 1


def test_idempotency_key_cannot_be_reused_for_different_payload(database):
    settings = Settings()
    ingest_text(database, settings, "First synthetic note.", idempotency_key="same-key")
    with pytest.raises(IngestConflict, match="different payload"):
        ingest_text(database, settings, "Different synthetic note.", idempotency_key="same-key")
    assert database.execute("SELECT COUNT(*) FROM episodes").fetchone()[0] == 1


def test_source_and_origin_are_reused_only_by_explicit_references(database):
    settings = Settings()
    ingest_text(
        database, settings, "First episode.", source_kind="chat",
        source_external_ref="source-1", source_name="Synthetic chat",
        origin_external_ref="origin-1",
    )
    ingest_text(
        database, settings, "Second episode.", source_kind="chat",
        source_external_ref="source-1", source_name="Synthetic chat",
        origin_external_ref="origin-1",
    )
    assert database.execute("SELECT COUNT(*) FROM sources").fetchone()[0] == 1
    assert database.execute("SELECT COUNT(*) FROM origins").fetchone()[0] == 1
    assert database.execute("SELECT COUNT(*) FROM origin_decisions").fetchone()[0] == 1


def test_ingest_rejects_unpaired_surrogates_before_utf8_operations(database):
    with pytest.raises(ValueError, match="text must contain valid Unicode text"):
        ingest_text(database, Settings(), "\ud800")
    with pytest.raises(ValueError, match="metadata must contain valid UTF-8"):
        ingest_text(database, Settings(), "Synthetic metadata test.", metadata={"value": "\ud800"})
    with pytest.raises(ValueError, match="source_name must contain valid Unicode text"):
        ingest_text(database, Settings(), "Synthetic source test.", source_name="\ud800")
    with pytest.raises(ValueError, match="idempotency_key must contain valid Unicode text"):
        ingest_text(database, Settings(), "Synthetic key test.", idempotency_key="\ud800")


def test_ingest_rejects_oversized_or_invalid_text(database):
    settings = Settings(max_text_chars=8)
    with pytest.raises(ValueError, match="character limit"):
        ingest_text(database, settings, "This is too long.")
    with pytest.raises(ValueError, match="NUL"):
        ingest_text(database, settings, "bad\x00text")


def test_occurred_at_must_be_timezone_aware(database):
    with pytest.raises(ValueError, match="timezone"):
        ingest_text(
            database, Settings(), "Synthetic note.",
            occurred_at=datetime(2026, 12, 14, 12, 0),
        )


def test_namespaces_isolate_identical_idempotency_keys(database):
    ingest_text(database, Settings(namespace="one"), "Synthetic note.", idempotency_key="same")
    ingest_text(database, Settings(namespace="two"), "Synthetic note.", idempotency_key="same")
    assert database.execute("SELECT COUNT(*) FROM episodes").fetchone()[0] == 2


def test_fetch_episode_does_not_cross_namespaces(database):
    result = ingest_text(database, Settings(namespace="private-a"), "Synthetic note.")
    assert fetch_episode(database, Settings(namespace="private-b"), result.episode_id) is None



@given(text=st.text(max_size=4_000), max_chars=st.integers(min_value=1, max_value=300))
def test_split_text_property_preserves_unicode_and_all_offsets(text, max_chars):
    segments = split_text(text, max_chars=max_chars)
    assert "".join(segment.text for segment in segments) == text
    assert all(len(segment.text) <= max_chars for segment in segments)
    assert all(text[segment.start_char:segment.end_char] == segment.text for segment in segments)
    assert all(
        previous.end_char == current.start_char
        for previous, current in zip(segments, segments[1:], strict=False)
    )
    if text:
        assert segments[0].start_char == 0
        assert segments[-1].end_char == len(text)



def test_metadata_is_bounded_and_rejects_non_finite_json(database):
    with pytest.raises(ValueError, match="64 KiB"):
        ingest_text(database, Settings(), "Synthetic metadata test.", metadata={"payload": "x" * (64 * 1024)})
    with pytest.raises(ValueError, match="JSON-compatible"):
        ingest_text(database, Settings(), "Synthetic non-finite metadata test.", metadata={"number": float("nan")})
