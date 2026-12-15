from __future__ import annotations

import json
import sqlite3

import pytest

from memora.claims import store_extraction
from memora.config import Settings
from memora.ingest import fetch_episode, ingest_text
from memora.redaction import (
    RedactionError,
    RedactionPlanStale,
    execute_redaction,
    export_redaction_ledger,
    finalize_redaction_scrub,
    plan_redaction,
    replay_redaction_ledger,
    write_redaction_ledger,
)
from memora.retrieve import retrieve_text
from memora.startup import initialize
from memora.storage.db import connect
from memora.storage.integrity import check_database


def _episode(
    database: sqlite3.Connection,
    text: str,
    *,
    namespace: str = "default",
    source_ref: str | None = None,
    source_name: str = "Synthetic source",
    origin_ref: str | None = None,
) -> str:
    return ingest_text(
        database,
        Settings(namespace=namespace),
        text,
        source_kind="test",
        source_external_ref=source_ref,
        source_name=source_name,
        origin_external_ref=origin_ref,
    ).episode_id


def _person_payload(text: str, name: str = "Linus", identifier: str | None = None) -> dict:
    entity = {
        "ref": "person",
        "entity_type": "person",
        "name": name,
        "mentions": [{
            "start_char": text.index(name),
            "end_char": text.index(name) + len(name),
            "confidence": 0.95,
        }],
    }
    if identifier is not None:
        entity["identifier"] = {"scheme": "test.person", "value": identifier}
    return {
        "extractor_name": "redaction-fixture",
        "extractor_version": "1",
        "entities": [entity],
        "claims": [{
            "subject_ref": "person",
            "predicate_id": "has_attribute",
            "object_value": "likes cake",
            "evidence": [{
                "start_char": 0,
                "end_char": len(text),
                "quote": text,
                "mode": "stated",
                "extraction_confidence": 0.9,
                "attributions": [{"entity_ref": "person", "act": "said"}],
            }],
        }],
    }


def _plan_episode(database, episode_id: str):
    return plan_redaction(
        database, Settings(), "episode", episode_id, "subject_request", "test_operator"
    )


def test_plan_is_non_destructive_and_requires_matching_approval_hash(database):
    text = "Synthetic note mentioning Linus."
    episode_id = _episode(database, text)
    store_extraction(database, Settings(), episode_id, {
        "extractor_name": "redaction-fixture",
        "extractor_version": "1",
        "entities": [{"ref": "person", "entity_type": "person", "name": "Linus"}],
        "claims": [],
    })

    plan = _plan_episode(database, episode_id)
    assert plan.status == "planned"
    assert plan.total_items > 0
    assert fetch_episode(database, Settings(), episode_id).text == text
    assert database.execute("SELECT COUNT(*) FROM segments").fetchone()[0] > 0

    with pytest.raises(RedactionPlanStale, match="hash"):
        execute_redaction(database, Settings(), plan.redaction_id, "0" * 64, "test_approver")
    assert database.execute(
        "SELECT status FROM redactions WHERE id = ?", (plan.redaction_id,)
    ).fetchone()[0] == "planned"
    assert fetch_episode(database, Settings(), episode_id).text == text


def test_stale_plan_is_rejected_after_new_extraction_data_is_added(database):
    text = "Synthetic note mentioning Linus."
    episode_id = _episode(database, text)
    plan = _plan_episode(database, episode_id)

    store_extraction(database, Settings(), episode_id, {
        "extractor_name": "late-extractor",
        "extractor_version": "1",
        "entities": [{"ref": "person", "entity_type": "person", "name": "Linus"}],
        "claims": [],
    })
    with pytest.raises(RedactionPlanStale, match="data changed"):
        execute_redaction(database, Settings(), plan.redaction_id, plan.plan_sha256, "test_approver")
    assert fetch_episode(database, Settings(), episode_id).text == text
    assert database.execute("SELECT COUNT(*) FROM entities").fetchone()[0] == 1


def test_episode_redaction_scrubs_text_evidence_indexes_and_runs(database):
    text = "Synthetic note: Linus likes cake."
    episode_id = _episode(database, text)
    store_extraction(database, Settings(), episode_id, _person_payload(text))

    database.execute("PRAGMA secure_delete = OFF")
    plan = _plan_episode(database, episode_id)
    result = execute_redaction(database, Settings(), plan.redaction_id, plan.plan_sha256, "test_approver")
    assert database.execute("PRAGMA secure_delete").fetchone()[0] == 1

    episode_row = database.execute(
        "SELECT content, content_sha256, idempotency_key_sha256, redaction_id FROM episodes WHERE id = ?",
        (episode_id,),
    ).fetchone()
    assert tuple(episode_row) == (None, None, None, plan.redaction_id)
    for table in (
        "segments", "mentions", "entity_names", "entity_identifiers",
        "claim_evidence", "extraction_runs",
    ):
        assert database.execute(
            f"SELECT COUNT(*) FROM {table} WHERE episode_id = ?", (episode_id,)
        ).fetchone()[0] == 0
    assert database.execute("SELECT COUNT(*) FROM segments_fts").fetchone()[0] == 0
    assert database.execute("SELECT COUNT(*) FROM claims_fts").fetchone()[0] == 0
    assert fetch_episode(database, Settings(), episode_id) is None
    assert retrieve_text(database, Settings(), "Linus").episodes == ()
    assert result.status == "completed"
    assert result.scrub_pending is False
    assert result.scrubbed_at is not None
    assert check_database(database).ok


def test_shared_claim_and_entity_survive_other_evidence_and_clear_deleted_run_fk(database):
    text_one = "Linus likes cake, according to note one."
    text_two = "Linus likes cake, according to note two."
    episode_one = _episode(database, text_one)
    episode_two = _episode(database, text_two)
    first = store_extraction(database, Settings(), episode_one, _person_payload(text_one, identifier="linus-01"))
    store_extraction(database, Settings(), episode_two, _person_payload(text_two, identifier="linus-01"))

    claim_id = database.execute("SELECT id FROM claims").fetchone()[0]
    entity_id = database.execute("SELECT id FROM entities").fetchone()[0]
    plan = _plan_episode(database, episode_one)
    execute_redaction(database, Settings(), plan.redaction_id, plan.plan_sha256, "test_approver")

    assert fetch_episode(database, Settings(), episode_one) is None
    assert fetch_episode(database, Settings(), episode_two).text == text_two
    assert database.execute("SELECT COUNT(*) FROM claims WHERE id = ?", (claim_id,)).fetchone()[0] == 1
    assert database.execute("SELECT COUNT(*) FROM claim_evidence WHERE claim_id = ?", (claim_id,)).fetchone()[0] == 1
    assert database.execute("SELECT created_run_id FROM claims WHERE id = ?", (claim_id,)).fetchone()[0] is None
    assert database.execute("SELECT created_run_id FROM entities WHERE id = ?", (entity_id,)).fetchone()[0] is None
    assert database.execute("SELECT COUNT(*) FROM entity_names WHERE entity_id = ?", (entity_id,)).fetchone()[0] == 1
    assert database.execute("SELECT COUNT(*) FROM extraction_runs WHERE id = ?", (first.extraction_run_id,)).fetchone()[0] == 0
    assert check_database(database).ok


def test_source_redaction_scrubs_every_episode_and_keeps_source_tombstone(database):
    episode_one = _episode(database, "Source note one.", source_ref="shared-chat", source_name="Synthetic chat")
    episode_two = _episode(database, "Source note two.", source_ref="shared-chat", source_name="Synthetic chat")
    source_id = database.execute("SELECT source_id FROM episodes WHERE id = ?", (episode_one,)).fetchone()[0]

    plan = plan_redaction(database, Settings(), "source", source_id, "subject_request", "operator")
    assert plan.item_counts["episodes"] == 2
    execute_redaction(database, Settings(), plan.redaction_id, plan.plan_sha256, "approver")

    source = database.execute(
        "SELECT name, external_ref, metadata_json, reliability, redaction_id FROM sources WHERE id = ?",
        (source_id,),
    ).fetchone()
    assert tuple(source) == (None, None, "{}", "unknown", plan.redaction_id)
    assert fetch_episode(database, Settings(), episode_one) is None
    assert fetch_episode(database, Settings(), episode_two) is None
    assert check_database(database).ok


def test_origin_redaction_scrubs_episodes_and_origin_history(database):
    episode_one = _episode(database, "Origin note one.", origin_ref="shared-origin")
    episode_two = _episode(database, "Origin note two.", origin_ref="shared-origin")
    origin_id = database.execute("SELECT origin_id FROM episodes WHERE id = ?", (episode_one,)).fetchone()[0]
    other_episode = _episode(database, "Unrelated origin note.", origin_ref="other-origin")
    other_origin = database.execute("SELECT origin_id FROM episodes WHERE id = ?", (other_episode,)).fetchone()[0]
    database.execute(
        """INSERT INTO origin_links (id, origin_a, origin_b, kind, decided_by, created_at)
           VALUES ('origin-link-test', ?, ?, 'copied_from', 'test', '2026-01-01T00:00:00Z')""",
        (origin_id, other_origin),
    )

    plan = plan_redaction(database, Settings(), "origin", origin_id, "subject_request", "operator")
    execute_redaction(database, Settings(), plan.redaction_id, plan.plan_sha256, "approver")

    origin = database.execute(
        "SELECT external_ref, redaction_id FROM origins WHERE id = ?", (origin_id,)
    ).fetchone()
    assert tuple(origin) == (None, plan.redaction_id)
    assert database.execute("SELECT COUNT(*) FROM origin_decisions WHERE origin_id = ?", (origin_id,)).fetchone()[0] == 0
    assert database.execute(
        "SELECT COUNT(*) FROM origin_links WHERE origin_a = ? OR origin_b = ?", (origin_id, origin_id)
    ).fetchone()[0] == 0
    assert fetch_episode(database, Settings(), episode_one) is None
    assert fetch_episode(database, Settings(), episode_two) is None
    assert fetch_episode(database, Settings(), other_episode).text == "Unrelated origin note."
    assert check_database(database).ok


def test_entity_redaction_follows_same_as_but_not_different_from(database):
    texts = {
        "Linus": "Linus appears in synthetic note A.",
        "L.": "L. appears in synthetic note B.",
        "Other": "Other appears in synthetic note C.",
    }
    episode_ids = {name: _episode(database, text) for name, text in texts.items()}
    for name, episode_id in episode_ids.items():
        store_extraction(database, Settings(), episode_id, {
            "extractor_name": "entity-redaction",
            "extractor_version": "1",
            "entities": [{"ref": "person", "entity_type": "person", "name": name}],
            "claims": [],
        })
    ids = {
        row["name"]: row["entity_id"]
        for row in database.execute("SELECT name, entity_id FROM entity_names")
    }
    database.execute(
        """INSERT INTO entity_links (id, entity_a, entity_b, kind, decided_by, created_at)
           VALUES ('same-test', ?, ?, 'same_as', 'operator', '2026-01-01T00:00:00Z')""",
        (ids["Linus"], ids["L."]),
    )
    database.execute(
        """INSERT INTO entity_links (id, entity_a, entity_b, kind, decided_by, created_at)
           VALUES ('different-test', ?, ?, 'different_from', 'operator', '2026-01-01T00:00:00Z')""",
        (ids["Linus"], ids["Other"]),
    )

    plan = plan_redaction(database, Settings(), "entity", ids["Linus"], "subject_request", "operator")
    assert set(plan.target_ids) == {ids["Linus"], ids["L."]}
    execute_redaction(database, Settings(), plan.redaction_id, plan.plan_sha256, "approver")

    assert fetch_episode(database, Settings(), episode_ids["Linus"]) is None
    assert fetch_episode(database, Settings(), episode_ids["L."]) is None
    assert fetch_episode(database, Settings(), episode_ids["Other"]).text == texts["Other"]
    assert database.execute(
        "SELECT COUNT(*) FROM entities WHERE id IN (?, ?)", (ids["Linus"], ids["L."])
    ).fetchone()[0] == 0
    assert database.execute("SELECT COUNT(*) FROM entities WHERE id = ?", (ids["Other"],)).fetchone()[0] == 1
    assert database.execute("SELECT COUNT(*) FROM entity_links").fetchone()[0] == 0
    assert database.execute(
        "SELECT COUNT(*) FROM entity_names_fts WHERE entity_names_fts MATCH 'Linus'"
    ).fetchone()[0] == 0
    assert check_database(database).ok


def test_redaction_rolls_back_everything_if_an_execution_step_fails(database):
    episode_id = _episode(database, "A synthetic rollback note.")
    plan = _plan_episode(database, episode_id)
    database.execute(
        """CREATE TRIGGER fail_redaction_test BEFORE UPDATE ON episodes
           BEGIN SELECT RAISE(ABORT, 'forced failure'); END"""
    )
    with pytest.raises(sqlite3.IntegrityError, match="forced failure"):
        execute_redaction(database, Settings(), plan.redaction_id, plan.plan_sha256, "approver")

    assert fetch_episode(database, Settings(), episode_id).text == "A synthetic rollback note."
    assert database.execute(
        "SELECT status FROM redactions WHERE id = ?", (plan.redaction_id,)
    ).fetchone()[0] == "planned"
    assert database.execute("SELECT COUNT(*) FROM segments").fetchone()[0] == 1


def test_ledger_replay_is_idempotent_and_contains_no_memory_text(database, tmp_path):
    text = "A very private synthetic sentence about Linus."
    episode_id = _episode(database, text)
    backup_path = tmp_path / "backup.sqlite3"
    backup = sqlite3.connect(backup_path)
    database.backup(backup)
    backup.close()

    plan = _plan_episode(database, episode_id)
    execute_redaction(database, Settings(), plan.redaction_id, plan.plan_sha256, "approver")
    ledger = export_redaction_ledger(database, Settings())
    assert text not in ledger
    assert "Linus" not in ledger

    same_database = replay_redaction_ledger(database, Settings(), ledger, "original_operator")
    assert same_database.replayed == 0
    assert same_database.already_present == 1

    backup_connection = connect(backup_path, Settings(database_path=backup_path))
    replay = replay_redaction_ledger(
        backup_connection, Settings(database_path=backup_path), ledger, "backup_operator"
    )
    assert replay.replayed == 1
    assert replay.already_present == 0
    assert replay.scrub_pending == ()
    assert backup_connection.execute(
        "SELECT content FROM episodes WHERE id = ?", (episode_id,)
    ).fetchone()[0] is None

    second = replay_redaction_ledger(
        backup_connection, Settings(database_path=backup_path), ledger, "backup_operator"
    )
    assert second.replayed == 0
    assert second.already_present == 1
    assert second.scrub_pending == ()
    report = check_database(backup_connection)
    assert report.ok, report.problems
    backup_connection.close()


def test_corrupted_ledger_is_rejected_before_any_replay_changes(database, tmp_path):
    text = "Synthetic memory must not be exposed in the ledger."
    episode_id = _episode(database, text)
    backup_path = tmp_path / "backup-before-redaction.sqlite3"
    backup = sqlite3.connect(backup_path)
    database.backup(backup)
    backup.close()

    plan = _plan_episode(database, episode_id)
    execute_redaction(database, Settings(), plan.redaction_id, plan.plan_sha256, "approver")
    ledger_entry = json.loads(export_redaction_ledger(database, Settings()))
    ledger_entry["target_id"] = "modified-id"
    corrupted = json.dumps(ledger_entry)

    replay_connection = connect(backup_path, Settings(database_path=backup_path))
    with pytest.raises(RedactionError, match="hash"):
        replay_redaction_ledger(replay_connection, Settings(database_path=backup_path), corrupted, "operator")
    assert fetch_episode(replay_connection, Settings(database_path=backup_path), episode_id).text == text
    replay_connection.close()



def test_requester_cannot_approve_their_own_redaction(database):
    episode_id = _episode(database, "A synthetic two-person approval test.")
    plan = plan_redaction(
        database, Settings(), "episode", episode_id, "subject_request", "same_operator"
    )
    with pytest.raises(RedactionError, match="different operator"):
        execute_redaction(
            database, Settings(), plan.redaction_id, plan.plan_sha256, "same_operator"
        )
    assert fetch_episode(database, Settings(), episode_id).text == "A synthetic two-person approval test."
    assert database.execute(
        "SELECT status FROM redactions WHERE id = ?", (plan.redaction_id,)
    ).fetchone()[0] == "planned"


def test_orphan_source_and_origin_can_be_redacted_without_episodes(database):
    database.execute(
        """INSERT INTO sources
           (id, namespace, kind, external_ref, name, reliability, metadata_json, created_at)
           VALUES ('src_orphan', 'default', 'test', 'orphan-source', 'Synthetic orphan source',
                   'high', '{}', '2026-01-01T00:00:00Z')"""
    )
    database.execute(
        """INSERT INTO origins (id, namespace, external_ref, created_at)
           VALUES ('ori_orphan', 'default', 'orphan-origin', '2026-01-01T00:00:00Z')"""
    )
    database.execute(
        """INSERT INTO origin_decisions
           (id, origin_id, independence, decided_by, basis, created_at)
           VALUES ('ode_orphan', 'ori_orphan', 'unconfirmed', 'test',
                   'caller_assertion', '2026-01-01T00:00:00Z')"""
    )

    source_plan = plan_redaction(
        database, Settings(), "source", "src_orphan", "subject_request", "requester"
    )
    assert source_plan.item_counts == {"sources": 1}
    execute_redaction(
        database, Settings(), source_plan.redaction_id, source_plan.plan_sha256, "approver"
    )

    origin_plan = plan_redaction(
        database, Settings(), "origin", "ori_orphan", "subject_request", "requester"
    )
    assert origin_plan.item_counts == {"origin_decisions": 1, "origins": 1}
    execute_redaction(
        database, Settings(), origin_plan.redaction_id, origin_plan.plan_sha256, "approver"
    )

    assert database.execute(
        "SELECT redaction_id FROM sources WHERE id = 'src_orphan'"
    ).fetchone()[0] == source_plan.redaction_id
    assert database.execute(
        "SELECT redaction_id FROM origins WHERE id = 'ori_orphan'"
    ).fetchone()[0] == origin_plan.redaction_id
    assert check_database(database).ok


def test_entity_redaction_scrubs_all_evidence_episodes_for_claim(database):
    first_text = "Linus likes cake, note one."
    second_text = "Linus likes cake, note two."
    first_episode = _episode(database, first_text)
    second_episode = _episode(database, second_text)
    store_extraction(
        database, Settings(), first_episode, _person_payload(first_text, identifier="linus-shared")
    )
    store_extraction(
        database, Settings(), second_episode, _person_payload(second_text, identifier="linus-shared")
    )
    assert database.execute("SELECT COUNT(*) FROM claim_evidence").fetchone()[0] == 2
    entity_id = database.execute("SELECT id FROM entities").fetchone()[0]

    plan = plan_redaction(
        database, Settings(), "entity", entity_id, "subject_request", "requester"
    )
    assert plan.item_counts["episodes"] == 2
    execute_redaction(
        database, Settings(), plan.redaction_id, plan.plan_sha256, "approver"
    )

    assert fetch_episode(database, Settings(), first_episode) is None
    assert fetch_episode(database, Settings(), second_episode) is None
    assert database.execute("SELECT COUNT(*) FROM claims").fetchone()[0] == 0
    assert database.execute("SELECT COUNT(*) FROM claim_evidence").fetchone()[0] == 0
    assert database.execute("SELECT COUNT(*) FROM entities").fetchone()[0] == 0
    assert check_database(database).ok



def test_ledger_replay_rolls_back_earlier_entries_when_a_later_entry_conflicts(database, tmp_path):
    first_text = "First synthetic memory that must survive failed replay."
    second_text = "Second synthetic memory with a conflicting replay ID."
    first_episode = _episode(database, first_text)
    second_episode = _episode(database, second_text)

    backup_path = tmp_path / "backup-before-two-entry-redactions.sqlite3"
    backup = sqlite3.connect(backup_path)
    database.backup(backup)
    backup.close()

    first_plan = plan_redaction(
        database, Settings(), "episode", first_episode, "subject_request", "requester"
    )
    execute_redaction(database, Settings(), first_plan.redaction_id, first_plan.plan_sha256, "approver")
    second_plan = plan_redaction(
        database, Settings(), "episode", second_episode, "subject_request", "requester"
    )
    execute_redaction(database, Settings(), second_plan.redaction_id, second_plan.plan_sha256, "approver")
    ledger = export_redaction_ledger(database, Settings())
    entries = [json.loads(line) for line in ledger.splitlines()]
    assert len(entries) == 2

    replay_settings = Settings(database_path=backup_path)
    replay_connection = connect(backup_path, replay_settings)
    conflict_id = entries[1]["redaction_id"]
    replay_connection.execute(
        """INSERT INTO redactions
           (id, namespace, target_kind, target_id, reason_code, requested_by,
            plan_sha256, status, created_at, target_ids_json)
           VALUES (?, 'default', 'episode', 'ep_conflict', 'subject_request',
                   'other-requester', ?, 'planned', '2026-01-01T00:00:00Z', '["ep_conflict"]')""",
        (conflict_id, "0" * 64),
    )

    with pytest.raises(RedactionError, match="conflicts with an existing record"):
        replay_redaction_ledger(replay_connection, replay_settings, ledger, "backup-operator")

    assert fetch_episode(replay_connection, replay_settings, first_episode).text == first_text
    assert fetch_episode(replay_connection, replay_settings, second_episode).text == second_text
    assert replay_connection.execute(
        "SELECT COUNT(*) FROM redactions WHERE id <> ?", (conflict_id,)
    ).fetchone()[0] == 0
    assert replay_connection.execute(
        "SELECT status FROM redactions WHERE id = ?", (conflict_id,)
    ).fetchone()[0] == "planned"
    assert check_database(replay_connection).ok
    replay_connection.close()



def test_write_redaction_ledger_refuses_to_overwrite_existing_file(database, tmp_path):
    output_path = tmp_path / "redactions.jsonl"
    original = "preserve existing ledger exactly"
    output_path.write_text(original, encoding="utf-8")

    with pytest.raises(RedactionError, match="already exists"):
        write_redaction_ledger(database, Settings(), output_path)

    assert output_path.read_text(encoding="utf-8") == original


def test_write_redaction_ledger_publishes_new_file(database, tmp_path):
    episode_id = _episode(database, "Synthetic ledger publication test.")
    plan = _plan_episode(database, episode_id)
    execute_redaction(database, Settings(), plan.redaction_id, plan.plan_sha256, "approver")
    output_path = tmp_path / "nested" / "redactions.jsonl"

    count = write_redaction_ledger(database, Settings(), output_path)

    assert count == 1
    assert output_path.read_text(encoding="utf-8") == export_redaction_ledger(database, Settings())
    assert not list(output_path.parent.glob("*.tmp"))


def test_redaction_waits_for_wal_reader_before_marking_scrubbed(tmp_path):
    database_path = tmp_path / "redaction-wal.sqlite3"
    settings = Settings(database_path=database_path)
    initialize(database_path, settings)
    writer = connect(database_path, settings)
    reader = connect(database_path, settings)
    try:
        text = "Sensitive synthetic WAL fixture."
        episode_id = ingest_text(writer, settings, text).episode_id

        reader.execute("BEGIN")
        assert reader.execute(
            "SELECT content FROM episodes WHERE id = ?", (episode_id,)
        ).fetchone()["content"] == text

        plan = plan_redaction(
            writer, settings, "episode", episode_id, "subject_request", "requester"
        )
        execution = execute_redaction(
            writer, settings, plan.redaction_id, plan.plan_sha256, "approver"
        )

        assert execution.status == "completed"
        assert execution.scrub_pending is True
        assert execution.scrubbed_at is None
        assert writer.execute(
            "SELECT scrubbed_at FROM redactions WHERE id = ?", (plan.redaction_id,)
        ).fetchone()["scrubbed_at"] is None
        with pytest.raises(RedactionError, match="WAL scrub is pending"):
            export_redaction_ledger(writer, settings)

        reader.close()
        scrubbed_at = finalize_redaction_scrub(writer, settings, plan.redaction_id)
        assert scrubbed_at is not None
        assert writer.execute(
            "SELECT scrubbed_at FROM redactions WHERE id = ?", (plan.redaction_id,)
        ).fetchone()["scrubbed_at"] == scrubbed_at
        assert export_redaction_ledger(writer, settings)
    finally:
        reader.close()
        writer.close()
