from __future__ import annotations

import os
import sqlite3
import stat
from datetime import UTC, datetime
from pathlib import Path

import pytest
from conftest import insert_minimal_episode

from memora.clock import FixedClock, utc_timestamp
from memora.config import Settings
from memora.ids import new_id
from memora.ingest import ingest_text
from memora.claims import store_extraction
from memora.startup import initialize
from memora.storage.db import DatabaseCapabilityError, check_sqlite_capabilities, connect
from memora.storage.integrity import check_database


def test_startup_applies_all_migrations_and_is_repeatable(tmp_path):
    db_path = tmp_path / "memora.sqlite3"
    first = initialize(db_path)
    second = initialize(db_path)
    assert first.applied_migrations == (
        "0001_initial.sql",
        "0002_seed_predicates.sql",
        "0003_extraction_payload_hash.sql",
        "0004_entity_name_search.sql",
        "0005_redaction_execution.sql",
    )
    assert second.applied_migrations == ()
    assert first.integrity.ok and second.integrity.ok


def test_integrity_detects_segment_fts_content_mismatch(database):
    episode = ingest_text(database, Settings(), "A synthetic segment for integrity checks.")
    segment_id = str(database.execute(
        "SELECT id FROM segments WHERE episode_id = ?", (episode.episode_id,)
    ).fetchone()[0])
    database.execute("UPDATE segments_fts SET text = 'tampered' WHERE segment_id = ?", (segment_id,))

    report = check_database(database)

    assert "segment_fts_content_mismatch" in report.problems


def test_integrity_detects_duplicate_segment_fts_rows(database):
    episode = ingest_text(database, Settings(), "A synthetic segment for duplicate index checks.")
    row = database.execute(
        "SELECT text, segment_id, namespace FROM segments_fts WHERE segment_id = "
        "(SELECT id FROM segments WHERE episode_id = ?)",
        (episode.episode_id,),
    ).fetchone()
    database.execute(
        "INSERT INTO segments_fts (text, segment_id, namespace) VALUES (?, ?, ?)",
        (row["text"], row["segment_id"], row["namespace"]),
    )

    report = check_database(database)

    assert "duplicate_segment_fts_row" in report.problems


def test_integrity_detects_entity_name_fts_content_mismatch(database):
    episode = ingest_text(database, Settings(), "A synthetic entity name for integrity checks.")
    store_extraction(database, Settings(), episode.episode_id, {
        "extractor_name": "integrity-test",
        "extractor_version": "1",
        "entities": [{"ref": "person", "entity_type": "person", "name": "Ada"}],
        "claims": [],
    })
    rowid = int(database.execute("SELECT rowid FROM entity_names LIMIT 1").fetchone()[0])
    database.execute("UPDATE entity_names_fts SET name = 'Tampered' WHERE rowid = ?", (rowid,))

    report = check_database(database)

    assert "entity_name_fts_content_mismatch" in report.problems


def test_integrity_detects_claim_fts_namespace_mismatch(database):
    text = "Ada said, \"I like pears.\""
    episode = ingest_text(database, Settings(), text)
    store_extraction(database, Settings(), episode.episode_id, {
        "extractor_name": "integrity-test",
        "extractor_version": "1",
        "entities": [{"ref": "ada", "entity_type": "person", "name": "Ada"}],
        "claims": [{
            "subject_ref": "ada",
            "predicate_id": "has_attribute",
            "object_value": "likes pears",
            "evidence": [{
                "start_char": text.index("I like pears."),
                "end_char": text.index("I like pears.") + len("I like pears."),
                "quote": "I like pears.",
                "mode": "stated",
                "extraction_confidence": 0.9,
                "attributions": [{"entity_ref": "ada", "act": "said"}],
            }],
        }],
    })
    claim_id = str(database.execute("SELECT id FROM claims LIMIT 1").fetchone()[0])
    database.execute("UPDATE claims_fts SET namespace = 'other' WHERE claim_id = ?", (claim_id,))

    report = check_database(database)

    assert "claim_fts_namespace_mismatch" in report.problems


def test_sqlite_has_required_capabilities():
    check_sqlite_capabilities()


def test_migrations_create_expected_tables_and_predicates(database):
    tables = {
        row[0]
        for row in database.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
        )
    }
    required = {
        "sources", "origins", "origin_decisions", "current_origin_independence",
        "episodes", "segments", "entities", "entity_names", "entity_identifiers",
        "claims", "claim_evidence", "evidence_attributions", "claim_links",
        "redactions", "redaction_items", "approved_removals", "schema_migrations", "entity_names_fts",
    }
    assert required <= tables
    predicates = {row[0] for row in database.execute("SELECT id FROM predicates")}
    assert predicates == {
        "lives_in", "works_for", "located_in", "member_of",
        "participated_in", "related_to", "has_attribute",
    }
    assert database.execute("SELECT COUNT(*) FROM segments_fts").fetchone()[0] == 0


@pytest.mark.parametrize(
    "field",
    ["busy_timeout_ms", "sqlite_cache_kib", "max_in_flight", "max_text_chars"],
)
def test_settings_reject_boolean_integer_values(field):
    with pytest.raises(ValueError, match=f"{field} must be an integer"):
        Settings(**{field: True}).validate()


def test_settings_reject_boolean_backup_retention_days():
    with pytest.raises(ValueError, match="between 1 and 36500"):
        Settings(backup_retention_days=True).validate()


def test_settings_reject_non_string_namespace():
    with pytest.raises(ValueError, match="namespace must be a non-blank string"):
        Settings(namespace=None).validate()


def test_settings_reject_non_string_credential_ids_and_tokens():
    with pytest.raises(ValueError, match="API client IDs"):
        Settings(api_access_tokens=((None, "a" * 40),)).validate()
    with pytest.raises(ValueError, match="redaction operator IDs"):
        Settings(redaction_operator_tokens=((None, "a" * 40), ("operator-b", "b" * 40))).validate()
    with pytest.raises(ValueError, match="redaction operator tokens"):
        Settings(redaction_operator_tokens=(("operator-a", None), ("operator-b", "b" * 40))).validate()


def test_settings_reject_invalid_concurrency():
    with pytest.raises(ValueError, match="max_in_flight"):
        Settings(max_in_flight=5).validate()



def test_settings_require_two_unique_long_redaction_credentials():
    with pytest.raises(ValueError, match="at least two"):
        Settings(redaction_operator_tokens=(("operator-a", "a" * 40),)).validate()
    with pytest.raises(ValueError, match="at least 32"):
        Settings(redaction_operator_tokens=(("operator-a", "short"), ("operator-b", "b" * 40))).validate()
    with pytest.raises(ValueError, match="unique"):
        Settings(
            redaction_operator_tokens=(("operator-a", "a" * 40), ("operator-b", "a" * 40))
        ).validate()

    Settings(
        redaction_operator_tokens=(("operator-a", "a" * 40), ("operator-b", "b" * 40))
    ).validate()


def test_settings_load_redaction_credentials_from_environment(monkeypatch):
    monkeypatch.setenv("MEMORA_API_ACCESS_TOKENS", "{}")
    monkeypatch.setenv(
        "MEMORA_REDACTION_OPERATOR_TOKENS",
        '{"operator-a":"' + "a" * 40 + '","operator-b":"' + "b" * 40 + '"}',
    )
    settings = Settings.from_env()
    assert settings.redaction_operator_tokens == (
        ("operator-a", "a" * 40),
        ("operator-b", "b" * 40),
    )


def test_sortable_ids_have_prefix_and_timestamp_order():
    earlier = new_id("ep", timestamp_ms=1_700_000_000_000)
    later = new_id("ep", timestamp_ms=1_700_000_000_001)
    assert earlier.startswith("ep_")
    assert len(earlier.split("_", 1)[1]) == 26
    assert earlier < later
    with pytest.raises(ValueError):
        new_id("bad/prefix")


def test_clock_returns_utc_iso_timestamp():
    fixed = FixedClock(datetime(2026, 12, 14, 12, 30, tzinfo=UTC))
    assert utc_timestamp(fixed) == "2026-12-14T12:30:00.000000Z"


def test_real_data_is_rejected_by_sqlite_trigger(database):
    insert_minimal_episode(database)
    with pytest.raises(sqlite3.IntegrityError, match="synthetic data only"):
        database.execute(
            """INSERT INTO episodes
               (id, namespace, source_id, origin_id, content, content_sha256,
                data_class, ingested_at)
               VALUES ('ep_real', 'default', 'src_test', 'ori_test', 'real content',
                       'hash', 'real', '2026-01-01T00:00:00Z')"""
        )


def test_episode_is_immutable_and_replace_is_blocked(database):
    insert_minimal_episode(database)
    with pytest.raises(sqlite3.IntegrityError, match="episodes are immutable"):
        database.execute("UPDATE episodes SET content = 'changed' WHERE id = 'ep_test'")
    with pytest.raises(sqlite3.IntegrityError, match="episodes cannot be deleted"):
        database.execute(
            """INSERT OR REPLACE INTO episodes
               (id, namespace, source_id, origin_id, content, content_sha256,
                data_class, ingested_at)
               VALUES ('ep_test', 'default', 'src_test', 'ori_test', 'replacement',
                       'hash', 'synthetic', '2026-01-01T00:00:00Z')"""
        )
    assert database.execute("SELECT content FROM episodes WHERE id='ep_test'").fetchone()[0] == "Synthetic example episode."


def test_redacted_rows_cannot_be_inserted_as_tombstones(database):
    with pytest.raises(sqlite3.IntegrityError, match="a source must start unredacted"):
        database.execute(
            """INSERT INTO sources
               (id, namespace, kind, name, reliability, metadata_json, created_at, redaction_id)
               VALUES ('src_bad', 'default', 'test', NULL, 'unknown', '{}',
                       '2026-01-01T00:00:00Z', 'red_missing')"""
        )


def test_source_cannot_be_changed_or_deleted_without_redaction(database):
    insert_minimal_episode(database)
    with pytest.raises(sqlite3.IntegrityError, match="sources are immutable"):
        database.execute("UPDATE sources SET name='changed' WHERE id='src_test'")
    with pytest.raises(sqlite3.IntegrityError, match="sources cannot be deleted"):
        database.execute("DELETE FROM sources WHERE id='src_test'")
    with pytest.raises(sqlite3.IntegrityError, match="sources cannot be deleted"):
        database.execute(
            """INSERT OR REPLACE INTO sources
               (id, namespace, kind, external_ref, name, reliability, metadata_json, created_at)
               VALUES ('src_test', 'default', 'test', 'changed', 'replacement', 'unknown', '{}',
                       '2026-01-01T00:00:00Z')"""
        )


def test_source_sensitive_fields_can_only_be_cleared_under_approved_redaction(database):
    insert_minimal_episode(database)
    database.execute(
        """INSERT INTO redactions
           (id, namespace, target_kind, target_id, reason_code, requested_by,
            plan_sha256, status, created_at)
           VALUES ('red_src', 'default', 'source', 'src_test', 'subject_request',
                   'operator-1', 'plan-hash', 'planned', '2026-01-02T00:00:00Z')"""
    )
    database.execute(
        "INSERT INTO redaction_items(redaction_id, table_name, row_id) VALUES ('red_src', 'sources', 'src_test')"
    )
    database.execute(
        """UPDATE redactions
           SET status='executing', approved_by='test-approver', approved_at='2026-01-02T00:00:30Z'
           WHERE id='red_src'"""
    )
    database.execute(
        """UPDATE sources SET name=NULL, external_ref=NULL, metadata_json='{}',
           reliability='unknown', redaction_id='red_src' WHERE id='src_test'"""
    )
    database.execute(
        "UPDATE redactions SET status='completed', completed_at='2026-01-02T00:01:00Z' WHERE id='red_src'"
    )
    row = database.execute(
        "SELECT name, external_ref, metadata_json, reliability, redaction_id FROM sources WHERE id='src_test'"
    ).fetchone()
    assert tuple(row) == (None, None, "{}", "unknown", "red_src")
    assert check_database(database).ok


def test_origin_independence_is_append_only_and_latest_decision_wins(database):
    insert_minimal_episode(database)
    database.execute(
        """INSERT INTO origin_decisions
           (id, origin_id, independence, decided_by, basis, created_at)
           VALUES ('ode_confirm', 'ori_test', 'confirmed', 'operator-2',
                   'caller_assertion', '2026-01-03T00:00:00Z')"""
    )
    current = database.execute(
        "SELECT independence, decided_by FROM current_origin_independence WHERE origin_id='ori_test'"
    ).fetchone()
    assert tuple(current) == ("confirmed", "operator-2")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        database.execute("UPDATE origin_decisions SET independence='unconfirmed' WHERE id='ode_confirm'")
    with pytest.raises(sqlite3.IntegrityError, match="approved redaction"):
        database.execute("DELETE FROM origin_decisions WHERE id='ode_confirm'")


def test_origin_decision_cannot_be_added_after_origin_redaction(database):
    insert_minimal_episode(database)
    database.execute(
        """INSERT INTO redactions
           (id, namespace, target_kind, target_id, reason_code, requested_by,
            plan_sha256, status, created_at)
           VALUES ('red_ori', 'default', 'origin', 'ori_test', 'subject_request',
                   'operator-1', 'plan-hash', 'planned', '2026-01-02T00:00:00Z')"""
    )
    database.execute(
        "INSERT INTO redaction_items(redaction_id, table_name, row_id) VALUES ('red_ori', 'origins', 'ori_test')"
    )
    database.execute(
        """UPDATE redactions
           SET status='executing', approved_by='test-approver', approved_at='2026-01-02T00:00:30Z'
           WHERE id='red_ori'"""
    )
    database.execute("UPDATE origins SET external_ref=NULL, redaction_id='red_ori' WHERE id='ori_test'")
    with pytest.raises(sqlite3.IntegrityError, match="redacted origin"):
        database.execute(
            """INSERT INTO origin_decisions
               (id, origin_id, independence, decided_by, basis, created_at)
               VALUES ('ode_after', 'ori_test', 'confirmed', 'operator',
                       'caller_assertion', '2026-01-03T00:00:00Z')"""
        )


def test_database_integrity_report_is_clean(database):
    insert_minimal_episode(database)
    assert check_database(database).ok


def test_integrity_detects_cross_namespace_reference(database):
    insert_minimal_episode(database)
    # Source fields are protected; insert a second source then point to it via a
    # deliberately disabled-trigger connection to simulate file-level corruption.
    database.execute("PRAGMA recursive_triggers = OFF")
    database.execute("DROP TRIGGER sources_no_update")
    database.execute("UPDATE sources SET namespace='other' WHERE id='src_test'")
    assert "namespace_mismatch_episode_source" in check_database(database).problems




def test_redaction_sqlite_trigger_rejects_self_approval(database):
    database.execute(
        """INSERT INTO redactions
           (id, namespace, target_kind, target_id, reason_code, requested_by,
            plan_sha256, status, created_at)
           VALUES ('red_self_approval', 'default', 'episode', 'ep_missing',
                   'subject_request', 'same_operator', 'plan-hash', 'planned',
                   '2026-01-01T00:00:00Z')"""
    )
    with pytest.raises(sqlite3.IntegrityError):
        database.execute(
            """UPDATE redactions
               SET status='executing', approved_by='same_operator',
                   approved_at='2026-01-01T00:00:30Z'
               WHERE id='red_self_approval'"""
        )
    assert database.execute(
        "SELECT status FROM redactions WHERE id='red_self_approval'"
    ).fetchone()[0] == "planned"



def test_database_path_expands_home_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    path = Path("~/memora-home/db.sqlite3")
    connection = connect(path, Settings())
    connection.execute("SELECT 1")
    connection.close()
    assert (tmp_path / "memora-home" / "db.sqlite3").exists()


def test_settings_enforce_memory_and_text_caps():
    with pytest.raises(ValueError, match="sqlite_cache_kib"):
        Settings(sqlite_cache_kib=256 * 1024 + 1).validate()
    with pytest.raises(ValueError, match="max_text_chars"):
        Settings(max_text_chars=100_001).validate()


def test_api_access_tokens_require_unique_long_secrets():
    with pytest.raises(ValueError, match="URL-safe"):
        Settings(api_access_tokens=(("client-a", "short"),)).validate()
    with pytest.raises(ValueError, match="unique"):
        Settings(api_access_tokens=(("client-a", "a" * 40), ("client-b", "a" * 40))).validate()
    Settings(api_access_tokens=(("client-a", "a" * 40), ("client-b", "b" * 40))).validate()


def test_settings_load_api_access_tokens_from_environment(monkeypatch):
    monkeypatch.setenv(
        "MEMORA_API_ACCESS_TOKENS",
        '{"client-a":"' + "a" * 40 + '","client-b":"' + "b" * 40 + '"}',
    )
    settings = Settings.from_env()
    assert settings.api_access_tokens == (("client-a", "a" * 40), ("client-b", "b" * 40))


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits are not enforced by Windows chmod")
def test_database_and_sidecars_use_private_permissions(tmp_path):
    database_path = tmp_path / "private" / "nested" / "memora.sqlite3"
    connection = connect(database_path, Settings())
    connection.execute("CREATE TABLE permission_probe (value TEXT)")
    assert stat.S_IMODE(database_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(database_path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(database_path.parent.parent.stat().st_mode) == 0o700
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = Path(f"{database_path}{suffix}")
        if sidecar.exists():
            assert stat.S_IMODE(sidecar.stat().st_mode) == 0o600
    connection.close()


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits are not enforced by Windows chmod")
def test_existing_database_permissions_are_restricted(tmp_path):
    database_path = tmp_path / "existing.sqlite3"
    initial = sqlite3.connect(database_path)
    initial.execute("CREATE TABLE permission_probe (value TEXT)")
    initial.close()
    database_path.chmod(0o644)

    connection = connect(database_path, Settings())
    assert stat.S_IMODE(database_path.stat().st_mode) == 0o600
    connection.close()


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlink semantics differ on Windows")
def test_database_symlink_is_rejected(tmp_path):
    target = tmp_path / "real.sqlite3"
    sqlite3.connect(target).close()
    alias = tmp_path / "alias.sqlite3"
    alias.symlink_to(target)

    with pytest.raises(DatabaseCapabilityError, match="must not be symlinks"):
        connect(alias, Settings())


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlink semantics differ on Windows")
@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal"])
def test_sqlite_sidecar_symlink_is_rejected(tmp_path, suffix):
    database_path = tmp_path / "memora.sqlite3"
    sqlite3.connect(database_path).close()
    sidecar_target = tmp_path / "sidecar-target"
    sidecar_target.write_text("not a SQLite sidecar", encoding="utf-8")
    Path(f"{database_path}{suffix}").symlink_to(sidecar_target)

    with pytest.raises(DatabaseCapabilityError, match="must not be symlinks"):
        connect(database_path, Settings())


@pytest.mark.skipif(os.name == "nt", reason="POSIX directory permissions are not enforced on Windows")
def test_database_parent_rejects_group_or_world_write_permissions(tmp_path):
    parent = tmp_path / "shared"
    parent.mkdir(mode=0o777)
    parent.chmod(0o777)

    with pytest.raises(DatabaseCapabilityError, match="group/world writable"):
        connect(parent / "memora.sqlite3", Settings())


def test_database_connection_requires_wal_journal_mode(tmp_path):
    connection = connect(tmp_path / "wal-required.sqlite3", Settings())
    try:
        assert str(connection.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
    finally:
        connection.close()


def test_connection_context_manager_closes_sqlite_connection(tmp_path):
    connection = connect(tmp_path / "context-close.sqlite3", Settings())
    with connection as active:
        active.execute("CREATE TABLE context_probe (value TEXT)")

    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        connection.execute("SELECT 1")


def test_connection_context_manager_closes_after_exception(tmp_path):
    connection = connect(tmp_path / "context-close-error.sqlite3", Settings())
    with pytest.raises(RuntimeError, match="expected test failure"):
        with connection as active:
            active.execute("BEGIN")
            active.execute("CREATE TABLE context_probe (value TEXT)")
            raise RuntimeError("expected test failure")

    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        connection.execute("SELECT 1")


def test_settings_reject_duplicate_credential_json_keys(monkeypatch):
    monkeypatch.setenv(
        "MEMORA_API_ACCESS_TOKENS",
        '{"client-a":"' + "a" * 40 + '","client-a":"' + "b" * 40 + '"}',
    )
    with pytest.raises(ValueError, match="unique keys"):
        Settings.from_env()

    monkeypatch.setenv(
        "MEMORA_REDACTION_OPERATOR_TOKENS",
        '{"operator-a":"' + "a" * 40 + '","operator-a":"' + "b" * 40 + '"}',
    )
    with pytest.raises(ValueError, match="unique keys"):
        Settings.from_env()


def test_api_and_redaction_credentials_cannot_share_secrets():
    shared = "s" * 40
    settings = Settings(
        api_access_tokens=(("api-client", shared),),
        redaction_operator_tokens=(("operator-a", shared), ("operator-b", "r" * 40)),
    )
    with pytest.raises(ValueError, match="different secrets"):
        settings.validate()


def test_api_and_operator_token_comparison_handles_non_ascii_input():
    settings = Settings(
        api_access_tokens=(("api-client", "a" * 40),),
        redaction_operator_tokens=(("operator-a", "r" * 40), ("operator-b", "b" * 40)),
    )
    assert settings.client_for_api_token("é" * 40) is None
    assert settings.operator_for_redaction_token("é" * 40) is None


def test_backup_retention_days_have_a_bounded_range():
    with pytest.raises(ValueError, match="between 1 and 36500"):
        Settings(backup_retention_days=36_501).validate()
    with pytest.raises(ValueError, match="between 1 and 36500"):
        Settings(backup_retention_days=True).validate()
