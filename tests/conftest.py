from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import pytest

from memora.config import Settings
from memora.storage.db import connect
from memora.storage.migrator import apply_migrations


@pytest.fixture
def database(tmp_path: Path) -> sqlite3.Connection:
    settings = Settings(database_path=tmp_path / "test.sqlite3")
    connection = connect(settings.database_path, settings)
    apply_migrations(connection)
    yield connection
    connection.close()


def insert_minimal_episode(connection: sqlite3.Connection, *, episode_id: str = "ep_test") -> None:
    connection.execute(
        """INSERT INTO sources
           (id, namespace, kind, external_ref, name, reliability, metadata_json, created_at)
           VALUES ('src_test', 'default', 'test', 'test-origin', 'Synthetic source', 'unknown', '{}', '2026-01-01T00:00:00Z')"""
    )
    connection.execute(
        """INSERT INTO origins (id, namespace, external_ref, created_at)
           VALUES ('ori_test', 'default', 'test-origin', '2026-01-01T00:00:00Z')"""
    )
    connection.execute(
        """INSERT INTO origin_decisions
           (id, origin_id, independence, decided_by, basis, created_at)
           VALUES ('ode_test', 'ori_test', 'unconfirmed', 'test-caller', 'caller_assertion', '2026-01-01T00:00:00Z')"""
    )
    connection.execute(
        """INSERT INTO entities (id, namespace, type, created_at)
           VALUES ('ent_test', 'default', 'person', '2026-01-01T00:00:00Z')"""
    )
    content = "Synthetic example episode."
    connection.execute(
        """INSERT INTO episodes
           (id, namespace, source_id, origin_id, speaker_entity_id, content,
            content_sha256, language, data_class, occurred_at, ingested_at)
           VALUES (?, 'default', 'src_test', 'ori_test', 'ent_test', ?, ?, 'en',
                   'synthetic', NULL, '2026-01-01T00:00:00Z')""",
        (episode_id, content, hashlib.sha256(content.encode("utf-8")).hexdigest()),
    )
    connection.execute(
        """INSERT INTO extraction_runs
           (id, episode_id, extractor_name, extractor_version, origin, status, created_at)
           VALUES ('run_test', ?, 'test-caller', '1', 'client', 'queued', '2026-01-01T00:00:00Z')""",
        (episode_id,),
    )
