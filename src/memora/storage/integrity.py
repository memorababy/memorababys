"""Database-wide invariant checks used at startup and in tests."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class IntegrityReport:
    problems: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.problems


def check_database(connection: sqlite3.Connection) -> IntegrityReport:
    problems: list[str] = []

    integrity_rows = [str(row[0]) for row in connection.execute("PRAGMA integrity_check")]
    if integrity_rows != ["ok"]:
        problems.extend(f"sqlite_integrity:{item}" for item in integrity_rows)

    foreign_key_rows = list(connection.execute("PRAGMA foreign_key_check"))
    if foreign_key_rows:
        problems.append(f"foreign_key_violations:{len(foreign_key_rows)}")

    checks: tuple[tuple[str, str], ...] = (
        (
            "origin_missing_independence_decision",
            """SELECT o.id FROM origins o WHERE NOT EXISTS (
                 SELECT 1 FROM origin_decisions d WHERE d.origin_id = o.id
               ) LIMIT 1""",
        ),
        (
            "redaction_stuck_executing",
            "SELECT id FROM redactions WHERE status = 'executing' LIMIT 1",
        ),
        (
            "redacted_episode_has_derived_rows",
            """SELECT e.id FROM episodes e WHERE e.redaction_id IS NOT NULL AND (
                 EXISTS (SELECT 1 FROM segments s WHERE s.episode_id = e.id) OR
                 EXISTS (SELECT 1 FROM mentions m WHERE m.episode_id = e.id) OR
                 EXISTS (SELECT 1 FROM claim_evidence ce WHERE ce.episode_id = e.id) OR
                 EXISTS (SELECT 1 FROM extraction_runs er WHERE er.episode_id = e.id)
               ) LIMIT 1""",
        ),
        (
            "redacted_source_retains_sensitive_fields",
            """SELECT id FROM sources WHERE redaction_id IS NOT NULL AND
               (name IS NOT NULL OR external_ref IS NOT NULL OR metadata_json <> '{}' OR reliability <> 'unknown')
               LIMIT 1""",
        ),
        (
            "redacted_origin_retains_external_ref",
            "SELECT id FROM origins WHERE redaction_id IS NOT NULL AND external_ref IS NOT NULL LIMIT 1",
        ),
        (
            "invalid_segment_bounds",
            """SELECT s.id FROM segments s JOIN episodes e ON e.id = s.episode_id
               WHERE e.content IS NULL OR s.end_char > length(e.content)
                  OR substr(e.content, s.start_char + 1, s.end_char - s.start_char) <> s.text LIMIT 1""",
        ),
        (
            "invalid_evidence_quote",
            """SELECT ce.id FROM claim_evidence ce JOIN episodes e ON e.id = ce.episode_id
               WHERE e.content IS NULL OR ce.end_char > length(e.content)
                  OR substr(e.content, ce.start_char + 1, ce.end_char - ce.start_char) <> ce.quote LIMIT 1""",
        ),
        (
            "namespace_mismatch_episode_source",
            """SELECT e.id FROM episodes e JOIN sources s ON s.id = e.source_id
               WHERE e.namespace <> s.namespace LIMIT 1""",
        ),
        (
            "namespace_mismatch_episode_origin",
            """SELECT e.id FROM episodes e JOIN origins o ON o.id = e.origin_id
               WHERE e.namespace <> o.namespace LIMIT 1""",
        ),
        (
            "namespace_mismatch_episode_speaker",
            """SELECT e.id FROM episodes e JOIN entities ent ON ent.id = e.speaker_entity_id
               WHERE e.namespace <> ent.namespace LIMIT 1""",
        ),
        (
            "namespace_mismatch_claim_subject",
            """SELECT c.id FROM claims c JOIN entities ent ON ent.id = c.subject_id
               WHERE c.namespace <> ent.namespace LIMIT 1""",
        ),
        (
            "invalid_attribution_positions",
            """SELECT ce.id FROM claim_evidence ce
               LEFT JOIN (SELECT evidence_id, MIN(position) AS min_pos,
                                 MAX(position) AS max_pos, COUNT(*) AS item_count
                          FROM evidence_attributions GROUP BY evidence_id) a
                 ON a.evidence_id = ce.id
               WHERE a.evidence_id IS NULL OR a.min_pos <> 0 OR a.max_pos <> a.item_count - 1
                  OR (ce.mode = 'stated' AND a.item_count <> 1)
                  OR (ce.mode = 'reported' AND a.item_count < 2)
               LIMIT 1""",
        ),
        (
            "invalid_supersedes_link",
            """SELECT l.id FROM claim_links l
               JOIN claims newer ON newer.id = l.from_claim_id
               JOIN claims older ON older.id = l.to_claim_id
               WHERE l.kind = 'supersedes' AND
                 (newer.subject_id <> older.subject_id OR newer.predicate_id <> older.predicate_id)
               LIMIT 1""",
        ),
    )
    for code, sql in checks:
        if connection.execute(sql).fetchone() is not None:
            problems.append(code)

    return IntegrityReport(tuple(problems))
