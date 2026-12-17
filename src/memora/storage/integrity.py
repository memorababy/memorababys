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
            """SELECT o.id FROM origins o WHERE o.redaction_id IS NULL AND NOT EXISTS (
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
                 EXISTS (SELECT 1 FROM entity_names n WHERE n.episode_id = e.id) OR
                 EXISTS (SELECT 1 FROM entity_identifiers i WHERE i.episode_id = e.id) OR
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
            "redacted_origin_retains_history",
            """SELECT o.id FROM origins o WHERE o.redaction_id IS NOT NULL AND (
                 EXISTS (SELECT 1 FROM origin_decisions d WHERE d.origin_id = o.id) OR
                 EXISTS (SELECT 1 FROM origin_links l WHERE l.origin_a = o.id OR l.origin_b = o.id)
               ) LIMIT 1""",
        ),
        (
            "invalid_segment_bounds",
            """SELECT s.id FROM segments s JOIN episodes e ON e.id = s.episode_id
               WHERE e.content IS NULL OR s.end_char > length(e.content)
                  OR substr(e.content, s.start_char + 1, s.end_char - s.start_char) <> s.text LIMIT 1""",
        ),
        (
            "invalid_mention_span",
            """SELECT m.id FROM mentions m JOIN episodes e ON e.id = m.episode_id
               WHERE e.content IS NULL OR m.start_char < 0 OR m.end_char > length(e.content)
                  OR substr(e.content, m.start_char + 1, m.end_char - m.start_char) <> m.surface LIMIT 1""",
        ),
        (
            "invalid_evidence_quote",
            """SELECT ce.id FROM claim_evidence ce JOIN episodes e ON e.id = ce.episode_id
               WHERE e.content IS NULL OR ce.start_char < 0 OR ce.end_char > length(e.content)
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
            "namespace_mismatch_claim_object",
            """SELECT c.id FROM claims c JOIN entities ent ON ent.id = c.object_entity_id
               WHERE c.namespace <> ent.namespace LIMIT 1""",
        ),
        (
            "namespace_mismatch_entity_name",
            """SELECT n.id FROM entity_names n
               JOIN entities ent ON ent.id = n.entity_id
               JOIN episodes ep ON ep.id = n.episode_id
               WHERE ent.namespace <> ep.namespace LIMIT 1""",
        ),
        (
            "namespace_mismatch_entity_identifier",
            """SELECT i.id FROM entity_identifiers i
               JOIN entities ent ON ent.id = i.entity_id
               JOIN episodes ep ON ep.id = i.episode_id
               WHERE i.namespace <> ent.namespace OR i.namespace <> ep.namespace LIMIT 1""",
        ),
        (
            "namespace_mismatch_mention",
            """SELECT m.id FROM mentions m
               JOIN episodes ep ON ep.id = m.episode_id
               JOIN entities ent ON ent.id = m.entity_id
               WHERE ep.namespace <> ent.namespace LIMIT 1""",
        ),
        (
            "namespace_mismatch_claim_evidence",
            """SELECT ce.id FROM claim_evidence ce
               JOIN claims c ON c.id = ce.claim_id
               JOIN episodes ep ON ep.id = ce.episode_id
               WHERE c.namespace <> ep.namespace LIMIT 1""",
        ),
        (
            "evidence_origin_mismatch",
            """SELECT ce.id FROM claim_evidence ce
               JOIN episodes ep ON ep.id = ce.episode_id
               WHERE ce.origin_id <> ep.origin_id LIMIT 1""",
        ),
        (
            "evidence_run_episode_mismatch",
            """SELECT ce.id FROM claim_evidence ce
               JOIN extraction_runs run ON run.id = ce.run_id
               WHERE run.episode_id <> ce.episode_id LIMIT 1""",
        ),
        (
            "mention_run_episode_mismatch",
            """SELECT m.id FROM mentions m
               JOIN extraction_runs run ON run.id = m.run_id
               WHERE run.episode_id <> m.episode_id LIMIT 1""",
        ),
        (
            "invalid_claim_object_kind",
            """SELECT c.id FROM claims c
               JOIN predicates p ON p.id = c.predicate_id
               WHERE (p.object_kind = 'entity' AND c.object_entity_id IS NULL)
                  OR (p.object_kind = 'literal' AND c.object_literal_json IS NULL)
               LIMIT 1""",
        ),
        (
            "missing_claim_fts_row",
            """SELECT c.id FROM claims c LEFT JOIN claims_fts f ON f.claim_id = c.id
               WHERE f.claim_id IS NULL LIMIT 1""",
        ),
        (
            "missing_segment_fts_row",
            """SELECT s.id FROM segments s LEFT JOIN segments_fts f ON f.segment_id = s.id
               WHERE f.segment_id IS NULL LIMIT 1""",
        ),
        (
            "orphan_segment_fts_row",
            """SELECT f.segment_id FROM segments_fts f LEFT JOIN segments s ON s.id = f.segment_id
               WHERE s.id IS NULL LIMIT 1""",
        ),
        (
            "orphan_claim_fts_row",
            """SELECT f.claim_id FROM claims_fts f LEFT JOIN claims c ON c.id = f.claim_id
               WHERE c.id IS NULL LIMIT 1""",
        ),
        (
            "missing_entity_name_fts_row",
            """SELECT n.id FROM entity_names n
               LEFT JOIN entity_names_fts f ON f.rowid = n.rowid
               WHERE f.rowid IS NULL LIMIT 1""",
        ),
        (
            "orphan_entity_name_fts_row",
            """SELECT f.rowid FROM entity_names_fts f
               LEFT JOIN entity_names n ON n.rowid = f.rowid
               WHERE n.rowid IS NULL LIMIT 1""",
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
        (
            "memory_association_namespace_mismatch",
            """SELECT a.id FROM memory_associations a
               JOIN claims left_claim ON left_claim.id = a.claim_a
               JOIN claims right_claim ON right_claim.id = a.claim_b
               WHERE a.namespace <> left_claim.namespace OR a.namespace <> right_claim.namespace
               LIMIT 1""",
        ),
        (
            "memory_embedding_namespace_mismatch",
            """SELECT e.id FROM memory_embeddings e
               LEFT JOIN segments s ON s.id = e.segment_id
               LEFT JOIN episodes segment_episode ON segment_episode.id = s.episode_id
               LEFT JOIN claims c ON c.id = e.claim_id
               WHERE (e.segment_id IS NOT NULL AND
                        (segment_episode.namespace <> e.namespace OR segment_episode.content IS NULL))
                  OR (e.claim_id IS NOT NULL AND c.namespace <> e.namespace)
               LIMIT 1""",
        ),
        (
            "memory_embedding_bucket_count",
            """SELECT e.id FROM memory_embeddings e
               LEFT JOIN memory_embedding_buckets b ON b.embedding_id = e.id
               GROUP BY e.id HAVING COUNT(b.embedding_id) <> 8 LIMIT 1""",
        ),
    )
    for code, sql in checks:
        if connection.execute(sql).fetchone() is not None:
            problems.append(code)

    duplicate_fts = connection.execute(
        "SELECT claim_id FROM claims_fts GROUP BY claim_id HAVING COUNT(*) > 1 LIMIT 1"
    ).fetchone()
    if duplicate_fts is not None:
        problems.append("duplicate_claim_fts_rows")

    return IntegrityReport(tuple(problems))
