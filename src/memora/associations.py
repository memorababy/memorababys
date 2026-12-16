"""Deterministic claim association generation for MEMORA.

These are typed contextual links, not identity decisions or claims of truth.
They are derived only from entity IDs already validated by the extraction layer.
"""
from __future__ import annotations

import sqlite3

from memora.config import Settings


_ASSOCIATION_LIMIT = 40


def associate_claims_for_run(
    connection: sqlite3.Connection,
    settings: Settings,
    run_id: str,
    created_at: str,
) -> int:
    """Connect claims from one extraction run to bounded existing claim neighbors."""
    current_rows = connection.execute(
        """SELECT DISTINCT c.id, c.subject_id, c.object_entity_id
           FROM claims c
           JOIN claim_evidence ce ON ce.claim_id = c.id
           WHERE c.namespace = ? AND ce.run_id = ?
           ORDER BY c.id""",
        (settings.namespace, run_id),
    ).fetchall()
    created = 0
    for current in current_rows:
        claim_id = str(current["id"])
        subject_id = str(current["subject_id"])
        object_id = str(current["object_entity_id"]) if current["object_entity_id"] is not None else None
        candidates: list[tuple[str, str, float, str]] = []

        shared_subject = connection.execute(
            """SELECT id FROM claims
               WHERE namespace = ? AND subject_id = ? AND id <> ?
               ORDER BY created_at DESC, id DESC LIMIT ?""",
            (settings.namespace, subject_id, claim_id, _ASSOCIATION_LIMIT),
        ).fetchall()
        candidates.extend(
            (str(row["id"]), "shared_subject", 0.62, "same_subject") for row in shared_subject
        )

        if object_id is not None:
            shared_object = connection.execute(
                """SELECT id FROM claims
                   WHERE namespace = ? AND object_entity_id = ? AND id <> ?
                   ORDER BY created_at DESC, id DESC LIMIT ?""",
                (settings.namespace, object_id, claim_id, _ASSOCIATION_LIMIT),
            ).fetchall()
            candidates.extend(
                (str(row["id"]), "shared_object", 0.55, "same_object_entity") for row in shared_object
            )

            bridges = connection.execute(
                """SELECT id FROM claims
                   WHERE namespace = ? AND id <> ?
                     AND (subject_id = ? OR object_entity_id = ?)
                   ORDER BY created_at DESC, id DESC LIMIT ?""",
                (settings.namespace, claim_id, object_id, subject_id, _ASSOCIATION_LIMIT),
            ).fetchall()
            candidates.extend(
                (str(row["id"]), "entity_bridge", 0.72, "subject_object_bridge") for row in bridges
            )

        for other_id, kind, confidence, basis in candidates:
            claim_a, claim_b = sorted((claim_id, other_id))
            cursor = connection.execute(
                """INSERT OR IGNORE INTO memory_associations
                   (id, namespace, claim_a, claim_b, kind, confidence, basis, run_id, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    f"assoc_{claim_a}_{claim_b}_{kind}",
                    settings.namespace,
                    claim_a,
                    claim_b,
                    kind,
                    confidence,
                    basis,
                    run_id,
                    created_at,
                ),
            )
            created += max(0, cursor.rowcount)
    return created
