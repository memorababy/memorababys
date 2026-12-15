"""Planned, provenance-aware redaction and portable replay ledger.

Redaction is deliberately a two-step operation: create an immutable plan,
review its counts/hash, then execute only that exact plan. No source text is
copied into the plan or ledger.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from memora.clock import Clock, utc_timestamp
from memora.config import Settings
from memora.ids import new_id

TargetKind = Literal["episode", "source", "origin", "entity"]
ReasonCode = Literal["subject_request", "entered_in_error", "legal", "retention"]
_PLAN_LIMIT_EPISODES = 10_000
_PLAN_LIMIT_ROWS = 100_000
_IDENTITY_LIMIT = 1_000
_LEDGER_MAX_BYTES = 64 * 1024 * 1024
_LEDGER_MAX_ENTRIES = 100_000
_OPERATOR_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
_ZERO_HASH = "0" * 64
_ALLOWED_TABLES = {
    "episodes", "sources", "origins", "segments", "extraction_runs",
    "mentions", "entity_names", "entity_identifiers", "claim_evidence",
    "claims", "claim_links", "origin_decisions", "origin_links",
    "entity_links", "entities", "claims_clear_run", "entities_clear_run",
}


class RedactionError(ValueError):
    """A redaction plan or execution was invalid."""


class RedactionPlanStale(RedactionError):
    """Data changed after a plan was prepared; a new plan is required."""


@dataclass(frozen=True, slots=True)
class RedactionPlan:
    redaction_id: str
    namespace: str
    target_kind: str
    target_id: str
    target_ids: tuple[str, ...]
    plan_sha256: str
    status: str
    item_counts: dict[str, int]
    total_items: int
    created_at: str


@dataclass(frozen=True, slots=True)
class RedactionExecution:
    redaction_id: str
    status: str
    plan_sha256: str
    deleted_counts: dict[str, int]
    updated_counts: dict[str, int]
    completed_at: str
    scrubbed_at: str | None
    scrub_pending: bool


@dataclass(frozen=True, slots=True)
class LedgerReplayResult:
    entries: int
    replayed: int
    already_present: int
    target_absent: int
    redaction_ids: tuple[str, ...]
    scrub_pending: tuple[str, ...]


def _canonical(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise RedactionError("redaction manifest is not canonical JSON") from exc


def _validate_operator(value: str, field: str) -> str:
    if not _OPERATOR_RE.fullmatch(value):
        raise RedactionError(f"{field} must be an opaque 1-128 character identifier")
    return value


def _select_ids(
    connection: sqlite3.Connection,
    sql: str,
    params: Iterable[Any],
) -> set[str]:
    return {str(row[0]) for row in connection.execute(sql, tuple(params)).fetchall()}


def _in_clause(values: Iterable[str]) -> tuple[str, tuple[str, ...]]:
    ordered = tuple(sorted(set(values)))
    return ",".join("?" for _ in ordered), ordered


def _begin_write_transaction(connection: sqlite3.Connection) -> str | None:
    """Begin a transaction, or a savepoint when called inside a larger operation."""
    if connection.in_transaction:
        savepoint = new_id("sp")
        connection.execute(f"SAVEPOINT {savepoint}")
        return savepoint
    connection.execute("BEGIN IMMEDIATE")
    return None


def _commit_write_transaction(connection: sqlite3.Connection, savepoint: str | None) -> None:
    if savepoint is None:
        connection.commit()
    else:
        connection.execute(f"RELEASE SAVEPOINT {savepoint}")


def _rollback_write_transaction(connection: sqlite3.Connection, savepoint: str | None) -> None:
    if not connection.in_transaction:
        return
    if savepoint is None:
        connection.rollback()
    else:
        connection.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
        connection.execute(f"RELEASE SAVEPOINT {savepoint}")


def _same_as_component(
    connection: sqlite3.Connection,
    namespace: str,
    entity_id: str,
    forced_ids: Iterable[str] | None = None,
) -> tuple[str, ...]:
    component = set(forced_ids or ())
    component.add(entity_id)
    queue = list(component)
    if len(component) > _IDENTITY_LIMIT:
        raise RedactionError("identity component exceeds the safe planning limit")

    while queue:
        current = queue.pop()
        rows = connection.execute(
            """SELECT CASE WHEN entity_a = ? THEN entity_b ELSE entity_a END
               FROM entity_links link
               JOIN entities left_entity ON left_entity.id = link.entity_a
               JOIN entities right_entity ON right_entity.id = link.entity_b
               WHERE link.kind = 'same_as'
                 AND (link.entity_a = ? OR link.entity_b = ?)
                 AND left_entity.namespace = ? AND right_entity.namespace = ?
               LIMIT ?""",
            (current, current, current, namespace, namespace, _IDENTITY_LIMIT + 1),
        ).fetchall()
        for row in rows:
            candidate = str(row[0])
            if candidate not in component:
                component.add(candidate)
                if len(component) > _IDENTITY_LIMIT:
                    raise RedactionError("identity component exceeds the safe planning limit")
                queue.append(candidate)
    return tuple(sorted(component))


def _collect_scope(
    connection: sqlite3.Connection,
    settings: Settings,
    target_kind: TargetKind,
    target_id: str,
    forced_target_ids: Iterable[str] | None = None,
) -> dict[str, set[str]]:
    namespace = settings.namespace
    episodes: set[str] = set()
    source_ids: set[str] = set()
    origin_ids: set[str] = set()
    entity_ids: set[str] = set()
    direct_claim_ids: set[str] = set()

    if target_kind == "episode":
        episodes = _select_ids(
            connection,
            "SELECT id FROM episodes WHERE id = ? AND namespace = ? AND redaction_id IS NULL",
            (target_id, namespace),
        )
    elif target_kind == "source":
        source_ids = _select_ids(
            connection,
            "SELECT id FROM sources WHERE id = ? AND namespace = ? AND redaction_id IS NULL",
            (target_id, namespace),
        )
        if source_ids:
            episodes = _select_ids(
                connection,
                "SELECT id FROM episodes WHERE source_id = ? AND namespace = ? AND redaction_id IS NULL",
                (target_id, namespace),
            )
    elif target_kind == "origin":
        origin_ids = _select_ids(
            connection,
            "SELECT id FROM origins WHERE id = ? AND namespace = ? AND redaction_id IS NULL",
            (target_id, namespace),
        )
        if origin_ids:
            episodes = _select_ids(
                connection,
                "SELECT id FROM episodes WHERE origin_id = ? AND namespace = ? AND redaction_id IS NULL",
                (target_id, namespace),
            )
    elif target_kind == "entity":
        component = _same_as_component(connection, namespace, target_id, forced_target_ids)
        placeholders, ids = _in_clause(component)
        entity_ids = set(component)
        existing = _select_ids(
            connection,
            f"SELECT id FROM entities WHERE namespace = ? AND id IN ({placeholders})",
            (namespace, *ids),
        ) if ids else set()
        if not existing:
            return {}
        entity_ids = existing
        episodes.update(_select_ids(
            connection,
            f"""SELECT id FROM episodes
                WHERE namespace = ? AND redaction_id IS NULL AND
                (speaker_entity_id IN ({placeholders}) OR id IN (
                   SELECT episode_id FROM mentions WHERE entity_id IN ({placeholders})
                   UNION SELECT episode_id FROM entity_names WHERE entity_id IN ({placeholders})
                   UNION SELECT episode_id FROM entity_identifiers WHERE entity_id IN ({placeholders})
                   UNION SELECT ce.episode_id FROM claim_evidence ce
                     JOIN claims c ON c.id = ce.claim_id
                     WHERE c.subject_id IN ({placeholders}) OR c.object_entity_id IN ({placeholders})
                   UNION SELECT ce.episode_id FROM claim_evidence ce
                     JOIN evidence_attributions a ON a.evidence_id = ce.id
                     WHERE a.entity_id IN ({placeholders})
                ))""",
            (namespace, *ids, *ids, *ids, *ids, *ids, *ids, *ids),
        ))
        direct_claim_ids = _select_ids(
            connection,
            f"""SELECT id FROM claims WHERE namespace = ?
                AND (subject_id IN ({placeholders}) OR object_entity_id IN ({placeholders}))""",
            (namespace, *ids, *ids),
        )
        if direct_claim_ids:
            claim_placeholders, claim_params = _in_clause(direct_claim_ids)
            episodes.update(_select_ids(
                connection,
                f"""SELECT DISTINCT episode_id FROM claim_evidence
                    WHERE claim_id IN ({claim_placeholders})""",
                claim_params,
            ))
    else:
        raise RedactionError("unsupported redaction target")

    if len(episodes) > _PLAN_LIMIT_EPISODES:
        raise RedactionError("redaction affects too many episodes for one reviewed plan")

    episode_placeholders, episode_params = _in_clause(episodes)
    run_ids = _select_ids(
        connection,
        f"SELECT id FROM extraction_runs WHERE episode_id IN ({episode_placeholders})",
        episode_params,
    )
    run_placeholders, run_params = _in_clause(run_ids)
    evidence_ids = _select_ids(
        connection,
        f"SELECT id FROM claim_evidence WHERE episode_id IN ({episode_placeholders})",
        episode_params,
    )
    evidence_placeholders, evidence_params = _in_clause(evidence_ids)

    claims_with_affected_evidence = _select_ids(
        connection,
        f"SELECT DISTINCT claim_id FROM claim_evidence WHERE episode_id IN ({episode_placeholders})",
        episode_params,
    )
    claims_without_other_evidence = set()
    if claims_with_affected_evidence:
        affected_claim_placeholders, affected_claim_params = _in_clause(claims_with_affected_evidence)
        claims_without_other_evidence = _select_ids(
            connection,
            f"""SELECT c.id FROM claims c
                WHERE c.id IN ({affected_claim_placeholders})
                  AND NOT EXISTS (
                    SELECT 1 FROM claim_evidence ce
                    WHERE ce.claim_id = c.id AND ce.episode_id NOT IN ({episode_placeholders})
                  )""",
            (*affected_claim_params, *episode_params),
        )
    claims_to_delete = claims_without_other_evidence | direct_claim_ids
    # Orphaned claims created by a run in the affected episodes have no evidence;
    # they cannot be supported after their creating episode is erased.
    if run_ids:
        claims_to_delete.update(_select_ids(
            connection,
            f"""SELECT id FROM claims
                WHERE created_run_id IN ({run_placeholders})
                  AND NOT EXISTS (SELECT 1 FROM claim_evidence ce WHERE ce.claim_id = claims.id
                                  AND ce.episode_id NOT IN ({episode_placeholders}))""",
            (*run_params, *episode_params),
        ))

    claim_placeholders, claim_params = _in_clause(claims_to_delete)
    claim_link_ids: set[str] = set()
    if claims_to_delete or run_ids or evidence_ids:
        predicates: list[str] = []
        params: list[Any] = []
        if claims_to_delete:
            predicates.extend([
                f"from_claim_id IN ({claim_placeholders})",
                f"to_claim_id IN ({claim_placeholders})",
            ])
            params.extend((*claim_params, *claim_params))
        if run_ids:
            predicates.append(f"run_id IN ({run_placeholders})")
            params.extend(run_params)
        if evidence_ids:
            predicates.append(f"evidence_id IN ({evidence_placeholders})")
            params.extend(evidence_params)
        claim_link_ids = _select_ids(
            connection,
            f"SELECT id FROM claim_links WHERE {' OR '.join(predicates)}",
            params,
        )

    # Include entity rows that may become unreferenced after the planned deletes.
    candidates = set(entity_ids)
    if run_ids:
        candidates.update(_select_ids(
            connection,
            f"SELECT id FROM entities WHERE created_run_id IN ({run_placeholders})",
            run_params,
        ))
    if episodes:
        candidates.update(_select_ids(
            connection,
            f"""SELECT entity_id FROM mentions WHERE episode_id IN ({episode_placeholders}) AND entity_id IS NOT NULL
                UNION SELECT entity_id FROM entity_names WHERE episode_id IN ({episode_placeholders})
                UNION SELECT entity_id FROM entity_identifiers WHERE episode_id IN ({episode_placeholders})""",
            (*episode_params, *episode_params, *episode_params),
        ))
        candidates.update(_select_ids(
            connection,
            f"SELECT speaker_entity_id FROM episodes WHERE id IN ({episode_placeholders}) AND speaker_entity_id IS NOT NULL",
            episode_params,
        ))
    if claims_to_delete:
        candidates.update(_select_ids(
            connection,
            f"""SELECT subject_id FROM claims WHERE id IN ({claim_placeholders})
                UNION SELECT object_entity_id FROM claims
                WHERE id IN ({claim_placeholders}) AND object_entity_id IS NOT NULL""",
            (*claim_params, *claim_params),
        ))
    if evidence_ids:
        candidates.update(
            _select_ids(
                connection,
                f"""SELECT entity_id FROM evidence_attributions
                    WHERE evidence_id IN ({evidence_placeholders}) AND entity_id IS NOT NULL""",
                evidence_params,
            )
        )

    entity_link_ids: set[str] = set()
    if entity_ids:
        entity_placeholders, entity_params = _in_clause(entity_ids)
        entity_link_ids = _select_ids(
            connection,
            f"""SELECT id FROM entity_links
                WHERE entity_a IN ({entity_placeholders}) OR entity_b IN ({entity_placeholders})""",
            (*entity_params, *entity_params),
        )

    # Retain candidate entities that still have any surviving reference.
    entities_to_delete: set[str] = set()
    entities_clear_run: set[str] = set()
    for candidate in candidates:
        name_exists = connection.execute(
            f"SELECT 1 FROM entity_names WHERE entity_id = ? AND episode_id NOT IN ({episode_placeholders}) LIMIT 1",
            (candidate, *episode_params),
        ).fetchone()
        identifier_exists = connection.execute(
            f"SELECT 1 FROM entity_identifiers WHERE entity_id = ? AND episode_id NOT IN ({episode_placeholders}) LIMIT 1",
            (candidate, *episode_params),
        ).fetchone()
        mention_exists = connection.execute(
            f"SELECT 1 FROM mentions WHERE entity_id = ? AND episode_id NOT IN ({episode_placeholders}) LIMIT 1",
            (candidate, *episode_params),
        ).fetchone()
        speaker_exists = connection.execute(
            f"""SELECT 1 FROM episodes WHERE speaker_entity_id = ? AND namespace = ?
                AND redaction_id IS NULL AND id NOT IN ({episode_placeholders}) LIMIT 1""",
            (candidate, namespace, *episode_params),
        ).fetchone()
        claim_exists = connection.execute(
            f"""SELECT 1 FROM claims WHERE (subject_id = ? OR object_entity_id = ?)
                AND id NOT IN ({claim_placeholders or "''"}) LIMIT 1""",
            (candidate, candidate, *claim_params),
        ).fetchone()
        attribution_exists = connection.execute(
            f"""SELECT 1 FROM evidence_attributions a
                JOIN claim_evidence ce ON ce.id = a.evidence_id
                WHERE a.entity_id = ? AND ce.episode_id NOT IN ({episode_placeholders}) LIMIT 1""",
            (candidate, *episode_params),
        ).fetchone()
        link_exists = connection.execute(
            f"""SELECT 1 FROM entity_links WHERE (entity_a = ? OR entity_b = ?)
                AND id NOT IN ({_in_clause(entity_link_ids)[0] or "''"}) LIMIT 1""",
            (candidate, candidate, *_in_clause(entity_link_ids)[1]),
        ).fetchone()
        has_surviving_reference = any(
            (
                name_exists,
                identifier_exists,
                mention_exists,
                speaker_exists,
                claim_exists,
                attribution_exists,
                link_exists,
            )
        )
        if not has_surviving_reference:
            entities_to_delete.add(candidate)
        elif run_ids and connection.execute(
            f"SELECT 1 FROM entities WHERE id = ? AND created_run_id IN ({run_placeholders})",
            (candidate, *run_params),
        ).fetchone():
            entities_clear_run.add(candidate)

    if target_kind == "entity" and not entity_ids.issubset(entities_to_delete):
        raise RedactionError("identity component still has references outside the redaction scope; refusing partial deletion")

    # Claims and entities retained elsewhere may not retain a FK to a deleted run.
    claims_clear_run: set[str] = set()
    if run_ids:
        claims_clear_run = _select_ids(
            connection,
            f"""SELECT id FROM claims WHERE created_run_id IN ({run_placeholders})
                AND id NOT IN ({claim_placeholders or "''"})""",
            (*run_params, *claim_params),
        )

    origin_decision_ids: set[str] = set()
    origin_link_ids: set[str] = set()
    if target_kind == "origin" and origin_ids:
        origin_placeholders, origin_params = _in_clause(origin_ids)
        origin_decision_ids = _select_ids(
            connection,
            f"SELECT id FROM origin_decisions WHERE origin_id IN ({origin_placeholders})",
            origin_params,
        )
        origin_link_ids = _select_ids(
            connection,
            f"SELECT id FROM origin_links WHERE origin_a IN ({origin_placeholders}) OR origin_b IN ({origin_placeholders})",
            (*origin_params, *origin_params),
        )

    items: dict[str, set[str]] = {
        "episodes": episodes,
        "segments": _select_ids(
            connection,
            f"SELECT id FROM segments WHERE episode_id IN ({episode_placeholders})",
            episode_params,
        ),
        "extraction_runs": run_ids,
        "mentions": _select_ids(
            connection,
            f"SELECT id FROM mentions WHERE episode_id IN ({episode_placeholders})",
            episode_params,
        ),
        "entity_names": _select_ids(
            connection,
            f"SELECT id FROM entity_names WHERE episode_id IN ({episode_placeholders})",
            episode_params,
        ),
        "entity_identifiers": _select_ids(
            connection,
            f"SELECT id FROM entity_identifiers WHERE episode_id IN ({episode_placeholders})",
            episode_params,
        ),
        "claim_evidence": evidence_ids,
        "claims": claims_to_delete,
        "claim_links": claim_link_ids,
        "origin_decisions": origin_decision_ids,
        "origin_links": origin_link_ids,
        "entity_links": entity_link_ids,
        "entities": entities_to_delete,
        "claims_clear_run": claims_clear_run,
        "entities_clear_run": entities_clear_run,
        "sources": source_ids if target_kind == "source" else set(),
        "origins": origin_ids if target_kind == "origin" else set(),
    }
    items = {table: rows for table, rows in items.items() if rows}
    total = sum(len(rows) for rows in items.values())
    if total > _PLAN_LIMIT_ROWS:
        raise RedactionError("redaction contains too many rows for one reviewed plan")
    return items


def _plan_hash(
    namespace: str,
    target_kind: str,
    target_id: str,
    target_ids: Iterable[str],
    reason_code: str,
    requested_by: str,
    items: Mapping[str, set[str]],
) -> str:
    manifest = {
        "namespace": namespace,
        "target_kind": target_kind,
        "target_id": target_id,
        "target_ids": sorted(set(target_ids)),
        "reason_code": reason_code,
        "requested_by": requested_by,
        "items": [
            {"table": table, "ids": sorted(ids)}
            for table, ids in sorted(items.items())
        ],
    }
    return hashlib.sha256(_canonical(manifest).encode("utf-8")).hexdigest()


def plan_redaction(
    connection: sqlite3.Connection,
    settings: Settings,
    target_kind: TargetKind,
    target_id: str,
    reason_code: ReasonCode,
    requested_by: str,
    *,
    clock: Clock | None = None,
    redaction_id: str | None = None,
    forced_target_ids: Iterable[str] | None = None,
    replay_of_entry_sha256: str | None = None,
) -> RedactionPlan:
    """Create a read-only review plan, then persist its immutable row manifest."""
    settings.validate()
    requested_by = _validate_operator(requested_by, "requested_by")
    if not target_id or len(target_id) > 128:
        raise RedactionError("target_id must contain 1-128 characters")
    if reason_code not in {"subject_request", "entered_in_error", "legal", "retention"}:
        raise RedactionError("unsupported redaction reason")
    savepoint = _begin_write_transaction(connection)
    try:
        scope = _collect_scope(connection, settings, target_kind, target_id, forced_target_ids)
        if not scope:
            raise RedactionError("redaction target was not found or is already redacted")
        target_ids = tuple(sorted(set(forced_target_ids or (target_id,))))
        if target_kind == "entity":
            target_ids = tuple(sorted(set(target_ids) | set(_same_as_component(
                connection, settings.namespace, target_id, target_ids
            ))))
        digest = _plan_hash(settings.namespace, target_kind, target_id, target_ids, reason_code, requested_by, scope)
        red_id = redaction_id or new_id("red")
        created_at = utc_timestamp(clock)
        connection.execute(
            """INSERT INTO redactions
               (id, namespace, target_kind, target_id, reason_code, requested_by,
                plan_sha256, status, created_at, target_ids_json, replay_of_entry_sha256)
               VALUES (?, ?, ?, ?, ?, ?, ?, 'planned', ?, ?, ?)""",
            (red_id, settings.namespace, target_kind, target_id, reason_code,
             requested_by, digest, created_at, _canonical(list(target_ids)), replay_of_entry_sha256),
        )
        for table, ids in sorted(scope.items()):
            connection.executemany(
                "INSERT INTO redaction_items(redaction_id, table_name, row_id) VALUES (?, ?, ?)",
                [(red_id, table, row_id) for row_id in sorted(ids)],
            )
        _commit_write_transaction(connection, savepoint)
        counts = {table: len(ids) for table, ids in sorted(scope.items())}
        return RedactionPlan(red_id, settings.namespace, target_kind, target_id, target_ids,
                             digest, "planned", counts, sum(counts.values()), created_at)
    except Exception:
        _rollback_write_transaction(connection, savepoint)
        raise


def _items_from_database(connection: sqlite3.Connection, redaction_id: str) -> dict[str, set[str]]:
    grouped: dict[str, set[str]] = defaultdict(set)
    for row in connection.execute(
        "SELECT table_name, row_id FROM redaction_items WHERE redaction_id = ? ORDER BY table_name, row_id",
        (redaction_id,),
    ).fetchall():
        table = str(row["table_name"])
        if table not in _ALLOWED_TABLES:
            raise RedactionError("redaction plan contains an unsupported table")
        grouped[table].add(str(row["row_id"]))
    return dict(grouped)


def execute_redaction(
    connection: sqlite3.Connection,
    settings: Settings,
    redaction_id: str,
    expected_plan_sha256: str,
    approved_by: str,
    *,
    clock: Clock | None = None,
) -> RedactionExecution:
    """Execute only an unchanged, explicitly approved plan in one SQL transaction."""
    settings.validate()
    approved_by = _validate_operator(approved_by, "approved_by")
    connection.execute("PRAGMA secure_delete = ON")
    secure_delete = connection.execute("PRAGMA secure_delete").fetchone()
    if secure_delete is None or int(secure_delete[0]) != 1:
        raise RedactionError("SQLite secure_delete must be enabled before redaction")
    savepoint = _begin_write_transaction(connection)
    try:
        redaction = connection.execute(
            "SELECT * FROM redactions WHERE id = ? AND namespace = ?",
            (redaction_id, settings.namespace),
        ).fetchone()
        if redaction is None:
            raise RedactionError("redaction plan was not found")
        if str(redaction["status"]) != "planned":
            raise RedactionError("redaction plan is not awaiting approval")
        if approved_by == str(redaction["requested_by"]):
            raise RedactionError("approval must come from a different operator than the requester")
        if str(redaction["plan_sha256"]) != expected_plan_sha256:
            raise RedactionPlanStale("approval hash does not match the stored plan")

        target_ids = tuple(json.loads(str(redaction["target_ids_json"])))
        current_items = _collect_scope(
            connection, settings, cast(TargetKind, str(redaction["target_kind"])),
            str(redaction["target_id"]), target_ids
        )
        stored_items = _items_from_database(connection, redaction_id)
        expected_hash = _plan_hash(
            settings.namespace, str(redaction["target_kind"]), str(redaction["target_id"]),
            target_ids, str(redaction["reason_code"]), str(redaction["requested_by"]), current_items,
        )
        if current_items != stored_items or expected_hash != expected_plan_sha256:
            raise RedactionPlanStale("data changed after the plan was created; create a new plan")

        now = utc_timestamp(clock)
        connection.execute(
            "UPDATE redactions SET status = 'executing', approved_by = ?, approved_at = ? WHERE id = ?",
            (approved_by, now, redaction_id),
        )
        def get_ids(table: str) -> tuple[str, ...]:
            return tuple(sorted(stored_items.get(table, set())))
        deleted: dict[str, int] = {}
        updated: dict[str, int] = {}

        def delete_rows(table: str, where_column: str, ids: tuple[str, ...]) -> None:
            if not ids:
                return
            placeholders, parameters = _in_clause(ids)
            cursor = connection.execute(
                f"DELETE FROM {table} WHERE {where_column} IN ({placeholders})",
                parameters,
            )
            deleted[table] = cursor.rowcount

        def delete_fts(table: str, where_column: str, ids: tuple[str, ...]) -> None:
            if not ids:
                return
            placeholders, parameters = _in_clause(ids)
            cursor = connection.execute(
                f"DELETE FROM {table} WHERE {where_column} IN ({placeholders})",
                parameters,
            )
            deleted[table] = cursor.rowcount

        # Remove edges/evidence before claims, runs and episodes to satisfy FKs.
        delete_rows("claim_links", "id", get_ids("claim_links"))
        evidence_ids = get_ids("claim_evidence")
        if evidence_ids:
            placeholders, parameters = _in_clause(evidence_ids)
            cursor = connection.execute(
                f"DELETE FROM evidence_attributions WHERE evidence_id IN ({placeholders})",
                parameters,
            )
            deleted["evidence_attributions"] = cursor.rowcount
        delete_rows("claim_evidence", "id", evidence_ids)
        delete_rows("mentions", "id", get_ids("mentions"))
        delete_rows("entity_identifiers", "id", get_ids("entity_identifiers"))
        delete_rows("entity_names", "id", get_ids("entity_names"))
        delete_fts("claims_fts", "claim_id", get_ids("claims"))
        delete_fts("segments_fts", "segment_id", get_ids("segments"))
        delete_rows("claims", "id", get_ids("claims"))
        delete_rows("segments", "id", get_ids("segments"))
        delete_rows("origin_decisions", "id", get_ids("origin_decisions"))
        delete_rows("origin_links", "id", get_ids("origin_links"))
        delete_rows("entity_links", "id", get_ids("entity_links"))

        for table, column in (("claims", "id"), ("entities", "id")):
            ids = get_ids(f"{table}_clear_run")
            if ids:
                placeholders, parameters = _in_clause(ids)
                cursor = connection.execute(
                    f"UPDATE {table} SET created_run_id = NULL WHERE {column} IN ({placeholders})",
                    parameters,
                )
                updated[f"{table}_clear_run"] = cursor.rowcount

        episode_ids = get_ids("episodes")
        if episode_ids:
            placeholders, parameters = _in_clause(episode_ids)
            cursor = connection.execute(
                f"""UPDATE episodes
                    SET content = NULL, content_sha256 = NULL, speaker_entity_id = NULL,
                        language = NULL, occurred_at = NULL, idempotency_key_sha256 = NULL,
                        metadata_json = '{{}}', redaction_id = ?
                    WHERE id IN ({placeholders})""",
                (redaction_id, *parameters),
            )
            updated["episodes"] = cursor.rowcount

        delete_rows("entities", "id", get_ids("entities"))
        delete_rows("extraction_runs", "id", get_ids("extraction_runs"))

        for table, ids in (("sources", get_ids("sources")), ("origins", get_ids("origins"))):
            if not ids:
                continue
            placeholders, parameters = _in_clause(ids)
            if table == "sources":
                cursor = connection.execute(
                    f"""UPDATE sources SET name = NULL, external_ref = NULL, metadata_json = '{{}}',
                        reliability = 'unknown', redaction_id = ? WHERE id IN ({placeholders})""",
                    (redaction_id, *parameters),
                )
            else:
                cursor = connection.execute(
                    f"UPDATE origins SET external_ref = NULL, redaction_id = ? WHERE id IN ({placeholders})",
                    (redaction_id, *parameters),
                )
            updated[table] = cursor.rowcount

        completed_at = utc_timestamp(clock)
        connection.execute(
            "UPDATE redactions SET status = 'completed', completed_at = ? WHERE id = ?",
            (completed_at, redaction_id),
        )
        from memora.storage.integrity import check_database

        report = check_database(connection)
        if not report.ok:
            raise RedactionError("post-redaction integrity check failed: " + ",".join(report.problems))
        _commit_write_transaction(connection, savepoint)
    except Exception:
        _rollback_write_transaction(connection, savepoint)
        raise

    scrubbed_at = (
        finalize_redaction_scrub(connection, settings, redaction_id, clock=clock)
        if savepoint is None
        else None
    )
    return RedactionExecution(
        redaction_id=redaction_id,
        status="completed",
        plan_sha256=expected_plan_sha256,
        deleted_counts=dict(sorted(deleted.items())),
        updated_counts=dict(sorted(updated.items())),
        completed_at=completed_at,
        scrubbed_at=scrubbed_at,
        scrub_pending=scrubbed_at is None,
    )


def _wal_checkpoint_truncated(connection: sqlite3.Connection) -> bool:
    checkpoint = connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    if checkpoint is None:
        return False
    busy, log_frames, checkpointed_frames = (int(value) for value in checkpoint)
    return busy == 0 and (log_frames < 0 or checkpointed_frames >= log_frames)


def finalize_redaction_scrub(
    connection: sqlite3.Connection,
    settings: Settings,
    redaction_id: str,
    *,
    clock: Clock | None = None,
) -> str | None:
    """Checkpoint and truncate the WAL before marking a completed redaction scrubbed.

    Returns the scrub timestamp, or None while an active reader prevents a
    truncating checkpoint. The operation is safe to retry after readers close.
    """
    settings.validate()
    if connection.in_transaction:
        raise RedactionError("WAL scrub finalization requires no open transaction")
    row = connection.execute(
        "SELECT status, scrubbed_at FROM redactions WHERE id = ? AND namespace = ?",
        (redaction_id, settings.namespace),
    ).fetchone()
    if row is None or str(row["status"]) != "completed":
        raise RedactionError("only a completed redaction can be scrub-finalized")
    if not _wal_checkpoint_truncated(connection):
        return None
    if row["scrubbed_at"] is not None:
        return str(row["scrubbed_at"])

    scrubbed_at = utc_timestamp(clock)
    savepoint = _begin_write_transaction(connection)
    try:
        cursor = connection.execute(
            """UPDATE redactions SET scrubbed_at = ?
               WHERE id = ? AND namespace = ? AND status = 'completed' AND scrubbed_at IS NULL""",
            (scrubbed_at, redaction_id, settings.namespace),
        )
        if cursor.rowcount != 1:
            current = connection.execute(
                "SELECT scrubbed_at FROM redactions WHERE id = ? AND namespace = ?",
                (redaction_id, settings.namespace),
            ).fetchone()
            if current is None or current["scrubbed_at"] is None:
                raise RedactionError("redaction scrub state changed unexpectedly")
            scrubbed_at = str(current["scrubbed_at"])
        _commit_write_transaction(connection, savepoint)
    except Exception:
        _rollback_write_transaction(connection, savepoint)
        raise
    return scrubbed_at


def cancel_redaction(
    connection: sqlite3.Connection,
    settings: Settings,
    redaction_id: str,
) -> bool:
    """Cancel an unapproved plan without removing any source data."""
    if connection.in_transaction:
        raise RedactionError("cancel_redaction requires a connection with no open transaction")
    cursor = connection.execute(
        """UPDATE redactions SET status = 'cancelled'
           WHERE id = ? AND namespace = ? AND status = 'planned'""",
        (redaction_id, settings.namespace),
    )
    return cursor.rowcount == 1


def _ledger_body(
    sequence: int,
    row: sqlite3.Row,
    previous_hash: str,
) -> dict[str, Any]:
    requested_hash = hashlib.sha256(str(row["requested_by"]).encode("utf-8")).hexdigest()
    approved_hash = hashlib.sha256(str(row["approved_by"]).encode("utf-8")).hexdigest()
    return {
        "version": 1,
        "sequence": sequence,
        "redaction_id": str(row["id"]),
        "namespace_sha256": hashlib.sha256(str(row["namespace"]).encode("utf-8")).hexdigest(),
        "target_kind": str(row["target_kind"]),
        "target_id": str(row["target_id"]),
        "target_ids": json.loads(str(row["target_ids_json"])),
        "reason_code": str(row["reason_code"]),
        "requested_by_sha256": requested_hash,
        "approved_by_sha256": approved_hash,
        "created_at": str(row["created_at"]),
        "approved_at": str(row["approved_at"]),
        "completed_at": str(row["completed_at"]),
        "plan_sha256": str(row["plan_sha256"]),
        "previous_sha256": previous_hash,
    }


def export_redaction_ledger(
    connection: sqlite3.Connection,
    settings: Settings,
) -> str:
    """Export completed redactions as a hash-chained JSONL ledger with no source text."""
    if connection.in_transaction:
        raise RedactionError("redaction ledger export requires no open transaction")
    if not _wal_checkpoint_truncated(connection):
        raise RedactionError("redaction WAL scrub is pending; close active readers and retry")
    rows = connection.execute(
        """SELECT id, namespace, target_kind, target_id, target_ids_json, reason_code,
                  requested_by, approved_by, created_at, approved_at, completed_at, plan_sha256
           FROM redactions
           WHERE namespace = ? AND status = 'completed' AND scrubbed_at IS NOT NULL
             AND replay_of_entry_sha256 IS NULL
           ORDER BY completed_at, id""",
        (settings.namespace,),
    ).fetchall()
    if len(rows) > _LEDGER_MAX_ENTRIES:
        raise RedactionError("redaction ledger exceeds the supported entry count")
    previous = _ZERO_HASH
    output: list[str] = []
    for sequence, row in enumerate(rows, start=1):
        body = _ledger_body(sequence, row, previous)
        entry_hash = hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()
        output.append(_canonical({**body, "entry_sha256": entry_hash}))
        previous = entry_hash
    return "".join(line + "\n" for line in output)


def write_redaction_ledger(
    connection: sqlite3.Connection,
    settings: Settings,
    destination: str | Path,
) -> int:
    """Write a privacy-minimized JSONL ledger and return the number of entries."""
    text = export_redaction_ledger(connection, settings)
    path = Path(destination).expanduser()
    resolved_destination = path.resolve()
    database_path = settings.database_path.expanduser().resolve()
    protected_paths = {
        database_path,
        Path(f"{database_path}-wal").resolve(),
        Path(f"{database_path}-shm").resolve(),
    }
    if resolved_destination in protected_paths:
        raise RedactionError("ledger output must not overwrite the SQLite database or its WAL files")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(text)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        # A same-directory hard link publishes atomically and fails if the
        # destination exists, including if another process creates it now.
        os.link(temporary_path, path)
        temporary_path.unlink()
    except FileExistsError as exc:
        raise RedactionError("ledger output already exists; refusing to overwrite it") from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return len(text.splitlines())


def replay_redaction_ledger(
    connection: sqlite3.Connection,
    settings: Settings,
    ledger_text: str,
    replayed_by: str,
    *,
    clock: Clock | None = None,
) -> LedgerReplayResult:
    """Validate the full ledger, then idempotently apply its redactions to this DB."""
    replayed_by = _validate_operator(replayed_by, "replayed_by")
    if len(ledger_text.encode("utf-8")) > _LEDGER_MAX_BYTES:
        raise RedactionError("ledger exceeds the maximum supported size")
    if connection.in_transaction:
        raise RedactionError("ledger replay requires a connection with no open transaction")

    records: list[dict[str, Any]] = []
    previous = _ZERO_HASH
    seen_ids: set[str] = set()
    lines = ledger_text.splitlines()
    if len(lines) > _LEDGER_MAX_ENTRIES:
        raise RedactionError("ledger exceeds the maximum supported entry count")
    required = {
        "version", "sequence", "redaction_id", "namespace_sha256",
        "target_kind", "target_id", "target_ids", "reason_code",
        "requested_by_sha256", "approved_by_sha256", "created_at",
        "approved_at", "completed_at", "plan_sha256", "previous_sha256",
        "entry_sha256",
    }
    for sequence, line in enumerate(lines, start=1):
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RedactionError("ledger contains invalid JSON") from exc
        if not isinstance(entry, dict) or set(entry) != required:
            raise RedactionError("ledger entry has an unexpected shape")
        if (
            type(entry["version"]) is not int
            or type(entry["sequence"]) is not int
            or entry["version"] != 1
            or entry["sequence"] != sequence
        ):
            raise RedactionError("ledger version or sequence is invalid")
        if entry["previous_sha256"] != previous:
            raise RedactionError("ledger hash chain is broken")
        body = {key: value for key, value in entry.items() if key != "entry_sha256"}
        digest = hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()
        if digest != entry["entry_sha256"]:
            raise RedactionError("ledger entry hash does not match its content")
        if (
            not isinstance(entry["redaction_id"], str)
            or not _OPERATOR_RE.fullmatch(entry["redaction_id"])
        ):
            raise RedactionError("ledger redaction ID is invalid")
        if entry["redaction_id"] in seen_ids:
            raise RedactionError("ledger contains a duplicate redaction ID")
        if entry["namespace_sha256"] != hashlib.sha256(settings.namespace.encode("utf-8")).hexdigest():
            raise RedactionError("ledger namespace does not match the active namespace")
        if (
            not isinstance(entry["target_kind"], str)
            or entry["target_kind"] not in {"episode", "source", "origin", "entity"}
        ):
            raise RedactionError("ledger contains an unsupported target kind")
        if (
            not isinstance(entry["reason_code"], str)
            or entry["reason_code"] not in {"subject_request", "entered_in_error", "legal", "retention"}
        ):
            raise RedactionError("ledger contains an unsupported reason code")
        if (
            not isinstance(entry["target_id"], str)
            or not _OPERATOR_RE.fullmatch(entry["target_id"])
            or not isinstance(entry["target_ids"], list)
            or not entry["target_ids"]
        ):
            raise RedactionError("ledger target identity list is invalid")
        if len(entry["target_ids"]) > _IDENTITY_LIMIT:
            raise RedactionError("ledger target identity list exceeds the supported limit")
        if any(
            not isinstance(item, str) or not _OPERATOR_RE.fullmatch(item)
            for item in entry["target_ids"]
        ):
            raise RedactionError("ledger target identity list is invalid")
        if entry["target_ids"] != sorted(set(entry["target_ids"])):
            raise RedactionError("ledger target identity list must be unique and sorted")
        if entry["target_id"] not in entry["target_ids"]:
            raise RedactionError("ledger target identity list omits its primary target")
        if entry["target_kind"] != "entity" and entry["target_ids"] != [entry["target_id"]]:
            raise RedactionError("non-entity ledger entries must have exactly one target ID")
        hash_fields = (
            "namespace_sha256", "requested_by_sha256", "approved_by_sha256",
            "plan_sha256", "previous_sha256", "entry_sha256",
        )
        if any(
            not isinstance(entry[field], str) or not re.fullmatch(r"[0-9a-f]{64}", entry[field])
            for field in hash_fields
        ):
            raise RedactionError("ledger contains a malformed hash")
        if entry["requested_by_sha256"] == entry["approved_by_sha256"]:
            raise RedactionError("ledger does not contain two distinct operators")
        timestamps: list[datetime] = []
        for field in ("created_at", "approved_at", "completed_at"):
            value = entry[field]
            if not isinstance(value, str):
                raise RedactionError("ledger timestamp is invalid")
            try:
                parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError as exc:
                raise RedactionError("ledger timestamp is invalid") from exc
            if parsed.tzinfo is None or parsed.utcoffset() is None:
                raise RedactionError("ledger timestamp must include a timezone")
            timestamps.append(parsed.astimezone(UTC))
        if timestamps != sorted(timestamps):
            raise RedactionError("ledger timestamps are out of order")
        seen_ids.add(str(entry["redaction_id"]))
        records.append(entry)
        previous = digest

    connection.execute("BEGIN IMMEDIATE")
    try:
        replayed = already_present = target_absent = 0
        replay_ids: list[str] = []
        for entry in records:
            redaction_id = str(entry["redaction_id"])
            existing = connection.execute(
                "SELECT 1 FROM redactions WHERE id = ? AND namespace = ?",
                (redaction_id, settings.namespace),
            ).fetchone()
            if existing is not None:
                existing_detail = connection.execute(
                    """SELECT status, target_kind, target_id, target_ids_json, reason_code,
                              plan_sha256, replay_of_entry_sha256
                       FROM redactions WHERE id = ? AND namespace = ?""",
                    (redaction_id, settings.namespace),
                ).fetchone()
                existing_targets = json.loads(str(existing_detail["target_ids_json"]))
                is_original_entry = (
                    existing_detail["replay_of_entry_sha256"] is None
                    and str(existing_detail["plan_sha256"]) == str(entry["plan_sha256"])
                )
                is_replayed_entry = (
                    existing_detail["replay_of_entry_sha256"] == entry["entry_sha256"]
                )
                if (
                    str(existing_detail["status"]) == "completed"
                    and str(existing_detail["target_kind"]) == str(entry["target_kind"])
                    and str(existing_detail["target_id"]) == str(entry["target_id"])
                    and existing_targets == entry["target_ids"]
                    and str(existing_detail["reason_code"]) == str(entry["reason_code"])
                    and (is_original_entry or is_replayed_entry)
                ):
                    already_present += 1
                    replay_ids.append(redaction_id)
                    continue
                raise RedactionError("ledger redaction ID conflicts with an existing record")

            kind = cast(TargetKind, str(entry["target_kind"]))
            target_id = str(entry["target_id"])
            target_ids = tuple(str(item) for item in entry["target_ids"])
            if kind == "episode":
                present = connection.execute(
                    "SELECT 1 FROM episodes WHERE id = ? AND namespace = ? AND redaction_id IS NULL",
                    (target_id, settings.namespace),
                ).fetchone() is not None
            elif kind == "source":
                present = connection.execute(
                    "SELECT 1 FROM sources WHERE id = ? AND namespace = ? AND redaction_id IS NULL",
                    (target_id, settings.namespace),
                ).fetchone() is not None
            elif kind == "origin":
                present = connection.execute(
                    "SELECT 1 FROM origins WHERE id = ? AND namespace = ? AND redaction_id IS NULL",
                    (target_id, settings.namespace),
                ).fetchone() is not None
            else:
                placeholders, params = _in_clause(target_ids)
                present = bool(_select_ids(
                    connection,
                    f"SELECT id FROM entities WHERE namespace = ? AND id IN ({placeholders})",
                    (settings.namespace, *params),
                ))
            if not present:
                target_absent += 1
                continue

            plan = plan_redaction(
                connection,
                settings,
                kind,
                target_id,
                cast(ReasonCode, str(entry["reason_code"])),
                f"ledger-request:{str(entry['requested_by_sha256'])[:32]}",
                clock=clock,
                redaction_id=redaction_id,
                forced_target_ids=target_ids,
                replay_of_entry_sha256=str(entry["entry_sha256"]),
            )
            execute_redaction(
                connection,
                settings,
                plan.redaction_id,
                plan.plan_sha256,
                f"ledger-replay:{hashlib.sha256(replayed_by.encode('utf-8')).hexdigest()[:32]}",
                clock=clock,
            )
            replayed += 1
            replay_ids.append(redaction_id)


        from memora.storage.integrity import check_database

        report = check_database(connection)
        if not report.ok:
            raise RedactionError("post-replay integrity check failed: " + ",".join(report.problems))
        connection.commit()
    except Exception:
        if connection.in_transaction:
            connection.rollback()
        raise

    scrub_pending = tuple(
        redaction_id
        for redaction_id in replay_ids
        if finalize_redaction_scrub(connection, settings, redaction_id, clock=clock) is None
    )
    return LedgerReplayResult(
        len(records), replayed, already_present, target_absent, tuple(replay_ids), scrub_pending
    )
