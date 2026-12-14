-- Approved execution metadata and replay support for redaction plans.
ALTER TABLE redactions ADD COLUMN approved_by TEXT;
ALTER TABLE redactions ADD COLUMN approved_at TEXT;
ALTER TABLE redactions ADD COLUMN target_ids_json TEXT NOT NULL DEFAULT '[]'
  CHECK (json_valid(target_ids_json));
ALTER TABLE redactions ADD COLUMN replay_of_entry_sha256 TEXT;

DROP TRIGGER redactions_steps;
CREATE TRIGGER redactions_steps
BEFORE UPDATE ON redactions
WHEN NEW.id <> OLD.id OR NEW.namespace <> OLD.namespace
  OR NEW.plan_sha256 <> OLD.plan_sha256 OR NEW.target_kind <> OLD.target_kind
  OR NEW.target_id <> OLD.target_id OR NEW.reason_code <> OLD.reason_code
  OR NEW.requested_by <> OLD.requested_by OR NEW.created_at <> OLD.created_at
  OR NEW.target_ids_json <> OLD.target_ids_json
  OR NEW.replay_of_entry_sha256 IS NOT OLD.replay_of_entry_sha256
  OR NOT (
    (
      OLD.status = 'planned' AND NEW.status IN ('executing', 'cancelled')
      AND OLD.approved_by IS NULL AND OLD.approved_at IS NULL
      AND NEW.completed_at IS NULL AND NEW.scrubbed_at IS NULL
      AND (
        (NEW.status = 'cancelled' AND NEW.approved_by IS NULL AND NEW.approved_at IS NULL) OR
        (NEW.status = 'executing' AND NEW.approved_by IS NOT NULL AND NEW.approved_at IS NOT NULL)
      )
    ) OR
    (
      OLD.status = 'executing' AND NEW.status = 'completed'
      AND NEW.approved_by IS OLD.approved_by AND NEW.approved_at IS OLD.approved_at
      AND NEW.completed_at IS NOT NULL AND NEW.scrubbed_at IS NULL
    ) OR
    (
      OLD.status = 'completed' AND NEW.status = 'completed'
      AND OLD.scrubbed_at IS NULL AND NEW.scrubbed_at IS NOT NULL
      AND NEW.approved_by IS OLD.approved_by AND NEW.approved_at IS OLD.approved_at
      AND NEW.completed_at IS OLD.completed_at
    )
  )
BEGIN SELECT RAISE(ABORT, 'invalid redaction step'); END;

CREATE TRIGGER redactions_no_premature_approval
BEFORE INSERT ON redactions
WHEN NEW.status <> 'planned' OR NEW.approved_by IS NOT NULL OR NEW.approved_at IS NOT NULL
  OR NEW.completed_at IS NOT NULL OR NEW.scrubbed_at IS NOT NULL
BEGIN SELECT RAISE(ABORT, 'a redaction starts as an unapproved plan'); END;

DROP TRIGGER episodes_no_update;
CREATE TRIGGER episodes_no_update
BEFORE UPDATE ON episodes
WHEN NOT (
  NEW.id = OLD.id AND NEW.namespace = OLD.namespace AND NEW.source_id = OLD.source_id
  AND NEW.origin_id = OLD.origin_id AND NEW.data_class = OLD.data_class
  AND NEW.ingested_at = OLD.ingested_at
  AND NEW.content IS NULL AND NEW.content_sha256 IS NULL
  AND NEW.speaker_entity_id IS NULL AND NEW.language IS NULL
  AND NEW.occurred_at IS NULL AND NEW.idempotency_key_sha256 IS NULL
  AND NEW.metadata_json = '{}'
  AND OLD.redaction_id IS NULL AND NEW.redaction_id IS NOT NULL
  AND EXISTS (SELECT 1 FROM approved_removals
              WHERE table_name = 'episodes' AND row_id = OLD.id AND redaction_id = NEW.redaction_id)
)
BEGIN SELECT RAISE(ABORT, 'episodes are immutable outside an approved redaction'); END;

DROP TRIGGER entities_no_update;
CREATE TRIGGER entities_no_update
BEFORE UPDATE ON entities
WHEN NOT (
  NEW.id = OLD.id AND NEW.namespace = OLD.namespace AND NEW.type = OLD.type
  AND NEW.created_at = OLD.created_at AND OLD.created_run_id IS NOT NULL
  AND NEW.created_run_id IS NULL
  AND EXISTS (SELECT 1 FROM approved_removals
              WHERE table_name = 'entities_clear_run' AND row_id = OLD.id)
)
BEGIN SELECT RAISE(ABORT, 'entities are immutable outside an approved redaction'); END;

DROP TRIGGER claims_no_update;
CREATE TRIGGER claims_no_update
BEFORE UPDATE ON claims
WHEN NOT (
  NEW.id = OLD.id AND NEW.namespace = OLD.namespace
  AND NEW.subject_id = OLD.subject_id AND NEW.predicate_id = OLD.predicate_id
  AND NEW.object_entity_id IS OLD.object_entity_id
  AND NEW.object_literal_json IS OLD.object_literal_json
  AND NEW.polarity = OLD.polarity AND NEW.valid_from IS OLD.valid_from
  AND NEW.valid_from_precision IS OLD.valid_from_precision
  AND NEW.valid_to IS OLD.valid_to
  AND NEW.valid_to_precision IS OLD.valid_to_precision
  AND NEW.claim_key = OLD.claim_key AND NEW.created_at = OLD.created_at
  AND OLD.created_run_id IS NOT NULL AND NEW.created_run_id IS NULL
  AND EXISTS (SELECT 1 FROM approved_removals
              WHERE table_name = 'claims_clear_run' AND row_id = OLD.id)
)
BEGIN SELECT RAISE(ABORT, 'claims are immutable outside an approved redaction'); END;


-- The FTS5 special delete command is safest as a VALUES insert inside a trigger.
-- Recreate the alias-index delete trigger to avoid SQL logic errors during redaction.
DROP TRIGGER entity_names_fts_delete;
CREATE TRIGGER entity_names_fts_delete
AFTER DELETE ON entity_names
BEGIN
  DELETE FROM entity_names_fts WHERE rowid = OLD.rowid;
END;


CREATE TRIGGER redactions_two_person_approval
BEFORE UPDATE OF status, approved_by ON redactions
WHEN OLD.status = 'planned' AND NEW.status = 'executing'
  AND NEW.approved_by = OLD.requested_by
BEGIN SELECT RAISE(ABORT, 'redaction approver must differ from requester'); END;
