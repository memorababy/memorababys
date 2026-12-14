-- MEMORA v0 foundation schema. All stored examples must be synthetic.
-- Connection PRAGMAs are configured by memora.storage.db.connect().

CREATE TABLE redactions (
  id            TEXT PRIMARY KEY,
  namespace     TEXT NOT NULL,
  target_kind   TEXT NOT NULL CHECK (target_kind IN ('episode', 'source', 'origin', 'entity')),
  target_id     TEXT NOT NULL,
  reason_code   TEXT NOT NULL CHECK (reason_code IN ('subject_request', 'entered_in_error', 'legal', 'retention')),
  requested_by  TEXT NOT NULL,
  plan_sha256   TEXT NOT NULL,
  status        TEXT NOT NULL CHECK (status IN ('planned', 'executing', 'completed', 'cancelled')),
  created_at    TEXT NOT NULL,
  completed_at  TEXT,
  scrubbed_at   TEXT
) STRICT;

CREATE TABLE redaction_items (
  redaction_id  TEXT NOT NULL REFERENCES redactions(id),
  table_name    TEXT NOT NULL,
  row_id        TEXT NOT NULL,
  PRIMARY KEY (redaction_id, table_name, row_id)
) STRICT, WITHOUT ROWID;
CREATE INDEX ix_redaction_items_row ON redaction_items (table_name, row_id);

CREATE VIEW approved_removals AS
  SELECT i.table_name, i.row_id, i.redaction_id
  FROM redaction_items i JOIN redactions r ON r.id = i.redaction_id
  WHERE r.status = 'executing';

CREATE TABLE sources (
  id            TEXT PRIMARY KEY,
  namespace     TEXT NOT NULL,
  kind          TEXT NOT NULL,
  external_ref  TEXT,
  name          TEXT,
  reliability   TEXT NOT NULL DEFAULT 'unknown'
                CHECK (reliability IN ('unknown', 'low', 'medium', 'high')),
  metadata_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(metadata_json)),
  created_at    TEXT NOT NULL,
  redaction_id  TEXT REFERENCES redactions(id),
  UNIQUE (namespace, kind, external_ref)
) STRICT;
CREATE INDEX ix_sources_namespace ON sources (namespace, kind);

CREATE TABLE origins (
  id           TEXT PRIMARY KEY,
  namespace    TEXT NOT NULL,
  external_ref TEXT,
  created_at   TEXT NOT NULL,
  redaction_id TEXT REFERENCES redactions(id),
  UNIQUE (namespace, external_ref)
) STRICT;

-- Every independence assertion is an append-only decision. The latest decision
-- is the current caller-provided status; MEMORA does not verify it.
CREATE TABLE origin_decisions (
  id            TEXT PRIMARY KEY,
  origin_id     TEXT NOT NULL REFERENCES origins(id),
  independence  TEXT NOT NULL CHECK (independence IN ('confirmed', 'unconfirmed')),
  decided_by    TEXT NOT NULL,
  basis         TEXT NOT NULL DEFAULT 'caller_assertion',
  created_at    TEXT NOT NULL
) STRICT;
CREATE INDEX ix_origin_decisions_latest ON origin_decisions (origin_id, created_at, id);

CREATE VIEW current_origin_independence AS
  SELECT d.origin_id, d.independence, d.decided_by, d.basis, d.created_at
  FROM origin_decisions d
  WHERE d.id = (
    SELECT latest.id FROM origin_decisions latest
    WHERE latest.origin_id = d.origin_id
    ORDER BY latest.created_at DESC, latest.id DESC LIMIT 1
  );

CREATE TABLE origin_links (
  id         TEXT PRIMARY KEY,
  origin_a   TEXT NOT NULL REFERENCES origins(id),
  origin_b   TEXT NOT NULL REFERENCES origins(id),
  kind       TEXT NOT NULL CHECK (kind IN ('same_as', 'copied_from')),
  decided_by TEXT NOT NULL,
  created_at TEXT NOT NULL,
  CHECK (origin_a <> origin_b)
) STRICT;
CREATE INDEX ix_origin_links_a ON origin_links (origin_a);
CREATE INDEX ix_origin_links_b ON origin_links (origin_b);

CREATE TABLE episodes (
  id                     TEXT PRIMARY KEY,
  namespace              TEXT NOT NULL,
  source_id              TEXT NOT NULL REFERENCES sources(id),
  origin_id              TEXT NOT NULL REFERENCES origins(id),
  speaker_entity_id      TEXT REFERENCES entities(id),
  content                TEXT,
  content_sha256         TEXT,
  language               TEXT,
  data_class             TEXT NOT NULL CHECK (data_class IN ('synthetic', 'real')),
  occurred_at            TEXT,
  ingested_at            TEXT NOT NULL,
  idempotency_key_sha256 TEXT,
  metadata_json          TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(metadata_json)),
  redaction_id           TEXT REFERENCES redactions(id),
  UNIQUE (namespace, idempotency_key_sha256),
  CHECK ((content IS NULL) = (redaction_id IS NOT NULL)),
  CHECK ((content IS NULL) = (content_sha256 IS NULL))
) STRICT;
CREATE INDEX ix_episodes_time ON episodes (namespace, occurred_at);
CREATE INDEX ix_episodes_hash ON episodes (namespace, content_sha256);

CREATE TABLE extraction_runs (
  id                TEXT PRIMARY KEY,
  episode_id        TEXT NOT NULL REFERENCES episodes(id),
  extractor_name    TEXT NOT NULL,
  extractor_version TEXT NOT NULL,
  origin            TEXT NOT NULL CHECK (origin IN ('server', 'client')),
  status            TEXT NOT NULL CHECK (status IN ('queued', 'completed', 'failed', 'skipped')),
  created_at        TEXT NOT NULL,
  finished_at       TEXT,
  stats_json        TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(stats_json)),
  error_code        TEXT
) STRICT;
CREATE INDEX ix_runs_status ON extraction_runs (status);

CREATE TABLE entities (
  id             TEXT PRIMARY KEY,
  namespace      TEXT NOT NULL,
  type           TEXT NOT NULL,
  created_run_id TEXT REFERENCES extraction_runs(id),
  created_at     TEXT NOT NULL
) STRICT;
CREATE INDEX ix_entities_type ON entities (namespace, type);

CREATE TABLE segments (
  id         TEXT PRIMARY KEY,
  episode_id TEXT NOT NULL REFERENCES episodes(id),
  idx        INTEGER NOT NULL,
  start_char INTEGER NOT NULL,
  end_char   INTEGER NOT NULL,
  text       TEXT NOT NULL,
  UNIQUE (episode_id, idx),
  CHECK (start_char >= 0 AND end_char > start_char)
) STRICT;

CREATE TABLE entity_names (
  id        TEXT PRIMARY KEY,
  entity_id TEXT NOT NULL REFERENCES entities(id),
  episode_id TEXT NOT NULL REFERENCES episodes(id),
  name      TEXT NOT NULL,
  name_norm TEXT NOT NULL,
  UNIQUE (entity_id, episode_id, name_norm)
) STRICT;
CREATE INDEX ix_names_norm ON entity_names (name_norm);

CREATE TABLE entity_identifiers (
  id         TEXT PRIMARY KEY,
  namespace  TEXT NOT NULL,
  scheme     TEXT NOT NULL,
  value      TEXT NOT NULL,
  entity_id  TEXT NOT NULL REFERENCES entities(id),
  episode_id TEXT NOT NULL REFERENCES episodes(id),
  UNIQUE (namespace, scheme, value, episode_id)
) STRICT;
CREATE INDEX ix_identifiers_lookup ON entity_identifiers (namespace, scheme, value);

CREATE TABLE entity_links (
  id         TEXT PRIMARY KEY,
  entity_a   TEXT NOT NULL REFERENCES entities(id),
  entity_b   TEXT NOT NULL REFERENCES entities(id),
  kind       TEXT NOT NULL CHECK (kind IN ('same_as', 'different_from')),
  decided_by TEXT NOT NULL,
  created_at TEXT NOT NULL,
  CHECK (entity_a <> entity_b)
) STRICT;
CREATE INDEX ix_entity_links_pair ON entity_links (entity_a, entity_b, created_at);

CREATE TABLE mentions (
  id                    TEXT PRIMARY KEY,
  episode_id            TEXT NOT NULL REFERENCES episodes(id),
  run_id                TEXT NOT NULL REFERENCES extraction_runs(id),
  start_char            INTEGER NOT NULL,
  end_char              INTEGER NOT NULL,
  surface               TEXT NOT NULL,
  entity_id             TEXT REFERENCES entities(id),
  resolution_method     TEXT CHECK (resolution_method IN ('caller_entity_id', 'caller_identifier', 'new_entity')),
  extraction_confidence REAL NOT NULL CHECK (extraction_confidence BETWEEN 0 AND 1),
  CHECK (end_char > start_char)
) STRICT;
CREATE INDEX ix_mentions_episode ON mentions (episode_id);
CREATE INDEX ix_mentions_entity ON mentions (entity_id);

CREATE TABLE predicates (
  id          TEXT PRIMARY KEY CHECK (length(id) BETWEEN 1 AND 64 AND id NOT GLOB '*[^a-z0-9_]*'),
  label       TEXT NOT NULL,
  object_kind TEXT NOT NULL CHECK (object_kind IN ('entity', 'literal')),
  cardinality TEXT NOT NULL CHECK (cardinality IN ('single', 'multi')),
  registered  INTEGER NOT NULL DEFAULT 1 CHECK (registered IN (0, 1))
) STRICT;

CREATE TABLE claims (
  id                   TEXT PRIMARY KEY,
  namespace            TEXT NOT NULL,
  subject_id           TEXT NOT NULL REFERENCES entities(id),
  predicate_id         TEXT NOT NULL REFERENCES predicates(id),
  object_entity_id     TEXT REFERENCES entities(id),
  object_literal_json  TEXT CHECK (object_literal_json IS NULL OR json_valid(object_literal_json)),
  polarity             TEXT NOT NULL DEFAULT 'affirmed' CHECK (polarity IN ('affirmed', 'negated')),
  valid_from           TEXT,
  valid_from_precision TEXT,
  valid_to             TEXT,
  valid_to_precision   TEXT,
  claim_key            TEXT NOT NULL,
  created_run_id       TEXT REFERENCES extraction_runs(id),
  created_at           TEXT NOT NULL,
  CHECK ((object_entity_id IS NULL) <> (object_literal_json IS NULL)),
  UNIQUE (namespace, claim_key)
) STRICT;
CREATE INDEX ix_claims_subject ON claims (namespace, subject_id);
CREATE INDEX ix_claims_object ON claims (namespace, object_entity_id);
CREATE INDEX ix_claims_pred ON claims (namespace, predicate_id);

CREATE TABLE claim_evidence (
  id                    TEXT PRIMARY KEY,
  claim_id              TEXT NOT NULL REFERENCES claims(id),
  episode_id            TEXT NOT NULL REFERENCES episodes(id),
  run_id                TEXT NOT NULL REFERENCES extraction_runs(id),
  origin_id             TEXT NOT NULL REFERENCES origins(id),
  start_char            INTEGER NOT NULL,
  end_char              INTEGER NOT NULL,
  quote                 TEXT NOT NULL,
  mode                  TEXT NOT NULL CHECK (mode IN ('stated', 'reported', 'believed', 'hypothetical', 'inferred')),
  hedged                INTEGER NOT NULL DEFAULT 0 CHECK (hedged IN (0, 1)),
  source_reliability    TEXT NOT NULL CHECK (source_reliability IN ('unknown', 'low', 'medium', 'high')),
  extraction_confidence REAL NOT NULL CHECK (extraction_confidence BETWEEN 0 AND 1),
  time_notes_json       TEXT CHECK (time_notes_json IS NULL OR json_valid(time_notes_json)),
  recorded_at           TEXT NOT NULL,
  CHECK (end_char > start_char)
) STRICT;
CREATE INDEX ix_evidence_claim ON claim_evidence (claim_id);
CREATE INDEX ix_evidence_episode ON claim_evidence (episode_id);

CREATE TABLE evidence_attributions (
  evidence_id TEXT NOT NULL REFERENCES claim_evidence(id),
  position    INTEGER NOT NULL CHECK (position >= 0),
  entity_id   TEXT REFERENCES entities(id),
  act         TEXT NOT NULL CHECK (act IN ('said', 'believes', 'supposes')),
  PRIMARY KEY (evidence_id, position)
) STRICT, WITHOUT ROWID;
CREATE INDEX ix_attr_entity ON evidence_attributions (entity_id);

CREATE TABLE claim_links (
  id            TEXT PRIMARY KEY,
  from_claim_id TEXT NOT NULL REFERENCES claims(id),
  to_claim_id   TEXT NOT NULL REFERENCES claims(id),
  kind          TEXT NOT NULL CHECK (kind IN ('supersedes', 'derived_from')),
  basis         TEXT NOT NULL,
  evidence_id   TEXT REFERENCES claim_evidence(id),
  run_id        TEXT REFERENCES extraction_runs(id),
  created_at    TEXT NOT NULL,
  CHECK (from_claim_id <> to_claim_id),
  CHECK (kind <> 'supersedes' OR evidence_id IS NOT NULL)
) STRICT;
CREATE INDEX ix_links_from ON claim_links (from_claim_id, kind);
CREATE INDEX ix_links_to ON claim_links (to_claim_id, kind);

CREATE VIRTUAL TABLE segments_fts USING fts5(
  text, segment_id UNINDEXED, namespace UNINDEXED,
  tokenize = 'unicode61 remove_diacritics 2'
);
CREATE VIRTUAL TABLE claims_fts USING fts5(
  rendering, claim_id UNINDEXED, namespace UNINDEXED,
  tokenize = 'unicode61 remove_diacritics 2'
);

-- Real data is refused in v0. Removing this requires a reviewed migration.
CREATE TRIGGER episodes_synthetic_only
BEFORE INSERT ON episodes WHEN NEW.data_class <> 'synthetic'
BEGIN SELECT RAISE(ABORT, 'this database accepts synthetic data only'); END;

CREATE TRIGGER identifiers_one_entity
BEFORE INSERT ON entity_identifiers
WHEN EXISTS (
  SELECT 1 FROM entity_identifiers
  WHERE namespace = NEW.namespace AND scheme = NEW.scheme AND value = NEW.value
    AND entity_id <> NEW.entity_id
)
BEGIN SELECT RAISE(ABORT, 'identifier already belongs to another entity'); END;

CREATE TRIGGER redactions_start
BEFORE INSERT ON redactions WHEN NEW.status <> 'planned'
BEGIN SELECT RAISE(ABORT, 'a redaction starts as a plan'); END;
CREATE TRIGGER redactions_steps
BEFORE UPDATE ON redactions
WHEN NEW.id <> OLD.id OR NEW.namespace <> OLD.namespace OR NEW.plan_sha256 <> OLD.plan_sha256
  OR NEW.target_kind <> OLD.target_kind OR NEW.target_id <> OLD.target_id
  OR NEW.requested_by <> OLD.requested_by OR NEW.reason_code <> OLD.reason_code
  OR NOT (
    (OLD.status = 'planned' AND NEW.status IN ('executing', 'cancelled')) OR
    (OLD.status = 'executing' AND NEW.status = 'completed') OR
    (OLD.status = 'completed' AND NEW.status = 'completed' AND OLD.scrubbed_at IS NULL)
  )
BEGIN SELECT RAISE(ABORT, 'invalid redaction step'); END;
CREATE TRIGGER redactions_keep
BEFORE DELETE ON redactions
BEGIN SELECT RAISE(ABORT, 'the redaction record is permanent'); END;
CREATE TRIGGER redaction_items_frozen
BEFORE INSERT ON redaction_items
WHEN (SELECT status FROM redactions WHERE id = NEW.redaction_id) IS NOT 'planned'
BEGIN SELECT RAISE(ABORT, 'a plan cannot grow once it starts'); END;
CREATE TRIGGER redaction_items_no_update
BEFORE UPDATE ON redaction_items
BEGIN SELECT RAISE(ABORT, 'plan items are immutable'); END;
CREATE TRIGGER redaction_items_no_delete
BEFORE DELETE ON redaction_items
BEGIN SELECT RAISE(ABORT, 'plan items are permanent'); END;

-- Source PII can only be cleared by an explicitly approved source redaction.
CREATE TRIGGER sources_no_insert_as_redacted
BEFORE INSERT ON sources WHEN NEW.redaction_id IS NOT NULL
BEGIN SELECT RAISE(ABORT, 'a source must start unredacted'); END;
CREATE TRIGGER sources_no_update
BEFORE UPDATE ON sources
WHEN NOT (
  NEW.id = OLD.id AND NEW.namespace = OLD.namespace AND NEW.kind = OLD.kind
  AND NEW.created_at = OLD.created_at AND NEW.name IS NULL AND NEW.external_ref IS NULL
  AND NEW.metadata_json = '{}' AND NEW.reliability = 'unknown'
  AND OLD.redaction_id IS NULL AND NEW.redaction_id IS NOT NULL
  AND EXISTS (SELECT 1 FROM approved_removals
              WHERE table_name = 'sources' AND row_id = OLD.id AND redaction_id = NEW.redaction_id)
)
BEGIN SELECT RAISE(ABORT, 'sources are immutable outside an approved redaction'); END;
CREATE TRIGGER sources_no_delete
BEFORE DELETE ON sources
BEGIN SELECT RAISE(ABORT, 'sources cannot be deleted'); END;

-- An origin's external reference can only be cleared by an approved redaction.
CREATE TRIGGER origins_no_insert_as_redacted
BEFORE INSERT ON origins WHEN NEW.redaction_id IS NOT NULL
BEGIN SELECT RAISE(ABORT, 'an origin must start unredacted'); END;
CREATE TRIGGER origins_no_update
BEFORE UPDATE ON origins
WHEN NOT (
  NEW.id = OLD.id AND NEW.namespace = OLD.namespace AND NEW.created_at = OLD.created_at
  AND NEW.external_ref IS NULL AND OLD.redaction_id IS NULL AND NEW.redaction_id IS NOT NULL
  AND EXISTS (SELECT 1 FROM approved_removals
              WHERE table_name = 'origins' AND row_id = OLD.id AND redaction_id = NEW.redaction_id)
)
BEGIN SELECT RAISE(ABORT, 'origins are immutable outside an approved redaction'); END;
CREATE TRIGGER origins_no_delete
BEFORE DELETE ON origins
BEGIN SELECT RAISE(ABORT, 'origins cannot be deleted'); END;

CREATE TRIGGER origin_decisions_no_update
BEFORE UPDATE ON origin_decisions
BEGIN SELECT RAISE(ABORT, 'origin decisions are append-only'); END;
CREATE TRIGGER origin_decisions_no_delete
BEFORE DELETE ON origin_decisions
WHEN NOT EXISTS (SELECT 1 FROM approved_removals
                 WHERE table_name = 'origin_decisions' AND row_id = OLD.id)
BEGIN SELECT RAISE(ABORT, 'origin decisions require an approved redaction'); END;
CREATE TRIGGER origin_decisions_no_insert_after_redaction
BEFORE INSERT ON origin_decisions
WHEN (SELECT redaction_id FROM origins WHERE id = NEW.origin_id) IS NOT NULL
BEGIN SELECT RAISE(ABORT, 'cannot decide independence for a redacted origin'); END;

CREATE TRIGGER origin_links_no_update
BEFORE UPDATE ON origin_links
BEGIN SELECT RAISE(ABORT, 'origin links are immutable'); END;
CREATE TRIGGER origin_links_no_delete
BEFORE DELETE ON origin_links
WHEN NOT EXISTS (SELECT 1 FROM approved_removals
                 WHERE table_name = 'origin_links' AND row_id = OLD.id)
BEGIN SELECT RAISE(ABORT, 'origin links require an approved redaction'); END;

-- Episodes must start with content. The only path to a tombstone is approved redaction.
CREATE TRIGGER episodes_must_start_unredacted
BEFORE INSERT ON episodes WHEN NEW.content IS NULL OR NEW.redaction_id IS NOT NULL
BEGIN SELECT RAISE(ABORT, 'an episode must start with content'); END;

-- Episodes are never deleted. The only permitted update removes content under redaction.
CREATE TRIGGER episodes_no_delete
BEFORE DELETE ON episodes
BEGIN SELECT RAISE(ABORT, 'episodes cannot be deleted'); END;
CREATE TRIGGER episodes_no_update
BEFORE UPDATE ON episodes
WHEN NOT (
  NEW.id = OLD.id AND NEW.namespace = OLD.namespace AND NEW.source_id = OLD.source_id
  AND NEW.origin_id = OLD.origin_id AND NEW.data_class = OLD.data_class
  AND NEW.ingested_at = OLD.ingested_at
  AND NEW.idempotency_key_sha256 IS OLD.idempotency_key_sha256
  AND NEW.content IS NULL AND NEW.content_sha256 IS NULL AND NEW.speaker_entity_id IS NULL
  AND NEW.language IS NULL AND NEW.occurred_at IS NULL AND NEW.metadata_json = '{}'
  AND OLD.redaction_id IS NULL AND NEW.redaction_id IS NOT NULL
  AND EXISTS (SELECT 1 FROM approved_removals
              WHERE table_name = 'episodes' AND row_id = OLD.id AND redaction_id = NEW.redaction_id)
)
BEGIN SELECT RAISE(ABORT, 'episodes are immutable outside an approved redaction'); END;

CREATE TRIGGER extraction_runs_no_update
BEFORE UPDATE ON extraction_runs
WHEN NOT (
  NEW.id = OLD.id AND NEW.episode_id = OLD.episode_id
  AND NEW.extractor_name = OLD.extractor_name AND NEW.extractor_version = OLD.extractor_version
  AND NEW.origin = OLD.origin AND NEW.created_at = OLD.created_at
  AND OLD.status = 'queued' AND NEW.status IN ('completed', 'failed', 'skipped')
)
BEGIN SELECT RAISE(ABORT, 'invalid extraction run update'); END;
CREATE TRIGGER extraction_runs_no_delete
BEFORE DELETE ON extraction_runs
WHEN NOT EXISTS (SELECT 1 FROM approved_removals
                 WHERE table_name = 'extraction_runs' AND row_id = OLD.id)
BEGIN SELECT RAISE(ABORT, 'extraction runs require an approved redaction'); END;

CREATE TRIGGER segments_no_update
BEFORE UPDATE ON segments
BEGIN SELECT RAISE(ABORT, 'segments are immutable'); END;
CREATE TRIGGER segments_no_delete
BEFORE DELETE ON segments
WHEN NOT EXISTS (SELECT 1 FROM approved_removals WHERE table_name = 'segments' AND row_id = OLD.id)
BEGIN SELECT RAISE(ABORT, 'segments require an approved redaction'); END;

CREATE TRIGGER entities_no_update
BEFORE UPDATE ON entities
BEGIN SELECT RAISE(ABORT, 'entities are immutable'); END;
CREATE TRIGGER entities_no_delete
BEFORE DELETE ON entities
WHEN NOT EXISTS (SELECT 1 FROM approved_removals WHERE table_name = 'entities' AND row_id = OLD.id)
BEGIN SELECT RAISE(ABORT, 'entities require an approved redaction'); END;

CREATE TRIGGER names_no_update
BEFORE UPDATE ON entity_names
BEGIN SELECT RAISE(ABORT, 'entity names are immutable'); END;
CREATE TRIGGER names_no_delete
BEFORE DELETE ON entity_names
WHEN NOT EXISTS (SELECT 1 FROM approved_removals WHERE table_name = 'entity_names' AND row_id = OLD.id)
BEGIN SELECT RAISE(ABORT, 'entity names require an approved redaction'); END;

CREATE TRIGGER identifiers_no_update
BEFORE UPDATE ON entity_identifiers
BEGIN SELECT RAISE(ABORT, 'entity identifiers are immutable'); END;
CREATE TRIGGER identifiers_no_delete
BEFORE DELETE ON entity_identifiers
WHEN NOT EXISTS (SELECT 1 FROM approved_removals WHERE table_name = 'entity_identifiers' AND row_id = OLD.id)
BEGIN SELECT RAISE(ABORT, 'entity identifiers require an approved redaction'); END;

CREATE TRIGGER entity_links_no_update
BEFORE UPDATE ON entity_links
BEGIN SELECT RAISE(ABORT, 'entity links are immutable'); END;
CREATE TRIGGER entity_links_no_delete
BEFORE DELETE ON entity_links
WHEN NOT EXISTS (SELECT 1 FROM approved_removals WHERE table_name = 'entity_links' AND row_id = OLD.id)
BEGIN SELECT RAISE(ABORT, 'entity links require an approved redaction'); END;

CREATE TRIGGER mentions_no_update
BEFORE UPDATE ON mentions
BEGIN SELECT RAISE(ABORT, 'mentions are immutable'); END;
CREATE TRIGGER mentions_no_delete
BEFORE DELETE ON mentions
WHEN NOT EXISTS (SELECT 1 FROM approved_removals WHERE table_name = 'mentions' AND row_id = OLD.id)
BEGIN SELECT RAISE(ABORT, 'mentions require an approved redaction'); END;

CREATE TRIGGER predicates_no_delete
BEFORE DELETE ON predicates
WHEN OLD.registered = 1 OR NOT EXISTS (
  SELECT 1 FROM approved_removals WHERE table_name = 'predicates' AND row_id = OLD.id
)
BEGIN SELECT RAISE(ABORT, 'predicates require an approved redaction'); END;

CREATE TRIGGER claims_no_update
BEFORE UPDATE ON claims
BEGIN SELECT RAISE(ABORT, 'claims are immutable'); END;
CREATE TRIGGER claims_no_delete
BEFORE DELETE ON claims
WHEN NOT EXISTS (SELECT 1 FROM approved_removals WHERE table_name = 'claims' AND row_id = OLD.id)
BEGIN SELECT RAISE(ABORT, 'claims require an approved redaction'); END;

CREATE TRIGGER evidence_no_update
BEFORE UPDATE ON claim_evidence
BEGIN SELECT RAISE(ABORT, 'evidence is immutable'); END;
CREATE TRIGGER evidence_no_delete
BEFORE DELETE ON claim_evidence
WHEN NOT EXISTS (SELECT 1 FROM approved_removals WHERE table_name = 'claim_evidence' AND row_id = OLD.id)
BEGIN SELECT RAISE(ABORT, 'evidence requires an approved redaction'); END;

CREATE TRIGGER attributions_no_update
BEFORE UPDATE ON evidence_attributions
BEGIN SELECT RAISE(ABORT, 'attributions are immutable'); END;
CREATE TRIGGER attributions_no_delete
BEFORE DELETE ON evidence_attributions
WHEN NOT EXISTS (SELECT 1 FROM approved_removals
                 WHERE table_name = 'claim_evidence' AND row_id = OLD.evidence_id)
BEGIN SELECT RAISE(ABORT, 'attributions require an approved redaction'); END;

CREATE TRIGGER links_no_update
BEFORE UPDATE ON claim_links
BEGIN SELECT RAISE(ABORT, 'claim links are immutable'); END;
CREATE TRIGGER links_no_delete
BEFORE DELETE ON claim_links
WHEN NOT EXISTS (SELECT 1 FROM approved_removals WHERE table_name = 'claim_links' AND row_id = OLD.id)
BEGIN SELECT RAISE(ABORT, 'claim links require an approved redaction'); END;
