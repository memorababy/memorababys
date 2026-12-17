-- Associative claim links and an optional, rebuildable semantic index.
-- Embeddings are derived data. Their parent FK cascades make redaction remove them.
CREATE TABLE memory_associations (
  id          TEXT PRIMARY KEY,
  namespace   TEXT NOT NULL,
  claim_a     TEXT NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
  claim_b     TEXT NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
  kind        TEXT NOT NULL CHECK (kind IN ('shared_subject', 'shared_object', 'entity_bridge')),
  confidence  REAL NOT NULL CHECK (confidence BETWEEN 0.0 AND 1.0),
  basis       TEXT NOT NULL CHECK (basis IN ('same_subject', 'same_object_entity', 'subject_object_bridge')),
  run_id      TEXT REFERENCES extraction_runs(id) ON DELETE SET NULL,
  created_at  TEXT NOT NULL,
  CHECK (claim_a < claim_b),
  UNIQUE (namespace, claim_a, claim_b, kind)
) STRICT;
CREATE INDEX ix_memory_associations_a ON memory_associations (namespace, claim_a, created_at);
CREATE INDEX ix_memory_associations_b ON memory_associations (namespace, claim_b, created_at);

CREATE TABLE memory_embeddings (
  id          TEXT PRIMARY KEY,
  namespace   TEXT NOT NULL,
  model_id    TEXT NOT NULL,
  segment_id  TEXT REFERENCES segments(id) ON DELETE CASCADE,
  claim_id    TEXT REFERENCES claims(id) ON DELETE CASCADE,
  dimensions  INTEGER NOT NULL CHECK (dimensions BETWEEN 1 AND 4096),
  vector      BLOB NOT NULL,
  created_at  TEXT NOT NULL,
  CHECK ((segment_id IS NULL) <> (claim_id IS NULL)),
  CHECK (length(vector) = dimensions * 4)
) STRICT;
CREATE UNIQUE INDEX ux_memory_embeddings_segment_model
  ON memory_embeddings (segment_id, model_id) WHERE segment_id IS NOT NULL;
CREATE UNIQUE INDEX ux_memory_embeddings_claim_model
  ON memory_embeddings (claim_id, model_id) WHERE claim_id IS NOT NULL;
CREATE INDEX ix_memory_embeddings_model
  ON memory_embeddings (namespace, model_id);

CREATE TABLE memory_embedding_buckets (
  embedding_id TEXT NOT NULL REFERENCES memory_embeddings(id) ON DELETE CASCADE,
  namespace    TEXT NOT NULL,
  model_id     TEXT NOT NULL,
  table_id     INTEGER NOT NULL CHECK (table_id BETWEEN 0 AND 7),
  bucket       INTEGER NOT NULL CHECK (bucket BETWEEN 0 AND 255),
  PRIMARY KEY (embedding_id, table_id)
) STRICT, WITHOUT ROWID;
CREATE INDEX ix_memory_embedding_bucket_lookup
  ON memory_embedding_buckets (namespace, model_id, table_id, bucket, embedding_id);
