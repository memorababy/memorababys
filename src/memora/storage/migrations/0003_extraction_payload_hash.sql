-- Store a canonical digest for caller-supplied extraction payloads.
-- The digest makes an exact replay idempotent without conflating different outputs.
ALTER TABLE extraction_runs ADD COLUMN payload_sha256 TEXT;

CREATE UNIQUE INDEX ix_extraction_run_payload
ON extraction_runs (episode_id, extractor_name, extractor_version, payload_sha256)
WHERE payload_sha256 IS NOT NULL;

DROP TRIGGER extraction_runs_no_update;
CREATE TRIGGER extraction_runs_no_update
BEFORE UPDATE ON extraction_runs
WHEN NOT (
  NEW.id = OLD.id AND NEW.episode_id = OLD.episode_id
  AND NEW.extractor_name = OLD.extractor_name AND NEW.extractor_version = OLD.extractor_version
  AND NEW.origin = OLD.origin AND NEW.created_at = OLD.created_at
  AND NEW.payload_sha256 IS OLD.payload_sha256
  AND OLD.status = 'queued' AND NEW.status IN ('completed', 'failed', 'skipped')
)
BEGIN SELECT RAISE(ABORT, 'invalid extraction run update'); END;
