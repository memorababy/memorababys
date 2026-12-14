# Decision 0002: source metadata can only be cleared by redaction

A source may contain sensitive information in `name`, `external_ref` or `metadata_json`. SQLite triggers reject all ordinary updates and deletes. An approved redaction plan may clear those fields, reset reliability to `unknown`, and attach a redaction ID. The row remains as a minimal tombstone so other records can retain referential integrity.
