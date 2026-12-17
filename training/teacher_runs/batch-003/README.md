# GPT-6 teacher batch 003

This batch contains all 20 remaining training-split teacher annotations after
batches 001 and 002. It covers travel history, beliefs, location and
membership relations, employment, temporal boundaries, negative relations,
reported speech, conditional futures and multiple subjects.

The candidate file is generated from the source-only prompt contract. Every
entity mention and evidence span is grounded in the exact source text, with
zero-based Unicode code-point offsets and exclusive end positions. The
importer performs the final schema, attribution, source-hash and quote checks.

The output remains teacher-generated supervision, not a human-signed gold
label. It is not merged into the canonical seed file. See the parent training
README for the sequential import procedure.
