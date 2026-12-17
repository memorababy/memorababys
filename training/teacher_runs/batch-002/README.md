# GPT-6 teacher batch 002

This folder contains the next five manual GPT-6 candidate annotations from the
canonical synthetic training split. The prompt builder selects pending examples
in source-file order; `--offset 5 --limit 5` skips the first five pending train
examples covered by batch 001.

The batch covers:
- A temporal change in a negative/positive attribute across two years.
- A direct employment relation.
- A reported membership claim with an unknown original source and an identified reporter.
- Explicit negative experience/history.
- One shared organization relation applying to two distinct subjects.

`gpt6-candidates.jsonl` contains model-proposed annotations only. These rows
are **not reviewed, signed, accepted, or training eligible**. The batch does
not alter the canonical seed dataset.

To recreate the exact prompt manifest and import this response against the
unchanged canonical dataset:

```bash
memora teacher-data-prompt \
  --input training/seed/proposed.jsonl \
  --output artifacts/teacher/batch-002-manifest.json \
  --split train \
  --offset 5 \
  --limit 5

memora teacher-data-import \
  --input training/seed/proposed.jsonl \
  --manifest artifacts/teacher/batch-002-manifest.json \
  --candidates training/teacher_runs/batch-002/gpt6-candidates.jsonl \
  --output artifacts/teacher/batch-002-proposals.jsonl
```

The importer verifies the dataset digest, exact task identities, source hashes,
schema, references, predicate/object kinds, and evidence spans. It keeps every
imported row in `proposed` status. Use the independent signed reviewer workflow
for each row before any accepted-only export or training.
