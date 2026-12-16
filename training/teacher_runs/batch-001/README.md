# GPT-6 teacher batch 001

This folder contains a first manual GPT-6 annotation batch against five
synthetic examples from the canonical training split.

- `gpt6-candidates.jsonl` is the model-generated candidate response.
- The batch covers direct assertion, negation, reported speech, hedging and
  two distinct people who share the same name.
- It has not been accepted, rejected or signed by a human reviewer.
- It is not a training export and must not be used to train a student model
  until independent review accepts the individual records.

To import the candidate response against the current canonical dataset, create
the prompt manifest from the exact current input file, then pass the manifest
and candidate JSONL to the importer:

```bash
memora teacher-data-prompt \
  --input training/seed/proposed.jsonl \
  --output artifacts/teacher/batch-001-manifest.json \
  --split train \
  --limit 5

memora teacher-data-import \
  --input training/seed/proposed.jsonl \
  --manifest artifacts/teacher/batch-001-manifest.json \
  --candidates training/teacher_runs/batch-001/gpt6-candidates.jsonl \
  --output artifacts/teacher/batch-001-proposals.jsonl
```

The generated proposal dataset remains pending. Use the existing signed human
review workflow before any accepted-only export or future training run.
