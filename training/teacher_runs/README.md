# GPT-6 synthetic teacher run set

Five candidate batches cover the full 50-example synthetic corpus:

| Batch | Split | Records | Purpose |
|---|---:|---:|---|
| batch-001 | train | 5 | Basic assertions, negation, reported speech, hedging, same-name entities |
| batch-002 | train | 5 | Temporal change, employment, reported speech, negative history, multi-subject relation |
| batch-003 | train | 20 | Remaining training scenarios |
| batch-004 | validation | 10 | Held-out model selection / teacher-agreement measurement |
| batch-005 | test | 10 | Final held-out teacher-agreement measurement |

The candidate files are intentionally separate from `training/seed/proposed.jsonl`.
The importer keeps every row in `annotation_status=proposed` and
`review=null`. They are model-generated supervision, not human-signed gold
labels. A future student trained from these targets must be described as
distilled from GPT-6; validation/test results measure agreement with teacher
annotations, not objective factual accuracy.

The complete candidate set can be reproduced into one derived dataset by
running `import_all_batches.sh` from the repository root. The PR CI also runs
this script automatically, validates the cumulative dataset, exports train,
validation and test files, and uploads the folder as the
`gpt6-teacher-distillation-data` GitHub Actions artifact for that run. You do
not need to run the script manually to obtain the generated files. The script
builds each prompt manifest against the cumulative output of the previous
batch and uses the importer to preserve earlier rows. It writes only under
`artifacts/teacher/` and refuses to overwrite an existing output.

Do not commit derived imports, personal data or credentials. The synthetic
source corpus and teacher candidates are the committed reproducibility inputs.
