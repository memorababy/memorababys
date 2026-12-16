# Teacher-proposed dataset

This is MEMORA's single canonical **synthetic-only** teacher dataset. Its signed review and split-specific export are the only supported path from teacher proposals to model-ready records. The seed file contains 50 fictional proposals covering direct statements, employment, membership, location, event participation, negation, reported speech, ambiguous pronouns, hedging, jokes, same-name entities, historical changes, relative time, multiple subjects, beliefs, questions and hypotheticals. The split allocation is 30 train, 10 validation and 10 test examples; all remain pending review.

Every seed annotation is marked `proposed`. That status is deliberate: these are AI-generated proposals, not gold labels. A proposal becomes training-eligible only after a reviewer uses the interactive review command and signs the exact annotation with a private reviewer credential.

## Teacher/student roles

The teacher model proposes structured extractions; it does not approve its own labels. The reviewer inspects the original text and proposed extraction, then signs an explicit accept/reject decision. The future student model may train only from signed accepted `train` records. Use accepted `validation` records for model selection and reserve accepted `test` records for final evaluation. Never use the test split to tune prompts, thresholds or weights.

The current repository implements proposal validation, signed human review and safe export. It does **not** yet implement gradient training, choose a student architecture, download model weights or claim that MEMORA has learned from these examples. That work starts only after the reviewed dataset and an independent evaluation protocol justify it.

## Dataset format

Each JSONL line is one record with:

- `source_text`: invented text only; the exact original source.
- `source_sha256`: SHA-256 of the UTF-8 source text.
- `group_id`: groups paraphrases or variants of the same underlying scenario. A group must remain within one split.
- `split`: `train`, `validation`, or `test`. Keep the test split untouched until final evaluation.
- `teacher_id` and `teacher_version`: who proposed the annotation and the proposal format version.
- `annotation_status`: `proposed`, `accepted`, or `rejected`.
- `review`: reviewer ID, timezone-aware timestamp, optional note, and an HMAC-SHA256 signature.
- `extraction`: the same entity/claim shape used by MEMORA's external extractor interface.

All character offsets are zero-based Python Unicode character offsets and use an exclusive end index. Evidence quotes must match the source substring exactly. Entity references and attribution references must resolve inside the same example.

## Generate proposals with GPT

MEMORA can prepare a source-only prompt pack for ChatGPT and safely import its JSONL response. This is a manual teacher workflow: the CLI does not call the ChatGPT web interface, does not require an OpenAI API key, and does not treat the model's response as a reviewed label.

### First generated teacher batch

The first five training-split tasks now have a GPT-6 candidate response at
`training/teacher_runs/batch-001/gpt6-candidates.jsonl`. It covers a direct
statement, explicit negation, a reported-speech chain, a hedged future
possibility, and two distinct people who share the same name. The batch README
records its scope.

This file is a candidate response, not an accepted dataset. It has not been
reviewed or signed, and it is not eligible for training. A regression test
builds the prompt manifest from the current canonical seed file and runs this
exact candidate file through the importer; it verifies that all 50 records
remain proposals and that no training labels become eligible.

### Second generated teacher batch and pagination

The next five training examples are recorded in
`training/teacher_runs/batch-002/gpt6-candidates.jsonl`. This batch covers
temporal changes, employment, reported speech, negative experience and a
relation shared by two subjects. Its README contains exact regeneration and
import commands.

The prompt builder now accepts `--offset`, which skips pending proposals in
the requested split (not physical JSONL rows). Offsets are bounded to 0–10,000,
and the existing dataset digest and task/source binding still apply. For
example, after batch 001's first five pending train tasks, generate batch 002:

~~~bash
memora teacher-data-prompt \\
  --input training/seed/proposed.jsonl \\
  --output artifacts/teacher/batch-002-manifest.json \\
  --split train \\
  --offset 5 \\
  --limit 5

memora teacher-data-import \\
  --input training/seed/proposed.jsonl \\
  --manifest artifacts/teacher/batch-002-manifest.json \\
  --candidates training/teacher_runs/batch-002/gpt6-candidates.jsonl \\
  --output artifacts/teacher/batch-002-proposals.jsonl
~~~

Both generated batches remain candidate annotations. Neither changes the
canonical dataset or provides accepted training labels. Importing preserves
`proposed` status and `review=null`; the signed independent review process
remains mandatory.

Create a bounded prompt pack for the training partition:

~~~bash
memora teacher-data-prompt \
  --input training/seed/proposed.jsonl \
  --output artifacts/teacher/train-batch-001.json \
  --split train \
  --limit 10
~~~

Open the generated JSON file in ChatGPT and submit its contents as the prompt. The pack contains the fixed annotation instructions plus source text, example IDs, group IDs, split and source hashes. It deliberately omits the current extraction annotations so GPT does not merely copy the existing proposal. Ask GPT to return JSONL only, with one result per task and exactly these fields:

~~~json
{"example_id":"seed-001","source_sha256":"<sha256 from the prompt>","entities":[],"claims":[]}
~~~

Save the response as a plain UTF-8 .jsonl file without Markdown fences or commentary. Do not edit the source text, IDs, split assignments or hashes. Import the response into a new dataset file:

~~~bash
memora teacher-data-import \
  --input training/seed/proposed.jsonl \
  --manifest artifacts/teacher/train-batch-001.json \
  --candidates artifacts/teacher/train-batch-001.jsonl \
  --output artifacts/teacher/proposals-batch-001.jsonl
~~~

The importer verifies that the prompt manifest was created from the exact current input file; that every response row maps to exactly one prompted example; that source hashes and split/group identity are unchanged; and that every extraction passes MEMORA's Pydantic schema, reference, attribution and exact evidence-quote checks. Every prompt task must have exactly one response row. The importer refuses missing/duplicate/unknown examples, extra fields, stale manifests, malformed JSON, invalid offsets or quote mismatches. Output files are never overwritten.

Imported rows are stamped teacher_id=gpt-6 and teacher_version=gpt-6-prompt-v1, but remain annotation_status=proposed with review=null. The importer cannot mark records accepted or create reviewer signatures. Validate and then use the existing independent human review command:

~~~bash
memora teacher-data-validate --input artifacts/teacher/proposals-batch-001.jsonl
memora teacher-data-review \
  --input artifacts/teacher/proposals-batch-001.jsonl \
  --output artifacts/teacher/reviewed-batch-001.jsonl \
  --split train
~~~

The review command prompts for a private reviewer credential. Inspect every source and annotation; in particular, check entity mentions, subject identity, who said/believed/supposed the claim, polarity, time boundaries, hypothetical/reporting status, omissions and exact evidence. A valid schema or a second model's agreement is not proof of truth. Only a signed human acceptance can make a training example eligible.

The prompt pack is capped at 50 tasks and 5 MiB. Start with small batches (for example 5–10 examples) so the outputs remain inspectable. Do not prompt-tune against validation/test examples; use train for teacher iteration, validation for later model selection, and reserve test for final evaluation.

## Configure a reviewer credential

The local reviewer credential is not committed to GitHub. It is read from `MEMORA_DATASET_REVIEWER_TOKENS`, a strict JSON object mapping reviewer IDs to unique secrets of 32–512 characters:

```bash
export MEMORA_DATASET_REVIEWER_TOKENS='{"reviewer-1":"replace-with-a-long-random-private-secret"}'
```

Use a different, private secret for each reviewer. Do not put the secret in a dataset file, GitHub issue, commit, or chat message. Anyone with a reviewer secret can create signatures for that reviewer's ID.

## Review proposed annotations

```bash
memora teacher-data-review --input training/seed/proposed.jsonl --output training/seed/reviewed.jsonl
```

The command prompts for the reviewer secret without echoing it. It displays the exact source text and proposed extraction, then requires an explicit accept, reject, or skip decision for each proposed record. It writes a new output file atomically and leaves the original proposal file unchanged.

Use `--split` to review one partition at a time and `--limit` to cap the number of proposals shown in one session:

```bash
memora teacher-data-review --input training/seed/proposed.jsonl --output artifacts/review-validation.jsonl --split validation
memora teacher-data-review --input artifacts/review-validation.jsonl --output artifacts/review-train-batch-1.jsonl --split train --limit 10
```

The output contains the entire dataset, including untouched splits and proposals. For another session, use the previous output as the next input and choose a new output path; existing output files are never overwritten. Skipped proposals remain pending and will be shown again in a later session.

A signature binds the decision, reviewer ID, review timestamp, source text and hash, dataset split, teacher metadata, and complete extraction payload. Editing any of those fields after review invalidates the signature. To correct a label, edit a proposal first and then review/sign the corrected version.

## Validate

```bash
memora teacher-data-validate --input training/seed/proposed.jsonl
memora teacher-data-validate --input training/seed/reviewed.jsonl
```

The validator checks JSONL structure, source hashes, synthetic-only marking, exact evidence spans, entity/attribution references, duplicate source text, group-level split leakage, and review signatures. To verify accepted/rejected records, the reviewer credential map must be available in `MEMORA_DATASET_REVIEWER_TOKENS`.

Only signed, accepted records in the train split are training eligible. Signed, accepted validation/test records are evaluation-only. Proposed or rejected records are never eligible. A review signature proves possession of a configured secret, not that an annotation is objectively true or that the reviewer carefully inspected it. The person using the review command must compare the extraction with the original source and check speaker attribution, polarity, hedging, time, entity identity and omissions.

Never add private conversation logs, personal memory databases, API keys, reviewer secrets, bearer tokens or real personal data to this public repository. Keep private corpora and credentials outside GitHub. All 50 examples remain proposals; no MEMORA model has been trained from them.


## Export model-ready examples

After review signatures have been verified, export one split at a time:

```bash
memora teacher-data-export --input training/seed/reviewed.jsonl --output training/exports/train.jsonl --split train
memora teacher-data-export --input training/seed/reviewed.jsonl --output training/exports/validation.jsonl --split validation
```

Use `--split test` only for final evaluation. The exporter validates all review signatures and evidence first, then includes only signed `accepted` records in the requested split. It excludes proposed and rejected records and refuses to create an empty export. Each output row has `input_text` and a structured `target`; it deliberately omits reviewer credentials and signatures. The format is model/provider neutral and does not assume a specific neural architecture.

The current starter corpus has no accepted annotations, so all three export commands will refuse to create a training/evaluation file until a reviewer has approved at least one example in that split. That is intentional; do not bypass the gate by manually changing the status field.

## Evaluate a student model

The evaluator compares student predictions with signed, accepted validation or test records only. It refuses the training split, unsigned labels, unknown example IDs, duplicate predictions, malformed extraction payloads and evidence quotes that do not match the source text.

Each prediction JSONL line has exactly this shape:

```json
{"example_id":"seed-001","extraction":{"entities":[],"claims":[]}}
```

The extraction object contains only `entities` and `claims`, matching the provider-neutral model output contract. Do not include extractor metadata, reviewer data or signatures.

Run evaluation with the same reviewer credentials used to verify the accepted labels:

```bash
memora teacher-data-evaluate --dataset training/seed/reviewed.jsonl --predictions artifacts/student/validation.jsonl --split validation
memora teacher-data-evaluate --dataset training/seed/reviewed.jsonl --predictions artifacts/student/test.jsonl --split test
```

The report includes micro-precision/recall/F1 for entity mentions, claim cores and exact evidence spans, plus accuracy for polarity, temporal values, assertion mode, hedging and attribution chains. Entity references in claim scoring are aligned by their first mention anchor, while all mention spans are scored independently. Missing predictions count as abstentions. Use validation results for model selection; reserve the test split for final reporting and do not tune on it.

The current corpus contains no signed accepted labels, so evaluation is intentionally unavailable until a reviewer has curated examples in the requested split. See [decision 0011](../docs/decisions/0011-leakage-safe-student-evaluation.md) for the metric and split contract.
