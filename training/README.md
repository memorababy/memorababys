# Teacher-proposed dataset

This is MEMORA's single canonical **synthetic-only** seed dataset. Signed human review and accepted-only export produce human-verified reference labels. A separate GPT-6 teacher run set now provides teacher-generated supervision for all 50 source examples through a provenance-labelled distillation export. The seed contains fictional scenarios covering direct statements, relations, negation, reported speech, ambiguous pronouns, hedging, jokes, same-name entities, historical changes, beliefs, questions and hypotheticals. The split allocation is 30 train, 10 validation and 10 test examples.

Every seed annotation is marked `proposed`. That status is deliberate: neither seed proposals nor GPT-6 outputs are human-verified gold labels. The signed human-review path makes an annotation eligible for the human-gold export. The separate GPT teacher export may be used for explicitly attributed distillation, but its targets must never be reported as human-reviewed ground truth.

## Teacher/student roles

There are two distinct supervision lanes. **Teacher distillation:** the GPT-6 source-only prompts produce model targets, which can be exported with `supervision_source=teacher_generated`; these are suitable for a teacher-student experiment, not gold-label claims. **Human-verified reference data:** a reviewer inspects the original text and signs an explicit accept/reject decision; only signed accepted records enter the human-gold export. In either lane, train is for optimization, validation is for model selection, and test is reserved for final evaluation. Never tune prompts, thresholds or weights against test.

Phase 3A now implements a small CPU-only entity-span student using an averaged structured perceptron with BIO mention boundaries and a second coarse entity-type classifier. It trains only on the 30 train teacher exports and reports agreement on the 10 validation examples. The student predicts source-extractive entity mentions only; claims are always empty, so the first model does not infer relations, predicate values, evidence, speaker attribution, polarity or time. No heavyweight ML runtime is required. This is a feasibility baseline, not a production extractor or human-verified model.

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
~~~

Both generated batches remain candidate annotations. Neither changes the
canonical dataset or provides accepted training labels. Importing preserves
`proposed` status and `review=null`; the signed independent review process
remains mandatory.


### Complete five-batch teacher run set

The GPT-6 candidate set now covers the complete 50-example corpus:

| Batch | Split | Tasks |
|---|---|---:|
| `batch-001` | train | 5 |
| `batch-002` | train | 5 |
| `batch-003` | train | 20 |
| `batch-004` | validation | 10 |
| `batch-005` | test | 10 |

Each folder includes a README and a JSONL candidate file. The sequential importer script builds each prompt manifest against the cumulative output of the previous batch. Imported GPT-6 tasks are skipped by the next prompt build, while the manifest still binds the exact dataset digest and task/source hashes.

From the repository root, the complete derived dataset can be produced with:

~~~bash
bash training/teacher_runs/import_all_batches.sh
~~~

The final cumulative output is `artifacts/teacher/gpt6-batch-005-dataset.jsonl`. The PR CI runs the same script automatically, validates the result, exports the train/validation/test teacher files, and uploads the complete `artifacts/teacher/` directory as the `gpt6-teacher-distillation-data` GitHub Actions artifact (30-day retention). You do not need to run a terminal command to generate it. For local reproduction, the script requires the `memora` CLI to be installed and writes only new files; it will not overwrite existing outputs. It does not need an OpenAI API key or reviewer credential because it imports the committed candidate JSONL files.

The candidate annotations remain `proposed` with `review=null`. The next section explains how to export them as teacher-generated distillation targets without confusing them with human-signed gold labels.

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

The human-gold `teacher-data-export` command refuses to create an export until a reviewer has signed at least one accepted example in that split. The separate `teacher-data-export-candidates` command exports GPT-6 teacher-generated targets for distillation, with provenance preserved and no human-review claim. Do not manually change `annotation_status` to bypass either contract.


### Export GPT-6 teacher supervision for distillation

After the cumulative import above, export each split from the same derived dataset:

~~~bash
memora teacher-data-export-candidates \
  --input artifacts/teacher/gpt6-batch-005-dataset.jsonl \
  --output artifacts/teacher/gpt6-train-distillation.jsonl \
  --split train

memora teacher-data-export-candidates \
  --input artifacts/teacher/gpt6-batch-005-dataset.jsonl \
  --output artifacts/teacher/gpt6-validation-reference.jsonl \
  --split validation

memora teacher-data-export-candidates \
  --input artifacts/teacher/gpt6-batch-005-dataset.jsonl \
  --output artifacts/teacher/gpt6-test-reference.jsonl \
  --split test
~~~

This export includes only records imported by the exact GPT-6 prompt version. Each row carries `supervision_source=teacher_generated`, `teacher_id` and `teacher_version`. It does not set `annotation_status=accepted`, create a human signature or change the canonical seed file. Use the train export for teacher-student optimization. Validation/test exports are teacher references only; metrics against them measure agreement with GPT-6 and do not establish factual accuracy. Do not mix the held-out splits into training.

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


## Phase 3A: entity-span student

The `memora student-train` command trains the first local student from the provenance-checked GPT-6 train export and evaluates only on the validation export:

```bash
memora student-train \
  --train artifacts/teacher/gpt6-train-distillation.jsonl \
  --validation artifacts/teacher/gpt6-validation-reference.jsonl \
  --model-output artifacts/student/entity-student-v1.json \
  --validation-predictions artifacts/student/gpt6-validation-predictions.jsonl \
  --validation-report artifacts/student/gpt6-validation-report.json \
  --epochs 20 \
  --seed 13
```

The model is a deterministic, CPU-only averaged perceptron. One token classifier predicts BIO mention boundaries; a second classifier predicts coarse entity types for detected spans. Tokenization and output offsets use Python Unicode character indices, matching the dataset's zero-based, end-exclusive evidence convention. Training refuses source-hash mismatches, wrong teacher provenance, malformed targets, and train/validation group leakage. Output files are created atomically and are never overwritten.

The local `LocalEntityStudentProvider` implements MEMORA's existing extraction-provider interface. Set `MEMORA_STUDENT_MODEL_PATH` to the trained JSON model file to opt into this local entity-only provider for the default API app. When unset, the existing configured DeepSeek provider behavior is unchanged. The model emits an uncalibrated fixed mention-confidence placeholder and creates no claims; it does not resolve coreference or merge repeated mentions into persistent entities.

The CI job `student-model-package` downloads the validated Phase 2 teacher artifact, trains this model, evaluates validation agreement, and uploads `gpt6-entity-student-phase3a` for 30 days. It does not evaluate the test export. The test partition remains reserved until the architecture and model-selection choices are frozen.

Teacher-agreement reports are not objective accuracy scores: all current targets were produced by GPT-6 and remain unsigned proposals. Human-signed references continue to use the separate `teacher-data-evaluate` path.

## Phase 3B: source-anchored relation and claim student

The `memora claim-student-train` command trains the relation student from the same provenance-checked GPT-6 exports:

~~~bash
memora claim-student-train \
  --train artifacts/teacher/gpt6-train-distillation.jsonl \
  --validation artifacts/teacher/gpt6-validation-reference.jsonl \
  --model-output artifacts/claim-student/relation-student-v1.json \
  --validation-predictions artifacts/claim-student/gpt6-validation-predictions.jsonl \
  --validation-report artifacts/claim-student/gpt6-validation-report.json
~~~

This CPU-only baseline combines train-derived cue-family heads with an exact normalized-template fallback. It learns predicate families for employment, residence, membership, participation, location and relatedness from the 30 train rows. At inference it binds those heads only to explicit entity mentions in the current source, applies bounded source-cue mention proposals for constructions such as participation objects, locative arguments, possessive objects and reported document/agent roles, and derives polarity, hedging, assertion mode, attribution and temporal notes from the source wording. It does not merge same-name entities or resolve pronouns.

Literal `has_attribute` values use a separate source-extractive path. The model preserves modal wording such as “may” and “might”, negation and bounded temporal language rather than silently converting them into facts. It may preserve the surface object phrase rather than paraphrase or resolve a pronoun. For example, the source phrase “the chair has not confirmed it” stays source-grounded; the model does not replace “it” with an inferred proposition. Questions, ambiguous pronouns and unsupported cue patterns abstain. Cue-generated entity mentions are also source spans, are bounded by MEMORA’s schema limits, and exclude obvious temporal tokens.

Claim decisions remain structured and separate: predicate/object kind, assertion mode, polarity, hedging, attribution chain, validity start/end and time notes. Conflicting mandatory heads suppress a claim; ambiguous time heads suppress only the uncertain time. Evidence is an exact source sentence or contrastive clause with Python Unicode offsets and is revalidated by MEMORA before output. Extraction confidence remains a fixed, uncalibrated placeholder.

The Phase 3B CI job now evaluates in two ways on the 10 validation examples:
1. **Relation-isolated:** uses teacher-provided entity mentions to measure the relation/literal heads without conflating Phase 3A mention errors.
2. **End-to-end local pipeline:** runs the Phase 3A entity student, applies source-cue mention proposals, and then runs Phase 3B. For scoring only, predicted refs are aligned to teacher refs only through unique exact source-span matches; unmatched refs remain errors. The model does not receive teacher entity refs as inference inputs.

The end-to-end validation report for the current model records:
- Entity mention span F1 **1.00** (23 TP, 0 FP, 0 FN); typed-span F1 **0.9565** (22 TP, 1 FP, 1 FN).
- Entity-object claim F1 **1.00** (2 TP, 0 FP, 0 FN).
- Literal claim-core F1 **1.00** (4 TP, 0 FP, 0 FN).
- Literal full-value structure F1 **0.75** (3 TP, 1 FP, 1 FN); exact literal object text matched **3 of 4**. One teacher target paraphrases “confirmed it”; the model retains the source wording and does not resolve the pronoun.
- All **6** emitted claims passed exact source-quote checks. The three ambiguous-pronoun and two question examples remained abstentions.

These are GPT-teacher agreement metrics on 10 synthetic validation examples, not human-gold accuracy. The labels remain unsigned proposals, with zero signed accepted human labels. The test export is not loaded by the trainer, either evaluator, or Phase 3 CI job. The current cue/template learner is a narrow feasibility baseline—not a general semantic parser and not evidence of production readiness.

`LocalRelationStudentProvider` combines Phase 3A and Phase 3B but remains opt-in through explicit construction. The default API provider selection is unchanged: Phase 3A remains the safe entity-only local fallback, and the configured DeepSeek path is unchanged. Do not select the relation provider as the API default without broader independent evaluation and human-reviewed references.

The CI job `claim-student-package` downloads the verified 30-row train and 10-row validation exports plus the Phase 3A model, trains Phase 3B on train only, runs both validation reports, verifies the exact source spans and training provenance, and uploads `gpt6-relation-student-phase3b`. The test partition remains sealed until the architecture and model-selection choices are frozen.

