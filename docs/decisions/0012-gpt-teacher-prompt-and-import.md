# 0012 — GPT teacher prompt and proposal import

**Status:** Implemented on the Phase 2 branch work.

## Context

MEMORA needs high-quality structured extraction annotations to train and evaluate a future local student model. The current seed dataset contains synthetic proposals, but model output must not become training data until it has been checked against the exact source and independently reviewed.

The project can use ChatGPT as a development-time teacher through this interface. The local MEMORA CLI cannot invoke the ChatGPT web interface through a user's ChatGPT subscription, and the prompt workflow must not imply that it has a callable provider connection.

## Decisions

1. A prompt pack contains source text and stable task metadata only. It excludes the existing extraction proposal to encourage independent re-annotation rather than copying.
2. Prompt tasks are bound to the exact dataset file with a SHA-256 digest. The response is bound to an exact source hash, example ID, group ID and split.
3. GPT responses are imported only as proposed annotations. The import operation cannot accept/reject, sign reviews, modify the source text, alter split membership, or overwrite human-reviewed rows.
4. Candidate JSONL is strict: one JSON object per prompt task, no extra fields, no duplicate keys or IDs, no missing/unknown tasks and no Markdown fences.
5. Every candidate passes the existing extraction schema, internal reference checks, attribution checks and exact source evidence-quote validation before any output is published.
6. Prompt packs and imported outputs are written to new files atomically and never replace existing files.
7. Only the existing independent human review command may sign acceptance/rejection. Training and evaluation continue to consume signed accepted split-specific exports only.
8. Prompt generation is manual and provider-neutral. The workflow does not require an OpenAI API key and does not claim that ChatGPT is callable from the CLI.

## Consequences

The teacher step becomes reproducible and auditable without coupling MEMORA to a model vendor. The remaining training gate is human review of sufficient, representative examples, followed by selecting and implementing a student architecture and a leakage-safe training/evaluation run.
## Batch pagination

The prompt builder accepts a bounded `offset` over pending proposals in the selected split. The offset is applied to eligible pending records in dataset order, not physical JSONL line numbers. The manifest still binds the exact complete dataset digest and each selected task's source hash and identity, so pagination does not weaken stale-input or cross-task checks.
## Teacher-supervision export

The imported GPT-6 records remain `annotation_status=proposed` and carry no human review signature. A separate `teacher-data-export-candidates` command may export only records with `teacher_id=gpt-6` and `teacher_version=gpt-6-prompt-v1`, with explicit `supervision_source=teacher_generated` provenance. This enables teacher-student distillation without converting model output into human-approved gold labels. The existing `teacher-data-export` command remains restricted to signed, human-accepted records. Student validation/test scores against the teacher exports measure agreement with that teacher, not objective factual correctness.
