# Teacher-proposed dataset

This folder is the initial **synthetic-only** corpus used to develop and test MEMORA's extractor contract. The seed file contains 10 fictional examples covering direct statements, negation, reported speech, ambiguous pronouns, hedging, jokes, same-name entity ambiguity, changes over time, event participation and hypotheticals.

Every seed annotation is marked `proposed`. That status is deliberate: these are AI-generated proposals, not gold labels. The validator refuses to count them as training or evaluation-ready until a human explicitly changes the status to `accepted` and records a reviewer ID and timezone-aware review timestamp.

## Dataset format

Each JSONL line is one record with:

- `source_text`: invented text only; the exact original source.
- `source_sha256`: SHA-256 of the UTF-8 source text.
- `group_id`: groups paraphrases or variants of the same underlying scenario. A group must remain within one split.
- `split`: `train`, `validation`, or `test`. Keep the test split untouched until final evaluation.
- `teacher_id` and `teacher_version`: who proposed the annotation and the proposal format version.
- `annotation_status`: `proposed`, `accepted`, or `rejected`.
- `review`: required for accepted/rejected records, with reviewer ID and timestamp.
- `extraction`: the same entity/claim shape used by MEMORA's external extractor interface.

All character offsets are zero-based Python Unicode character offsets and use an exclusive end index. Evidence quotes must match the source substring exactly. Entity references and attribution references must resolve inside the same example.

## Validate

```bash
memora teacher-data-validate --input training/seed/proposed.jsonl
```

The validator checks JSONL structure, source hashes, synthetic-only marking, exact evidence spans, entity/attribution references, duplicate source text, and group-level split leakage. It reports how many records are structurally valid and how many have been accepted by a human.

**A passing validator does not prove that an annotation is factually correct.** It proves only that the record is structurally consistent with MEMORA's current extraction schema and its own source text. Review the interpretation, speaker chain, polarity, hedging, time, entity identity and omission decisions before accepting a record.

## Training rule

Only `accepted` records in the train split are eligible for training. Accepted validation/test records are evaluation-only. Proposed or rejected records are never eligible. Do not tune against the test split.

Never add private conversation logs, personal memory databases, API keys, bearer tokens or real personal data to this public repository. Keep private corpora outside GitHub.
