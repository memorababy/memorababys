# 0008 — Signed teacher dataset review

**Status:** Implemented on `milestone-9-signed-dataset-review`; awaiting CI and review.

## Context

A dataset field such as `reviewer_id: "human"` and a timestamp are self-asserted metadata. A teacher model or edited JSON file could set those fields and incorrectly make an annotation appear human-reviewed.

## Decisions

1. Reviewer identity is mapped to a private secret using the local `MEMORA_DATASET_REVIEWER_TOKENS` environment variable. Secrets are never included in dataset records or source control.
2. Accept/reject decisions are created by an interactive CLI command that displays the source episode and proposed extraction before asking the reviewer to decide.
3. An HMAC-SHA256 signature binds the decision to the reviewer ID, review time, source text/hash, dataset split, teacher metadata, and complete extraction.
4. Dataset validation verifies the HMAC against configured reviewer secrets. An absent reviewer, incorrect token, or post-review edit invalidates the record.
5. Training eligibility is computed only for signed accepted records in the train split. Signed accepted validation/test records are evaluation-only. Rejected or proposed records are never training eligible.
6. The review command writes a separate output file atomically and never modifies the input proposal file in place.

## Security and quality boundaries

An HMAC proves possession of a configured secret, not that the person is qualified, that a person actually looked at the annotation, or that the annotation is objectively true. The CLI is a local trust boundary; anyone controlling the process environment or reviewer secret can create signatures. Reviewers must inspect source evidence, attribution, polarity, uncertainty, time and entity resolution.

Changing reviewer secrets invalidates existing signatures unless an explicit key-rotation scheme is added. The current corpus is entirely synthetic and all ten seed records remain proposals. No model training is authorized or performed by this change.

## Validation

Tests cover signed acceptance, rejected records, missing/unknown/incorrect reviewer credentials, annotation tampering, interactive CLI review, and continued validation of the untouched proposed seed corpus. CI must pass on Python 3.11, 3.12 and 3.13.
