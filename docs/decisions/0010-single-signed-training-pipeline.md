# 0010 — One signed teacher-data pipeline

**Status:** Implemented on `main`.

## Context

MEMORA briefly contained two competing teacher-data formats and exporters. The newer `training_data.py` path treated a JSON field such as `review.status = "approved"` plus reviewer metadata as sufficient to export training examples. That path did not verify the HMAC attestations required by the canonical teacher-dataset workflow. It also used a separate seed corpus and validation contract.

Keeping both paths would create an accidental trust downgrade: callers could bypass signed review by importing the simpler exporter directly.

## Decision

1. `training/seed/proposed.jsonl` and `memora.teacher_dataset` are the single canonical dataset format and validator.
2. Every accepted or rejected decision must carry a valid HMAC-SHA256 signature from a configured reviewer credential.
3. `memora teacher-data-export` is the only supported exporter. It validates the complete dataset and all signatures, requires an explicit `train`, `validation`, or `test` split, and exports only signed accepted records from that split.
4. Remove the unsigned `training_data.py` exporter, its tests and its incompatible duplicate seed corpus.
5. Teacher models may propose labels but cannot self-approve them. A passing structural validator or a valid HMAC does not prove semantic correctness; reviewers must inspect source evidence, attribution, polarity, hedging, time, entity identity and omissions.
6. The current milestone stops at validated, reviewed, model-ready JSONL. It does not claim to train a student model or produce model weights. Training must be a separate milestone with reproducible experiments, leakage-safe splits, held-out evaluation and a documented rollback path.

## Consequences

There is one trust boundary and one dataset contract to maintain. A caller cannot use the removed unsigned exporter to bypass reviewer signatures. The seed corpus remains synthetic and proposed; no examples are training-eligible until they are independently reviewed and signed.

An HMAC proves possession of a configured secret, not a person's identity, independence, qualifications or attention. Protect reviewer credentials outside source control and keep the real-data gate closed until the separate privacy and operations review is complete.
