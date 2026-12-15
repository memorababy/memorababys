"""Preflight checks for the human-reviewed dataset before student-model integration."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from memora.teacher_dataset import (
    split_jsonl_lines,
    validate_teacher_dataset_jsonl,
)


@dataclass(frozen=True, slots=True)
class TrainingReadiness:
    """Technical dataset gate; deliberately not a claim of statistical sufficiency."""

    records: int
    accepted_train: int
    accepted_validation: int
    accepted_test: int
    proposed: int
    rejected: int
    blockers: tuple[str, ...]

    @property
    def ready_for_model_integration(self) -> bool:
        return not self.blockers


def assess_training_readiness(
    dataset_content: str,
    reviewer_tokens: Mapping[str, str] | None = None,
) -> TrainingReadiness:
    """Verify signatures and require accepted labels in all three isolated splits.

    This is a minimum technical gate only. It does not judge annotation quality,
    sample-size adequacy, class balance, or whether the corpus represents deployment.
    """
    validate_teacher_dataset_jsonl(dataset_content, reviewer_tokens)
    accepted = Counter[str]()
    statuses = Counter[str]()
    records = 0

    for line in split_jsonl_lines(dataset_content):
        if not line.strip():
            continue
        record: Any = json.loads(line)
        records += 1
        statuses[record["annotation_status"]] += 1
        if record["annotation_status"] == "accepted":
            accepted[record["split"]] += 1

    blockers = tuple(
        f"no_signed_accepted_{split}_examples"
        for split in ("train", "validation", "test")
        if accepted[split] == 0
    )
    return TrainingReadiness(
        records=records,
        accepted_train=accepted["train"],
        accepted_validation=accepted["validation"],
        accepted_test=accepted["test"],
        proposed=statuses["proposed"],
        rejected=statuses["rejected"],
        blockers=blockers,
    )
