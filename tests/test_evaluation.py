from __future__ import annotations

import json
from pathlib import Path

import pytest

from memora.evaluation import evaluate_provider, load_golden_jsonl
from memora.extractors import ProviderOutput


FIXTURE = Path(__file__).parent / "fixtures" / "extraction_golden.jsonl"


class GoldenEchoProvider:
    provider_id = "golden-echo"

    def __init__(self, *, corrupt_first_evidence: bool = False):
        self.corrupt_first_evidence = corrupt_first_evidence
        self.calls = 0

    def extract(self, text: str) -> ProviderOutput:
        examples = load_golden_jsonl(FIXTURE)
        match = next(example for example in examples if example.text == text)
        expected = match.expected.model_dump(mode="json")
        payload = {"entities": expected["entities"], "claims": expected["claims"]}
        if self.corrupt_first_evidence and self.calls == 0 and payload["claims"]:
            payload["claims"][0]["evidence"][0]["quote"] = "incorrect evidence"
        self.calls += 1
        return ProviderOutput("golden.echo", "fixture-v1", payload)


def test_golden_corpus_is_bounded_and_contains_edge_cases():
    examples = load_golden_jsonl(FIXTURE)
    ids = {example.example_id for example in examples}
    assert len(examples) == 10
    assert {
        "reported-negation",
        "hedged-claim",
        "same-name-distinct-people",
        "quoted-joke-not-a-fact",
        "nested-attribution",
        "ambiguous-pronoun",
        "explicit-never-negation",
    } <= ids


def test_perfect_provider_scores_all_dimensions_at_one():
    examples = load_golden_jsonl(FIXTURE)
    provider = GoldenEchoProvider()
    report = evaluate_provider(provider, examples)

    assert provider.calls == len(examples)
    assert report.total_examples == 10
    assert report.successful_examples == 10
    assert report.failed_examples == 0
    assert report.exact_examples == 10
    for metric in (
        report.entity,
        report.mention,
        report.claim,
        report.evidence,
        report.attribution,
    ):
        assert metric.precision == 1.0
        assert metric.recall == 1.0
        assert metric.f1 == 1.0


def test_bad_evidence_is_not_scored_as_a_valid_claim():
    examples = load_golden_jsonl(FIXTURE)
    provider = GoldenEchoProvider(corrupt_first_evidence=True)
    report = evaluate_provider(provider, examples)

    assert report.invalid_claims == 1
    assert report.claim.false_negative >= 1
    assert report.evidence.recall < 1.0
    assert report.exact_examples < report.total_examples


def test_golden_loader_rejects_duplicate_ids_and_invalid_offsets(tmp_path):
    first = {
        "example_id": "duplicate",
        "text": "A note.",
        "expected": {"entities": [], "claims": []},
    }
    path = tmp_path / "golden.jsonl"
    path.write_text(
        json.dumps(first) + "\n" + json.dumps(first) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_golden_jsonl(path)

    invalid = {
        "example_id": "bad-offset",
        "text": "A note.",
        "expected": {
            "entities": [],
            "claims": [{
                "subject_ref": "missing",
                "predicate_id": "has_attribute",
                "object_value": "value",
                "evidence": [{
                    "start_char": 0,
                    "end_char": 999,
                    "quote": "A note.",
                    "mode": "stated",
                    "extraction_confidence": 1.0,
                    "attributions": [{"entity_ref": None, "act": "said"}],
                }],
            }],
        },
    }
    path.write_text(json.dumps(invalid) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid source references"):
        load_golden_jsonl(path)
