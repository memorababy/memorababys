"""Run an extraction quality report for a configured provider."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from memora.evaluation import evaluate_provider, load_golden_jsonl
from memora.extractors import ExtractionProvider

GOLDEN_PATH = (
    Path(__file__).resolve().parents[1]
    / "tests"
    / "fixtures"
    / "extraction_golden.jsonl"
)


def evaluate(provider: ExtractionProvider) -> dict[str, object]:
    return asdict(evaluate_provider(provider, load_golden_jsonl(GOLDEN_PATH)))


def print_report(provider: ExtractionProvider) -> None:
    print(json.dumps(evaluate(provider), indent=2, sort_keys=True))


# After adapting examples/deepseek_adapter_template.py:
#
# from examples.deepseek_adapter_template import DeepSeekAdapter, existing_deepseek_call
# provider = DeepSeekAdapter(
#     provider_id="deepseek-instance-1",
#     model_version="your-model-version",
#     call_model=existing_deepseek_call,
# )
# print_report(provider)
