"""Adapter template for an existing DeepSeek client.

This file deliberately does not assume a DeepSeek SDK, URL, authentication
scheme or response envelope. Pass your existing call as a function and adapt
its response to the structured JSON contract in docs/extractor-contract.md.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from memora.extractors import ProviderOutput


class DeepSeekAdapter:
    """Wrap one DeepSeek instance without coupling MEMORA to its SDK."""

    def __init__(
        self,
        *,
        provider_id: str,
        model_version: str,
        call_model: Callable[[str], str | Mapping[str, Any]],
    ) -> None:
        self._provider_id = provider_id
        self._model_version = model_version
        self._call_model = call_model

    @property
    def provider_id(self) -> str:
        return self._provider_id

    def extract(self, text: str) -> ProviderOutput:
        prompt = build_prompt(text)
        raw_structured_json = self._call_model(prompt)
        return ProviderOutput(
            extractor_name="deepseek",
            extractor_version=self._model_version,
            structured_output=raw_structured_json,
        )


def build_prompt(text: str) -> str:
    from memora.extractors import build_extraction_prompt

    return build_extraction_prompt(text)


def existing_deepseek_call(prompt: str) -> str:
    """Replace this body with the request code from your working DeepSeek sample."""
    raise NotImplementedError("connect this function to your existing DeepSeek instance")


# After you adapt existing_deepseek_call(), register one adapter per instance:
#
# providers = [
#     DeepSeekAdapter(
#         provider_id="deepseek-instance-1",  # opaque label; never put API keys here
#         model_version="your-model-version",
#         call_model=existing_deepseek_call,
#     ),
#     # Repeat for the other instances. Credentials belong in local environment
#     # variables or a secret manager, never in the public repository.
# ]
# pool = ProviderPool(providers, cooldown_seconds=60)
# app = create_app(settings, extraction_provider=pool)
