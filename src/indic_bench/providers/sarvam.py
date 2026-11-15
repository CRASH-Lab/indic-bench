"""Sarvam's OpenAI-compatible structured Chat Completions boundary."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import httpx
from pydantic import SecretStr

from indic_bench.providers.openrouter import (
    OpenRouterClient,
    OpenRouterResponseError,
)
from indic_bench.providers.types import CompletionMetadata, ModelReadiness
from indic_bench.schemas import ModelGenerationConfig


class SarvamClient(OpenRouterClient):
    """Sarvam adapter reusing the audited OpenAI-compatible retry/parser path."""

    def __init__(
        self,
        *,
        api_key: SecretStr | str,
        base_url: str = "https://api.sarvam.ai/v1",
        timeout_seconds: float = 30.0,
        max_retries: int = 4,
        client: httpx.AsyncClient | None = None,
        **kwargs: Any,
    ) -> None:
        secret = api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key
        if not secret.strip():
            raise ValueError("Sarvam API key must not be empty")
        owns_client = client is None
        sarvam_client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds),
            headers={
                "api-subscription-key": secret,
                "Content-Type": "application/json",
            },
        )
        super().__init__(
            api_key=secret,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            client=sarvam_client,
            **kwargs,
        )
        self._owns_client = owns_client

    @staticmethod
    def _provider_preferences(
        settings: ModelGenerationConfig,
    ) -> dict[str, Any] | None:
        del settings
        return None

    @staticmethod
    def _augment_payload(
        payload: dict[str, Any], settings: ModelGenerationConfig
    ) -> None:
        # Sarvam uses null to disable reasoning. This prevents reasoning tokens
        # from exhausting max_tokens before schema-constrained JSON is emitted.
        payload["reasoning_effort"] = settings.thinking_level

    def _parse_completion(
        self,
        data: dict[str, Any],
        requested_model: str,
    ) -> tuple[str, CompletionMetadata]:
        content, metadata = super()._parse_completion(data, requested_model)
        return content, replace(metadata, provider="Sarvam AI")

    async def check_model(self, model: str) -> ModelReadiness:
        data = await self._request("GET", "/models")
        models = data.get("data") or data.get("models") or []
        match = next(
            (
                item
                for item in models
                if isinstance(item, dict)
                and str(item.get("id") or item.get("name")) == model
            ),
            None,
        )
        if match is None:
            raise OpenRouterResponseError(f"Sarvam Models API returned no data for {model}")
        return ModelReadiness(
            model=model,
            name=str(match.get("name") or match.get("id") or model),
            supports_structured_outputs=True,
            prompt_price_per_token=None,
            completion_price_per_token=None,
        )
