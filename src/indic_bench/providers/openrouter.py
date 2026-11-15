"""Async OpenRouter adapter with structured-output and usage support."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

import httpx
from pydantic import SecretStr, TypeAdapter

from indic_bench.providers.structured import (
    StructuredValidationFailure,
    corrective_instruction,
    safe_preview,
    validate_or_recover,
)
from indic_bench.providers.types import (
    CompletionMetadata,
    GenerationAttempt,
    ModelReadiness,
    StructuredCompletion,
    StructuredProviderError,
    UsageMetadata,
)
from indic_bench.schemas import ModelGenerationConfig


SleepFunction = Callable[[float], Awaitable[None]]
RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


def _normalize_fixed_key_objects(value: Any) -> Any:
    """Render Literal-key dictionaries as strict fixed-property JSON objects."""

    if isinstance(value, list):
        return [_normalize_fixed_key_objects(item) for item in value]
    if not isinstance(value, dict):
        return value
    normalized = {
        key: _normalize_fixed_key_objects(item) for key, item in value.items()
    }
    property_names = normalized.get("propertyNames")
    additional = normalized.get("additionalProperties")
    if (
        normalized.get("type") == "object"
        and isinstance(property_names, dict)
        and isinstance(property_names.get("enum"), list)
        and isinstance(additional, dict)
    ):
        keys = property_names["enum"]
        normalized["properties"] = {
            key: _normalize_fixed_key_objects(additional) for key in keys
        }
        normalized["required"] = keys
        normalized["additionalProperties"] = False
        normalized.pop("propertyNames", None)
    return normalized


class OpenRouterError(StructuredProviderError):
    """Base exception for safe, credential-free provider errors."""


class OpenRouterTransportError(OpenRouterError):
    """The HTTP request could not be completed."""


class OpenRouterAPIError(OpenRouterError):
    """OpenRouter or an upstream provider rejected the request."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_type: str | None = None,
        request_retries_exhausted: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type
        self.request_retries_exhausted = request_retries_exhausted


class OpenRouterResponseError(OpenRouterError):
    """The provider response was missing required completion data."""

    def __init__(
        self, message: str, *, metadata: CompletionMetadata | None = None
    ) -> None:
        super().__init__(message)
        self.metadata = metadata


class StructuredOutputError(OpenRouterError):
    """Model content was not valid JSON conforming to the requested schema."""


def _usage_from_response(data: Mapping[str, Any]) -> UsageMetadata:
    usage = data.get("usage") or {}
    completion_details = usage.get("completion_tokens_details") or {}
    prompt_details = usage.get("prompt_tokens_details") or {}
    return UsageMetadata(
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
        total_tokens=int(usage.get("total_tokens") or 0),
        cost=float(usage["cost"]) if usage.get("cost") is not None else None,
        reasoning_tokens=completion_details.get("reasoning_tokens"),
        cached_tokens=prompt_details.get("cached_tokens"),
    )


class OpenRouterClient:
    """Small provider boundary around OpenRouter's Chat Completions API."""

    def __init__(
        self,
        *,
        api_key: SecretStr | str,
        base_url: str = "https://openrouter.ai/api/v1",
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        retry_base_seconds: float = 5.0,
        retry_max_seconds: float = 60.0,
        client: httpx.AsyncClient | None = None,
        sleep: SleepFunction = asyncio.sleep,
    ) -> None:
        secret = api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key
        if not secret.strip():
            raise ValueError("OpenRouter API key must not be empty")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if retry_base_seconds <= 0:
            raise ValueError("retry_base_seconds must be positive")
        if retry_max_seconds < retry_base_seconds:
            raise ValueError(
                "retry_max_seconds must be greater than or equal to retry_base_seconds"
            )

        self._base_url = base_url.rstrip("/")
        self._max_retries = max_retries
        self._retry_base_seconds = retry_base_seconds
        self._retry_max_seconds = retry_max_seconds
        self._sleep = sleep
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds),
            headers={
                "Authorization": f"Bearer {secret}",
                "Content-Type": "application/json",
                "X-Title": "Indic Bench",
            },
        )

    async def __aenter__(self) -> OpenRouterClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the internally owned HTTP connection pool."""

        if self._owns_client:
            await self._client.aclose()

    async def check_model(self, model: str) -> ModelReadiness:
        """Verify that a model exists and advertises structured-output support."""

        response = await self._request("GET", f"/model/{model}")
        data = response.get("data") or {}
        if not data.get("id"):
            raise OpenRouterResponseError(f"Models API returned no data for {model}")
        parameters = set(data.get("supported_parameters") or [])
        pricing = data.get("pricing") or {}
        return ModelReadiness(
            model=str(data["id"]),
            name=str(data.get("name") or data["id"]),
            supports_structured_outputs="response_format" in parameters,
            prompt_price_per_token=pricing.get("prompt"),
            completion_price_per_token=pricing.get("completion"),
        )

    async def complete_structured(
        self,
        *,
        settings: ModelGenerationConfig,
        messages: Sequence[Mapping[str, str]],
        output_type: Any,
        schema_name: str,
        strict_schema: bool = True,
    ) -> StructuredCompletion[Any]:
        """Request strict JSON and validate it against a Python/Pydantic type."""

        adapter = TypeAdapter(output_type)
        response_format = (
            {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": _normalize_fixed_key_objects(adapter.json_schema()),
                },
            }
            if strict_schema
            else {"type": "json_object"}
        )
        payload: dict[str, Any] = {
            "model": settings.model,
            "messages": [dict(message) for message in messages],
            "max_tokens": settings.max_tokens,
            "response_format": response_format,
        }
        provider_preferences = self._provider_preferences(settings)
        if provider_preferences is not None:
            payload["provider"] = provider_preferences
        if settings.temperature is not None:
            payload["temperature"] = settings.temperature
        if settings.seed is not None:
            payload["seed"] = settings.seed
        self._augment_payload(payload, settings)

        last_error: StructuredOutputError | None = None
        attempts: list[GenerationAttempt] = []
        max_retry_tokens = settings.max_retry_tokens or settings.max_tokens
        for attempt in range(self._max_retries + 1):
            data = await self._request("POST", "/chat/completions", json_body=payload)
            try:
                content, metadata = self._parse_completion(data, settings.model)
            except OpenRouterAPIError as error:
                # HTTP/transport retries are already exhausted inside _request.
                # Only retry embedded provider errors returned in an HTTP 200
                # response here, avoiding multiplicative nested retries.
                if (
                    not error.request_retries_exhausted
                    and attempt < self._max_retries
                    and self._is_retryable_api_error(error)
                ):
                    await self._sleep(self._backoff_delay(attempt))
                    continue
                raise
            except OpenRouterResponseError as error:
                if error.metadata is not None:
                    attempts.append(
                        GenerationAttempt(
                            metadata=error.metadata,
                            accepted=False,
                            error_category="empty_response",
                            error_message=str(error),
                        )
                    )
                last_error = StructuredOutputError(
                    f"Invalid structured output from model {settings.model}: {error}",
                    attempts=tuple(attempts),
                )
                if attempt < self._max_retries:
                    await self._sleep(self._backoff_delay(attempt))
                    continue
                raise last_error from error
            try:
                output, recovered = validate_or_recover(adapter, content)
            except StructuredValidationFailure as error:
                category = (
                    "max_tokens"
                    if str(metadata.finish_reason or "").upper() in {"MAX_TOKENS", "LENGTH"}
                    else "invalid_json"
                )
                attempts.append(
                    GenerationAttempt(
                        metadata=metadata,
                        accepted=False,
                        error_category=category,
                        error_message=str(error),
                        raw_preview=safe_preview(content),
                    )
                )
                last_error = StructuredOutputError(
                    f"Invalid structured output from model {settings.model}: {error}",
                    attempts=tuple(attempts),
                )
                if attempt < self._max_retries:
                    if category == "max_tokens" and payload["max_tokens"] < max_retry_tokens:
                        payload["max_tokens"] = min(
                            int(payload["max_tokens"]) * 2, max_retry_tokens
                        )
                    payload["messages"] = [
                        *payload["messages"],
                        {"role": "assistant", "content": content},
                        {"role": "user", "content": corrective_instruction(category, str(error))},
                    ]
                    await self._sleep(self._backoff_delay(attempt))
                    continue
                raise last_error from error
            attempts.append(
                GenerationAttempt(
                    metadata=metadata,
                    accepted=True,
                    recovered=recovered,
                    raw_preview=safe_preview(content),
                )
            )
            return StructuredCompletion(
                output=output,
                raw_content=content,
                metadata=metadata,
                attempts=tuple(attempts),
            )

        raise last_error or StructuredOutputError("Structured completion failed")

    @staticmethod
    def _provider_preferences(
        settings: ModelGenerationConfig,
    ) -> dict[str, Any] | None:
        preferences: dict[str, Any] = {"require_parameters": True}
        if settings.provider_order is not None:
            preferences["order"] = settings.provider_order
            preferences["allow_fallbacks"] = settings.allow_fallbacks
        return preferences

    @staticmethod
    def _augment_payload(
        payload: dict[str, Any], settings: ModelGenerationConfig
    ) -> None:
        """Provider-specific request fields for compatible subclasses."""

        if settings.thinking_level is not None:
            payload["reasoning"] = {"effort": settings.thinking_level}

    def _parse_completion(
        self,
        data: Mapping[str, Any],
        requested_model: str,
    ) -> tuple[str, CompletionMetadata]:
        if data.get("error"):
            raise self._api_error(data["error"], status_code=200)
        choices = data.get("choices") or []
        choice = choices[0] if choices else {}
        metadata = CompletionMetadata(
            generation_id=str(data.get("id") or "provider-response"),
            requested_model=requested_model,
            resolved_model=str(data.get("model") or requested_model),
            provider=data.get("provider"),
            finish_reason=choice.get("finish_reason"),
            usage=_usage_from_response(data),
        )
        if not choices:
            raise OpenRouterResponseError(
                "OpenRouter response contained no choices", metadata=metadata
            )
        if choice.get("error"):
            raise self._api_error(choice["error"], status_code=200)
        content = (choice.get("message") or {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise OpenRouterResponseError(
                "OpenRouter response contained no message content", metadata=metadata
            )
        return content, metadata

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        last_transport_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = await self._client.request(
                    method,
                    f"{self._base_url}{path}",
                    json=json_body,
                )
            except (httpx.TimeoutException, httpx.TransportError) as error:
                last_transport_error = error
                if attempt < self._max_retries:
                    await self._sleep(self._backoff_delay(attempt))
                    continue
                raise OpenRouterTransportError(
                    f"OpenRouter request failed after {attempt + 1} attempts: "
                    f"{type(error).__name__}"
                ) from error

            if response.status_code in RETRYABLE_STATUS_CODES and attempt < self._max_retries:
                await self._sleep(self._retry_delay(response, attempt))
                continue

            try:
                data = response.json()
            except json.JSONDecodeError as error:
                raise OpenRouterResponseError(
                    f"OpenRouter returned non-JSON HTTP {response.status_code}"
                ) from error
            if response.is_error:
                raise self._api_error(
                    data.get("error") or {},
                    response.status_code,
                    request_retries_exhausted=(
                        response.status_code in RETRYABLE_STATUS_CODES
                    ),
                )
            if not isinstance(data, dict):
                raise OpenRouterResponseError("OpenRouter response must be a JSON object")
            return data

        raise OpenRouterTransportError(
            f"OpenRouter request failed: {type(last_transport_error).__name__}"
        )

    def _retry_delay(self, response: httpx.Response, attempt: int) -> float:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return min(max(float(retry_after), 0), self._retry_max_seconds)
            except ValueError:
                pass
        return self._backoff_delay(attempt)

    def _backoff_delay(self, attempt: int) -> float:
        return min(
            self._retry_base_seconds * (2**attempt),
            self._retry_max_seconds,
        )

    @staticmethod
    def _api_error(
        error: Mapping[str, Any],
        status_code: int,
        *,
        request_retries_exhausted: bool = False,
    ) -> OpenRouterAPIError:
        metadata = error.get("metadata") or {}
        code = error.get("code") or status_code
        try:
            effective_status = int(code)
        except (TypeError, ValueError):
            effective_status = status_code
        message = str(error.get("message") or "OpenRouter request failed")
        return OpenRouterAPIError(
            f"OpenRouter API error {code}: {message}",
            status_code=effective_status,
            error_type=metadata.get("error_type"),
            request_retries_exhausted=request_retries_exhausted,
        )

    @staticmethod
    def _is_retryable_api_error(error: OpenRouterAPIError) -> bool:
        retryable_types = {
            "rate_limit_exceeded",
            "provider_overloaded",
            "provider_unavailable",
            "server",
            "timeout",
        }
        return (
            error.status_code in RETRYABLE_STATUS_CODES
            or error.error_type in retryable_types
        )
