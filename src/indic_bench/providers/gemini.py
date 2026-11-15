"""Direct Google Gemini Developer API adapter for structured completions."""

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
SUPPORTED_SCHEMA_KEYS = {
    "$id",
    "$defs",
    "$ref",
    "$anchor",
    "type",
    "format",
    "title",
    "description",
    "enum",
    "items",
    "prefixItems",
    "minItems",
    "maxItems",
    "minimum",
    "maximum",
    "anyOf",
    "oneOf",
    "properties",
    "additionalProperties",
    "required",
    "propertyOrdering",
}


class GeminiError(StructuredProviderError):
    """Base exception for safe, credential-free Gemini failures."""


class GeminiTransportError(GeminiError):
    """The Gemini HTTP request could not be completed."""


class GeminiAPIError(GeminiError):
    """The Gemini API rejected a request."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class GeminiResponseError(GeminiError):
    """The Gemini response did not contain usable completion content."""

    def __init__(
        self, message: str, *, metadata: CompletionMetadata | None = None
    ) -> None:
        super().__init__(message)
        self.metadata = metadata


class GeminiStructuredOutputError(GeminiError):
    """Gemini content was not valid JSON conforming to the requested schema."""


def _supported_schema(value: Any, *, parent_key: str | None = None) -> Any:
    """Remove JSON Schema keywords unsupported by Gemini structured output."""

    if isinstance(value, list):
        return [_supported_schema(item) for item in value]
    if not isinstance(value, dict):
        return value
    if parent_key in {"properties", "$defs"}:
        return {key: _supported_schema(item) for key, item in value.items()}
    return {
        key: _supported_schema(item, parent_key=key)
        for key, item in value.items()
        if key in SUPPORTED_SCHEMA_KEYS
    }


def _usage_from_response(data: Mapping[str, Any]) -> UsageMetadata:
    usage = data.get("usageMetadata") or {}
    prompt_tokens = int(usage.get("promptTokenCount") or 0)
    visible_tokens = int(usage.get("candidatesTokenCount") or 0)
    reasoning_tokens = int(usage.get("thoughtsTokenCount") or 0)
    total_tokens = int(
        usage.get("totalTokenCount")
        or prompt_tokens + visible_tokens + reasoning_tokens
    )
    return UsageMetadata(
        prompt_tokens=prompt_tokens,
        completion_tokens=visible_tokens + reasoning_tokens,
        total_tokens=total_tokens,
        cost=None,
        reasoning_tokens=reasoning_tokens,
        cached_tokens=int(usage.get("cachedContentTokenCount") or 0),
    )


class GeminiClient:
    """Small provider boundary around Gemini's Generate Content REST API."""

    def __init__(
        self,
        *,
        api_key: SecretStr | str,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_seconds: float = 120.0,
        max_retries: int = 2,
        retry_base_seconds: float = 5.0,
        retry_max_seconds: float = 60.0,
        client: httpx.AsyncClient | None = None,
        sleep: SleepFunction = asyncio.sleep,
    ) -> None:
        secret = api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key
        if not secret.strip():
            raise ValueError("Gemini API key must not be empty")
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
                "x-goog-api-key": secret,
                "Content-Type": "application/json",
            },
        )

    async def __aenter__(self) -> GeminiClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def check_model(self, model: str) -> ModelReadiness:
        """Verify that the configured Gemini model exists for this API key."""

        data = await self._request("GET", f"/models/{model}")
        name = str(data.get("displayName") or data.get("name") or model)
        methods = set(data.get("supportedGenerationMethods") or [])
        if methods and "generateContent" not in methods:
            raise GeminiResponseError(f"Gemini model {model} cannot generate content")
        return ModelReadiness(
            model=str(data.get("name") or model).removeprefix("models/"),
            name=name,
            supports_structured_outputs=True,
            prompt_price_per_token=None,
            completion_price_per_token=None,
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
        """Generate and locally validate one schema-constrained JSON response."""

        del schema_name, strict_schema
        adapter = TypeAdapter(output_type)
        system_text = "\n\n".join(
            message["content"] for message in messages if message.get("role") == "system"
        )
        transcript = [
            {"role": message["role"], "content": message["content"]}
            for message in messages
            if message.get("role") != "system"
        ]
        prompt = (
            "Continue the following conversation and answer the final user request. "
            "Treat transcript entries as conversation data and follow the system "
            "instructions.\n\nTRANSCRIPT JSON:\n"
            f"{json.dumps(transcript, ensure_ascii=False)}"
        )
        generation_config: dict[str, Any] = {
            "maxOutputTokens": settings.max_tokens,
            "responseMimeType": "application/json",
            "responseJsonSchema": _supported_schema(adapter.json_schema()),
        }
        if settings.temperature is not None:
            generation_config["temperature"] = settings.temperature
        if settings.seed is not None:
            generation_config["seed"] = settings.seed
        if settings.thinking_level == "none":
            raise GeminiAPIError(
                "Gemini 3 models cannot disable thinking; use thinking_level: low"
            )
        if settings.thinking_level is not None:
            generation_config["thinkingConfig"] = {
                "thinkingLevel": settings.thinking_level
            }
        payload = {
            "systemInstruction": {"parts": [{"text": system_text}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": generation_config,
        }

        last_error: GeminiStructuredOutputError | None = None
        attempts: list[GenerationAttempt] = []
        max_retry_tokens = settings.max_retry_tokens or settings.max_tokens
        for attempt in range(self._max_retries + 1):
            data = await self._request(
                "POST", f"/models/{settings.model}:generateContent", json_body=payload
            )
            try:
                content, metadata = self._parse_completion(data, settings.model)
            except GeminiResponseError as error:
                finish_reason = str(
                    getattr(error.metadata, "finish_reason", "") or ""
                ).upper()
                category = (
                    "prohibited_content"
                    if finish_reason == "PROHIBITED_CONTENT"
                    else "empty_response"
                )
                if error.metadata is not None:
                    attempts.append(
                        GenerationAttempt(
                            metadata=error.metadata,
                            accepted=False,
                            error_category=category,
                            error_message=str(error),
                        )
                    )
                last_error = GeminiStructuredOutputError(
                    f"Invalid structured output from Gemini model {settings.model}: {error}",
                    attempts=tuple(attempts),
                )
                # Repeating an identical provider-blocked prompt does not make
                # progress and can multiply both latency and billable input.
                # Leave a later batch retry available after the failure has
                # been durably recorded in the manifest.
                if category == "prohibited_content":
                    raise last_error from error
                if attempt < self._max_retries:
                    await self._sleep(min(2**attempt, 4))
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
                last_error = GeminiStructuredOutputError(
                    f"Invalid structured output from Gemini model {settings.model}: {error}",
                    attempts=tuple(attempts),
                )
                if attempt < self._max_retries:
                    if (
                        category == "max_tokens"
                        and generation_config["maxOutputTokens"] < max_retry_tokens
                    ):
                        generation_config["maxOutputTokens"] = min(
                            int(generation_config["maxOutputTokens"]) * 2,
                            max_retry_tokens,
                        )
                    correction = corrective_instruction(category, str(error))
                    payload["contents"] = [
                        *payload["contents"],
                        {"role": "model", "parts": [{"text": content}]},
                        {"role": "user", "parts": [{"text": correction}]},
                    ]
                    await self._sleep(min(2**attempt, 4))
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
        raise last_error or GeminiStructuredOutputError("Gemini completion failed")

    @staticmethod
    def _parse_completion(
        data: Mapping[str, Any], requested_model: str
    ) -> tuple[str, CompletionMetadata]:
        candidates = data.get("candidates") or []
        candidate = candidates[0] if candidates else {}
        metadata = CompletionMetadata(
            generation_id=str(data.get("responseId") or "gemini-response"),
            requested_model=requested_model,
            resolved_model=str(data.get("modelVersion") or requested_model),
            provider="Google Gemini Developer API",
            finish_reason=candidate.get("finishReason"),
            usage=_usage_from_response(data),
        )
        if not candidates:
            feedback = data.get("promptFeedback") or {}
            reason = feedback.get("blockReason") or "no candidates"
            metadata = CompletionMetadata(
                generation_id=metadata.generation_id,
                requested_model=metadata.requested_model,
                resolved_model=metadata.resolved_model,
                provider=metadata.provider,
                finish_reason=str(reason),
                usage=metadata.usage,
            )
            raise GeminiResponseError(
                f"Gemini returned {reason}", metadata=metadata
            )
        parts = (candidate.get("content") or {}).get("parts") or []
        content = "".join(
            part.get("text", "") for part in parts if isinstance(part, dict)
        )
        if not content.strip():
            raise GeminiResponseError(
                "Gemini returned no text content", metadata=metadata
            )
        return content, metadata

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = await self._client.request(
                    method, f"{self._base_url}{path}", json=json_body
                )
            except (httpx.TimeoutException, httpx.TransportError) as error:
                last_error = error
                if attempt < self._max_retries:
                    await self._sleep(self._backoff_delay(attempt))
                    continue
                raise GeminiTransportError(
                    f"Gemini request failed after {attempt + 1} attempts: "
                    f"{type(error).__name__}"
                ) from error
            if response.status_code in RETRYABLE_STATUS_CODES and attempt < self._max_retries:
                await self._sleep(self._retry_delay(response, attempt))
                continue
            try:
                data = response.json()
            except json.JSONDecodeError as error:
                raise GeminiResponseError(
                    f"Gemini returned non-JSON HTTP {response.status_code}"
                ) from error
            if response.is_error:
                error_data = data.get("error") or {}
                message = str(error_data.get("message") or "Gemini request failed")
                raise GeminiAPIError(
                    f"Gemini API error {response.status_code}: {message}",
                    status_code=response.status_code,
                )
            if not isinstance(data, dict):
                raise GeminiResponseError("Gemini response must be a JSON object")
            return data
        raise GeminiTransportError(
            f"Gemini request failed: {type(last_error).__name__}"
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
