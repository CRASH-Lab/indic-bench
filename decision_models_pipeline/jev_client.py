"""Async client for OpenRouter's alpha Decisions API (TypeSafe's Jev).

Jev is not called through OpenRouter's Chat Completions API used elsewhere
in this project (``indic_bench.providers.openrouter.OpenRouterClient``). It
has its own endpoint, request shape, and response shape:

    POST {base_url}/alpha/decisions
    Authorization: Bearer <OPENROUTER_API_KEY>

    {
      "model": "~typesafe/jev-latest",
      "state": <string | object | array, shared context>,
      "questions": {
        "<key>": {
          "type": "noul" | "choice" | "score",
          "instructions": <string>,
          "criteria": <depends on type, see below>
        },
        ...
      }
    }

``noul`` criteria is ``{"true": "...", "false": "..."}``; the answer is
``{"type": "noul", "noul": <0.0-1.0 probability>}``.

``choice`` criteria is ``{"<option key>": "<description>", ...}``; the
answer is ``{"type": "choice", "choice": "<option key>", "confidence":
<0.0-1.0|null>, "probabilities": {"<option key>": <0.0-1.0>, ...}}``.

This module does not use the ``score`` question type (2-10 discrete
levels); this pipeline's rubrics are already binary (R1/R3) or a fixed
five-way choice (R2), so ``noul`` and ``choice`` map onto them directly.

The endpoint is still labelled alpha by OpenRouter, so this client keeps the
response parsing intentionally defensive (checks presence and value ranges)
rather than assuming a stable, versioned schema.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

import httpx


SleepFunction = Callable[[float], Awaitable[None]]

# 429/5xx are generic retryable gateway conditions; 524/529 are the
# timeout/provider-error codes OpenRouter's Decisions reference documents
# in addition to the standard set used by indic_bench.providers.openrouter.
RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529}


class JevError(RuntimeError):
    """Base error for the Jev Decisions client."""


class JevTransportError(JevError):
    """The HTTP request could not be completed."""


class JevAPIError(JevError):
    """OpenRouter or TypeSafe rejected the Decisions request."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class JevResponseError(JevError):
    """The Decisions response was missing or malformed for a requested question."""


@dataclass(frozen=True)
class DecisionsUsage:
    """Per-call accounting; Jev is priced per input token, $0 output."""

    input_tokens: int
    output_tokens: int
    cost: float | None


@dataclass(frozen=True)
class DecisionsResponse:
    """One parsed response to a batch of typed questions."""

    id: str
    model: str
    provider: str | None
    answers: dict[str, dict[str, Any]]
    usage: DecisionsUsage


class JevClient:
    """Small provider boundary around OpenRouter's alpha Decisions endpoint."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://openrouter.ai/api",
        decisions_path: str = "/alpha/decisions",
        auth_scheme: str = "Bearer",
        extra_body: Mapping[str, Any] | None = None,
        timeout_seconds: float = 60.0,
        max_retries: int = 4,
        retry_base_seconds: float = 5.0,
        retry_max_seconds: float = 60.0,
        client: httpx.AsyncClient | None = None,
        sleep: SleepFunction = asyncio.sleep,
    ) -> None:
        if not api_key.strip():
            raise ValueError("Jev/OpenRouter API key must not be empty")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if retry_base_seconds <= 0:
            raise ValueError("retry_base_seconds must be positive")
        if retry_max_seconds < retry_base_seconds:
            raise ValueError(
                "retry_max_seconds must be greater than or equal to retry_base_seconds"
            )

        self._base_url = base_url.rstrip("/")
        self._extra_body = dict(extra_body or {})
        # Baseten serves the same request/response contract directly at
        # /v1/systemone with "Api-Key" auth; OpenRouter is the default.
        self._decisions_path = "/" + decisions_path.strip("/")
        self._max_retries = max_retries
        self._retry_base_seconds = retry_base_seconds
        self._retry_max_seconds = retry_max_seconds
        self._sleep = sleep
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout_seconds))
        # Applied unconditionally, even onto a caller-supplied client (tests
        # inject one via httpx.MockTransport), so auth is never silently
        # dropped depending on construction path.
        self._client.headers.update(
            {
                "Authorization": f"{auth_scheme} {api_key}",
                "Content-Type": "application/json",
                "X-Title": "Indic Bench (decision_models_pipeline)",
            }
        )
        self.retry_attempts_used = 0

    async def __aenter__(self) -> JevClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the internally owned HTTP connection pool."""

        if self._owns_client:
            await self._client.aclose()

    async def submit_decisions(
        self,
        *,
        model: str,
        state: Any,
        questions: Mapping[str, Mapping[str, Any]],
    ) -> DecisionsResponse:
        """POST one batch of typed questions and validate the typed answers.

        A single request may mix ``noul`` and ``choice`` questions freely;
        the Decisions API keys every answer by the same question key.
        """

        if not questions:
            raise ValueError("questions must not be empty")
        payload = {
            **self._extra_body,
            "model": model,
            "state": state,
            "questions": dict(questions),
        }
        data = await self._request(payload)
        return self._parse_response(data, requested_keys=set(questions))

    async def _request(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        last_transport_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = await self._client.request(
                    "POST",
                    f"{self._base_url}{self._decisions_path}",
                    json=payload,
                )
            except (httpx.TimeoutException, httpx.TransportError) as error:
                last_transport_error = error
                if attempt < self._max_retries:
                    self.retry_attempts_used += 1
                    await self._sleep(self._backoff_delay(attempt))
                    continue
                raise JevTransportError(
                    f"Jev Decisions request failed after {attempt + 1} attempts: "
                    f"{type(error).__name__}"
                ) from error

            if (
                response.status_code in RETRYABLE_STATUS_CODES
                and attempt < self._max_retries
            ):
                self.retry_attempts_used += 1
                await self._sleep(self._retry_delay(response, attempt))
                continue

            try:
                data = response.json()
            except ValueError as error:
                raise JevResponseError(
                    f"Jev Decisions returned non-JSON HTTP {response.status_code}"
                ) from error
            if response.is_error:
                raise self._api_error(data, response.status_code)
            if not isinstance(data, dict):
                raise JevResponseError("Jev Decisions response must be a JSON object")
            return data

        raise JevTransportError(
            f"Jev Decisions request failed: {type(last_transport_error).__name__}"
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
        return min(self._retry_base_seconds * (2**attempt), self._retry_max_seconds)

    @staticmethod
    def _api_error(data: Any, status_code: int) -> JevAPIError:
        message = "Jev Decisions request failed"
        if isinstance(data, dict):
            error_body = data.get("error")
            if isinstance(error_body, dict) and error_body.get("message"):
                message = str(error_body["message"])
            elif isinstance(error_body, str) and error_body:
                message = error_body
        return JevAPIError(
            f"Jev Decisions API error {status_code}: {message}",
            status_code=status_code,
        )

    @staticmethod
    def _parse_response(
        data: Mapping[str, Any], *, requested_keys: set[str]
    ) -> DecisionsResponse:
        answers = data.get("answers")
        if not isinstance(answers, dict):
            raise JevResponseError("Jev Decisions response is missing 'answers'")
        missing = requested_keys - set(answers)
        if missing:
            raise JevResponseError(
                f"Jev Decisions response is missing answers for: {sorted(missing)}"
            )
        for key in requested_keys:
            answer = answers[key]
            if not isinstance(answer, dict) or "type" not in answer:
                raise JevResponseError(
                    f"Jev Decisions answer for {key!r} is malformed"
                )
            answer_type = answer["type"]
            if answer_type == "noul":
                noul = answer.get("noul")
                if not isinstance(noul, (int, float)) or not (
                    0.0 <= float(noul) <= 1.0
                ):
                    raise JevResponseError(
                        f"Jev Decisions noul answer for {key!r} must be in [0, 1]"
                    )
            elif answer_type == "choice":
                if not isinstance(answer.get("choice"), str):
                    raise JevResponseError(
                        f"Jev Decisions choice answer for {key!r} is missing 'choice'"
                    )
            else:
                raise JevResponseError(
                    f"Jev Decisions answer for {key!r} has unsupported type "
                    f"{answer_type!r}"
                )
        usage_body = data.get("usage") or {}
        usage = DecisionsUsage(
            input_tokens=int(usage_body.get("input_tokens") or 0),
            output_tokens=int(usage_body.get("output_tokens") or 0),
            cost=(
                float(usage_body["cost"])
                if usage_body.get("cost") is not None
                else None
            ),
        )
        return DecisionsResponse(
            id=str(data.get("id") or "jev-decision"),
            model=str(data.get("model") or ""),
            provider=data.get("provider"),
            answers=answers,
            usage=usage,
        )
