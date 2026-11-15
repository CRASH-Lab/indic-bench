"""Direct Gemini provider tests using HTTPX's in-memory transport."""

import json
from typing import Any

import httpx
import pytest

from indic_bench.providers.gemini import (
    GeminiAPIError,
    GeminiClient,
    GeminiStructuredOutputError,
)
from indic_bench.schemas import AgentModelConfig, DoctorQuestion


SETTINGS = AgentModelConfig(
    provider="gemini",
    model="gemini-3.7-flash",
    temperature=None,
    max_tokens=250,
    thinking_level="low",
)


async def no_sleep(_: float) -> None:
    return None


def completion_response(content: str) -> dict[str, Any]:
    return {
        "responseId": "gemini-test-response",
        "modelVersion": "gemini-3.7-flash",
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": content}]},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 100,
            "candidatesTokenCount": 12,
            "thoughtsTokenCount": 8,
            "totalTokenCount": 120,
        },
    }


def make_client(handler: httpx.AsyncBaseTransport, *, retries: int = 0) -> GeminiClient:
    return GeminiClient(
        api_key="test-secret",
        client=httpx.AsyncClient(transport=handler),
        max_retries=retries,
        sleep=no_sleep,
    )


@pytest.mark.asyncio
async def test_structured_completion_builds_gemini_payload_and_usage() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(
            200,
            json=completion_response(
                '{"action":"ask","question":"Have you had fever?"}'
            ),
        )

    client = make_client(httpx.MockTransport(handler))
    result = await client.complete_structured(
        settings=SETTINGS,
        messages=[
            {"role": "system", "content": "Return JSON."},
            {"role": "user", "content": "I feel weak."},
        ],
        output_type=DoctorQuestion,
        schema_name="doctor_question",
    )

    config = captured["generationConfig"]
    assert config["maxOutputTokens"] == 250
    assert config["thinkingConfig"] == {"thinkingLevel": "low"}
    assert config["responseMimeType"] == "application/json"
    assert "properties" in config["responseJsonSchema"]
    assert "temperature" not in config
    assert result.output.question == "Have you had fever?"
    assert result.metadata.usage.completion_tokens == 20
    assert result.metadata.usage.reasoning_tokens == 8
    await client.aclose()


@pytest.mark.asyncio
async def test_structured_completion_sends_temperature_and_seed() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(
            200,
            json=completion_response(
                '{"action":"ask","question":"Have you had fever?"}'
            ),
        )

    client = make_client(httpx.MockTransport(handler))
    await client.complete_structured(
        settings=SETTINGS.model_copy(update={"temperature": 0, "seed": 7}),
        messages=[{"role": "user", "content": "I feel weak."}],
        output_type=DoctorQuestion,
        schema_name="doctor_question",
    )

    assert captured["generationConfig"]["temperature"] == 0
    assert captured["generationConfig"]["seed"] == 7
    await client.aclose()


@pytest.mark.asyncio
async def test_thinking_none_is_rejected_for_gemini() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request should be sent")

    client = make_client(httpx.MockTransport(handler))
    with pytest.raises(GeminiAPIError, match="cannot disable thinking"):
        await client.complete_structured(
            settings=SETTINGS.model_copy(update={"thinking_level": "none"}),
            messages=[{"role": "user", "content": "I feel weak."}],
            output_type=DoctorQuestion,
            schema_name="doctor_question",
        )
    await client.aclose()


@pytest.mark.asyncio
async def test_model_readiness_uses_models_endpoint() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/models/gemini-3.7-flash")
        return httpx.Response(
            200,
            json={
                "name": "models/gemini-3.7-flash",
                "displayName": "Gemini 3.7 Flash",
                "supportedGenerationMethods": ["generateContent"],
            },
        )

    client = make_client(httpx.MockTransport(handler))
    result = await client.check_model("gemini-3.7-flash")
    assert result.model == "gemini-3.7-flash"
    assert result.supports_structured_outputs is True
    await client.aclose()


@pytest.mark.asyncio
async def test_empty_content_is_retried_then_rejected() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "responseId": f"empty-{calls}",
                "candidates": [],
                "usageMetadata": {
                    "promptTokenCount": 25,
                    "totalTokenCount": 25,
                },
            },
        )

    client = make_client(httpx.MockTransport(handler), retries=1)
    with pytest.raises(GeminiStructuredOutputError, match="no candidates") as error:
        await client.complete_structured(
            settings=SETTINGS,
            messages=[{"role": "user", "content": "Hello"}],
            output_type=DoctorQuestion,
            schema_name="doctor_question",
        )
    assert calls == 2
    assert len(error.value.attempts) == 2
    assert sum(
        attempt.metadata.usage.total_tokens for attempt in error.value.attempts
    ) == 50
    await client.aclose()


@pytest.mark.asyncio
async def test_prohibited_content_is_classified_and_not_retried() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "responseId": "blocked-response",
                "candidates": [],
                "promptFeedback": {"blockReason": "PROHIBITED_CONTENT"},
                "usageMetadata": {
                    "promptTokenCount": 25,
                    "totalTokenCount": 25,
                },
            },
        )

    client = make_client(httpx.MockTransport(handler), retries=4)
    with pytest.raises(
        GeminiStructuredOutputError, match="PROHIBITED_CONTENT"
    ) as error:
        await client.complete_structured(
            settings=SETTINGS,
            messages=[{"role": "user", "content": "Hello"}],
            output_type=DoctorQuestion,
            schema_name="doctor_question",
        )

    assert calls == 1
    assert len(error.value.attempts) == 1
    assert error.value.attempts[0].error_category == "prohibited_content"
    assert error.value.attempts[0].metadata.finish_reason == "PROHIBITED_CONTENT"
    await client.aclose()


@pytest.mark.asyncio
async def test_retryable_error_honors_retry_after_header() -> None:
    calls = 0
    delays: list[float] = []

    async def record_sleep(delay: float) -> None:
        delays.append(delay)

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                503,
                headers={"Retry-After": "17"},
                json={"error": {"message": "high demand"}},
            )
        return httpx.Response(
            200,
            json=completion_response(
                '{"action":"ask","question":"Have you had fever?"}'
            ),
        )

    client = GeminiClient(
        api_key="test-secret",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        max_retries=1,
        retry_base_seconds=5,
        retry_max_seconds=60,
        sleep=record_sleep,
    )
    result = await client.complete_structured(
        settings=SETTINGS,
        messages=[{"role": "user", "content": "Hello"}],
        output_type=DoctorQuestion,
        schema_name="doctor_question",
    )

    assert result.output.question == "Have you had fever?"
    assert delays == [17]
    await client.aclose()
