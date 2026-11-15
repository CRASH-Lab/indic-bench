"""Regression tests for structured recovery and adaptive token limits."""

import httpx
import pytest

from indic_bench.providers.gemini import GeminiClient, GeminiStructuredOutputError
from indic_bench.providers.structured import validate_or_recover
from indic_bench.schemas import AgentModelConfig, DoctorQuestion
from pydantic import TypeAdapter


def test_recovers_one_schema_valid_object_from_preamble() -> None:
    output, recovered = validate_or_recover(
        TypeAdapter(DoctorQuestion),
        'Here is the JSON: {"action":"ask","question":"Have you had fever?"}',
    )
    assert output.question == "Have you had fever?"
    assert recovered is True


@pytest.mark.asyncio
async def test_gemini_retries_truncation_with_larger_limit() -> None:
    payloads = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json
        payloads.append(json.loads(request.content))
        number = len(payloads)
        content = ('{"action":' if number == 1 else
                   '{"action":"ask","question":"Have you had fever?"}')
        return httpx.Response(200, json={
            "responseId": f"attempt-{number}",
            "candidates": [{
                "content": {"parts": [{"text": content}]},
                "finishReason": "MAX_TOKENS" if number == 1 else "STOP",
            }],
            "usageMetadata": {"totalTokenCount": 10},
        })

    async def no_sleep(_: float) -> None:
        pass

    client = GeminiClient(
        api_key="test", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        max_retries=1, sleep=no_sleep,
    )
    result = await client.complete_structured(
        settings=AgentModelConfig(provider="gemini", model="test", max_tokens=100,
                                  max_retry_tokens=200),
        messages=[{"role": "user", "content": "hello"}],
        output_type=DoctorQuestion, schema_name="doctor_question",
    )
    assert payloads[0]["generationConfig"]["maxOutputTokens"] == 100
    assert payloads[1]["generationConfig"]["maxOutputTokens"] == 200
    assert payloads[1]["contents"][-1]["role"] == "user"
    assert [attempt.accepted for attempt in result.attempts] == [False, True]
    await client.aclose()
