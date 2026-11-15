"""Direct Sarvam structured-completion and usage tests."""

import json
from typing import Any

import httpx
import pytest

from indic_bench.providers.sarvam import SarvamClient
from indic_bench.schemas import AgentModelConfig, DoctorQuestion


SETTINGS = AgentModelConfig(
    provider="sarvam",
    model="sarvam-105b",
    temperature=0.2,
    max_tokens=200,
    input_price_per_million=29.28,
    output_price_per_million=73.2,
    price_currency="INR",
)


async def no_sleep(_: float) -> None:
    return None


@pytest.mark.asyncio
async def test_sarvam_sends_full_messages_and_records_provider_usage() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "sarvam-call-1",
                "model": "sarvam-105b",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": (
                                '{"action":"ask","question":'
                                '"When did this begin?"}'
                            ),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 123,
                    "completion_tokens": 17,
                    "total_tokens": 140,
                },
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = SarvamClient(
        api_key="test-secret",
        client=http_client,
        max_retries=0,
        sleep=no_sleep,
    )
    messages = [
        {"role": "system", "content": "Doctor rules"},
        {"role": "user", "content": "Opening message"},
        {"role": "assistant", "content": "Earlier question"},
        {"role": "user", "content": "Earlier answer"},
    ]

    result = await client.complete_structured(
        settings=SETTINGS,
        messages=messages,
        output_type=DoctorQuestion,
        schema_name="doctor_question",
    )

    assert captured["messages"] == messages
    assert "provider" not in captured
    assert captured["reasoning_effort"] is None
    assert captured["response_format"]["type"] == "json_schema"
    assert result.metadata.provider == "Sarvam AI"
    assert result.metadata.usage.prompt_tokens == 123
    assert result.metadata.usage.completion_tokens == 17
    assert result.metadata.usage.total_tokens == 140
    assert result.metadata.usage.cost is None
    await http_client.aclose()
