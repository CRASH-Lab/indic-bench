"""Provider-boundary tests using HTTPX's in-memory transport."""

import json
from typing import Any

import httpx
import pytest

from indic_bench.providers.openrouter import OpenRouterAPIError, OpenRouterClient
from indic_bench.schemas import AgentModelConfig, DoctorFinalResponse, DoctorQuestion


MODEL_SETTINGS = AgentModelConfig(
    model="test/low-cost-model",
    temperature=0.2,
    seed=12345,
    thinking_level="low",
    provider_order=["deepinfra/fp8"],
    allow_fallbacks=False,
    max_tokens=100,
)


async def no_sleep(_: float) -> None:
    return None


def completion_response(content: str) -> dict[str, Any]:
    return {
        "id": "gen-test",
        "model": "test/low-cost-model",
        "provider": "Test Provider",
        "choices": [
            {
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 10,
            "total_tokens": 30,
            "cost": 0.00001,
            "completion_tokens_details": {"reasoning_tokens": 2},
            "prompt_tokens_details": {"cached_tokens": 4},
        },
    }


def make_client(
    handler: httpx.AsyncBaseTransport | httpx.MockTransport,
    *,
    retries: int = 0,
    sleep: Any = no_sleep,
    retry_base_seconds: float = 5.0,
    retry_max_seconds: float = 60.0,
) -> OpenRouterClient:
    http_client = httpx.AsyncClient(transport=handler)
    return OpenRouterClient(
        api_key="test-secret",
        client=http_client,
        max_retries=retries,
        sleep=sleep,
        retry_base_seconds=retry_base_seconds,
        retry_max_seconds=retry_max_seconds,
    )


@pytest.mark.asyncio
async def test_structured_completion_returns_validated_output_and_usage() -> None:
    captured_payload: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payload.update(json.loads(request.content))
        return httpx.Response(
            200,
            json=completion_response(
                '{"action":"ask","question":"When did the weakness begin?"}'
            ),
        )

    client = make_client(httpx.MockTransport(handler))
    result = await client.complete_structured(
        settings=MODEL_SETTINGS,
        messages=[{"role": "user", "content": "I feel weak."}],
        output_type=DoctorQuestion,
        schema_name="doctor_question",
    )

    assert result.output.question == "When did the weakness begin?"
    assert result.metadata.usage.total_tokens == 30
    assert result.metadata.usage.cost == 0.00001
    assert captured_payload["response_format"]["json_schema"]["strict"] is True
    assert captured_payload["provider"]["require_parameters"] is True
    assert captured_payload["provider"]["order"] == ["deepinfra/fp8"]
    assert captured_payload["provider"]["allow_fallbacks"] is False
    assert captured_payload["seed"] == 12345
    assert captured_payload["reasoning"] == {"effort": "low"}


@pytest.mark.asyncio
async def test_fixed_rank_dictionary_is_sent_as_strict_object_properties() -> None:
    captured_payload: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payload.update(json.loads(request.content))
        return httpx.Response(
            200,
            json=completion_response(
                json.dumps(
                    {
                        "action": "finish",
                        "diagnosis_top_5": {
                            str(rank): f"Diagnosis {rank}" for rank in range(1, 6)
                        },
                        "clinical_support": (
                            "The visible consultation findings support this ranked "
                            "differential diagnosis and management plan."
                        ),
                        "management": ["Arrange an appropriate clinical assessment."],
                    }
                )
            ),
        )

    client = make_client(httpx.MockTransport(handler))
    await client.complete_structured(
        settings=MODEL_SETTINGS,
        messages=[{"role": "user", "content": "Finish the consultation."}],
        output_type=DoctorFinalResponse,
        schema_name="doctor_final_response",
    )

    schema = captured_payload["response_format"]["json_schema"]["schema"]
    diagnosis = schema["properties"]["diagnosis_top_5"]
    assert set(diagnosis["properties"]) == {"1", "2", "3", "4", "5"}
    assert diagnosis["required"] == ["1", "2", "3", "4", "5"]
    assert diagnosis["additionalProperties"] is False
    assert "propertyNames" not in diagnosis


@pytest.mark.asyncio
async def test_json_object_mode_supports_locally_validated_union_contracts() -> None:
    captured_payload: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payload.update(json.loads(request.content))
        return httpx.Response(
            200,
            json=completion_response(
                '{"action":"ask","question":"Have you had fever?"}'
            ),
        )

    client = make_client(httpx.MockTransport(handler))
    result = await client.complete_structured(
        settings=MODEL_SETTINGS,
        messages=[{"role": "user", "content": "I feel weak."}],
        output_type=DoctorQuestion,
        schema_name="doctor_response",
        strict_schema=False,
    )

    assert result.output.action == "ask"
    assert captured_payload["response_format"] == {"type": "json_object"}


@pytest.mark.asyncio
async def test_optional_temperature_is_omitted_from_request() -> None:
    captured_payload: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payload.update(json.loads(request.content))
        return httpx.Response(
            200,
            json=completion_response(
                '{"action":"ask","question":"Have you had fever?"}'
            ),
        )

    client = make_client(httpx.MockTransport(handler))
    await client.complete_structured(
        settings=AgentModelConfig(
            model="test/no-temperature-model",
            temperature=None,
            max_tokens=100,
        ),
        messages=[{"role": "user", "content": "I feel weak."}],
        output_type=DoctorQuestion,
        schema_name="doctor_question",
    )

    assert "temperature" not in captured_payload


@pytest.mark.asyncio
async def test_retryable_status_honors_retry_after() -> None:
    calls = 0
    delays: list[float] = []

    async def record_sleep(delay: float) -> None:
        delays.append(delay)

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "0.25"},
                json={"error": {"code": 429, "message": "Rate limited"}},
            )
        return httpx.Response(
            200,
            json=completion_response(
                '{"action":"ask","question":"Have you had fever?"}'
            ),
        )

    client = make_client(
        httpx.MockTransport(handler),
        retries=1,
        sleep=record_sleep,
    )
    await client.complete_structured(
        settings=MODEL_SETTINGS,
        messages=[{"role": "user", "content": "I feel weak."}],
        output_type=DoctorQuestion,
        schema_name="doctor_question",
    )

    assert calls == 2
    assert delays == [0.25]


@pytest.mark.asyncio
async def test_rate_limit_uses_exponential_backoff_without_nested_retries() -> None:
    calls = 0
    delays: list[float] = []

    async def record_sleep(delay: float) -> None:
        delays.append(delay)

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            429,
            json={"error": {"code": 429, "message": "Rate limited"}},
        )

    client = make_client(
        httpx.MockTransport(handler),
        retries=4,
        sleep=record_sleep,
        retry_base_seconds=5,
        retry_max_seconds=60,
    )
    with pytest.raises(OpenRouterAPIError) as error:
        await client.complete_structured(
            settings=MODEL_SETTINGS,
            messages=[{"role": "user", "content": "I feel weak."}],
            output_type=DoctorQuestion,
            schema_name="doctor_question",
        )

    assert calls == 5
    assert delays == [5, 10, 20, 40]
    assert error.value.request_retries_exhausted is True


@pytest.mark.asyncio
async def test_invalid_model_json_is_retried() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        content = (
            "not-json"
            if calls == 1
            else '{"action":"ask","question":"Have you lost weight?"}'
        )
        return httpx.Response(200, json=completion_response(content))

    client = make_client(httpx.MockTransport(handler), retries=1)
    result = await client.complete_structured(
        settings=MODEL_SETTINGS,
        messages=[{"role": "user", "content": "I feel weak."}],
        output_type=DoctorQuestion,
        schema_name="doctor_question",
    )

    assert calls == 2
    assert result.output.action == "ask"
    assert len(result.all_metadata) == 2


@pytest.mark.asyncio
async def test_embedded_retryable_provider_error_is_retried() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                200,
                json={
                    "error": {
                        "code": 502,
                        "message": "Provider unavailable",
                        "metadata": {"error_type": "provider_unavailable"},
                    }
                },
            )
        return httpx.Response(
            200,
            json=completion_response(
                '{"action":"ask","question":"Have you had fever?"}'
            ),
        )

    client = make_client(httpx.MockTransport(handler), retries=1)
    result = await client.complete_structured(
        settings=MODEL_SETTINGS,
        messages=[{"role": "user", "content": "I feel weak."}],
        output_type=DoctorQuestion,
        schema_name="doctor_question",
    )

    assert calls == 2
    assert result.output.action == "ask"


@pytest.mark.asyncio
async def test_api_errors_are_typed_without_exposing_key() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={
                "error": {
                    "code": 401,
                    "message": "Invalid credentials",
                    "metadata": {"error_type": "authentication"},
                }
            },
        )

    client = make_client(httpx.MockTransport(handler))
    with pytest.raises(OpenRouterAPIError) as error:
        await client.check_model("test/model")

    assert error.value.status_code == 401
    assert error.value.error_type == "authentication"
    assert "test-secret" not in str(error.value)


@pytest.mark.asyncio
async def test_model_readiness_reports_capability_and_pricing() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": {
                    "id": "test/low-cost-model",
                    "name": "Low Cost Model",
                    "supported_parameters": ["response_format", "temperature"],
                    "pricing": {"prompt": "0.0000001", "completion": "0.0000004"},
                }
            },
        )

    client = make_client(httpx.MockTransport(handler))
    readiness = await client.check_model("test/low-cost-model")

    assert readiness.supports_structured_outputs is True
    assert readiness.prompt_price_per_token == "0.0000001"
