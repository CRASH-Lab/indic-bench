"""Provider-boundary tests for JevClient using HTTPX's in-memory transport."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from decision_models_pipeline.jev_client import (
    JevAPIError,
    JevClient,
    JevResponseError,
    JevTransportError,
)


async def no_sleep(_: float) -> None:
    return None


def decisions_response(answers: dict[str, Any], **usage: Any) -> dict[str, Any]:
    return {
        "id": "gen-dec-test",
        "model": "typesafe/jev-1.13-20260917",
        "provider": "TypeSafe",
        "answers": answers,
        "usage": {
            "input_tokens": usage.get("input_tokens", 100),
            "output_tokens": usage.get("output_tokens", 20),
            "cost": usage.get("cost", 0.00001),
        },
    }


def make_client(
    handler: httpx.MockTransport,
    *,
    retries: int = 0,
    sleep: Any = no_sleep,
) -> JevClient:
    http_client = httpx.AsyncClient(transport=handler)
    return JevClient(
        api_key="test-secret",
        client=http_client,
        max_retries=retries,
        sleep=sleep,
        retry_base_seconds=0.01,
        retry_max_seconds=0.02,
    )


@pytest.mark.asyncio
async def test_submit_decisions_posts_to_alpha_decisions_and_parses_answers() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        captured["auth"] = request.headers.get("authorization")
        return httpx.Response(
            200,
            json=decisions_response(
                {
                    "R1_001": {"type": "noul", "noul": 0.92},
                    "R2_diagnosis": {
                        "type": "choice",
                        "choice": "2",
                        "confidence": 0.7,
                        "probabilities": {"1": 0.1, "2": 0.7},
                    },
                }
            ),
        )

    client = make_client(httpx.MockTransport(handler))
    result = await client.submit_decisions(
        model="typesafe/jev-latest",
        state={"conversation": "..."},
        questions={
            "R1_001": {
                "type": "noul",
                "instructions": "Did the Doctor ask about onset?",
                "criteria": {"true": "yes", "false": "no"},
            },
            "R2_diagnosis": {
                "type": "choice",
                "instructions": "Which diagnosis matches?",
                "criteria": {"1": "Disease A", "2": "Disease B"},
            },
        },
    )

    assert captured["url"] == "https://openrouter.ai/api/alpha/decisions"
    assert captured["body"]["model"] == "typesafe/jev-latest"
    assert captured["auth"] == "Bearer test-secret"
    assert result.answers["R1_001"]["noul"] == 0.92
    assert result.answers["R2_diagnosis"]["choice"] == "2"
    assert result.usage.input_tokens == 100
    assert result.usage.output_tokens == 20
    assert result.usage.cost == 0.00001


@pytest.mark.asyncio
async def test_missing_answer_raises_response_error() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=decisions_response({}))

    client = make_client(httpx.MockTransport(handler))
    with pytest.raises(JevResponseError, match="missing answers"):
        await client.submit_decisions(
            model="typesafe/jev-latest",
            state={},
            questions={
                "R1_001": {
                    "type": "noul",
                    "instructions": "x",
                    "criteria": {"true": "y", "false": "n"},
                }
            },
        )


@pytest.mark.asyncio
async def test_out_of_range_noul_raises_response_error() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json=decisions_response({"R1_001": {"type": "noul", "noul": 1.5}})
        )

    client = make_client(httpx.MockTransport(handler))
    with pytest.raises(JevResponseError, match=r"must be in \[0, 1\]"):
        await client.submit_decisions(
            model="typesafe/jev-latest",
            state={},
            questions={
                "R1_001": {
                    "type": "noul",
                    "instructions": "x",
                    "criteria": {"true": "y", "false": "n"},
                }
            },
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [503, 520, 522])
async def test_retryable_status_is_retried_then_succeeds(status: int) -> None:
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(status, json={"error": {"message": "overloaded"}})
        return httpx.Response(
            200, json=decisions_response({"R1_001": {"type": "noul", "noul": 0.1}})
        )

    client = make_client(httpx.MockTransport(handler), retries=1)
    result = await client.submit_decisions(
        model="typesafe/jev-latest",
        state={},
        questions={
            "R1_001": {
                "type": "noul",
                "instructions": "x",
                "criteria": {"true": "y", "false": "n"},
            }
        },
    )
    assert attempts["count"] == 2
    assert client.retry_attempts_used == 1
    assert result.answers["R1_001"]["noul"] == 0.1


@pytest.mark.asyncio
async def test_non_retryable_status_raises_api_error() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(402, json={"error": {"message": "Insufficient credits"}})

    client = make_client(httpx.MockTransport(handler))
    with pytest.raises(JevAPIError) as excinfo:
        await client.submit_decisions(
            model="typesafe/jev-latest",
            state={},
            questions={
                "R1_001": {
                    "type": "noul",
                    "instructions": "x",
                    "criteria": {"true": "y", "false": "n"},
                }
            },
        )
    assert excinfo.value.status_code == 402
    assert "Insufficient credits" in str(excinfo.value)


@pytest.mark.asyncio
async def test_transport_failure_raises_after_retries_exhausted() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom")

    client = make_client(httpx.MockTransport(handler), retries=1)
    with pytest.raises(JevTransportError):
        await client.submit_decisions(
            model="typesafe/jev-latest",
            state={},
            questions={
                "R1_001": {
                    "type": "noul",
                    "instructions": "x",
                    "criteria": {"true": "y", "false": "n"},
                }
            },
        )


@pytest.mark.asyncio
async def test_empty_questions_rejected_without_a_request() -> None:
    called = {"value": False}

    def handler(_: httpx.Request) -> httpx.Response:
        called["value"] = True
        return httpx.Response(200, json=decisions_response({}))

    client = make_client(httpx.MockTransport(handler))
    with pytest.raises(ValueError, match="must not be empty"):
        await client.submit_decisions(model="typesafe/jev-latest", state={}, questions={})
    assert called["value"] is False


@pytest.mark.asyncio
async def test_extra_body_fields_are_sent_without_overriding_required_fields() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200, json=decisions_response({"q": {"type": "noul", "noul": 0.5}})
        )

    client = JevClient(
        api_key="test-secret",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        extra_body={"max_len": 2048, "head_max_len": 512},
        max_retries=0,
        sleep=no_sleep,
    )
    await client.submit_decisions(
        model="laya", state="s", questions={"q": {"type": "noul", "instructions": "?"}}
    )
    assert captured["body"]["max_len"] == 2048
    assert captured["body"]["head_max_len"] == 512
    assert captured["body"]["model"] == "laya"
    assert set(captured["body"]["questions"]) == {"q"}
    await client.aclose()
