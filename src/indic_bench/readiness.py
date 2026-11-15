"""Small live checks for configured doctor and patient models."""

from __future__ import annotations

from contextlib import AsyncExitStack
from typing import Any

from indic_bench.agents.base import AgentProtocolError
from indic_bench.agents.doctor import DoctorAgent
from indic_bench.agents.patient import PatientAgent
from indic_bench.providers.gemini import GeminiClient
from indic_bench.providers.openrouter import OpenRouterClient, StructuredCompletion
from indic_bench.providers.sarvam import SarvamClient
from indic_bench.schemas import (
    ApplicationConfig,
    DoctorQuestion,
)


def _price_per_million(price_per_token: str | None) -> float | None:
    return round(float(price_per_token) * 1_000_000, 6) if price_per_token else None


def _completion_summary(completion: StructuredCompletion[Any]) -> dict[str, Any]:
    if completion.metadata is None:
        return {
            "resolved_model": None,
            "provider": "deterministic_pipeline",
            "finish_reason": None,
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cost": 0,
            },
        }
    usage = completion.metadata.usage
    return {
        "resolved_model": completion.metadata.resolved_model,
        "provider": completion.metadata.provider,
        "finish_reason": completion.metadata.finish_reason,
        "usage": {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
            "cost": usage.cost,
        },
    }


async def check_configured_models(config: ApplicationConfig) -> dict[str, Any]:
    """Check model metadata and perform one tiny structured call per agent."""

    configured_providers = {
        config.models.doctor.provider,
        config.models.patient.provider,
    }
    if config.conversation.target_language != "English":
        configured_providers.add(config.models.translator.provider)
    async with AsyncExitStack() as stack:
        providers: dict[str, Any] = {}
        if "openrouter" in configured_providers:
            if config.openrouter.api_key is None:
                raise ValueError("OPENROUTER_API_KEY is required for live model checks")
            providers["openrouter"] = await stack.enter_async_context(
                OpenRouterClient(
                    api_key=config.openrouter.api_key,
                    base_url=str(config.openrouter.base_url),
                    max_retries=config.openrouter.max_retries,
                    retry_base_seconds=config.openrouter.retry_base_seconds,
                    retry_max_seconds=config.openrouter.retry_max_seconds,
                )
            )
        if "gemini" in configured_providers:
            if config.gemini.api_key is None:
                raise ValueError("GEMINI_API_KEY is required for live model checks")
            providers["gemini"] = await stack.enter_async_context(
                GeminiClient(
                    api_key=config.gemini.api_key,
                    base_url=str(config.gemini.base_url),
                    timeout_seconds=config.gemini.timeout_seconds,
                    max_retries=config.gemini.max_retries,
                    retry_base_seconds=config.gemini.retry_base_seconds,
                    retry_max_seconds=config.gemini.retry_max_seconds,
                )
            )
        if "sarvam" in configured_providers:
            if config.sarvam.api_key is None:
                raise ValueError("SARVAM_API_KEY is required for live model checks")
            providers["sarvam"] = await stack.enter_async_context(
                SarvamClient(
                    api_key=config.sarvam.api_key,
                    base_url=str(config.sarvam.base_url),
                    max_retries=(
                        config.conversation.failure_policy.invalid_response_retries
                    ),
                )
            )
        doctor_provider = providers[config.models.doctor.provider]
        patient_provider = providers[config.models.patient.provider]
        doctor_model = await doctor_provider.check_model(config.models.doctor.model)
        patient_model = await patient_provider.check_model(config.models.patient.model)
        doctor_agent = DoctorAgent(
            provider=doctor_provider,
            settings=config.models.doctor,
            system_prompt=config.prompts.doctor,
            target_language=config.conversation.target_language,
            max_questions=config.conversation.max_doctor_questions,
            invalid_response_retries=(
                config.conversation.failure_policy.invalid_response_retries
            ),
        )
        patient_agent = PatientAgent(
            provider=patient_provider,
            settings=config.models.patient,
            system_prompt=config.prompts.patient,
            target_language=config.conversation.target_language,
            invalid_response_retries=(
                config.conversation.failure_policy.invalid_response_retries
            ),
        )
        doctor_completion = await doctor_agent.next_turn(config.patient_case, [])
        if not isinstance(doctor_completion.output, DoctorQuestion):
            raise AgentProtocolError(
                "doctor readiness call finished before asking an initial question"
            )
        patient_completion = await patient_agent.answer(
            config.patient_case,
            [],
            doctor_completion.output,
        )

    return {
        "status": "ready",
        "doctor": {
            "configured_model": doctor_model.model,
            "name": doctor_model.name,
            "supports_structured_outputs": doctor_model.supports_structured_outputs,
            "price_per_million_tokens": {
                "prompt": _price_per_million(doctor_model.prompt_price_per_token),
                "completion": _price_per_million(
                    doctor_model.completion_price_per_token
                ),
            },
            "sample_question": doctor_completion.output.question,
            **_completion_summary(doctor_completion),
        },
        "patient": {
            "configured_model": patient_model.model,
            "name": patient_model.name,
            "supports_structured_outputs": patient_model.supports_structured_outputs,
            "price_per_million_tokens": {
                "prompt": _price_per_million(patient_model.prompt_price_per_token),
                "completion": _price_per_million(
                    patient_model.completion_price_per_token
                ),
            },
            "sample_answer": patient_completion.output.answer,
            "response_type": patient_completion.output.response_type,
            "source_topics": patient_completion.output.source_topics,
            **_completion_summary(patient_completion),
        },
    }
