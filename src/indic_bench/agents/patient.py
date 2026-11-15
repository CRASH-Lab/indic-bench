"""Patient-agent private context and controlled disclosure handling."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Literal

from pydantic import create_model

from indic_bench.agents.base import ChatMessage, StructuredCompletionProvider
from indic_bench.schemas import AgentModelConfig, DoctorQuestion, PatientCase, PatientResponse
from indic_bench.providers.types import GenerationAttempt, StructuredCompletion
from indic_bench.state import ConversationExchange
from indic_bench.validation.conversation import validate_patient_response_sources


class PatientAgent:
    """Standardized patient facade whose private data never enters doctor context."""

    def __init__(
        self,
        *,
        provider: StructuredCompletionProvider,
        settings: AgentModelConfig,
        system_prompt: str,
        target_language: str = "English",
        invalid_response_retries: int = 0,
    ) -> None:
        if invalid_response_retries < 0:
            raise ValueError("invalid_response_retries must be non-negative")
        self._provider = provider
        self._settings = settings
        self._system_prompt = system_prompt
        self._target_language = target_language
        self._invalid_response_retries = invalid_response_retries

    def build_messages(
        self,
        patient_case: PatientCase,
        history: Sequence[ConversationExchange],
        doctor_question: DoctorQuestion,
    ) -> list[ChatMessage]:
        """Build the patient's private transcript with the complete case JSON."""

        private_system_context = (
            f"{self._system_prompt}\n\nPATIENT JSON:\n"
            f"{patient_case.model_dump_json(indent=2, exclude_none=True)}"
        )
        messages: list[ChatMessage] = [
            {"role": "system", "content": private_system_context},
            {"role": "assistant", "content": patient_case.initial_message},
        ]
        for exchange in history:
            messages.extend(
                [
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "target_language": self._target_language,
                                "doctor_question": exchange.doctor.question,
                            }
                        ),
                    },
                    {"role": "assistant", "content": exchange.patient.model_dump_json()},
                ]
            )
        messages.append(
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "target_language": self._target_language,
                        "doctor_question": doctor_question.question,
                    }
                ),
            }
        )
        return messages

    async def answer(
        self,
        patient_case: PatientCase,
        history: Sequence[ConversationExchange],
        doctor_question: DoctorQuestion,
    ) -> Any:
        """Answer one question and validate every claimed disclosure source."""

        last_error: ValueError | TypeError | None = None
        rejected_attempts: list[GenerationAttempt] = []
        output_type = self._case_response_type(patient_case)
        for _ in range(self._invalid_response_retries + 1):
            completion = await self._provider.complete_structured(
                settings=self._settings,
                messages=self.build_messages(patient_case, history, doctor_question),
                output_type=output_type,
                schema_name="patient_response",
                # Patient responses are validated locally against the case-bound
                # schema. JSON-object mode also supports models whose endpoint
                # rejects provider-side strict JSON Schema enforcement.
                strict_schema=False,
            )
            if not isinstance(completion.output, PatientResponse):
                last_error = TypeError("provider returned an unsupported patient response")
                rejected_attempts.extend(
                    self._mark_semantically_rejected(completion, last_error)
                )
                continue
            try:
                validate_patient_response_sources(completion.output, patient_case)
            except ValueError as error:
                last_error = error
                rejected_attempts.extend(
                    self._mark_semantically_rejected(completion, error)
                )
                continue
            if rejected_attempts and isinstance(completion, StructuredCompletion):
                return replace(
                    completion,
                    attempts=(*rejected_attempts, *completion.attempts),
                    attempt_metadata=(),
                )
            return completion
        final_error = last_error or ValueError("patient response validation failed")
        # The orchestrator reads this audit attribute when a call ultimately
        # fails, ensuring all provider responses are still included in usage.
        setattr(final_error, "attempts", tuple(rejected_attempts))
        raise final_error

    @staticmethod
    def _mark_semantically_rejected(
        completion: Any,
        error: Exception,
    ) -> list[GenerationAttempt]:
        """Convert the completion's accepted response into a rejected billable attempt."""

        attempts = list(getattr(completion, "attempts", ()))
        if attempts:
            last = attempts[-1]
            attempts[-1] = replace(
                last,
                accepted=False,
                error_category="patient_semantic_validation",
                error_message=str(error),
            )
            return attempts
        metadata_items = tuple(getattr(completion, "all_metadata", ()))
        if not metadata_items:
            metadata = getattr(completion, "metadata", None)
            metadata_items = (metadata,) if metadata is not None else ()
        return [
            GenerationAttempt(
                metadata=metadata,
                accepted=False,
                error_category="patient_semantic_validation",
                error_message=str(error),
                raw_preview=str(getattr(completion, "raw_content", ""))[:500],
            )
            for metadata in metadata_items
            if metadata is not None
        ]

    @staticmethod
    def _case_response_type(patient_case: PatientCase) -> type[PatientResponse]:
        """Constrain source topics in the provider schema to this exact case."""

        allowed_topics = (
            "patient_identity",
            "initial_message",
            *(item.topic for item in patient_case.reveal_if_asked),
        )
        topic_literal = Literal.__getitem__(allowed_topics)
        return create_model(
            "CaseBoundPatientResponse",
            __base__=PatientResponse,
            source_topics=(list[topic_literal], ...),
        )
