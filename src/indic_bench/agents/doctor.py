"""Doctor-agent context construction and structured response handling."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from indic_bench.agents.base import (
    AgentProtocolError,
    ChatMessage,
    StructuredCompletionProvider,
)
from indic_bench.schemas import (
    AgentModelConfig,
    DoctorFinalResponse,
    DoctorQuestion,
    DoctorResponse,
    PatientCase,
)
from indic_bench.state import ConversationExchange
from indic_bench.providers.types import (
    GenerationAttempt,
    StructuredCompletion,
    StructuredProviderError,
)


class DoctorAgent:
    """Doctor model facade that has no access to private patient-case facts."""

    def __init__(
        self,
        *,
        provider: StructuredCompletionProvider,
        settings: AgentModelConfig,
        system_prompt: str,
        target_language: str = "English",
        max_questions: int = 19,
        invalid_response_retries: int = 0,
    ) -> None:
        if not 1 <= max_questions <= 19:
            raise ValueError("max_questions must be between 1 and 19")
        if invalid_response_retries < 0:
            raise ValueError("invalid_response_retries must be non-negative")
        self._provider = provider
        self._settings = settings
        self._system_prompt = system_prompt
        self._target_language = target_language
        self._max_questions = max_questions
        self._invalid_response_retries = invalid_response_retries

    def build_messages(
        self,
        patient_case: PatientCase,
        history: Sequence[ConversationExchange],
    ) -> list[ChatMessage]:
        """Build a doctor transcript containing public patient information only."""

        if len(history) > self._max_questions:
            raise AgentProtocolError("conversation exceeds the doctor question limit")
        opening = {
            "target_language": self._target_language,
            "patient_identity": patient_case.patient_identity.model_dump(
                exclude_none=True
            ),
            "initial_message": patient_case.initial_message,
        }
        messages: list[ChatMessage] = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": json.dumps(opening)},
        ]
        for exchange in history:
            messages.extend(
                [
                    {
                        "role": "assistant",
                        "content": exchange.doctor.model_dump_json(),
                    },
                    {"role": "user", "content": exchange.patient.answer},
                ]
            )
        if len(history) == self._max_questions:
            messages.append(
                {
                    "role": "system",
                    "content": (
                        f"The Patient has answered {self._max_questions} Doctor "
                        "questions. The question limit is reached. Return the "
                        "final diagnosis and management JSON now; do not ask "
                        "another question."
                    ),
                }
            )
        return messages

    async def next_turn(
        self,
        patient_case: PatientCase,
        history: Sequence[ConversationExchange],
    ) -> Any:
        """Ask the next question or produce the final response."""

        messages = self.build_messages(patient_case, history)
        at_limit = len(history) == self._max_questions
        output_type: Any = DoctorFinalResponse if at_limit else DoctorResponse
        schema_name = "doctor_final_response" if at_limit else "doctor_response"
        settings = self._settings
        if at_limit and self._settings.final_max_tokens is not None:
            settings = self._settings.model_copy(
                update={
                    "max_tokens": self._settings.final_max_tokens,
                    "max_retry_tokens": max(
                        self._settings.final_max_tokens,
                        self._settings.max_retry_tokens or 0,
                    ),
                }
            )
        rejected_attempts: list[GenerationAttempt] = []
        previous_questions = {
            exchange.doctor.question.strip().casefold() for exchange in history
        }
        request_messages = list(messages)
        for attempt_number in range(self._invalid_response_retries + 1):
            try:
                completion = await self._provider.complete_structured(
                    settings=settings,
                    messages=request_messages,
                    output_type=output_type,
                    schema_name=schema_name,
                    strict_schema=at_limit,
                )
            except StructuredProviderError as error:
                schema_attempts = tuple(
                    attempt
                    for attempt in error.attempts
                    if attempt.error_category in {"invalid_json", "max_tokens"}
                )
                if not schema_attempts:
                    raise
                rejected_attempts.extend(error.attempts)
                if attempt_number < self._invalid_response_retries:
                    request_messages = [
                        *messages,
                        {
                            "role": "system",
                            "content": (
                                "Previous responses failed the required JSON schema. "
                                "Correct every validation issue and return only one "
                                "complete JSON object. If finishing, provide exactly "
                                "five non-empty, semantically distinct diagnoses at "
                                "ranks 1 through 5; never repeat a diagnosis under "
                                "different wording."
                            ),
                        },
                    ]
                    continue
                error.attempts = tuple(rejected_attempts)
                raise
            output = completion.output
            if at_limit and not isinstance(output, DoctorFinalResponse):
                raise AgentProtocolError("doctor must finish after the question limit")
            if not at_limit and not isinstance(
                output, (DoctorQuestion, DoctorFinalResponse)
            ):
                raise AgentProtocolError("provider returned an unsupported doctor response")
            if (
                isinstance(output, DoctorQuestion)
                and output.question.strip().casefold() in previous_questions
            ):
                error = AgentProtocolError(
                    "doctor repeated an earlier question exactly"
                )
                rejected_attempts.extend(
                    self._mark_semantically_rejected(completion, error)
                )
                if attempt_number < self._invalid_response_retries:
                    request_messages = [
                        *messages,
                        {
                            "role": "system",
                            "content": (
                                "Your proposed question exactly repeated an earlier "
                                "Doctor question. Select a different, clinically useful "
                                "question from the visible history, or finish now if "
                                "sufficient information is available."
                            ),
                        },
                    ]
                    continue
                setattr(error, "attempts", tuple(rejected_attempts))
                raise error
            if rejected_attempts and isinstance(completion, StructuredCompletion):
                return replace(
                    completion,
                    attempts=(*rejected_attempts, *completion.attempts),
                    attempt_metadata=(),
                )
            return completion
        raise AgentProtocolError("doctor response validation failed")

    @staticmethod
    def _mark_semantically_rejected(
        completion: Any, error: Exception
    ) -> list[GenerationAttempt]:
        attempts = list(getattr(completion, "attempts", ()))
        if attempts:
            attempts[-1] = replace(
                attempts[-1],
                accepted=False,
                error_category="doctor_repeated_question",
                error_message=str(error),
            )
            return attempts
        metadata_items = tuple(getattr(completion, "all_metadata", ()))
        return [
            GenerationAttempt(
                metadata=metadata,
                accepted=False,
                error_category="doctor_repeated_question",
                error_message=str(error),
                raw_preview=str(getattr(completion, "raw_content", ""))[:500],
            )
            for metadata in metadata_items
            if metadata is not None
        ]
