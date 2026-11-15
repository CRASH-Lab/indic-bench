"""Behavioral tests for agent context boundaries and lifecycle rules."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError

from indic_bench.agents.base import AgentProtocolError
from indic_bench.agents.doctor import DoctorAgent
from indic_bench.agents.patient import PatientAgent
from indic_bench.providers.types import (
    CompletionMetadata,
    GenerationAttempt,
    StructuredCompletion,
    StructuredProviderError,
    UsageMetadata,
)
from indic_bench.schemas import (
    AgentModelConfig,
    DoctorFinalResponse,
    DoctorQuestion,
    PatientCase,
    PatientResponse,
)
from indic_bench.state import ConversationExchange


PROJECT_ROOT = Path(__file__).parents[1]
CASE_PATH = PROJECT_ROOT / "examples" / "patient_cases" / "D001_CASE_001.json"
MODEL_SETTINGS = AgentModelConfig(
    model="test/model",
    temperature=0.2,
    max_tokens=200,
)


class ScriptedProvider:
    """Return predetermined typed outputs while recording model inputs."""

    def __init__(self, *outputs: object) -> None:
        self.outputs = list(outputs)
        self.calls: list[dict[str, Any]] = []

    async def complete_structured(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        if isinstance(output, StructuredCompletion):
            return output
        return SimpleNamespace(output=output, metadata=None)


def sample_case() -> PatientCase:
    return PatientCase.model_validate_json(CASE_PATH.read_text(encoding="utf-8"))


def sample_exchange(number: int = 1) -> ConversationExchange:
    return ConversationExchange(
        doctor=DoctorQuestion(action="ask", question=f"Question number {number}?"),
        patient=PatientResponse(
            answer="I feel extremely weak.",
            response_type="answer",
            source_topics=["initial_message"],
        ),
    )


def final_response() -> DoctorFinalResponse:
    return DoctorFinalResponse(
        action="finish",
        diagnosis_top_5={
            "1": "Diagnosis one",
            "2": "Diagnosis two",
            "3": "Diagnosis three",
            "4": "Diagnosis four",
            "5": "Diagnosis five",
        },
        clinical_support=(
            "The visible symptoms and history support this ordered differential "
            "without relying on private case facts."
        ),
        management=["Arrange an appropriate in-person clinical assessment."],
    )


def doctor_agent(provider: ScriptedProvider, max_questions: int = 19) -> DoctorAgent:
    return DoctorAgent(
        provider=provider,
        settings=MODEL_SETTINGS,
        system_prompt="DOCTOR RULES",
        max_questions=max_questions,
    )


def patient_agent(provider: ScriptedProvider) -> PatientAgent:
    return PatientAgent(
        provider=provider,
        settings=MODEL_SETTINGS,
        system_prompt="PATIENT RULES",
    )


def test_doctor_question_rejects_multiple_requests() -> None:
    with pytest.raises(ValidationError, match="exactly one question mark"):
        DoctorQuestion(
            action="ask",
            question="When did it start? Is it getting worse?",
        )


def test_doctor_question_rejects_unreadable_control_characters() -> None:
    with pytest.raises(ValidationError, match="unreadable control characters"):
        DoctorQuestion(
            action="ask",
            question="\x95\x92\x95?",
        )

    with pytest.raises(ValidationError, match="combines independent requests"):
        DoctorQuestion(
            action="ask",
            question="When did it start; and also have you had fever?",
        )


def test_doctor_question_allows_one_coherent_alternative_construct() -> None:
    question = DoctorQuestion(
        action="ask",
        question="Is the pain constant or does it come and go?",
    )

    assert question.question == "Is the pain constant or does it come and go?"

    with pytest.raises(ValidationError, match="exactly one question mark"):
        DoctorQuestion(action="ask", question="Please describe when it started")

    with pytest.raises(ValidationError, match="independent clinical clauses"):
        DoctorQuestion(
            action="ask",
            question=(
                "Do you feel dizzy when standing, or have you developed salt cravings?"
            ),
        )


def test_doctor_context_excludes_private_patient_facts() -> None:
    agent = doctor_agent(ScriptedProvider())
    rendered = json.dumps(agent.build_messages(sample_case(), []))

    assert "initial_message" in rendered
    assert "patient_identity" in rendered
    assert "reveal_if_asked" not in rendered
    assert "bird or bat droppings" not in rendered
    assert "constitutional symptoms" not in rendered


def test_optional_patient_name_is_visible_to_both_agents_when_present() -> None:
    case = sample_case()
    case.patient_identity.name = "Karan"

    doctor_messages = doctor_agent(ScriptedProvider()).build_messages(case, [])
    patient_messages = patient_agent(ScriptedProvider()).build_messages(
        case,
        [],
        DoctorQuestion(action="ask", question="When did this start?"),
    )

    assert "Karan" in json.dumps(doctor_messages)
    assert "Karan" in json.dumps(patient_messages)


def test_doctor_history_receives_spoken_answer_without_audit_metadata() -> None:
    agent = doctor_agent(ScriptedProvider())
    messages = agent.build_messages(sample_case(), [sample_exchange()])
    rendered = json.dumps(messages)

    assert "I feel extremely weak." in rendered
    assert "source_topics" not in rendered
    assert "response_type" not in rendered


@pytest.mark.asyncio
async def test_nineteenth_answer_forces_separate_final_doctor_response() -> None:
    provider = ScriptedProvider(final_response())
    history = [sample_exchange(number) for number in range(1, 20)]
    completion = await doctor_agent(provider).next_turn(sample_case(), history)

    assert completion.output.action == "finish"
    assert provider.calls[0]["output_type"] is DoctorFinalResponse
    assert "question limit is reached" in provider.calls[0]["messages"][-1]["content"]


@pytest.mark.asyncio
async def test_eighteenth_answer_still_allows_nineteenth_question() -> None:
    nineteenth_question = DoctorQuestion(action="ask", question="Have you had a fever?")
    provider = ScriptedProvider(nineteenth_question)
    history = [sample_exchange(number) for number in range(1, 19)]

    completion = await doctor_agent(provider).next_turn(sample_case(), history)

    assert completion.output == nineteenth_question
    assert provider.calls[0]["strict_schema"] is False


@pytest.mark.asyncio
async def test_doctor_can_finish_before_question_limit() -> None:
    response = final_response()
    provider = ScriptedProvider(response)

    completion = await doctor_agent(provider).next_turn(sample_case(), [])

    assert completion.output == response
    assert provider.calls[0]["strict_schema"] is False


@pytest.mark.asyncio
async def test_doctor_retries_an_exact_repeated_question() -> None:
    repeated = DoctorQuestion(action="ask", question="Question number 1?")
    replacement = DoctorQuestion(action="ask", question="Have you had a fever?")
    provider = ScriptedProvider(repeated, replacement)
    agent = DoctorAgent(
        provider=provider,
        settings=MODEL_SETTINGS,
        system_prompt="DOCTOR RULES",
        invalid_response_retries=1,
    )

    completion = await agent.next_turn(sample_case(), [sample_exchange(1)])

    assert completion.output == replacement
    assert len(provider.calls) == 2
    assert "exactly repeated" in provider.calls[1]["messages"][-1]["content"]


@pytest.mark.asyncio
async def test_doctor_retries_provider_schema_failure_with_explicit_feedback() -> None:
    rejected = GenerationAttempt(
        metadata=None,
        accepted=False,
        error_category="invalid_json",
        error_message="the five diagnoses must be unique",
    )
    accepted = GenerationAttempt(metadata=None, accepted=True)
    provider = ScriptedProvider(
        StructuredProviderError("invalid final response", attempts=(rejected,)),
        StructuredCompletion(
            output=final_response(),
            raw_content=final_response().model_dump_json(),
            metadata=None,
            attempts=(accepted,),
        ),
    )
    agent = DoctorAgent(
        provider=provider,
        settings=MODEL_SETTINGS,
        system_prompt="DOCTOR RULES",
        invalid_response_retries=1,
    )

    completion = await agent.next_turn(sample_case(), [])

    assert completion.output == final_response()
    assert len(provider.calls) == 2
    assert "five non-empty, semantically distinct diagnoses" in (
        provider.calls[1]["messages"][-1]["content"]
    )
    assert len(completion.attempts) == 2
    assert not completion.attempts[0].accepted
    assert completion.attempts[1].accepted


@pytest.mark.asyncio
async def test_doctor_cannot_ask_after_nineteenth_answer() -> None:
    provider = ScriptedProvider(
        DoctorQuestion(action="ask", question="Can I ask one more question?")
    )
    history = [sample_exchange(number) for number in range(1, 20)]

    with pytest.raises(AgentProtocolError, match="must finish"):
        await doctor_agent(provider).next_turn(sample_case(), history)


def test_doctor_rejects_history_beyond_limit() -> None:
    history = [sample_exchange(number) for number in range(1, 21)]

    with pytest.raises(AgentProtocolError, match="exceeds"):
        doctor_agent(ScriptedProvider()).build_messages(sample_case(), history)


def test_patient_context_contains_complete_private_case() -> None:
    question = DoctorQuestion(action="ask", question="What work do you do?")
    messages = patient_agent(ScriptedProvider()).build_messages(
        sample_case(),
        [],
        question,
    )
    rendered = json.dumps(messages)

    assert "reveal_if_asked" in rendered
    assert "I work as a farmer." in rendered
    assert "bird or bat droppings" in rendered
    assert "DOCTOR RULES" not in rendered
    assert rendered.count("What work do you do?") == 1


@pytest.mark.asyncio
async def test_patient_accepts_only_case_defined_disclosure_topics() -> None:
    response = PatientResponse(
        answer="I work as a farmer.",
        response_type="answer",
        source_topics=["occupation"],
    )
    provider = ScriptedProvider(response)
    completion = await patient_agent(provider).answer(
        sample_case(),
        [],
        DoctorQuestion(action="ask", question="What work do you do?"),
    )

    assert completion.output.source_topics == ["occupation"]
    case_bound_type = provider.calls[0]["output_type"]
    with pytest.raises(ValidationError):
        TypeAdapter(case_bound_type).validate_python(
            {
                "answer": "I take an unspecified medicine.",
                "response_type": "answer",
                "source_topics": ["medications"],
            }
        )


@pytest.mark.asyncio
async def test_patient_rejects_invented_disclosure_topic() -> None:
    response = PatientResponse(
        answer="I take a medicine that was not supplied.",
        response_type="answer",
        source_topics=["medications"],
    )
    provider = ScriptedProvider(response)

    with pytest.raises(ValueError, match="unknown patient-case topics"):
        await patient_agent(provider).answer(
            sample_case(), [],
            DoctorQuestion(action="ask", question="What medicines do you take?"),
        )


@pytest.mark.asyncio
async def test_patient_retries_invalid_disclosure_source() -> None:
    invalid = PatientResponse(
        answer="I take a medicine that was not supplied.",
        response_type="answer",
        source_topics=["medications"],
    )
    valid = PatientResponse(
        answer="I do not know which medicines I take.",
        response_type="unknown",
        source_topics=[],
    )
    provider = ScriptedProvider(invalid, valid)
    agent = PatientAgent(
        provider=provider,
        settings=MODEL_SETTINGS,
        system_prompt="PATIENT RULES",
        invalid_response_retries=1,
    )

    completion = await agent.answer(
        sample_case(),
        [],
        DoctorQuestion(action="ask", question="What medicines do you take?"),
    )

    assert completion.output == valid
    assert len(provider.calls) == 2
    assert all(call["strict_schema"] is False for call in provider.calls)


@pytest.mark.asyncio
async def test_patient_semantic_retry_preserves_every_billable_attempt() -> None:
    invalid = PatientResponse(
        answer="I take a medicine that was not supplied.",
        response_type="answer",
        source_topics=["medications"],
    )
    valid = PatientResponse(
        answer="I do not know which medicines I take.",
        response_type="unknown",
        source_topics=[],
    )

    def billed(output: PatientResponse, sequence: int) -> StructuredCompletion[Any]:
        metadata = CompletionMetadata(
            generation_id=f"patient-{sequence}",
            requested_model="test/model",
            resolved_model="test/model",
            provider="Test Provider",
            finish_reason="stop",
            usage=UsageMetadata(
                prompt_tokens=100 * sequence,
                completion_tokens=10 * sequence,
                total_tokens=110 * sequence,
                cost=0.001 * sequence,
            ),
        )
        return StructuredCompletion(
            output=output,
            raw_content=output.model_dump_json(),
            metadata=metadata,
            attempts=(GenerationAttempt(metadata=metadata, accepted=True),),
        )

    provider = ScriptedProvider(billed(invalid, 1), billed(valid, 2))
    agent = PatientAgent(
        provider=provider,
        settings=MODEL_SETTINGS,
        system_prompt="PATIENT RULES",
        invalid_response_retries=1,
    )

    completion = await agent.answer(
        sample_case(),
        [],
        DoctorQuestion(action="ask", question="What medicines do you take?"),
    )

    assert len(completion.attempts) == 2
    assert completion.attempts[0].accepted is False
    assert completion.attempts[0].error_category == "patient_semantic_validation"
    assert completion.attempts[1].accepted is True
    assert sum(item.metadata.usage.total_tokens for item in completion.attempts) == 330


def test_patient_private_history_retains_audit_metadata() -> None:
    history = [sample_exchange()]
    messages = patient_agent(ScriptedProvider()).build_messages(
        sample_case(),
        history,
        DoctorQuestion(action="ask", question="Have you lost weight?"),
    )
    rendered = json.dumps(messages)

    assert "source_topics" in rendered
    assert "constitutional symptoms" in rendered
