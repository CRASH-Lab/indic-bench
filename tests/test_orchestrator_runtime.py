"""End-to-end orchestration tests with deterministic in-memory agents."""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from indic_bench.orchestrator import ConversationOrchestrator
from indic_bench.providers.openrouter import (
    CompletionMetadata,
    StructuredCompletion,
    UsageMetadata,
)
from indic_bench.schemas import (
    CompletionUsageRecord,
    ConversationResult,
    DoctorFinalResponse,
    DoctorQuestion,
    PatientCase,
    PatientResponse,
)


PROJECT_ROOT = Path(__file__).parents[1]
CASE_PATH = PROJECT_ROOT / "examples" / "patient_cases" / "D001_CASE_001.json"


def sample_case() -> PatientCase:
    return PatientCase.model_validate_json(CASE_PATH.read_text(encoding="utf-8"))


def question(number: int) -> DoctorQuestion:
    return DoctorQuestion(action="ask", question=f"Clinical question {number}?")


def patient_answer(number: int) -> PatientResponse:
    return PatientResponse(
        answer=f"Stored patient answer {number}.",
        response_type="answer",
        source_topics=["initial_message"],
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
            "The ordered differential is supported by all facts visible in the "
            "simulated consultation transcript."
        ),
        management=["Recommend an appropriate in-person clinical assessment."],
    )


def completion(output: object, sequence: int, model: str) -> StructuredCompletion[Any]:
    return StructuredCompletion(
        output=output,
        raw_content="{}",
        metadata=CompletionMetadata(
            generation_id=f"generation-{sequence}",
            requested_model=model,
            resolved_model=model,
            provider="Test Provider",
            finish_reason="stop",
            usage=UsageMetadata(
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
                cost=0.001,
            ),
        ),
    )


class ScriptedDoctor:
    def __init__(self, outputs: list[object]) -> None:
        self.outputs = outputs
        self.history_lengths: list[int] = []

    async def next_turn(self, _: PatientCase, history: list[Any]) -> Any:
        self.history_lengths.append(len(history))
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        if isinstance(output, StructuredCompletion):
            return output
        return completion(output, len(self.history_lengths), "doctor/test")


class ScriptedPatient:
    def __init__(self, outputs: list[object]) -> None:
        self.outputs = outputs
        self.history_lengths: list[int] = []

    async def answer(self, _: PatientCase, history: list[Any], __: DoctorQuestion) -> Any:
        self.history_lengths.append(len(history))
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return completion(output, len(self.history_lengths), "patient/test")


def orchestrator(
    tmp_path: Path,
    doctor: ScriptedDoctor,
    patient: ScriptedPatient,
    *,
    run_id: str = "test-run",
) -> ConversationOrchestrator:
    return ConversationOrchestrator(
        doctor=doctor,  # type: ignore[arg-type]
        patient=patient,  # type: ignore[arg-type]
        doctor_model="doctor/test",
        patient_model="patient/test",
        output_dir=tmp_path,
        run_id_factory=lambda: run_id,
    )


@pytest.mark.asyncio
async def test_agents_alternate_until_early_diagnosis_and_save(tmp_path: Path) -> None:
    doctor = ScriptedDoctor([question(1), question(2), final_response()])
    patient = ScriptedPatient([patient_answer(1), patient_answer(2)])

    saved = await orchestrator(tmp_path, doctor, patient).run(sample_case())
    result = saved.result

    assert result.termination_reason == "doctor_finished"
    assert result.doctor_question_count == 2
    assert doctor.history_lengths == [0, 1, 2]
    assert patient.history_lengths == [0, 1]
    assert [message.role for message in result.messages] == [
        "patient",
        "doctor",
        "patient",
        "doctor",
        "patient",
        "doctor",
    ]
    assert len(result.exchanges) == 2
    assert result.usage.calls == 5
    assert result.usage.total_tokens == 75
    assert result.usage.known_cost == pytest.approx(0.005)
    assert saved.path.is_file()
    assert saved.path.name == "D001_CASE_001_1.json"
    persisted = json.loads(saved.path.read_text(encoding="utf-8"))
    assert persisted["run"]["run_id"] == "test-run"
    assert set(persisted) == {
        "run", "models", "conversation", "final_response", "usage"
    }
    assert len(persisted["conversation"]["turns"]) == 2
    assert "messages" not in persisted
    assert "exchanges" not in persisted
    assert "attempts" not in persisted
    assert "records" not in persisted["usage"]
    assert "action" not in persisted["final_response"]
    assert persisted["usage"]["estimated_cost"] == pytest.approx(0.005)
    assert persisted["usage"]["estimated_cost_currency"] == "USD"
    assert persisted["usage"]["estimated_cost_by_currency"] == {"USD": 0.005}
    assert persisted["usage"]["cost_complete"] is True
    assert persisted["usage"]["by_agent"]["doctor"]["calls"] == 3
    assert persisted["usage"]["by_agent"]["patient"]["calls"] == 2


def test_currency_aware_tiered_cost_calculation(tmp_path: Path) -> None:
    calculator = ConversationOrchestrator(
        doctor=ScriptedDoctor([]),  # type: ignore[arg-type]
        patient=ScriptedPatient([]),  # type: ignore[arg-type]
        doctor_model="gemini-3.1-pro-preview",
        patient_model="sarvam-105b",
        output_dir=tmp_path,
        doctor_input_price_per_million=2,
        doctor_output_price_per_million=12,
        doctor_price_currency="USD",
        doctor_price_tier_threshold_tokens=200_000,
        doctor_tiered_input_price_per_million=4,
        doctor_tiered_output_price_per_million=18,
        patient_input_price_per_million=29.28,
        patient_output_price_per_million=73.2,
        patient_price_currency="INR",
    )
    records = [
        CompletionUsageRecord(
            sequence=1,
            agent="doctor",
            purpose="question_or_finish",
            generation_id="doctor-large",
            requested_model="gemini-3.1-pro-preview",
            resolved_model="gemini-3.1-pro-preview",
            prompt_tokens=250_000,
            completion_tokens=10_000,
            total_tokens=260_000,
        ),
        CompletionUsageRecord(
            sequence=2,
            agent="patient",
            purpose="answer",
            generation_id="patient-1",
            requested_model="sarvam-105b",
            resolved_model="sarvam-105b",
            prompt_tokens=100_000,
            completion_tokens=5_000,
            total_tokens=105_000,
        ),
    ]

    costs = calculator._estimated_costs(records)

    assert costs["USD"] == pytest.approx(1.18)
    assert costs["INR"] == pytest.approx(3.294)


def test_incomplete_pricing_is_never_presented_as_a_total(tmp_path: Path) -> None:
    runner = ConversationOrchestrator(
        doctor=ScriptedDoctor([final_response()]),  # type: ignore[arg-type]
        patient=ScriptedPatient([]),  # type: ignore[arg-type]
        doctor_model="unpriced-doctor",
        patient_model="unpriced-patient",
        output_dir=tmp_path,
    )

    compact = runner._compact_output(
        ConversationResult.model_validate(
            {
                "run_id": "unpriced-run",
                "case_id": "CASE",
                "started_at": "2026-08-27T00:00:00Z",
                "completed_at": "2026-08-27T00:00:01Z",
                "duration_seconds": 1,
                "target_language": "English",
                "doctor_model": "unpriced-doctor",
                "patient_model": "unpriced-patient",
                "messages": [
                    {"role": "patient", "content": "Opening"},
                    {"role": "doctor", "content": final_response().model_dump_json()},
                ],
                "exchanges": [],
                "doctor_question_count": 0,
                "max_doctor_questions": 19,
                "termination_reason": "doctor_finished",
                "final_response": final_response().model_dump(),
                "attempts": [],
                "usage": {
                    "calls": 1,
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                    "known_cost": 0,
                    "records": [
                        {
                            "sequence": 1,
                            "agent": "doctor",
                            "purpose": "question_or_finish",
                            "generation_id": "call-1",
                            "requested_model": "unpriced-doctor",
                            "resolved_model": "unpriced-doctor",
                            "prompt_tokens": 100,
                            "completion_tokens": 20,
                            "total_tokens": 120,
                        }
                    ],
                },
            }
        )
    )

    assert compact.usage.cost_complete is False
    assert compact.usage.estimated_cost is None


@pytest.mark.asyncio
async def test_nineteen_answers_are_followed_by_final_response(tmp_path: Path) -> None:
    doctor = ScriptedDoctor(
        [*(question(number) for number in range(1, 20)), final_response()]
    )
    patient = ScriptedPatient(
        [patient_answer(number) for number in range(1, 20)]
    )

    saved = await orchestrator(tmp_path, doctor, patient).run(sample_case())

    assert saved.result.termination_reason == "question_limit_reached"
    assert saved.result.doctor_question_count == 19
    assert len(saved.result.exchanges) == 19
    assert saved.result.usage.calls == 39
    assert saved.result.usage.records[-1].purpose == "forced_final"


@pytest.mark.asyncio
async def test_patient_failure_saves_partial_visible_transcript(tmp_path: Path) -> None:
    doctor = ScriptedDoctor([question(1)])
    patient = ScriptedPatient([ValueError("patient disclosure was invalid")])

    saved = await orchestrator(tmp_path, doctor, patient).run(sample_case())
    result = saved.result

    assert result.termination_reason == "failure"
    assert result.failure_reason == "ValueError: patient disclosure was invalid"
    assert result.doctor_question_count == 1
    assert result.exchanges == []
    assert [message.role for message in result.messages] == ["patient", "doctor"]
    assert result.usage.calls == 1
    assert saved.path.name == "D001_CASE_001_1.json"
    persisted = json.loads(saved.path.read_text(encoding="utf-8"))
    assert persisted["run"]["status"] == "failed"
    assert persisted["run"]["failure_reason"] == (
        "ValueError: patient disclosure was invalid"
    )
    assert persisted["final_response"] is None


@pytest.mark.asyncio
async def test_doctor_failure_before_first_turn_is_saved(tmp_path: Path) -> None:
    doctor = ScriptedDoctor([ValueError("doctor output was invalid")])
    patient = ScriptedPatient([])

    saved = await orchestrator(tmp_path, doctor, patient).run(sample_case())

    assert saved.result.termination_reason == "failure"
    assert saved.result.doctor_question_count == 0
    assert saved.result.usage.calls == 0
    assert len(saved.result.messages) == 1


@pytest.mark.asyncio
async def test_saved_files_use_next_case_sequence_number(tmp_path: Path) -> None:
    first = await orchestrator(
        tmp_path, ScriptedDoctor([final_response()]), ScriptedPatient([])
    ).run(sample_case())
    second = await orchestrator(
        tmp_path, ScriptedDoctor([final_response()]), ScriptedPatient([])
    ).run(sample_case())

    assert first.path.name == "D001_CASE_001_1.json"
    assert second.path.name == "D001_CASE_001_2.json"


@pytest.mark.asyncio
async def test_case_id_cannot_escape_output_directory(tmp_path: Path) -> None:
    unsafe_case = sample_case().model_copy(update={"case_id": "../../unsafe case"})
    doctor = ScriptedDoctor([final_response()])
    patient = ScriptedPatient([])

    saved = await orchestrator(tmp_path, doctor, patient).run(unsafe_case)

    assert saved.path.parent == tmp_path
    assert ".." not in saved.path.name


@pytest.mark.asyncio
async def test_saved_result_rejects_tampered_visible_transcript(tmp_path: Path) -> None:
    doctor = ScriptedDoctor([question(1), final_response()])
    patient = ScriptedPatient([patient_answer(1)])
    saved = await orchestrator(tmp_path, doctor, patient).run(sample_case())
    tampered = saved.result.model_dump(mode="json")
    tampered["messages"][1]["content"] = "A different question?"

    with pytest.raises(ValidationError, match="does not match its exchange"):
        ConversationResult.model_validate(tampered)


@pytest.mark.asyncio
async def test_successful_retries_are_included_in_usage(tmp_path: Path) -> None:
    successful = completion(final_response(), 1, "doctor/test")
    retried = StructuredCompletion(
        output=successful.output,
        raw_content=successful.raw_content,
        metadata=successful.metadata,
        attempt_metadata=(successful.metadata, successful.metadata),
    )
    doctor = ScriptedDoctor([retried])
    patient = ScriptedPatient([])

    saved = await orchestrator(tmp_path, doctor, patient).run(sample_case())

    assert saved.result.usage.calls == 2
    assert saved.result.usage.total_tokens == 30
    assert saved.result.usage.known_cost == pytest.approx(0.002)
