"""Contract tests for case files and structured model responses."""

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from indic_bench.schemas import (
    ConversationConfig,
    DoctorFinalResponse,
    PatientCase,
    PatientResponse,
    doctor_response_adapter,
)
from indic_bench.validation.conversation import validate_patient_response_sources


PROJECT_ROOT = Path(__file__).parents[1]
SAMPLE_CASE = PROJECT_ROOT / "examples" / "patient_cases" / "D001_CASE_001.json"
CONVERSATION_CONFIG = PROJECT_ROOT / "config" / "conversation.yaml"
INVALID_CASES = PROJECT_ROOT / "examples" / "invalid_patient_cases"


def load_sample_case_data() -> dict:
    return json.loads(SAMPLE_CASE.read_text(encoding="utf-8"))


def valid_final_response_data() -> dict:
    return {
        "action": "finish",
        "diagnosis_top_5": {
            "1": "Diagnosis one",
            "2": "Diagnosis two",
            "3": "Diagnosis three",
            "4": "Diagnosis four",
            "5": "Diagnosis five",
        },
        "clinical_support": (
            "The ranked differential is supported by the symptoms disclosed "
            "during the visible consultation."
        ),
        "management": ["Arrange an appropriate clinical assessment."],
    }


def test_valid_sample_case_loads() -> None:
    patient_case = PatientCase.model_validate_json(SAMPLE_CASE.read_text(encoding="utf-8"))

    assert patient_case.case_id == "D001_CASE_001"
    assert len(patient_case.reveal_if_asked) == 7


def test_patient_identity_accepts_optional_nonempty_name() -> None:
    unnamed = PatientCase.model_validate(load_sample_case_data())
    assert unnamed.patient_identity.name is None

    named_data = load_sample_case_data()
    named_data["patient_identity"]["name"] = "Karan"
    named = PatientCase.model_validate(named_data)
    assert named.patient_identity.name == "Karan"

    named_data["patient_identity"]["name"] = ""
    with pytest.raises(ValidationError) as error:
        PatientCase.model_validate(named_data)
    assert error.value.errors()[0]["loc"] == ("patient_identity", "name")


def test_conversation_configuration_loads() -> None:
    config_data = yaml.safe_load(CONVERSATION_CONFIG.read_text(encoding="utf-8"))
    config = ConversationConfig.model_validate(config_data)

    assert config.target_language == "English"
    assert config.max_doctor_questions == 19
    assert config.require_final_response_after_question_limit is True


def test_invalid_age_reports_exact_location() -> None:
    case_data = load_sample_case_data()
    case_data["patient_identity"]["age_years"] = -1

    with pytest.raises(ValidationError) as error:
        PatientCase.model_validate(case_data)

    assert error.value.errors()[0]["loc"] == ("patient_identity", "age_years")


def test_duplicate_reveal_topics_are_rejected() -> None:
    case_data = load_sample_case_data()
    case_data["reveal_if_asked"].append(case_data["reveal_if_asked"][0])

    with pytest.raises(ValidationError, match="topics must be unique"):
        PatientCase.model_validate(case_data)


def test_unknown_fields_are_rejected() -> None:
    case_data = load_sample_case_data()
    case_data["hidden_diagnosis"] = "must not be accepted"

    with pytest.raises(ValidationError) as error:
        PatientCase.model_validate(case_data)

    assert error.value.errors()[0]["loc"] == ("hidden_diagnosis",)


@pytest.mark.parametrize(
    ("filename", "expected_location"),
    [
        ("negative_age.json", ("patient_identity", "age_years")),
        ("empty_information.json", ("reveal_if_asked", 0, "information")),
    ],
)
def test_invalid_example_cases_report_field_location(
    filename: str,
    expected_location: tuple,
) -> None:
    case_data = (INVALID_CASES / filename).read_text(encoding="utf-8")

    with pytest.raises(ValidationError) as error:
        PatientCase.model_validate_json(case_data)

    assert error.value.errors()[0]["loc"] == expected_location


def test_doctor_question_contract_is_discriminated() -> None:
    response = doctor_response_adapter.validate_python(
        {"action": "ask", "question": "When did the weakness begin?"}
    )

    assert response.action == "ask"


def test_final_response_requires_exactly_five_diagnoses() -> None:
    response_data = valid_final_response_data()
    del response_data["diagnosis_top_5"]["5"]

    with pytest.raises(ValidationError, match="exactly ranks 1 through 5"):
        DoctorFinalResponse.model_validate(response_data)


def test_final_response_rejects_duplicate_diagnoses() -> None:
    response_data = valid_final_response_data()
    response_data["diagnosis_top_5"]["5"] = "Diagnosis one"

    with pytest.raises(ValidationError, match="diagnoses must be unique"):
        DoctorFinalResponse.model_validate(response_data)


def test_final_response_requires_detailed_clinical_support() -> None:
    response_data = valid_final_response_data()
    response_data["clinical_support"] = "Too short"

    with pytest.raises(ValidationError) as error:
        DoctorFinalResponse.model_validate(response_data)

    assert error.value.errors()[0]["loc"] == ("clinical_support",)


def test_patient_response_sources_must_exist_in_case() -> None:
    patient_case = PatientCase.model_validate(load_sample_case_data())
    response = PatientResponse(
        answer="I have a symptom that is not in the supplied case.",
        response_type="answer",
        source_topics=["invented topic"],
    )

    with pytest.raises(ValueError, match="unknown patient-case topics"):
        validate_patient_response_sources(response, patient_case)


def test_patient_unknown_response_must_not_be_labeled_as_answer() -> None:
    with pytest.raises(ValidationError, match="must cite at least one source topic"):
        PatientResponse(
            answer="I do not know when it started.",
            response_type="answer",
            source_topics=[],
        )


def test_patient_unknown_response_has_no_sources() -> None:
    response = PatientResponse(
        answer="I do not know when it started.",
        response_type="unknown",
        source_topics=[],
    )

    assert response.response_type == "unknown"
