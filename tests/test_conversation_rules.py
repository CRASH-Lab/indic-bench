"""Cross-field tests for supported conversation and failure policy rules."""

import pytest
from pydantic import ValidationError

from indic_bench.schemas import ConversationConfig


def valid_config() -> dict:
    return {
        "target_language": "English",
        "max_doctor_questions": 19,
        "require_final_response_after_question_limit": True,
        "failure_policy": {
            "invalid_response_retries": 2,
            "save_failed_response": True,
            "terminate_after_retries": True,
        },
    }


@pytest.mark.parametrize("field", ["save_failed_response", "terminate_after_retries"])
def test_unimplemented_false_failure_modes_are_rejected(field: str) -> None:
    config = valid_config()
    config["failure_policy"][field] = False

    with pytest.raises(ValidationError):
        ConversationConfig.model_validate(config)
