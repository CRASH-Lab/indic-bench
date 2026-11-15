"""Tests for loading, validating, and safely reporting configuration."""

import json
from pathlib import Path

import pytest

from indic_bench.config import (
    PROJECT_ROOT,
    ConfigurationError,
    load_application_config,
    load_judge_config,
    redacted_config_summary,
)


def test_judge_config_reads_prompt_from_its_prompt_path() -> None:
    default = load_judge_config(environment={})
    assert default.judge.prompt_path == "prompts/judge.md"
    assert default.prompt == (PROJECT_ROOT / "prompts" / "judge.md").read_text(
        encoding="utf-8"
    ).strip()

    for name, provider, thinking in (
        ("llm_judge_gemini-3.8-flash.yaml", "gemini", None),
        ("llm_judge_deepseek-v4-flash.yaml", "openrouter", None),
    ):
        config = load_judge_config(
            environment={}, config_path=Path("config") / name
        )
        assert config.judge.model.provider == provider
        assert config.judge.model.temperature == 0
        assert config.judge.model.thinking_level == thinking
        assert config.judge.model.input_price_per_million is not None
        assert config.prompt == (PROJECT_ROOT / "prompts" / "judge.md").read_text(
            encoding="utf-8"
        ).strip()


def test_default_project_configuration_loads_without_api_key(tmp_path: Path) -> None:
    config = load_application_config(
        env_path=tmp_path / "missing.env",
        environment={},
    )

    assert config.patient_case.case_id == "D001_CASE_001"
    assert config.conversation.max_doctor_questions == 19
    assert config.openrouter.api_key is None
    assert config.gemini.api_key is None
    assert config.gemini.timeout_seconds == 120
    assert config.sarvam.api_key is None


def test_process_environment_overrides_dotenv(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENROUTER_API_KEY=file-secret\n"
        "OPENROUTER_BASE_URL=https://from-file.example/v1\n",
        encoding="utf-8",
    )

    config = load_application_config(
        env_path=env_file,
        environment={
            "OPENROUTER_API_KEY": "process-secret",
            "OPENROUTER_BASE_URL": "https://from-process.example/v1",
        },
    )

    assert config.openrouter.api_key is not None
    assert config.openrouter.api_key.get_secret_value() == "process-secret"
    assert str(config.openrouter.base_url) == "https://from-process.example/v1"


def test_redacted_summary_never_contains_api_key() -> None:
    secret = "openrouter-key-that-must-not-be-printed"
    gemini_secret = "gemini-key-that-must-not-be-printed"
    config = load_application_config(
        environment={
            "OPENROUTER_API_KEY": secret,
            "GEMINI_API_KEY": gemini_secret,
        },
    )

    rendered = json.dumps(redacted_config_summary(config))

    assert secret not in rendered
    assert gemini_secret not in rendered
    assert '"api_key_configured": true' in rendered


def test_gemini_environment_is_loaded() -> None:
    config = load_application_config(
        environment={
            "GEMINI_API_KEY": "gemini-process-secret",
            "GEMINI_TIMEOUT_SECONDS": "180",
        },
    )

    assert config.gemini.api_key is not None
    assert config.gemini.api_key.get_secret_value() == "gemini-process-secret"
    assert config.gemini.timeout_seconds == 180


def test_sarvam_environment_is_loaded_and_redacted() -> None:
    secret = "sarvam-process-secret"
    config = load_application_config(environment={"SARVAM_API_KEY": secret})

    assert config.sarvam.api_key is not None
    assert config.sarvam.api_key.get_secret_value() == secret
    assert secret not in json.dumps(redacted_config_summary(config))


def test_api_key_can_be_required_at_provider_boundary(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="API_KEY is required"):
        load_application_config(
            env_path=tmp_path / "missing.env",
            environment={},
            require_api_key=True,
        )


def test_invalid_saved_case_reports_source_and_field() -> None:
    invalid_case = Path("examples/invalid_patient_cases/negative_age.json")

    with pytest.raises(ConfigurationError) as error:
        load_application_config(case_path=invalid_case, environment={})

    message = str(error.value)
    assert "Invalid patient case" in message
    assert "patient_identity.age_years" in message


def test_missing_prompt_reports_its_path(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError) as error:
        load_application_config(project_root=tmp_path, environment={})

    # Configuration is loaded in a deterministic order, so the missing
    # conversation file is the first actionable error in an empty root.
    assert str(tmp_path / "config" / "conversation.yaml") in str(error.value)


def test_project_root_points_to_repository() -> None:
    assert (PROJECT_ROOT / "pyproject.toml").is_file()
