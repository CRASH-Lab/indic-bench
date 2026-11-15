"""JevConfig validation and .env/environment precedence."""

from __future__ import annotations

from pathlib import Path

import pytest

from decision_models_pipeline.config import JevConfigurationError, load_jev_config


def test_falls_back_to_openrouter_api_key(tmp_path: Path) -> None:
    config = load_jev_config(
        project_root=tmp_path, environment={"OPENROUTER_API_KEY": "or-key"}
    )
    assert config.api_key == "or-key"
    assert config.model == "~typesafe/jev-latest"
    assert config.base_url == "https://openrouter.ai/api"
    assert config.samples == 3
    assert config.max_questions_per_request == 12
    assert config.noul_threshold == 0.5
    assert config.r2_min_confidence == 0.6


def test_jev_api_key_overrides_openrouter_api_key(tmp_path: Path) -> None:
    config = load_jev_config(
        project_root=tmp_path,
        environment={"OPENROUTER_API_KEY": "or-key", "JEV_API_KEY": "jev-key"},
    )
    assert config.api_key == "jev-key"


def test_missing_api_key_raises_configuration_error(tmp_path: Path) -> None:
    with pytest.raises(JevConfigurationError, match="OPENROUTER_API_KEY"):
        load_jev_config(project_root=tmp_path, environment={})


def test_dotenv_file_is_read_when_present(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=from-dotenv\n", encoding="utf-8")
    config = load_jev_config(project_root=tmp_path, environment={})
    assert config.api_key == "from-dotenv"


def test_process_environment_overrides_dotenv_file(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=from-dotenv\n", encoding="utf-8")
    config = load_jev_config(
        project_root=tmp_path, environment={"OPENROUTER_API_KEY": "from-process"}
    )
    assert config.api_key == "from-process"


def test_explicit_overrides_take_priority_over_env(tmp_path: Path) -> None:
    config = load_jev_config(
        project_root=tmp_path,
        environment={
            "OPENROUTER_API_KEY": "or-key",
            "JEV_MODEL": "typesafe/jev-1.13",
        },
        model="typesafe/jev-override",
        samples=5,
        max_questions_per_request=8,
        noul_threshold=0.7,
        r2_min_confidence=0.8,
    )
    assert config.model == "typesafe/jev-override"
    assert config.samples == 5
    assert config.max_questions_per_request == 8
    assert config.noul_threshold == 0.7
    assert config.r2_min_confidence == 0.8


def test_samples_must_be_odd() -> None:
    with pytest.raises(JevConfigurationError, match="odd"):
        load_jev_config(environment={"OPENROUTER_API_KEY": "k"}, samples=2)


def test_noul_threshold_must_be_in_unit_interval() -> None:
    with pytest.raises(JevConfigurationError, match="between 0 and 1"):
        load_jev_config(environment={"OPENROUTER_API_KEY": "k"}, noul_threshold=1.5)


def test_r2_min_confidence_must_be_in_unit_interval() -> None:
    with pytest.raises(JevConfigurationError, match="between 0 and 1"):
        load_jev_config(environment={"OPENROUTER_API_KEY": "k"}, r2_min_confidence=1.5)


def test_extra_body_and_timeout_are_read_from_the_environment(tmp_path: Path) -> None:
    config = load_jev_config(
        project_root=tmp_path,
        environment={
            "OPENROUTER_API_KEY": "or-key",
            "JEV_EXTRA_BODY": '{"max_len": 2048, "head_max_len": 512}',
            "JEV_TIMEOUT_SECONDS": "300",
        },
    )
    assert config.extra_body == {"max_len": 2048, "head_max_len": 512}
    assert config.timeout_seconds == 300.0


def test_extra_body_defaults_to_empty(tmp_path: Path) -> None:
    config = load_jev_config(project_root=tmp_path, environment={"OPENROUTER_API_KEY": "k"})
    assert config.extra_body == {}
    assert config.timeout_seconds == 60.0


@pytest.mark.parametrize("value", ["[1, 2]", "not json", '{"model": "x"}'])
def test_invalid_extra_body_is_rejected(tmp_path: Path, value: str) -> None:
    with pytest.raises(JevConfigurationError):
        load_jev_config(
            project_root=tmp_path,
            environment={"OPENROUTER_API_KEY": "k", "JEV_EXTRA_BODY": value},
        )
