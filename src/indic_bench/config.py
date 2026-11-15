"""Load and validate all local configuration without initializing a provider."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypeVar

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel, ValidationError

from indic_bench.schemas import (
    ApplicationConfig,
    BatchModelsConfig,
    CaseRubric,
    CompactConversationOutput,
    ConversationConfig,
    GeminiConfig,
    JudgeApplicationConfig,
    JudgeModelConfig,
    ModelsConfig,
    OpenRouterConfig,
    PatientCase,
    PromptConfig,
    SarvamConfig,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CASE_PATH = Path("examples/patient_cases/D001_CASE_001.json")
ModelType = TypeVar("ModelType", bound=BaseModel)


class ConfigurationError(ValueError):
    """A configuration source could not be read or validated."""


def _read_text(path: Path, label: str) -> str:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ConfigurationError(f"Unable to read {label} at {path}: {error}") from error
    if not text.strip():
        raise ConfigurationError(f"{label} at {path} must not be empty")
    return text


def _format_location(location: tuple[str | int, ...]) -> str:
    return ".".join(str(part) for part in location)


def _validate(model: type[ModelType], data: Any, label: str) -> ModelType:
    try:
        return model.model_validate(data)
    except ValidationError as error:
        details = "; ".join(
            f"{_format_location(item['loc'])}: {item['msg']}"
            for item in error.errors()
        )
        raise ConfigurationError(f"Invalid {label}: {details}") from error


def _load_yaml(path: Path, model: type[ModelType], label: str) -> ModelType:
    text = _read_text(path, label)
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise ConfigurationError(f"Invalid YAML in {label} at {path}: {error}") from error
    return _validate(model, data, label)


def _load_patient_case(path: Path) -> PatientCase:
    text = _read_text(path, "patient case")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ConfigurationError(
            f"Invalid JSON in patient case at {path}: line {error.lineno}, "
            f"column {error.colno}: {error.msg}"
        ) from error
    return _validate(PatientCase, data, "patient case")


def _load_json(path: Path, model: type[ModelType], label: str) -> ModelType:
    text = _read_text(path, label)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ConfigurationError(
            f"Invalid JSON in {label} at {path}: line {error.lineno}, "
            f"column {error.colno}: {error.msg}"
        ) from error
    return _validate(model, data, label)


def load_case_rubric(path: str | Path) -> CaseRubric:
    """Load one case-specific judge rubric with exact R1/R2/R3 structure."""

    return _load_json(Path(path), CaseRubric, "case rubric")


def load_batch_models_config(path: str | Path) -> BatchModelsConfig:
    """Load the ordered Doctor profiles used by the batch command."""

    return _load_yaml(Path(path), BatchModelsConfig, "batch model configuration")


def load_compact_transcript(path: str | Path) -> CompactConversationOutput:
    """Load one persisted compact consultation output for judging."""

    return _load_json(Path(path), CompactConversationOutput, "consultation transcript")


def _load_environment(
    env_path: Path,
    environment: Mapping[str, str] | None,
) -> tuple[OpenRouterConfig, GeminiConfig, SarvamConfig]:
    file_values: dict[str, str] = {}
    if env_path.exists():
        file_values = {
            key: value
            for key, value in dotenv_values(env_path).items()
            if value is not None
        }

    process_values = os.environ if environment is None else environment
    relevant_keys = {
        "OPENROUTER_API_KEY",
        "OPENROUTER_BASE_URL",
        "OPENROUTER_MAX_RETRIES",
        "OPENROUTER_RETRY_BASE_SECONDS",
        "OPENROUTER_RETRY_MAX_SECONDS",
        "GEMINI_API_KEY",
        "GEMINI_BASE_URL",
        "GEMINI_TIMEOUT_SECONDS",
        "GEMINI_MAX_RETRIES",
        "GEMINI_RETRY_BASE_SECONDS",
        "GEMINI_RETRY_MAX_SECONDS",
        "SARVAM_API_KEY",
        "SARVAM_BASE_URL",
    }
    merged = {
        **{key: value for key, value in file_values.items() if key in relevant_keys},
        **{key: value for key, value in process_values.items() if key in relevant_keys},
    }
    openrouter_values = {
        key: value for key, value in merged.items() if key.startswith("OPENROUTER_")
    }
    gemini_values = {
        key: value for key, value in merged.items() if key.startswith("GEMINI_")
    }
    sarvam_values = {
        key: value for key, value in merged.items() if key.startswith("SARVAM_")
    }
    return (
        _validate(OpenRouterConfig, openrouter_values, "OpenRouter environment"),
        _validate(GeminiConfig, gemini_values, "Gemini environment"),
        _validate(SarvamConfig, sarvam_values, "Sarvam environment"),
    )


def _resolve(root: Path, path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else root / candidate


def load_application_config(
    *,
    project_root: str | Path | None = None,
    case_path: str | Path = DEFAULT_CASE_PATH,
    env_path: str | Path = ".env",
    environment: Mapping[str, str] | None = None,
    require_api_key: bool = False,
    target_language: str | None = None,
) -> ApplicationConfig:
    """Load every configuration source and return one validated object.

    Values explicitly present in ``environment`` (or the process environment)
    take precedence over values loaded from the `.env` file.
    """

    root = Path(project_root).resolve() if project_root else PROJECT_ROOT
    conversation = _load_yaml(
        root / "config" / "conversation.yaml",
        ConversationConfig,
        "conversation configuration",
    )
    if target_language is not None:
        conversation = _validate(
            ConversationConfig,
            {**conversation.model_dump(), "target_language": target_language},
            "conversation language override",
        )
    models = _load_yaml(
        root / "config" / "models.yaml",
        ModelsConfig,
        "model configuration",
    )
    openrouter, gemini, sarvam = _load_environment(
        _resolve(root, env_path), environment
    )
    if require_api_key:
        configured_providers = {models.doctor.provider, models.patient.provider}
        if conversation.target_language != "English":
            configured_providers.add(models.translator.provider)
        missing_keys = []
        if "openrouter" in configured_providers and openrouter.api_key is None:
            missing_keys.append("OPENROUTER_API_KEY")
        if "gemini" in configured_providers and gemini.api_key is None:
            missing_keys.append("GEMINI_API_KEY")
        if "sarvam" in configured_providers and sarvam.api_key is None:
            missing_keys.append("SARVAM_API_KEY")
        if missing_keys:
            raise ConfigurationError(
                "; ".join(
                    f"{key} is required for configured model calls but not configured"
                    for key in missing_keys
                )
            )

    return ApplicationConfig(
        conversation=conversation,
        models=models,
        prompts=_validate(
            PromptConfig,
            {
                "doctor": _read_text(root / "prompts" / "doctor.md", "doctor prompt"),
                "patient": _read_text(root / "prompts" / "patient.md", "patient prompt"),
                "translator": _read_text(
                    root / "prompts" / "translator.md", "translator prompt"
                ),
            },
            "prompt configuration",
        ),
        patient_case=_load_patient_case(_resolve(root, case_path)),
        openrouter=openrouter,
        gemini=gemini,
        sarvam=sarvam,
    )


def load_judge_config(
    *,
    project_root: str | Path | None = None,
    env_path: str | Path = ".env",
    environment: Mapping[str, str] | None = None,
    require_api_key: bool = False,
    config_path: str | Path = Path("config") / "llm_judge_gemini-3.8-flash.yaml",
) -> JudgeApplicationConfig:
    """Load judge model, prompt, and provider environment independently.

    The prompt is read from the config's ``prompt_path`` (relative to the
    project root), so one YAML file pins both the judge model and its prompt.
    """

    root = Path(project_root).resolve() if project_root else PROJECT_ROOT
    judge = _load_yaml(
        _resolve(root, config_path),
        JudgeModelConfig,
        "judge configuration",
    )
    openrouter, gemini, sarvam = _load_environment(
        _resolve(root, env_path), environment
    )
    if require_api_key:
        provider = judge.model.provider
        if provider == "openrouter" and openrouter.api_key is None:
            raise ConfigurationError(
                "OPENROUTER_API_KEY is required for the configured judge"
            )
        if provider == "gemini" and gemini.api_key is None:
            raise ConfigurationError(
                "GEMINI_API_KEY is required for the configured judge"
            )
        if provider == "sarvam" and sarvam.api_key is None:
            raise ConfigurationError(
                "SARVAM_API_KEY is required for the configured judge"
            )
    return JudgeApplicationConfig(
        judge=judge,
        prompt=_read_text(_resolve(root, judge.prompt_path), "judge prompt"),
        openrouter=openrouter,
        gemini=gemini,
        sarvam=sarvam,
    )


def redacted_config_summary(config: ApplicationConfig) -> dict[str, Any]:
    """Return operational configuration details without prompts, case facts, or secrets."""

    return {
        "status": "valid",
        "case_id": config.patient_case.case_id,
        "target_language": config.conversation.target_language,
        "max_doctor_questions": config.conversation.max_doctor_questions,
        "models": {
            "doctor": {
                "provider": config.models.doctor.provider,
                "model": config.models.doctor.model,
            },
            "patient": {
                "provider": config.models.patient.provider,
                "model": config.models.patient.model,
            },
            "translator": {
                "provider": config.models.translator.provider,
                "model": config.models.translator.model,
            },
        },
        "prompts": {
            "doctor_characters": len(config.prompts.doctor),
            "patient_characters": len(config.prompts.patient),
            "translator_characters": len(config.prompts.translator),
        },
        "openrouter": {
            "base_url": str(config.openrouter.base_url),
            "api_key_configured": config.openrouter.api_key is not None,
        },
        "gemini": {
            "base_url": str(config.gemini.base_url),
            "api_key_configured": config.gemini.api_key is not None,
        },
        "sarvam": {
            "base_url": str(config.sarvam.base_url),
            "api_key_configured": config.sarvam.api_key is not None,
        },
    }
