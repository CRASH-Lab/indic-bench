"""Command-line entry point for the conversation pipeline."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from collections.abc import Sequence
from contextlib import AsyncExitStack
from pathlib import Path
from time import perf_counter
from typing import Any

from indic_bench.agents.doctor import DoctorAgent
from indic_bench.agents.patient import PatientAgent
from indic_bench.batch import (
    LANGUAGES,
    BatchInputError,
    BatchManifest,
    BatchRunLock,
    discover_batch_case,
)
from indic_bench.config import (
    PROJECT_ROOT,
    ConfigurationError,
    load_case_rubric,
    load_compact_transcript,
    load_application_config,
    load_batch_models_config,
    load_judge_config,
    redacted_config_summary,
)
from indic_bench.judge import JudgePipeline, JudgeValidationError
from indic_bench.judge_csv import append_saved_judgment_to_csv
from indic_bench.orchestrator import ConversationOrchestrator
from indic_bench.providers.gemini import GeminiClient, GeminiError
from indic_bench.providers.openrouter import OpenRouterClient, OpenRouterError
from indic_bench.providers.sarvam import SarvamClient
from indic_bench.readiness import check_configured_models
from indic_bench.translation import (
    TranscriptTranslationError,
    TranscriptTranslator,
    should_translate_transcript,
)
from indic_bench.validation.conversation import compact_transcript_quality_issues
from indic_bench.schemas import AgentModelConfig, BatchDoctorProfile, JudgeOutput


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="indic-bench")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser(
        "validate-config",
        help="load configuration and print a redacted readiness summary",
    )
    validate.add_argument(
        "--case",
        default="examples/patient_cases/D001_CASE_001.json",
        help="patient-case JSON path, relative to the project root by default",
    )
    validate.add_argument(
        "--project-root",
        default=None,
        help="project root containing config and prompts",
    )
    validate.add_argument(
        "--require-api-key",
        action="store_true",
        help="fail validation if a configured provider API key is unavailable",
    )

    check_models = subparsers.add_parser(
        "check-models",
        help="make one small structured readiness request to each configured model",
    )
    check_models.add_argument(
        "--case",
        default="examples/patient_cases/D001_CASE_001.json",
        help="patient-case JSON path, relative to the project root by default",
    )
    check_models.add_argument(
        "--project-root",
        default=None,
        help="project root containing config and prompts",
    )

    run = subparsers.add_parser(
        "run",
        help="run and save one complete doctor-patient consultation",
    )
    run.add_argument(
        "--case",
        default="examples/patient_cases/D001_CASE_001.json",
        help="patient-case JSON path, relative to the project root by default",
    )
    run.add_argument(
        "--project-root",
        default=None,
        help="project root containing config and prompts",
    )
    run.add_argument(
        "--output-dir",
        default="outputs",
        help="result directory, relative to the project root by default",
    )
    run.add_argument(
        "--language",
        choices=["English", "Bengali", "Hindi", "Kannada", "Malayalam", "Tamil"],
        default=None,
        help="target language override for this consultation",
    )

    translate = subparsers.add_parser(
        "translate",
        help="translate one completed Indic-language transcript into English",
    )
    translate.add_argument(
        "--transcript",
        required=True,
        help="completed compact transcript JSON to translate",
    )
    translate.add_argument(
        "--output-dir",
        default=None,
        help="English companion directory; defaults to the source directory",
    )
    translate.add_argument(
        "--project-root",
        default=None,
        help="project root containing model configuration and translator prompt",
    )

    judge = subparsers.add_parser(
        "judge",
        help="score one saved consultation against its case-specific rubric",
    )
    judge.add_argument(
        "--transcript",
        required=True,
        help="saved compact consultation JSON to score",
    )
    judge.add_argument(
        "--rubric",
        required=True,
        help="case-specific R1/R2/R3 rubric JSON",
    )
    judge.add_argument(
        "--output-dir",
        default="outputs/judgments",
        help="directory for numbered judge reports",
    )
    judge.add_argument(
        "--project-root",
        default=None,
        help="project root containing judge config and prompt",
    )
    judge.add_argument(
        "--summary-csv",
        default=None,
        help=(
            "judge summary CSV path; defaults to "
            "final_outputs/judge_results.csv"
        ),
    )
    judge.add_argument(
        "--judge-config",
        default=None,
        help=(
            "judge model/prompt YAML; defaults to config/llm_judge_gemini-3.8-flash.yaml "
            "under the project root"
        ),
    )
    judge.add_argument(
        "--judge-prompt",
        default=None,
        help=(
            "judge system prompt override; defaults to the judge config's "
            "prompt_path (prompts/judge.md)"
        ),
    )
    judge.add_argument(
        "--thinking-level",
        choices=["none", "low", "medium", "high"],
        default=None,
        help="judge reasoning-effort override",
    )
    judge.add_argument(
        "--allow-fallbacks",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="override whether the configured OpenRouter route may use fallbacks",
    )
    judge.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="judge completion-token ceiling override",
    )
    judge.add_argument(
        "--max-retry-tokens",
        type=int,
        default=None,
        help="judge completion-token ceiling used after structured-output retries",
    )

    batch_run = subparsers.add_parser(
        "batch-run",
        help="run six languages across ordered Doctor models, then judge each",
    )
    batch_run.add_argument(
        "--batch-dir",
        default="data/cases",
        help="directory containing case folders (default: data/cases)",
    )
    batch_run.add_argument("--case-id", required=True, help="case ID to run")
    batch_run.add_argument(
        "--output-root",
        default="final_outputs",
        help="root for transcripts, judgments, manifest, and CSV",
    )
    batch_run.add_argument(
        "--models-config",
        default="config/batch_models.yaml",
        help="ordered Doctor profile configuration",
    )
    batch_run.add_argument(
        "--project-root",
        default=None,
        help="project root containing provider, prompt, and judge configuration",
    )
    batch_run.add_argument(
        "--retry-failed",
        action="store_true",
        help="retry jobs explicitly recorded as failed in an existing manifest",
    )
    batch_run.add_argument(
        "--preflight-only",
        action="store_true",
        help="validate inputs and model availability without generating jobs",
    )
    return parser


async def _run_consultation(args: argparse.Namespace) -> dict[str, object]:
    config = load_application_config(
        project_root=args.project_root,
        case_path=args.case,
        require_api_key=True,
        target_language=args.language,
    )
    doctor_profile: BatchDoctorProfile | None = getattr(args, "doctor_profile", None)
    if doctor_profile is not None:
        doctor_settings = AgentModelConfig.model_validate(
            doctor_profile.model_dump(exclude={"profile_id", "display_name"})
        )
        config.models = config.models.model_copy(
            update={"doctor": doctor_settings}
        )
    root = Path(args.project_root).resolve() if args.project_root else PROJECT_ROOT
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    needs_translation = should_translate_transcript(
        config.conversation.target_language
    )
    configured_providers = {
        config.models.doctor.provider,
        config.models.patient.provider,
    }
    if needs_translation:
        configured_providers.add(config.models.translator.provider)
    translation = None
    translation_error: str | None = None
    translation_duration_seconds: float | None = None
    async with AsyncExitStack() as stack:
        providers: dict[str, Any] = {}
        if "openrouter" in configured_providers:
            if config.openrouter.api_key is None:
                raise ConfigurationError("OPENROUTER_API_KEY is required")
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
                raise ConfigurationError("GEMINI_API_KEY is required")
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
                raise ConfigurationError("SARVAM_API_KEY is required")
            providers["sarvam"] = await stack.enter_async_context(
                SarvamClient(
                    api_key=config.sarvam.api_key,
                    base_url=str(config.sarvam.base_url),
                    max_retries=(
                        config.conversation.failure_policy.invalid_response_retries
                    ),
                )
            )
        doctor = DoctorAgent(
            provider=providers[config.models.doctor.provider],
            settings=config.models.doctor,
            system_prompt=config.prompts.doctor,
            target_language=config.conversation.target_language,
            max_questions=config.conversation.max_doctor_questions,
            invalid_response_retries=(
                config.conversation.failure_policy.invalid_response_retries
            ),
        )
        patient = PatientAgent(
            provider=providers[config.models.patient.provider],
            settings=config.models.patient,
            system_prompt=config.prompts.patient,
            target_language=config.conversation.target_language,
            invalid_response_retries=(
                config.conversation.failure_policy.invalid_response_retries
            ),
        )
        saved = await ConversationOrchestrator(
            doctor=doctor,
            patient=patient,
            doctor_model=config.models.doctor.model,
            patient_model=config.models.patient.model,
            target_language=config.conversation.target_language,
            max_questions=config.conversation.max_doctor_questions,
            output_dir=output_dir,
            doctor_input_price_per_million=(
                config.models.doctor.input_price_per_million
            ),
            doctor_output_price_per_million=(
                config.models.doctor.output_price_per_million
            ),
            patient_input_price_per_million=(
                config.models.patient.input_price_per_million
            ),
            patient_output_price_per_million=(
                config.models.patient.output_price_per_million
            ),
            doctor_price_currency=config.models.doctor.price_currency,
            patient_price_currency=config.models.patient.price_currency,
            doctor_price_tier_threshold_tokens=(
                config.models.doctor.price_tier_threshold_tokens
            ),
            doctor_tiered_input_price_per_million=(
                config.models.doctor.tiered_input_price_per_million
            ),
            doctor_tiered_output_price_per_million=(
                config.models.doctor.tiered_output_price_per_million
            ),
            patient_price_tier_threshold_tokens=(
                config.models.patient.price_tier_threshold_tokens
            ),
            patient_tiered_input_price_per_million=(
                config.models.patient.tiered_input_price_per_million
            ),
            patient_tiered_output_price_per_million=(
                config.models.patient.tiered_output_price_per_million
            ),
        ).run(config.patient_case)

        if saved.result.termination_reason != "failure" and needs_translation:
            translation_start = perf_counter()
            try:
                translation = await TranscriptTranslator(
                    provider=providers[config.models.translator.provider],
                    settings=config.models.translator,
                    system_prompt=config.prompts.translator,
                    semantic_validation_retries=(
                        config.conversation.failure_policy.invalid_response_retries
                    ),
                ).translate(
                    source=load_compact_transcript(saved.path),
                    source_path=saved.path,
                )
            except (
                GeminiError,
                OpenRouterError,
                TranscriptTranslationError,
                OSError,
                ValueError,
            ) as error:
                # The source consultation is already safely persisted. Report the
                # failed post-processing stage without deleting or altering it.
                translation_error = str(error)
            finally:
                translation_duration_seconds = max(
                    perf_counter() - translation_start, 0
                )

    result = saved.result
    compact_result = load_compact_transcript(saved.path)
    if result.termination_reason == "failure":
        status = "failed"
    elif translation_error is not None:
        status = "translation_failed"
    else:
        status = "completed"
    return {
        "status": status,
        "run_id": result.run_id,
        "case_id": result.case_id,
        "termination_reason": result.termination_reason,
        "doctor_question_count": result.doctor_question_count,
        "usage": compact_result.usage.model_dump(),
        "output_path": str(saved.path),
        "english_translation_path": (
            str(translation.path) if translation is not None else None
        ),
        "translation": (
            {
                "provider": config.models.translator.provider,
                "model": config.models.translator.model,
                "calls": translation.calls,
                "prompt_tokens": translation.prompt_tokens,
                "completion_tokens": translation.completion_tokens,
                "total_tokens": translation.total_tokens,
                "estimated_cost": translation.estimated_cost,
                "estimated_cost_currency": config.models.translator.price_currency,
                "duration_seconds": translation_duration_seconds,
            }
            if translation is not None
            else None
        ),
        "failure_reason": result.failure_reason,
        "translation_failure_reason": translation_error,
    }


async def _run_judge(args: argparse.Namespace) -> dict[str, object]:
    root = Path(args.project_root).resolve() if args.project_root else PROJECT_ROOT
    transcript_path = Path(args.transcript)
    rubric_path = Path(args.rubric)
    output_dir = Path(args.output_dir)
    if not transcript_path.is_absolute():
        transcript_path = root / transcript_path
    if not rubric_path.is_absolute():
        rubric_path = root / rubric_path
    if not output_dir.is_absolute():
        output_dir = root / output_dir

    config = load_judge_config(
        project_root=root,
        require_api_key=True,
        **(
            {"config_path": args.judge_config}
            if getattr(args, "judge_config", None)
            else {}
        ),
    )
    prompt_override = getattr(args, "judge_prompt", None)
    if prompt_override:
        prompt_path = Path(prompt_override)
        if not prompt_path.is_absolute():
            prompt_path = root / prompt_path
        try:
            prompt = prompt_path.read_text(encoding="utf-8")
        except OSError as error:
            raise ConfigurationError(
                f"unable to read judge prompt override {prompt_path}: {error}"
            ) from error
        if not prompt.strip():
            raise ConfigurationError(
                f"judge prompt override is empty: {prompt_path}"
            )
        config = config.model_copy(update={"prompt": prompt})
    thinking_override = getattr(args, "thinking_level", None)
    fallback_override = getattr(args, "allow_fallbacks", None)
    max_tokens_override = getattr(args, "max_tokens", None)
    max_retry_tokens_override = getattr(args, "max_retry_tokens", None)
    if (
        thinking_override
        or fallback_override is not None
        or max_tokens_override is not None
        or max_retry_tokens_override is not None
    ):
        model_updates: dict[str, object] = {}
        if thinking_override:
            model_updates["thinking_level"] = thinking_override
        if fallback_override is not None:
            model_updates["allow_fallbacks"] = fallback_override
        if max_tokens_override is not None:
            model_updates["max_tokens"] = max_tokens_override
        if max_retry_tokens_override is not None:
            model_updates["max_retry_tokens"] = max_retry_tokens_override
        model = config.judge.model.model_copy(update=model_updates)
        config = config.model_copy(
            update={"judge": config.judge.model_copy(update={"model": model})}
        )
    rubric = load_case_rubric(rubric_path)
    transcript = load_compact_transcript(transcript_path)
    settings = config.judge.model
    async with AsyncExitStack() as stack:
        if settings.provider == "openrouter":
            if config.openrouter.api_key is None:
                raise ConfigurationError("OPENROUTER_API_KEY is required")
            provider = await stack.enter_async_context(
                OpenRouterClient(
                    api_key=config.openrouter.api_key,
                    base_url=str(config.openrouter.base_url),
                    max_retries=config.openrouter.max_retries,
                    retry_base_seconds=config.openrouter.retry_base_seconds,
                    retry_max_seconds=config.openrouter.retry_max_seconds,
                )
            )
        elif settings.provider == "gemini":
            if config.gemini.api_key is None:
                raise ConfigurationError("GEMINI_API_KEY is required")
            provider = await stack.enter_async_context(
                GeminiClient(
                    api_key=config.gemini.api_key,
                    base_url=str(config.gemini.base_url),
                    timeout_seconds=config.gemini.timeout_seconds,
                    max_retries=config.gemini.max_retries,
                    retry_base_seconds=config.gemini.retry_base_seconds,
                    retry_max_seconds=config.gemini.retry_max_seconds,
                )
            )
        else:
            if config.sarvam.api_key is None:
                raise ConfigurationError("SARVAM_API_KEY is required")
            provider = await stack.enter_async_context(
                SarvamClient(
                    api_key=config.sarvam.api_key,
                    base_url=str(config.sarvam.base_url),
                    max_retries=config.judge.semantic_validation_retries,
                )
            )
        summary_csv = Path(
            getattr(args, "summary_csv", None)
            or root / "final_outputs" / "judge_results.csv"
        )
        if not summary_csv.is_absolute():
            summary_csv = root / summary_csv
        saved = await JudgePipeline(
            provider=provider,
            config=config,
            output_dir=output_dir,
            summary_csv_path=summary_csv,
            summary_csv_extra=getattr(args, "summary_csv_extra", None),
        ).run(
            rubric=rubric,
            transcript=transcript,
            rubric_path=rubric_path,
            transcript_path=transcript_path,
        )
    result = saved.result
    return {
        "status": "completed",
        "judge_run_id": result.run.judge_run_id,
        "case_id": result.run.case_id,
        "scores": {
            "R1": result.R1_elicitation.score_out_of_100,
            "R2": result.R2_diagnosis.score_out_of_100,
            "R3": result.R3_management.score_out_of_100,
            "overall": result.overall.score_out_of_100,
        },
        "R2_match": {
            "matched_diagnosis": result.R2_diagnosis.matched_diagnosis,
            "rank": result.R2_diagnosis.rank,
            "rank_votes": result.R2_diagnosis.rank_votes,
        },
        "consensus": result.consensus.model_dump(),
        "usage": result.usage.model_dump(),
        "output_path": str(saved.path),
        "summary_csv_path": str(saved.summary_csv_path),
        "summary_csv_error": saved.summary_csv_error,
    }


async def _run_translation(args: argparse.Namespace) -> dict[str, object]:
    root = Path(args.project_root).resolve() if args.project_root else PROJECT_ROOT
    transcript_path = Path(args.transcript)
    if not transcript_path.is_absolute():
        transcript_path = root / transcript_path
    source = load_compact_transcript(transcript_path)
    if not should_translate_transcript(source.run.target_language):
        raise TranscriptTranslationError(
            "source transcript language must be Bengali, Hindi, Kannada, "
            "Malayalam, or Tamil"
        )
    output_dir = Path(args.output_dir) if args.output_dir is not None else None
    if output_dir is not None and not output_dir.is_absolute():
        output_dir = root / output_dir

    config = load_application_config(
        project_root=root,
        require_api_key=False,
        target_language=source.run.target_language,
    )
    settings = config.models.translator
    async with AsyncExitStack() as stack:
        if settings.provider == "gemini":
            if config.gemini.api_key is None:
                raise ConfigurationError("GEMINI_API_KEY is required")
            provider = await stack.enter_async_context(
                GeminiClient(
                    api_key=config.gemini.api_key,
                    base_url=str(config.gemini.base_url),
                    timeout_seconds=config.gemini.timeout_seconds,
                    max_retries=config.gemini.max_retries,
                    retry_base_seconds=config.gemini.retry_base_seconds,
                    retry_max_seconds=config.gemini.retry_max_seconds,
                )
            )
        elif settings.provider == "openrouter":
            if config.openrouter.api_key is None:
                raise ConfigurationError("OPENROUTER_API_KEY is required")
            provider = await stack.enter_async_context(
                OpenRouterClient(
                    api_key=config.openrouter.api_key,
                    base_url=str(config.openrouter.base_url),
                    max_retries=config.openrouter.max_retries,
                    retry_base_seconds=config.openrouter.retry_base_seconds,
                    retry_max_seconds=config.openrouter.retry_max_seconds,
                )
            )
        else:
            if config.sarvam.api_key is None:
                raise ConfigurationError("SARVAM_API_KEY is required")
            provider = await stack.enter_async_context(
                SarvamClient(
                    api_key=config.sarvam.api_key,
                    base_url=str(config.sarvam.base_url),
                    max_retries=(
                        config.conversation.failure_policy.invalid_response_retries
                    ),
                )
            )
        translation_started = perf_counter()
        saved = await TranscriptTranslator(
            provider=provider,
            settings=settings,
            system_prompt=config.prompts.translator,
            semantic_validation_retries=(
                config.conversation.failure_policy.invalid_response_retries
            ),
        ).translate(
            source=source,
            source_path=transcript_path,
            output_dir=output_dir,
            replace_existing=getattr(args, "replace_existing", False),
        )
        translation_duration_seconds = max(
            perf_counter() - translation_started,
            0,
        )
    return {
        "status": "completed",
        "case_id": source.run.case_id,
        "source_language": source.run.target_language,
        "source_path": str(transcript_path),
        "english_translation_path": str(saved.path),
        "superseded_translation_path": (
            str(saved.superseded_path) if saved.superseded_path is not None else None
        ),
        "translation": {
            "provider": settings.provider,
            "model": settings.model,
            "calls": saved.calls,
            "prompt_tokens": saved.prompt_tokens,
            "completion_tokens": saved.completion_tokens,
            "total_tokens": saved.total_tokens,
            "estimated_cost": saved.estimated_cost,
            "estimated_cost_currency": settings.price_currency,
            "duration_seconds": translation_duration_seconds,
        },
    }


async def _batch_preflight(
    *,
    root: Path,
    case_path: Path,
    profiles: list[BatchDoctorProfile],
) -> dict[str, Any]:
    """Verify every configured provider/model before the first consultation."""

    app_config = load_application_config(
        project_root=root,
        case_path=case_path,
        require_api_key=False,
        target_language="English",
    )
    judge_config = load_judge_config(project_root=root, require_api_key=False)
    required_providers = {
        profile.provider for profile in profiles
    } | {
        app_config.models.patient.provider,
        app_config.models.translator.provider,
        judge_config.judge.model.provider,
    }
    keys = {
        "openrouter": app_config.openrouter.api_key,
        "gemini": app_config.gemini.api_key,
        "sarvam": app_config.sarvam.api_key,
    }
    missing = [provider for provider in required_providers if keys[provider] is None]
    if missing:
        raise ConfigurationError(
            "missing API key for batch providers: " + ", ".join(sorted(missing))
        )

    async with AsyncExitStack() as stack:
        providers: dict[str, Any] = {}
        if "openrouter" in required_providers:
            providers["openrouter"] = await stack.enter_async_context(
                OpenRouterClient(
                    api_key=app_config.openrouter.api_key,
                    base_url=str(app_config.openrouter.base_url),
                    max_retries=app_config.openrouter.max_retries,
                    retry_base_seconds=app_config.openrouter.retry_base_seconds,
                    retry_max_seconds=app_config.openrouter.retry_max_seconds,
                )
            )
        if "gemini" in required_providers:
            providers["gemini"] = await stack.enter_async_context(
                GeminiClient(
                    api_key=app_config.gemini.api_key,
                    base_url=str(app_config.gemini.base_url),
                    timeout_seconds=app_config.gemini.timeout_seconds,
                    max_retries=app_config.gemini.max_retries,
                    retry_base_seconds=app_config.gemini.retry_base_seconds,
                    retry_max_seconds=app_config.gemini.retry_max_seconds,
                )
            )
        if "sarvam" in required_providers:
            providers["sarvam"] = await stack.enter_async_context(
                SarvamClient(
                    api_key=app_config.sarvam.api_key,
                    base_url=str(app_config.sarvam.base_url),
                    max_retries=2,
                )
            )

        doctor_models = []
        for profile in profiles:
            readiness = await providers[profile.provider].check_model(profile.model)
            if not readiness.supports_structured_outputs:
                raise ConfigurationError(
                    f"batch Doctor model lacks structured outputs: {profile.model}"
                )
            doctor_models.append(
                {
                    "profile_id": profile.profile_id,
                    "provider": profile.provider,
                    "model": readiness.model,
                    "name": readiness.name,
                    "prompt_price_per_token": readiness.prompt_price_per_token,
                    "completion_price_per_token": (
                        readiness.completion_price_per_token
                    ),
                }
            )
        patient = await providers[app_config.models.patient.provider].check_model(
            app_config.models.patient.model
        )
        translator = await providers[
            app_config.models.translator.provider
        ].check_model(app_config.models.translator.model)
        judge = await providers[judge_config.judge.model.provider].check_model(
            judge_config.judge.model.model
        )
    return {
        "status": "ready",
        "doctor_models": doctor_models,
        "patient_model": patient.model,
        "translator_model": translator.model,
        "judge_model": judge.model,
    }


def _valid_consultation_summary(
    summary: dict[str, Any] | None,
    *,
    language: str,
) -> bool:
    if not summary or summary.get("status") != "completed":
        return False
    try:
        source = load_compact_transcript(Path(summary["output_path"]))
        if source.run.status != "completed" or source.final_response is None:
            return False
        if compact_transcript_quality_issues(source):
            return False
        if language != "English":
            translated_path = summary.get("english_translation_path")
            if not translated_path:
                return False
            translated = load_compact_transcript(Path(translated_path))
            if (
                translated.run.status != "completed"
                or compact_transcript_quality_issues(translated)
            ):
                return False
    except (OSError, ConfigurationError, KeyError, TypeError, ValueError):
        return False
    return True


def _valid_judgment_summary(
    summary: dict[str, Any] | None,
    *,
    transcript_path: Path | None = None,
) -> bool:
    if not summary or summary.get("status") != "completed":
        return False
    try:
        judge_path = Path(summary["output_path"])
        result = JudgeOutput.model_validate_json(
            judge_path.read_text(encoding="utf-8")
        )
        if transcript_path is not None:
            expected_transcript = transcript_path.resolve()
            stored_transcript = Path(result.run.transcript_path)
            if not stored_transcript.is_file():
                stored_transcript = judge_path.parent / stored_transcript.name
            if stored_transcript.resolve() != expected_transcript:
                return False
            if judge_path.stat().st_mtime_ns < expected_transcript.stat().st_mtime_ns:
                return False
    except (OSError, KeyError, TypeError, ValueError):
        return False
    return result.run.status == "completed"


def _recover_consultation(
    *,
    output_dir: Path,
    case_id: str,
    language: str,
    doctor_model: str,
) -> dict[str, Any] | None:
    pattern = re.compile(rf"^{re.escape(case_id)}_(\d+)\.json$")
    candidates = sorted(
        (
            path
            for path in output_dir.glob(f"{case_id}_*.json")
            if pattern.fullmatch(path.name)
        ),
        key=lambda path: int(pattern.fullmatch(path.name).group(1)),  # type: ignore[union-attr]
        reverse=True,
    )
    for path in candidates:
        try:
            transcript = load_compact_transcript(path)
        except (OSError, ConfigurationError, ValueError):
            continue
        if (
            transcript.run.status != "completed"
            or transcript.run.target_language != language
            or transcript.models.doctor != doctor_model
            or compact_transcript_quality_issues(transcript)
        ):
            continue
        translated_path = path.with_name(f"{path.stem}_english.json")
        translation_pending = language != "English" and not translated_path.is_file()
        replace_existing_translation = False
        if language != "English" and translated_path.is_file():
            try:
                translated = load_compact_transcript(translated_path)
            except (OSError, ConfigurationError, ValueError):
                translation_pending = True
                replace_existing_translation = True
            else:
                translation_pending = translated.run.status != "completed"
                if compact_transcript_quality_issues(translated):
                    translation_pending = True
                    replace_existing_translation = True
        return {
            "status": "translation_pending" if translation_pending else "completed",
            "run_id": transcript.run.run_id,
            "case_id": transcript.run.case_id,
            "termination_reason": transcript.run.termination_reason,
            "doctor_question_count": len(transcript.conversation.turns),
            "usage": transcript.usage.model_dump(),
            "output_path": str(path.resolve()),
            "english_translation_path": (
                str(translated_path.resolve())
                if language != "English" and not translation_pending
                else None
            ),
            "translation": None,
            "replace_existing_translation": replace_existing_translation,
            "recovered_from_disk": True,
        }
    return None


def _recover_judgment(
    *,
    output_dir: Path,
    transcript_path: Path,
    summary_csv: Path,
    replace_judge_run_ids: list[str] | None = None,
) -> dict[str, Any] | None:
    expected_transcript = transcript_path.resolve()
    superseded_ids = set(replace_judge_run_ids or [])
    for path in sorted(output_dir.glob("*_judge_*.json")):
        try:
            result = JudgeOutput.model_validate_json(path.read_text(encoding="utf-8"))
            if result.run.judge_run_id in superseded_ids:
                continue
            stored_transcript = Path(result.run.transcript_path)
            if not stored_transcript.is_file():
                stored_transcript = path.parent / stored_transcript.name
            if stored_transcript.resolve() != expected_transcript:
                continue
            if path.stat().st_mtime_ns < expected_transcript.stat().st_mtime_ns:
                continue
            append_saved_judgment_to_csv(
                csv_path=summary_csv,
                judge_path=path,
                extra={
                    "replace_judge_run_ids": replace_judge_run_ids or [],
                },
            )
        except (OSError, ValueError):
            continue
        return {
            "status": "completed",
            "judge_run_id": result.run.judge_run_id,
            "case_id": result.run.case_id,
            "scores": {
                "R1": result.R1_elicitation.score_out_of_100,
                "R2": result.R2_diagnosis.score_out_of_100,
                "R3": result.R3_management.score_out_of_100,
                "overall": result.overall.score_out_of_100,
            },
            "usage": result.usage.model_dump(),
            "output_path": str(path.resolve()),
            "summary_csv_path": str(summary_csv.resolve()),
            "summary_csv_error": None,
            "recovered_from_disk": True,
        }
    return None


async def _run_batch(args: argparse.Namespace) -> dict[str, Any]:
    batch_started = perf_counter()

    def progress(message: str) -> None:
        elapsed = perf_counter() - batch_started
        print(f"[batch +{elapsed:7.1f}s] {message}", file=sys.stderr, flush=True)

    root = Path(args.project_root).resolve() if args.project_root else PROJECT_ROOT
    batch_dir = Path(args.batch_dir)
    output_root = Path(args.output_root)
    models_path = Path(args.models_config)
    if not batch_dir.is_absolute():
        batch_dir = root / batch_dir
    if not output_root.is_absolute():
        output_root = root / output_root
    if not models_path.is_absolute():
        models_path = root / models_path

    case = discover_batch_case(batch_dir, args.case_id)
    batch_models = load_batch_models_config(models_path)
    profiles = batch_models.doctor_models
    case_output = output_root / case.case_id
    manifest_path = case_output / "batch_manifest.json"
    summary_csv = output_root / "judge_results.csv"
    profile_dumps = [profile.model_dump() for profile in profiles]
    manifest = BatchManifest.load_or_create(
        path=manifest_path,
        case=case,
        profiles=profile_dumps,
        output_root=output_root,
    )

    total_jobs = len(manifest.data["jobs"])
    progress(
        f"case {case.case_id}: {total_jobs} jobs "
        f"({len(profiles)} doctor models x {len(LANGUAGES)} languages)"
    )
    progress("checking provider credentials and model availability")
    preflight = await _batch_preflight(
        root=root,
        case_path=case.patient_paths["English"],
        profiles=profiles,
    )
    manifest.data["preflight"] = preflight
    manifest.save()
    progress("preflight completed")
    if getattr(args, "preflight_only", False):
        return {
            "status": "ready",
            "batch_run_id": manifest.data["batch_run_id"],
            "case_id": case.case_id,
            "completed_jobs": sum(
                job["status"] == "completed" for job in manifest.data["jobs"]
            ),
            "failed_jobs": sum(
                job["status"] == "failed" for job in manifest.data["jobs"]
            ),
            "total_jobs": len(manifest.data["jobs"]),
            "manifest_path": str(manifest_path.resolve()),
            "summary_csv_path": str(summary_csv.resolve()),
            "preflight": preflight,
        }

    with BatchRunLock(case_output / ".batch-run.lock"):
        interrupted_jobs = manifest.recover_interrupted_jobs()
        if interrupted_jobs:
            progress(
                f"recovered {interrupted_jobs} interrupted job(s) as failed; "
                "they are eligible for --retry-failed"
            )
        for profile in profiles:
            for language in LANGUAGES:
                job = manifest.job(profile.profile_id, language)
                job_number = next(
                    index
                    for index, candidate in enumerate(manifest.data["jobs"], start=1)
                    if candidate is job
                )
                label = (
                    f"[{job_number:02d}/{total_jobs}] "
                    f"{profile.display_name} / {language}"
                )
                if job["status"] == "completed":
                    consultation_valid = _valid_consultation_summary(
                        job.get("consultation"), language=language
                    )
                    completed_judge_input = None
                    if consultation_valid:
                        completed_consultation = job["consultation"]
                        completed_judge_input = Path(
                            completed_consultation.get("english_translation_path")
                            or completed_consultation["output_path"]
                        )
                    judgment_valid = _valid_judgment_summary(
                        job.get("judgment"),
                        transcript_path=completed_judge_input,
                    )
                    if consultation_valid and judgment_valid:
                        progress(f"{label}: skipped (already completed)")
                        continue
                    if not args.retry_failed:
                        raise BatchInputError(
                            f"completed manifest job has invalid artifacts: "
                            f"{profile.profile_id}/{language}; rerun with "
                            "--retry-failed to regenerate only invalid artifacts"
                        )
                    previous_judgment = job.get("judgment") or {}
                    previous_judge_run_id = previous_judgment.get("judge_run_id")
                    superseded = job.setdefault("superseded_judge_run_ids", [])
                    if (
                        previous_judge_run_id
                        and previous_judge_run_id not in superseded
                    ):
                        superseded.append(previous_judge_run_id)
                    job.update(
                        status="failed",
                        consultation=(job.get("consultation") if consultation_valid else None),
                        judgment=None,
                        error="completed artifacts failed integrity validation",
                    )
                    manifest.save()
                    progress(f"{label}: invalid completed artifacts will be regenerated")
                if job["status"] == "failed" and not args.retry_failed:
                    progress(
                        f"{label}: skipped (previously failed; use --retry-failed)"
                    )
                    continue

                manifest.start_job(job)
                job_started = perf_counter()
                progress(f"{label}: starting attempt {job['attempts']}")
                consultation = job.get("consultation")
                judgment = job.get("judgment")
                try:
                    job_dir = Path(job["output_dir"])
                    if not _valid_consultation_summary(
                        consultation, language=language
                    ):
                        progress(f"{label}: checking for a recoverable transcript")
                        consultation = _recover_consultation(
                            output_dir=job_dir,
                            case_id=case.case_id,
                            language=language,
                            doctor_model=profile.model,
                        )
                    if consultation is None:
                        suffix = (
                            " + English translation" if language != "English" else ""
                        )
                        progress(f"{label}: generating consultation{suffix}")
                        consultation = await _run_consultation(
                            argparse.Namespace(
                                project_root=str(root),
                                case=str(case.patient_paths[language]),
                                output_dir=str(job_dir),
                                language=language,
                                doctor_profile=profile,
                            )
                        )
                    elif consultation.get("status") == "translation_pending":
                        progress(
                            f"{label}: recovered transcript; generating only the "
                            "English translation"
                        )
                        translation_result = await _run_translation(
                            argparse.Namespace(
                                project_root=str(root),
                                transcript=consultation["output_path"],
                                output_dir=str(job_dir),
                                replace_existing=consultation.get(
                                    "replace_existing_translation", False
                                ),
                            )
                        )
                        consultation = {
                            **consultation,
                            "status": "completed",
                            "english_translation_path": translation_result[
                                "english_translation_path"
                            ],
                            "translation": translation_result["translation"],
                            "superseded_translation_path": translation_result.get(
                                "superseded_translation_path"
                            ),
                            "translation_failure_reason": None,
                        }
                    else:
                        progress(f"{label}: recovered existing consultation")
                    if consultation.get("status") != "completed":
                        raise RuntimeError(
                            "consultation stage returned "
                            f"{consultation.get('status')}: "
                            f"{consultation.get('failure_reason') or consultation.get('translation_failure_reason')}"
                        )
                    progress(
                        f"{label}: consultation ready "
                        f"({perf_counter() - job_started:.1f}s elapsed)"
                    )

                    judge_input = Path(
                        consultation.get("english_translation_path")
                        or consultation["output_path"]
                    )
                    if not _valid_judgment_summary(
                        judgment,
                        transcript_path=judge_input,
                    ):
                        progress(f"{label}: checking for a recoverable judgment")
                        judgment = _recover_judgment(
                            output_dir=job_dir,
                            transcript_path=judge_input,
                            summary_csv=summary_csv,
                            replace_judge_run_ids=job.get(
                                "superseded_judge_run_ids"
                            ),
                        )
                    if judgment is None:
                        progress(f"{label}: running judge")
                        judgment = await _run_judge(
                            argparse.Namespace(
                                project_root=str(root),
                                transcript=str(judge_input),
                                rubric=str(case.rubric_path),
                                output_dir=str(job_dir),
                                summary_csv=str(summary_csv),
                                summary_csv_extra={
                                    "translation": consultation.get("translation"),
                                    "replace_judge_run_ids": job.get(
                                        "superseded_judge_run_ids", []
                                    ),
                                },
                            )
                        )
                    else:
                        progress(f"{label}: recovered existing judgment")
                    if judgment.get("status") != "completed":
                        raise RuntimeError(
                            f"judge stage returned {judgment.get('status')}"
                        )
                    if judgment.get("summary_csv_error"):
                        append_saved_judgment_to_csv(
                            csv_path=summary_csv,
                            judge_path=Path(judgment["output_path"]),
                            extra={
                                "replace_judge_run_ids": job.get(
                                    "superseded_judge_run_ids", []
                                ),
                            },
                        )
                        judgment["summary_csv_error"] = None
                    manifest.finish_job(
                        job,
                        consultation=consultation,
                        judgment=judgment,
                        error=None,
                    )
                    completed_now = sum(
                        item["status"] == "completed"
                        for item in manifest.data["jobs"]
                    )
                    progress(
                        f"{label}: completed in {perf_counter() - job_started:.1f}s "
                        f"({completed_now}/{total_jobs} complete)"
                    )
                except Exception as error:
                    manifest.finish_job(
                        job,
                        consultation=consultation,
                        judgment=judgment,
                        error=f"{type(error).__name__}: {error}",
                    )
                    progress(
                        f"{label}: FAILED after {perf_counter() - job_started:.1f}s: "
                        f"{type(error).__name__}: {error}"
                    )

    completed = sum(job["status"] == "completed" for job in manifest.data["jobs"])
    failed = sum(job["status"] == "failed" for job in manifest.data["jobs"])
    progress(
        f"finished with status={manifest.data['status']}; "
        f"completed={completed}, failed={failed}, total={total_jobs}"
    )
    return {
        "status": manifest.data["status"],
        "batch_run_id": manifest.data["batch_run_id"],
        "case_id": case.case_id,
        "completed_jobs": completed,
        "failed_jobs": failed,
        "total_jobs": len(manifest.data["jobs"]),
        "manifest_path": str(manifest_path.resolve()),
        "summary_csv_path": str(summary_csv.resolve()),
        "preflight": preflight,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Validate command-line arguments and execute the selected command."""

    args = _build_parser().parse_args(argv)
    if args.command == "validate-config":
        try:
            config = load_application_config(
                project_root=args.project_root,
                case_path=args.case,
                require_api_key=args.require_api_key,
            )
        except ConfigurationError as error:
            print(f"Configuration error: {error}", file=sys.stderr)
            return 2

        print(json.dumps(redacted_config_summary(config), indent=2))
        return 0

    if args.command == "check-models":
        try:
            config = load_application_config(
                project_root=args.project_root,
                case_path=args.case,
                require_api_key=True,
            )
            result = asyncio.run(check_configured_models(config))
        except (ConfigurationError, OpenRouterError, GeminiError, ValueError) as error:
            print(f"Model readiness error: {error}", file=sys.stderr)
            return 2

        print(json.dumps(result, indent=2))
        return 0

    if args.command == "run":
        try:
            summary = asyncio.run(_run_consultation(args))
        except (
            ConfigurationError,
            OpenRouterError,
            GeminiError,
            OSError,
            ValueError,
        ) as error:
            print(f"Conversation error: {error}", file=sys.stderr)
            return 2
        print(json.dumps(summary, indent=2))
        return 0 if summary["status"] == "completed" else 1

    if args.command == "judge":
        try:
            summary = asyncio.run(_run_judge(args))
        except (
            ConfigurationError,
            OpenRouterError,
            GeminiError,
            JudgeValidationError,
            ValueError,
            TypeError,
        ) as error:
            print(f"Judge error: {error}", file=sys.stderr)
            return 2
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "batch-run":
        try:
            summary = asyncio.run(_run_batch(args))
        except (
            BatchInputError,
            ConfigurationError,
            OpenRouterError,
            GeminiError,
            OSError,
            ValueError,
        ) as error:
            print(f"Batch error: {error}", file=sys.stderr)
            return 2
        print(json.dumps(summary, indent=2))
        return 0 if summary["status"] in {"completed", "ready"} else 1

    if args.command == "translate":
        try:
            summary = asyncio.run(_run_translation(args))
        except (
            ConfigurationError,
            OpenRouterError,
            GeminiError,
            TranscriptTranslationError,
            OSError,
            ValueError,
        ) as error:
            print(f"Translation error: {error}", file=sys.stderr)
            return 2
        print(json.dumps(summary, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
