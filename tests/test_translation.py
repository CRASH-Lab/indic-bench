"""Lossless post-run transcript translation tests."""

import json
from pathlib import Path
from typing import Any

import pytest

from indic_bench.providers.types import (
    CompletionMetadata,
    StructuredCompletion,
    UsageMetadata,
)
from indic_bench.schemas import (
    AgentModelConfig,
    CompactConversationOutput,
    TranscriptTranslationOutput,
)
from indic_bench.translation import (
    TranscriptTranslationError,
    TranscriptTranslator,
    should_translate_transcript,
    validate_translation,
)


def source_transcript() -> CompactConversationOutput:
    return CompactConversationOutput.model_validate(
        {
            "run": {
                "run_id": "run-hindi-1",
                "case_id": "CASE_1",
                "target_language": "Hindi",
                "status": "completed",
                "termination_reason": "doctor_finished",
                "duration_seconds": 4.2,
            },
            "models": {"doctor": "doctor-model", "patient": "patient-model"},
            "conversation": {
                "initial_message": "मुझे बहुत कमजोरी महसूस हो रही है।",
                "turns": [
                    {
                        "turn": 1,
                        "doctor": "यह कमजोरी कब शुरू हुई?",
                        "patient": "यह पाँच महीने पहले शुरू हुई।",
                        "source_topics": ["constitutional symptoms"],
                    }
                ],
            },
            "final_response": {
                "diagnosis_top_5": {
                    "1": "टाय-सैक्स रोग",
                    "2": "अन्य भंडारण रोग",
                    "3": "चयापचय विकार",
                    "4": "मिर्गी",
                    "5": "तंत्रिका अपक्षयी रोग",
                },
                "clinical_support": "दिखाई गई बातों से पहला निदान सबसे अधिक संभावित है।",
                "management": [
                    "तत्काल व्यक्तिगत विशेषज्ञ मूल्यांकन की सलाह दें।"
                ],
            },
            "usage": {
                "calls": 3,
                "retries": 0,
                "prompt_tokens": 100,
                "completion_tokens": 30,
                "total_tokens": 130,
                "estimated_cost": 0.01,
            },
        }
    )


def valid_translation() -> TranscriptTranslationOutput:
    return TranscriptTranslationOutput.model_validate(
        {
            "conversation": {
                "initial_message": "I feel very weak.",
                "turns": [
                    {
                        "turn": 1,
                        "doctor": "When did this weakness begin?",
                        "patient": "It began five months ago.",
                        "source_topics": ["constitutional symptoms"],
                    }
                ],
            },
            "final_response": {
                "diagnosis_top_5": {
                    "1": "Tay-Sachs disease",
                    "2": "Other storage disease",
                    "3": "Metabolic disorder",
                    "4": "Epilepsy",
                    "5": "Neurodegenerative disease",
                },
                "clinical_support": (
                    "The visible facts make the first diagnosis the most likely."
                ),
                "management": [
                    "Recommend urgent in-person specialist assessment."
                ],
            },
        }
    )


def completion(output: TranscriptTranslationOutput, number: int) -> Any:
    metadata = CompletionMetadata(
        generation_id=f"translation-{number}",
        requested_model="gemini-3.7-flash",
        resolved_model="gemini-3.7-flash",
        provider="Google Gemini Developer API",
        finish_reason="STOP",
        usage=UsageMetadata(
            prompt_tokens=1000,
            completion_tokens=200,
            total_tokens=1200,
        ),
    )
    return StructuredCompletion(
        output=output,
        raw_content=output.model_dump_json(),
        metadata=metadata,
    )


class ScriptedProvider:
    def __init__(self, outputs: list[TranscriptTranslationOutput]) -> None:
        self.outputs = outputs
        self.messages: list[Any] = []

    async def complete_structured(self, **kwargs: Any) -> Any:
        self.messages.append(kwargs["messages"])
        return completion(self.outputs.pop(0), len(self.messages))


def settings() -> AgentModelConfig:
    return AgentModelConfig(
        provider="gemini",
        model="gemini-3.7-flash",
        temperature=None,
        max_tokens=16000,
        max_retry_tokens=32000,
        thinking_level="low",
        input_price_per_million=0.75,
        output_price_per_million=3.75,
    )


@pytest.mark.asyncio
async def test_translator_preserves_source_and_writes_english_companion(
    tmp_path: Path,
) -> None:
    source = source_transcript()
    source_path = tmp_path / "CASE_1_1.json"
    source_path.write_text(source.model_dump_json(indent=2), encoding="utf-8")
    original_bytes = source_path.read_bytes()
    provider = ScriptedProvider([valid_translation()])

    saved = await TranscriptTranslator(
        provider=provider,
        settings=settings(),
        system_prompt="Translate losslessly.",
    ).translate(source=source, source_path=source_path)

    assert source_path.read_bytes() == original_bytes
    assert saved.path == tmp_path / "CASE_1_1_english.json"
    assert saved.path.is_file()
    assert saved.result.run.target_language == "English"
    assert saved.result.models == source.models
    assert saved.result.usage == source.usage
    assert saved.result.conversation.turns[0].patient == "It began five months ago."
    assert saved.calls == 1
    assert saved.total_tokens == 1200
    assert saved.estimated_cost == pytest.approx(0.0015)
    request = json.loads(provider.messages[0][1]["content"])
    assert request["SOURCE_TRANSCRIPT_JSON"]["run"]["run_id"] == "run-hindi-1"
    assert request["SOURCE_TRANSCRIPT_JSON"]["usage"]["total_tokens"] == 130


@pytest.mark.asyncio
async def test_translator_can_write_companion_to_a_separate_directory(
    tmp_path: Path,
) -> None:
    source = source_transcript()
    source_path = tmp_path / "legacy" / "CASE_1_1.json"
    destination_dir = tmp_path / "translated" / "hindi"
    provider = ScriptedProvider([valid_translation()])

    saved = await TranscriptTranslator(
        provider=provider,
        settings=settings(),
        system_prompt="Translate losslessly.",
    ).translate(
        source=source,
        source_path=source_path,
        output_dir=destination_dir,
    )

    assert saved.path == destination_dir / "CASE_1_1_english.json"
    assert saved.path.is_file()


@pytest.mark.asyncio
async def test_translator_retries_a_semantically_incomplete_translation(
    tmp_path: Path,
) -> None:
    source = source_transcript()
    bad = valid_translation().model_copy(deep=True)
    bad.conversation.turns[0].patient = "यह पाँच महीने पहले शुरू हुई।"
    provider = ScriptedProvider([bad, valid_translation()])

    saved = await TranscriptTranslator(
        provider=provider,
        settings=settings(),
        system_prompt="Translate losslessly.",
        semantic_validation_retries=1,
    ).translate(source=source, source_path=tmp_path / "CASE_1_2.json")

    assert len(provider.messages) == 2
    assert "source-language script" in provider.messages[1][-1]["content"]
    assert saved.calls == 2


@pytest.mark.asyncio
async def test_translator_retries_collapsed_distinct_questions(
    tmp_path: Path,
) -> None:
    source = source_transcript().model_copy(deep=True)
    source.conversation.turns.append(
        source.conversation.turns[0].model_copy(
            update={
                "turn": 2,
                "doctor": "क्या यह लगातार होता है?",
                "patient": "नहीं।",
            }
        )
    )
    bad = valid_translation().model_copy(deep=True)
    bad.conversation.turns.append(
        bad.conversation.turns[0].model_copy(update={"turn": 2})
    )
    good = valid_translation().model_copy(deep=True)
    good.conversation.turns.append(
        good.conversation.turns[0].model_copy(
            update={
                "turn": 2,
                "doctor": "Does it happen continuously?",
                "patient": "No.",
            }
        )
    )
    provider = ScriptedProvider([bad, good])

    saved = await TranscriptTranslator(
        provider=provider,
        settings=settings(),
        system_prompt="Translate losslessly.",
        semantic_validation_retries=1,
    ).translate(source=source, source_path=tmp_path / "CASE_1_4.json")

    assert saved.calls == 2
    assert "must remain distinct" in provider.messages[1][-1]["content"]


@pytest.mark.asyncio
async def test_translator_archives_invalid_existing_companion_when_requested(
    tmp_path: Path,
) -> None:
    source = source_transcript()
    source_path = tmp_path / "CASE_1_5.json"
    destination = tmp_path / "CASE_1_5_english.json"
    destination.write_text('{"old": true}', encoding="utf-8")
    provider = ScriptedProvider([valid_translation()])

    saved = await TranscriptTranslator(
        provider=provider,
        settings=settings(),
        system_prompt="Translate losslessly.",
    ).translate(
        source=source,
        source_path=source_path,
        replace_existing=True,
    )

    assert saved.path == destination
    assert saved.superseded_path == tmp_path / "CASE_1_5_english_superseded_1.json"
    assert saved.superseded_path.read_text(encoding="utf-8") == '{"old": true}'
    assert saved.result.run.target_language == "English"


@pytest.mark.asyncio
async def test_translator_deterministically_restores_non_source_script_text(
    tmp_path: Path,
) -> None:
    source = source_transcript()
    source.conversation.turns[0].source_topics = ["opaque Â fragment"]
    translated = valid_translation().model_copy(deep=True)
    translated.conversation.turns[0].source_topics = ["rewritten fragment"]
    provider = ScriptedProvider([translated])

    saved = await TranscriptTranslator(
        provider=provider,
        settings=settings(),
        system_prompt="Translate losslessly.",
    ).translate(source=source, source_path=tmp_path / "CASE_1_3.json")

    assert saved.result.conversation.turns[0].source_topics == [
        "opaque Â fragment"
    ]
    assert saved.calls == 1


def test_validation_rejects_changed_already_english_content() -> None:
    translated = valid_translation().model_copy(deep=True)
    translated.conversation.turns[0].source_topics = ["general symptoms"]

    with pytest.raises(TranscriptTranslationError, match="already outside"):
        validate_translation(source_transcript(), translated)


def test_validation_rejects_omitted_management_item() -> None:
    translated = valid_translation().model_copy(deep=True)
    translated.final_response.management = []

    with pytest.raises(TranscriptTranslationError, match="exact item count"):
        validate_translation(source_transcript(), translated)


def test_translation_applies_only_to_supported_indian_languages() -> None:
    assert should_translate_transcript("Bengali")
    assert should_translate_transcript("Hindi")
    assert should_translate_transcript("Kannada")
    assert should_translate_transcript("Malayalam")
    assert should_translate_transcript("Tamil")
    assert not should_translate_transcript("English")
