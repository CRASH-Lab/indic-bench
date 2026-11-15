"""Validated post-run translation of compact consultation transcripts."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from indic_bench.agents.base import ChatMessage, StructuredCompletionProvider
from indic_bench.schemas import (
    AgentModelConfig,
    CompactConversationOutput,
    TranscriptTranslationOutput,
)


TRANSLATED_SOURCE_LANGUAGES = frozenset(
    {"Bengali", "Hindi", "Kannada", "Malayalam", "Tamil"}
)
SOURCE_SCRIPT_PATTERNS = {
    "Bengali": re.compile(r"[\u0980-\u09ff]"),
    "Hindi": re.compile(r"[\u0900-\u097f]"),
    "Kannada": re.compile(r"[\u0c80-\u0cff]"),
    "Malayalam": re.compile(r"[\u0d00-\u0d7f]"),
    "Tamil": re.compile(r"[\u0b80-\u0bff]"),
}


class TranscriptTranslationError(ValueError):
    """The translation omitted, changed, or failed to translate source content."""


@dataclass(frozen=True)
class SavedTranscriptTranslation:
    """Validated English companion transcript and its provider usage."""

    result: CompactConversationOutput
    path: Path
    calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost: float
    superseded_path: Path | None = None


def should_translate_transcript(language: str) -> bool:
    """Return whether the post-run English translation stage applies."""

    return language in TRANSLATED_SOURCE_LANGUAGES


def _validate_text_translation(
    source: str,
    translated: str,
    *,
    script_pattern: re.Pattern[str],
    location: str,
) -> None:
    controls = sorted(
        {
            f"U+{ord(character):04X}"
            for character in translated
            if unicodedata.category(character) == "Cc"
            and character not in {"\t", "\n", "\r"}
        }
    )
    if controls:
        raise TranscriptTranslationError(
            f"{location} contains unreadable control characters: "
            + ", ".join(controls)
        )
    if script_pattern.search(translated):
        raise TranscriptTranslationError(
            f"{location} still contains source-language script"
        )
    # Content already written entirely outside the source script is data too;
    # preserving it verbatim prevents the translator from paraphrasing English
    # opening messages, abbreviations, model-created labels, or source topics.
    if not script_pattern.search(source) and translated != source:
        raise TranscriptTranslationError(
            f"{location} changed text that was already outside the source script"
        )


def _preserve_non_source_script_text(
    source: CompactConversationOutput,
    translated: TranscriptTranslationOutput,
    *,
    script_pattern: re.Pattern[str],
) -> TranscriptTranslationOutput:
    """Restore source fragments that require no translation.

    Model-created English labels, abbreviations, numbers, and even malformed
    non-source-script text are source data. Restoring those fields before
    validation is deterministic and avoids asking the model to reproduce an
    opaque byte sequence exactly.
    """

    output = translated.model_copy(deep=True)

    def preserved(source_text: str, translated_text: str) -> str:
        return (
            source_text
            if not script_pattern.search(source_text)
            else translated_text
        )

    output.conversation.initial_message = preserved(
        source.conversation.initial_message,
        output.conversation.initial_message,
    )
    for source_turn, output_turn in zip(
        source.conversation.turns,
        output.conversation.turns,
        strict=False,
    ):
        output_turn.doctor = preserved(source_turn.doctor, output_turn.doctor)
        output_turn.patient = preserved(source_turn.patient, output_turn.patient)
        for index in range(
            min(len(source_turn.source_topics), len(output_turn.source_topics))
        ):
            output_turn.source_topics[index] = preserved(
                source_turn.source_topics[index],
                output_turn.source_topics[index],
            )

    if source.final_response is not None:
        for rank, source_diagnosis in source.final_response.diagnosis_top_5.items():
            if rank in output.final_response.diagnosis_top_5:
                output.final_response.diagnosis_top_5[rank] = preserved(
                    source_diagnosis,
                    output.final_response.diagnosis_top_5[rank],
                )
        output.final_response.clinical_support = preserved(
            source.final_response.clinical_support,
            output.final_response.clinical_support,
        )
        for index in range(
            min(
                len(source.final_response.management),
                len(output.final_response.management),
            )
        ):
            output.final_response.management[index] = preserved(
                source.final_response.management[index],
                output.final_response.management[index],
            )
    return output


def validate_translation(
    source: CompactConversationOutput,
    translated: TranscriptTranslationOutput,
) -> TranscriptTranslationOutput:
    """Enforce lossless structure and source-script removal."""

    language = source.run.target_language
    if language not in TRANSLATED_SOURCE_LANGUAGES:
        raise TranscriptTranslationError(
            f"translation is not configured for source language {language!r}"
        )
    if source.run.status != "completed" or source.final_response is None:
        raise TranscriptTranslationError("only completed transcripts can be translated")
    pattern = SOURCE_SCRIPT_PATTERNS[language]
    source_conversation = source.conversation
    output_conversation = translated.conversation
    if len(output_conversation.turns) != len(source_conversation.turns):
        raise TranscriptTranslationError(
            "translated transcript must preserve the exact number of turns"
        )
    translated_questions = [
        turn.doctor.strip().casefold() for turn in output_conversation.turns
    ]
    if len(translated_questions) != len(set(translated_questions)):
        raise TranscriptTranslationError(
            "translated doctor questions must remain distinct"
        )
    _validate_text_translation(
        source_conversation.initial_message,
        output_conversation.initial_message,
        script_pattern=pattern,
        location="conversation.initial_message",
    )
    for index, (source_turn, output_turn) in enumerate(
        zip(source_conversation.turns, output_conversation.turns, strict=True)
    ):
        location = f"conversation.turns[{index}]"
        if output_turn.turn != source_turn.turn:
            raise TranscriptTranslationError(f"{location}.turn changed")
        if len(output_turn.source_topics) != len(source_turn.source_topics):
            raise TranscriptTranslationError(
                f"{location}.source_topics must preserve exact item count"
            )
        _validate_text_translation(
            source_turn.doctor,
            output_turn.doctor,
            script_pattern=pattern,
            location=f"{location}.doctor",
        )
        _validate_text_translation(
            source_turn.patient,
            output_turn.patient,
            script_pattern=pattern,
            location=f"{location}.patient",
        )
        for topic_index, (source_topic, output_topic) in enumerate(
            zip(source_turn.source_topics, output_turn.source_topics, strict=True)
        ):
            _validate_text_translation(
                source_topic,
                output_topic,
                script_pattern=pattern,
                location=f"{location}.source_topics[{topic_index}]",
            )

    source_final = source.final_response
    output_final = translated.final_response
    if list(output_final.diagnosis_top_5) != list(source_final.diagnosis_top_5):
        raise TranscriptTranslationError(
            "diagnosis_top_5 must preserve ranks 1 through 5 in source order"
        )
    for rank in source_final.diagnosis_top_5:
        _validate_text_translation(
            source_final.diagnosis_top_5[rank],
            output_final.diagnosis_top_5[rank],
            script_pattern=pattern,
            location=f"final_response.diagnosis_top_5.{rank}",
        )
    _validate_text_translation(
        source_final.clinical_support,
        output_final.clinical_support,
        script_pattern=pattern,
        location="final_response.clinical_support",
    )
    if len(output_final.management) != len(source_final.management):
        raise TranscriptTranslationError(
            "final_response.management must preserve exact item count"
        )
    for index, (source_item, output_item) in enumerate(
        zip(source_final.management, output_final.management, strict=True)
    ):
        _validate_text_translation(
            source_item,
            output_item,
            script_pattern=pattern,
            location=f"final_response.management[{index}]",
        )
    return translated


class TranscriptTranslator:
    """Translate a complete saved transcript and persist a safe English companion."""

    def __init__(
        self,
        *,
        provider: StructuredCompletionProvider,
        settings: AgentModelConfig,
        system_prompt: str,
        semantic_validation_retries: int = 2,
    ) -> None:
        if semantic_validation_retries < 0:
            raise ValueError("semantic_validation_retries must be non-negative")
        self._provider = provider
        self._settings = settings
        self._system_prompt = system_prompt
        self._semantic_validation_retries = semantic_validation_retries

    async def translate(
        self,
        *,
        source: CompactConversationOutput,
        source_path: Path,
        output_dir: Path | None = None,
        replace_existing: bool = False,
    ) -> SavedTranscriptTranslation:
        language = source.run.target_language
        if not should_translate_transcript(language):
            raise TranscriptTranslationError(
                f"translation is not configured for source language {language!r}"
            )
        user_payload = {
            "SOURCE_LANGUAGE": language,
            "TARGET_LANGUAGE": "English",
            "SOURCE_TRANSCRIPT_JSON": source.model_dump(mode="json"),
        }
        base_messages: list[ChatMessage] = [
            {"role": "system", "content": self._system_prompt},
            {
                "role": "user",
                "content": json.dumps(user_payload, ensure_ascii=False),
            },
        ]
        messages = list(base_messages)
        metadata_items: list[Any] = []
        output: TranscriptTranslationOutput | None = None
        last_error: TranscriptTranslationError | None = None
        for attempt in range(self._semantic_validation_retries + 1):
            completion = await self._provider.complete_structured(
                settings=self._settings,
                messages=messages,
                output_type=TranscriptTranslationOutput,
                schema_name="transcript_translation",
                strict_schema=True,
            )
            metadata_items.extend(completion.all_metadata)
            try:
                pattern = SOURCE_SCRIPT_PATTERNS[language]
                candidate = _preserve_non_source_script_text(
                    source,
                    completion.output,
                    script_pattern=pattern,
                )
                output = validate_translation(source, candidate)
                break
            except TranscriptTranslationError as error:
                last_error = error
                if attempt == self._semantic_validation_retries:
                    raise
                messages.extend(
                    [
                        {"role": "assistant", "content": completion.raw_content},
                        {
                            "role": "user",
                            "content": (
                                "Your translation was structurally valid but failed "
                                f"the lossless translation contract: {error}. Return "
                                "the complete corrected JSON object only."
                            ),
                        },
                    ]
                )
        if output is None:
            raise last_error or TranscriptTranslationError(
                "translation produced no valid output"
            )

        translated_result = source.model_copy(
            deep=True,
            update={
                "run": source.run.model_copy(update={"target_language": "English"}),
                "conversation": output.conversation,
                "final_response": output.final_response,
            },
        )
        destination_dir = output_dir if output_dir is not None else source_path.parent
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = destination_dir / f"{source_path.stem}_english.json"
        if destination.exists() and not replace_existing:
            raise TranscriptTranslationError(
                f"English companion already exists at {destination}"
            )
        temporary = destination.with_name(f".{destination.name}.tmp")
        temporary.write_text(
            translated_result.model_dump_json(indent=2, exclude_none=True),
            encoding="utf-8",
        )
        superseded_path = None
        if destination.exists():
            number = 1
            while True:
                candidate = destination.with_name(
                    f"{destination.stem}_superseded_{number}{destination.suffix}"
                )
                if not candidate.exists():
                    superseded_path = candidate
                    break
                number += 1
            destination.replace(superseded_path)
        temporary.replace(destination)

        prompt_tokens = sum(item.usage.prompt_tokens for item in metadata_items)
        completion_tokens = sum(item.usage.completion_tokens for item in metadata_items)
        total_tokens = sum(item.usage.total_tokens for item in metadata_items)
        estimated_cost = 0.0
        for item in metadata_items:
            if item.usage.cost is not None:
                estimated_cost += item.usage.cost
                continue
            if self._settings.input_price_per_million is not None:
                estimated_cost += (
                    item.usage.prompt_tokens
                    * self._settings.input_price_per_million
                    / 1_000_000
                )
            if self._settings.output_price_per_million is not None:
                estimated_cost += (
                    item.usage.completion_tokens
                    * self._settings.output_price_per_million
                    / 1_000_000
                )
        return SavedTranscriptTranslation(
            result=translated_result,
            path=destination,
            calls=len(metadata_items),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_cost=round(estimated_cost, 8),
            superseded_path=superseded_path,
        )
