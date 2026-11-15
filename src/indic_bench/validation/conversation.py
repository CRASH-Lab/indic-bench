"""Cross-turn protocol, case-specific, and saved-artifact validation."""

import unicodedata

from indic_bench.schemas import (
    CompactConversationOutput,
    PatientCase,
    PatientResponse,
)


def validate_patient_response_sources(
    response: PatientResponse,
    patient_case: PatientCase,
) -> None:
    """Reject audit source labels that do not exist in the private patient case."""

    allowed_sources = {
        "patient_identity",
        "initial_message",
        *(item.topic for item in patient_case.reveal_if_asked),
    }
    unknown_sources = set(response.source_topics) - allowed_sources
    if unknown_sources:
        unknown = ", ".join(sorted(unknown_sources))
        raise ValueError(f"source_topics contains unknown patient-case topics: {unknown}")


def compact_transcript_quality_issues(
    transcript: CompactConversationOutput,
) -> list[str]:
    """Return deterministic defects that make a transcript unsafe to reuse."""

    issues: list[str] = []
    turns = transcript.conversation.turns
    normalized_questions = [turn.doctor.strip().casefold() for turn in turns]
    if len(normalized_questions) != len(set(normalized_questions)):
        issues.append("doctor questions contain an exact repetition")

    visible_text = [
        transcript.conversation.initial_message,
        *(text for turn in turns for text in (turn.doctor, turn.patient)),
    ]
    if transcript.final_response is not None:
        visible_text.extend(transcript.final_response.diagnosis_top_5.values())
        visible_text.append(transcript.final_response.clinical_support)
        visible_text.extend(transcript.final_response.management)
    controls = sorted(
        {
            f"U+{ord(character):04X}"
            for text in visible_text
            for character in text
            if unicodedata.category(character) == "Cc"
            and character not in {"\t", "\n", "\r"}
        }
    )
    if controls:
        issues.append(
            "visible text contains unreadable control characters: "
            + ", ".join(controls)
        )
    return issues
