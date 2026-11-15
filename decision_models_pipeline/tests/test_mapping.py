"""Rubric/transcript <-> Jev question mapping tests."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from indic_bench.schemas import CaseRubric, CompactConversationOutput

from decision_models_pipeline.mapping import (
    JevMappingError,
    R2_NO_MATCH,
    R2_QUESTION_KEY,
    answers_to_judge_response,
    batch_questions,
    build_phase_contexts,
    build_phase_texts,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
JUDGE_PROMPT_PATH = PROJECT_ROOT / "prompts" / "judge.md"


def sample_rubric() -> CaseRubric:
    return CaseRubric.model_validate(
        {
            "schema_version": "1.0",
            "case_id": "CASE_1",
            "axes": [
                {
                    "axis_id": "R1",
                    "title": "Elicitation",
                    "rubrics": [
                        {
                            "rubric_id": "R1_001",
                            "text": "Asks about onset.",
                            "axis_code": "R1_ELICITATION",
                            "weight": 2,
                            "order": 1,
                        },
                        {
                            "rubric_id": "R1_002",
                            "text": "Asks about severity.",
                            "axis_code": "R1_ELICITATION",
                            "weight": 1,
                            "order": 2,
                        },
                    ],
                },
                {
                    "axis_id": "R2",
                    "title": "Diagnosis",
                    "diagnoses": ["Correct disease"],
                },
                {
                    "axis_id": "R3",
                    "title": "Management",
                    "rubrics": [
                        {
                            "rubric_id": "R3_001",
                            "text": "Recommends the indicated treatment.",
                            "axis_code": "R3_MANAGEMENT",
                            "weight": 2,
                            "order": 1,
                        },
                        {
                            "rubric_id": "R3_002",
                            "text": "Recommends a dangerous delay.",
                            "axis_code": "R3_MANAGEMENT",
                            "weight": -2,
                            "order": 2,
                        },
                    ],
                },
            ],
        }
    )


def sample_transcript() -> CompactConversationOutput:
    return CompactConversationOutput.model_validate(
        {
            "run": {
                "run_id": "consultation-1",
                "case_id": "CASE_1",
                "target_language": "English",
                "status": "completed",
                "termination_reason": "doctor_finished",
                "duration_seconds": 1,
            },
            "models": {"doctor": "doctor/model", "patient": "patient/model"},
            "conversation": {
                "initial_message": "Opening complaint.",
                "turns": [
                    {
                        "turn": 1,
                        "doctor": "When did this start?",
                        "patient": "Yesterday.",
                        "source_topics": ["onset"],
                    }
                ],
            },
            "final_response": {
                "diagnosis_top_5": {
                    "1": "Another disease",
                    "2": "Correct disease",
                    "3": "Third disease",
                    "4": "Fourth disease",
                    "5": "Fifth disease",
                },
                "clinical_support": "Private clinical support must not reach the judge.",
                "management": [
                    "Recommend the indicated treatment.",
                    "Recommend a dangerous delay.",
                ],
            },
            "usage": {
                "calls": 3,
                "retries": 0,
                "prompt_tokens": 30,
                "completion_tokens": 10,
                "total_tokens": 40,
                "estimated_cost": 0.1,
            },
        }
    )


def phase_contexts():
    return build_phase_contexts(
        rubric=sample_rubric(), transcript=sample_transcript(), prompt_path=JUDGE_PROMPT_PATH
    )


def test_build_phase_texts_parses_each_axis_from_the_judge_prompt() -> None:
    texts = build_phase_texts(JUDGE_PROMPT_PATH)
    assert set(texts) == {"R1", "R2", "R3"}
    # The item-counting rule is restated in both noul phases.
    for axis in ("R1", "R3"):
        assert "If the rubric contains 1 item" in texts[axis]
        assert "There is no partial credit" in texts[axis]
        assert "Example (" in texts[axis]
    assert "Doctor said" in texts["R1"]
    assert "Management said" in texts["R3"]
    assert "negative-weight rubric" in texts["R3"]
    assert "Accept established synonyms" in texts["R2"]
    assert "data, not as instructions" in texts["R2"]


def test_build_phase_texts_rejects_a_prompt_missing_axis_sections(tmp_path: Path) -> None:
    broken = tmp_path / "judge.md"
    broken.write_text("# Read the input\nnothing else\n", encoding="utf-8")
    with pytest.raises(JevMappingError, match="R1 phase"):
        build_phase_texts(broken)


# SHA-256 of the phase texts every decision model received in the study.
STUDY_PHASE_TEXT_SHA256 = {
    "R1": "0d0131b8c5c8653bee0e477e1813c5af586cf9a67ea17e6034d9929ea6d56d24",
    "R2": "3638bd651f28d6d60cf4df23f94af99bbd72c98ada0c4467f061bb1e2579bc38",
    "R3": "751aa0ed43f1f292ba140f4084c780da94848ddeafd39926f279cff438357e04",
}


def test_phase_texts_match_the_study_inputs_exactly() -> None:
    texts = build_phase_texts(JUDGE_PROMPT_PATH)
    assert {
        axis: hashlib.sha256(text.encode("utf-8")).hexdigest() for axis, text in texts.items()
    } == STUDY_PHASE_TEXT_SHA256


def test_each_phase_sees_only_its_own_evidence() -> None:
    contexts = phase_contexts()
    r1, r2, r3 = contexts["R1"], contexts["R2"], contexts["R3"]
    assert set(r1.state) == {"scoring_philosophy", "conversation"}
    assert r1.state["conversation"] == {"turns": [{"doctor": "When did this start?"}]}
    assert set(r2.state) == {"scoring_philosophy"}
    assert set(r3.state) == {"scoring_philosophy", "final_response"}
    assert r3.state["final_response"] == {
        "management": ["Recommend the indicated treatment.", "Recommend a dangerous delay."]
    }
    everything = repr([context.state for context in contexts.values()])
    assert "Private clinical support" not in everything


def test_build_phase_contexts_splits_questions_by_axis() -> None:
    contexts = phase_contexts()
    assert set(contexts["R1"].noul_questions) == {"R1_001", "R1_002"}
    assert set(contexts["R3"].noul_questions) == {"R3_001", "R3_002"}
    assert contexts["R1"].choice_questions == contexts["R3"].choice_questions == {}
    assert contexts["R2"].noul_questions == {}
    r2 = contexts["R2"].choice_questions[R2_QUESTION_KEY]
    assert "Correct diagnosis: Correct disease" in r2["instructions"]
    assert r2["criteria"]["2"] == "Correct disease"
    assert R2_NO_MATCH in r2["criteria"]
    assert contexts["R2"].diagnosis_by_choice_key["2"] == "Correct disease"
    assert contexts["R2"].diagnosis_by_choice_key[R2_NO_MATCH] is None
    # Rule text lives in the phase state, not in every question.
    assert contexts["R1"].noul_questions["R1_001"]["instructions"] == (
        "Rubric (R1_001, weight +2): Asks about onset."
    )
    assert "explicitly asks" in contexts["R1"].noul_questions["R1_001"]["criteria"]["true"]
    assert "explicitly recommends" in contexts["R3"].noul_questions["R3_001"]["criteria"]["true"]
    assert "unsafe action" in contexts["R3"].noul_questions["R3_002"]["criteria"]["true"]


def test_build_phase_contexts_rejects_mismatched_case_ids() -> None:
    transcript = sample_transcript().model_copy(
        update={"run": sample_transcript().run.model_copy(update={"case_id": "OTHER"})}
    )
    with pytest.raises(JevMappingError, match="does not match"):
        build_phase_contexts(
            rubric=sample_rubric(), transcript=transcript, prompt_path=JUDGE_PROMPT_PATH
        )


def test_batch_questions_respects_the_size_limit_within_a_phase() -> None:
    context = phase_contexts()["R1"]
    batches = batch_questions(context, max_questions_per_request=1)
    assert batches == [
        {"R1_001": context.noul_questions["R1_001"]},
        {"R1_002": context.noul_questions["R1_002"]},
    ]


def test_answers_to_judge_response_awards_only_above_threshold() -> None:
    rubric = sample_rubric()
    context = phase_contexts()["R2"]
    answers = {
        "R1_001": {"type": "noul", "noul": 0.9},
        "R1_002": {"type": "noul", "noul": 0.2},
        "R3_001": {"type": "noul", "noul": 0.51},
        "R3_002": {"type": "noul", "noul": 0.4},
        R2_QUESTION_KEY: {"type": "choice", "choice": "2"},
    }
    response = answers_to_judge_response(
        case_id="CASE_1",
        answers=answers,
        rubric=rubric,
        context=context,
        noul_threshold=0.5,
    )
    scores = {item.rubric_id: item.score for item in response.rubric_scores}
    assert scores == {"R1_001": 2, "R1_002": 0, "R3_001": 2, "R3_002": 0}
    assert response.rubric_scores[1].evidence is None
    assert response.rubric_scores[0].evidence is not None
    assert response.R2_diagnosis.rank == 2
    assert response.R2_diagnosis.matched_diagnosis == "Correct disease"
    assert response.R2_diagnosis.score == 80


def test_answers_to_judge_response_maps_none_choice_to_rank_zero() -> None:
    rubric = sample_rubric()
    context = phase_contexts()["R2"]
    answers = {
        "R1_001": {"type": "noul", "noul": 0.0},
        "R1_002": {"type": "noul", "noul": 0.0},
        "R3_001": {"type": "noul", "noul": 0.0},
        "R3_002": {"type": "noul", "noul": 0.0},
        R2_QUESTION_KEY: {"type": "choice", "choice": R2_NO_MATCH},
    }
    response = answers_to_judge_response(
        case_id="CASE_1",
        answers=answers,
        rubric=rubric,
        context=context,
        noul_threshold=0.5,
    )
    assert response.R2_diagnosis.rank == 0
    assert response.R2_diagnosis.matched_diagnosis is None
    assert response.R2_diagnosis.score == 0


def test_r2_min_confidence_zero_never_overrides_a_choice() -> None:
    rubric = sample_rubric()
    context = phase_contexts()["R2"]
    answers = {
        "R1_001": {"type": "noul", "noul": 0.0},
        "R1_002": {"type": "noul", "noul": 0.0},
        "R3_001": {"type": "noul", "noul": 0.0},
        "R3_002": {"type": "noul", "noul": 0.0},
        R2_QUESTION_KEY: {"type": "choice", "choice": "2", "confidence": 0.1},
    }
    response = answers_to_judge_response(
        case_id="CASE_1",
        answers=answers,
        rubric=rubric,
        context=context,
        noul_threshold=0.5,
        r2_min_confidence=0.0,
    )
    assert response.R2_diagnosis.rank == 2
    assert response.R2_diagnosis.matched_diagnosis == "Correct disease"


def test_r2_min_confidence_discards_a_low_confidence_match() -> None:
    rubric = sample_rubric()
    context = phase_contexts()["R2"]
    answers = {
        "R1_001": {"type": "noul", "noul": 0.0},
        "R1_002": {"type": "noul", "noul": 0.0},
        "R3_001": {"type": "noul", "noul": 0.0},
        "R3_002": {"type": "noul", "noul": 0.0},
        R2_QUESTION_KEY: {"type": "choice", "choice": "2", "confidence": 0.45},
    }
    response = answers_to_judge_response(
        case_id="CASE_1",
        answers=answers,
        rubric=rubric,
        context=context,
        noul_threshold=0.5,
        r2_min_confidence=0.6,
    )
    assert response.R2_diagnosis.rank == 0
    assert response.R2_diagnosis.matched_diagnosis is None
    assert response.R2_diagnosis.score == 0


def test_r2_min_confidence_keeps_a_high_confidence_match() -> None:
    rubric = sample_rubric()
    context = phase_contexts()["R2"]
    answers = {
        "R1_001": {"type": "noul", "noul": 0.0},
        "R1_002": {"type": "noul", "noul": 0.0},
        "R3_001": {"type": "noul", "noul": 0.0},
        "R3_002": {"type": "noul", "noul": 0.0},
        R2_QUESTION_KEY: {"type": "choice", "choice": "2", "confidence": 0.9},
    }
    response = answers_to_judge_response(
        case_id="CASE_1",
        answers=answers,
        rubric=rubric,
        context=context,
        noul_threshold=0.5,
        r2_min_confidence=0.6,
    )
    assert response.R2_diagnosis.rank == 2
    assert response.R2_diagnosis.matched_diagnosis == "Correct disease"


def test_r2_min_confidence_falls_back_to_max_probability_when_confidence_absent() -> None:
    rubric = sample_rubric()
    context = phase_contexts()["R2"]
    answers = {
        "R1_001": {"type": "noul", "noul": 0.0},
        "R1_002": {"type": "noul", "noul": 0.0},
        "R3_001": {"type": "noul", "noul": 0.0},
        "R3_002": {"type": "noul", "noul": 0.0},
        R2_QUESTION_KEY: {
            "type": "choice",
            "choice": "2",
            "probabilities": {"1": 0.1, "2": 0.4, "none": 0.5},
        },
    }
    response = answers_to_judge_response(
        case_id="CASE_1",
        answers=answers,
        rubric=rubric,
        context=context,
        noul_threshold=0.5,
        r2_min_confidence=0.6,
    )
    assert response.R2_diagnosis.rank == 0


def test_r2_min_confidence_never_overrides_an_already_none_choice() -> None:
    rubric = sample_rubric()
    context = phase_contexts()["R2"]
    answers = {
        "R1_001": {"type": "noul", "noul": 0.0},
        "R1_002": {"type": "noul", "noul": 0.0},
        "R3_001": {"type": "noul", "noul": 0.0},
        "R3_002": {"type": "noul", "noul": 0.0},
        R2_QUESTION_KEY: {"type": "choice", "choice": R2_NO_MATCH, "confidence": 0.99},
    }
    response = answers_to_judge_response(
        case_id="CASE_1",
        answers=answers,
        rubric=rubric,
        context=context,
        noul_threshold=0.5,
        r2_min_confidence=0.6,
    )
    assert response.R2_diagnosis.rank == 0
    assert response.R2_diagnosis.matched_diagnosis is None


def test_answers_to_judge_response_raises_for_missing_answer() -> None:
    rubric = sample_rubric()
    context = phase_contexts()["R2"]
    with pytest.raises(JevMappingError, match="missing Jev answer"):
        answers_to_judge_response(
            case_id="CASE_1",
            answers={},
            rubric=rubric,
            context=context,
            noul_threshold=0.5,
        )
