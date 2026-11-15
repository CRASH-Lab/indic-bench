"""Multi-sample majority voting for Jev, without transcript evidence checks."""

from __future__ import annotations

import pytest

from indic_bench.judge import JudgeValidationError
from indic_bench.schemas import CaseRubric, JudgeModelResponse

from decision_models_pipeline.consensus import aggregate_jev_samples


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
                        }
                    ],
                },
                {"axis_id": "R2", "title": "Diagnosis", "diagnoses": ["Correct disease"]},
                {
                    "axis_id": "R3",
                    "title": "Management",
                    "rubrics": [
                        {
                            "rubric_id": "R3_001",
                            "text": "Recommends treatment.",
                            "axis_code": "R3_MANAGEMENT",
                            "weight": 2,
                            "order": 1,
                        }
                    ],
                },
            ],
        }
    )


def response(
    *, r1_awarded: bool, r3_awarded: bool, rank: int, matched: str | None
) -> JudgeModelResponse:
    return JudgeModelResponse.model_validate(
        {
            "case_id": "CASE_1",
            "R2_diagnosis": {
                "matched_diagnosis": matched,
                "rank": rank,
                "score": 0 if rank == 0 else (6 - rank) * 20,
            },
            "rubric_scores": [
                {
                    "rubric_id": "R1_001",
                    "score": 2 if r1_awarded else 0,
                    "evidence": "jev noul=0.9000 >= threshold 0.50" if r1_awarded else None,
                },
                {
                    "rubric_id": "R3_001",
                    "score": 2 if r3_awarded else 0,
                    "evidence": "jev noul=0.9000 >= threshold 0.50" if r3_awarded else None,
                },
            ],
        }
    )


def test_strict_majority_awards_only_when_most_samples_agree() -> None:
    rubric = sample_rubric()
    samples = [
        response(r1_awarded=True, r3_awarded=False, rank=2, matched="Correct disease"),
        response(r1_awarded=True, r3_awarded=False, rank=2, matched="Correct disease"),
        response(r1_awarded=False, r3_awarded=True, rank=2, matched="Correct disease"),
    ]
    decision = aggregate_jev_samples(samples, rubric)
    scores = {item.rubric_id: item.score for item in decision.response.rubric_scores}
    assert scores == {"R1_001": 2, "R3_001": 0}
    assert decision.sample_count == 3
    assert decision.majority_threshold == 2
    assert decision.rubric_awarded_votes == {"R1_001": 2, "R3_001": 1}


def test_r2_tie_break_prefers_lowest_score_rank() -> None:
    rubric = sample_rubric()
    samples = [
        response(r1_awarded=True, r3_awarded=True, rank=1, matched="Another disease"),
        response(r1_awarded=True, r3_awarded=True, rank=4, matched="Fourth disease"),
    ]
    decision = aggregate_jev_samples(samples, rubric)
    # rank 1 (score 100) and rank 4 (score 40) are tied 1-1; lowest_score
    # tie-break picks rank 4.
    assert decision.response.R2_diagnosis.rank == 4
    assert decision.response.R2_diagnosis.matched_diagnosis == "Fourth disease"
    assert decision.rank_votes == {"0": 0, "1": 1, "2": 0, "3": 0, "4": 1, "5": 0}


def test_empty_samples_raise_validation_error() -> None:
    with pytest.raises(JudgeValidationError, match="at least one Jev sample"):
        aggregate_jev_samples([], sample_rubric())


def test_a_sample_with_wrong_case_id_raises_validation_error() -> None:
    rubric = sample_rubric()
    bad = response(r1_awarded=True, r3_awarded=True, rank=1, matched="Another disease")
    bad = bad.model_copy(update={"case_id": "WRONG"})
    with pytest.raises(JudgeValidationError, match="does not match"):
        aggregate_jev_samples([bad], rubric)
