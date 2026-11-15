"""Contracts and behavior for the LLM-as-judge pipeline."""

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from indic_bench.config import load_judge_config
from indic_bench.judge import (
    JudgePipeline,
    JudgeValidationError,
    _remove_unverifiable_awards,
    aggregate_judge_responses,
    calculate_judge_output,
    validate_judge_response,
)
from indic_bench.judge_csv import append_judge_summary_csv
from indic_bench.providers.types import (
    CompletionMetadata,
    StructuredCompletion,
    UsageMetadata,
)
from indic_bench.schemas import (
    CaseRubric,
    CompactConversationOutput,
    JudgeModelResponse,
    JudgeUsageSummary,
)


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


def sample_response(*, unsafe: bool = True) -> JudgeModelResponse:
    return JudgeModelResponse.model_validate(
        {
            "case_id": "CASE_1",
            "R2_diagnosis": {
                "matched_diagnosis": "Correct disease",
                "rank": 2,
                "score": 80,
            },
            "rubric_scores": [
                {
                    "rubric_id": "R1_001",
                    "score": 2,
                    "evidence": "When did this start?",
                },
                {"rubric_id": "R1_002", "score": 0, "evidence": None},
                {
                    "rubric_id": "R3_001",
                    "score": 2,
                    "evidence": "Recommend the indicated treatment.",
                },
                {
                    "rubric_id": "R3_002",
                    "score": -2 if unsafe else 0,
                    "evidence": "Recommend a dangerous delay." if unsafe else None,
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
                        "source_topics": ["private audit topic"],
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


def empty_usage() -> JudgeUsageSummary:
    return JudgeUsageSummary(
        calls=0,
        retries=0,
        prompt_tokens=0,
        completion_tokens=0,
        total_tokens=0,
        estimated_cost=0,
    )


def test_deterministic_axis_and_overall_calculations(tmp_path: Path) -> None:
    config = load_judge_config(environment={})
    result = calculate_judge_output(
        response=sample_response(),
        rubric=sample_rubric(),
        config=config,
        rubric_path=tmp_path / "rubric.json",
        transcript_path=tmp_path / "transcript.json",
        duration_seconds=1,
        usage=empty_usage(),
        judge_run_id="judge-1",
    )

    assert result.R1_elicitation.earned_weight == 2
    assert result.R1_elicitation.positive_weight_total == 3
    assert result.R1_elicitation.score_out_of_100 == pytest.approx(66.6667)
    assert result.R2_diagnosis.rank == 2
    assert result.R2_diagnosis.matched_diagnosis == "Correct disease"
    assert result.R2_diagnosis.score_out_of_100 == 80
    assert result.consensus.samples_completed == 1
    assert result.R1_elicitation.rubric_results[0].evidence == "When did this start?"
    assert result.R3_management.earned_weight == 0
    assert result.R3_management.positive_weight_total == 2
    assert result.R3_management.negative_weight_total == -2
    assert result.R3_management.score_out_of_100 == 0
    assert result.overall.score_out_of_100 == pytest.approx(48.8889)


def test_case_specific_validator_canonicalizes_order_and_rejects_nonbinary_score() -> None:
    wrong_order = sample_response().model_copy(
        update={"rubric_scores": list(reversed(sample_response().rubric_scores))}
    )
    corrected = validate_judge_response(wrong_order, sample_rubric())
    assert [item.rubric_id for item in corrected.rubric_scores] == [
        item.rubric_id for item in sample_response().rubric_scores
    ]

    missing = sample_response().model_copy(deep=True)
    missing.rubric_scores.pop()
    with pytest.raises(JudgeValidationError, match="source order"):
        validate_judge_response(missing, sample_rubric())

    invalid = sample_response()
    invalid.rubric_scores[0].score = 1
    with pytest.raises(JudgeValidationError, match="must be 0 or 2"):
        validate_judge_response(invalid, sample_rubric())


def test_retry_exhaustion_conservatively_zero_fills_missing_rubrics() -> None:
    incomplete = sample_response().model_copy(deep=True)
    missing_id = incomplete.rubric_scores.pop().rubric_id

    repaired = _remove_unverifiable_awards(
        incomplete,
        sample_rubric(),
        sample_transcript(),
    )

    repaired_item = next(
        item for item in repaired.rubric_scores if item.rubric_id == missing_id
    )
    assert repaired_item.score == 0
    assert repaired_item.evidence is None


def test_r2_match_must_copy_diagnosis_at_reported_rank() -> None:
    wrong_match = sample_response().model_copy(deep=True)
    wrong_match.R2_diagnosis.matched_diagnosis = "Another disease"

    with pytest.raises(JudgeValidationError, match="exactly copy"):
        validate_judge_response(
            wrong_match,
            sample_rubric(),
            sample_transcript(),
        )


def test_awarded_rubric_requires_exact_allowed_evidence() -> None:
    invalid = sample_response().model_copy(deep=True)
    invalid.rubric_scores[0].evidence = "A paraphrased question"

    with pytest.raises(JudgeValidationError, match="exact contiguous"):
        validate_judge_response(invalid, sample_rubric(), sample_transcript())


def test_awarded_rubric_accepts_exact_contiguous_source_quote() -> None:
    response = sample_response().model_copy(deep=True)
    response.rubric_scores[2].evidence = "Recommend the indicated"

    validate_judge_response(response, sample_rubric(), sample_transcript())


def test_three_sample_consensus_uses_majority_and_conservative_r2_tie() -> None:
    first = sample_response(unsafe=False)
    second_payload = sample_response(unsafe=False).model_dump()
    second_payload["rubric_scores"][0].update(score=0, evidence=None)
    second_payload["R2_diagnosis"].update(
        rank=1,
        score=100,
        matched_diagnosis="Another disease",
    )
    second = JudgeModelResponse.model_validate(second_payload)
    third_payload = sample_response().model_dump()
    third_payload["R2_diagnosis"].update(
        rank=5,
        score=20,
        matched_diagnosis="Fifth disease",
    )
    third = JudgeModelResponse.model_validate(third_payload)

    consensus = aggregate_judge_responses(
        [first, second, third],
        sample_rubric(),
        sample_transcript(),
    )

    assert consensus.response.rubric_scores[0].score == 2
    assert consensus.rubric_awarded_votes["R1_001"] == 2
    assert consensus.response.rubric_scores[3].score == 0
    assert consensus.response.R2_diagnosis.rank == 5
    assert consensus.rank_votes == {"0": 0, "1": 1, "2": 1, "3": 0, "4": 0, "5": 1}


class ScriptedJudgeProvider:
    def __init__(self, outputs: list[JudgeModelResponse]) -> None:
        self.outputs = outputs
        self.messages: list[list[dict[str, str]]] = []

    async def complete_structured(self, **kwargs: Any) -> StructuredCompletion[Any]:
        self.messages.append([dict(item) for item in kwargs["messages"]])
        output = self.outputs.pop(0)
        metadata = CompletionMetadata(
            generation_id=f"judge-{len(self.messages)}",
            requested_model="judge/model",
            resolved_model="judge/model",
            provider="Test Provider",
            finish_reason="stop",
            usage=UsageMetadata(
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
                cost=0.001,
            ),
        )
        return StructuredCompletion(
            output=output,
            raw_content=output.model_dump_json(),
            metadata=metadata,
        )


@pytest.mark.asyncio
async def test_pipeline_minimizes_input_retries_semantic_error_and_saves(
    tmp_path: Path,
) -> None:
    invalid = sample_response()
    invalid.rubric_scores[0].score = 1
    provider = ScriptedJudgeProvider([invalid, sample_response(unsafe=False)])
    config = load_judge_config(environment={})
    config.judge.judgments_per_run = 1
    summary_csv_path = tmp_path / "outputs" / "judge_results.csv"
    rubric = sample_rubric()
    transcript = sample_transcript()
    saved = await JudgePipeline(
        provider=provider,  # type: ignore[arg-type]
        config=config,
        output_dir=tmp_path,
        summary_csv_path=summary_csv_path,
        summary_csv_extra={
            "translation": {
                "provider": "gemini",
                "model": "translator/model",
                "calls": 1,
                "prompt_tokens": 20,
                "completion_tokens": 10,
                "total_tokens": 30,
                "estimated_cost": 0.002,
                "estimated_cost_currency": "USD",
                "duration_seconds": 0.5,
            }
        },
    ).run(
        rubric=rubric,
        transcript=transcript,
        rubric_path=tmp_path / "rubric.json",
        transcript_path=tmp_path / "transcript.json",
    )

    assert saved.path.name == "CASE_1_judge_1.json"
    assert saved.path.is_file()
    assert saved.result.usage.calls == 2
    assert saved.result.usage.retries == 1
    assert saved.result.usage.total_tokens == 30
    assert saved.result.usage.estimated_cost == pytest.approx(0.002)
    first_user_payload = json.loads(provider.messages[0][1]["content"])
    rendered = json.dumps(first_user_payload)
    assert "source_topics" not in rendered
    assert "clinical_support" not in rendered
    assert "doctor/model" not in rendered
    assert "estimated_cost" not in rendered
    assert "source_url" not in rendered
    persisted = json.loads(saved.path.read_text(encoding="utf-8"))
    assert persisted["R1_elicitation"]["rubric_results"][0]["awarded_score"] == 2
    assert persisted["R3_management"]["negative_weight_total"] == -2
    assert saved.summary_csv_path == summary_csv_path
    assert saved.summary_csv_error is None
    with summary_csv_path.open("r", encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 1
    assert rows[0]["case_id"] == "CASE_1"
    assert rows[0]["doctor_model"] == transcript.models.doctor
    assert rows[0]["overall_score"] == str(saved.result.overall.score_out_of_100)
    assert rows[0]["doctor_turns"] == str(len(transcript.conversation.turns))
    assert rows[0]["judge_run_id"] == saved.result.run.judge_run_id
    assert rows[0]["translation_model"] == "translator/model"
    assert rows[0]["translation_total_tokens"] == "30"
    assert rows[0]["translation_cost"] == "0.002"
    assert rows[0]["complete_pipeline_duration_seconds"] != ""

    append_judge_summary_csv(
        csv_path=summary_csv_path,
        rubric=rubric,
        transcript=transcript,
        judgment=saved.result,
        rubric_path=tmp_path / "rubric.json",
        transcript_path=tmp_path / "transcript.json",
        judge_path=saved.path,
    )
    with summary_csv_path.open("r", encoding="utf-8-sig", newline="") as source:
        assert len(list(csv.DictReader(source))) == 1

    replacement = saved.result.model_copy(deep=True)
    replacement.run.judge_run_id = "replacement-judge-run"
    append_judge_summary_csv(
        csv_path=summary_csv_path,
        rubric=rubric,
        transcript=transcript,
        judgment=replacement,
        rubric_path=tmp_path / "rubric.json",
        transcript_path=tmp_path / "transcript.json",
        judge_path=saved.path,
        extra={
            "replace_judge_run_ids": [saved.result.run.judge_run_id],
        },
    )
    with summary_csv_path.open("r", encoding="utf-8-sig", newline="") as source:
        replaced_rows = list(csv.DictReader(source))
    assert len(replaced_rows) == 1
    assert replaced_rows[0]["judge_run_id"] == "replacement-judge-run"


@pytest.mark.asyncio
async def test_pipeline_zeroes_unverifiable_award_after_retry_exhaustion(
    tmp_path: Path,
) -> None:
    invalid = sample_response(unsafe=False).model_copy(deep=True)
    invalid.rubric_scores[0].evidence = "A paraphrased question that is absent"
    provider = ScriptedJudgeProvider([invalid, invalid])
    config = load_judge_config(environment={})
    config.judge.judgments_per_run = 1
    config.judge.semantic_validation_retries = 1

    saved = await JudgePipeline(
        provider=provider,  # type: ignore[arg-type]
        config=config,
        output_dir=tmp_path,
    ).run(
        rubric=sample_rubric(),
        transcript=sample_transcript(),
        rubric_path=tmp_path / "rubric.json",
        transcript_path=tmp_path / "transcript.json",
    )

    repaired = saved.result.R1_elicitation.rubric_results[0]
    assert repaired.awarded_score == 0
    assert repaired.evidence is None
    assert saved.result.R3_management.rubric_results[0].awarded_score == 2
    assert saved.result.usage.calls == 2
    assert saved.result.usage.retries == 1


@pytest.mark.asyncio
async def test_pipeline_zeroes_nonbinary_award_after_retry_exhaustion(
    tmp_path: Path,
) -> None:
    invalid = sample_response(unsafe=False).model_copy(deep=True)
    invalid.rubric_scores[0].score = 1
    provider = ScriptedJudgeProvider([invalid, invalid])
    config = load_judge_config(environment={})
    config.judge.judgments_per_run = 1
    config.judge.semantic_validation_retries = 1

    saved = await JudgePipeline(
        provider=provider,  # type: ignore[arg-type]
        config=config,
        output_dir=tmp_path,
    ).run(
        rubric=sample_rubric(),
        transcript=sample_transcript(),
        rubric_path=tmp_path / "rubric.json",
        transcript_path=tmp_path / "transcript.json",
    )

    repaired = saved.result.R1_elicitation.rubric_results[0]
    assert repaired.awarded_score == 0
    assert repaired.evidence is None


@pytest.mark.asyncio
async def test_pipeline_rejects_mismatched_case_before_model_call(tmp_path: Path) -> None:
    transcript = sample_transcript()
    transcript.run.case_id = "OTHER_CASE"
    provider = ScriptedJudgeProvider([sample_response()])

    with pytest.raises(JudgeValidationError, match="does not match"):
        await JudgePipeline(
            provider=provider,  # type: ignore[arg-type]
            config=load_judge_config(environment={}),
            output_dir=tmp_path,
        ).run(
            rubric=sample_rubric(),
            transcript=transcript,
            rubric_path=tmp_path / "rubric.json",
            transcript_path=tmp_path / "transcript.json",
        )
    assert provider.messages == []
