"""LLM-as-judge execution, deterministic scoring, and persistence."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping
from uuid import uuid4

from indic_bench.agents.base import ChatMessage, StructuredCompletionProvider
from indic_bench.judge_csv import append_judge_summary_csv
from indic_bench.schemas import (
    CaseRubric,
    CompactConversationOutput,
    JudgeApplicationConfig,
    JudgeAxisResult,
    JudgeConsensusSummary,
    JudgeDiagnosisResult,
    JudgeModelResponse,
    JudgeModelSummary,
    JudgeOutput,
    JudgeOverallResult,
    JudgeRubricScore,
    JudgeRubricResult,
    JudgeRunSummary,
    JudgeUsageSummary,
    RubricAxis,
)


class JudgeValidationError(ValueError):
    """A transcript, rubric, or model score violated the judge contract."""


@dataclass(frozen=True)
class SavedJudgment:
    """Validated judge output and its persisted path."""

    result: JudgeOutput
    path: Path
    summary_csv_path: Path | None = None
    summary_csv_error: str | None = None


@dataclass(frozen=True)
class ConsensusDecision:
    """Deterministic aggregation of multiple validated judge responses."""

    response: JudgeModelResponse
    rubric_awarded_votes: dict[str, int]
    rank_votes: dict[str, int]
    sample_count: int
    majority_threshold: int


def _axis(rubric: CaseRubric, axis_id: str) -> RubricAxis:
    return next(axis for axis in rubric.axes if axis.axis_id == axis_id)


def _rubric_payload(rubric: CaseRubric) -> dict[str, Any]:
    """Remove provenance fields that the examiner is instructed to ignore."""

    axes: list[dict[str, Any]] = []
    for axis in rubric.axes:
        payload: dict[str, Any] = {"axis_id": axis.axis_id, "title": axis.title}
        if axis.axis_id == "R2":
            payload["diagnoses"] = axis.diagnoses
        else:
            payload["rubrics"] = [
                {
                    "rubric_id": item.rubric_id,
                    "text": item.text,
                    "weight": item.weight,
                }
                for item in axis.rubrics
            ]
        axes.append(payload)
    return {
        "schema_version": rubric.schema_version,
        "case_id": rubric.case_id,
        "axes": axes,
    }


def _transcript_payload(transcript: CompactConversationOutput) -> dict[str, Any]:
    """Expose only fields authorized by the examiner prompt."""

    final = transcript.final_response
    if transcript.run.status != "completed" or final is None:
        raise JudgeValidationError("only completed consultations can be judged")
    return {
        "conversation": {
            "turns": [
                {"doctor": turn.doctor} for turn in transcript.conversation.turns
            ],
        },
        "final_response": {
            "diagnosis_top_5": final.diagnosis_top_5,
            "management": final.management,
        },
    }


def validate_judge_response(
    response: JudgeModelResponse,
    rubric: CaseRubric,
    transcript: CompactConversationOutput | None = None,
) -> JudgeModelResponse:
    """Enforce case-specific IDs, order, and binary weight values."""

    if response.case_id != rubric.case_id:
        raise JudgeValidationError(
            f"judge case_id {response.case_id!r} does not match {rubric.case_id!r}"
        )
    if transcript is not None:
        if transcript.final_response is None:
            raise JudgeValidationError("completed transcript is missing final_response")
        rank = response.R2_diagnosis.rank
        matched = response.R2_diagnosis.matched_diagnosis
        if rank > 0:
            expected_match = transcript.final_response.diagnosis_top_5[str(rank)]
            if matched != expected_match:
                raise JudgeValidationError(
                    "R2 matched_diagnosis must exactly copy diagnosis_top_5 at "
                    f"reported rank {rank}"
                )
    expected = [
        item
        for axis in rubric.axes
        if axis.axis_id in {"R1", "R3"}
        for item in axis.rubrics
    ]
    actual_ids = [item.rubric_id for item in response.rubric_scores]
    expected_ids = [item.rubric_id for item in expected]
    if actual_ids != expected_ids:
        if len(actual_ids) == len(set(actual_ids)) and set(actual_ids) == set(
            expected_ids
        ):
            scores_by_id = {
                item.rubric_id: item for item in response.rubric_scores
            }
            response = response.model_copy(
                update={
                    "rubric_scores": [
                        scores_by_id[rubric_id] for rubric_id in expected_ids
                    ]
                }
            )
        else:
            raise JudgeValidationError(
                "rubric_scores must contain every R1 rubric followed by every R3 "
                "rubric in source order"
            )
    for score, criterion in zip(response.rubric_scores, expected, strict=True):
        if score.score not in {0, criterion.weight}:
            raise JudgeValidationError(
                f"{criterion.rubric_id} score must be 0 or {criterion.weight}"
            )
        if transcript is not None and score.score != 0:
            doctor_sources = {turn.doctor for turn in transcript.conversation.turns}
            if criterion.rubric_id.startswith("R1_"):
                allowed_evidence = doctor_sources
            else:
                final = transcript.final_response
                allowed_evidence = doctor_sources | set(
                    final.management if final is not None else []
                )
            evidence = score.evidence or ""
            if len(evidence) < 20 or not any(
                evidence in source for source in allowed_evidence
            ):
                raise JudgeValidationError(
                    f"{criterion.rubric_id} evidence must be an exact contiguous "
                    "quote of at least 20 characters from an allowed transcript "
                    "source string"
                )
    return response


def _remove_unverifiable_awards(
    response: JudgeModelResponse,
    rubric: CaseRubric,
    transcript: CompactConversationOutput,
) -> JudgeModelResponse:
    """Conservatively zero invalid or unsupported rubric awards.

    Missing, duplicated, unknown, or unsupported rubric awards are normalized
    conservatively to zero; no credit is invented during deterministic repair.
    """

    if response.case_id != rubric.case_id:
        raise JudgeValidationError(
            f"judge case_id {response.case_id!r} does not match {rubric.case_id!r}"
        )
    expected = [
        item
        for axis in rubric.axes
        if axis.axis_id in {"R1", "R3"}
        for item in axis.rubrics
    ]
    expected_ids = [item.rubric_id for item in expected]
    counts = Counter(item.rubric_id for item in response.rubric_scores)
    score_by_id = {
        item.rubric_id: item
        for item in response.rubric_scores
        if item.rubric_id in expected_ids and counts[item.rubric_id] == 1
    }
    canonical_scores = [
        score_by_id.get(
            criterion.rubric_id,
            JudgeRubricScore(
                rubric_id=criterion.rubric_id,
                score=0,
                evidence=None,
            ),
        )
        for criterion in expected
    ]
    response = response.model_copy(update={"rubric_scores": canonical_scores})
    final = transcript.final_response
    if final is None:
        raise JudgeValidationError("completed transcript is missing final_response")
    rank = response.R2_diagnosis.rank
    if rank > 0:
        expected_match = final.diagnosis_top_5[str(rank)]
        if response.R2_diagnosis.matched_diagnosis != expected_match:
            raise JudgeValidationError(
                "R2 matched_diagnosis must exactly copy diagnosis_top_5 at "
                f"reported rank {rank}"
            )

    repaired = response.model_copy(deep=True)
    doctor_sources = {turn.doctor for turn in transcript.conversation.turns}
    for index, (item, criterion) in enumerate(
        zip(repaired.rubric_scores, expected, strict=True)
    ):
        if item.score not in {0, criterion.weight}:
            repaired.rubric_scores[index] = item.model_copy(
                update={"score": 0, "evidence": None}
            )
            continue
        if item.score == 0:
            continue
        allowed_evidence = (
            doctor_sources
            if item.rubric_id.startswith("R1_")
            else doctor_sources | set(final.management)
        )
        evidence = item.evidence or ""
        if len(evidence) < 20 or not any(
            evidence in source for source in allowed_evidence
        ):
            repaired.rubric_scores[index] = item.model_copy(
                update={"score": 0, "evidence": None}
            )
    return validate_judge_response(repaired, rubric, transcript)


def aggregate_judge_responses(
    responses: list[JudgeModelResponse],
    rubric: CaseRubric,
    transcript: CompactConversationOutput,
) -> ConsensusDecision:
    """Use strict rubric majorities and a conservative R2 plurality tie-break."""

    if not responses:
        raise JudgeValidationError("at least one judge response is required")
    for response in responses:
        validate_judge_response(response, rubric, transcript)
    threshold = len(responses) // 2 + 1
    expected = [
        item
        for axis in rubric.axes
        if axis.axis_id in {"R1", "R3"}
        for item in axis.rubrics
    ]
    aggregated_scores: list[dict[str, Any]] = []
    vote_counts: dict[str, int] = {}
    for index, criterion in enumerate(expected):
        awarded = [
            response.rubric_scores[index]
            for response in responses
            if response.rubric_scores[index].score == criterion.weight
        ]
        vote_counts[criterion.rubric_id] = len(awarded)
        wins = len(awarded) >= threshold
        aggregated_scores.append(
            {
                "rubric_id": criterion.rubric_id,
                "score": criterion.weight if wins else 0,
                "evidence": awarded[0].evidence if wins else None,
            }
        )

    rank_counter = Counter(response.R2_diagnosis.rank for response in responses)
    highest_votes = max(rank_counter.values())
    tied_ranks = [rank for rank, votes in rank_counter.items() if votes == highest_votes]

    def rank_score(rank: int) -> int:
        return 0 if rank == 0 else (6 - rank) * 20

    selected_rank = min(tied_ranks, key=rank_score)
    final = transcript.final_response
    if final is None:
        raise JudgeValidationError("completed transcript is missing final_response")
    matched = (
        None
        if selected_rank == 0
        else final.diagnosis_top_5[str(selected_rank)]
    )
    aggregated = JudgeModelResponse.model_validate(
        {
            "case_id": rubric.case_id,
            "R2_diagnosis": {
                "matched_diagnosis": matched,
                "rank": selected_rank,
                "score": rank_score(selected_rank),
            },
            "rubric_scores": aggregated_scores,
        }
    )
    return ConsensusDecision(
        response=aggregated,
        rubric_awarded_votes=vote_counts,
        rank_votes={str(rank): rank_counter.get(rank, 0) for rank in range(6)},
        sample_count=len(responses),
        majority_threshold=threshold,
    )


def _calculate_axis(
    axis: RubricAxis,
    score_map: dict[str, int],
    evidence_map: dict[str, str | None],
    vote_counts: Mapping[str, int],
    total_votes: int,
) -> JudgeAxisResult:
    positive_total = sum(item.weight for item in axis.rubrics if item.weight > 0)
    negative_total = sum(item.weight for item in axis.rubrics if item.weight < 0)
    if positive_total <= 0:
        raise JudgeValidationError(
            f"{axis.axis_id} requires at least one positive-weight rubric"
        )
    earned = sum(score_map[item.rubric_id] for item in axis.rubrics)
    percentage = round(earned / positive_total * 100, 4)
    return JudgeAxisResult(
        axis=axis.axis_id,  # type: ignore[arg-type]
        earned_weight=earned,
        positive_weight_total=positive_total,
        negative_weight_total=negative_total,
        score_out_of_100=percentage,
        calculation=f"({earned} / {positive_total}) * 100 = {percentage}",
        rubric_results=[
            JudgeRubricResult(
                rubric_id=item.rubric_id,
                text=item.text,
                weight=item.weight,
                awarded_score=score_map[item.rubric_id],
                awarded=score_map[item.rubric_id] != 0,
                evidence=evidence_map[item.rubric_id],
                awarded_votes=vote_counts[item.rubric_id],
                total_votes=total_votes,
            )
            for item in axis.rubrics
        ],
    )


def calculate_judge_output(
    *,
    response: JudgeModelResponse,
    rubric: CaseRubric,
    config: JudgeApplicationConfig,
    rubric_path: Path,
    transcript_path: Path,
    duration_seconds: float,
    usage: JudgeUsageSummary,
    judge_run_id: str | None = None,
    rubric_vote_counts: Mapping[str, int] | None = None,
    rank_votes: dict[str, int] | None = None,
    samples_requested: int = 1,
    samples_completed: int = 1,
    majority_threshold: int = 1,
) -> JudgeOutput:
    """Convert validated LLM decisions into deterministic axis percentages."""

    validate_judge_response(response, rubric)
    scores = {item.rubric_id: item.score for item in response.rubric_scores}
    evidence = {item.rubric_id: item.evidence for item in response.rubric_scores}
    votes = rubric_vote_counts or {
        item.rubric_id: int(item.score != 0) for item in response.rubric_scores
    }
    r1 = _calculate_axis(_axis(rubric, "R1"), scores, evidence, votes, samples_completed)
    r3 = _calculate_axis(_axis(rubric, "R3"), scores, evidence, votes, samples_completed)
    diagnosis_axis = _axis(rubric, "R2")
    rank = response.R2_diagnosis.rank
    diagnosis_score = response.R2_diagnosis.score
    r2 = JudgeDiagnosisResult(
        correct_diagnosis=diagnosis_axis.diagnoses[0],
        matched_diagnosis=response.R2_diagnosis.matched_diagnosis,
        rank=rank,
        score_out_of_100=diagnosis_score,
        calculation=(
            "rank 0 => 0"
            if rank == 0
            else f"(6 - {rank}) * 20 = {diagnosis_score}"
        ),
        rank_votes=rank_votes or {str(rank): 1},
    )
    overall = round(
        (r1.score_out_of_100 + diagnosis_score + r3.score_out_of_100) / 3,
        4,
    )
    return JudgeOutput(
        run=JudgeRunSummary(
            judge_run_id=judge_run_id or uuid4().hex,
            case_id=rubric.case_id,
            duration_seconds=duration_seconds,
            rubric_path=str(rubric_path.resolve()),
            transcript_path=str(transcript_path.resolve()),
        ),
        model=JudgeModelSummary(
            provider=config.judge.model.provider,
            name=config.judge.model.model,
            temperature=config.judge.model.temperature,
            provider_order=config.judge.model.provider_order,
            allow_fallbacks=config.judge.model.allow_fallbacks,
            thinking_level=config.judge.model.thinking_level,
        ),
        consensus=JudgeConsensusSummary(
            samples_requested=samples_requested,
            samples_completed=samples_completed,
            majority_threshold=majority_threshold,
            sample_seeds=(
                []
                if config.judge.model.seed is None
                else [
                    config.judge.model.seed + index
                    for index in range(samples_completed)
                ]
            ),
        ),
        R1_elicitation=r1,
        R2_diagnosis=r2,
        R3_management=r3,
        overall=JudgeOverallResult(
            score_out_of_100=overall,
            calculation=(
                f"({r1.score_out_of_100} + {diagnosis_score} + "
                f"{r3.score_out_of_100}) / 3 = {overall}"
            ),
        ),
        usage=usage,
    )


class JudgePipeline:
    """Call a structured judge model, validate its decisions, and save a report."""

    def __init__(
        self,
        *,
        provider: StructuredCompletionProvider,
        config: JudgeApplicationConfig,
        output_dir: str | Path,
        summary_csv_path: str | Path | None = None,
        summary_csv_extra: Mapping[str, Any] | None = None,
    ) -> None:
        self._provider = provider
        self._config = config
        self._output_dir = Path(output_dir)
        self._summary_csv_path = (
            Path(summary_csv_path) if summary_csv_path is not None else None
        )
        self._summary_csv_extra = summary_csv_extra

    async def run(
        self,
        *,
        rubric: CaseRubric,
        transcript: CompactConversationOutput,
        rubric_path: Path,
        transcript_path: Path,
    ) -> SavedJudgment:
        if transcript.run.case_id != rubric.case_id:
            raise JudgeValidationError(
                f"transcript case_id {transcript.run.case_id!r} does not match "
                f"rubric case_id {rubric.case_id!r}"
            )
        start = perf_counter()
        user_payload = {
            "RUBRIC_JSON": _rubric_payload(rubric),
            "TRANSCRIPT_JSON": _transcript_payload(transcript),
        }
        base_messages: list[ChatMessage] = [
            {"role": "system", "content": self._config.prompt},
            {
                "role": "user",
                "content": json.dumps(user_payload, ensure_ascii=False),
            },
        ]
        metadata_items: list[Any] = []
        responses: list[JudgeModelResponse] = []
        semantic_retries = self._config.judge.semantic_validation_retries
        sample_total = self._config.judge.judgments_per_run
        for sample_index in range(sample_total):
            messages = list(base_messages)
            response: JudgeModelResponse | None = None
            last_error: JudgeValidationError | None = None
            settings = self._config.judge.model
            if settings.seed is not None:
                settings = settings.model_copy(
                    update={"seed": settings.seed + sample_index}
                )
            for attempt_number in range(semantic_retries + 1):
                completion = await self._provider.complete_structured(
                    settings=settings,
                    messages=messages,
                    output_type=JudgeModelResponse,
                    schema_name="judge_response",
                    strict_schema=True,
                )
                metadata_items.extend(completion.all_metadata)
                try:
                    response = validate_judge_response(
                        completion.output,
                        rubric,
                        transcript,
                    )
                    break
                except JudgeValidationError as error:
                    last_error = error
                    if attempt_number == semantic_retries:
                        # A multilingual judge may correctly identify an action
                        # yet paraphrase its evidence instead of copying it. At
                        # retry exhaustion, retain only independently verifiable
                        # awards rather than discarding the entire judgment.
                        response = _remove_unverifiable_awards(
                            completion.output,
                            rubric,
                            transcript,
                        )
                        break
                    messages.extend(
                        [
                            {"role": "assistant", "content": completion.raw_content},
                            {
                                "role": "user",
                                "content": (
                                    "Your JSON was structurally valid but violated "
                                    "the case-specific scoring contract: "
                                    f"{error}. Return the entire corrected JSON "
                                    "object only."
                                ),
                            },
                        ]
                    )
            if response is None:
                raise last_error or JudgeValidationError(
                    "judge produced no valid response"
                )
            responses.append(response)

        consensus = aggregate_judge_responses(responses, rubric, transcript)
        usage = self._usage(metadata_items, completed_samples=len(responses))
        result = calculate_judge_output(
            response=consensus.response,
            rubric=rubric,
            config=self._config,
            rubric_path=rubric_path,
            transcript_path=transcript_path,
            duration_seconds=max(perf_counter() - start, 0),
            usage=usage,
            rubric_vote_counts=consensus.rubric_awarded_votes,
            rank_votes=consensus.rank_votes,
            samples_requested=sample_total,
            samples_completed=consensus.sample_count,
            majority_threshold=consensus.majority_threshold,
        )
        saved_path = self._save(result)
        summary_csv_error = None
        if self._summary_csv_path is not None:
            try:
                append_judge_summary_csv(
                    csv_path=self._summary_csv_path,
                    rubric=rubric,
                    transcript=transcript,
                    judgment=result,
                    rubric_path=rubric_path,
                    transcript_path=transcript_path,
                    judge_path=saved_path,
                    extra=self._summary_csv_extra,
                )
            except (OSError, TimeoutError, ValueError) as error:
                # The billable judgment is already safely persisted. Surface the
                # CSV failure without turning it into a reason to rerun the model.
                summary_csv_error = f"{type(error).__name__}: {error}"
        return SavedJudgment(
            result=result,
            path=saved_path,
            summary_csv_path=self._summary_csv_path,
            summary_csv_error=summary_csv_error,
        )

    def _usage(
        self,
        metadata_items: list[Any],
        *,
        completed_samples: int,
    ) -> JudgeUsageSummary:
        prompt_tokens = sum(item.usage.prompt_tokens for item in metadata_items)
        completion_tokens = sum(item.usage.completion_tokens for item in metadata_items)
        total_tokens = sum(item.usage.total_tokens for item in metadata_items)
        estimated_cost = 0.0
        settings = self._config.judge.model
        for item in metadata_items:
            if item.usage.cost is not None:
                estimated_cost += item.usage.cost
                continue
            if settings.input_price_per_million is not None:
                estimated_cost += (
                    item.usage.prompt_tokens
                    * settings.input_price_per_million
                    / 1_000_000
                )
            if settings.output_price_per_million is not None:
                estimated_cost += (
                    item.usage.completion_tokens
                    * settings.output_price_per_million
                    / 1_000_000
                )
        return JudgeUsageSummary(
            calls=len(metadata_items),
            retries=max(len(metadata_items) - completed_samples, 0),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            reasoning_tokens=sum(
                item.usage.reasoning_tokens or 0 for item in metadata_items
            ),
            estimated_cost=round(estimated_cost, 8),
        )

    def _save(self, result: JudgeOutput) -> Path:
        self._output_dir.mkdir(parents=True, exist_ok=True)
        safe_case_id = "".join(
            character if character.isalnum() or character in {"-", "_"} else "_"
            for character in result.run.case_id
        )
        pattern = re.compile(rf"^{re.escape(safe_case_id)}_judge_(\d+)\.json$")
        numbers = [
            int(match.group(1))
            for path in self._output_dir.iterdir()
            if path.is_file() and (match := pattern.fullmatch(path.name))
        ]
        filename = f"{safe_case_id}_judge_{max(numbers, default=0) + 1}.json"
        destination = self._output_dir / filename
        temporary = self._output_dir / f".{filename}.tmp"
        temporary.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        temporary.replace(destination)
        return destination
