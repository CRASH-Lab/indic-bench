"""Multi-sample majority voting for Jev's decisions-based judge.

This mirrors ``indic_bench.judge.aggregate_judge_responses`` (strict rubric
majority, lowest-score R2 tie-break) but drops the transcript-based
evidence-quote check that function performs on each sample. Jev's typed
answers carry a probability, not a free-text quote, so there is no quote to
verify against the transcript -- ``mapping.answers_to_judge_response``
already records the probability itself as the "evidence" string.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from indic_bench.judge import JudgeValidationError, validate_judge_response
from indic_bench.schemas import CaseRubric, JudgeModelResponse


@dataclass(frozen=True)
class JevConsensusDecision:
    """Deterministic aggregation of multiple independent Jev samples."""

    response: JudgeModelResponse
    rubric_awarded_votes: dict[str, int]
    rank_votes: dict[str, int]
    sample_count: int
    majority_threshold: int


def _rank_score(rank: int) -> int:
    return 0 if rank == 0 else (6 - rank) * 20


def aggregate_jev_samples(
    responses: list[JudgeModelResponse],
    rubric: CaseRubric,
) -> JevConsensusDecision:
    """Use strict rubric majorities and a conservative R2 plurality tie-break."""

    if not responses:
        raise JudgeValidationError("at least one Jev sample is required")
    for response in responses:
        # No transcript is passed: this checks case_id, rubric ordering, and
        # that every score is 0 or its rubric's exact weight, without
        # requiring a transcript-quoted "evidence" string.
        validate_judge_response(response, rubric)

    threshold = len(responses) // 2 + 1
    expected = [
        item
        for axis in rubric.axes
        if axis.axis_id in {"R1", "R3"}
        for item in axis.rubrics
    ]
    aggregated_scores: list[dict[str, object]] = []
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
    tied_ranks = [
        rank for rank, votes in rank_counter.items() if votes == highest_votes
    ]
    selected_rank = min(tied_ranks, key=_rank_score)
    matched = next(
        (
            response.R2_diagnosis.matched_diagnosis
            for response in responses
            if response.R2_diagnosis.rank == selected_rank
        ),
        None,
    )

    aggregated = JudgeModelResponse.model_validate(
        {
            "case_id": rubric.case_id,
            "R2_diagnosis": {
                "matched_diagnosis": matched,
                "rank": selected_rank,
                "score": _rank_score(selected_rank),
            },
            "rubric_scores": aggregated_scores,
        }
    )
    return JevConsensusDecision(
        response=aggregated,
        rubric_awarded_votes=vote_counts,
        rank_votes={str(rank): rank_counter.get(rank, 0) for rank in range(6)},
        sample_count=len(responses),
        majority_threshold=threshold,
    )
