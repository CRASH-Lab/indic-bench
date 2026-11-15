"""Score one saved consultation with phased Jev, producing a standard JudgeOutput.

Each sample makes one set of Decisions calls per axis (R1, then R2, then
R3), each against that phase's own ``state`` -- see ``mapping.py``.

This is the integration point: everything upstream of ``calculate_judge_output``
is Jev-specific (batching typed questions, reading back probabilities), but
from ``calculate_judge_output`` onward this reuses the exact same functions
the chat-completions judge in ``indic_bench.judge`` uses. The result is an
ordinary ``indic_bench.schemas.JudgeOutput`` written with the same
``{case_id}_judge_{n}.json`` naming convention as ``JudgePipeline._save``, so
it is discoverable by ``indic_bench.main``'s batch-run recovery logic and by
``indic_bench.judge_csv.append_judge_summary_csv`` without any changes there.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

from indic_bench.judge import calculate_judge_output
from indic_bench.judge_csv import append_judge_summary_csv
from indic_bench.schemas import (
    AgentModelConfig,
    CaseRubric,
    CompactConversationOutput,
    JudgeApplicationConfig,
    JudgeModelConfig,
    JudgeOutput,
    JudgeUsageSummary,
)

from decision_models_pipeline.config import JevConfig
from decision_models_pipeline.consensus import aggregate_jev_samples
from decision_models_pipeline.jev_client import DecisionsUsage, JevClient
from decision_models_pipeline.mapping import (
    PHASE_AXES,
    CaseContext,
    answers_to_judge_response,
    batch_questions,
    build_phase_contexts,
)


@dataclass(frozen=True)
class SavedJevJudgment:
    """Validated Jev judge output and its persisted path."""

    result: JudgeOutput
    path: Path
    phase_contexts: dict[str, CaseContext]
    summary_csv_path: Path | None = None
    summary_csv_error: str | None = None
    borderline_rubric_ids: tuple[str, ...] = ()


def _synthetic_application_config(jev_config: JevConfig) -> JudgeApplicationConfig:
    """Build just enough config for ``calculate_judge_output``'s metadata fields.

    No network call in this pipeline goes through ``indic_bench``'s
    chat-completions clients, so the non-judge provider sections only need
    to satisfy their schema defaults. They are filled from whatever sections
    the installed ``JudgeApplicationConfig`` declares, so this works whether
    or not that schema includes the optional Vaidya/Gnani providers.
    ``max_tokens=1`` on the synthetic
    model settings is an unused placeholder: the Decisions API has no
    ``max_tokens`` parameter, but ``AgentModelConfig`` requires one.
    """

    return JudgeApplicationConfig(
        judge=JudgeModelConfig(
            model=AgentModelConfig(
                provider="openrouter",
                model=jev_config.model,
                max_tokens=1,
            ),
            semantic_validation_retries=0,
            judgments_per_run=jev_config.samples,
        ),
        prompt=(
            "decision_models_pipeline: typed noul/choice decisions via OpenRouter's alpha "
            "Decisions API, not a free-text judge prompt."
        ),
        **{
            name: field.annotation()
            for name, field in JudgeApplicationConfig.model_fields.items()
            if name not in {"judge", "prompt"}
        },
    )


# A rubric whose mean probability is within this distance of the award
# threshold is flagged. Jev is equally unsure in every sample there, so extra
# samples do not resolve it. The flag is a partial safety net only: across
# D-006/D-009/D-015/D-047 it covered ~7% of decisions but just 8 of 29
# manually-confirmed Jev errors (all 3 on D-047, far fewer elsewhere); the rest
# were confident (p < 0.3 or > 0.6), so a clean flag does not mean "correct".
BORDERLINE_MARGIN = 0.1


def _mean_noul(sample_noul: list[dict[str, float]], rubric_id: str) -> float:
    return sum(sample[rubric_id] for sample in sample_noul) / len(sample_noul)


def _borderline_rubric_ids(
    result: JudgeOutput, sample_noul: list[dict[str, float]], *, threshold: float
) -> tuple[str, ...]:
    return tuple(
        item.rubric_id
        for axis in (result.R1_elicitation, result.R3_management)
        for item in axis.rubric_results
        if abs(_mean_noul(sample_noul, item.rubric_id) - threshold) < BORDERLINE_MARGIN
    )


def _with_average_probabilities(
    result: JudgeOutput,
    sample_noul: list[dict[str, float]],
    *,
    threshold: float,
) -> JudgeOutput:
    """Record each rubric's mean noul probability as its ``evidence``.

    Jev has no transcript quote to offer, so the per-rubric evidence is the
    mean probability across samples, for awarded and non-awarded rubrics
    alike, with a ``BORDERLINE`` marker when it is close to the threshold.
    The null-evidence-when-zero rule lives on the raw per-sample
    ``JudgeRubricScore``, not on the final ``JudgeRubricResult``, so this is
    applied after ``calculate_judge_output``.
    """

    borderline = set(_borderline_rubric_ids(result, sample_noul, threshold=threshold))

    def annotate(axis: Any) -> Any:
        return axis.model_copy(
            update={
                "rubric_results": [
                    item.model_copy(
                        update={
                            "evidence": (
                                f"jev avg noul={_mean_noul(sample_noul, item.rubric_id):.4f}"
                                f" over {len(sample_noul)} samples "
                                f"(threshold {threshold:.2f})"
                                + (" BORDERLINE" if item.rubric_id in borderline else "")
                            )
                        }
                    )
                    for item in axis.rubric_results
                ]
            }
        )

    return result.model_copy(
        update={
            "R1_elicitation": annotate(result.R1_elicitation),
            "R3_management": annotate(result.R3_management),
        }
    )


class JevJudgePipeline:
    """Score one case with three per-axis Jev phases, majority-vote the
    samples, and save a standard judge report."""

    def __init__(
        self,
        *,
        client: JevClient,
        config: JevConfig,
        output_dir: str | Path,
        judge_prompt_path: str | Path,
        summary_csv_path: str | Path | None = None,
        summary_csv_extra: dict[str, Any] | None = None,
    ) -> None:
        self._client = client
        self._config = config
        self._output_dir = Path(output_dir)
        self._judge_prompt_path = Path(judge_prompt_path)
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
    ) -> SavedJevJudgment:
        if transcript.run.case_id != rubric.case_id:
            raise ValueError(
                f"transcript case_id {transcript.run.case_id!r} does not match "
                f"rubric case_id {rubric.case_id!r}"
            )
        start = perf_counter()
        contexts = build_phase_contexts(
            rubric=rubric, transcript=transcript, prompt_path=self._judge_prompt_path
        )
        phase_batches = {
            axis: batch_questions(
                contexts[axis],
                max_questions_per_request=self._config.max_questions_per_request,
            )
            for axis in PHASE_AXES
        }

        retries_before = self._client.retry_attempts_used
        responses = []
        usage_records: list[DecisionsUsage] = []
        sample_noul: list[dict[str, float]] = []
        for _ in range(self._config.samples):
            answers: dict[str, dict[str, Any]] = {}
            for axis in PHASE_AXES:
                for batch in phase_batches[axis]:
                    decision = await self._client.submit_decisions(
                        model=self._config.model,
                        state=contexts[axis].state,
                        questions=batch,
                    )
                    usage_records.append(decision.usage)
                    answers.update(decision.answers)
            sample_noul.append(
                {
                    key: float(answer["noul"])
                    for key, answer in answers.items()
                    if answer.get("type") == "noul"
                }
            )
            responses.append(
                answers_to_judge_response(
                    case_id=rubric.case_id,
                    answers=answers,
                    rubric=rubric,
                    context=contexts["R2"],
                    noul_threshold=self._config.noul_threshold,
                    r2_min_confidence=self._config.r2_min_confidence,
                )
            )

        consensus = aggregate_jev_samples(responses, rubric)
        usage = JudgeUsageSummary(
            calls=len(usage_records),
            retries=self._client.retry_attempts_used - retries_before,
            prompt_tokens=sum(item.input_tokens for item in usage_records),
            completion_tokens=sum(item.output_tokens for item in usage_records),
            total_tokens=sum(
                item.input_tokens + item.output_tokens for item in usage_records
            ),
            estimated_cost=round(sum(item.cost or 0.0 for item in usage_records), 8),
        )
        result = calculate_judge_output(
            response=consensus.response,
            rubric=rubric,
            config=_synthetic_application_config(self._config),
            rubric_path=rubric_path,
            transcript_path=transcript_path,
            duration_seconds=max(perf_counter() - start, 0),
            usage=usage,
            rubric_vote_counts=consensus.rubric_awarded_votes,
            rank_votes=consensus.rank_votes,
            samples_requested=self._config.samples,
            samples_completed=consensus.sample_count,
            majority_threshold=consensus.majority_threshold,
        )
        borderline = _borderline_rubric_ids(
            result, sample_noul, threshold=self._config.noul_threshold
        )
        result = _with_average_probabilities(
            result, sample_noul, threshold=self._config.noul_threshold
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
                # The billable judgment is already safely persisted. Surface
                # the CSV failure without turning it into a reason to rerun
                # Jev.
                summary_csv_error = f"{type(error).__name__}: {error}"
        return SavedJevJudgment(
            result=result,
            path=saved_path,
            phase_contexts=contexts,
            summary_csv_path=self._summary_csv_path,
            summary_csv_error=summary_csv_error,
            borderline_rubric_ids=borderline,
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


# Alternative name for the same pipeline.
PhasedJevJudgePipeline = JevJudgePipeline
