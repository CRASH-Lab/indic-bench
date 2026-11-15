"""Conversation lifecycle, accounting, termination, and persistence."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any
from uuid import uuid4

from pydantic import ValidationError

from indic_bench.agents.base import AgentProtocolError
from indic_bench.agents.doctor import DoctorAgent
from indic_bench.agents.patient import PatientAgent
from indic_bench.providers.gemini import GeminiError
from indic_bench.providers.openrouter import OpenRouterError
from indic_bench.providers.types import StructuredProviderError
from indic_bench.schemas import (
    CompactConversation,
    CompactConversationOutput,
    CompactConversationTurn,
    CompactFinalResponse,
    CompactModelSummary,
    CompactRunSummary,
    CompactUsageSummary,
    CompactAgentUsageSummary,
    CompletionUsageRecord,
    ConversationExchangeRecord,
    ConversationMessage,
    ConversationResult,
    DoctorFinalResponse,
    DoctorQuestion,
    GenerationAttemptRecord,
    PatientCase,
    UsageSummary,
)
from indic_bench.state import ConversationExchange


Clock = Callable[[], datetime]
RunIdFactory = Callable[[], str]
EXPECTED_RUN_ERRORS = (
    OpenRouterError,
    GeminiError,
    AgentProtocolError,
    ValidationError,
    ValueError,
    TypeError,
    StructuredProviderError,
)


@dataclass(frozen=True)
class SavedConversation:
    """Validated result together with its persisted JSON path."""

    result: ConversationResult
    path: Path


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _new_run_id() -> str:
    return uuid4().hex


class ConversationOrchestrator:
    """Alternate doctor and patient agents until diagnosis, limit, or failure."""

    def __init__(
        self,
        *,
        doctor: DoctorAgent,
        patient: PatientAgent,
        doctor_model: str,
        patient_model: str,
        target_language: str = "English",
        max_questions: int = 19,
        output_dir: str | Path = "outputs",
        clock: Clock = _utc_now,
        run_id_factory: RunIdFactory = _new_run_id,
        doctor_input_price_per_million: float | None = None,
        doctor_output_price_per_million: float | None = None,
        patient_input_price_per_million: float | None = None,
        patient_output_price_per_million: float | None = None,
        doctor_price_currency: str = "USD",
        patient_price_currency: str = "USD",
        doctor_price_tier_threshold_tokens: int | None = None,
        doctor_tiered_input_price_per_million: float | None = None,
        doctor_tiered_output_price_per_million: float | None = None,
        patient_price_tier_threshold_tokens: int | None = None,
        patient_tiered_input_price_per_million: float | None = None,
        patient_tiered_output_price_per_million: float | None = None,
    ) -> None:
        if not 1 <= max_questions <= 19:
            raise ValueError("max_questions must be between 1 and 19")
        self._doctor = doctor
        self._patient = patient
        self._doctor_model = doctor_model
        self._patient_model = patient_model
        self._target_language = target_language
        self._max_questions = max_questions
        self._output_dir = Path(output_dir)
        self._clock = clock
        self._run_id_factory = run_id_factory
        self._prices = {
            "doctor": (
                doctor_input_price_per_million,
                doctor_output_price_per_million,
                doctor_price_currency,
                doctor_price_tier_threshold_tokens,
                doctor_tiered_input_price_per_million,
                doctor_tiered_output_price_per_million,
            ),
            "patient": (
                patient_input_price_per_million,
                patient_output_price_per_million,
                patient_price_currency,
                patient_price_tier_threshold_tokens,
                patient_tiered_input_price_per_million,
                patient_tiered_output_price_per_million,
            ),
        }

    async def run(self, patient_case: PatientCase) -> SavedConversation:
        """Run one consultation and always save expected success/failure outcomes."""

        run_id = self._run_id_factory()
        started_at = self._clock()
        history: list[ConversationExchange] = []
        messages = [
            ConversationMessage(role="patient", content=patient_case.initial_message)
        ]
        exchanges: list[ConversationExchangeRecord] = []
        usage_records: list[CompletionUsageRecord] = []
        attempt_records: list[GenerationAttemptRecord] = []
        doctor_question_count = 0
        final_response: DoctorFinalResponse | None = None
        termination_reason = "failure"
        failure_reason: str | None = None

        try:
            while final_response is None:
                doctor_completion = await self._doctor.next_turn(patient_case, history)
                doctor_output = doctor_completion.output
                doctor_purpose = (
                    "forced_final"
                    if len(history) == self._max_questions
                    else "question_or_finish"
                )
                self._record_completion(
                    usage_records, attempt_records,
                    agent="doctor",
                    purpose=doctor_purpose,
                    completion=doctor_completion,
                )

                if isinstance(doctor_output, DoctorFinalResponse):
                    final_response = doctor_output
                    messages.append(
                        ConversationMessage(
                            role="doctor",
                            content=doctor_output.model_dump_json(),
                        )
                    )
                    termination_reason = (
                        "question_limit_reached"
                        if doctor_question_count == self._max_questions
                        else "doctor_finished"
                    )
                    break

                if not isinstance(doctor_output, DoctorQuestion):
                    raise AgentProtocolError("doctor returned an unsupported turn")
                doctor_question_count += 1
                messages.append(
                    ConversationMessage(role="doctor", content=doctor_output.question)
                )

                patient_completion = await self._patient.answer(
                    patient_case,
                    history,
                    doctor_output,
                )
                self._record_completion(
                    usage_records, attempt_records,
                    agent="patient",
                    purpose="answer",
                    completion=patient_completion,
                )
                patient_output = patient_completion.output
                messages.append(
                    ConversationMessage(role="patient", content=patient_output.answer)
                )
                exchange = ConversationExchange(
                    doctor=doctor_output,
                    patient=patient_output,
                )
                history.append(exchange)
                exchanges.append(
                    ConversationExchangeRecord(
                        question_number=doctor_question_count,
                        doctor=doctor_output,
                        patient=patient_output,
                    )
                )
        except EXPECTED_RUN_ERRORS as error:
            self._record_failed_attempts(
                usage_records,
                attempt_records,
                error,
                agent=("patient" if doctor_question_count > len(exchanges) else "doctor"),
                purpose=("answer" if doctor_question_count > len(exchanges) else
                         ("forced_final" if len(history) == self._max_questions
                          else "question_or_finish")),
            )
            termination_reason = "failure"
            failure_reason = f"{type(error).__name__}: {error}"

        completed_at = self._clock()
        duration_seconds = max((completed_at - started_at).total_seconds(), 0)
        result = ConversationResult(
            run_id=run_id,
            case_id=patient_case.case_id,
            started_at=started_at,
            completed_at=completed_at,
            duration_seconds=duration_seconds,
            target_language=self._target_language,
            doctor_model=self._doctor_model,
            patient_model=self._patient_model,
            messages=messages,
            exchanges=exchanges,
            doctor_question_count=doctor_question_count,
            max_doctor_questions=self._max_questions,
            termination_reason=termination_reason,
            final_response=final_response,
            failure_reason=failure_reason,
            attempts=attempt_records,
            usage=self._summarize_usage(usage_records),
        )
        path = self._save(result)
        return SavedConversation(result=result, path=path)

    @staticmethod
    def _record_completion(
        records: list[CompletionUsageRecord],
        attempt_records: list[GenerationAttemptRecord],
        *,
        agent: str,
        purpose: str,
        completion: Any,
    ) -> None:
        attempts = tuple(getattr(completion, "attempts", ()))
        if attempts:
            for attempt in attempts:
                ConversationOrchestrator._append_attempt(
                    records, attempt_records, agent=agent, purpose=purpose,
                    attempt=attempt,
                )
            return
        metadata_items = getattr(completion, "all_metadata", ())
        for metadata in metadata_items:
            if metadata is None:
                continue
            usage = metadata.usage
            records.append(
                CompletionUsageRecord(
                    sequence=len(records) + 1,
                    agent=agent,
                    purpose=purpose,
                    generation_id=metadata.generation_id,
                    requested_model=metadata.requested_model,
                    resolved_model=metadata.resolved_model,
                    provider=metadata.provider,
                    finish_reason=metadata.finish_reason,
                    prompt_tokens=usage.prompt_tokens,
                    completion_tokens=usage.completion_tokens,
                    total_tokens=usage.total_tokens,
                    cost=usage.cost,
                )
            )

    @staticmethod
    def _append_attempt(records: list[CompletionUsageRecord],
                        attempt_records: list[GenerationAttemptRecord], *,
                        agent: str, purpose: str, attempt: Any) -> None:
        metadata = attempt.metadata
        usage = metadata.usage if metadata is not None else None
        attempt_records.append(GenerationAttemptRecord(
            sequence=len(attempt_records) + 1,
            agent=agent,
            purpose=purpose,
            generation_id=metadata.generation_id if metadata else "",
            requested_model=(metadata.requested_model if metadata else "unknown"),
            resolved_model=metadata.resolved_model if metadata else "",
            provider=metadata.provider if metadata else None,
            finish_reason=metadata.finish_reason if metadata else None,
            accepted=attempt.accepted,
            recovered=attempt.recovered,
            error_category=attempt.error_category,
            error_message=attempt.error_message,
            raw_preview=attempt.raw_preview or "",
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            total_tokens=usage.total_tokens if usage else 0,
            cost=usage.cost if usage else None,
        ))
        if metadata is not None:
            records.append(CompletionUsageRecord(
                sequence=len(records) + 1, agent=agent, purpose=purpose,
                generation_id=metadata.generation_id,
                requested_model=metadata.requested_model,
                resolved_model=metadata.resolved_model,
                provider=metadata.provider, finish_reason=metadata.finish_reason,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens, cost=usage.cost,
            ))

    @staticmethod
    def _record_failed_attempts(records: list[CompletionUsageRecord],
                                attempt_records: list[GenerationAttemptRecord],
                                error: Exception, *, agent: str,
                                purpose: str) -> None:
        for attempt in getattr(error, "attempts", ()):
            ConversationOrchestrator._append_attempt(
                records, attempt_records, agent=agent, purpose=purpose,
                attempt=attempt,
            )

    @staticmethod
    def _summarize_usage(records: list[CompletionUsageRecord]) -> UsageSummary:
        return UsageSummary(
            calls=len(records),
            prompt_tokens=sum(record.prompt_tokens for record in records),
            completion_tokens=sum(record.completion_tokens for record in records),
            total_tokens=sum(record.total_tokens for record in records),
            known_cost=sum(record.cost or 0 for record in records),
            records=records,
        )

    def _save(self, result: ConversationResult) -> Path:
        """Atomically persist a compact, non-repetitive validated result."""

        self._output_dir.mkdir(parents=True, exist_ok=True)
        safe_case_id = "".join(
            character if character.isalnum() or character in {"-", "_"} else "_"
            for character in result.case_id
        )
        numbered_name = re.compile(rf"^{re.escape(safe_case_id)}_(\d+)\.json$")
        existing_numbers = [
            int(match.group(1))
            for path in self._output_dir.iterdir()
            if path.is_file() and (match := numbered_name.fullmatch(path.name))
        ]
        next_number = max(existing_numbers, default=0) + 1
        filename = f"{safe_case_id}_{next_number}.json"
        destination = self._output_dir / filename
        temporary = self._output_dir / f".{filename}.tmp"
        compact = self._compact_output(result)
        temporary.write_text(
            compact.model_dump_json(indent=2), encoding="utf-8"
        )
        temporary.replace(destination)
        return destination

    def _compact_output(self, result: ConversationResult) -> CompactConversationOutput:
        final = result.final_response
        estimated_costs = self._estimated_costs(result.usage.records)
        cost_complete = self._cost_is_complete(result.usage.records)
        single_currency = (
            next(iter(estimated_costs))
            if cost_complete and len(estimated_costs) == 1
            else None
        )
        usage_by_agent = {
            agent: self._compact_agent_usage(
                agent,
                [record for record in result.usage.records if record.agent == agent],
                result.attempts,
            )
            for agent in ("doctor", "patient")
        }
        return CompactConversationOutput(
            run=CompactRunSummary(
                run_id=result.run_id,
                case_id=result.case_id,
                target_language=result.target_language,
                status=("failed" if result.termination_reason == "failure" else "completed"),
                termination_reason=result.termination_reason,
                duration_seconds=result.duration_seconds,
                failure_reason=result.failure_reason,
            ),
            models=CompactModelSummary(
                doctor=result.doctor_model,
                patient=result.patient_model,
            ),
            conversation=CompactConversation(
                initial_message=result.messages[0].content,
                turns=[
                    CompactConversationTurn(
                        turn=exchange.question_number,
                        doctor=exchange.doctor.question,
                        patient=exchange.patient.answer,
                        source_topics=exchange.patient.source_topics,
                    )
                    for exchange in result.exchanges
                ],
            ),
            final_response=(
                CompactFinalResponse(
                    diagnosis_top_5=final.diagnosis_top_5,
                    clinical_support=final.clinical_support,
                    management=final.management,
                )
                if final is not None
                else None
            ),
            usage=CompactUsageSummary(
                calls=result.usage.calls,
                retries=sum(not attempt.accepted for attempt in result.attempts),
                prompt_tokens=result.usage.prompt_tokens,
                completion_tokens=result.usage.completion_tokens,
                total_tokens=result.usage.total_tokens,
                estimated_cost=(
                    estimated_costs[single_currency]
                    if single_currency is not None
                    else None
                ),
                estimated_cost_currency=single_currency,
                estimated_cost_by_currency=estimated_costs,
                cost_complete=cost_complete,
                by_agent=usage_by_agent,
            ),
        )

    def _compact_agent_usage(
        self,
        agent: str,
        records: list[CompletionUsageRecord],
        attempts: list[GenerationAttemptRecord],
    ) -> CompactAgentUsageSummary:
        estimated_costs = self._estimated_costs(records)
        cost_complete = self._cost_is_complete(records)
        single_currency = (
            next(iter(estimated_costs))
            if cost_complete and len(estimated_costs) == 1
            else None
        )
        return CompactAgentUsageSummary(
            calls=len(records),
            retries=sum(
                not attempt.accepted for attempt in attempts if attempt.agent == agent
            ),
            prompt_tokens=sum(record.prompt_tokens for record in records),
            completion_tokens=sum(record.completion_tokens for record in records),
            total_tokens=sum(record.total_tokens for record in records),
            estimated_cost=(
                estimated_costs[single_currency]
                if single_currency is not None
                else None
            ),
            estimated_cost_currency=single_currency,
            estimated_cost_by_currency=estimated_costs,
            cost_complete=cost_complete,
        )

    def _cost_is_complete(self, records: list[CompletionUsageRecord]) -> bool:
        for record in records:
            if record.cost is not None:
                continue
            (
                input_price,
                output_price,
                _,
                threshold,
                tiered_input_price,
                tiered_output_price,
            ) = self._prices[record.agent]
            if threshold is not None and record.prompt_tokens > threshold:
                input_price = tiered_input_price
                output_price = tiered_output_price
            if record.prompt_tokens > 0 and input_price is None:
                return False
            if record.completion_tokens > 0 and output_price is None:
                return False
        return True

    def _estimated_costs(
        self, records: list[CompletionUsageRecord]
    ) -> dict[str, float]:
        totals: dict[str, float] = {}
        for record in records:
            if record.cost is not None:
                totals["USD"] = totals.get("USD", 0.0) + record.cost
                continue
            (
                input_price,
                output_price,
                currency,
                threshold,
                tiered_input_price,
                tiered_output_price,
            ) = self._prices[record.agent]
            if threshold is not None and record.prompt_tokens > threshold:
                input_price = tiered_input_price
                output_price = tiered_output_price
            cost = 0.0
            priced = False
            if input_price is not None:
                cost += record.prompt_tokens * input_price / 1_000_000
                priced = True
            if output_price is not None:
                cost += record.completion_tokens * output_price / 1_000_000
                priced = True
            if priced:
                totals[currency] = totals.get(currency, 0.0) + cost
        return {currency: round(value, 8) for currency, value in totals.items()}
