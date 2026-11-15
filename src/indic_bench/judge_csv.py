"""Append completed judge runs to a concurrency-safe analysis CSV."""

from __future__ import annotations

import csv
import os
import re
import time
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

from indic_bench.schemas import CaseRubric, CompactConversationOutput, JudgeOutput


JUDGE_CSV_COLUMNS = [
    "case_id",
    "case_name",
    "doctor_model",
    "patient_model",
    "language",
    "overall_score",
    "r1_score",
    "r2_score",
    "r3_score",
    "doctor_turns",
    "termination_reason",
    "diagnosis_rank",
    "matched_diagnosis",
    "transcript_duration_seconds",
    "judge_duration_seconds",
    "known_total_duration_seconds_excluding_translation",
    "transcript_average_seconds_per_call",
    "judge_average_seconds_per_call",
    "transcript_calls",
    "transcript_retries",
    "doctor_calls",
    "patient_calls",
    "transcript_prompt_tokens",
    "transcript_completion_tokens",
    "transcript_total_tokens",
    "doctor_prompt_tokens",
    "doctor_completion_tokens",
    "doctor_total_tokens",
    "patient_prompt_tokens",
    "patient_completion_tokens",
    "patient_total_tokens",
    "transcript_cost",
    "doctor_cost",
    "doctor_cost_currency",
    "patient_cost",
    "patient_cost_currency",
    "judge_model",
    "judge_provider",
    "judge_calls",
    "judge_retries",
    "judge_prompt_tokens",
    "judge_completion_tokens",
    "judge_total_tokens",
    "judge_cost",
    "judge_cost_currency",
    "known_total_cost_excluding_translation",
    "cost_currency",
    "cost_complete",
    "translation_used",
    "translation_model",
    "translation_provider",
    "translation_duration_seconds",
    "translation_calls",
    "translation_prompt_tokens",
    "translation_completion_tokens",
    "translation_total_tokens",
    "translation_cost",
    "translation_cost_currency",
    "complete_pipeline_duration_seconds",
    "pipeline_usd_cost",
    "pipeline_inr_cost",
    "judge_samples",
    "conversation_run_id",
    "judge_run_id",
    "transcript_path",
    "judge_path",
    "rubric_path",
]


def _case_name(rubric: CaseRubric, rubric_path: Path) -> str:
    folder_name = rubric_path.parent.name.strip()
    folder_match = re.match(
        rf"^{re.escape(rubric.case_id)}(?:[\s_-]+)(.+)$",
        folder_name,
        flags=re.IGNORECASE,
    )
    if folder_match:
        return folder_match.group(1).strip()
    diagnosis_axis = next(axis for axis in rubric.axes if axis.axis_id == "R2")
    diagnosis = diagnosis_axis.diagnoses[0]
    return re.split(r"\s*[\[(]", diagnosis, maxsplit=1)[0].strip()


def _round(value: float | None, places: int = 8) -> float | str:
    return "" if value is None else round(value, places)


def _analysis_language(
    transcript: CompactConversationOutput,
    transcript_path: Path,
) -> str:
    if transcript_path.stem.endswith("_english"):
        directory_language = transcript_path.parent.name.casefold()
        known_languages = {
            "bengali": "Bengali",
            "hindi": "Hindi",
            "kannada": "Kannada",
            "malayalam": "Malayalam",
            "tamil": "Tamil",
        }
        if directory_language in known_languages:
            return known_languages[directory_language]
    return transcript.run.target_language


def build_judge_csv_row(
    *,
    rubric: CaseRubric,
    transcript: CompactConversationOutput,
    judgment: JudgeOutput,
    rubric_path: Path,
    transcript_path: Path,
    judge_path: Path,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Flatten one transcript/judgment pair without inventing unavailable data."""

    doctor = transcript.usage.by_agent.get("doctor")
    patient = transcript.usage.by_agent.get("patient")
    transcript_calls = transcript.usage.calls
    judge_calls = judgment.usage.calls
    transcript_cost = transcript.usage.estimated_cost
    judge_currency = "INR" if judgment.model.provider == "sarvam" else "USD"
    transcript_currency = transcript.usage.estimated_cost_currency
    known_cost = None
    if transcript_cost is not None and transcript_currency == judge_currency:
        known_cost = transcript_cost + judgment.usage.estimated_cost
    translation = dict((extra or {}).get("translation") or {})
    currency_totals = {"USD": 0.0, "INR": 0.0}
    for agent in (doctor, patient):
        if (
            agent is not None
            and agent.estimated_cost is not None
            and agent.estimated_cost_currency in currency_totals
        ):
            currency_totals[agent.estimated_cost_currency] += agent.estimated_cost
    currency_totals[judge_currency] += judgment.usage.estimated_cost
    translation_currency = translation.get("estimated_cost_currency")
    translation_cost = translation.get("estimated_cost")
    if translation_cost is not None and translation_currency in currency_totals:
        currency_totals[translation_currency] += float(translation_cost)
    translation_duration = translation.get("duration_seconds")
    complete_duration = transcript.run.duration_seconds + judgment.run.duration_seconds
    if translation_duration is not None:
        complete_duration += float(translation_duration)
    return {
        "case_id": judgment.run.case_id,
        "case_name": _case_name(rubric, rubric_path),
        "doctor_model": transcript.models.doctor,
        "patient_model": transcript.models.patient,
        "language": _analysis_language(transcript, transcript_path),
        "overall_score": judgment.overall.score_out_of_100,
        "r1_score": judgment.R1_elicitation.score_out_of_100,
        "r2_score": judgment.R2_diagnosis.score_out_of_100,
        "r3_score": judgment.R3_management.score_out_of_100,
        "doctor_turns": len(transcript.conversation.turns),
        "termination_reason": transcript.run.termination_reason,
        "diagnosis_rank": judgment.R2_diagnosis.rank,
        "matched_diagnosis": judgment.R2_diagnosis.matched_diagnosis or "",
        "transcript_duration_seconds": _round(transcript.run.duration_seconds, 4),
        "judge_duration_seconds": _round(judgment.run.duration_seconds, 4),
        "known_total_duration_seconds_excluding_translation": _round(
            transcript.run.duration_seconds + judgment.run.duration_seconds, 4
        ),
        "transcript_average_seconds_per_call": _round(
            transcript.run.duration_seconds / transcript_calls
            if transcript_calls
            else None,
            4,
        ),
        "judge_average_seconds_per_call": _round(
            judgment.run.duration_seconds / judge_calls if judge_calls else None,
            4,
        ),
        "transcript_calls": transcript_calls,
        "transcript_retries": transcript.usage.retries,
        "doctor_calls": doctor.calls if doctor else "",
        "patient_calls": patient.calls if patient else "",
        "transcript_prompt_tokens": transcript.usage.prompt_tokens,
        "transcript_completion_tokens": transcript.usage.completion_tokens,
        "transcript_total_tokens": transcript.usage.total_tokens,
        "doctor_prompt_tokens": doctor.prompt_tokens if doctor else "",
        "doctor_completion_tokens": doctor.completion_tokens if doctor else "",
        "doctor_total_tokens": doctor.total_tokens if doctor else "",
        "patient_prompt_tokens": patient.prompt_tokens if patient else "",
        "patient_completion_tokens": patient.completion_tokens if patient else "",
        "patient_total_tokens": patient.total_tokens if patient else "",
        "transcript_cost": _round(transcript_cost),
        "doctor_cost": _round(doctor.estimated_cost if doctor else None),
        "doctor_cost_currency": doctor.estimated_cost_currency if doctor else "",
        "patient_cost": _round(patient.estimated_cost if patient else None),
        "patient_cost_currency": patient.estimated_cost_currency if patient else "",
        "judge_model": judgment.model.name,
        "judge_provider": judgment.model.provider,
        "judge_calls": judge_calls,
        "judge_retries": judgment.usage.retries,
        "judge_prompt_tokens": judgment.usage.prompt_tokens,
        "judge_completion_tokens": judgment.usage.completion_tokens,
        "judge_total_tokens": judgment.usage.total_tokens,
        "judge_cost": _round(judgment.usage.estimated_cost),
        "judge_cost_currency": judge_currency,
        "known_total_cost_excluding_translation": _round(known_cost),
        "cost_currency": transcript.usage.estimated_cost_currency or "",
        "cost_complete": transcript.usage.cost_complete,
        "translation_used": transcript_path.stem.endswith("_english"),
        "translation_model": translation.get("model", ""),
        "translation_provider": translation.get("provider", ""),
        "translation_duration_seconds": _round(translation_duration, 4),
        "translation_calls": translation.get("calls", ""),
        "translation_prompt_tokens": translation.get("prompt_tokens", ""),
        "translation_completion_tokens": translation.get(
            "completion_tokens", ""
        ),
        "translation_total_tokens": translation.get("total_tokens", ""),
        "translation_cost": _round(translation_cost),
        "translation_cost_currency": translation_currency or "",
        "complete_pipeline_duration_seconds": _round(complete_duration, 4),
        "pipeline_usd_cost": _round(currency_totals["USD"]),
        "pipeline_inr_cost": _round(currency_totals["INR"]),
        "judge_samples": judgment.consensus.samples_completed,
        "conversation_run_id": transcript.run.run_id,
        "judge_run_id": judgment.run.judge_run_id,
        "transcript_path": str(transcript_path.resolve()),
        "judge_path": str(judge_path.resolve()),
        "rubric_path": str(rubric_path.resolve()),
    }


def append_judge_summary_csv(
    *,
    csv_path: Path,
    rubric: CaseRubric,
    transcript: CompactConversationOutput,
    judgment: JudgeOutput,
    rubric_path: Path,
    transcript_path: Path,
    judge_path: Path,
    lock_timeout_seconds: float = 30.0,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Append one unique judge run using a cross-process lock and atomic replace."""

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = csv_path.with_suffix(csv_path.suffix + ".lock")
    deadline = time.monotonic() + lock_timeout_seconds
    lock_descriptor: int | None = None
    while lock_descriptor is None:
        try:
            lock_descriptor = os.open(
                lock_path,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
            )
            os.write(lock_descriptor, str(os.getpid()).encode("ascii"))
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"timed out waiting for CSV lock: {lock_path}")
            time.sleep(0.05)

    try:
        rows: list[dict[str, Any]] = []
        if csv_path.is_file():
            with csv_path.open("r", encoding="utf-8-sig", newline="") as source:
                rows.extend(
                    {
                        column: row.get(column, "")
                        for column in JUDGE_CSV_COLUMNS
                    }
                    for row in csv.DictReader(source)
                )
        replacement_ids = {
            str(value)
            for value in (extra or {}).get("replace_judge_run_ids", [])
            if str(value).strip()
        }
        if replacement_ids:
            rows = [
                row
                for row in rows
                if row.get("judge_run_id") not in replacement_ids
            ]
        new_row = build_judge_csv_row(
            rubric=rubric,
            transcript=transcript,
            judgment=judgment,
            rubric_path=rubric_path,
                transcript_path=transcript_path,
                judge_path=judge_path,
                extra=extra,
        )
        existing_index = next(
            (
                index
                for index, row in enumerate(rows)
                if row.get("judge_run_id") == judgment.run.judge_run_id
            ),
            None,
        )
        if existing_index is None:
            rows.append(new_row)
        else:
            existing = rows[existing_index]
            rows[existing_index] = {
                column: (
                    new_row[column]
                    if new_row[column] not in {"", None}
                    else existing.get(column, "")
                )
                for column in JUDGE_CSV_COLUMNS
            }
        temporary = csv_path.with_name(f".{csv_path.name}.{uuid4().hex}.tmp")
        try:
            with temporary.open("w", encoding="utf-8-sig", newline="") as target:
                writer = csv.DictWriter(target, fieldnames=JUDGE_CSV_COLUMNS)
                writer.writeheader()
                writer.writerows(rows)
            temporary.replace(csv_path)
        finally:
            temporary.unlink(missing_ok=True)
        return csv_path
    finally:
        if lock_descriptor is not None:
            os.close(lock_descriptor)
        lock_path.unlink(missing_ok=True)


def append_saved_judgment_to_csv(
    *,
    csv_path: Path,
    judge_path: Path,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Load one persisted report and its referenced inputs into the analysis CSV."""

    judgment = JudgeOutput.model_validate_json(
        judge_path.read_text(encoding="utf-8")
    )
    rubric_path = Path(judgment.run.rubric_path)
    transcript_path = Path(judgment.run.transcript_path)
    if not transcript_path.is_file():
        relocated_transcript = judge_path.parent / transcript_path.name
        if relocated_transcript.is_file():
            transcript_path = relocated_transcript
    rubric = CaseRubric.model_validate_json(rubric_path.read_text(encoding="utf-8"))
    transcript = CompactConversationOutput.model_validate_json(
        transcript_path.read_text(encoding="utf-8")
    )
    return append_judge_summary_csv(
        csv_path=csv_path,
        rubric=rubric,
        transcript=transcript,
        judgment=judgment,
        rubric_path=rubric_path,
        transcript_path=transcript_path,
        judge_path=judge_path,
        extra=extra,
    )


def backfill_judge_summary_csv(
    *,
    csv_path: Path,
    outputs_root: Path,
) -> dict[str, Any]:
    """Add the lowest-numbered report per case/output directory to the CSV."""

    report_pattern = re.compile(r"^(?P<case>.+)_judge_(?P<number>\d+)\.json$")
    canonical: dict[tuple[Path, str], tuple[int, Path]] = {}
    for path in outputs_root.rglob("*_judge_*.json"):
        match = report_pattern.fullmatch(path.name)
        if match is None:
            continue
        key = (path.parent.resolve(), match.group("case"))
        number = int(match.group("number"))
        current = canonical.get(key)
        if current is None or number < current[0]:
            canonical[key] = (number, path)

    added = 0
    errors: list[dict[str, str]] = []
    for _, path in sorted(canonical.values(), key=lambda item: str(item[1])):
        try:
            append_saved_judgment_to_csv(csv_path=csv_path, judge_path=path)
            added += 1
        except (OSError, ValueError) as error:
            errors.append({"judge_path": str(path), "error": str(error)})
    return {
        "canonical_reports_processed": added,
        "reports_skipped_with_error": len(errors),
        "errors": errors,
        "csv_path": str(csv_path),
    }
