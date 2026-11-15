"""Discovery, ordering, locking, and orchestration tests for batch runs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import pytest

from indic_bench.batch import (
    LANGUAGES,
    BatchInputError,
    BatchManifest,
    BatchRunLock,
    discover_batch_case,
)
from indic_bench.config import PROJECT_ROOT, load_batch_models_config
from indic_bench import main as main_module
from indic_bench.schemas import (
    CompactConversation,
    CompactConversationOutput,
    CompactConversationTurn,
    CompactFinalResponse,
    CompactModelSummary,
    CompactRunSummary,
    CompactUsageSummary,
)
from indic_bench.validation.conversation import compact_transcript_quality_issues


SAMPLE_PATIENT = PROJECT_ROOT / "examples" / "patient_cases" / "D001_CASE_001.json"
SAMPLE_RUBRIC = {
    "schema_version": "1.0",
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
                    "text": "Recommends the indicated treatment.",
                    "axis_code": "R3_MANAGEMENT",
                    "weight": 2,
                    "order": 1,
                }
            ],
        },
    ],
}


def _write_case(batch_dir: Path, case_id: str, folder: str, suffixes: list[str]) -> None:
    """Write a synthetic batch case: one patient JSON per language plus a rubric."""

    case_dir = batch_dir / folder
    case_dir.mkdir(parents=True)
    patient = json.loads(SAMPLE_PATIENT.read_text(encoding="utf-8"))
    patient["case_id"] = case_id
    for suffix in suffixes:
        (case_dir / f"{case_id}-patient-{suffix}.json").write_text(
            json.dumps(patient), encoding="utf-8"
        )
    (case_dir / f"{case_id}-rubric.json").write_text(
        json.dumps({**SAMPLE_RUBRIC, "case_id": case_id}), encoding="utf-8"
    )


@pytest.fixture
def input_root(tmp_path: Path) -> Path:
    """A batch input folder shaped like the study's, built from synthetic data."""

    root = tmp_path / "inputs"
    _write_case(
        root,
        "D-006",
        "D-006 Handigodu Disease",
        ["english", "hindi", "bengali", "kannada", "malayalam", "tamil"],
    )
    _write_case(
        root,
        "D-020",
        "D-020 Tropical Eosinophilia",
        ["english", "hindi", "bengali", "kannada", "mal", "tamil"],
    )
    return root


def test_discovers_exact_six_language_d006_contract(input_root: Path) -> None:
    case = discover_batch_case(input_root, "D-006")

    assert case.case_name == "Handigodu Disease"
    assert tuple(case.patient_paths) == LANGUAGES
    assert case.rubric_path.name == "D-006-rubric.json"
    assert all(path.is_file() for path in case.patient_paths.values())


def test_discovers_delimited_mal_alias_for_malayalam(input_root: Path) -> None:
    case = discover_batch_case(input_root, "D-020")

    assert case.patient_paths["Malayalam"].name == "D-020-patient-mal.json"


def test_batch_profiles_are_ordered_and_use_supported_sarvam_successor() -> None:
    profiles = load_batch_models_config(PROJECT_ROOT / "config" / "batch_models.yaml")

    assert [profile.profile_id for profile in profiles.doctor_models] == [
        "gemini-3.1-pro",
        "gpt-5.6-sol",
        "sarvam-105b",
    ]
    assert [profile.provider for profile in profiles.doctor_models] == [
        "gemini",
        "openrouter",
        "sarvam",
    ]


def test_compact_artifact_audit_rejects_control_characters_and_repetition() -> None:
    transcript = CompactConversationOutput(
        run=CompactRunSummary(
            run_id="run-1",
            case_id="CASE-1",
            target_language="English",
            status="completed",
            termination_reason="doctor_finished",
            duration_seconds=1,
        ),
        models=CompactModelSummary(doctor="doctor", patient="patient"),
        conversation=CompactConversation(
            initial_message="I feel unwell.",
            turns=[
                CompactConversationTurn(
                    turn=1,
                    doctor="First question?",
                    patient="First answer.",
                    source_topics=["topic"],
                ),
                CompactConversationTurn(
                    turn=2,
                    doctor="Second question?",
                    patient="Second answer.",
                    source_topics=["topic"],
                ),
            ],
        ),
        final_response=CompactFinalResponse(
            diagnosis_top_5={
                "1": "One",
                "2": "Two",
                "3": "Three",
                "4": "Four",
                "5": "Five",
            },
            clinical_support="Visible history supports the listed differential.",
            management=["Arrange clinical assessment."],
        ),
        usage=CompactUsageSummary(
            calls=0,
            retries=0,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
        ),
    )
    damaged = transcript.model_copy(deep=True)
    damaged.conversation.turns[0].doctor = "\x95 unreadable?"
    damaged.conversation.turns[1].doctor = damaged.conversation.turns[0].doctor

    issues = compact_transcript_quality_issues(damaged)

    assert any("control characters" in issue for issue in issues)
    assert any("exact repetition" in issue for issue in issues)


def test_manifest_has_model_major_language_minor_order(
    tmp_path: Path, input_root: Path
) -> None:
    case = discover_batch_case(input_root, "D-006")
    profiles = load_batch_models_config(
        PROJECT_ROOT / "config" / "batch_models.yaml"
    ).doctor_models
    manifest = BatchManifest.load_or_create(
        path=tmp_path / "D-006" / "batch_manifest.json",
        case=case,
        profiles=[profile.model_dump() for profile in profiles],
        output_root=tmp_path,
    )

    assert len(manifest.data["jobs"]) == 18
    assert all(job["attempt_history"] == [] for job in manifest.data["jobs"])
    assert [
        (job["profile_id"], job["language"])
        for job in manifest.data["jobs"]
    ] == [
        (profile.profile_id, language)
        for profile in profiles
        for language in LANGUAGES
    ]


def test_manifest_recovers_orphaned_running_job_as_failed(
    tmp_path: Path, input_root: Path
) -> None:
    case = discover_batch_case(input_root, "D-006")
    profiles = load_batch_models_config(
        PROJECT_ROOT / "config" / "batch_models.yaml"
    ).doctor_models
    manifest = BatchManifest.load_or_create(
        path=tmp_path / "D-006" / "batch_manifest.json",
        case=case,
        profiles=[profile.model_dump() for profile in profiles],
        output_root=tmp_path,
    )
    job = manifest.data["jobs"][0]
    manifest.start_job(job)

    assert manifest.recover_interrupted_jobs() == 1
    assert job["status"] == "failed"
    assert job["attempt_history"][-1]["status"] == "failed"
    assert "previous batch process ended" in job["error"]


def test_batch_lock_rejects_a_second_runner(tmp_path: Path) -> None:
    lock_path = tmp_path / ".batch-run.lock"
    with BatchRunLock(lock_path):
        with pytest.raises(BatchInputError, match="already exists"):
            with BatchRunLock(lock_path):
                pass
    assert not lock_path.exists()


def test_batch_lock_reclaims_stale_process_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock_path = tmp_path / ".batch-run.lock"
    lock_path.write_text("999999", encoding="ascii")
    monkeypatch.setattr(
        BatchRunLock,
        "_process_is_running",
        staticmethod(lambda _: False),
    )

    with BatchRunLock(lock_path):
        assert lock_path.read_text(encoding="ascii") == str(os.getpid())

    assert not lock_path.exists()


@pytest.mark.asyncio
async def test_batch_runs_consult_then_judge_for_every_job(
    tmp_path: Path,
    input_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    events: list[tuple[str, str, str]] = []

    async def fake_preflight(**_: Any) -> dict[str, Any]:
        return {"status": "ready"}

    async def fake_consultation(args: argparse.Namespace) -> dict[str, Any]:
        profile_id = args.doctor_profile.profile_id
        events.append(("consult", profile_id, args.language))
        source = Path(args.output_dir) / "D-006_1.json"
        translated = (
            Path(args.output_dir) / "D-006_1_english.json"
            if args.language != "English"
            else None
        )
        return {
            "status": "completed",
            "output_path": str(source),
            "english_translation_path": str(translated) if translated else None,
            "translation": None,
        }

    async def fake_judge(args: argparse.Namespace) -> dict[str, Any]:
        profile_id = Path(args.output_dir).parent.name
        language = Path(args.output_dir).name.capitalize()
        events.append(("judge", profile_id, language))
        return {
            "status": "completed",
            "output_path": str(Path(args.output_dir) / "D-006_judge_1.json"),
            "summary_csv_error": None,
        }

    monkeypatch.setattr(main_module, "_batch_preflight", fake_preflight)
    monkeypatch.setattr(main_module, "_run_consultation", fake_consultation)
    monkeypatch.setattr(main_module, "_run_judge", fake_judge)

    result = await main_module._run_batch(
        argparse.Namespace(
            project_root=str(PROJECT_ROOT),
            batch_dir=str(input_root),
            case_id="D-006",
            output_root=str(tmp_path / "final_outputs"),
            models_config=str(PROJECT_ROOT / "config" / "batch_models.yaml"),
            retry_failed=False,
        )
    )

    expected = [
        (stage, profile, language)
        for profile in ("gemini-3.1-pro", "gpt-5.6-sol", "sarvam-105b")
        for language in LANGUAGES
        for stage in ("consult", "judge")
    ]
    assert events == expected
    assert result["status"] == "completed"
    assert result["completed_jobs"] == 18
    assert result["failed_jobs"] == 0
    progress = capsys.readouterr().err
    assert "case D-006: 18 jobs" in progress
    assert "[01/18] Gemini 3.1 Pro / English: generating consultation" in progress
    assert "[18/18] Sarvam 105B / Tamil: running judge" in progress
    assert "finished with status=completed; completed=18, failed=0" in progress
