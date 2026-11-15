"""Discovery and durable state for sequential multilingual benchmark batches."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import ValidationError

from indic_bench.schemas import CaseRubric, PatientCase


LANGUAGES = ("English", "Bengali", "Hindi", "Kannada", "Malayalam", "Tamil")
LANGUAGE_FILENAME_ALIASES = {
    "English": ("english",),
    "Bengali": ("bengali",),
    "Hindi": ("hindi",),
    "Kannada": ("kannada",),
    "Malayalam": ("malayalam", "mal"),
    "Tamil": ("tamil",),
}


class BatchInputError(ValueError):
    """The requested batch directory is incomplete or ambiguous."""


@dataclass(frozen=True)
class BatchCaseFiles:
    case_id: str
    case_name: str
    case_dir: Path
    rubric_path: Path
    patient_paths: dict[str, Path]


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise BatchInputError(f"unable to load JSON at {path}: {error}") from error


def discover_batch_case(batch_dir: Path, case_id: str) -> BatchCaseFiles:
    """Find and validate exactly six language cases and one matching rubric."""

    if not batch_dir.is_dir():
        raise BatchInputError(f"batch directory does not exist: {batch_dir}")
    matching_dirs = [
        path
        for path in batch_dir.iterdir()
        if path.is_dir()
        and re.match(
            rf"^{re.escape(case_id)}(?:[\s_-]|$)",
            path.name,
            flags=re.IGNORECASE,
        )
    ]
    if len(matching_dirs) != 1:
        raise BatchInputError(
            f"expected exactly one directory for {case_id} in {batch_dir}; "
            f"found {len(matching_dirs)}"
        )
    case_dir = matching_dirs[0]
    json_paths = sorted(case_dir.glob("*.json"))
    rubric_paths = [path for path in json_paths if "rubric" in path.stem.casefold()]
    if len(rubric_paths) != 1:
        raise BatchInputError(
            f"expected exactly one rubric JSON in {case_dir}; found {len(rubric_paths)}"
        )
    rubric_path = rubric_paths[0]
    try:
        rubric = CaseRubric.model_validate(_load_json(rubric_path))
    except ValidationError as error:
        raise BatchInputError(f"invalid rubric {rubric_path}: {error}") from error
    if rubric.case_id != case_id:
        raise BatchInputError(
            f"rubric case_id {rubric.case_id!r} does not match {case_id!r}"
        )

    patient_candidates = [path for path in json_paths if path != rubric_path]
    patient_paths: dict[str, Path] = {}
    for language in LANGUAGES:
        aliases = LANGUAGE_FILENAME_ALIASES[language]
        matches = [
            path
            for path in patient_candidates
            if any(
                re.search(
                    rf"(?:^|[\s_-]){re.escape(alias)}(?:[\s_-]|$)",
                    path.stem,
                    flags=re.IGNORECASE,
                )
                for alias in aliases
            )
        ]
        if len(matches) != 1:
            raise BatchInputError(
                f"expected exactly one {language} patient JSON in {case_dir}; "
                f"found {len(matches)}"
            )
        path = matches[0]
        try:
            patient = PatientCase.model_validate(_load_json(path))
        except ValidationError as error:
            raise BatchInputError(f"invalid patient case {path}: {error}") from error
        if patient.case_id != case_id:
            raise BatchInputError(
                f"patient case_id {patient.case_id!r} in {path.name} does not "
                f"match {case_id!r}"
            )
        patient_paths[language] = path

    case_name = re.sub(
        rf"^{re.escape(case_id)}(?:[\s_-]+)",
        "",
        case_dir.name,
        flags=re.IGNORECASE,
    ).strip()
    return BatchCaseFiles(
        case_id=case_id,
        case_name=case_name or case_id,
        case_dir=case_dir,
        rubric_path=rubric_path,
        patient_paths=patient_paths,
    )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class BatchManifest:
    """Atomic, resumable state for every model/language pipeline job."""

    def __init__(self, path: Path, data: dict[str, Any]) -> None:
        self.path = path
        self.data = data

    @classmethod
    def load_or_create(
        cls,
        *,
        path: Path,
        case: BatchCaseFiles,
        profiles: list[dict[str, Any]],
        output_root: Path,
    ) -> BatchManifest:
        profile_identity = [
            {
                "profile_id": profile["profile_id"],
                "display_name": profile["display_name"],
                "provider": profile["provider"],
                "model": profile["model"],
            }
            for profile in profiles
        ]
        if path.is_file():
            data = _load_json(path)
            if data.get("case_id") != case.case_id:
                raise BatchInputError("existing manifest belongs to a different case")
            if data.get("doctor_profiles") != profile_identity:
                raise BatchInputError(
                    "existing manifest Doctor profiles differ from batch configuration"
                )
            for job in data.get("jobs", []):
                job.setdefault("attempt_history", [])
            return cls(path, data)

        jobs = []
        for profile in profile_identity:
            for language in LANGUAGES:
                job_dir = output_root / case.case_id / profile["profile_id"] / language.casefold()
                jobs.append(
                    {
                        "profile_id": profile["profile_id"],
                        "provider": profile["provider"],
                        "model": profile["model"],
                        "language": language,
                        "patient_path": str(case.patient_paths[language].resolve()),
                        "output_dir": str(job_dir.resolve()),
                        "status": "pending",
                        "attempts": 0,
                        "attempt_history": [],
                        "started_at": None,
                        "completed_at": None,
                        "consultation": None,
                        "judgment": None,
                        "error": None,
                    }
                )
        created = _now()
        manifest = cls(
            path,
            {
                "schema_version": "1.0",
                "batch_run_id": uuid4().hex,
                "case_id": case.case_id,
                "case_name": case.case_name,
                "input_dir": str(case.case_dir.resolve()),
                "rubric_path": str(case.rubric_path.resolve()),
                "output_root": str(output_root.resolve()),
                "status": "pending",
                "created_at": created,
                "updated_at": created,
                "doctor_profiles": profile_identity,
                "jobs": jobs,
            },
        )
        manifest.save()
        return manifest

    def job(self, profile_id: str, language: str) -> dict[str, Any]:
        return next(
            job
            for job in self.data["jobs"]
            if job["profile_id"] == profile_id and job["language"] == language
        )

    def start_job(self, job: dict[str, Any]) -> None:
        job.update(
            status="running",
            attempts=int(job.get("attempts") or 0) + 1,
            started_at=_now(),
            completed_at=None,
            error=None,
        )
        self.data["status"] = "running"
        self.save()

    def recover_interrupted_jobs(self) -> int:
        """Convert orphaned running jobs into resumable audited failures."""

        recovered = 0
        for job in self.data["jobs"]:
            if job.get("status") != "running":
                continue
            completed_at = _now()
            error = "InterruptedError: previous batch process ended during this job"
            job.setdefault("attempt_history", []).append(
                {
                    "attempt": job.get("attempts", 0),
                    "status": "failed",
                    "started_at": job.get("started_at"),
                    "completed_at": completed_at,
                    "consultation": job.get("consultation"),
                    "judgment": job.get("judgment"),
                    "error": error,
                }
            )
            job.update(
                status="failed",
                completed_at=completed_at,
                error=error,
            )
            recovered += 1
        if recovered:
            self._refresh_status()
            self.save()
        return recovered

    def finish_job(
        self,
        job: dict[str, Any],
        *,
        consultation: dict[str, Any] | None,
        judgment: dict[str, Any] | None,
        error: str | None,
    ) -> None:
        completed_at = _now()
        job.setdefault("attempt_history", []).append(
            {
                "attempt": job["attempts"],
                "status": "completed" if error is None else "failed",
                "started_at": job.get("started_at"),
                "completed_at": completed_at,
                "consultation": consultation,
                "judgment": judgment,
                "error": error,
            }
        )
        job["consultation"] = consultation
        job["judgment"] = judgment
        job["error"] = error
        job["status"] = "completed" if error is None else "failed"
        job["completed_at"] = completed_at
        self._refresh_status()
        self.save()

    def _refresh_status(self) -> None:
        statuses = {job["status"] for job in self.data["jobs"]}
        if statuses == {"completed"}:
            status = "completed"
        elif "running" in statuses:
            status = "running"
        elif "failed" in statuses:
            status = "partial_failure"
        else:
            status = "pending"
        self.data["status"] = status

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data["updated_at"] = _now()
        temporary = self.path.with_name(f".{self.path.name}.tmp")
        temporary.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(self.path)


class BatchRunLock:
    """Prevent two commands from generating the same batch jobs concurrently."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._descriptor: int | None = None

    def __enter__(self) -> BatchRunLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(2):
            try:
                self._descriptor = os.open(
                    self.path,
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                )
                break
            except FileExistsError as error:
                if attempt == 0 and self._remove_stale_lock():
                    continue
                raise BatchInputError(
                    f"batch lock already exists at {self.path}; "
                    "another batch may be active"
                ) from error
        if self._descriptor is None:
            raise BatchInputError(f"unable to acquire batch lock at {self.path}")
        os.write(self._descriptor, str(os.getpid()).encode("ascii"))
        return self

    def _remove_stale_lock(self) -> bool:
        try:
            owner_text = self.path.read_text(encoding="ascii").strip()
            owner_pid = int(owner_text)
        except (OSError, ValueError):
            return False
        if owner_pid == os.getpid() or self._process_is_running(owner_pid):
            return False
        try:
            self.path.unlink()
        except OSError:
            return False
        return True

    @staticmethod
    def _process_is_running(process_id: int) -> bool:
        try:
            os.kill(process_id, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False
        return True

    def __exit__(self, *_: object) -> None:
        if self._descriptor is not None:
            os.close(self._descriptor)
            self._descriptor = None
        self.path.unlink(missing_ok=True)
