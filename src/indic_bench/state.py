"""Shared state records used by both agents and the future orchestrator."""

from __future__ import annotations

from dataclasses import dataclass

from indic_bench.schemas import DoctorQuestion, PatientResponse


@dataclass(frozen=True)
class ConversationExchange:
    """One answered doctor question with private patient audit metadata."""

    doctor: DoctorQuestion
    patient: PatientResponse
