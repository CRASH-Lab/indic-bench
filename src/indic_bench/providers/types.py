"""Provider-neutral completion, usage, and attempt-audit records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar


OutputType = TypeVar("OutputType")


class StructuredProviderError(RuntimeError):
    """Base error carrying any billable attempts completed before failure."""

    def __init__(self, message: str, *, attempts: tuple[GenerationAttempt, ...] = ()):
        super().__init__(message)
        self.attempts = attempts


@dataclass(frozen=True)
class UsageMetadata:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost: float | None = None
    reasoning_tokens: int | None = None
    cached_tokens: int | None = None


@dataclass(frozen=True)
class CompletionMetadata:
    generation_id: str
    requested_model: str
    resolved_model: str
    provider: str | None
    finish_reason: str | None
    usage: UsageMetadata


@dataclass(frozen=True)
class GenerationAttempt:
    """One model response attempt, whether rejected, recovered, or accepted."""

    metadata: CompletionMetadata | None
    accepted: bool
    recovered: bool = False
    error_category: str | None = None
    error_message: str | None = None
    raw_preview: str | None = None


@dataclass(frozen=True)
class StructuredCompletion(Generic[OutputType]):
    output: OutputType
    raw_content: str
    metadata: CompletionMetadata | None
    attempts: tuple[GenerationAttempt, ...] = ()
    # Backwards-compatible input for older scripted providers/tests.
    attempt_metadata: tuple[CompletionMetadata, ...] = ()

    @property
    def all_metadata(self) -> tuple[CompletionMetadata, ...]:
        return tuple(
            attempt.metadata
            for attempt in self.attempts
            if attempt.metadata is not None
        ) or self.attempt_metadata or ((self.metadata,) if self.metadata is not None else ())


@dataclass(frozen=True)
class ModelReadiness:
    model: str
    name: str
    supports_structured_outputs: bool
    prompt_price_per_token: str | None
    completion_price_per_token: str | None
