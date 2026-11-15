"""Provider-neutral interfaces shared by conversation agents."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from indic_bench.schemas import AgentModelConfig


ChatMessage = dict[str, str]


class StructuredCompletionProvider(Protocol):
    """The model operation required by both agents."""

    async def complete_structured(
        self,
        *,
        settings: AgentModelConfig,
        messages: Sequence[Mapping[str, str]],
        output_type: Any,
        schema_name: str,
        strict_schema: bool = True,
    ) -> Any:
        """Return an object exposing validated output and completion metadata."""


class AgentProtocolError(RuntimeError):
    """An agent result violated a lifecycle rule outside the JSON schema."""
