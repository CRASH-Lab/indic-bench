"""Safe structured-output validation and narrowly scoped JSON recovery."""

from __future__ import annotations

import json
from typing import Any

from pydantic import TypeAdapter, ValidationError


class StructuredValidationFailure(ValueError):
    """No schema-valid JSON value could be obtained from model text."""


def validate_or_recover(adapter: TypeAdapter[Any], content: str) -> tuple[Any, bool]:
    """Validate raw JSON or recover exactly one embedded schema-valid JSON value."""

    try:
        return adapter.validate_json(content), False
    except (ValidationError, json.JSONDecodeError) as direct_error:
        decoder = json.JSONDecoder()
        recovered: list[Any] = []
        for index, character in enumerate(content):
            if character not in "[{":
                continue
            try:
                _, end = decoder.raw_decode(content[index:])
                candidate = content[index : index + end]
                value = adapter.validate_json(candidate)
            except (ValidationError, json.JSONDecodeError):
                continue
            recovered.append(value)
        if len(recovered) == 1:
            return recovered[0], True
        raise StructuredValidationFailure(str(direct_error)) from direct_error


def safe_preview(content: str, limit: int = 200) -> str:
    """Return a single-line bounded preview suitable for a saved audit record."""

    normalized = " ".join(content.split())
    return normalized[:limit]


def corrective_instruction(error_category: str, details: str | None = None) -> str:
    if error_category == "max_tokens":
        instruction = (
            "The previous response was truncated. Return a shorter complete JSON "
            "object that satisfies the requested schema. Output JSON only."
        )
    else:
        instruction = (
            "The previous response was rejected because it was not one complete JSON "
            "object matching the requested schema. Return only the required JSON object "
            "with every required key. Do not add Markdown, a preamble, or commentary."
        )
    if details:
        instruction += f" Validation feedback: {safe_preview(details, 400)}"
    return instruction
