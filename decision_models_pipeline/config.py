"""Local configuration for the Jev (TypeSafe) decisions-based judge.

Jev is billed through the same OpenRouter account as the rest of this
project (it is one of OpenRouter's models, just served through a different
endpoint), so this reads the existing ``OPENROUTER_API_KEY`` by default.
Set ``JEV_API_KEY`` instead only if you want to use a different key just
for Jev calls.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import dotenv_values


DEFAULT_BASE_URL = "https://openrouter.ai/api"
# OpenRouter's endpoint and auth. Baseten serves the same Decisions contract
# directly: JEV_BASE_URL=https://inference.baseten.co,
# JEV_DECISIONS_PATH=/v1/systemone, JEV_AUTH_SCHEME=Api-Key.
DEFAULT_DECISIONS_PATH = "/alpha/decisions"
DEFAULT_AUTH_SCHEME = "Bearer"
# OpenRouter requires the "~" prefix for this rolling alias (confirmed against
# the live API: plain "typesafe/jev-latest" returns "Model ... does not
# exist"). The "~" marks a version-redirect alias rather than a pinned model
# id; a dated release is pinned without it. The paper reports Jev 1.14; the
# study's recorded runs called "~typesafe/jev-latest" (Nov 2026). New runs pin
# 1.14 so results do not drift with later Jev releases.
DEFAULT_MODEL = "typesafe/jev-1.14"
DEFAULT_MAX_QUESTIONS_PER_REQUEST = 12
DEFAULT_NOUL_THRESHOLD = 0.5
DEFAULT_SAMPLES = 3
# Validated against D-006 (Handigodu disease), all 6 languages, 4 repeated
# Decisions calls per language: every wrong R2 match Jev produced had
# confidence in [0.40, 0.57]; the one high-confidence wrong match seen
# (Bengali, 0.79, 1 of 4 draws) is a known residual risk 0.6 does not fully
# close -- see decision_models_pipeline/judge/D-006_scoring_analysis.md Finding 1 and its
# "R2 confidence-gate fix" addendum. 0.0 disables the gate entirely.
DEFAULT_R2_MIN_CONFIDENCE = 0.6


class JevConfigurationError(ValueError):
    """A Jev judge setting was missing or invalid."""


@dataclass(frozen=True)
class JevConfig:
    """Validated settings for one Jev Decisions run."""

    api_key: str
    base_url: str = DEFAULT_BASE_URL
    decisions_path: str = DEFAULT_DECISIONS_PATH
    auth_scheme: str = DEFAULT_AUTH_SCHEME
    model: str = DEFAULT_MODEL
    timeout_seconds: float = 60.0
    max_retries: int = 4
    retry_base_seconds: float = 5.0
    retry_max_seconds: float = 60.0
    max_questions_per_request: int = DEFAULT_MAX_QUESTIONS_PER_REQUEST
    noul_threshold: float = DEFAULT_NOUL_THRESHOLD
    samples: int = DEFAULT_SAMPLES
    r2_min_confidence: float = DEFAULT_R2_MIN_CONFIDENCE
    # Extra top-level request fields some Decisions servers accept, e.g. a
    # self-hosted Laya's {"max_len": 2048, "head_max_len": 512}. Empty for
    # Jev/OpenRouter, so their requests are unchanged.
    extra_body: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.api_key.strip():
            raise JevConfigurationError("a Jev/OpenRouter API key is required")
        if self.samples < 1 or self.samples % 2 == 0:
            raise JevConfigurationError(
                "samples must be a positive odd number for majority voting"
            )
        if self.max_questions_per_request < 1:
            raise JevConfigurationError(
                "max_questions_per_request must be at least 1"
            )
        if not 0.0 <= self.noul_threshold <= 1.0:
            raise JevConfigurationError("noul_threshold must be between 0 and 1")
        if not 0.0 <= self.r2_min_confidence <= 1.0:
            raise JevConfigurationError("r2_min_confidence must be between 0 and 1")
        reserved = {"model", "state", "questions"} & set(self.extra_body)
        if reserved:
            raise JevConfigurationError(
                f"extra_body must not override {sorted(reserved)}"
            )
        if self.timeout_seconds <= 0:
            raise JevConfigurationError("timeout_seconds must be positive")
        if self.retry_max_seconds < self.retry_base_seconds:
            raise JevConfigurationError(
                "retry_max_seconds must be greater than or equal to "
                "retry_base_seconds"
            )


def load_jev_config(
    *,
    project_root: str | Path | None = None,
    env_path: str | Path = ".env",
    environment: Mapping[str, str] | None = None,
    model: str | None = None,
    samples: int | None = None,
    max_questions_per_request: int | None = None,
    noul_threshold: float | None = None,
    r2_min_confidence: float | None = None,
) -> JevConfig:
    """Read credentials from ``.env``/the environment and build a JevConfig.

    Values explicitly present in ``environment`` (or the process
    environment) take precedence over values loaded from the ``.env`` file,
    matching ``indic_bench.config.load_application_config``.
    """

    root = Path(project_root).resolve() if project_root else Path.cwd()
    resolved_env_path = Path(env_path)
    if not resolved_env_path.is_absolute():
        resolved_env_path = root / resolved_env_path
    file_values: dict[str, str] = {}
    if resolved_env_path.exists():
        file_values = {
            key: value
            for key, value in dotenv_values(resolved_env_path).items()
            if value is not None
        }
    process_values = os.environ if environment is None else environment
    merged = {**file_values, **dict(process_values)}

    api_key = merged.get("JEV_API_KEY") or merged.get("OPENROUTER_API_KEY")
    if not api_key:
        raise JevConfigurationError(
            "JEV_API_KEY or OPENROUTER_API_KEY must be set to call the Jev "
            "Decisions API"
        )

    extra_body_text = merged.get("JEV_EXTRA_BODY")
    try:
        extra_body = json.loads(extra_body_text) if extra_body_text else {}
    except json.JSONDecodeError as error:
        raise JevConfigurationError(f"JEV_EXTRA_BODY is not valid JSON: {error}") from error
    if not isinstance(extra_body, dict):
        raise JevConfigurationError("JEV_EXTRA_BODY must be a JSON object")
    timeout_text = merged.get("JEV_TIMEOUT_SECONDS")

    return JevConfig(
        api_key=api_key,
        extra_body=extra_body,
        timeout_seconds=float(timeout_text) if timeout_text else 60.0,
        base_url=merged.get("JEV_BASE_URL") or DEFAULT_BASE_URL,
        decisions_path=merged.get("JEV_DECISIONS_PATH") or DEFAULT_DECISIONS_PATH,
        auth_scheme=merged.get("JEV_AUTH_SCHEME") or DEFAULT_AUTH_SCHEME,
        model=model or merged.get("JEV_MODEL") or DEFAULT_MODEL,
        max_questions_per_request=(
            max_questions_per_request or DEFAULT_MAX_QUESTIONS_PER_REQUEST
        ),
        noul_threshold=(
            noul_threshold if noul_threshold is not None else DEFAULT_NOUL_THRESHOLD
        ),
        samples=samples or DEFAULT_SAMPLES,
        r2_min_confidence=(
            r2_min_confidence
            if r2_min_confidence is not None
            else DEFAULT_R2_MIN_CONFIDENCE
        ),
    )
