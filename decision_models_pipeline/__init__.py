"""Jev (TypeSafe) decisions-based judge for the Indic Bench scoring pipeline.

Jev is served by OpenRouter through a separate "alpha Decisions" endpoint
(``POST /api/alpha/decisions``), not the regular chat-completions API. It
takes a shared ``state`` plus a map of small typed questions and returns a
typed, probability-scored answer per question instead of free-form text:

- ``noul``   -- yes/no, returns a 0.0-1.0 probability. Used here for every
               R1 (elicitation) and R3 (management) rubric: "was this rubric
               satisfied, yes or no" is exactly a noul question, and the
               judge's binary "award the weight or award nothing" rule falls
               out of a probability threshold instead of prompted JSON.
- ``choice`` -- pick one of several named options, with a probability per
               option. Used here once per case for R2 (diagnosis matching):
               the options are the Doctor's own five ranked diagnoses (plus
               "none"), so Jev only ever returns one of the six ranks the
               rubric already fixes a score for.

Scoring is phased: R1, R2 and
R3 are each asked against their own ``state`` built from
``prompts/judge.md`` (see ``mapping.py``). ``pipeline.py`` turns a saved
transcript + rubric into the same ``JudgeOutput`` artifact the rest of the
pipeline produces; ``run_judge.py`` is the CLI. See ``README.md``.
"""

from __future__ import annotations

from decision_models_pipeline.config import JevConfig, JevConfigurationError, load_jev_config
from decision_models_pipeline.jev_client import JevClient, JevError
from decision_models_pipeline.pipeline import JevJudgePipeline, SavedJevJudgment

__all__ = [
    "JevClient",
    "JevConfig",
    "JevConfigurationError",
    "JevError",
    "JevJudgePipeline",
    "SavedJevJudgment",
    "load_jev_config",
]
