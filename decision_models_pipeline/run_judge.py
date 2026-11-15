"""CLI: score saved transcripts with phased Jev (``~typesafe/jev-latest``).

Configuration: ``prompts/judge.md``,
three per-axis phases, 3 majority-voted samples, 12 questions per request,
noul threshold 0.5, R2 confidence gate 0.6. Run from the repository root
inside the project's virtual env:

One transcript:

    python -m decision_models_pipeline.run_judge \\
        --transcript outputs/D-006/gemini-3.1-pro/hindi/D-006_1_english.json \\
        --rubric path/to/D-006-rubric.json \\
        --output-dir decision_models_pipeline/outputs/D-006/gemini-3.1-pro/hindi

Every doctor model x language under one case (``{case-dir}/{model}/{language}/``):

    python -m decision_models_pipeline.run_judge \\
        --case-dir outputs/D-006 \\
        --rubric path/to/D-006-rubric.json

Batch mode scores ``{case}_1_english.json`` for non-English languages (the
English translation); pass ``--native``
to score ``{case}_1.json`` instead.
Languages that already have a ``{case}_judge_N.json`` are skipped, so an
interrupted batch can simply be rerun.

Add ``--dry-run`` to print each phase's ``state`` and batched ``questions``
exactly as Jev would receive them -- no API key or network call needed.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from indic_bench.config import ConfigurationError, load_case_rubric, load_compact_transcript
from indic_bench.judge import JudgeValidationError

from decision_models_pipeline.config import (
    DEFAULT_MAX_QUESTIONS_PER_REQUEST,
    DEFAULT_MODEL,
    JevConfig,
    JevConfigurationError,
    load_jev_config,
)
from decision_models_pipeline.jev_client import JevClient, JevError
from decision_models_pipeline.mapping import (
    PHASE_AXES,
    JevMappingError,
    batch_questions,
    build_phase_contexts,
)
from decision_models_pipeline.pipeline import JevJudgePipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JUDGE_PROMPT = Path("prompts/judge.md")
DEFAULT_OUTPUT_ROOT = Path("decision_models_pipeline/outputs")


@dataclass(frozen=True)
class Job:
    label: str
    transcript_path: Path
    output_dir: Path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="decision-model-judge")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--transcript", help="one saved compact consultation JSON to score")
    source.add_argument(
        "--case-dir",
        help="case folder laid out as {model}/{language}/{case}_1*.json; scores every one",
    )
    parser.add_argument("--rubric", required=True, help="case-specific R1/R2/R3 rubric JSON")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="single-transcript mode: directory for numbered judge reports "
        "(default: <output-root>/<case>/<model>/<language>)",
    )
    parser.add_argument(
        "--output-root",
        default=str(DEFAULT_OUTPUT_ROOT),
        help="root for judge reports, laid out as <case>/<model>/<language>",
    )
    parser.add_argument(
        "--summary-csv",
        default=None,
        help="judge summary CSV (default: <output-root>/judge_results.csv)",
    )
    parser.add_argument(
        "--native",
        action="store_true",
        help="batch mode: score native-language transcripts instead of English translations",
    )
    parser.add_argument("--project-root", default=None, help="repository root")
    parser.add_argument(
        "--judge-prompt",
        default=str(DEFAULT_JUDGE_PROMPT),
        help="judge prompt the phase texts are parsed from (default: prompts/judge.md)",
    )
    parser.add_argument("--model", default=None, help=f"Jev model id (default: {DEFAULT_MODEL})")
    parser.add_argument(
        "--samples", type=int, default=None, help="odd number of majority-voted passes (default: 3)"
    )
    parser.add_argument(
        "--max-questions-per-request",
        type=int,
        default=None,
        help=f"questions per Decisions call (default: {DEFAULT_MAX_QUESTIONS_PER_REQUEST})",
    )
    parser.add_argument(
        "--noul-threshold",
        type=float,
        default=None,
        help="minimum noul probability to award a rubric's weight (default: 0.5)",
    )
    parser.add_argument(
        "--r2-min-confidence",
        type=float,
        default=None,
        help="discard an R2 match below this confidence (default: 0.6; 0 disables)",
    )
    parser.add_argument(
        "--env-path", default=".env", help="dotenv file with OPENROUTER_API_KEY (or JEV_API_KEY)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print every phase's state and questions payload, then exit (no API call)",
    )
    return parser


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _prompt_provenance(path: Path) -> dict[str, str]:
    # The saved JudgeOutput has no prompt field, so surface it in the CLI summary.
    return {
        "judge_prompt": str(path),
        "judge_prompt_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _single_job(args: argparse.Namespace, root: Path, case_id: str) -> Job:
    transcript_path = _resolve(root, args.transcript)
    if args.output_dir:
        output_dir = _resolve(root, args.output_dir)
    else:
        language_dir = transcript_path.parent
        output_dir = (
            _resolve(root, args.output_root)
            / case_id
            / language_dir.parent.name
            / language_dir.name
        )
    return Job(label=str(transcript_path), transcript_path=transcript_path, output_dir=output_dir)


def _discover_jobs(args: argparse.Namespace, root: Path, case_id: str) -> list[Job]:
    case_dir = _resolve(root, args.case_dir)
    output_root = _resolve(root, args.output_root)
    jobs: list[Job] = []
    for language_dir in sorted(path for path in case_dir.glob("*/*") if path.is_dir()):
        model, language = language_dir.parent.name, language_dir.name
        name = (
            f"{case_id}_1.json"
            if args.native or language == "english"
            else f"{case_id}_1_english.json"
        )
        transcript_path = language_dir / name
        if not transcript_path.is_file():
            print(f"skip {model}/{language}: no {name}", file=sys.stderr)
            continue
        jobs.append(
            Job(
                label=f"{case_id}/{model}/{language}",
                transcript_path=transcript_path,
                output_dir=output_root / case_id / model / language,
            )
        )
    if not jobs:
        raise ValueError(f"no transcripts found under {case_dir}")
    return jobs


def _dry_run(args: argparse.Namespace, root: Path, jobs: list[Job]) -> dict[str, object]:
    prompt_path = _resolve(root, args.judge_prompt)
    rubric = load_case_rubric(_resolve(root, args.rubric))
    job = jobs[0]
    contexts = build_phase_contexts(
        rubric=rubric,
        transcript=load_compact_transcript(job.transcript_path),
        prompt_path=prompt_path,
    )
    max_questions = args.max_questions_per_request or DEFAULT_MAX_QUESTIONS_PER_REQUEST
    return {
        "model": args.model or DEFAULT_MODEL,
        **_prompt_provenance(prompt_path),
        "transcript": str(job.transcript_path),
        "jobs": [item.label for item in jobs],
        "phases": {
            axis: {
                "state": contexts[axis].state,
                "request_batches": [
                    {"questions": batch}
                    for batch in batch_questions(
                        contexts[axis], max_questions_per_request=max_questions
                    )
                ],
            }
            for axis in PHASE_AXES
        },
    }


def _already_judged(job: Job, case_id: str) -> bool:
    return job.output_dir.is_dir() and any(job.output_dir.glob(f"{case_id}_judge_*.json"))


async def _run(
    args: argparse.Namespace, root: Path, jobs: list[Job], *, skip_existing: bool
) -> dict[str, object]:
    prompt_path = _resolve(root, args.judge_prompt)
    rubric_path = _resolve(root, args.rubric)
    rubric = load_case_rubric(rubric_path)
    jev_config: JevConfig = load_jev_config(
        project_root=root,
        env_path=args.env_path,
        model=args.model,
        samples=args.samples,
        max_questions_per_request=args.max_questions_per_request,
        noul_threshold=args.noul_threshold,
        r2_min_confidence=args.r2_min_confidence,
    )
    summary_csv = _resolve(
        root, args.summary_csv or Path(args.output_root) / "judge_results.csv"
    )

    results: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    skipped: list[str] = []
    async with JevClient(
        api_key=jev_config.api_key,
        base_url=jev_config.base_url,
        decisions_path=jev_config.decisions_path,
        auth_scheme=jev_config.auth_scheme,
        extra_body=jev_config.extra_body,
        timeout_seconds=jev_config.timeout_seconds,
        max_retries=jev_config.max_retries,
        retry_base_seconds=jev_config.retry_base_seconds,
        retry_max_seconds=jev_config.retry_max_seconds,
    ) as client:
        for index, job in enumerate(jobs, start=1):
            if skip_existing and _already_judged(job, rubric.case_id):
                skipped.append(job.label)
                print(f"[{index}/{len(jobs)}] skip {job.label}: already judged", file=sys.stderr)
                continue
            try:
                saved = await JevJudgePipeline(
                    client=client,
                    config=jev_config,
                    output_dir=job.output_dir,
                    judge_prompt_path=prompt_path,
                    summary_csv_path=summary_csv,
                ).run(
                    rubric=rubric,
                    transcript=load_compact_transcript(job.transcript_path),
                    rubric_path=rubric_path,
                    transcript_path=job.transcript_path,
                )
            except (ConfigurationError, JevMappingError, JevError, JudgeValidationError, ValueError) as error:
                if not skip_existing:
                    raise
                failures.append({"job": job.label, "error": f"{type(error).__name__}: {error}"})
                print(f"[{index}/{len(jobs)}] FAILED {job.label}: {error}", file=sys.stderr)
                continue
            result = saved.result
            print(
                f"[{index}/{len(jobs)}] {job.label}: overall={result.overall.score_out_of_100} "
                f"R1={result.R1_elicitation.score_out_of_100} "
                f"R2={result.R2_diagnosis.score_out_of_100} "
                f"R3={result.R3_management.score_out_of_100}",
                file=sys.stderr,
            )
            results.append(
                {
                    "job": job.label,
                    "transcript_path": str(job.transcript_path),
                    "scores": {
                        "R1": result.R1_elicitation.score_out_of_100,
                        "R2": result.R2_diagnosis.score_out_of_100,
                        "R3": result.R3_management.score_out_of_100,
                        "overall": result.overall.score_out_of_100,
                    },
                    "R2_match": {
                        "matched_diagnosis": result.R2_diagnosis.matched_diagnosis,
                        "rank": result.R2_diagnosis.rank,
                        "rank_votes": result.R2_diagnosis.rank_votes,
                    },
                    "consensus": result.consensus.model_dump(),
                    "usage": result.usage.model_dump(),
                    "output_path": str(saved.path),
                    "summary_csv_error": saved.summary_csv_error,
                    "borderline_rubrics": list(saved.borderline_rubric_ids),
                }
            )

    return {
        "status": "completed" if not failures else "completed_with_failures",
        "model": jev_config.model,
        **_prompt_provenance(prompt_path),
        "rubric_path": str(rubric_path),
        "samples": jev_config.samples,
        "summary_csv_path": str(summary_csv),
        "completed": len(results),
        "skipped": skipped,
        "failures": failures,
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    root = Path(args.project_root).resolve() if args.project_root else PROJECT_ROOT
    try:
        case_id = load_case_rubric(_resolve(root, args.rubric)).case_id
        jobs = (
            _discover_jobs(args, root, case_id)
            if args.case_dir
            else [_single_job(args, root, case_id)]
        )
        if args.dry_run:
            summary = _dry_run(args, root, jobs)
        else:
            summary = asyncio.run(_run(args, root, jobs, skip_existing=bool(args.case_dir)))
    except (
        ConfigurationError,
        JevConfigurationError,
        JevMappingError,
        JevError,
        JudgeValidationError,
        ValueError,
    ) as error:
        print(f"Jev judge error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2))
    return 0 if not summary.get("failures") else 2


if __name__ == "__main__":
    raise SystemExit(main())
