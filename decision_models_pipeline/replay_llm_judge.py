"""Re-judge exactly the transcripts of an earlier Jev run with a chat LLM judge.

The LLM counterpart of ``replay_run``: the same job list (each case's
``input_manifest.json`` from ``jev1.14-english-v1``, every transcript and
rubric checked byte-for-byte against the recorded SHA-256), but each
transcript is scored by ``indic_bench.main judge`` with a judge config that
pins the model, temperature and prompt (``prompts/judge.md``, the rules
the decision models received). Jobs that already have a judge report are
skipped, so an interrupted run can be restarted with the same command.

Run from the repository root:

    python -m decision_models_pipeline.replay_llm_judge \
        --judge-config config/llm_judge_gemini-3.8-flash.yaml \
        --output-root results/judges/llm-gemini-3.8-flash-v3_2-english-v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from indic_bench.config import load_judge_config
from decision_models_pipeline.replay_run import (
    DEFAULT_CASES,
    DEFAULT_SOURCE_RUN,
    DEFAULT_TRANSCRIPTS,
    ROOT,
    _jobs,
    _rel,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(job: dict, args: argparse.Namespace, summary_csv: Path) -> tuple[str, int, str]:
    if any(job["output_dir"].glob(f"{job['case_id']}_judge_*.json")):
        return job["label"], 0, "skipped (already judged)"
    command = [sys.executable, "-m", "indic_bench.main", "judge",
               "--transcript", str(job["transcript"]), "--rubric", str(job["rubric"]),
               "--judge-config", str(args.judge_config), "--output-dir", str(job["output_dir"]),
               "--summary-csv", str(summary_csv)]
    # A failed job writes no report, so rerunning it from scratch is safe.
    for attempt in range(args.rate_limit_retries + 1):
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                encoding="utf-8")
        output = (result.stderr or "") + (result.stdout or "")
        if result.returncode == 0 or "429" not in output or attempt == args.rate_limit_retries:
            break
        print(f"    {job['label']}: rate limited, waiting {args.rate_limit_wait}s "
              f"(retry {attempt + 1}/{args.rate_limit_retries})", flush=True)
        time.sleep(args.rate_limit_wait)
    tail = output.strip().splitlines()[-1:] if result.returncode else ["ok"]
    return job["label"], result.returncode, tail[0] if tail else ""


def _cost_latency_summary(output_root: Path) -> dict:
    """Totals and per-transcript latency over every judge report in the run."""

    reports = [json.loads(path.read_text(encoding="utf-8"))
               for path in sorted(output_root.glob("D-*/*/*/*_judge_*.json"))]
    if not reports:
        return {"transcripts": 0}
    durations = sorted(report["run"]["duration_seconds"] for report in reports)
    usage = [report["usage"] for report in reports]
    calls = sum(item["calls"] for item in usage)

    def total(key: str) -> int:
        return sum(item.get(key, 0) for item in usage)

    return {
        "transcripts": len(reports),
        "model": reports[0]["model"],
        "cost_usd": round(sum(item["estimated_cost"] for item in usage), 6),
        "cost_usd_per_transcript": round(sum(item["estimated_cost"] for item in usage) / len(reports), 6),
        "calls": calls,
        "retries": total("retries"),
        "prompt_tokens": total("prompt_tokens"),
        "completion_tokens": total("completion_tokens"),
        "reasoning_tokens": total("reasoning_tokens"),
        "latency_seconds": {
            "total": round(sum(durations), 2),
            "mean_per_transcript": round(statistics.mean(durations), 2),
            "median_per_transcript": round(statistics.median(durations), 2),
            "p95_per_transcript": round(durations[min(len(durations) - 1, int(0.95 * len(durations)))], 2),
            "max_per_transcript": round(durations[-1], 2),
            "mean_per_call": round(sum(durations) / calls, 2) if calls else None,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--judge-config", required=True, type=Path,
                        help="judge YAML pinning model, temperature and prompt_path")
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--source-run", default=DEFAULT_SOURCE_RUN, type=Path)
    parser.add_argument("--inputs-dir", default=DEFAULT_TRANSCRIPTS, type=Path,
                        help="transcripts folder: <case>/<doctor>/<language>/")
    parser.add_argument("--cases-dir", default=DEFAULT_CASES, type=Path,
                        help="case folders holding rubric.json")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--rate-limit-retries", type=int, default=10,
                        help="times to rerun a transcript that failed with HTTP 429")
    parser.add_argument("--rate-limit-wait", type=int, default=60, help="seconds to wait before that rerun")
    args = parser.parse_args()

    if not args.judge_config.is_absolute():
        args.judge_config = ROOT / args.judge_config
    settings = load_judge_config(project_root=ROOT, config_path=args.judge_config,
                                 require_api_key=True).judge
    prompt_path = ROOT / settings.prompt_path
    output_root = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    summary_csv = output_root / "judge_results.csv"
    jobs = _jobs(args.source_run, args.inputs_dir, output_root, args.cases_dir)
    (output_root / "input_manifest.json").write_text(json.dumps({
        "judge_config": _rel(args.judge_config),
        "judge": settings.model_dump(mode="json"),
        "judge_prompt": _rel(prompt_path),
        "judge_prompt_sha256": _sha256(prompt_path),
        "source_run": _rel(args.source_run), "selected": len(jobs),
        "jobs": [{"job": j["label"], "transcript": _rel(j["transcript"]), "rubric": _rel(j["rubric"]),
                  "sha256": _sha256(j["transcript"])} for j in jobs]}, indent=2), encoding="utf-8")
    print(f"{len(jobs)} transcripts, inputs verified against {args.source_run.name}; "
          f"judge {settings.model.provider}/{settings.model.model} "
          f"temperature={settings.model.temperature} prompt={settings.prompt_path}", flush=True)

    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for done, (label, code, message) in enumerate(
                pool.map(lambda j: _run(j, args, summary_csv), jobs), start=1):
            print(f"[{done}/{len(jobs)}] {label}: {message}", flush=True)
            if code:
                failed.append(label)
    print(f"finished: {len(jobs) - len(failed)} ok, {len(failed)} failed {failed}", flush=True)
    summary = _cost_latency_summary(output_root)
    (output_root / "cost_latency_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
