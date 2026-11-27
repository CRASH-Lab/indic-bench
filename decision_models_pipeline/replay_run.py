"""Re-judge exactly the transcripts of an earlier run with another decision model.

Reads each case's ``input_manifest.json`` from a finished run (by default
``results/judges/jev1.14-english-v1``, the Jev run), finds the same transcript
attempt under ``--inputs-dir`` and the rubric under ``--cases-dir``, checks both against the recorded SHA-256 so the
inputs are byte-identical, and scores each transcript with
``run_judge`` (same decision-model prompt, phases, samples, threshold and R2
gate). Jobs that already have a judge report are skipped, so an interrupted
run can be restarted with the same command.

Run from the repository root:

    python -m decision_models_pipeline.replay_run --model baseten/mammoth-1:free \
        --output-root results/judges/mammoth-1-english-v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DEFAULT_SOURCE_RUN = RESULTS / "judges" / "jev1.14-english-v1"
DEFAULT_TRANSCRIPTS = RESULTS / "transcripts"
DEFAULT_CASES = ROOT / "data" / "cases"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rel(path: Path) -> str:
    """``path`` relative to the repository root when inside it (keeps manifests portable)."""

    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def _jobs(source_run: Path, inputs_dir: Path, output_root: Path,
          cases_dir: Path = DEFAULT_CASES, verify: bool = True) -> list[dict]:
    """The reference run's jobs. ``verify=False`` lists them without reading the
    transcripts and rubrics (they are not distributed with the public repository)."""

    jobs = []
    for manifest_path in sorted(source_run.glob("D-*/input_manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        case_id = manifest["case_id"]
        rubric = cases_dir / case_id / "rubric.json"
        if verify and _sha256(rubric) != manifest["rubric_sha256"]:
            raise ValueError(f"{rubric} differs from the rubric used in {source_run.name}")
        for job in manifest["jobs"]:
            _, model, language = job["job"].split("/")
            name = job["transcript"].replace("\\", "/").rsplit("/", 1)[-1]  # any OS separator
            transcript = inputs_dir / case_id / model / language / name
            if verify and _sha256(transcript) != job["sha256"]:
                raise ValueError(f"{transcript} differs from the transcript used in {source_run.name}")
            jobs.append({"label": job["job"], "case_id": case_id, "transcript": transcript,
                         "rubric": rubric, "output_dir": output_root / case_id / model / language})
    return jobs


def _endpoint_env(args: argparse.Namespace) -> dict[str, str]:
    """Environment for each judge subprocess: the chosen key, endpoint and auth scheme."""

    env = dict(os.environ)
    if args.api_key_env:
        values = {**dotenv_values(ROOT / ".env"), **os.environ}
        if not values.get(args.api_key_env):
            raise SystemExit(f"{args.api_key_env} is not set in .env or the environment")
        env["JEV_API_KEY"] = values[args.api_key_env]
    for name, value in (("JEV_BASE_URL", args.base_url), ("JEV_DECISIONS_PATH", args.decisions_path),
                        ("JEV_AUTH_SCHEME", args.auth_scheme), ("JEV_EXTRA_BODY", args.extra_body),
                        ("JEV_TIMEOUT_SECONDS", args.timeout_seconds)):
        if value:
            env[name] = value
    return env


def _run(job: dict, args: argparse.Namespace, summary_csv: Path, env: dict[str, str]) -> tuple[str, int, str]:
    if any(job["output_dir"].glob(f"{job['case_id']}_judge_*.json")):
        return job["label"], 0, "skipped (already judged)"
    command = [sys.executable, "-m", "decision_models_pipeline.run_judge",
               "--transcript", str(job["transcript"]), "--rubric", str(job["rubric"]),
               "--model", args.model, "--output-dir", str(job["output_dir"]),
               "--summary-csv", str(summary_csv)]
    # Free models have a per-minute request cap that can outlast the client's own
    # retries; a failed job writes no report, so rerunning it from scratch is safe.
    for attempt in range(args.rate_limit_retries + 1):
        result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True,
                                encoding="utf-8")
        output = (result.stderr or "") + (result.stdout or "")
        if result.returncode == 0 or "429" not in output or attempt == args.rate_limit_retries:
            break
        print(f"    {job['label']}: rate limited, waiting {args.rate_limit_wait}s "
              f"(retry {attempt + 1}/{args.rate_limit_retries})", flush=True)
        time.sleep(args.rate_limit_wait)
    tail = output.strip().splitlines()[-1:] if result.returncode else ["ok"]
    return job["label"], result.returncode, tail[0] if tail else ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="decision model slug, e.g. baseten/mammoth-1:free")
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
    parser.add_argument("--api-key-env", default=None,
                        help="name of the .env variable holding the API key (default: OPENROUTER_API_KEY)")
    parser.add_argument("--base-url", default=None, help="e.g. https://inference.baseten.co (default: OpenRouter)")
    parser.add_argument("--decisions-path", default=None, help="e.g. /v1/systemone (default: /alpha/decisions)")
    parser.add_argument("--auth-scheme", default=None, help="e.g. Api-Key (default: Bearer)")
    parser.add_argument("--extra-body", default=None,
                        help='extra JSON request fields, e.g. {"max_len": 2048} for a local Laya')
    parser.add_argument("--timeout-seconds", default=None, help="per-request timeout (default: 60)")
    args = parser.parse_args()

    output_root = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    summary_csv = output_root / "judge_results.csv"
    env = _endpoint_env(args)
    jobs = _jobs(args.source_run, args.inputs_dir, output_root, args.cases_dir)
    (output_root / "input_manifest.json").write_text(json.dumps({
        "model": args.model,
        "endpoint": {"base_url": args.base_url or "https://openrouter.ai/api",
                     "decisions_path": args.decisions_path or "/alpha/decisions",
                     "api_key_env": args.api_key_env or "OPENROUTER_API_KEY",
                     "extra_body": json.loads(args.extra_body) if args.extra_body else {}},
        "source_run": _rel(args.source_run), "selected": len(jobs),
        "jobs": [{"job": j["label"], "transcript": _rel(j["transcript"]), "rubric": _rel(j["rubric"])}
                 for j in jobs]}, indent=2), encoding="utf-8")
    print(f"{len(jobs)} transcripts, inputs verified against {args.source_run.name}", flush=True)

    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for done, (label, code, message) in enumerate(
                pool.map(lambda j: _run(j, args, summary_csv, env), jobs), start=1):
            print(f"[{done}/{len(jobs)}] {label}: {message}", flush=True)
            if code:
                failed.append(label)
    print(f"finished: {len(jobs) - len(failed)} ok, {len(failed)} failed {failed}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
