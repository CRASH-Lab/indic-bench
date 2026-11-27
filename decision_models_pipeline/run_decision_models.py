"""One pipeline for every decision model: judge, analyse, and build the comparison workbook.

The models and their endpoints are listed in ``decision_models.yaml``. Three
stages run in order (choose with ``--stages``):

1. **judge**: replays the Jev reference run's transcripts and rubrics through
   each model with ``replay_run`` (same decision-model phases, 3 samples, 0.5
   threshold, 0.6 R2 gate; inputs checked by SHA-256). A model whose run
   already has every report is left untouched; a partial run is resumed.
2. **analyse**: runs ``analysis/probability_analysis/jev_probability_analysis.py`` for each
   complete run, writing the 7 graphs, the CSV tables and
   ``<prefix>_analysis_output.txt`` to its analysis folder.
3. **sheet**: rebuilds the comparison workbook from every complete run (decision
   models first, then the LLM judges listed in the YAML).

A model that fails is reported and skipped by the later stages; the other
models carry on. Run from the repository root:

    python -m decision_models_pipeline.run_decision_models
    python -m decision_models_pipeline.run_decision_models --models SarvamPrism Laya
    python -m decision_models_pipeline.run_decision_models --stages analyse sheet
    python -m decision_models_pipeline.run_decision_models --list
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from decision_models_pipeline.build_comparison_sheet import SheetJudge, build_workbook
from decision_models_pipeline.replay_run import _jobs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_CONFIG = HERE / "decision_models.yaml"
STAGES = ("judge", "analyse", "sheet")
ENDPOINT_FIELDS = ("base_url", "decisions_path", "api_key_env", "auth_scheme", "extra_body",
                   "timeout_seconds", "workers", "enabled")


@dataclass(frozen=True)
class DecisionModel:
    name: str
    model: str
    run_dir: Path
    analysis: str
    label: str
    base_url: str
    decisions_path: str
    api_key_env: str
    auth_scheme: str
    extra_body: dict[str, Any] = field(default_factory=dict)
    timeout_seconds: float = 60
    workers: int = 3
    enabled: bool = True
    reference: bool = False


@dataclass(frozen=True)
class Registry:
    source_run: Path
    inputs_dir: Path
    cases_dir: Path
    ground_truth: Path
    workbook: Path
    analysis_dir: Path
    models: list[DecisionModel]
    llm_judges: list[SheetJudge]


def load_registry(path: Path = DEFAULT_CONFIG) -> Registry:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = path.resolve().parent

    def at(value: str) -> Path:
        return (base / value).resolve()

    defaults = raw.get("defaults", {})
    unknown = set(defaults) - set(ENDPOINT_FIELDS)
    if unknown:
        raise ValueError(f"unknown defaults in {path.name}: {sorted(unknown)}")
    models, seen = [], set()
    for entry in raw["decision_models"]:
        settings = {**defaults, **entry}
        name = settings["name"]
        if name in seen:
            raise ValueError(f"{path.name}: model name {name!r} is listed twice")
        seen.add(name)
        if not isinstance(settings.get("extra_body", {}), dict):
            raise ValueError(f"{name}: extra_body must be a mapping")
        models.append(DecisionModel(
            name=name, model=settings["model"], run_dir=at(settings["run_dir"]),
            analysis=settings.get("analysis", name.lower()), label=settings.get("label", name),
            base_url=settings["base_url"], decisions_path=settings["decisions_path"],
            api_key_env=settings["api_key_env"], auth_scheme=settings["auth_scheme"],
            extra_body=dict(settings.get("extra_body") or {}),
            timeout_seconds=float(settings["timeout_seconds"]), workers=int(settings["workers"]),
            enabled=bool(settings["enabled"]), reference=bool(settings.get("reference", False))))
    llm = [SheetJudge(e["name"], at(e["run_dir"]), "LLM judge (judge.md)", e["model"])
           for e in raw.get("llm_judges", [])]
    return Registry(source_run=at(raw["source_run"]), inputs_dir=at(raw["inputs_dir"]),
                    cases_dir=at(raw.get("cases_dir", "../data/cases")),
                    ground_truth=at(raw["ground_truth"]), workbook=at(raw["workbook"]),
                    analysis_dir=at(raw["analysis_dir"]), models=models, llm_judges=llm)


def replay_command(m: DecisionModel) -> list[str]:
    """The replay_run call that judges every transcript with model ``m``."""

    command = [sys.executable, "-m", "decision_models_pipeline.replay_run", "--model", m.model,
               "--output-root", str(m.run_dir), "--api-key-env", m.api_key_env,
               "--base-url", m.base_url, "--decisions-path", m.decisions_path,
               "--auth-scheme", m.auth_scheme, "--workers", str(m.workers),
               "--timeout-seconds", str(m.timeout_seconds)]
    if m.extra_body:
        command += ["--extra-body", json.dumps(m.extra_body)]
    return command


def analysis_command(m: DecisionModel, registry: Registry) -> tuple[list[str], Path]:
    out_dir = registry.analysis_dir if m.reference else registry.analysis_dir / m.analysis
    command = [sys.executable, str(registry.analysis_dir / "jev_probability_analysis.py"),
               "--run-dir", str(m.run_dir), "--sheet", str(registry.ground_truth),
               "--name", m.label, "--prefix", m.analysis, "--out-dir", str(out_dir)]
    return command, out_dir


def progress(run_dir: Path, registry: Registry) -> tuple[int, int]:
    """(transcripts with a report, transcripts expected) for one run folder."""

    jobs = _jobs(registry.source_run, registry.inputs_dir, run_dir, registry.cases_dir, verify=False)
    done = sum(1 for j in jobs if any(j["output_dir"].glob(f"{j['case_id']}_judge_*.json")))
    return done, len(jobs)


def judge_stage(models: list[DecisionModel], registry: Registry, failed: dict[str, str]) -> None:
    for m in models:
        if m.reference:
            print(f"[judge] {m.name}: reference run, not re-judged")
            continue
        done, total = progress(m.run_dir, registry)
        if done == total:
            print(f"[judge] {m.name}: complete ({done}/{total}), skipped")
            continue
        print(f"[judge] {m.name}: {done}/{total} judged, running {m.model} at {m.base_url}", flush=True)
        if subprocess.run(replay_command(m), cwd=ROOT).returncode:
            failed[m.name] = "judge stage failed (rerun the same command to resume)"


def analyse_stage(models: list[DecisionModel], registry: Registry, failed: dict[str, str]) -> None:
    for m in models:
        if m.name in failed:
            continue
        command, out_dir = analysis_command(m, registry)
        out_dir.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        if result.returncode:
            failed[m.name] = f"analysis failed: {(result.stderr or '').strip().splitlines()[-1:]}"
            print(f"[analyse] {m.name}: FAILED")
            continue
        (out_dir / f"{m.analysis}_analysis_output.txt").write_text(result.stdout, encoding="utf-8")
        print(f"[analyse] {m.name}: {result.stdout.splitlines()[0]}")


def sheet_stage(registry: Registry) -> None:
    # Any fully judged run goes in, even if its analysis failed: the workbook
    # only needs the judge reports.
    candidates = [SheetJudge(m.name, m.run_dir, "Decision model", m.model)
                  for m in registry.models if m.enabled and not m.reference]
    candidates += registry.llm_judges
    included = []
    for j in candidates:
        done, total = progress(j.run_dir, registry)
        if done < total:
            print(f"[sheet] {j.name}: left out ({done}/{total} judged)")
        else:
            included.append(j)
    rows = build_workbook(registry.ground_truth, included, registry.workbook)
    print(f"[sheet] wrote {registry.workbook.name}: {rows} rubric rows, Jev + {len(included)} judges "
          f"({', '.join(j.name for j in included)})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--models", nargs="+", metavar="NAME",
                        help="only these models (names from the YAML); default: every enabled model")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--list", action="store_true", help="show each model's progress and exit")
    args = parser.parse_args()

    registry = load_registry(args.config)
    by_name = {m.name: m for m in registry.models}
    if args.models:
        unknown = [n for n in args.models if n not in by_name]
        if unknown:
            raise SystemExit(f"unknown model(s) {unknown}; choose from {list(by_name)}")
        models = [by_name[n] for n in args.models]
    else:
        models = [m for m in registry.models if m.enabled]

    if args.list:
        for m in registry.models:
            done, total = progress(m.run_dir, registry)
            state = "reference" if m.reference else ("enabled" if m.enabled else "disabled")
            print(f"{m.name:<16} {m.model:<45} {done:>3}/{total} judged  {state:<9} {m.base_url}")
        for j in registry.llm_judges:
            done, total = progress(j.run_dir, registry)
            print(f"{j.name:<16} {j.model_id:<45} {done:>3}/{total} judged  LLM judge (sheet only)")
        return

    failed: dict[str, str] = {}
    if "judge" in args.stages:
        judge_stage(models, registry, failed)
    if "analyse" in args.stages:
        analyse_stage(models, registry, failed)
    if "sheet" in args.stages:
        sheet_stage(registry)
    if failed:
        for name, reason in failed.items():
            print(f"FAILED {name}: {reason}")
        raise SystemExit(1)
    print("pipeline finished")


if __name__ == "__main__":
    main()
