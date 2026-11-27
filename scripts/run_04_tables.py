"""Step 4: rebuild the paper's tables and figures from committed results. No API calls.

Inputs:  data/physician_labels.csv, results/judges/*/ (judge reports, text removed)
Outputs: decision_models_pipeline/analysis/**  (PNG/PDF/SVG figures and CSV tables)
         results/judge_comparison.xlsx         (every judge's decision next to the physician's)
Keys:    none
Cost:    free (offline). Needs: pip install -e ".[analysis]"

Run from anywhere:

    python scripts/run_04_tables.py

Two figures also need files that are not in this repository and are skipped
unless present: ``accuracy_bars`` (needs ``Judge Error rates and Agreement.xlsx``
and provider logos) and ``cost_per_evaluation`` (needs
``Judge cost and latency data.xlsm``). See decision_models_pipeline/analysis/README.md.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "decision_models_pipeline" / "analysis"

STEPS: list[tuple[str, list[str]]] = [
    ("probability analysis + comparison workbook (every decision model)",
     ["-m", "decision_models_pipeline.run_decision_models", "--stages", "analyse", "sheet"]),
    ("error bins table", [str(ANALYSIS / "error_bins_table" / "plot_error_bins_table.py")]),
    ("accuracy vs latency", [str(ANALYSIS / "quality_vs_latency" / "plot_quality_latency.py")]),
    ("F1 vs latency", [str(ANALYSIS / "quality_vs_latency" / "plot_quality_latency.py"), "--metric", "f1"]),
    ("cost and latency sheet", [str(ANALYSIS / "cost_latency_sheet" / "build_cost_latency_sheet.py")]),
]
OPTIONAL: list[tuple[str, Path, list[str]]] = [
    ("accuracy bars", ANALYSIS / "quality_vs_latency" / "Judge Error rates and Agreement.xlsx",
     [str(ANALYSIS / "accuracy_bars" / "plot_accuracy_bars.py")]),
    ("cost per evaluation", ANALYSIS / "cost_per_evaluation" / "Judge cost and latency data.xlsm",
     [str(ANALYSIS / "cost_per_evaluation" / "update_cost_latency_workbook.py")]),
]


def main() -> int:
    failed = []
    for name, args in STEPS:
        print(f"== {name}", flush=True)
        if subprocess.run([sys.executable, *args], cwd=ROOT).returncode:
            failed.append(name)
    for name, needed, args in OPTIONAL:
        if not needed.exists():
            print(f"== {name}: skipped ({needed.name} not present)")
            continue
        print(f"== {name}", flush=True)
        if subprocess.run([sys.executable, *args], cwd=ROOT).returncode:
            failed.append(name)
    if not failed:
        print("== check against the paper", flush=True)
        if subprocess.run([sys.executable, str(ROOT / "scripts" / "check_paper_numbers.py")], cwd=ROOT).returncode:
            failed.append("check_paper_numbers")
    print("all tables rebuilt and checked" if not failed else f"FAILED: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
