"""Check the rebuilt results against the numbers printed in the paper. No API calls.

Run after scripts/run_04_tables.py:

    python scripts/check_paper_numbers.py

Checks Table 1 (accuracy, sensitivity, specificity, PPV, NPV, Cohen's kappa,
Gwet's AC1, total cost, median latency), Figure 3 and Figure S3 (missed and
false credits / confusion matrices), Table S1 (rubric evaluations per case) and
Table S7 (total cost). Exits 1 if any value differs.
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "decision_models_pipeline" / "analysis"
QUALITY = ANALYSIS / "quality_vs_latency" / "quality_vs_latency.csv"
COSTS = ANALYSIS / "cost_latency_sheet" / "judge_cost_latency.xlsx"
LABELS = ROOT / "data" / "physician_labels.csv"

# Table 1: accuracy %, sensitivity %, specificity %, PPV %, NPV %, kappa, AC1, cost USD, median latency s
TABLE_1 = {
    "Jev": (98.01, 96.20, 98.93, 97.87, 98.08, 0.9553, 0.9641, 0.21, 11.05),
    "Clef": (94.81, 88.17, 98.19, 96.12, 94.22, 0.8815, 0.9077, 0.28, 13.77),
    "DrexMax": (94.96, 93.23, 95.84, 91.95, 96.53, 0.8877, 0.9086, 0.33, 15.22),
    "GPT6Luna": (94.29, 84.89, 99.08, 97.91, 92.80, 0.8680, 0.8996, 0.71, 11.27),
    "Mammoth1": (94.88, 87.06, 98.86, 97.50, 93.75, 0.8824, 0.9094, 0.46, 40.45),
    "PplxDecider": (94.76, 88.90, 97.74, 95.25, 94.54, 0.8809, 0.9065, 0.084, 9.96),
    "SarvamPrism": (93.33, 83.15, 98.51, 96.60, 91.99, 0.8454, 0.8828, 0.14, 18.11),
    "Gemini38Flash": (94.01, 84.02, 99.09, 97.93, 92.41, 0.8612, 0.8948, 15.00, 129.79),
    "DeepSeekV4Flash": (92.22, 82.97, 96.93, 93.22, 91.79, 0.8212, 0.8625, 0.27, 93.96),
}
# Figure S3: TN, FP (false credits), FN (missed credits), TP
FIGURE_S3 = {
    "Jev": (5570, 60, 109, 2757), "Clef": (5528, 102, 339, 2527), "DrexMax": (5396, 234, 194, 2672),
    "GPT6Luna": (5578, 52, 433, 2433), "Mammoth1": (5566, 64, 371, 2495),
    "PplxDecider": (5503, 127, 318, 2548), "SarvamPrism": (5546, 84, 483, 2383),
    "Gemini38Flash": (5579, 51, 458, 2408), "DeepSeekV4Flash": (5457, 173, 488, 2378),
}
# Table S7: total estimated cost, USD
TABLE_S7 = {
    "Jev": 0.21347611, "Clef": 0.28144998, "DrexMax": 0.32651910, "GPT6Luna": 0.71518890,
    "Mammoth1": 0.45910530, "PplxDecider": 0.08368002, "SarvamPrism": 0.14102465,
    "Gemini38Flash": 15.00441375, "DeepSeekV4Flash": 0.27068624,
}
# Table S1: total rubric evaluations per case
TABLE_S1 = {"D-006": 810, "D-009": 1044, "D-015": 630, "D-047": 1008, "D-050": 702,
            "D-068": 936, "D-071": 828, "D-076": 882, "D-086": 810, "D-100": 846}
# Decimal places printed in Table 1, per column.
PLACES = (2, 2, 2, 2, 2, 4, 4, 2, 2)
SHEET_NAMES = {"Jev": "Jev", "Clef": "Clef", "DrexMax": "Drex Max", "GPT6Luna": "GPT-6 Luna",
               "Mammoth1": "Mammoth-1", "PplxDecider": "Pplx Decider", "SarvamPrism": "Sarvam Prism",
               "Gemini38Flash": "Gemini 3.8 Flash", "DeepSeekV4Flash": "DeepSeek V4 Flash"}


def agreement(tp: int, fp: int, fn: int, tn: int) -> list[float]:
    n = tp + fp + fn + tn
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n**2
    pi = ((tp + fp) + (tp + fn)) / (2 * n)
    pe_ac1 = 2 * pi * (1 - pi)
    return [100 * po, 100 * tp / (tp + fn), 100 * tn / (tn + fp), 100 * tp / (tp + fp),
            100 * tn / (tn + fn), (po - pe) / (1 - pe), (po - pe_ac1) / (1 - pe_ac1)]


def total_costs() -> dict[str, float]:
    sheet = load_workbook(COSTS, data_only=True)["Cost and latency"]
    header = None
    out = {}
    for row in sheet.iter_rows(values_only=True):
        if header is None and row and "Judge" in row:
            header = list(row)
            continue
        cost = row[header.index("Total cost")] if header and row else None
        if row and row[0] and isinstance(cost, (int, float)):  # skips the footnote rows
            out[row[0]] = float(cost)
    return out


def main() -> int:
    for path in (QUALITY, COSTS):
        if not path.is_file():
            raise SystemExit(f"{path.relative_to(ROOT)} not found: run scripts/run_04_tables.py first")
    quality = {r["judge"]: r for r in csv.DictReader(QUALITY.open(encoding="utf-8"))}
    costs = total_costs()
    failures = []

    print(f"{'Judge':<16}" + "".join(f"{h:>9}" for h in
                                     ("Acc", "Sens", "Spec", "PPV", "NPV", "kappa", "AC1", "Cost", "p50 s")))
    for judge, paper in TABLE_1.items():
        r = quality[judge]
        tp, fp, fn, tn = (int(r[k]) for k in ("tp", "fp", "fn", "tn"))
        cost = costs[SHEET_NAMES[judge]]
        ours = agreement(tp, fp, fn, tn) + [cost, float(r["latency_p50_s"])]
        cells = []
        names = ("acc", "sens", "spec", "ppv", "npv", "kappa", "ac1", "cost", "p50")
        for name, o, p, places in zip(names, ours, paper, PLACES):
            places = 3 if (name == "cost" and p < 0.1) else places  # Pplx Decider is printed as 0.084
            ok = abs(o - p) <= 0.5 * 10**-places + 1e-9
            if name == "cost" and not ok and abs(o - p) < 0.01:
                ok = True  # Table 1 rounds some costs down (GPT-6 Luna 0.715 -> 0.71); Table S7 is checked exactly
            if not ok:
                failures.append(f"Table 1 {judge} {name}: ours {o:.4f}, paper {p}")
            cells.append(f"{o:>9.{places}f}" + ("" if ok else "!"))
        print(f"{judge:<16}" + "".join(cells))
        if (tn, fp, fn, tp) != FIGURE_S3[judge]:
            failures.append(f"Figure S3 {judge}: ours {(tn, fp, fn, tp)}, paper {FIGURE_S3[judge]}")
        if abs(cost - TABLE_S7[judge]) > 5e-5:  # the sheet stores 4 decimal places
            failures.append(f"Table S7 {judge} cost: ours {cost:.6f}, paper {TABLE_S7[judge]}")

    per_case = Counter(r["CaseID"] for r in csv.DictReader(LABELS.open(encoding="utf-8")) if r["CaseID"])
    if dict(per_case) != TABLE_S1:
        failures.append(f"Table S1 evaluations per case: ours {dict(per_case)}")

    checked = "Table 1, Figure 3, Figure S3, Table S1, Table S7"
    if failures:
        print("\n".join(["", f"MISMATCHES ({len(failures)}):", *failures]))
        return 1
    print(f"\nAll values match the paper ({checked}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
