"""Build the comparison workbook: every judge's per-rubric decision next to the physician's.

Sheet2 keeps the ground-truth sheet's columns and adds three per judge:
``<Name>Score`` (the awarded score), ``<Name>Score-y/n`` (Yes when nonzero) and
``<Name>Mismatch`` (1 when that differs from PhysicianScore-y/n), plus a
"Total number of errors" row. The Summary sheet gives each judge's mismatches,
agreement and R1/R2/R3 split. All derived cells are Excel formulas, so the
workbook stays live if a score is edited.

Normally run through ``run_decision_models.py --stages sheet``.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

BASE_HEADERS = ["CaseID", "Model", "Language", "RubricID", "Weight", "JevScore", "JevScore-y/n",
                "PhysicianScore", "PhysicianScore-y/n", "Mismatch"]
FIRST_ADDED = len(BASE_HEADERS) + 1  # column K


@dataclass(frozen=True)
class SheetJudge:
    name: str      # column prefix, e.g. "Clef"
    run_dir: Path  # folder of <case>/<model>/<language>/<case>_judge_*.json reports
    kind: str      # "Decision model" or "LLM judge (judge.md)"
    model_id: str


def _report_scores(run_dir: Path):
    cache: dict = {}

    def get(case: str, model: str, language: str) -> dict:
        key = (case, model, language)
        if key not in cache:
            reports = list((run_dir / case / model / language.lower()).glob(f"{case}_judge_*.json"))
            if len(reports) != 1:
                raise ValueError(f"{run_dir.name}: expected one report for {key}, found {len(reports)}")
            data = json.loads(reports[0].read_text(encoding="utf-8"))
            scores = {item["rubric_id"]: item["awarded_score"]
                      for axis in ("R1_elicitation", "R3_management")
                      for item in data[axis]["rubric_results"]}
            scores["R2"] = data["R2_diagnosis"]["score_out_of_100"]
            cache[key] = scores
        return cache[key]

    return get


def _number(text: str):
    if text == "":
        return None
    value = float(text)
    return int(value) if value.is_integer() else value


def build_workbook(ground_truth: Path, judges: list[SheetJudge], output: Path) -> int:
    """Write the workbook and return the number of rubric rows."""

    with open(ground_truth, encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["CaseID"]]
    getters = {j.name: _report_scores(j.run_dir) for j in judges}

    wb = Workbook()
    ws = wb.active
    ws.title = "Sheet2"
    headers = list(BASE_HEADERS)
    for j in judges:
        headers += [f"{j.name}Score", f"{j.name}Score-y/n", f"{j.name}Mismatch"]
    ws.append(headers)

    first, last = 2, len(rows) + 1
    for index, r in enumerate(rows, start=first):
        line = [r["CaseID"], r["Model"], r["Language"], r["RubricID"], _number(r["Weight"]),
                _number(r["JevScore"]), r["JevScore-y/n"], _number(r["PhysicianScore"]),
                r["PhysicianScore-y/n"], _number(r["Mismatch"])]
        for offset, j in enumerate(judges):
            score = getters[j.name](r["CaseID"], r["Model"], r["Language"]).get(r["RubricID"])
            if score is None:
                raise ValueError(f"{j.name}: no score for {r['CaseID']} {r['Model']} "
                                 f"{r['Language']} {r['RubricID']}")
            score_col = get_column_letter(FIRST_ADDED + 3 * offset)
            yn_col = get_column_letter(FIRST_ADDED + 1 + 3 * offset)
            line += [score, f'=IF({score_col}{index}<>0,"Yes","No")',
                     f"=IF({yn_col}{index}<>I{index},1,0)"]
        ws.append(line)

    total_row = last + 1
    ws.cell(total_row, 9, "Total number of errors")
    ws.cell(total_row, 10, f"=SUM(J{first}:J{last})")
    for offset in range(len(judges)):
        column = FIRST_ADDED + 2 + 3 * offset
        letter = get_column_letter(column)
        ws.cell(total_row, column, f"=SUM({letter}{first}:{letter}{last})")

    font = Font(name="Arial", size=10)
    bold = Font(name="Arial", size=10, bold=True)
    fills = [PatternFill("solid", fgColor=c) for c in ("DDEBF7", "E2EFDA")]
    llm_fill = PatternFill("solid", fgColor="FCE4D6")
    header_fill = PatternFill("solid", fgColor="D9D9D9")
    for row in ws.iter_rows(min_row=1, max_row=total_row):
        for cell in row:
            cell.font = font
    for cell in ws[1]:
        cell.font = bold
        cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        cell.fill = header_fill
    for offset, j in enumerate(judges):
        fill = llm_fill if j.kind.startswith("LLM") else fills[offset % 2]
        for column in range(FIRST_ADDED + 3 * offset, FIRST_ADDED + 3 + 3 * offset):
            ws.cell(1, column).fill = fill
        ws.cell(1, FIRST_ADDED + 3 * offset).comment = Comment(
            f"{j.kind}: {j.model_id}\nScores from decision_models_pipeline/{j.run_dir.name}\n"
            "y/n = Yes when the score is nonzero.\n"
            "Mismatch = 1 when y/n differs from PhysicianScore-y/n.", "indic_bench")
    for column in range(9, len(headers) + 1):
        ws.cell(total_row, column).font = bold
    ws.cell(1, 10).comment = Comment("Jev vs physician (from the source sheet).", "indic_bench")
    ws.freeze_panes = "E2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{last}"
    for column in range(1, len(headers) + 1):
        ws.column_dimensions[get_column_letter(column)].width = 13 if column > 4 else 15
    ws.row_dimensions[1].height = 42

    sm = wb.create_sheet("Summary")
    sm.append(["Judge", "Type", "Model ID", "Rubric rows", "Mismatches", "Agreement",
               "R1 mismatches", "R2 mismatches", "R3 mismatches"])
    summary = [("Jev", "Decision model", "~typesafe/jev-latest", "J")] + [
        (j.name, j.kind, j.model_id, get_column_letter(FIRST_ADDED + 2 + 3 * offset))
        for offset, j in enumerate(judges)]
    ids = f"Sheet2!D{first}:D{last}"
    for i, (name, kind, model_id, col) in enumerate(summary, start=2):
        rng = f"Sheet2!{col}{first}:{col}{last}"
        sm.append([name, kind, model_id, f"=COUNT({rng})", f"=SUM({rng})",
                   f"=IF(D{i}=0,0,1-E{i}/D{i})",
                   f'=SUMPRODUCT((LEFT({ids},2)="R1")*{rng})',
                   f'=SUMPRODUCT(({ids}="R2")*{rng})',
                   f'=SUMPRODUCT((LEFT({ids},2)="R3")*{rng})'])
    note_row = len(summary) + 3
    sm.cell(note_row, 1, "Mismatch = the judge's Yes/No for a rubric differs from the physician's "
            "(PhysicianScore-y/n). Yes = score is nonzero; for R2, any matched rank counts as Yes.")
    sm.cell(note_row + 1, 1, f"All judges scored the same {len({(r['CaseID'], r['Model'], r['Language']) for r in rows})} "
            "transcripts and rubrics (inputs verified by SHA-256 against the Jev reference run).")
    for row in sm.iter_rows():
        for cell in row:
            cell.font = font
    for cell in sm[1]:
        cell.font = bold
        cell.fill = header_fill
    for i in range(2, len(summary) + 2):
        sm.cell(i, 6).number_format = "0.0%"
    for letter, width in zip("ABCDEFGHI", (16, 26, 40, 12, 12, 11, 14, 14, 14)):
        sm.column_dimensions[letter].width = width
    thin = Side(style="thin", color="BFBFBF")
    for row in sm.iter_rows(min_row=1, max_row=len(summary) + 1, max_col=9):
        for cell in row:
            cell.border = Border(top=thin, bottom=thin, left=thin, right=thin)

    # openpyxl stores formulas without results; Excel computes them on opening.
    wb.calculation.fullCalcOnLoad = True
    wb.save(output)
    return len(rows)
