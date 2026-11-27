"""Cost and latency sheet: total cost and total judging time for every judge model.

One row per judge in ``decision_models.yaml`` (decision models and LLM judges;
Laya, self-hosted, is left out). Everything is summed from the 180 judge
reports of each run:

- cost (USD): ``usage.estimated_cost`` as returned by the provider. Providers
  that return no cost are estimated from input tokens at list price:
  Mammoth-1 on Baseten at USD 0.10 per million, Sarvam Prism at INR 4 per
  million converted at ``INR_PER_USD``.
- latency: ``run.duration_seconds`` per transcript. Total = the sum over the
  180 transcripts (judging time, not wall-clock: runs judged 3 transcripts at
  a time), plus mean, median and p95 per transcript.

Derived cells (cost per transcript, h:mm:ss) are Excel formulas. Run from the
repository root:

    python decision_models_pipeline/analysis/cost_latency_sheet/build_cost_latency_sheet.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent
JEV = HERE.parents[1]  # decision_models_pipeline/
REGISTRY = JEV / "decision_models.yaml"

# Exchange rate for converting INR prices to USD: the rate used in the paper
# (Table S7) and in cost_per_evaluation.
INR_PER_USD = 94.94
# Providers that return no cost in the report: the cost is estimated from input
# tokens at the provider's list price. (price per million input tokens, price
# currency, note)
COST_OVERRIDES = {
    "SarvamPrism": (4.0, "INR", "Sarvam returns no cost; estimated from input tokens at INR 4 per million "
                                "(sarvam-prism list price), converted at {fx} INR per USD."),
    "Mammoth1": (0.10, "USD", "Baseten returns no cost; estimated from input tokens at USD 0.10 per million "
                              "(Baseten mammoth-1 price from 27 Oct 2026; output not billed)."),
}
# Left out of the sheet: Laya is self-hosted, so it has no comparable cost.
EXCLUDE = {"Laya"}
LABELS = {"Gemini38Flash": "Gemini 3.8 Flash", "DeepSeekV4Flash": "DeepSeek V4 Flash", "Jev": "Jev"}


def judges() -> list[dict]:
    raw = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    defaults = raw.get("defaults", {})
    out = [{"name": m["name"], "label": LABELS.get(m["name"], m.get("label", m["name"])),
            "kind": "Decision model", "model_id": m["model"],
            "endpoint": m.get("base_url", defaults.get("base_url")), "run_dir": JEV / m["run_dir"]}
           for m in raw["decision_models"]]
    for j in raw.get("llm_judges", []):
        run_dir = JEV / j["run_dir"]
        manifest = json.loads((run_dir / "input_manifest.json").read_text(encoding="utf-8"))
        provider = manifest["judge"]["model"]["provider"]
        out.append({"name": j["name"], "label": LABELS.get(j["name"], j["name"]), "kind": "LLM judge",
                    "model_id": j["model"], "endpoint": provider, "run_dir": run_dir})
    return out


def totals(run_dir: Path) -> dict:
    durations, cost, calls, retries, prompt, completion = [], 0.0, 0, 0, 0, 0
    models = set()
    for path in sorted(run_dir.glob("D-*/*/*/*_judge_*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        models.add(report["model"]["name"])
        usage = report["usage"]
        durations.append(float(report["run"]["duration_seconds"]))
        cost += float(usage.get("estimated_cost") or 0)
        calls += int(usage.get("calls") or 0)
        retries += int(usage.get("retries") or 0)
        prompt += int(usage.get("prompt_tokens") or 0)
        completion += int(usage.get("completion_tokens") or 0)
    if not durations:
        raise ValueError(f"no judge reports under {run_dir}")
    # The model the run actually called (the registry may pin a newer id for future runs).
    return {"model_id": ", ".join(sorted(models)), "transcripts": len(durations), "calls": calls, "retries": retries, "prompt_tokens": prompt,
            "completion_tokens": completion, "reported_cost": cost, "total_s": float(np.sum(durations)),
            "mean_s": float(np.mean(durations)), "median_s": float(np.median(durations)),
            "p95_s": float(np.percentile(durations, 95))}


def build(rows: list[dict], output: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Cost and latency"
    headers = ["Judge", "Type", "Model ID", "Endpoint", "Transcripts", "API calls", "Retries",
               "Input tokens", "Output tokens", "Total cost", "Currency", "Cost per transcript",
               "Total latency (s)", "Total latency (h:mm:ss)", "Mean per transcript (s)",
               "Median per transcript (s)", "p95 per transcript (s)", "Cost note"]
    ws.append(headers)
    for i, r in enumerate(rows, start=2):
        ws.append([r["label"], r["kind"], r["model_id"], r["endpoint"], r["transcripts"], r["calls"],
                   r["retries"], r["prompt_tokens"], r["completion_tokens"], r["cost"], r["currency"],
                   f'=IF(J{i}="","",J{i}/E{i})', round(r["total_s"], 1), f"=M{i}/86400",
                   round(r["mean_s"], 2), round(r["median_s"], 2), round(r["p95_s"], 2), r["note"]])

    font = Font(name="Arial", size=10)
    bold = Font(name="Arial", size=10, bold=True)
    header_fill = PatternFill("solid", fgColor="D9D9D9")
    llm_fill = PatternFill("solid", fgColor="FCE4D6")
    thin = Side(style="thin", color="BFBFBF")
    last = len(rows) + 1
    for row in ws.iter_rows(min_row=1, max_row=last, max_col=len(headers)):
        for cell in row:
            cell.font = font
            cell.border = Border(top=thin, bottom=thin, left=thin, right=thin)
    for cell in ws[1]:
        cell.font = bold
        cell.fill = header_fill
        cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
    for i, r in enumerate(rows, start=2):
        if r["kind"] == "LLM judge":
            for cell in ws[i][:2]:
                cell.fill = llm_fill
        for col in "EFGHI":
            ws[f"{col}{i}"].number_format = "#,##0"
        ws[f"J{i}"].number_format = "0.0000"
        ws[f"L{i}"].number_format = "0.000000"
        ws[f"M{i}"].number_format = "#,##0.0"
        ws[f"N{i}"].number_format = "[h]:mm:ss"
        for col in "OPQ":
            ws[f"{col}{i}"].number_format = "0.0"
    widths = [18, 15, 40, 28, 11, 10, 8, 13, 13, 11, 9, 13, 13, 14, 13, 13, 13, 70]
    for c, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(c)].width = w
    ws.row_dimensions[1].height = 32
    ws.freeze_panes = "B2"
    ws["J1"].comment = Comment("USD. Provider-reported cost summed over all transcripts, or estimated from "
                               "tokens as in Cost note.", "indic_bench")
    ws["M1"].comment = Comment("Sum of the per-transcript judging time over all transcripts. Runs judged "
                               "3 transcripts at a time, so wall-clock time was shorter.", "indic_bench")

    notes = last + 2
    ws.cell(notes, 1, "Notes").font = bold
    for k, text in enumerate([
        "Every judge scored the same 180 English transcripts (10 cases x 3 doctor models x 6 languages).",
        "Total latency = sum of run.duration_seconds over the 180 judge reports (judging time, not wall-clock).",
        "Decision models: 3 samples x R1/R2/R3 phases per transcript. LLM judges: 3 full judgments per "
        "transcript (judge.md), plus retries.",
        "All costs in USD: the providers' own estimated_cost, or estimated from input tokens at list price "
        f"where none is returned (Mammoth-1, Sarvam Prism; INR converted at {INR_PER_USD} per USD).",
        "Laya is left out: it is self-hosted, so it has no comparable API cost.",
    ], start=1):
        ws.cell(notes + k, 1, text).font = font
    wb.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=HERE / "judge_cost_latency.xlsx")
    args = parser.parse_args()

    rows = []
    for j in judges():
        if j["name"] in EXCLUDE:
            continue
        r = {**j, **totals(j["run_dir"])}
        if j["name"] in COST_OVERRIDES:
            price, price_currency, note = COST_OVERRIDES[j["name"]]
            cost = r["prompt_tokens"] * price / 1e6
            r["cost"] = round(cost / INR_PER_USD if price_currency == "INR" else cost, 4)
            r["note"] = note.format(fx=INR_PER_USD)
        else:
            r["cost"], r["note"] = round(r["reported_cost"], 4), "Provider-reported cost."
        r["currency"] = "USD"
        rows.append(r)
        print(f"{r['label']:<18} cost ${r['cost']:<9.4f} total latency {r['total_s'] / 3600:5.2f} h  "
              f"mean {r['mean_s']:6.1f} s  calls {r['calls']}")
    build(rows, args.output)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
