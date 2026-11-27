"""Update "Judge cost and latency data.xlsm" and chart mean cost per evaluation with 95% CIs.

1. Mammoth-1 (Baseten) reports no cost, so its cost is estimated from input
   tokens at Baseten's list price (USD 0.10 per 1M input tokens, from
   2026-10-27; output is not billed). Its total, mean and 95% CI replace the
   recorded zeros in the Summary and Supplement sheets.
2. Laya (self-hosted, no comparable cost) is removed from both sheets.
3. The Methods sheet records the Mammoth price and the changed population.

The 95% CI is the workbook's own method (Methods sheet): percentile
case-cluster bootstrap, 20,000 replicates, seed 20261106, NumPy
default_rng/PCG64, cases drawn with replacement, replicate mean = sum of
measurements / sum of evaluation counts. Before writing anything the script
recomputes the existing judges' cost and time CIs and stops unless they match
the workbook, so Mammoth's CI comes from exactly the same draws.

The source workbook is left untouched; the result is written next to it. The
chart (bars = mean cost per evaluation, whiskers = 95% CI, log scale) is saved
as PNG, PDF and SVG. Run from the repository root:

    python decision_models_pipeline/analysis/cost_per_evaluation/update_cost_latency_workbook.py
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullLocator
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
JEV = HERE.parents[1]  # decision_models_pipeline/
RUNS = JEV.parent / "results" / "judges"
SOURCE = HERE / "Judge cost and latency data.xlsm"
OUTPUT = HERE / "Judge cost and latency data - updated.xlsm"

# Workbook model id -> (run folder, chart label, bar colour). One flat colour per
# bar: each maker's logo colour, softened into one cohesive palette (modelled on
# a leaderboard chart that pairs brand hues with muted tones): Google blue,
# OpenAI green, Baseten lime green, Nace slate (its logo is near-black),
# Cloudflare orange, DeepSeek periwinkle, TypeSafe magenta, Sarvam amber (the
# warm end of its blue-to-orange brand gradient) and Perplexity teal.
MODELS = {
    "~typesafe/jev-latest": ("all-ten-english-v1", "Jev", "#d946a8"),
    "cloudflare/clef": ("clef-english-v1", "Clef", "#ee7d3b"),
    "nace-ai/drex-max": ("drex-max-english-v1", "Drex Max", "#3d4450"),
    "openai/gpt-6-luna-decisions": ("gpt-6-luna-decisions-english-v1", "GPT-6 Luna", "#10a37f"),
    "decision-models/baseten-mammoth-27b-latest": ("mammoth-1-baseten-english-v1", "Mammoth-1", "#76b900"),
    "perplexity/pplx-decider-v1.2": ("pplx-decider-v1.2-english-v1", "Pplx Decider", "#0e7c86"),
    "sarvam-prism": ("sarvam-prism-english-v1", "Sarvam Prism", "#f5a524"),
    "gemini-3.8-flash": ("llm-gemini-3.8-flash-v3_2-english-v1", "Gemini 3.8 Flash", "#4285f4"),
    "deepseek/deepseek-v4-flash": ("llm-deepseek-v4-flash-v3_2-english-v1", "DeepSeek V4 Flash", "#5b6cf9"),
}
LLM_JUDGES = {"gemini-3.8-flash", "deepseek/deepseek-v4-flash"}
MAMMOTH = "decision-models/baseten-mammoth-27b-latest"
MAMMOTH_USD_PER_M_INPUT = 0.10
REMOVE = "laya"
REPLICATES, SEED = 20_000, 20261106
INK, MUTED, GRID = "#333333", "#8a8a8a", "#e6e6e6"


# --- data and bootstrap ---------------------------------------------------------
def evaluations(run_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(run_dir.glob("D-*/*/*/*_judge_*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        usage = report["usage"]
        rows.append({"case": path.relative_to(run_dir).parts[0],
                     "cost": float(usage.get("estimated_cost") or 0),
                     "input_tokens": int(usage["prompt_tokens"]),
                     "time": float(report["run"]["duration_seconds"])})
    if len(rows) != 180:
        raise ValueError(f"{run_dir.name}: expected 180 reports, found {len(rows)}")
    return rows


class Bootstrap:
    """The workbook's case-cluster bootstrap, with one shared set of draws."""

    def __init__(self, cases: list[str]) -> None:
        self.cases = cases
        draws = np.random.default_rng(SEED).integers(0, len(cases), size=(REPLICATES, len(cases)))
        self.counts = np.stack([np.bincount(d, minlength=len(cases)) for d in draws])

    def mean_ci(self, rows: list[dict], key: str) -> tuple[float, float, float]:
        sums = np.array([sum(r[key] for r in rows if r["case"] == c) for c in self.cases])
        sizes = np.array([sum(1 for r in rows if r["case"] == c) for c in self.cases])
        replicates = (self.counts @ sums) / (self.counts @ sizes)
        lo, hi = np.percentile(replicates, [2.5, 97.5])
        return float(sums.sum() / sizes.sum()), float(lo), float(hi)


def check_reproduces(sheet, columns: dict, data: dict, boot: Bootstrap) -> None:
    """Stop unless our bootstrap reproduces the workbook's CIs for the judges it already has."""

    for row in sheet.iter_rows(min_row=2):
        model = row[0].value
        if model not in data or model == MAMMOTH:
            continue
        for key, (mean_col, lo_col, hi_col) in (("cost", columns["cost"]), ("time", columns["time"])):
            ours = boot.mean_ci(data[model], key)
            theirs = (row[mean_col].value, row[lo_col].value, row[hi_col].value)
            if key == "cost" and model == "sarvam-prism":
                continue  # Sarvam's workbook cost is an INR-to-USD estimate, not the report field
            if not np.allclose(ours, theirs, rtol=1e-9, atol=1e-12):
                raise SystemExit(f"bootstrap does not reproduce the workbook for {model} {key}: "
                                 f"{ours} vs {theirs}")


# --- workbook -------------------------------------------------------------------
def header_index(sheet) -> dict:
    return {cell.value: i for i, cell in enumerate(sheet[1])}


def delete_model_row(sheet, model: str) -> None:
    for row in sheet.iter_rows(min_row=2):
        if row[0].value == model:
            sheet.delete_rows(row[0].row)
            return
    raise SystemExit(f"{sheet.title}: no row for {model}")


def update_workbook(source: Path, output: Path, mammoth: dict, data: dict, boot: Bootstrap) -> None:
    wb = load_workbook(source, keep_vba=True)
    summary, supplement, methods = wb["Summary"], wb["Supplement"], wb["Methods"]

    col = header_index(supplement)
    check_reproduces(supplement, {
        "cost": (col["Mean estimated cost (USD)"], col["Cost CI lower"], col["Cost CI upper"]),
        "time": (col["Mean time (seconds)"], col["Time CI lower"], col["Time CI upper"]),
    }, data, boot)

    limitation = (f"Cost basis: Estimated from input tokens at USD {MAMMOTH_USD_PER_M_INPUT:.2f} per 1M "
                  "(Baseten mammoth-1 list price from 2026-10-27; output not billed); actual billing "
                  "unverified. Historical attempted count unavailable. Latest alias; immutable version "
                  "not established.")
    for row in supplement.iter_rows(min_row=2):
        if row[0].value == MAMMOTH:
            row[col["Total estimated cost, saved reports (USD)"]].value = mammoth["total"]
            row[col["Mean estimated cost (USD)"]].value = mammoth["mean"]
            row[col["Cost CI lower"]].value = mammoth["lo"]
            row[col["Cost CI upper"]].value = mammoth["hi"]
            row[col["Limitations"]].value = limitation
    scol = header_index(summary)
    for row in summary.iter_rows(min_row=2):
        if row[0].value == MAMMOTH:
            row[scol["Total estimated cost (USD)"]].value = mammoth["total"]
            row[scol["Mean estimated cost/evaluation (USD) [95% CI]"]].value = (
                f"{mammoth['mean']:.8f} [{mammoth['lo']:.8f}, {mammoth['hi']:.8f}]")
    delete_model_row(summary, REMOVE)
    delete_model_row(supplement, REMOVE)

    for row in methods.iter_rows(min_row=2):
        topic, cell = row[0].value, row[1]
        if topic == "Population":
            cell.value = ("1620 saved reports; 9 exact recorded model identifiers (laya removed: self-hosted, "
                          "no comparable cost). Each completed evaluation includes three consensus samples.")
        elif topic == "Cost basis":
            cell.value = (cell.value + " Mammoth-1 (Baseten) costs are Estimated from input tokens at the "
                          "Baseten list price (see the Mammoth rows below); its recorded zeros are superseded.")
    methods.append(["Mammoth-1 input rate (USD / 1M tokens)",
                    f"{MAMMOTH_USD_PER_M_INPUT:.2f}. Baseten list price for mammoth-1 (27B) after the free launch "
                    "period ended on 2026-10-27; output tokens are not billed (the model returns probabilities). "
                    "Source: https://www.baseten.co/resources/changelog/elephant-1-and-mammoth-1-pricing"])
    methods.append(["Mammoth-1 cost method",
                    "USD per evaluation = input tokens x rate / 1,000,000. Current-price estimate: the run took place "
                    "during the free period, so this is what the same run would cost now. The 95% CI uses the same "
                    "bootstrap draws as every other judge (reproduction of the existing CIs checked first)."])
    wb.save(output)


# --- chart ----------------------------------------------------------------------
def chart(rows: list[dict], output: Path) -> None:
    rows = sorted(rows, key=lambda r: -r["mean"])
    fig, ax = plt.subplots(figsize=(9, 6.2))
    x = np.arange(len(rows))
    bottom = 2e-4
    for i, r in enumerate(rows):
        ax.bar(i, r["mean"], width=0.58, color=r["colour"], zorder=2, linewidth=0)
        # White outline under the whisker so it stays visible on dark bars.
        for colour, width, cap, z in (("white", 3, 2.5, 3), (INK, 1, 1, 3.1)):
            ax.errorbar(i, r["mean"], yerr=[[r["mean"] - r["lo"]], [r["hi"] - r["mean"]]], fmt="none",
                        ecolor=colour, elinewidth=width, capsize=4, capthick=cap, zorder=z)
        value = f"${r['mean']:.4f}" if r["mean"] >= 0.001 else f"${r['mean']:.5f}"
        ax.text(i, r["hi"] * 1.12, value + ("*" if r["estimated"] else ""),
                ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=INK)
    ax.set_yscale("log")
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_ylim(bottom, 0.3)
    ticks = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([f"${t:g}" for t in ticks])
    ax.set_xticks(x)
    # Two-line horizontal labels, as in the reference chart ("Gemini 3.8\nFlash").
    ax.set_xticklabels([r["label"].rsplit(" ", 1)[0] + "\n" + r["label"].rsplit(" ", 1)[1]
                        if " " in r["label"] else r["label"] for r in rows],
                       fontsize=9.5, fontweight="bold", color=INK, linespacing=1.15)
    for label, r in zip(ax.get_xticklabels(), rows):
        if r["llm"]:
            label.set_fontstyle("italic")
    ax.set_ylabel("Mean cost per evaluation (USD, log scale)", color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.tick_params(axis="x", labelcolor=INK)  # model names dark, as in the reference
    ax.set_title("Judge cost per evaluation", loc="left", fontsize=14, fontweight="bold", color="#111111")
    fig.text(0.01, 0.005, "Bars: mean cost per evaluation (one transcript, 3 consensus samples). Whiskers: 95% "
             "case-cluster bootstrap CI (10 cases, 20,000 replicates).\n* Estimated from tokens at list "
             "price (Mammoth-1 USD 0.10/1M input; Sarvam INR 4/1M input at 94.94 INR/USD). Italic: LLM judges.",
             fontsize=8, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(output, dpi=200, bbox_inches="tight")
    with plt.rc_context({"pdf.fonttype": 42, "svg.fonttype": "none"}):
        for suffix in (".pdf", ".svg"):
            fig.savefig(output.with_suffix(suffix), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--chart", type=Path, default=HERE / "judge_cost_per_evaluation.png")
    args = parser.parse_args()

    data = {model: evaluations(RUNS / folder) for model, (folder, _, _) in MODELS.items()}
    for r in data[MAMMOTH]:
        r["cost"] = r["input_tokens"] * MAMMOTH_USD_PER_M_INPUT / 1e6
    boot = Bootstrap(sorted({r["case"] for r in data[MAMMOTH]}))
    mean, lo, hi = boot.mean_ci(data[MAMMOTH], "cost")
    mammoth = {"total": sum(r["cost"] for r in data[MAMMOTH]), "mean": mean, "lo": lo, "hi": hi}
    print(f"Mammoth-1 estimated cost: total ${mammoth['total']:.6f}, mean ${mean:.8f} [{lo:.8f}, {hi:.8f}]")

    update_workbook(args.source, args.output, mammoth, data, boot)
    print(f"saved {args.output} (bootstrap reproduced the workbook's existing CIs)")

    # Chart values come from the updated workbook, so chart and sheet always agree.
    sheet = load_workbook(args.output, keep_vba=True)["Supplement"]
    col = header_index(sheet)
    rows = []
    for row in sheet.iter_rows(min_row=2, values_only=True):
        if row[0] in MODELS:
            _, label, colour = MODELS[row[0]]
            rows.append({"model": row[0], "label": label, "colour": colour, "llm": row[0] in LLM_JUDGES,
                         "estimated": row[0] in {MAMMOTH, "sarvam-prism"},
                         "total": row[col["Total estimated cost, saved reports (USD)"]],
                         "mean": row[col["Mean estimated cost (USD)"]],
                         "lo": row[col["Cost CI lower"]], "hi": row[col["Cost CI upper"]]})
    chart(rows, args.chart)
    with open(args.chart.with_suffix(".csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "label", "total_cost_usd", "mean_cost_per_evaluation_usd", "ci_lower", "ci_upper",
                         "estimated"])
        for r in sorted(rows, key=lambda r: -r["mean"]):
            writer.writerow([r["model"], r["label"], r["total"], r["mean"], r["lo"], r["hi"], r["estimated"]])
            print(f"{r['label']:<18} mean ${r['mean']:.6f}  95% CI [{r['lo']:.6f}, {r['hi']:.6f}]  "
                  f"total ${r['total']:.4f}")
    print(f"saved {args.chart} (+ .pdf, .svg, .csv)")


if __name__ == "__main__":
    main()
