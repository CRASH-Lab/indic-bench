"""Table: physician-flagged errors per probability bin, one row per decision model.

Rows are the decision models in ``decision_models.yaml`` (Laya left out by
default); columns are 5 probability bins (0-0.2, ..., 0.8-1.0; the last bin
includes 1.0) followed by each model's total errors, decisions and error rate.
Each cell is the number of R1/R3 rubric decisions in that bin where the model's
award disagrees with the physician (for Jev, the sheet's Mismatch column, as in
``jev_probability_analysis.py``). Cell shading grows with the count.

LLM judges give no probability, so they cannot be binned and are not shown.
Run from the repository root:

    python decision_models_pipeline/analysis/error_bins_table/plot_error_bins_table.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

import sys

# Shared code lives in sibling graph folders.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "probability_analysis"))

from jev_probability_analysis import SHEET, load_data

HERE = Path(__file__).resolve().parent
JEV = HERE.parents[1]  # decision_models_pipeline/
REGISTRY = JEV / "decision_models.yaml"
EDGES = np.linspace(0, 1, 6)
INK = "#1f2933"
MUTED = "#5f6b76"
ACCENT = "#1f7a85"  # darkest cell and the highlighted model
RULE = "#d0d5da"
SHADE = LinearSegmentedColormap.from_list("errors", ["#eef5f6", "#a9cdd2", ACCENT])
LABELS = {"Jev": "Jev"}


def models(exclude: set[str]) -> list[dict]:
    raw = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    return [{"name": m["name"], "label": LABELS.get(m["name"], m.get("label", m["name"])),
             "run_dir": JEV / m["run_dir"], "reference": bool(m.get("reference", False))}
            for m in raw["decision_models"] if m["name"] not in exclude]


def bin_counts(run_dir: Path, sheet: Path, is_jev: bool) -> dict:
    data, _ = load_data(run_dir, sheet, is_jev=is_jev)
    p = data["probability"].to_numpy()
    errors = data["error"].to_numpy()
    index = np.clip(np.digitize(p, EDGES[1:-1], right=False), 0, len(EDGES) - 2)
    counts = [int(errors[index == b].sum()) for b in range(len(EDGES) - 1)]
    sizes = [int((index == b).sum()) for b in range(len(EDGES) - 1)]
    return {"errors": counts, "decisions_per_bin": sizes, "total": int(errors.sum()), "decisions": len(p)}


def draw(rows: list[dict], output: Path, highlight: str) -> None:
    bins = [f"{lo:.1f}–{hi:.1f}" for lo, hi in zip(EDGES[:-1], EDGES[1:])]
    name_w, cell_w, row_h, gap = 3.0, 1.05, 0.46, 0.06
    width = name_w + cell_w * len(bins)
    height = row_h * (len(rows) + 2.9)
    fig, ax = plt.subplots(figsize=(width * 1.05, height * 1.05))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")

    peak = max(max(r["errors"]) for r in rows)
    header_y = row_h * 1.35
    ax.text(name_w + cell_w * len(bins) / 2, row_h * 0.45, "Physician-flagged errors in each probability range",
            ha="center", va="center", fontsize=11.5, color=MUTED)
    for i, label in enumerate(bins):
        ax.text(name_w + cell_w * (i + 0.5), header_y, label, ha="center", va="center",
                fontsize=11, fontweight="bold", color=MUTED)
    ax.text(0.1, row_h * 2.25, "Decision models (R1/R3)", ha="left", va="center", fontsize=13,
            fontweight="bold", color=INK)
    ax.plot([0, width], [row_h * 2.7] * 2, color=RULE, linewidth=1)

    top = row_h * 2.85
    for r_i, r in enumerate(rows):
        y = top + r_i * row_h
        centre = y + row_h / 2
        is_highlight = r["name"] == highlight
        ax.text(0.1, centre, r["label"], ha="left", va="center", fontsize=12.5,
                color=ACCENT if is_highlight else INK, fontweight="bold" if is_highlight else "normal")
        for b, count in enumerate(r["errors"]):
            shade = count / peak if peak else 0
            ax.add_patch(Rectangle((name_w + cell_w * b + gap / 2, y + gap / 2), cell_w - gap, row_h - gap,
                                   facecolor=SHADE(shade), edgecolor="none"))
            ax.text(name_w + cell_w * (b + 0.5), centre, str(count), ha="center", va="center", fontsize=11.5,
                    fontweight="bold", color="white" if shade > 0.6 else INK)

    fig.savefig(output, dpi=200, bbox_inches="tight", facecolor="white")
    # Editable copies (e.g. for Canva): text stays real text.
    with plt.rc_context({"pdf.fonttype": 42, "svg.fonttype": "none"}):
        for suffix in (".pdf", ".svg"):
            fig.savefig(output.with_suffix(suffix), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sheet", type=Path, default=SHEET)
    parser.add_argument("--exclude", nargs="*", default=["Laya"], help="model names to leave out")
    parser.add_argument("--highlight", default="Jev", help="model row to emphasise")
    parser.add_argument("--output", type=Path, default=HERE / "error_bins_table.png")
    args = parser.parse_args()

    rows = []
    for m in models(set(args.exclude)):
        rows.append({**m, **bin_counts(m["run_dir"], args.sheet, is_jev=m["reference"])})
    rows.sort(key=lambda r: r["total"])

    with open(args.output.with_suffix(".csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        bins = [f"{lo:.1f}-{hi:.1f}" for lo, hi in zip(EDGES[:-1], EDGES[1:])]
        writer.writerow(["model"] + [f"errors_{b}" for b in bins] + [f"decisions_{b}" for b in bins]
                        + ["total_errors", "decisions", "error_rate"])
        for r in rows:
            writer.writerow([r["name"]] + r["errors"] + r["decisions_per_bin"]
                            + [r["total"], r["decisions"], round(r["total"] / r["decisions"], 6)])
            print(f"{r['name']:<12} errors per bin {r['errors']}  total {r['total']}/{r['decisions']}")
    draw(rows, args.output, args.highlight)
    print(f"saved {args.output} (+ .pdf, .svg, .csv)")


if __name__ == "__main__":
    main()
