"""Accuracy leaderboard: one bar per judge, Gemini 3.8 Flash as the LLM baseline.

Bars: accuracy = share of the 8,496 rubric decisions (R1, R2, R3) where the
judge's Yes/No matches the physician's (as in the comparison workbook and the
quality-vs-latency graph), from most to least accurate. Whiskers are 95%
case-cluster bootstrap confidence intervals. A dotted line marks the LLM
baseline (Gemini 3.8 Flash), a dashed line the best judge, and an arrow the gap
between them. The y-axis is broken between 0 and 90 so the differences are visible.
Each bar has its maker's logo underneath and the same colour as in the cost
chart (``update_cost_latency_workbook.MODELS``).

Logos are the sites' own favicons (Google favicon service, 256 px) saved in
``logos/``. Laya is left out. Run from the repository root:

    python decision_models_pipeline/analysis/accuracy_bars/plot_accuracy_bars.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from PIL import Image

import sys

# Shared code lives in sibling graph folders.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quality_vs_latency"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cost_per_evaluation"))

from plot_quality_latency import JEV, WORKBOOK, judges, load_truth, measure, workbook_metric
from update_cost_latency_workbook import MODELS

HERE = Path(__file__).resolve().parent
LOGOS = HERE / "logos"
LOGO_FILES = {
    "Jev": "typesafe.png", "Clef": "cloudflare.png", "DrexMax": "nace.png", "GPT6Luna": "openai.png",
    "Mammoth1": "baseten.png", "PplxDecider": "perplexity.png", "SarvamPrism": "sarvam.png",
    "Gemini38Flash": "gemini.png", "DeepSeekV4Flash": "deepseek.png",
}
LABELS = {"Gemini38Flash": "Gemini 3.8 Flash", "DeepSeekV4Flash": "DeepSeek V4 Flash", "Jev": "Jev"}
COLOURS = {label: colour for _, label, colour in MODELS.values()}
INK, MUTED, GRID = "#1f2933", "#8a8a8a", "#ececec"
BEST_COLOUR, REF_COLOUR, GAP_COLOUR = "#e8590c", "#1f2933", "#2563eb"
# Match the paper figure's CSS-like sans-serif stack. Matplotlib selects the
# first installed face; this machine currently resolves the stack to Arial.
FONT_STACK = ["Inter", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]
ACTIVE_FONT = next(
    (name for name in FONT_STACK
     if any(font.name == name for font in font_manager.fontManager.ttflist)),
    "DejaVu Sans",
)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": FONT_STACK})
# Broken axis: 0 at the bottom, then 90-100 at one unit per percentage point.
FLOOR, BREAK_GAP = 90.0, 2.0


def pos(value: float) -> float:
    """Accuracy (%) -> plot height on the broken axis."""
    return 0.0 if value <= 0 else BREAK_GAP + (value - FLOOR)


def logo(name: str, size: int = 34) -> OffsetImage:
    image = Image.open(LOGOS / LOGO_FILES[name]).convert("RGBA")
    image.thumbnail((size * 4, size * 4))
    return OffsetImage(np.asarray(image), zoom=size / max(image.size))


def two_lines(label: str) -> str:
    head, _, tail = label.rpartition(" ")
    return f"{head}\n{tail}" if head else label


def plot(rows: list[dict], reference: str, output: Path) -> None:
    ref = next(r for r in rows if r["name"] == reference)
    order = sorted(rows, key=lambda r: -r["accuracy"])  # every judge, most to least accurate
    best = next(r for r in order if r is not ref)
    ref_acc, best_acc = ref["accuracy"] * 100, best["accuracy"] * 100

    fig, ax = plt.subplots(figsize=(13, 6.6))
    fig.patch.set_facecolor("white")
    x = np.arange(len(order))
    for i, r in enumerate(order):
        acc = r["accuracy"] * 100
        ax.bar(i, pos(acc), width=0.5, color=COLOURS[r["label"]], zorder=2)
        yerr = [[pos(acc) - pos(r["accuracy_lo"] * 100)],
                [pos(r["accuracy_hi"] * 100) - pos(acc)]]
        # Match the cost chart: a white underlay keeps the dark whisker legible
        # against every brand-coloured bar.
        for colour, width, cap, z in (("white", 3, 2.5, 3), (INK, 1, 1, 3.1)):
            ax.errorbar(i, pos(acc), yerr=yerr, fmt="none", ecolor=colour,
                        elinewidth=width, capsize=4, capthick=cap, zorder=z)
        ax.text(i, pos(r["accuracy_hi"] * 100) + 0.12, f"{acc:.1f}",
                ha="center", va="bottom", fontsize=12,
                fontweight="bold", color=INK)
        ab = AnnotationBbox(logo(r["name"]), (i, 0), xybox=(0, -62), xycoords=("data", "axes fraction"),
                            boxcoords="offset points", frameon=False, box_alignment=(0.5, 0.5))
        ax.add_artist(ab)

    # Reference (dotted) and best-judge (dashed) lines, with the gap arrow between them.
    right = len(order) + 1.6  # lines run into a right-hand margin that holds the labels
    ax.plot([-0.45, right], [pos(ref_acc)] * 2, linestyle=(0, (1, 2.2)), color=REF_COLOUR, linewidth=1.8,
            zorder=3)
    ax.plot([-0.45, right], [pos(best_acc)] * 2, linestyle=(0, (5, 3)), color=BEST_COLOUR, linewidth=1.4,
            zorder=3)
    # Labels and the gap arrow live in an empty margin right of the last bar.
    ax.text(right - 0.05, pos(best_acc) + 0.12, f"Best judge: {best['label']} ({best_acc:.1f}%)", ha="right",
            va="bottom", fontsize=10.5, fontweight="bold", color=BEST_COLOUR, zorder=4)
    ax.text(right - 0.05, pos(ref_acc) - 0.12, f"LLM Baseline\n({ref_acc:.1f}%)", ha="right",
            va="top", fontsize=10.5, fontweight="bold", color=REF_COLOUR, linespacing=1.2, zorder=4)
    arrow_x = len(order) - 0.45
    ax.annotate("", xy=(arrow_x, pos(best_acc)), xytext=(arrow_x, pos(ref_acc)),
                arrowprops={"arrowstyle": "<|-|>", "color": GAP_COLOUR, "linewidth": 1.8,
                            "shrinkA": 0, "shrinkB": 0, "mutation_scale": 14}, zorder=4)
    ax.text(arrow_x + 0.15, (pos(ref_acc) + pos(best_acc)) / 2,
            f"{best_acc - ref_acc:.1f}-point gap\n{best['label']} vs\nLLM Baseline",
            ha="left", va="center", fontsize=11, fontweight="bold", color=GAP_COLOUR, linespacing=1.25,
            zorder=4)

    # Broken y-axis: ticks 0, 90 ... 100 and a break mark between 0 and 90.
    ticks = [0, 90, 92, 94, 96, 98, 100]
    ax.set_yticks([pos(t) for t in ticks])
    ax.set_yticklabels([str(t) for t in ticks], fontsize=11, color=INK)
    ax.set_ylim(0, pos(100) + 0.3)
    # Two short slanted strokes across the y-axis between 0 and 90 (x in axes fraction, y in data).
    ax.add_patch(plt.Rectangle((-0.012, BREAK_GAP / 2 - 0.22), 0.024, 0.44, color="white",
                               transform=ax.get_yaxis_transform(), clip_on=False, zorder=5))
    for dy in (-0.15, 0.15):
        ax.plot([-0.012, 0.012], [BREAK_GAP / 2 + dy - 0.1, BREAK_GAP / 2 + dy + 0.1], color=BEST_COLOUR,
                linewidth=1.6, transform=ax.get_yaxis_transform(), clip_on=False, zorder=6)
    ax.set_ylabel("Accuracy vs physician (%)", fontsize=11.5, fontweight="bold", color=INK, labelpad=10)

    ax.set_xticks(x)
    ax.set_xticklabels([two_lines(r["label"]) for r in order], fontsize=9.5, fontweight="bold", color=INK,
                       linespacing=1.1)
    for label, r in zip(ax.get_xticklabels(), order):
        if r["kind"] == "LLM judge":
            label.set_fontstyle("italic")
    ax.set_xlim(-0.6, right)
    ax.grid(axis="y", color=GRID, linewidth=0.8, linestyle=(0, (2, 3)), zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#555555")
    ax.spines["bottom"].set_color("#555555")
    ax.tick_params(length=0, pad=6)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.95, bottom=0.25)
    fig.savefig(output, dpi=200, facecolor="white")
    with plt.rc_context({"pdf.fonttype": 42, "svg.fonttype": "none"}):
        for suffix in (".pdf", ".svg"):
            fig.savefig(output.with_suffix(suffix), facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sheet", type=Path, default=JEV / "10 cases (ground truth + Jev) rubrics - Sheet2.csv")
    parser.add_argument("--workbook", type=Path, default=WORKBOOK,
                        help="source of the total error-rate 95%% CIs used for the accuracy whiskers")
    parser.add_argument("--reference", default="Gemini38Flash", help="judge marked by the dotted LLM Baseline line")
    parser.add_argument("--exclude", nargs="*", default=["Laya"])
    parser.add_argument("--output", type=Path, default=HERE / "accuracy_bars.png")
    args = parser.parse_args()

    truth = load_truth(args.sheet)
    rows = [{**j, **measure(j["run_dir"], truth), "label": LABELS.get(j["name"], j["label"])}
            for j in judges(set(args.exclude))]
    error_rates = workbook_metric(args.workbook, group="Error Rate")
    for r in rows:
        if r["name"] not in error_rates:
            raise SystemExit(f"{args.workbook.name} has no error-rate row for {r['name']}")
        error, error_lo, error_hi = error_rates[r["name"]]
        # Accuracy = 1 - error rate, so the interval endpoints reverse.
        r["accuracy_lo"], r["accuracy_hi"] = 1 - error_hi, 1 - error_lo
        if not np.isclose(r["accuracy"], 1 - error):
            raise SystemExit(f"accuracy does not match {args.workbook.name} for {r['name']}")
    missing = [r["name"] for r in rows if r["name"] not in LOGO_FILES or r["label"] not in COLOURS]
    if missing:
        raise SystemExit(f"no logo or colour for {missing}")
    plot(rows, args.reference, args.output)
    with open(args.output.with_suffix(".csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["judge", "kind", "accuracy_pct", "accuracy_ci_lower_pct",
                         "accuracy_ci_upper_pct", "decisions", "colour", "logo"])
        for r in sorted(rows, key=lambda r: -r["accuracy"]):
            writer.writerow([r["label"], r["kind"], round(r["accuracy"] * 100, 4),
                             round(r["accuracy_lo"] * 100, 4), round(r["accuracy_hi"] * 100, 4),
                             r["decisions"], COLOURS[r["label"]], LOGO_FILES[r["name"]]])
            print(f"{r['label']:<18} {r['accuracy']:.2%}  "
                  f"95% CI [{r['accuracy_lo']:.2%}, {r['accuracy_hi']:.2%}]")
    print(f"saved {args.output} (+ .pdf, .svg, .csv); font: {ACTIVE_FONT}")


if __name__ == "__main__":
    main()
