"""Graph 1 on its own: every R1/R3 decision by probability, one row per case.

Decisions where the judge agrees with the physician are green dots; the
physician-flagged errors are slightly larger red circles. The shaded band in
each row runs from the lowest to the highest error probability in that case.

Run from the repository root (Jev by default):

    python decision_models_pipeline/analysis/probability_analysis/plot_probabilities_by_case.py

or for another decision model replayed on the same transcripts:

    python decision_models_pipeline/analysis/probability_analysis/plot_probabilities_by_case.py \
        --run-dir decision_models_pipeline/clef-english-v1 --name "Clef" --prefix clef \
        --out-dir decision_models_pipeline/analysis/probability_analysis/clef
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from jev_probability_analysis import HERE, INK, MUTED, RUN, SHEET, load_data, style

MATCH = "#008300"  # decisions where the judge = physician (the D-068 green)
ERROR = "#e34948"  # physician-flagged errors (the D-076 red)
BAND = MATCH       # lowest-to-highest error band, drawn faintly
MATCH_SIZE = 9
ERROR_SIZE = 22    # a little larger than a matching decision


def plot_by_case(data: pd.DataFrame, threshold: float, output: Path, name: str) -> None:
    cases = sorted(data["CaseID"].unique())
    groups = [(f"All {len(cases)} cases", data)] + [(case, data[data["CaseID"] == case]) for case in cases]
    fig, ax = plt.subplots(figsize=(12, 8.5))
    rng = np.random.default_rng(0)
    ticks = []
    print("\n1. ERROR RANGE BY CASE (lowest to highest error probability)")
    print(f"   {'case':<13} {'decisions':>9} {'errors':>7} {'lowest':>7} {'highest':>8} {'decisions in range':>20}")
    for row, (label, items) in enumerate(groups):
        y = row + (0 if row == 0 else 0.6)
        ticks.append(y)
        normal, flagged = items[~items["error"]], items[items["error"]]
        low, high = flagged["probability"].min(), flagged["probability"].max()
        in_band = int(items["probability"].between(low, high).sum())
        print(f"   {label:<13} {len(items):>9} {len(flagged):>7} {low:>7.3f} {high:>8.3f} "
              f"{in_band:>8}/{len(items):<5} ({in_band / len(items):.0%})")
        ax.add_patch(plt.Rectangle((low, y - 0.42), high - low, 0.84, color=BAND, alpha=0.10,
                                   linewidth=0, zorder=0))
        for edge in (low, high):
            ax.plot([edge, edge], [y - 0.42, y + 0.42], color=BAND, linewidth=1, linestyle=":")
        ax.scatter(normal["probability"], y + rng.uniform(-0.3, 0.3, len(normal)), s=MATCH_SIZE,
                   color=MATCH, alpha=0.3, linewidths=0, zorder=2)
        ax.scatter(flagged["probability"], y + rng.uniform(-0.3, 0.3, len(flagged)), s=ERROR_SIZE,
                   color=ERROR, marker="o", edgecolors=INK, linewidths=0.6, zorder=3)
        ax.text(1.015, y, f"{low:.2f} - {high:.2f}   {in_band}/{len(items)} in range "
                f"({in_band / len(items):.0%}),  {len(flagged)} errors",
                transform=ax.get_yaxis_transform(), fontsize=8.5, color=INK, va="center")
    ax.set_yticks(ticks)
    ax.set_yticklabels([g[0] for g in groups], fontsize=9.5, color=INK)
    ax.set_ylim(ticks[-1] + 0.7, -0.7)
    ax.set_xlim(0, 1)
    ax.set_xticks(np.linspace(0, 1, 11))
    ax.axvline(threshold, color=MUTED, linestyle="--", linewidth=1)
    ax.text(threshold, ticks[-1] + 0.65, f" award threshold {threshold:.2f}", color=MUTED,
            fontsize=8, va="bottom")
    ax.scatter([], [], s=20, color=MATCH, alpha=0.5, label=f"Decision where {name} = physician")
    ax.scatter([], [], s=ERROR_SIZE, color=ERROR, edgecolors=INK, linewidths=0.6,
               label=f"Physician-flagged {name} error")
    ax.fill_between([], [], color=BAND, alpha=0.2, label="Lowest to highest error probability")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, frameon=False, fontsize=9)
    ax.set_xlabel(f"{name} mean probability (noul) over 3 samples", color=INK)
    ax.set_title(f"1. {name} rubric probabilities across {len(cases)} cases ({len(data)} R1/R3 decisions, "
                 f"{int(data['error'].sum())} physician-flagged errors)", loc="left", fontsize=12, color=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", default=RUN, type=Path)
    parser.add_argument("--sheet", default=SHEET, type=Path)
    parser.add_argument("--out-dir", default=HERE, type=Path)
    parser.add_argument("--name", default="Jev English", help="judge label used in figure text")
    parser.add_argument("--prefix", default="jev", help="start of the output file name")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data, threshold = load_data(args.run_dir, args.sheet, is_jev=args.run_dir.resolve() == RUN.resolve())
    output = args.out_dir / f"{args.prefix}_probabilities_by_case.png"
    plot_by_case(data, threshold, output, args.name)
    print(f"\nsaved {output}")


if __name__ == "__main__":
    main()
