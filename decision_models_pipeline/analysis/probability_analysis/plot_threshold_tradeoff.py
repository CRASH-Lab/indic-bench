"""Graph 7 on its own: total errors if the judge's award threshold were moved.

For each threshold from 0.25 to 0.75, decisions whose mean probability now falls
on the other side flip. Red = physician-flagged errors still wrong; amber = new
errors from correct decisions that flip; "fixes N" = flagged errors a flip corrects.

Run from the repository root (Jev by default):

    python decision_models_pipeline/analysis/probability_analysis/plot_threshold_tradeoff.py

or for another decision model replayed on the same transcripts:

    python decision_models_pipeline/analysis/probability_analysis/plot_threshold_tradeoff.py         --run-dir decision_models_pipeline/clef-english-v1 --name "Clef" --prefix clef         --out-dir decision_models_pipeline/analysis/probability_analysis/clef
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from jev_probability_analysis import AMBER, HERE, INK, MUTED, RED, RUN, SHEET, load_data, style


def threshold_tradeoff(data: pd.DataFrame, current: float, output: Path, name: str) -> None:
    thresholds = np.round(np.arange(0.25, 0.751, 0.05), 2)
    p, awarded, flagged = data["probability"].to_numpy(), data["awarded"].to_numpy(), data["error"].to_numpy()
    counts = []
    for t in thresholds:
        if t > current:
            flips = awarded & (p < t)
        elif t < current:
            flips = ~awarded & (p >= t)
        else:
            flips = np.zeros(len(p), dtype=bool)
        counts.append((int((flagged & ~flips).sum()), int((~flagged & flips).sum()), int((flagged & flips).sum())))
    still = np.array([c[0] for c in counts])
    new = np.array([c[1] for c in counts])
    print(f"\n7. THRESHOLD TRADE-OFF (total errors if {name}'s award threshold moved)")
    for t, c in zip(thresholds, counts):
        print(f"   {t:.2f}: still wrong={c[0]:>3}  new={c[1]:>3}  fixed={c[2]:>3}  total={c[0] + c[1]}")

    fig, ax = plt.subplots(figsize=(12, 6))
    width = 0.035
    ax.bar(thresholds, still, width, color=RED, label="Physician-flagged errors still wrong")
    ax.bar(thresholds, new, width, bottom=still, color=AMBER, label="New errors: correct decisions that flip")
    for t, s, n, c in zip(thresholds, still, new, counts):
        ax.text(t, s + n + 3, str(s + n), ha="center", fontsize=9, color=INK,
                fontweight="bold" if t == current else "normal")
        if c[2]:
            ax.text(t, -12, f"fixes {c[2]}", ha="center", fontsize=7.5, color=MUTED)
    ax.set_xticks(thresholds)
    ax.set_xticklabels([f"{t:.2f}" for t in thresholds], fontsize=9, color=INK)
    ax.set_xlabel("Award threshold", color=INK)
    ax.set_ylabel("Errors", color=INK)
    ax.set_ylim(-18, (still + new).max() * 1.15)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    best = thresholds[int(np.argmin(still + new))]
    ax.set_title(f"7. All 10 cases: total errors if {name} used a different threshold "
                 f"(current {current:.2f}; lowest total at {best:.2f})", loc="left", fontsize=11, color=INK)
    ax.legend(loc="upper center", frameon=False, fontsize=9, ncol=2)
    style(ax, grid_axis="y")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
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
    output = args.out_dir / f"{args.prefix}_threshold_tradeoff.png"
    threshold_tradeoff(data, threshold, output, args.name)
    print(f"\nsaved {output}")


if __name__ == "__main__":
    main()
