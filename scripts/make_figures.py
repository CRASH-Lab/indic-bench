"""Draw the paper's figures from the committed scores. No API calls.

Inputs:  data/physician_labels.csv, results/judges/*/ (judge reports, text removed),
         figures/logos/*.png (provider logos under the bars of Figs. 1 and 3)
Outputs: figures/fig1_accuracy_judge_colours.pdf  Fig. 1   accuracy with 95% CIs
         figures/fig3_credits.pdf                 Fig. 3   missed and false credit
         figures/fig4_time.pdf                    Fig. 4   accuracy vs median time
         figures/figS2_confusion.pdf              Fig. S2  confusion matrices
         figures/figS3_roc.pdf                    Fig. S3  ROC curves (decision models)
         figures/figure_data.csv                  every number drawn in Figs. 1, 3, 4 and S2
Keys:    none
Cost:    free (offline). Needs: pip install -e ".[analysis]"

Run from anywhere:

    python scripts/make_figures.py            # all figures
    python scripts/make_figures.py --png      # also a 300-dpi PNG of each, for checking

What is computed (all 8,496 rubric evaluations, R1 + R2 + R3, unless stated):

- A rubric evaluation is "met" when its score is nonzero; for R2, any matched
  rank counts as met. This holds for the physician reference and every judge.
- Accuracy = share of evaluations where the judge's met/not met matches the
  physician's. Missed credit = physician met, judge not met; false credit =
  physician not met, judge met.
- 95% CI = percentile interval of 20,000 bootstrap resamples of the 180
  conversations (case x doctor model x language), the same draws for every
  judge: NumPy Generator(PCG64(20261107)), conversations sorted by
  (case, doctor, language), trimmed and case-folded. This reproduces the CIs of
  the paper's agreement workbook (results/sheets/judge_agreement_metrics.xlsx).
- Time = each judge report's own wall time per conversation
  (run.duration_seconds); median and interquartile range over 180 conversations.
- Fig. S3 only: R1 and R3 (8,316 evaluations; R2 has no decision-model
  probability), score = the decision model's probability that the item is met,
  read by the probability analysis's load_data().

Figs. 1, 3 and 4 draw values rounded to two decimals (percent and seconds), the
precision of the paper's tables, exactly as the published figures do.
Fig. S1 (a transcript excerpt) is typeset in LaTeX and is not drawn here.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, OffsetImage  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import NullFormatter, ScalarFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "data" / "physician_labels.csv"
JUDGE_RUNS = ROOT / "results" / "judges"
FIGURES = ROOT / "figures"
LOGOS = FIGURES / "logos"
PROBABILITY_ANALYSIS = ROOT / "decision_models_pipeline" / "analysis" / "probability_analysis"

# Paper name, judge type, run folder under results/judges, logo file. Order of Table 1.
JUDGES = [
    ("Jev 1.14", "decision", "jev1.14-english-v1", "jev"),
    ("Clef", "decision", "clef-english-v1", "clef"),
    ("Drex Max", "decision", "drex-max-english-v1", "drex"),
    ("GPT-6 Luna (Decisions API)", "decision", "gpt-6-luna-decisions-english-v1", "gpt6luna"),
    ("Mammoth-1", "decision", "mammoth-1-baseten-english-v1", "mammoth"),
    ("Pplx Decider v1.2", "decision", "pplx-decider-v1.2-english-v1", "pplx"),
    ("Sarvam Prism", "decision", "sarvam-prism-english-v1", "sarvam"),
    ("Gemini 3.8 Flash", "llm", "llm-gemini-3.8-flash-v3_2-english-v1", "gemini"),
    ("DeepSeek V4 Flash", "llm", "llm-deepseek-v4-flash-v3_2-english-v1", "deepseek"),
]
BASELINE = "Gemini 3.8 Flash"  # the LLM baseline of Fig. 1
BOOTSTRAP_SEED, BOOTSTRAP_SAMPLES = 20261107, 20_000
ROC_CUTOFF = 0.5  # pre-specified: rubric item met if p >= 0.5

# --- style: one font, nothing below 7 pt, white background, full text width ----
TEXT_WIDTH_IN = 468 / 72
JUDGE_COLOURS = {
    "Jev 1.14": "#D946A8", "Clef": "#EE7D3B", "Drex Max": "#3D4450",
    "GPT-6 Luna (Decisions API)": "#10A37F", "Mammoth-1": "#76B900",
    "Pplx Decider v1.2": "#0E7C86", "Sarvam Prism": "#F5A524",
    "Gemini 3.8 Flash": "#4285F4", "DeepSeek V4 Flash": "#5B6CF9",
}
TICK = {
    "Jev 1.14": "Jev 1.14", "Clef": "Clef", "Drex Max": "Drex\nMax",
    "GPT-6 Luna (Decisions API)": "GPT-6\nLuna\n(Decisions\nAPI)", "Mammoth-1": "Mammoth-1",
    "Pplx Decider v1.2": "Pplx\nDecider\nv1.2", "Sarvam Prism": "Sarvam\nPrism",
    "Gemini 3.8 Flash": "Gemini\n3.8 Flash", "DeepSeek V4 Flash": "DeepSeek\nV4 Flash",
}
# where each direct label sits in Fig. 4 (points: dx, dy, alignment)
LABEL_OFFSETS = {
    "Jev 1.14": (0, 9, "center"),
    "Pplx Decider v1.2": (-7, 6, "right"),
    "GPT-6 Luna (Decisions API)": (-7, -6, "right"),
    "Clef": (6, -9, "left"),
    "Drex Max": (0, 9, "center"),
    "Mammoth-1": (0, 9, "center"),
    "Sarvam Prism": (0, -10, "center"),
    "Gemini 3.8 Flash": (0, 9, "center"),
    "DeepSeek V4 Flash": (0, -10, "center"),
}
LOGO_HEIGHT_PT = 13
PAPER_MATPLOTLIB = "3.11.2"  # version that drew the published figures (needs Python >= 3.11)
# Raster parts of the PDFs (logos, Fig. S2 heatmaps) are embedded at 200 dpi, as published.
PDF_IMAGE_DPI = 200
# Axes boxes of the published figures, in points from the bottom-left corner
# (x, y, width, height), one per axes in drawing order. They are applied after
# tight_layout so every matplotlib version gives the published layout. If a
# change makes a label no longer fit, delete the entry: tight_layout then decides.
PUBLISHED_AXES = {
    "fig1_accuracy_judge_colours": [(40.988, 74.520, 412.972, 162.581)],
    "fig3_credits": [(40.988, 74.520, 412.972, 151.240)],
    "fig4_time": [(36.539, 34.640, 422.821, 172.720)],
    "figS2_confusion": [(x, y, 111.921, 111.921) for y in (321.870, 177.550, 33.230)
                        for x in (50.515, 198.977, 347.439)],
}

plt.rcParams.update({
    "font.family": "sans-serif",
    # DejaVu Sans ships with matplotlib, so every machine draws the same glyphs.
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "hatch.linewidth": 1.0,
})


# --- data ---------------------------------------------------------------------
def _judge_scores(run_dir: Path, keys: list[tuple[str, str, str]]):
    """Per-rubric awarded scores and wall time of the one report per conversation."""
    scores, durations = {}, []
    for case, model, language in keys:
        reports = list((run_dir / case / model / language.lower()).glob(f"{case}_judge_*.json"))
        if len(reports) != 1:
            raise ValueError(f"{run_dir.name}: expected one report for {case} {model} {language}, "
                             f"found {len(reports)}")
        report = json.loads(reports[0].read_text(encoding="utf-8"))
        s = {item["rubric_id"]: item["awarded_score"]
             for axis in ("R1_elicitation", "R3_management")
             for item in report[axis]["rubric_results"]}
        s["R2"] = report["R2_diagnosis"]["score_out_of_100"]
        scores[(case, model, language)] = s
        durations.append(float(report["run"]["duration_seconds"]))
    return scores, np.array(durations)


def compute() -> tuple[list[dict], dict]:
    with open(LABELS, encoding="utf-8") as handle:
        labels = [r for r in csv.DictReader(handle) if r["CaseID"]]
    reference = np.array([float(r["PhysicianScore"]) != 0 for r in labels])
    if not (reference == np.array([r["PhysicianScore-y/n"] == "Yes" for r in labels])).all():
        raise ValueError("PhysicianScore and PhysicianScore-y/n disagree")

    item_conv = [(r["CaseID"], r["Model"], r["Language"]) for r in labels]
    conversations = sorted({tuple(p.strip().casefold() for p in k) for k in item_conv})
    index = {k: i for i, k in enumerate(conversations)}
    conv_of_item = np.array([index[tuple(p.strip().casefold() for p in k)] for k in item_conv])
    n_conv = len(conversations)
    items_per_conv = np.bincount(conv_of_item, minlength=n_conv)
    draws = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED)).integers(
        0, n_conv, size=(BOOTSTRAP_SAMPLES, n_conv))
    sample_items = items_per_conv[draws].sum(axis=1)
    keys = sorted(set(item_conv))

    rows = []
    for name, group, run, logo in JUDGES:
        scores, durations = _judge_scores(JUDGE_RUNS / run, keys)
        judge = np.array([float(scores[k][r["RubricID"]]) != 0 for k, r in zip(item_conv, labels)])
        correct = judge == reference
        correct_per_conv = np.bincount(conv_of_item, weights=correct, minlength=n_conv)
        ci_low, ci_high = np.percentile(correct_per_conv[draws].sum(axis=1) / sample_items, [2.5, 97.5])
        q1, median, q3 = np.percentile(durations, [25, 50, 75])
        rows.append({
            "judge": name, "group": group, "run": run, "logo": logo,
            "n": len(labels), "physician_met": int(reference.sum()),
            "accuracy": round(100 * correct.mean(), 2),
            "ci_low": round(100 * ci_low, 2), "ci_high": round(100 * ci_high, 2),
            "missed_credit": int((reference & ~judge).sum()),
            "false_credit": int((~reference & judge).sum()),
            "median_time_s": round(median, 2), "time_q1_s": round(q1, 2), "time_q3_s": round(q3, 2),
            "conversations": len(durations),
        })
    return rows, compute_roc()


def compute_roc() -> list[dict]:
    from sklearn.metrics import roc_auc_score, roc_curve

    sys.path.insert(0, str(PROBABILITY_ANALYSIS))
    from jev_probability_analysis import load_data

    out = []
    for name, group, run, _ in JUDGES:
        if group != "decision":
            continue
        data, _ = load_data(JUDGE_RUNS / run, LABELS, is_jev=run.startswith("jev"))
        truth = data["truly_met"].astype(int).to_numpy()
        score = data["probability"].astype(float).to_numpy()
        fpr, tpr, _ = roc_curve(truth, score)
        called = score >= ROC_CUTOFF
        out.append({"name": name, "fpr": fpr, "tpr": tpr, "auc": float(roc_auc_score(truth, score)),
                    "n": len(truth), "pos": int(truth.sum()),
                    "op": (called[truth == 0].mean(), called[truth == 1].mean())})
    return sorted(out, key=lambda r: -r["auc"])


# --- figures --------------------------------------------------------------------
def _group_spans(ax, rows, y):
    llm = [i for i, r in enumerate(rows) if r["group"] == "llm"]
    dec = [i for i, r in enumerate(rows) if r["group"] == "decision"]
    if llm:
        ax.axvspan(min(llm) - 0.5, max(llm) + 0.5, color="0.94", zorder=0, lw=0)
        ax.text((min(llm) + max(llm)) / 2, y, "LLM judges", ha="center", va="top", fontsize=7)
    if dec:
        ax.text((min(dec) + max(dec)) / 2, y, "System One decision models",
                ha="center", va="top", fontsize=7)


def _judge_ticks(ax, rows):
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([TICK[r["judge"]] for r in rows], fontsize=7)
    ax.tick_params(axis="x", length=0, pad=3)


def _logos(ax, rows):
    for i, r in enumerate(rows):
        path = LOGOS / f"{r['logo']}.png"
        if not path.exists():
            print(f"  note: {path.relative_to(ROOT)} missing, drawn without it")
            continue
        img = mpimg.imread(path)
        ax.add_artist(AnnotationBbox(
            OffsetImage(img, zoom=LOGO_HEIGHT_PT / img.shape[0]), (i, 0),
            xycoords=ax.get_xaxis_transform(), xybox=(0, -44), boxcoords="offset points",
            frameon=False, box_alignment=(0.5, 1)))


def fig_accuracy(rows, out):
    """Fig. 1: accuracy with 95% CIs, best judge vs the LLM baseline."""
    y0 = 88.6  # where the bars start; labelled "0"
    n = len(rows)
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 3.45))
    x = list(range(n))
    acc = [r["accuracy"] for r in rows]
    _group_spans(ax, rows, 99.6)
    ax.bar(x, [a - y0 for a in acc], bottom=y0, width=0.62,
           color=[JUDGE_COLOURS[r["judge"]] for r in rows], zorder=2)
    ax.errorbar(x, acc, yerr=[[r["accuracy"] - r["ci_low"] for r in rows],
                              [r["ci_high"] - r["accuracy"] for r in rows]],
                fmt="none", ecolor="black", elinewidth=0.7, capsize=2, zorder=3)
    for i, r in enumerate(rows):
        ax.text(i, r["ci_high"] + 0.15, f"{r['accuracy']:.1f}", ha="center", va="bottom", fontsize=7)

    best = max(rows, key=lambda r: r["accuracy"])
    base = next(r for r in rows if r["judge"] == BASELINE)
    right = n - 0.5
    xa = right + 0.35
    ax.hlines(best["accuracy"], -0.5, xa, colors="black", linestyles=(0, (4, 2)), lw=0.8, zorder=1)
    ax.hlines(base["accuracy"], -0.5, xa, colors="black", linestyles=":", lw=0.9, zorder=1)
    ax.annotate("", xy=(xa, best["accuracy"]), xytext=(xa, base["accuracy"]),
                arrowprops=dict(arrowstyle="<->", lw=0.8, color="black", shrinkA=0, shrinkB=0))
    ax.text(xa + 0.12, (best["accuracy"] + base["accuracy"]) / 2,
            f"+{best['accuracy'] - base['accuracy']:.1f}\npoints", ha="left", va="center", fontsize=7)
    ax.text(xa + 0.12, best["accuracy"], "Best judge", ha="left", va="center", fontsize=7)
    ax.text(xa + 0.12, base["accuracy"], "LLM baseline", ha="left", va="center", fontsize=7)

    # y axis: 0, then a break, then 90-100
    ax.set_ylim(y0, 100)
    ax.set_yticks([y0, 90, 92, 94, 96, 98, 100])
    ax.set_yticklabels(["0", "90", "92", "94", "96", "98", "100"])
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlim(-0.6, right + 1.45)
    ax.spines["bottom"].set_bounds(-0.6, right)
    yb = (89.3 - y0) / (100 - y0)  # axes fraction of the break
    for dy in (-0.012, 0.012):
        ax.plot([-0.012, 0.012], [yb + dy - 0.008, yb + dy + 0.008], transform=ax.transAxes,
                color="black", lw=0.7, clip_on=False, zorder=5)
    ax.plot([0, 0], [yb - 0.006, yb + 0.006], transform=ax.transAxes, color="white", lw=1.6,
            clip_on=False, zorder=4)
    _judge_ticks(ax, rows)
    fig.canvas.draw()
    _logos(ax, rows)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.30, right=0.97)
    return fig


def fig_credits(rows, out):
    """Fig. 3: solid bar = missed credit, hatched bar = false credit."""
    n = len(rows)
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 3.45))
    top = max(max(r["missed_credit"], r["false_credit"]) for r in rows)
    ymax = top * 1.22
    _group_spans(ax, rows, ymax * 0.985)
    w = 0.36
    for i, r in enumerate(rows):
        c = JUDGE_COLOURS[r["judge"]]
        ax.bar(i - w / 2, r["missed_credit"], width=w, color=c, zorder=2)
        ax.bar(i + w / 2, r["false_credit"], width=w, color="white", edgecolor=c,
               hatch="////", linewidth=0.7, zorder=2)
        ax.text(i - w / 2, r["missed_credit"] + top * 0.015, f"{r['missed_credit']}",
                ha="center", va="bottom", fontsize=7)
        ax.text(i + w / 2, r["false_credit"] + top * 0.015, f"{r['false_credit']}",
                ha="center", va="bottom", fontsize=7)
    ax.set_ylim(0, ymax)
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylabel("Rubric evaluations (n)")
    _judge_ticks(ax, rows)
    ax.legend(handles=[Patch(facecolor="0.35", label="Missed credit"),
                       Patch(facecolor="white", edgecolor="0.35", hatch="////", label="False credit")],
              frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, borderaxespad=0.2)
    _logos(ax, rows)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.30, right=0.97)
    return fig


def fig_time(rows, out):
    """Fig. 4: accuracy against median time per conversation (IQR bars)."""
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 3.0))
    for r in rows:
        c = JUDGE_COLOURS[r["judge"]]
        xerr = [[r["median_time_s"] - r["time_q1_s"]], [r["time_q3_s"] - r["median_time_s"]]]
        ax.errorbar(r["median_time_s"], r["accuracy"], xerr=xerr, fmt="o", ms=5, mec="black",
                    mew=0.4, color=c, ecolor=c, elinewidth=0.7, capsize=1.5)
        dx, dy, ha = LABEL_OFFSETS[r["judge"]]
        ax.annotate(r["judge"], (r["median_time_s"], r["accuracy"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=7, ha=ha, va="center")
    ax.set_xscale("log")
    t = [r["median_time_s"] for r in rows]
    ax.set_xlim(min(t) / 2.6, max(t) * 1.8)  # room for the direct labels
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([v for v in (5, 10, 20, 50, 100, 200, 500, 1000)
                   if min(t) / 2.6 <= v <= max(t) * 1.8])
    ax.set_ylim(min(r["accuracy"] for r in rows) - 1.0, max(r["accuracy"] for r in rows) + 0.8)
    ax.set_xlabel("Median time per conversation (s, log scale)")
    ax.set_ylabel("Accuracy (%)")
    fig.tight_layout()
    return fig


def fig_confusion(rows, out):
    """Fig. S2: one 2x2 matrix per judge, shaded by row share."""
    fig, axes = plt.subplots(3, 3, figsize=(TEXT_WIDTH_IN, 6.3))
    for ax, r in zip(axes.flat, rows):
        n_met, n_not = r["physician_met"], r["n"] - r["physician_met"]
        fn, fp = r["missed_credit"], r["false_credit"]
        m = np.array([[n_met - fn, fn], [fp, n_not - fp]])
        cmap = LinearSegmentedColormap.from_list(r["judge"], ["#FFFFFF", JUDGE_COLOURS[r["judge"]]])
        ax.imshow(m / m.sum(axis=1, keepdims=True), cmap=cmap, vmin=0, vmax=1.0)
        for (i, k), v in np.ndenumerate(m):
            rr, gg, bb, _ = cmap(v / m[i].sum())
            lum = 0.2126 * rr + 0.7152 * gg + 0.0722 * bb
            ax.text(k, i, f"{v:,}", ha="center", va="center", fontsize=7,
                    color="white" if lum < 0.45 else "black")
        ax.set_title(r["judge"], fontsize=8, pad=3)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Met", "Not met"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Met", "Not met"])
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Reference standard")
    for ax in axes[-1, :]:
        ax.set_xlabel("Judge")
    fig.tight_layout()
    return fig


def fig_roc(roc, out):
    """Fig. S3: ROC curves; a full space, b zoom on the top-left corner."""
    zoom_x, zoom_y = (0.0, 0.10), (0.80, 1.00)  # every p = 0.5 point falls inside
    grey = "#8C8C8C"
    with plt.rc_context({"axes.labelsize": 8, "xtick.major.size": 2.5, "ytick.major.size": 2.5}):
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.5, 3.1))
        ax_a.plot([0, 1], [0, 1], color=grey, linestyle="--", linewidth=0.6, zorder=1)
        for ax in (ax_a, ax_b):
            for r in reversed(roc):  # best curves on top
                ax.plot(r["fpr"], r["tpr"], color=JUDGE_COLOURS[r["name"]], linewidth=1.2,
                        label=f"{r['name']}, AUROC {r['auc']:.3f}", zorder=3)
            for r in reversed(roc):
                ax.plot(*r["op"], marker="o", markersize=4, markerfacecolor=JUDGE_COLOURS[r["name"]],
                        markeredgecolor="black", markeredgewidth=0.4, linestyle="none", zorder=4)
            ax.set_xlabel("1 − specificity (false positive rate)")
            ax.set_ylabel("Sensitivity (true positive rate)")
        handles, labels = ax_a.get_legend_handles_labels()
        # white fill, no border: reads as frameless but masks the chance diagonal
        legend = ax_a.legend(handles[::-1], labels[::-1], loc="lower right", handlelength=1.6,
                             borderaxespad=0.2, labelspacing=0.35, frameon=True, facecolor="white",
                             edgecolor="none", framealpha=1.0, borderpad=0.3)
        legend.set_zorder(6)
        ax_a.set_xlim(0, 1)
        ax_a.set_ylim(0, 1)
        ax_a.set_xticks(np.arange(0, 1.01, 0.2))
        ax_a.set_yticks(np.arange(0, 1.01, 0.2))
        ax_a.set_aspect("equal", adjustable="box")
        ax_a.add_patch(Rectangle((zoom_x[0], zoom_y[0]), zoom_x[1] - zoom_x[0], zoom_y[1] - zoom_y[0],
                                 fill=False, edgecolor="#555555", linewidth=1.0, zorder=5,
                                 clip_on=False))
        ax_b.set_xlim(*zoom_x)
        ax_b.set_ylim(*zoom_y)
        ax_b.set_xticks(np.arange(0, 0.101, 0.02))
        ax_b.set_yticks(np.arange(0.80, 1.001, 0.05))
        ax_b.set_box_aspect(1)
        for ax, letter in ((ax_a, "a"), (ax_b, "b")):
            ax.text(-0.22, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight="bold",
                    va="bottom", ha="left")
        fig.tight_layout(w_pad=2.0)
    return fig


FIGURES_TO_DRAW = [
    ("fig1_accuracy_judge_colours", fig_accuracy, "rows"),
    ("fig3_credits", fig_credits, "rows"),
    ("fig4_time", fig_time, "rows"),
    ("figS2_confusion", fig_confusion, "rows"),
    ("figS3_roc", fig_roc, "roc"),
]
CSV_COLUMNS = ["judge", "group", "run", "n", "physician_met", "accuracy", "ci_low", "ci_high",
               "missed_credit", "false_credit", "median_time_s", "time_q1_s", "time_q3_s",
               "conversations"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Draw the paper's figures from the committed scores.")
    parser.add_argument("--out", type=Path, default=FIGURES, help="output folder (default: figures/)")
    parser.add_argument("--png", action="store_true", help="also write a 300-dpi PNG of each figure")
    args = parser.parse_args()

    if matplotlib.__version__ != PAPER_MATPLOTLIB:
        print(f"note: matplotlib {matplotlib.__version__}; the paper's figures were drawn with "
              f"{PAPER_MATPLOTLIB}. Numbers and layout are the same; text can sit up to ~0.6 pt off.")
    rows, roc = compute()
    n = {(r["n"], r["physician_met"]) for r in rows}
    if len(n) != 1 or len({r["conversations"] for r in rows}) != 1:
        raise ValueError("judges were not scored on the same evaluations")
    (total, met), = n
    print(f"{total:,} rubric evaluations, {met:,} met per the physician, "
          f"{rows[0]['conversations']} conversations")
    print(f"{'judge':28} {'acc %':>6} {'95% CI':>13} {'missed':>6} {'false':>5} {'median s [IQR]':>24}")
    for r in rows:
        print(f"{r['judge']:28} {r['accuracy']:6.2f} {r['ci_low']:6.2f}-{r['ci_high']:<6.2f} "
              f"{r['missed_credit']:6d} {r['false_credit']:5d} "
              f"{r['median_time_s']:8.2f} [{r['time_q1_s']:.2f}, {r['time_q3_s']:.2f}]")
    print("ROC (R1 + R3): n={:,}, met={:,}; AUROC: {}".format(
        roc[0]["n"], roc[0]["pos"], "; ".join(f"{r['name']} {r['auc']:.4f}" for r in roc)))

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "figure_data.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    data = {"rows": rows, "roc": roc}
    for stem, draw, source in FIGURES_TO_DRAW:
        fig = draw(data[source], args.out)
        boxes = PUBLISHED_AXES.get(stem)
        if boxes:
            if len(boxes) != len(fig.axes):
                raise ValueError(f"{stem}: {len(fig.axes)} axes but {len(boxes)} published boxes")
            width, height = (v * 72 for v in fig.get_size_inches())
            for ax, (x, y, w, h) in zip(fig.axes, boxes):
                ax.set_position([x / width, y / height, w / width, h / height])
        # no creation date: re-running on the same scores gives the same PDF bytes
        fig.savefig(args.out / f"{stem}.pdf", dpi=PDF_IMAGE_DPI, metadata={"CreationDate": None})
        if args.png:
            fig.savefig(args.out / f"{stem}.png", dpi=300)
        plt.close(fig)
    print("wrote", ", ".join(f"{stem}.pdf" for stem, _, _ in FIGURES_TO_DRAW),
          "and figure_data.csv to", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
