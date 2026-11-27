"""Quality vs latency: every judge's agreement with the physician against how long it takes.

x: median time to judge one transcript (log scale); error bars span p25 to p75
   over the 180 transcripts. This is the judge's own wall time per transcript
   (``run.duration_seconds`` in each report): all samples and phases for a
   decision model, all 3 judgments for an LLM judge.
y: --metric accuracy (default): share of rubric decisions (R1, R2 and R3;
   8,496 in all) where the judge's Yes/No matches the physician's, as in the
   comparison workbook.
   --metric f1: F1 for "rubric met" (physician Yes = positive class) over the
   same decisions: 2 x precision x recall / (precision + recall).
   --metric macro_f1: class-macro F1 (Total) and its 95% CI, read from
   "Judge Error rates and Agreement.xlsx"; the CI is drawn as vertical bars.

Judges come from ``decision_models.yaml`` (decision models and LLM judges).
Laya is left out by default (``--exclude``). Run from the repository root:

    python decision_models_pipeline/analysis/quality_vs_latency/plot_quality_latency.py
    python decision_models_pipeline/analysis/quality_vs_latency/plot_quality_latency.py --metric f1
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MultipleLocator, NullLocator

HERE = Path(__file__).resolve().parent
JEV = HERE.parents[1]  # decision_models_pipeline/
SHEET = JEV.parent / "data" / "physician_labels.csv"
REGISTRY = JEV / "decision_models.yaml"
INK = "#333333"
MUTED = "#8a8a8a"
GRID = "#e6e6e6"
# One colour per organisation: the logo-based palette shared with the cost and
# accuracy charts (MODELS in ../cost_per_evaluation/update_cost_latency_workbook.py),
# looked up by each judge's run folder so all graphs always use the same colours.
sys.path.insert(0, str(HERE.parent / "cost_per_evaluation"))
from update_cost_latency_workbook import MODELS  # noqa: E402

_COLOUR_BY_RUN = {folder: colour for folder, _, colour in MODELS.values()}
_ORG_BY_NAME = {
    "Jev": ("TypeSafe", "jev1.14-english-v1"),
    "Clef": ("Cloudflare", "clef-english-v1"),
    "DrexMax": ("Nace AI", "drex-max-english-v1"),
    "GPT6Luna": ("OpenAI", "gpt-6-luna-decisions-english-v1"),
    "Mammoth1": ("Baseten", "mammoth-1-baseten-english-v1"),
    "PplxDecider": ("Perplexity", "pplx-decider-v1.2-english-v1"),
    "SarvamPrism": ("Sarvam", "sarvam-prism-english-v1"),
    "Gemini38Flash": ("Google", "llm-gemini-3.8-flash-v3_2-english-v1"),
    "DeepSeekV4Flash": ("DeepSeek", "llm-deepseek-v4-flash-v3_2-english-v1"),
}
ORGS = {name: (org, _COLOUR_BY_RUN[run]) for name, (org, run) in _ORG_BY_NAME.items()}
ORGS["Laya"] = ("Laya", "#8a8a8a")  # not in the shared palette (left out of the other charts)
# Figure labels for judges whose YAML entry has none.
LABELS = {"Gemini38Flash": "Gemini 3.8 Flash", "DeepSeekV4Flash": "DeepSeek V4 Flash", "Jev": "Jev"}
# How each metric is drawn: y-axis label, tick text, value text, tick step.
METRICS = {
    "accuracy": ("Accuracy vs physician (better ↑)", lambda v: f"{v:.0%}", lambda v: f"{v:.1%}", 0.01),
    "f1": ("F1 vs physician, rubric met = positive (better ↑)", lambda v: f"{v:.2f}",
           lambda v: f"F1 {v:.3f}", 0.02),
    "macro_f1": ("Class-macro F1 vs physician (better ↑)", lambda v: f"{v:.2f}",
                 lambda v: f"F1 {v:.3f}", 0.01),
}
# The workbook that supplies --metric macro_f1 (estimate and 95% CI per judge).
WORKBOOK = HERE / "Judge Error rates and Agreement.xlsx"
# Label placement per metric (x, y in points; alignment). Default: centred above the point.
OFFSETS = {
    "accuracy": {
        "Jev": (-16, 0, "right"),
        "PplxDecider": (-26, 0, "right"),  # clear of its own p25 whisker
        "Clef": (0, -13, "center"),
        "GPT6Luna": (0, -13, "center"),
        "SarvamPrism": (0, -13, "center"),
    },
    "f1": {
        "Jev": (-16, 0, "right"),
        "PplxDecider": (-26, 0, "right"),  # clear of its own p25 whisker
        "Clef": (0, -13, "center"),
        "GPT6Luna": (0, -13, "center"),
        "SarvamPrism": (0, -13, "center"),
    },
    "macro_f1": {
        "Jev": (-16, 0, "right"),
        "PplxDecider": (-10, 0, "right"),
        "GPT6Luna": (-10, -4, "right"),
        "Clef": (8, -9, "left"),
        "DrexMax": (8, 6, "left"),
        "Mammoth1": (9, 0, "left"),
        "SarvamPrism": (9, 0, "left"),
        "Gemini38Flash": (9, 0, "left"),
        "DeepSeekV4Flash": (9, 0, "left"),
    },
}


# Label placement for --error-log (the axis spaced by 100 - F1 on a log scale).
ERROR_LOG_OFFSETS = {
    "Jev": (-16, 0, "right"),
    "PplxDecider": (-10, 0, "right"),
    "GPT6Luna": (-10, -4, "right"),
    "Clef": (8, -9, "left"),
    "DrexMax": (8, 6, "left"),
    "Mammoth1": (9, 0, "left"),
    "SarvamPrism": (9, 0, "left"),
    "Gemini38Flash": (9, 0, "left"),
    "DeepSeekV4Flash": (9, 0, "left"),
}


def workbook_metric(path: Path, group: str = "Class-macro F1", domain: str = "Total") -> dict:
    """{judge: (estimate, CI lower, CI upper)} from the 'Model metrics' sheet."""

    from openpyxl import load_workbook

    sheet = load_workbook(path, data_only=True)["Model metrics"]
    groups = [c.value for c in sheet[1]]
    domains = [c.value for c in sheet[2]]
    start = groups.index(group)
    column = next(i for i in range(start, len(domains)) if domains[i] == domain)
    if [c.value for c in sheet[3]][column:column + 3] != ["Estimate", "95% CI lower", "95% CI upper"]:
        raise ValueError(f"{path.name}: unexpected layout under {group} / {domain}")
    values = {}
    for row in sheet.iter_rows(min_row=4, values_only=True):
        if row[0]:
            values[row[0]] = tuple(float(v) for v in row[column:column + 3])
    return values


def judges(exclude: set[str]) -> list[dict]:
    import yaml

    raw = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    out = [{"name": m["name"], "label": m.get("label", m["name"]), "run_dir": JEV / m["run_dir"],
            "kind": "Decision model"} for m in raw["decision_models"]]
    out += [{"name": j["name"], "label": j.get("label", j["name"]), "run_dir": JEV / j["run_dir"],
             "kind": "LLM judge"} for j in raw.get("llm_judges", [])]
    return [j for j in out if j["name"] not in exclude]


def measure(run_dir: Path, truth: dict) -> dict:
    """Latency per transcript and agreement with the physician for one run."""

    durations, tp, fp, fn, tn = [], 0, 0, 0, 0
    for path in sorted(run_dir.glob("D-*/*/*/*_judge_*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        case, model, language = path.parts[-4], path.parts[-3], path.parts[-2]
        durations.append(float(report["run"]["duration_seconds"]))
        yes = {item["rubric_id"]: item["awarded_score"] != 0
               for axis in ("R1_elicitation", "R3_management")
               for item in report[axis]["rubric_results"]}
        yes["R2"] = report["R2_diagnosis"]["score_out_of_100"] != 0
        for rubric_id, physician_yes in truth[(case, model, language)].items():
            judge_yes = yes[rubric_id]
            tp += judge_yes and physician_yes
            fp += judge_yes and not physician_yes
            fn += physician_yes and not judge_yes
            tn += not judge_yes and not physician_yes
    if len(durations) != len(truth):
        raise ValueError(f"{run_dir.name}: {len(durations)} reports for {len(truth)} transcripts")
    p25, p50, p75 = np.percentile(durations, [25, 50, 75])
    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"p25": p25, "p50": p50, "p75": p75, "accuracy": (tp + tn) / total, "precision": precision,
            "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "decisions": total,
            "transcripts": len(durations)}


def load_truth(sheet: Path) -> dict:
    truth: dict = {}
    with open(sheet, encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            if r["CaseID"]:
                key = (r["CaseID"], r["Model"], r["Language"].lower())
                truth.setdefault(key, {})[r["RubricID"]] = r["PhysicianScore-y/n"] == "Yes"
    return truth


def seconds(value: float) -> str:
    return f"{value:.0f} s" if value >= 10 else f"{value:.1f} s"


def plot(rows: list[dict], output: Path, metric: str, offsets: dict, error_log: bool = False) -> None:
    y_label, tick_text, value_text, step = METRICS[metric]
    if error_log:  # y spaced by the error (100 - F1) on a log scale: wide near 100, narrow lower down
        offsets = ERROR_LOG_OFFSETS
        tick_text = lambda v: f"{v * 100:g}"  # noqa: E731
        value_text = lambda v: f"F1 {v * 100:.1f}"  # noqa: E731
        y_label = "Class-macro F1 (better ↑)\naxis spaced by error, 100 − F1, on a log scale"
    fig, ax = plt.subplots(figsize=(10, 8.5))
    lo = min(r["p25"] for r in rows) / 2.0  # room for labels left of the fastest judges
    hi = max(r["p75"] for r in rows) * 1.8
    best = max(rows, key=lambda r: r[metric])
    for r in rows:
        org, colour = ORGS.get(r["name"], (r["name"], MUTED))
        marker = "o" if r["kind"] == "Decision model" else "s"
        size = 11 if r is best else 7
        yerr = None
        if f"{metric}_lo" in r:  # vertical bars: the metric's 95% CI
            yerr = [[r[metric] - r[f"{metric}_lo"]], [r[f"{metric}_hi"] - r[metric]]]
        ax.errorbar(r["p50"], r[metric], yerr=yerr,
                    xerr=[[r["p50"] - r["p25"]], [r["p75"] - r["p50"]]],
                    fmt=marker, color=colour, markersize=size, capsize=3, elinewidth=1.2,
                    markeredgecolor="white", markeredgewidth=1, zorder=3)
        if r is best:
            ax.plot(r["p50"], r[metric], "o", color=colour, alpha=0.25, markersize=24, zorder=2)
        dx, dy, ha = offsets.get(r["name"], (0, 13, "center"))
        text = r["label"] + (f"\n{seconds(r['p50'])} · {value_text(r[metric])}" if r is best else "")
        ax.annotate(text, (r["p50"], r[metric]), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center", fontsize=10.5 if r is best else 10, color=INK,
                    fontweight="bold", zorder=4,
                    bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none",
                          "alpha": 0.85})

    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if lo <= t <= hi]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{t} s" for t in ticks])
    values = [r[metric] for r in rows] + [r[k] for r in rows for k in (f"{metric}_lo", f"{metric}_hi") if k in r]
    if error_log:
        # Position = -log10(1 - F1): each step up the axis cuts the error by a fixed factor.
        ax.set_yscale("function", functions=(lambda y: -np.log10(np.clip(1 - y, 1e-6, None)),
                                             lambda v: 1 - 10 ** (-v)))
        ax.set_ylim(0.88, 0.99)
        ax.yaxis.set_major_locator(FixedLocator([0.88, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99]))
        ax.yaxis.set_minor_locator(NullLocator())
    else:
        ax.set_ylim(np.floor(min(values) / step) * step - step / 2,
                    np.ceil(max(values) / step) * step + step / 2)
        ax.yaxis.set_major_locator(MultipleLocator(step))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: tick_text(v)))
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_xlabel("Median time to judge one transcript (log scale)", color=MUTED)
    ax.set_ylabel(y_label, color=MUTED)

    n = rows[0]["transcripts"]
    decisions = rows[0]["decisions"]
    title = {"accuracy": "Judge quality vs latency", "f1": "Judge F1 vs latency",
             "macro_f1": "Judge class-macro F1 vs latency"}[metric]
    bars = ("horizontal bars span latency p25 to p75; vertical bars are the F1 95% CI "
            "(case-level bootstrap)" if metric == "macro_f1" else "error bars span p25 to p75")
    fig.text(0.04, 0.975, title, fontsize=17, fontweight="bold", color="#111111", va="top")
    fig.text(0.04, 0.935, f"{n} transcripts, {decisions:,} physician-reviewed rubric decisions · "
             f"median latency, {bars}", fontsize=10.5 if metric != "macro_f1" else 9.5,
             color=MUTED, va="top")
    seen, handles = set(), []
    for r in rows:
        org, colour = ORGS.get(r["name"], (r["name"], MUTED))
        if org not in seen:
            seen.add(org)
            handles.append(Line2D([], [], marker="o", linestyle="", color=colour, markersize=7, label=org))
    if metric != "accuracy":  # the accuracy graph shows organisations only
        handles += [Line2D([], [], marker="o", linestyle="", color=MUTED, markersize=7, label="Decision model"),
                    Line2D([], [], marker="s", linestyle="", color=MUTED, markersize=7, label="LLM judge")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.035, 0.915), ncol=6, frameon=False,
               fontsize=9.5, handletextpad=0.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(output, dpi=180, bbox_inches="tight")
    # Editable copies (e.g. for Canva): text stays real text, every mark a separate shape.
    with plt.rc_context({"pdf.fonttype": 42, "svg.fonttype": "none"}):
        for suffix in (".pdf", ".svg"):
            fig.savefig(output.with_suffix(suffix), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sheet", type=Path, default=SHEET)
    parser.add_argument("--exclude", nargs="*", default=["Laya"], help="judge names to leave out")
    parser.add_argument("--metric", choices=sorted(METRICS), default="accuracy", help="y-axis metric")
    parser.add_argument("--workbook", type=Path, default=WORKBOOK,
                        help="source of --metric macro_f1 (sheet 'Model metrics', Class-macro F1, Total)")
    parser.add_argument("--error-log", action="store_true",
                        help="space the y-axis by the error (100 - F1) on a log scale: wide near 100, "
                             "narrow lower down (file name gets _errorlog)")
    parser.add_argument("--output", type=Path, default=None,
                        help="default: quality_vs_latency.png (accuracy) or f1_vs_latency.png (f1)")
    parser.add_argument("--csv", type=Path, default=HERE / "quality_vs_latency.csv",
                        help="every metric for every judge (the same for either --metric)")
    args = parser.parse_args()
    stem = "quality_vs_latency" if args.metric == "accuracy" else f"{args.metric}_vs_latency"
    output = args.output or HERE / f"{stem}{'_errorlog' if args.error_log else ''}.png"

    truth = load_truth(args.sheet)
    rows = [{**j, **measure(j["run_dir"], truth), "label": LABELS.get(j["name"], j["label"])}
            for j in judges(set(args.exclude))]
    if args.metric == "macro_f1":
        sheet_values = workbook_metric(args.workbook)
        for r in rows:
            if r["name"] not in sheet_values:
                raise SystemExit(f"{args.workbook.name} has no row for {r['name']}")
            r["macro_f1"], r["macro_f1_lo"], r["macro_f1_hi"] = sheet_values[r["name"]]
            print(f"{r['name']:<16} class-macro F1 {r['macro_f1']:.3f} "
                  f"(95% CI {r['macro_f1_lo']:.3f} - {r['macro_f1_hi']:.3f})")

    with open(args.csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["judge", "kind", "accuracy", "f1", "precision", "recall", "tp", "fp", "fn", "tn",
                         "decisions", "latency_p25_s", "latency_p50_s", "latency_p75_s", "transcripts"])
        for r in sorted(rows, key=lambda r: -r[args.metric]):
            writer.writerow([r["name"], r["kind"]]
                            + [round(r[k], 6) for k in ("accuracy", "f1", "precision", "recall")]
                            + [r[k] for k in ("tp", "fp", "fn", "tn", "decisions")]
                            + [round(r[k], 3) for k in ("p25", "p50", "p75")] + [r["transcripts"]])
            print(f"{r['name']:<16} {r['kind']:<15} accuracy {r['accuracy']:.2%}  F1 {r['f1']:.3f} "
                  f"(P {r['precision']:.3f} R {r['recall']:.3f})  "
                  f"latency p50 {r['p50']:6.1f} s  (p25 {r['p25']:.1f} - p75 {r['p75']:.1f})")
    plot(rows, output, args.metric, OFFSETS[args.metric], error_log=args.error_log)
    print(f"saved {output} and {args.csv}")


if __name__ == "__main__":
    main()
