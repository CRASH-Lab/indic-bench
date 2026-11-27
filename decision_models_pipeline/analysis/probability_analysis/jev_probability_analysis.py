"""Jev English probability analysis for the 10 physician-reviewed cases.

Repeats the D-006 analyses in ``jev_vs_deepseek/`` (plot_jev_probabilities,
exact_ci_bins, calibration_ci, ci_analysis, plot_threshold_tradeoff) across all
10 cases. Jev's per-rubric probabilities come from the ``jev1.14-english-v1``
run; ground truth comes from the physician-reviewed sheet, where a decision is
a Jev error when ``Mismatch`` = 1.

Figures and tables (written next to this script):

1. jev_probabilities_by_case.png    every decision by probability, one row per case, errors marked
2. jev_probability_histogram.png    how decisions and errors are distributed over probability
3. jev_exact_ci_bins.png / .csv     Jev accuracy per probability range, exact 95% CI
4. jev_calibration.png              Jev probability vs how often the rubric is truly met
5. jev_ci_analysis.png / .csv       error rate with 95% CI by axis, model, language, case, review band
6. jev_review_band.png / .csv       errors caught vs decisions reviewed for review bands around 0.5
7. jev_threshold_tradeoff.png       total errors if Jev's award threshold were moved

Run from the repository root:

    python decision_models_pipeline/analysis/probability_analysis/jev_probability_analysis.py

The same analysis runs for any decision model replayed on the same transcripts
(``replay_run.py``); errors are then that model's award vs the physician's:

    python decision_models_pipeline/analysis/probability_analysis/jev_probability_analysis.py         --run-dir results/judges/clef-english-v1 --name "Clef" --prefix clef         --out-dir decision_models_pipeline/analysis/probability_analysis/clef
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta, norm

HERE = Path(__file__).resolve().parent
JEV = HERE.parents[1]  # decision_models_pipeline/
ROOT = JEV.parent  # repository root
SHEET = ROOT / "data" / "physician_labels.csv"
RUN = ROOT / "results" / "judges" / "jev1.14-english-v1"
NOUL_PATTERN = re.compile(r"noul=([0-9.]+).*\(threshold ([0-9.]+)\)")
Z = norm.ppf(0.975)
BLUE = "#3b6fd4"
RED = "#d62828"
AMBER = "#e8a33d"
INK = "#333333"
MUTED = "#8a8a8a"
POOLED = "#555555"
# The 8-hue categorical palette plus two extra hues for cases 9 and 10. Every
# case also has its own labelled row, so colour is never the only identifier.
CASE_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
                "#008300", "#6250d6", "#e34948", "#8c5a2b", "#0f8fa6"]
LANGUAGES = ["English", "Bengali", "Hindi", "Kannada", "Malayalam", "Tamil"]
# Judge label used in figure text; set from --name.
NAME = "Jev English"


# --- statistics ------------------------------------------------------------------
def wilson(k: int, n: int) -> tuple[float, float]:
    p = k / n
    centre = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    half = Z * ((p * (1 - p) / n + Z * Z / (4 * n * n)) ** 0.5) / (1 + Z * Z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def clopper_pearson(k: int, n: int) -> tuple[float, float]:
    lower = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    upper = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return lower, upper


# --- data ------------------------------------------------------------------------
def load_points(run_dir: Path) -> tuple[pd.DataFrame, float]:
    rows, threshold = [], 0.5
    for path in sorted(run_dir.glob("D-*/*/*/*_judge_1.json")):
        judge = json.loads(path.read_text(encoding="utf-8"))
        case, model, language = path.parts[-4], path.parts[-3], path.parts[-2]
        for axis in ("R1_elicitation", "R3_management"):
            for item in judge[axis]["rubric_results"]:
                match = NOUL_PATTERN.search(item["evidence"] or "")
                if match is None:
                    raise ValueError(f"no jev probability in {path} for {item['rubric_id']}")
                threshold = float(match.group(2))
                rows.append({"CaseID": case, "Model": model, "Language": language.capitalize(),
                             "RubricID": item["rubric_id"], "probability": float(match.group(1)),
                             "awarded": item["awarded"], "votes": item["awarded_votes"]})
    if not rows:
        raise ValueError(f"no judge outputs found under {run_dir}")
    return pd.DataFrame(rows), threshold


def load_data(run_dir: Path, sheet_path: Path, is_jev: bool) -> tuple[pd.DataFrame, float]:
    points, threshold = load_points(run_dir)
    sheet = pd.read_csv(sheet_path).dropna(subset=["CaseID"])
    sheet = sheet[sheet["RubricID"] != "R2"]
    keys = ["CaseID", "Model", "Language", "RubricID"]
    data = sheet.merge(points, on=keys, how="outer", indicator=True)
    unmatched = int((data["_merge"] != "both").sum())
    if unmatched:
        raise ValueError(f"{unmatched} decisions are in only one of the sheet and the judge outputs")
    data["truly_met"] = data["PhysicianScore-y/n"].eq("Yes")
    if is_jev:
        if not (data["awarded"] == data["JevScore-y/n"].eq("Yes")).all():
            raise ValueError("judge outputs disagree with the sheet's Jev decisions; wrong run?")
        data["error"] = data["Mismatch"].astype(int).eq(1)
    else:
        # The sheet's Mismatch column is Jev's; another model's error is its own
        # award disagreeing with the physician.
        data["error"] = data["awarded"].astype(bool) != data["truly_met"]
    data["axis"] = data["RubricID"].str[:2]
    return data.drop(columns="_merge"), threshold


def bins_of(data: pd.DataFrame, edges: np.ndarray) -> list[tuple[float, float, pd.DataFrame]]:
    out = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        last = i == len(edges) - 2
        mask = (data["probability"] >= lo) & ((data["probability"] < hi) | (last & (data["probability"] == hi)))
        out.append((lo, hi, data[mask]))
    return out


def style(ax, grid_axis: str = "x", left: bool = False) -> None:
    ax.grid(axis=grid_axis, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right") + (() if left else ("left",)):
        ax.spines[side].set_visible(False)
    for side in ("bottom",) + (("left",) if left else ()):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)


# --- 1. probabilities by case ----------------------------------------------------
# Lives in plot_probabilities_by_case.py so the graph can be made on its own.


# --- 2. distribution -------------------------------------------------------------
def plot_histogram(data: pd.DataFrame, threshold: float, output: Path) -> None:
    edges = np.linspace(0, 1, 21)
    bins = bins_of(data, edges)
    centres = (edges[:-1] + edges[1:]) / 2
    correct = np.array([int((~b["error"]).sum()) for _, _, b in bins])
    wrong = np.array([int(b["error"].sum()) for _, _, b in bins])
    total = correct + wrong
    print("\n2. PROBABILITY DISTRIBUTION (0.05-wide bins)")
    print(f"   {'range':<10} {'decisions':>9} {'share':>7} {'errors':>7} {'error rate':>10} {'share of all errors':>20}")
    for (lo, hi, _), n, k in zip(bins, total, wrong):
        print(f"   {lo:.2f}-{hi:.2f}  {n:>9} {n / total.sum():>6.1%} {k:>7} "
              f"{(k / n if n else 0):>9.1%} {k / wrong.sum():>19.1%}")
    extreme = data["probability"].lt(0.1) | data["probability"].ge(0.9)
    print(f"   decisions below 0.10 or at/above 0.90: {int(extreme.sum())}/{len(data)} "
          f"({extreme.mean():.1%}), holding {int(data.loc[extreme, 'error'].sum())} errors")

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 8.5), sharex=True,
                                      gridspec_kw={"height_ratios": [1.3, 1], "hspace": 0.15})
    width = 0.046
    top.bar(centres, correct, width, color=BLUE, alpha=0.75, label=f"{NAME} = physician")
    top.bar(centres, wrong, width, bottom=correct, color=RED, label="Physician-flagged error")
    for c, n in zip(centres, total):
        top.text(c, n * 1.12, str(n), ha="center", fontsize=7.5, color=INK)
    top.set_yscale("log")
    top.set_ylim(5, total.max() * 2.2)
    top.set_ylabel("Decisions (log scale)", color=INK)
    top.set_title(f"2A. Where {NAME}'s probabilities fall: most decisions are near 0 or 1", loc="left",
                  fontsize=11, color=INK)
    top.legend(loc="upper center", frameon=False, fontsize=9, ncol=2)
    rate = np.where(total > 0, wrong / np.maximum(total, 1), np.nan)
    ci = [wilson(int(k), int(n)) if n else (np.nan, np.nan) for k, n in zip(wrong, total)]
    bottom.vlines(centres, [c[0] * 100 for c in ci], [c[1] * 100 for c in ci], color=RED, linewidth=2)
    bottom.scatter(centres, rate * 100, s=36, color=RED, zorder=3, edgecolors="white", linewidths=1)
    for c, r, k, n in zip(centres, rate, wrong, total):
        if k:
            bottom.text(c + 0.012, r * 100, f"{k}/{n}", fontsize=7.5, color=INK, va="center")
    bottom.set_ylabel("Error rate in bin (%)\ndot = observed, line = 95% CI", color=INK)
    bottom.set_title(f"2B. How often {NAME} is wrong in each probability bin", loc="left", fontsize=11, color=INK)
    bottom.set_xlabel(f"{NAME} mean probability (noul) over 3 samples", color=INK)
    bottom.set_xticks(edges[::2])
    for ax in (top, bottom):
        ax.axvline(threshold, color=MUTED, linestyle="--", linewidth=1)
        style(ax, grid_axis="y", left=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


# --- 3. exact CI per probability range -------------------------------------------
def exact_ci_bins(data: pd.DataFrame, png: Path, csv: Path) -> None:
    rows = []
    for lo, hi, items in bins_of(data, np.linspace(0, 1, 11)):
        n = len(items)
        if not n:
            continue
        wrong = int(items["error"].sum())
        k = n - wrong
        e_lo, e_hi = clopper_pearson(k, n)
        w_lo, w_hi = wilson(k, n)
        rows.append({"range": f"{lo:.1f}-{hi:.1f}", "decisions": n, "correct": k, "errors": wrong,
                     "accuracy": k / n, "exact_lower": e_lo, "exact_upper": e_hi,
                     "wilson_lower": w_lo, "wilson_upper": w_hi, "error_rate": wrong / n,
                     "error_exact_lower": 1 - e_hi, "error_exact_upper": 1 - e_lo})
    pd.DataFrame(rows).round(6).to_csv(csv, index=False)
    print("\n3. JEV ACCURACY PER PROBABILITY RANGE (exact Clopper-Pearson 95% CI)")
    print(f"   {'range':<8} {'n':>5} {'correct':>11} {'accuracy':>9} {'exact 95% CI':>18} {'error rate (exact CI)':>26}")
    for r in rows:
        print(f"   {r['range']:<8} {r['decisions']:>5} {r['correct']:>5}/{r['decisions']:<5} {r['accuracy']:>8.1%} "
              f"{r['exact_lower']:>8.1%} - {r['exact_upper']:<7.1%} "
              f"{r['error_rate']:>7.1%} ({r['error_exact_lower']:.1%} - {r['error_exact_upper']:.1%})")

    fig, ax = plt.subplots(figsize=(11, 6.5))
    for i, r in enumerate(rows):
        colour = RED if r["errors"] else BLUE
        ax.plot([i, i], [r["exact_lower"] * 100, r["exact_upper"] * 100], color=colour, linewidth=3,
                solid_capstyle="round")
        ax.scatter([i], [r["accuracy"] * 100], s=70, color=colour, zorder=3, edgecolors="white", linewidths=1.2)
        ax.text(i, r["exact_lower"] * 100 - 1.2,
                f"{r['correct']}/{r['decisions']}\n{r['exact_lower']:.1%}-{r['exact_upper']:.1%}",
                ha="center", va="top", fontsize=8, color=INK)
    ax.scatter([], [], s=60, color=BLUE, label="No flagged errors in range")
    ax.scatter([], [], s=60, color=RED, label="Range contains flagged errors")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r["range"] for r in rows], fontsize=9, color=INK)
    ax.set_xlabel(f"{NAME} probability range", color=INK)
    ax.set_ylabel(f"{NAME} correct (%)  -  dot = observed, line = exact 95% CI", color=INK)
    ax.set_ylim(max(0, min(r["exact_lower"] for r in rows) * 100 - 14), 102)
    ax.set_title(f"3. How often {NAME} is right in each probability range, all 10 cases "
                 f"(exact Clopper-Pearson 95% CI; {len(data)} decisions)", loc="left", fontsize=11, color=INK)
    style(ax, grid_axis="y", left=True)
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(png, dpi=180)
    plt.close(fig)


# --- 4. calibration --------------------------------------------------------------
def calibration(data: pd.DataFrame, threshold: float, output: Path) -> None:
    edges = np.linspace(0, 1, 11)
    rows = []
    print(f"\n4. CALIBRATION: {NAME} probability vs truly met (per physician)")
    print(f"   {'bin':<8} {'n':>5} {'mean p':>7} {'truly met':>12} {'rate':>7} {'95% CI (Wilson)':>18}")
    for lo, hi, items in bins_of(data, edges):
        n = len(items)
        if not n:
            continue
        met = int(items["truly_met"].sum())
        mean_p = float(items["probability"].mean())
        c_lo, c_hi = wilson(met, n)
        errs = int(items["error"].sum())
        rows.append((mean_p, met / n, c_lo, c_hi, n, errs))
        print(f"   {lo:.1f}-{hi:.1f}  {n:>5} {mean_p:>7.3f} {met:>5}/{n:<6} {met / n:>6.1%} "
              f"{c_lo:>8.1%} - {c_hi:<7.1%}")
    gap = sum(n * abs(mean_p - rate) for mean_p, rate, _, _, n, _ in rows) / len(data)
    print(f"   expected calibration error (weighted |mean p - truly met|): {gap:.3f}")

    fig, ax = plt.subplots(figsize=(9, 8))
    ax.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1, label="Perfect calibration")
    ax.axvline(threshold, color=MUTED, linestyle=":", linewidth=1)
    for mean_p, rate, c_lo, c_hi, n, errs in rows:
        colour = RED if errs else BLUE
        ax.plot([mean_p, mean_p], [c_lo, c_hi], color=colour, linewidth=2.2, solid_capstyle="round")
        ax.scatter([mean_p], [rate], s=40 + 2.2 * np.sqrt(n) * 10, color=colour, zorder=3,
                   edgecolors="white", linewidths=1.2)
        ax.annotate(f"n={n}" + (f", {errs} err" if errs else ""), (mean_p, c_hi), xytext=(0, 6),
                    textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.scatter([], [], s=60, color=BLUE, label="Bin with no flagged errors")
    ax.scatter([], [], s=60, color=RED, label="Bin containing flagged errors")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.03, 1.08)
    ax.set_xticks(edges)
    ax.set_yticks(np.linspace(0, 1, 11))
    ax.set_yticklabels([f"{v:.0%}" for v in np.linspace(0, 1, 11)])
    ax.set_xlabel(f"{NAME} probability (mean of decisions in the bin)", color=INK)
    ax.set_ylabel("Actually met, per physician (dot = observed, line = 95% CI)", color=INK)
    ax.set_title(f"4. All 10 cases: does {NAME}'s probability match reality?\n{len(data)} decisions in 10 bins "
                 f"(dot size = number of decisions; ECE = {gap:.3f})", loc="left", fontsize=11, color=INK)
    style(ax, grid_axis="both", left=True)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


# --- 5. error-rate confidence intervals ------------------------------------------
def ci_analysis(data: pd.DataFrame, band: tuple[float, float], png: Path, csv: Path) -> None:
    low, high = band
    inside = data["probability"].between(low, high, inclusive="left")
    groups = [("Overall", "All decisions", data)]
    groups += [("By axis", "R1 history-taking", data[data.axis == "R1"]),
               ("By axis", "R3 management", data[data.axis == "R3"])]
    groups += [("By doctor model", m, data[data.Model == m]) for m in sorted(data.Model.unique())]
    groups += [("By language", lang, data[data.Language == lang]) for lang in LANGUAGES]
    groups += [("By case", c, data[data.CaseID == c]) for c in sorted(data.CaseID.unique())]
    groups += [("By review band", f"Inside {low:.2f}-{high:.2f}", data[inside]),
               ("By review band", f"Outside {low:.2f}-{high:.2f}", data[~inside])]
    rows = []
    for section, label, items in groups:
        n, k = len(items), int(items["error"].sum())
        lo, hi = wilson(k, n)
        up = 1.0 if k == n else float(beta.ppf(0.95, k + 1, n - k))
        rows.append({"section": section, "subset": label, "errors": k, "decisions": n, "error_rate": k / n,
                     "wilson_lower": lo, "wilson_upper": hi, "exact_upper_one_sided": up})
    pd.DataFrame(rows).round(6).to_csv(csv, index=False)
    print("\n5. ERROR RATE WITH 95% CONFIDENCE INTERVALS")
    print(f"   {'group':<16} {'subset':<22} {'errors/n':>11} {'rate':>7} {'95% CI (Wilson)':>18} {'upper 95%':>10}")
    for r in rows:
        print(f"   {r['section']:<16} {r['subset']:<22} {r['errors']:>4}/{r['decisions']:<6} {r['error_rate']:>6.2%} "
              f"{r['wilson_lower']:>8.2%} - {r['wilson_upper']:<7.2%} {r['exact_upper_one_sided']:>9.2%}")

    fig, ax = plt.subplots(figsize=(11.5, 0.33 * len(rows) + 3))
    y, ticks, labels, previous = 0.0, [], [], None
    for r in rows:
        if r["section"] != previous:
            if previous is not None:
                y += 0.6
            ax.text(-0.004, y, r["section"], fontsize=9.5, color=MUTED, ha="right", va="center",
                    fontweight="bold", transform=ax.get_yaxis_transform())
            y += 1
            previous = r["section"]
        colour = RED if r["subset"].startswith("Inside") else BLUE
        ax.plot([r["wilson_lower"] * 100, r["wilson_upper"] * 100], [y, y], color=colour, linewidth=2.2,
                solid_capstyle="round")
        ax.scatter([r["error_rate"] * 100], [y], s=55, color=colour, zorder=3, edgecolors="white", linewidths=1.2)
        ax.text(r["wilson_upper"] * 100 + 0.3, y, f"{r['errors']}/{r['decisions']} = {r['error_rate']:.2%}   "
                f"(95% CI {r['wilson_lower']:.2%} - {r['wilson_upper']:.2%})", fontsize=8, color=INK, va="center")
        ticks.append(y)
        labels.append(r["subset"])
        y += 1
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=9, color=INK)
    ax.set_ylim(y - 0.3, -0.8)
    ax.set_xlim(0, max(r["wilson_upper"] for r in rows) * 100 * 1.45)
    ax.set_xlabel(f"{NAME} error rate (%)  -  dot = observed rate, line = 95% confidence interval", color=INK)
    ax.set_title(f"5. All 10 cases: how sure can we be about {NAME}'s error rate? ({len(data)} physician-reviewed "
                 "decisions)", loc="left", fontsize=11.5, color=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(png, dpi=180)
    plt.close(fig)


# --- 6. review band trade-off ----------------------------------------------------
def review_band(data: pd.DataFrame, png: Path, csv: Path) -> None:
    total_errors = int(data["error"].sum())
    candidates = [(0.40, 0.60), (0.35, 0.65), (0.30, 0.65), (0.30, 0.70), (0.25, 0.75),
                  (0.20, 0.80), (0.15, 0.85), (0.10, 0.90), (0.05, 0.95)]
    rows = []
    for lo, hi in candidates:
        inside = data["probability"].between(lo, hi, inclusive="left")
        caught = int(data.loc[inside, "error"].sum())
        outside = int((~inside).sum())
        rows.append({"band": f"{lo:.2f}-{hi:.2f}", "decisions_reviewed": int(inside.sum()),
                     "share_reviewed": inside.mean(), "errors_caught": caught,
                     "share_of_errors_caught": caught / total_errors,
                     "errors_left_outside": total_errors - caught,
                     # NaN when the band holds every decision (e.g. Laya, never below 0.05).
                     "error_rate_outside": (total_errors - caught) / outside if outside else float("nan")})
    pd.DataFrame(rows).round(6).to_csv(csv, index=False)
    print("\n6. REVIEW BAND: errors caught if a person checks every decision inside the band")
    print(f"   {'band':<10} {'reviewed':>15} {'errors caught':>16} {'left outside':>13} {'error rate outside':>19}")
    for r in rows:
        print(f"   {r['band']:<10} {r['decisions_reviewed']:>6} ({r['share_reviewed']:>5.1%}) "
              f"{r['errors_caught']:>6}/{total_errors} ({r['share_of_errors_caught']:>4.0%}) "
              f"{r['errors_left_outside']:>12} {r['error_rate_outside']:>18.2%}")

    # Review in order of uncertainty: closest to 0.5 first.
    ordered = data.assign(distance=(data["probability"] - 0.5).abs()).sort_values("distance")
    reviewed = np.arange(1, len(ordered) + 1) / len(ordered) * 100
    caught = ordered["error"].cumsum().to_numpy() / total_errors * 100
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.plot(reviewed, caught, color=BLUE, linewidth=2, label="Review the most uncertain decisions first")
    ax.plot([0, 100], [0, 100], color=MUTED, linestyle="--", linewidth=1, label="Reviewing at random")
    for r in rows:
        if r["band"] in {"0.40-0.60", "0.30-0.70", "0.20-0.80", "0.10-0.90"}:
            x, yv = r["share_reviewed"] * 100, r["share_of_errors_caught"] * 100
            ax.scatter([x], [yv], s=50, color=RED, zorder=3, edgecolors="white", linewidths=1)
            ax.annotate(f"band {r['band']}: review {x:.0f}%, catch {yv:.0f}%", (x, yv), xytext=(8, -12),
                        textcoords="offset points", fontsize=8.5, color=INK)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)
    ax.set_xlabel("Decisions reviewed by a person (%)", color=INK)
    ax.set_ylabel(f"{NAME} errors caught (%)", color=INK)
    ax.set_title(f"6. All 10 cases: how much human review catches how many {NAME} errors "
                 f"({total_errors} errors, {len(data)} decisions)", loc="left", fontsize=11, color=INK)
    style(ax, grid_axis="both", left=True)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(png, dpi=180)
    plt.close(fig)


# --- 7. threshold trade-off ------------------------------------------------------
# Lives in plot_threshold_tradeoff.py so the graph can be made on its own.


def main() -> None:
    global NAME
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", default=RUN, type=Path)
    parser.add_argument("--sheet", default=SHEET, type=Path)
    parser.add_argument("--out-dir", default=HERE, type=Path)
    parser.add_argument("--name", default=NAME, help="judge label used in figure text")
    parser.add_argument("--prefix", default="jev", help="start of every output file name")
    parser.add_argument("--band", nargs=2, type=float, default=(0.30, 0.65), metavar=("LOW", "HIGH"),
                        help="review band used in the D-006 analysis")
    args = parser.parse_args()
    NAME = args.name
    out, pre = args.out_dir, args.prefix
    out.mkdir(parents=True, exist_ok=True)

    data, threshold = load_data(args.run_dir, args.sheet, is_jev=args.run_dir.resolve() == RUN.resolve())
    majority_vs_mean = int((data["awarded"] != (data["probability"] >= threshold)).sum())
    print(f"RUN CHECK: {data.groupby(['CaseID', 'Model', 'Language']).ngroups} transcripts, {len(data)} R1/R3 "
          f"decisions, all matched to the sheet; {int(data['error'].sum())} errors; threshold {threshold}")
    print(f"   decisions where the majority vote and the mean probability disagree about the threshold: "
          f"{majority_vs_mean}")

    from plot_probabilities_by_case import plot_by_case
    plot_by_case(data, threshold, out / f"{pre}_probabilities_by_case.png", NAME)
    plot_histogram(data, threshold, out / f"{pre}_probability_histogram.png")
    exact_ci_bins(data, out / f"{pre}_exact_ci_bins.png", out / f"{pre}_exact_ci_bins.csv")
    calibration(data, threshold, out / f"{pre}_calibration.png")
    ci_analysis(data, tuple(args.band), out / f"{pre}_ci_analysis.png", out / f"{pre}_ci_analysis.csv")
    review_band(data, out / f"{pre}_review_band.png", out / f"{pre}_review_band.csv")
    from plot_threshold_tradeoff import threshold_tradeoff
    threshold_tradeoff(data, threshold, out / f"{pre}_threshold_tradeoff.png", NAME)
    print(f"\nsaved figures and tables to {out}")


if __name__ == "__main__":
    main()
