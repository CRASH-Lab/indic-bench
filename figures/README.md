# Figures

The paper's data figures, as published, and the script that draws them from the
committed scores. Everything here is rebuilt offline (no API calls) by:

```bash
pip install -e ".[analysis]"
python scripts/make_figures.py          # add --png for 300-dpi previews (not committed)
```

`python scripts/run_04_tables.py` runs it too, after the tables.

| File | Paper | Shows | Evaluations |
|---|---|---|---|
| `fig1_accuracy_judge_colours.pdf` | Fig. 1 | accuracy of each judge with 95% CI; best judge vs the LLM baseline | 8,496 (R1 + R2 + R3) |
| `fig3_credits.pdf` | Fig. 3 | missed credit (physician met, judge not) and false credit (physician not met, judge met) | 8,496 |
| `fig4_time.pdf` | Fig. 4 | accuracy against median time per conversation, with interquartile range | 8,496; 180 conversations |
| `figS2_confusion.pdf` | Fig. S2 | 2 × 2 confusion matrix of each judge against the physician reference | 8,496 |
| `figS3_roc.pdf` | Fig. S3 | ROC curves of the seven decision models, with the p = 0.5 operating point | 8,316 (R1 + R3) |
| `figure_data.csv` | | every number drawn in Figs. 1, 3, 4 and S2, one row per judge | |
| `logos/` | | provider logos drawn under the bars of Figs. 1 and 3 | |

Fig. S1 (a transcript excerpt) is typeset in LaTeX and is not drawn here.

## How the numbers are computed

Inputs are `data/physician_labels.csv` (the physician reference standard) and each
judge's reports under `results/judges/<run>/`.

- **Met.** A rubric evaluation is met when its score is nonzero (for R2, any
  matched rank), for the physician and for every judge.
- **Accuracy** is the share of evaluations where the judge's met/not met matches
  the physician's. **Missed credit**: physician met, judge not met. **False
  credit**: physician not met, judge met.
- **95% CI**: percentile interval of 20,000 bootstrap resamples of the 180
  conversations (case × doctor model × language), the same draws for every judge.
  NumPy `Generator(PCG64(20261107))`; conversations sorted by (case, doctor,
  language). These are the CIs of `results/sheets/judge_agreement_metrics.xlsx`.
- **Time**: each report's own wall time for one conversation
  (`run.duration_seconds`); median and quartiles over the 180 conversations.
- **ROC (Fig. S3)**: R1 and R3 only, since R2 has no decision-model probability.
  The score is the decision model's probability that the item is met; positives
  are items the physician marked met (2,784 of 8,316). `sklearn.metrics.roc_curve`
  and `roc_auc_score`. The marked point is the pre-specified cut-off p ≥ 0.5.

Figs. 1, 3 and 4 draw values rounded to two decimals (percent and seconds), the
precision of the paper's tables.

## Reproducing the published files exactly

The committed PDFs were made by `scripts/make_figures.py` with matplotlib 3.11.2
(Python ≥ 3.11). Re-running it with that version gives byte-identical files.
Compared with the PDFs in the paper at 200 dpi, Figs. 4 and S2 are pixel-identical,
Fig. 1 differs in 2 pixels (anti-aliasing) and Fig. 3 in 0.04% of pixels, all in
the logos, which matplotlib resampled from higher-resolution originals for the
paper.

Other matplotlib versions give the same numbers and layout (the axes positions are
fixed in `PUBLISHED_AXES`), but text can sit up to about 0.6 pt off; the script
prints a note when the version differs. The font is DejaVu Sans, which ships with
matplotlib, so no system font is needed.

The provider logos are trademarks of their owners, shown only to identify each
judge, at the size printed in the paper.
