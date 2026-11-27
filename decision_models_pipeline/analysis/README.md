# Analysis of the 10 physician-reviewed cases

Each folder holds the script for one graph or table. Run every script from the
repository root, after `pip install -e ".[analysis]"`.

**Data.** The scripts read the physician ground truth (`data/physician_labels.csv`)
and the judge run folders (`results/judges/`, rubric and transcript text removed),
both in this repository.
`python scripts/run_04_tables.py` runs every script that works from these files.
Two need files that are **not** in this repository, and run only when you place them
at the paths below:

- `accuracy_bars` needs `quality_vs_latency/Judge Error rates and Agreement.xlsx` (its
  95% CIs) and provider logos in `accuracy_bars/logos/` (third-party trademarks, not
  redistributed).
- `cost_per_evaluation` needs `cost_per_evaluation/Judge cost and latency data.xlsm`.
- `quality_vs_latency --metric macro_f1` also reads the agreement workbook.

| Folder | Script | Outputs |
|---|---|---|
| `probability_analysis/` | `jev_probability_analysis.py` (all 7 graphs), `plot_probabilities_by_case.py` (graph 1 only), `plot_threshold_tradeoff.py` (graph 7 only) | `jev_*` graphs and tables; one subfolder per decision model (`clef/`, `decider/`, `drex_max/`, `gpt6_luna/`, `mammoth/`, `sarvam_prism/`, `laya/`) |
| `error_bins_table/` | `plot_error_bins_table.py` | `error_bins_table.*`: errors per probability bin for each decision model |
| `quality_vs_latency/` | `plot_quality_latency.py` | `quality_vs_latency.*` (accuracy vs latency), `f1_vs_latency.*` (`--metric f1`); input for `--metric macro_f1`: `Judge Error rates and Agreement.xlsx` |
| `cost_per_evaluation/` | `update_cost_latency_workbook.py` | `judge_cost_per_evaluation.*` (cost bar chart with 95% CIs) and `Judge cost and latency data - updated.xlsm`; input: `Judge cost and latency data.xlsm` |
| `cost_latency_sheet/` | `build_cost_latency_sheet.py` | `judge_cost_latency.xlsx`: total cost and latency per judge |
| `accuracy_bars/` | `plot_accuracy_bars.py` | `accuracy_bars.*`: accuracy leaderboard with 95% CIs and logos (from `logos/`) |

```bash
python decision_models_pipeline/analysis/probability_analysis/jev_probability_analysis.py
python decision_models_pipeline/analysis/error_bins_table/plot_error_bins_table.py
python decision_models_pipeline/analysis/quality_vs_latency/plot_quality_latency.py [--metric f1]
python decision_models_pipeline/analysis/cost_per_evaluation/update_cost_latency_workbook.py
python decision_models_pipeline/analysis/cost_latency_sheet/build_cost_latency_sheet.py
python decision_models_pipeline/analysis/accuracy_bars/plot_accuracy_bars.py
```

Graphs are saved as PNG, plus PDF and SVG with editable text (upload the PDF to
Canva to edit it).

Some scripts reuse code from another folder:
- `error_bins_table` uses `probability_analysis`.
- `accuracy_bars` uses `quality_vs_latency` (accuracy and latency) and
  `cost_per_evaluation` (bar colours).

`python -m decision_models_pipeline.run_decision_models --stages analyse` regenerates the
`probability_analysis` outputs for every decision model.
