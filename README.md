# System One Decision Models Outperform an LLM Judge at Matching Physician Rubric Grading, at a Fraction of the Cost

**Venue:** TBD (not yet submitted)

**Authors:** TBD<br>
CRASH Lab, Koita Centre for Digital Health, Ashoka University

[Paper: TBD] · [arXiv: TBD] · [Dataset: `data/` and `results/` in this repository] · [Project page: TBD]

<!-- TODO(owner): add assets/overview.png and show it here. -->

```text
patient case (JSON) ──► Doctor LLM ⇄ Patient LLM ──► transcript ──► English translation
                                                                          │
                                       rubric (JSON) ─────────────────────┤
                                                                          ▼
                                                     LLM judge  /  decision-model judge
                                                                          │
                                                                          ▼
                                                      per-rubric scores, cost, latency
```

## Overview

Indic Bench simulates doctor-patient consultations in English and five Indian
languages (Bengali, Hindi, Kannada, Malayalam, Tamil). It then compares how well
different automatic judges reproduce physician rubric grading.

1. **Generate transcripts.** A Doctor LLM interviews a simulated Patient LLM, then
   gives five ranked diagnoses and a management plan. Non-English transcripts are
   translated into English.
2. **Score with an LLM judge.** A chat LLM scores each transcript against a
   case-specific rubric.
3. **Score with decision models.** System-one decision models such as Jev score the
   same rubric, one typed question per rubric item.

On 10 physician-reviewed cases (180 English transcripts, 8,496 rubric decisions), Jev
matched the physicians' grades for **98.0%** of decisions. The best LLM judge, Gemini
3.8 Flash, matched **94.0%**. Jev cost **US$0.21** in total (Gemini: US$15.00), and its
median latency per transcript was **11 s** (Gemini: 130 s). Every number in the
[Results](#results) table is rebuilt from committed files by `scripts/run_04_tables.py`.

## Installation

Requires Python 3.10 or newer. On macOS or Linux:

```bash
git clone https://github.com/CRASH-Lab/indic-bench.git
cd indic-bench
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip       # editable installs need pip >= 21.3
pip install -e ".[dev,analysis]"   # [dev]: tests; [analysis]: tables and figures
pytest                             # offline, no API keys needed
```

<details>
<summary>Windows (PowerShell)</summary>

```powershell
git clone https://github.com/CRASH-Lab/indic-bench.git
cd indic-bench
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e ".[dev,analysis]"
pytest
```

The shell scripts in `scripts/` need Git Bash or WSL. `scripts/run_04_tables.py` runs anywhere.
</details>

### API keys

You need keys only to make new model calls. Tests and table rebuilding need none.
Copy `.env.example` to `.env` and fill in the keys for the models you use. Never commit `.env`.

| Variable | Needed for |
|---|---|
| `GEMINI_API_KEY` | Patient, Translator, Gemini Doctor, Gemini 3.8 Flash judge |
| `OPENROUTER_API_KEY` | GPT-5.6 Sol Doctor, DeepSeek judge, Jev and other OpenRouter decision models |
| `SARVAM_API_KEY` | Sarvam 105B Doctor, Sarvam Prism |
| `MAMMOTH_API_KEY` | Mammoth-1 (Baseten) |
| `LAYA_API_KEY` | Laya (self-hosted) |
| `OPENROUTER_BASE_URL`, `GEMINI_BASE_URL`, `SARVAM_BASE_URL` | optional endpoint overrides |
| `JEV_API_KEY`, `JEV_BASE_URL`, `JEV_DECISIONS_PATH`, `JEV_AUTH_SCHEME`, `JEV_MODEL`, `JEV_EXTRA_BODY` | optional decision-model endpoint overrides ([details](decision_models_pipeline/README.md#other-decision-models)) |

## Data

All data is released under CC BY 4.0. The patient cases are **synthetic** clinical
vignettes. See the [datasheet](data/README.md) for full details.

| Path | Contents |
|---|---|
| `data/cases/<case>/` | `rubric.json` and `patient_<language>.json` for the 10 study cases |
| `data/physician_labels.csv` | physician ground truth for all 8,496 rubric decisions |
| `results/transcripts/` | the 180 consultations (original language + English translation) |
| `results/judges/<run>/` | every judge's reports, summary CSV and SHA-256 input manifest |
| `examples/` | one sample patient case, plus two invalid cases used by tests |

Patient files for D-068, D-071, D-076, D-086 and D-100 are not yet included. Their
rubrics, transcripts and labels are.

## Quick start

These commands are free and make no API calls:

```bash
python -m indic_bench.main validate-config                 # redacted config check
python -m decision_models_pipeline.run_decision_models --list   # 180/180 judged for every model
python scripts/run_04_tables.py                            # rebuild the paper's tables and figures
python -m decision_models_pipeline.run_judge --case-dir results/transcripts/D-006 \
  --rubric data/cases/D-006/rubric.json --dry-run          # what a decision model receives
```

To run one new consultation (**live**, a few US cents, needs `GEMINI_API_KEY` and
`OPENROUTER_API_KEY`):

```bash
python -m indic_bench.main run --case examples/patient_cases/D001_CASE_001.json --output-dir outputs
```

## Reproducing the paper

| Step | Command | API cost (study) | Output |
|---|---|---|---|
| 1. Generate transcripts | `scripts/run_01_generate_transcripts.sh D-006 …` | ≥ US$2 per case (live) | `outputs/` (study copy: `results/transcripts/`) |
| 2. LLM judges | `scripts/run_02_llm_judges.sh` | US$15.00 + US$0.27 (live) | `results/judges/llm-*` |
| 3. Decision models | `scripts/run_03_decision_models.sh` | ~US$2.20 for 7 hosted models (live) | `results/judges/*-english-v1` |
| 4. Tables and figures | `python scripts/run_04_tables.py` | free (offline) | `decision_models_pipeline/analysis/**`, `results/judge_comparison.xlsx` |

Steps 1–3 are already done: their outputs are committed, so step 4 works straight
after installation. Steps 2 and 3 skip runs that are already complete.

| Paper item | Produced by | Output file |
|---|---|---|
| TBD: owner to map table/figure numbers | `analysis/probability_analysis/jev_probability_analysis.py` | `jev_*` and `<model>/<model>_*` (calibration, CI bins, review band, threshold trade-off) |
| TBD | `analysis/error_bins_table/plot_error_bins_table.py` | `error_bins_table.*` |
| TBD | `analysis/quality_vs_latency/plot_quality_latency.py [--metric f1]` | `quality_vs_latency.*`, `f1_vs_latency.*` |
| TBD | `analysis/cost_latency_sheet/build_cost_latency_sheet.py` | `judge_cost_latency.xlsx` |
| TBD | `analysis/accuracy_bars/plot_accuracy_bars.py` | `accuracy_bars.*`: **not reproducible from this repo** (needs `Judge Error rates and Agreement.xlsx` and provider logos) |
| TBD | `analysis/cost_per_evaluation/update_cost_latency_workbook.py` | `judge_cost_per_evaluation.*`: **not reproducible from this repo** (needs `Judge cost and latency data.xlsm`) |

All `analysis/` paths are under `decision_models_pipeline/`. Pipeline details are in
[docs/pipeline.md](docs/pipeline.md) and [docs/judges.md](docs/judges.md).

## Repository structure

```text
src/indic_bench/                 Transcript generation, translation and the LLM judge (CLI: indic-bench)
decision_models_pipeline/        Decision-model judges (Jev and every other Decisions-API model)
  analysis/                      Scripts behind the paper's tables and figures
  decision_models.yaml           Every judge in the study: endpoint, key variable, run folder
  tests/                         Offline tests for the decision-model judge
prompts/                         System prompts: Doctor, Patient, Translator, judge
config/                          Model settings (YAML)
data/                            Study cases, rubrics and physician labels (CC BY 4.0)
results/                         Study transcripts and judge outputs (CC BY 4.0)
scripts/                         run_01 … run_04: the paper pipeline, in order
docs/                            Pipeline and judge details
examples/                        One sample patient case (+ two invalid cases used by tests)
tests/                           Offline tests for src/indic_bench (no API calls)
```

## Results

Agreement with physician grades on all 8,496 rubric decisions (180 transcripts),
from `decision_models_pipeline/analysis/quality_vs_latency/quality_vs_latency.csv`
and `analysis/cost_latency_sheet/`:

| Judge | Type | Accuracy | F1 | Median latency / transcript | Total cost |
|---|---|---|---|---|---|
| Jev | decision model | 98.0% | 0.970 | 11.1 s | US$0.21 |
| Drex Max | decision model | 95.0% | 0.926 | 15.2 s | US$0.33 |
| Mammoth-1 | decision model | 94.9% | 0.920 | 40.5 s | US$0.46 |
| Clef | decision model | 94.8% | 0.920 | 13.8 s | US$0.28 |
| Pplx Decider | decision model | 94.8% | 0.920 | 10.0 s | US$0.08 |
| GPT-6 Luna | decision model | 94.3% | 0.909 | 11.3 s | US$0.72 |
| Gemini 3.8 Flash | LLM judge | 94.0% | 0.904 | 129.8 s | US$15.00 |
| Sarvam Prism | decision model | 93.3% | 0.894 | 18.1 s | US$0.14 |
| DeepSeek V4 Flash | LLM judge | 92.2% | 0.878 | 94.0 s | US$0.27 |

Laya (self-hosted) is in `results/judges/laya-english-v1` but is left out of the
paper's comparison figures.

## Citation

```bibtex
@misc{indicbench2026,
  title        = {System One Decision Models Outperform an LLM Judge at Matching Physician Rubric Grading, at a Fraction of the Cost},
  author       = {{CRASH Lab, Koita Centre for Digital Health, Ashoka University}},
  year         = {2026},
  howpublished = {\url{https://github.com/CRASH-Lab/indic-bench}},
  note         = {Authors and venue TBD}
}
```

See also [`CITATION.cff`](CITATION.cff).

## License

- Code: [MIT](LICENSE)
- Data and results (`data/`, `results/`): [CC BY 4.0](data/LICENSE)

## Contact

CRASH Lab, Koita Centre for Digital Health, Ashoka University. TBD: owner to add a
contact email. Please report problems through
[GitHub issues](https://github.com/CRASH-Lab/indic-bench/issues).
