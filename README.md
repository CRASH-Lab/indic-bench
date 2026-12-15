<div align="center">

# System One Decision Models Match or Outperform Large Language Model Judges in Physician-Validated Rubric Grading at a Fraction of the Cost

[![arXiv](https://img.shields.io/badge/arXiv-2612.09244-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.09244)
[![Code license: MIT](https://img.shields.io/badge/code%20license-MIT-blue.svg)](LICENSE)
[![Data license: CC BY 4.0](https://img.shields.io/badge/data%20license-CC%20BY%204.0-lightgrey.svg)](data/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)

**[Paper](https://arxiv.org/abs/2612.09244)** · **[PDF](https://arxiv.org/pdf/2612.09244)** · **[Leaderboard](https://crashlab.in/decision-models)** · **[Figures](figures/README.md)** · **[Datasheet](data/README.md)** · **[Cite](#citation)**

Anirudh Gangadharan¹, Rakesh Pallala¹, Anjali Gangadharan¹, Telcia Niom¹†, Disha Agrawal¹†, Anurag Agrawal², Suvrankar Datta¹\*

<sub>¹ Centre for Responsible Autonomous Systems Research in Healthcare (CRASH Lab), Koita Centre for Digital Health, Ashoka University, Sonipat, India<br>
² Koita Centre for Digital Health, Ashoka University, Sonipat, India<br>
\* Corresponding author · † Equal contribution</sub>

</div>

<p align="center">
  <img src="figures/fig1_accuracy_judge_colours.png" width="85%" alt="Accuracy of each judge against physician grading, with 95% confidence intervals (paper Figure 1)">
  <br>
  <sub><b>Figure 1.</b> Agreement of each judge with physician grading on 8,496 rubric evaluations, with 95% confidence intervals.</sub>
</p>

> **TL;DR.** We graded 180 simulated doctor–patient conversations (6 languages, 10 rare
> diseases) against physician-written rubrics. A **System One decision model (Jev 1.14)
> agreed with physicians on 98.0%** of 8,496 rubric evaluations, versus 94.0% for the best
> LLM judge (Gemini 3.8 Flash), at **US$0.21 instead of US$15.00** and **11 s instead of
> 130 s** per conversation.

## News

- **2026-12-15**: Live [leaderboard and technical report](https://crashlab.in/decision-models) for System One decision models vs LLM judges.
- **2026-12-05**: Preprint released on [arXiv (2612.09244)](https://arxiv.org/abs/2612.09244).
- **2026-12-05**: Code, physician labels, judge scores and figure-reproduction scripts released.

## Contents

- [Highlights](#highlights)
- [Results](#results)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Reproducing the paper](#reproducing-the-paper)
- [Data](#data)
- [Repository structure](#repository-structure)
- [Citation](#citation)
- [License](#license) · [Acknowledgements](#acknowledgements) · [Contact](#contact)

## Highlights

AI doctors that talk with patients are often evaluated by an **LLM judge** that scores each
conversation against a physician-written rubric. That is slow and costly at scale, and the
judge does not always agree with physicians. **System One (decision) models** answer a typed
question with a probability instead of generating text.

| | |
|---|---|
| **Benchmark** | 180 conversations = 10 rare diseases × 3 AI doctors × 6 languages (English, Bengali, Hindi, Kannada, Malayalam, Tamil) |
| **Reference standard** | Physician grading of **8,496 rubric evaluations** |
| **Judges compared** | 7 decision models and 2 LLM judges |
| **Best agreement** | Jev 1.14: **98.0%** accuracy, Cohen's κ 0.955 |
| **Cost to grade all 180** | **US$0.21** (Jev 1.14) vs US$15.00 (Gemini 3.8 Flash) |
| **Median time per conversation** | **11 s** (Jev 1.14) vs 130 s (Gemini 3.8 Flash) |

**How it works.**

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

1. **Generate transcripts.** A Doctor LLM interviews a simulated Patient LLM, then gives five
   ranked diagnoses and a management plan. Non-English transcripts are translated into English.
2. **Score with an LLM judge** against the case rubric.
3. **Score with decision models**: one typed question per rubric item.

## Results

Agreement with the physician reference standard on 8,496 rubric evaluations (paper Table 1).
Best value in each column in **bold**.

| Judge | Type | Accuracy (%) | Sensitivity (%) | Specificity (%) | Cohen's κ | Gwet's AC1 | Total cost (USD) | Median latency (s) |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| **Jev 1.14** | decision model | **98.01** | **96.20** | 98.93 | **0.9553** | **0.9641** | 0.21 | 11.05 |
| Drex Max | decision model | 94.96 | 93.23 | 95.84 | 0.8877 | 0.9086 | 0.33 | 15.22 |
| Mammoth-1 | decision model | 94.88 | 87.06 | 98.86 | 0.8824 | 0.9094 | 0.46 | 40.45 |
| Clef | decision model | 94.81 | 88.17 | 98.19 | 0.8815 | 0.9077 | 0.28 | 13.77 |
| Pplx Decider v1.2 | decision model | 94.76 | 88.90 | 97.74 | 0.8809 | 0.9065 | **0.084** | **9.96** |
| GPT-6 Luna (Decisions API) | decision model | 94.29 | 84.89 | 99.08 | 0.8680 | 0.8996 | 0.72 | 11.27 |
| Gemini 3.8 Flash | LLM judge | 94.01 | 84.02 | **99.09** | 0.8612 | 0.8948 | 15.00 | 129.79 |
| Sarvam Prism | decision model | 93.33 | 83.15 | 98.51 | 0.8454 | 0.8828 | 0.14 | 18.11 |
| DeepSeek V4 Flash | LLM judge | 92.22 | 82.97 | 96.93 | 0.8212 | 0.8625 | 0.27 | 93.96 |

<sub>The paper's Table 1 rounds GPT-6 Luna's total cost (US$0.7152) to 0.71; this table gives
0.72. Laya (self-hosted, `results/judges/laya-english-v1`) was run but is not in the paper.</sub>

<details>
<summary><b>More figures</b> (accuracy vs time, missed and false credit, ROC curves, confusion matrices)</summary>

<br>

| Accuracy vs median time per conversation (Fig. 4) | Missed and false credit (Fig. 3) |
|:--:|:--:|
| <img src="figures/fig4_time.png" alt="Accuracy against median time per conversation"> | <img src="figures/fig3_credits.png" alt="Missed and false credit by judge"> |
| **ROC curves of the decision models (Fig. S3)** | **Confusion matrices (Fig. S2)** |
| <img src="figures/figS3_roc.png" alt="ROC curves of the decision models"> | <img src="figures/figS2_confusion.png" alt="Confusion matrices of every judge"> |

How each figure is computed: [figures/README.md](figures/README.md).
</details>

## Installation

Requires Python 3.10 or newer.

```bash
git clone -b public https://github.com/CRASH-Lab/indic-bench.git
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
git clone -b public https://github.com/CRASH-Lab/indic-bench.git
cd indic-bench
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e ".[dev,analysis]"
pytest
```

The shell scripts in `scripts/` need Git Bash or WSL. The Python scripts run anywhere.
</details>

<details>
<summary>API keys (only needed for new model calls)</summary>

<br>

Tests and rebuilding the tables and figures need no keys. To make new model calls, copy
`.env.example` to `.env` and fill in the keys for the models you use. Never commit `.env`.

| Variable | Needed for |
|---|---|
| `GEMINI_API_KEY` | Patient, Translator, Gemini Doctor, Gemini 3.8 Flash judge |
| `OPENROUTER_API_KEY` | GPT-5.6 Sol Doctor, DeepSeek judge, Jev and other OpenRouter decision models |
| `SARVAM_API_KEY` | Sarvam 105B Doctor, Sarvam Prism |
| `MAMMOTH_API_KEY` | Mammoth-1 (Baseten) |
| `LAYA_API_KEY` | Laya (self-hosted; not in the paper) |
| `OPENROUTER_BASE_URL`, `GEMINI_BASE_URL`, `SARVAM_BASE_URL` | optional endpoint overrides |
| `JEV_API_KEY`, `JEV_BASE_URL`, `JEV_DECISIONS_PATH`, `JEV_AUTH_SCHEME`, `JEV_MODEL`, `JEV_EXTRA_BODY` | optional decision-model endpoint overrides ([details](decision_models_pipeline/README.md#other-decision-models)) |
</details>

## Quick start

These commands are free and make no API calls:

```bash
python -m indic_bench.main validate-config                       # redacted config check
python -m decision_models_pipeline.run_decision_models --list    # 180/180 judged for every model
python scripts/run_04_tables.py                                  # rebuild the tables and figures
```

> [!NOTE]
> The command below is **live**: it costs a few US cents and needs `GEMINI_API_KEY` and
> `OPENROUTER_API_KEY`.

```bash
python -m indic_bench.main run --case examples/patient_cases/D001_CASE_001.json --output-dir outputs
```

## Reproducing the paper

`python scripts/run_04_tables.py` rebuilds every item marked ✅ from the committed scores,
offline.

| Paper item | | Produced by | Output |
|---|:--:|---|---|
| Table 1 | ✅ point estimates | `analysis/quality_vs_latency/` (accuracy, latency, `tp`/`fp`/`fn`/`tn`, from which the other metrics follow) and `analysis/cost_latency_sheet/` (cost) | `quality_vs_latency.csv`, `judge_cost_latency.xlsx` |
| Figure 1: accuracy with 95% CIs | ✅ as published | `scripts/make_figures.py` | `figures/fig1_accuracy_judge_colours.pdf` |
| Figure 3: missed and false credit | ✅ as published | `scripts/make_figures.py` | `figures/fig3_credits.pdf` |
| Figure 4: accuracy vs median time | ✅ as published | `scripts/make_figures.py` | `figures/fig4_time.pdf` |
| Figure S2: confusion matrices | ✅ as published | `scripts/make_figures.py` | `figures/figS2_confusion.pdf` |
| Figure S3: ROC curves of the decision models | ✅ | `scripts/make_figures.py` | `figures/figS3_roc.pdf` |
| Figure S4: Jev probabilities by case | ✅ | `analysis/probability_analysis/jev_probability_analysis.py` | `jev_probabilities_by_case.png` |
| Figure S5: errors at different thresholds | ✅ one panel per model | `analysis/probability_analysis/` (`run_decision_models --stages analyse`) | `jev_threshold_tradeoff.png`, `<model>/<model>_threshold_tradeoff.png` |
| Table S1: rubric evaluations per case | ✅ | `data/physician_labels.csv` (count rows per `CaseID` and axis) | |
| Table S7: tokens, cost, latency | ✅ | `analysis/cost_latency_sheet/build_cost_latency_sheet.py` | `judge_cost_latency.xlsx` |
| Table S8: model settings | config only | `config/*.yaml`, `decision_models_pipeline/decision_models.yaml` | |

All `analysis/` paths are under `decision_models_pipeline/`.
[figures/README.md](figures/README.md) says how each paper figure is computed and how to
reproduce the published PDFs exactly.

<details>
<summary>Re-running the full pipeline</summary>

<br>

The pipeline scripts that made the scores are `scripts/run_01_generate_transcripts.sh`,
`scripts/run_02_llm_judges.sh` and `scripts/run_03_decision_models.sh`. Each one states its
inputs and API cost at the top. Re-judging the study transcripts needs the unreleased
transcripts and rubrics. Details are in [docs/pipeline.md](docs/pipeline.md) and
[docs/judges.md](docs/judges.md).
</details>

## Data

> [!IMPORTANT]
> As stated in the paper, **the conversation transcripts, rubrics and patient cases are not
> publicly released, to prevent future model contamination.** This repository holds the
> scores needed to reproduce the paper's numbers.

| Path | Contents |
|---|---|
| [`data/physician_labels.csv`](data/physician_labels.csv) | Physician reference grade (Yes/No and score) for all 8,496 rubric evaluations |
| [`results/judges/<run>/`](results/judges) | Every judge's per-rubric decisions, decision-model probabilities, token usage, cost and latency, with rubric text and transcript quotes removed |
| [`examples/`](examples) | One sample patient case, plus two invalid cases used by tests |

See the [datasheet](data/README.md) for details. The scores are released under CC BY 4.0.

## Repository structure

```text
src/indic_bench/                 Transcript generation, translation and the LLM judge (CLI: indic-bench)
decision_models_pipeline/        Decision-model judges (Jev and every other Decisions-API model)
  analysis/                      Scripts behind the paper's tables and figures
  decision_models.yaml           Every judge in the study: endpoint, key variable, run folder
  tests/                         Offline tests for the decision-model judge
prompts/                         System prompts: Doctor, Patient, Translator, judge
config/                          Model settings (YAML)
data/                            Physician reference labels (CC BY 4.0)
results/                         Judge decisions, probabilities, cost and latency (CC BY 4.0)
figures/                         The paper's data figures (PDF), as published, and the numbers behind them
scripts/                         run_01 … run_04 (the paper pipeline) and make_figures.py
docs/                            Pipeline and judge details
examples/                        One sample patient case (+ two invalid cases used by tests)
tests/                           Offline tests for src/indic_bench (no API calls)
```

## Citation

If you use this code or the released scores, please cite:

```bibtex
@misc{gangadharan2026systemone,
  title         = {System One Decision Models Match or Outperform Large Language Model Judges in Physician-Validated Rubric Grading at a Fraction of the Cost},
  author        = {Gangadharan, Anirudh and Pallala, Rakesh and Gangadharan, Anjali and Niom, Telcia and Agrawal, Disha and Agrawal, Anurag and Datta, Suvrankar},
  year          = {2026},
  eprint        = {2612.09244},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  doi           = {10.48550/arXiv.2612.09244},
  url           = {https://arxiv.org/abs/2612.09244},
  note          = {Code: https://github.com/CRASH-Lab/indic-bench/tree/public}
}
```

GitHub's **Cite this repository** button reads the same entry from [`CITATION.cff`](CITATION.cff).

## License

| Artifact | License |
|---|---|
| Code | [MIT](LICENSE) |
| Released scores (`data/`, `results/`) | [CC BY 4.0](data/LICENSE) |

## Acknowledgements

We thank the Koita Centre for Digital Health, Ashoka University, and the Simons Foundation
for their support. Funding: the Simons Foundation, the Koita Foundation and other funding
partners.

## Contact

Suvrankar Datta (corresponding author): suvrankar.datta@ashoka.edu.in. Please report problems
with the code through [GitHub issues](https://github.com/CRASH-Lab/indic-bench/issues).
