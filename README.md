# System One Decision Models Match or Outperform an LLM Judge at Physician-Validated Rubric Grading, at a Fraction of the Cost

**Preprint** (2026). Venue and arXiv ID: TBD.

Anirudh Gangadharan¹, Rakesh Pallala¹, Anjali Gangadharan¹, Telcia Niom¹†, Disha Agrawal¹†, Anurag Agrawal², Suvrankar Datta¹\*

¹ Centre for Responsible Autonomous Systems Research in Healthcare (CRASH Lab), Koita Centre for Digital Health, Ashoka University, Sonipat, India<br>
² Koita Centre for Digital Health, Ashoka University, Sonipat, India<br>
\* Corresponding author · † Equal contribution

[Paper: TBD] · [arXiv: TBD] · [Code: this repository, `public` branch]

<!-- TODO(owner): add assets/overview.png (paper Figure 1) and show it here. -->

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

AI doctors that talk with patients are often evaluated by an **LLM judge** that scores
each conversation against a physician-written rubric. That is slow and costly at scale,
and the judge does not always agree with physicians. **System One (decision) models**
answer a typed question with a probability instead of generating text.

This repository holds the code for the benchmark. It compares seven decision models and
two LLM judges against physician grading of **8,496 rubric evaluations**, drawn from
**180 simulated doctor-patient conversations** on 10 rare diseases (3 AI doctors × 6
languages: English, Bengali, Hindi, Kannada, Malayalam and Tamil).

- **Jev 1.14** agreed with the physicians on **98.0%** of evaluations. The LLM judge
  **Gemini 3.8 Flash** agreed on **94.0%**.
- Grading all 180 conversations cost **US$0.21** with Jev 1.14 and **US$15.00** with
  Gemini 3.8 Flash. The median time per conversation was **11 s** and **130 s**.

The repository does three things:

1. **Generates transcripts.** A Doctor LLM interviews a simulated Patient LLM, then
   gives five ranked diagnoses and a management plan. Non-English transcripts are
   translated into English.
2. **Scores transcripts with an LLM judge** against the case rubric.
3. **Scores transcripts with decision models**: one typed question per rubric item.

## Installation

Requires Python 3.10 or newer. On macOS or Linux:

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

### API keys

You need keys only to make new model calls. Tests and rebuilding the tables need none.
Copy `.env.example` to `.env` and fill in the keys for the models you use. Never commit `.env`.

| Variable | Needed for |
|---|---|
| `GEMINI_API_KEY` | Patient, Translator, Gemini Doctor, Gemini 3.8 Flash judge |
| `OPENROUTER_API_KEY` | GPT-5.6 Sol Doctor, DeepSeek judge, Jev and other OpenRouter decision models |
| `SARVAM_API_KEY` | Sarvam 105B Doctor, Sarvam Prism |
| `MAMMOTH_API_KEY` | Mammoth-1 (Baseten) |
| `LAYA_API_KEY` | Laya (self-hosted; not in the paper) |
| `OPENROUTER_BASE_URL`, `GEMINI_BASE_URL`, `SARVAM_BASE_URL` | optional endpoint overrides |
| `JEV_API_KEY`, `JEV_BASE_URL`, `JEV_DECISIONS_PATH`, `JEV_AUTH_SCHEME`, `JEV_MODEL`, `JEV_EXTRA_BODY` | optional decision-model endpoint overrides ([details](decision_models_pipeline/README.md#other-decision-models)) |

## Data

As stated in the paper, **the conversation transcripts, rubrics and patient cases are
not publicly released, to prevent future model contamination.** This repository holds
the scores needed to reproduce the paper's numbers:

| Path | Contents |
|---|---|
| `data/physician_labels.csv` | physician reference grade (Yes/No and score) for all 8,496 rubric evaluations |
| `results/judges/<run>/` | every judge's per-rubric decisions, decision-model probabilities, token usage, cost and latency, with rubric text and transcript quotes removed |
| `examples/` | one sample patient case, plus two invalid cases used by tests |

See the [datasheet](data/README.md) for details. The scores are released under CC BY 4.0.

## Quick start

These commands are free and make no API calls:

```bash
python -m indic_bench.main validate-config                       # redacted config check
python -m decision_models_pipeline.run_decision_models --list    # 180/180 judged for every model
python scripts/run_04_tables.py                                  # rebuild the tables and figures
```

To run one new consultation (**live**, a few US cents, needs `GEMINI_API_KEY` and
`OPENROUTER_API_KEY`):

```bash
python -m indic_bench.main run --case examples/patient_cases/D001_CASE_001.json --output-dir outputs
```

## Reproducing the paper

`python scripts/run_04_tables.py` rebuilds everything below that is marked "yes" from
the committed scores, offline.

| Paper item | Reproduced here | Produced by | Output |
|---|---|---|---|
| Table 1 | yes (point estimates) | `analysis/quality_vs_latency/` (accuracy, latency, `tp`/`fp`/`fn`/`tn`, from which the other metrics follow) and `analysis/cost_latency_sheet/` (cost) | `quality_vs_latency.csv`, `judge_cost_latency.xlsx` |
| Figure 1: accuracy with 95% CIs | yes, as published | `scripts/make_figures.py` | `figures/fig1_accuracy_judge_colours.pdf` |
| Figure 3: missed and false credit | yes, as published | `scripts/make_figures.py` | `figures/fig3_credits.pdf` |
| Figure 4: accuracy vs median time | yes, as published | `scripts/make_figures.py` | `figures/fig4_time.pdf` |
| Figure S2: confusion matrices | yes, as published | `scripts/make_figures.py` | `figures/figS2_confusion.pdf` |
| Figure S3: ROC curves of the decision models | yes | `scripts/make_figures.py` | `figures/figS3_roc.pdf` |
| Figure S4: Jev probabilities by case | yes | `analysis/probability_analysis/jev_probability_analysis.py` | `jev_probabilities_by_case.png` |
| Figure S5: errors at different thresholds | yes, one panel per model | `analysis/probability_analysis/` (`run_decision_models --stages analyse`) | `jev_threshold_tradeoff.png`, `<model>/<model>_threshold_tradeoff.png` |
| Table S1: rubric evaluations per case | yes | `data/physician_labels.csv` (count rows per `CaseID` and axis) | |
| Table S7: tokens, cost, latency | yes | `analysis/cost_latency_sheet/build_cost_latency_sheet.py` | `judge_cost_latency.xlsx` |
| Table S8: model settings | | `config/*.yaml`, `decision_models_pipeline/decision_models.yaml` | |
| Tables S2–S6, S9–S15: per-domain/language/doctor/disease agreement, bootstrap CIs, McNemar tests, score bias, run-to-run agreement | no (scripts not in repo) | | |

All `analysis/` paths are under `decision_models_pipeline/`. [figures/README.md](figures/README.md)
says how each paper figure is computed and how to reproduce the published PDFs exactly. The pipeline scripts that
made the scores are `scripts/run_01_generate_transcripts.sh`,
`scripts/run_02_llm_judges.sh` and `scripts/run_03_decision_models.sh`. Each one states
its inputs and API cost at the top. Re-judging the study transcripts needs the
unreleased transcripts and rubrics. Details are in [docs/pipeline.md](docs/pipeline.md)
and [docs/judges.md](docs/judges.md).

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

## Results

Agreement with the physician reference standard on 8,496 rubric evaluations (paper Table 1):

| Judge | Type | Accuracy (%) | Sensitivity (%) | Specificity (%) | Cohen's κ | Gwet's AC1 | Total cost (USD) | Median latency (s) |
|---|---|---|---|---|---|---|---|---|
| Jev 1.14 | decision model | **98.01** | **96.20** | 98.93 | **0.9553** | **0.9641** | 0.21 | 11.05 |
| Drex Max | decision model | 94.96 | 93.23 | 95.84 | 0.8877 | 0.9086 | 0.33 | 15.22 |
| Mammoth-1 | decision model | 94.88 | 87.06 | 98.86 | 0.8824 | 0.9094 | 0.46 | 40.45 |
| Clef | decision model | 94.81 | 88.17 | 98.19 | 0.8815 | 0.9077 | 0.28 | 13.77 |
| Pplx Decider v1.2 | decision model | 94.76 | 88.90 | 97.74 | 0.8809 | 0.9065 | **0.084** | **9.96** |
| GPT-6 Luna (Decisions API) | decision model | 94.29 | 84.89 | 99.08 | 0.8680 | 0.8996 | 0.72 | 11.27 |
| Gemini 3.8 Flash | LLM judge | 94.01 | 84.02 | **99.09** | 0.8612 | 0.8948 | 15.00 | 129.79 |
| Sarvam Prism | decision model | 93.33 | 83.15 | 98.51 | 0.8454 | 0.8828 | 0.14 | 18.11 |
| DeepSeek V4 Flash | LLM judge | 92.22 | 82.97 | 96.93 | 0.8212 | 0.8625 | 0.27 | 93.96 |

The paper's Table 1 rounds GPT-6 Luna's total cost (US$0.7152) to 0.71. This table
gives 0.72. Laya (self-hosted, `results/judges/laya-english-v1`) was run but is not in
the paper.

## Citation

```bibtex
@misc{gangadharan2026systemone,
  title  = {System One Decision Models Match or Outperform an LLM Judge at Physician-Validated Rubric Grading, at a Fraction of the Cost},
  author = {Gangadharan, Anirudh and Pallala, Rakesh and Gangadharan, Anjali and Niom, Telcia and Agrawal, Disha and Agrawal, Anurag and Datta, Suvrankar},
  year   = {2026},
  note   = {Preprint. Code: https://github.com/CRASH-Lab/indic-bench/tree/public}
}
```

See also [`CITATION.cff`](CITATION.cff).

## License

- Code: [MIT](LICENSE)
- Released scores (`data/`, `results/`): [CC BY 4.0](data/LICENSE)

## Acknowledgements

We thank the Koita Centre for Digital Health, Ashoka University, and the Simons
Foundation for their support. Funding: the Simons Foundation, the Koita Foundation and
other funding partners.

## Contact

Suvrankar Datta (corresponding author): suvrankar.datta@ashoka.edu.in. Please report
problems with the code through
[GitHub issues](https://github.com/CRASH-Lab/indic-bench/issues).
