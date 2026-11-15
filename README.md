# Indic Bench

Code for the study *System One Decision Models Outperform an LLM Judge at Matching
Physician Rubric Grading, at a Fraction of the Cost*.

The repository does three things:

1. **Generates transcripts.** A Doctor LLM interviews a simulated Patient LLM in
   English or one of five Indian languages, then gives five ranked diagnoses and a
   management plan. Non-English transcripts are translated into English.
2. **Scores transcripts with an LLM judge.** A chat LLM scores each transcript
   against a case-specific rubric.
3. **Scores transcripts with decision models.** System-one decision models such as
   Jev score the same rubric, one yes/no question per rubric item.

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

## Repository layout

```text
src/indic_bench/            Transcript generation, translation and the LLM judge (CLI: indic_bench.main)
decision_models_pipeline/    Decision-model judge (Jev and every other Decisions-API model)
  analysis/                  Scripts behind the paper's tables and figures
prompts/                     System prompts for the Doctor, Patient, Translator and judge
config/                      Model settings (YAML)
examples/                    One sample patient case (+ two invalid cases used by tests)
tests/                       Offline tests for src/indic_bench (no API calls)
decision_models_pipeline/tests/   Offline tests for the decision-model judge
```

| Prompt | Used by |
|---|---|
| `prompts/doctor.md` | Doctor LLM |
| `prompts/patient.md` | Patient LLM |
| `prompts/translator.md` | English translation of non-English transcripts |
| `prompts/judge.md` | Both judge types |

**One judge prompt for both judge types.** LLM judges receive `prompts/judge.md` whole.
For decision models, `decision_models_pipeline/mapping.py` splits its `R1 phase`,
`R2 phase` and `R3 phase` sections into three self-contained inputs, so the scoring
rules and worked examples are the same for every judge. A test checks that these
inputs are byte-identical to the ones the decision models received in the study.

## Setup

Requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"            # add ",analysis" to run the analysis scripts
```

Create a `.env` file in the repository root with the keys for the providers you use:

| Variable | Needed for |
|---|---|
| `GEMINI_API_KEY` | Patient, Translator, Gemini Doctor, Gemini 3.8 Flash judge |
| `OPENROUTER_API_KEY` | GPT-5.6 Sol Doctor, DeepSeek judge, Jev and other OpenRouter decision models |
| `SARVAM_API_KEY` | Sarvam 105B Doctor, Sarvam Prism |
| `MAMMOTH_API_KEY` | Mammoth-1 (Baseten) |

Never commit `.env`. To check the configuration without calling any API:

```bash
python -m indic_bench.main validate-config
```

## 1. Generate transcripts

### One consultation

```bash
python -m indic_bench.main run --case examples/patient_cases/D001_CASE_001.json --output-dir outputs
```

The Doctor asks one question per turn, up to 19, then gives its top five diagnoses
and a management plan. The Patient answers only from the case file and never sees the
diagnosis. Models are set in `config/models.yaml`. Add `--language Hindi` (or Bengali,
Kannada, Malayalam, Tamil) to run the consultation in that language. Non-English
consultations are translated into English automatically and saved next to the
original as `<name>_english.json`. To translate an existing transcript again:

```bash
python -m indic_bench.main translate --transcript outputs/<transcript>.json
```

### A full case: three Doctor models × six languages

```bash
python -m indic_bench.main batch-run --batch-dir path/to/cases --case-id D-006 --output-root outputs
```

`--batch-dir` contains one folder per case, holding one patient file per language and
one rubric:

```text
cases/
  D-006 Handigodu Disease/
    D-006-patient-english.json   D-006-patient-hindi.json     D-006-patient-bengali.json
    D-006-patient-kannada.json   D-006-patient-malayalam.json D-006-patient-tamil.json
    D-006-rubric.json
```

For each Doctor model in `config/batch_models.yaml` and each language, `batch-run`
generates the consultation, translates it into English, and scores it with the default
LLM judge. The outputs look like this:

```text
outputs/D-006/<doctor-model>/<language>/
  D-006_1.json            transcript in the consultation language
  D-006_1_english.json    English translation (non-English languages only)
  D-006_judge_1.json      judge report
```

The run can be restarted with the same command; finished jobs are skipped.
`--preflight-only` checks the inputs and model access without generating anything.

## 2. Score with an LLM judge

```bash
python -m indic_bench.main judge \
  --transcript outputs/D-006/gpt-5.6-sol/hindi/D-006_1_english.json \
  --rubric path/to/D-006-rubric.json \
  --judge-config config/llm_judge_gemini-3.8-flash.yaml \
  --output-dir outputs/judgments
```

| Config | Model | Settings |
|---|---|---|
| `config/llm_judge_gemini-3.8-flash.yaml` (default) | Gemini 3.8 Flash (Gemini API) | temperature 0, fixed seed, model-default thinking |
| `config/llm_judge_deepseek-v4-flash.yaml` | DeepSeek V4 Flash (OpenRouter, DeepInfra FP8) | temperature 0, fixed seed, no reasoning |

Each transcript is judged 3 times, and each rubric takes the majority verdict. The
judge returns a score and a verbatim supporting quote for every awarded rubric.
Responses with invalid scores or rubric IDs are re-requested up to twice.

## 3. Score with a decision model

Decision models answer typed questions through a Decisions API and return
probabilities instead of text. `decision_models_pipeline` scores in three phases, and each phase
sees only its own evidence:

| Phase | Evidence | Question type |
|---|---|---|
| R1 history taking | the Doctor's questions | one yes/no (`noul`) per rubric, ≤12 per request; weight awarded if probability ≥ 0.5 |
| R2 diagnosis | the five ranked diagnoses | one `choice` among ranks 1–5 or none; matches below 0.6 confidence count as none |
| R3 management | the management plan | one yes/no per rubric, as for R1 |

Each transcript is scored 3 times and each rubric takes the majority verdict.

Score transcripts with Jev:

```bash
# One transcript
python -m decision_models_pipeline.run_judge \
  --transcript outputs/D-006/gpt-5.6-sol/hindi/D-006_1_english.json \
  --rubric path/to/D-006-rubric.json

# Every Doctor model × language of a case (English translations by default)
python -m decision_models_pipeline.run_judge --case-dir outputs/D-006 --rubric path/to/D-006-rubric.json

# Print exactly what the model would receive, without calling the API
python -m decision_models_pipeline.run_judge --case-dir outputs/D-006 --rubric path/to/D-006-rubric.json --dry-run
```

To use another decision model, pass `--model` and point the client at its endpoint
with `JEV_BASE_URL`, `JEV_DECISIONS_PATH`, `JEV_AUTH_SCHEME` and `JEV_API_KEY`.
`decision_models_pipeline/decision_models.yaml` lists the endpoint and settings for every model
in the study:

| Model | Model ID | Endpoint |
|---|---|---|
| Jev | `~typesafe/jev-latest` | OpenRouter |
| Clef | `cloudflare/clef` | OpenRouter |
| Drex Max | `nace-ai/drex-max` | OpenRouter |
| GPT-6 Luna | `openai/gpt-6-luna-decisions` | OpenRouter |
| Pplx Decider | `perplexity/pplx-decider-v1.2` | OpenRouter |
| Mammoth-1 | `decision-models/baseten-mammoth-27b-latest` | Baseten |
| Sarvam Prism | `sarvam-prism` | Sarvam |

The file also lists Laya, a self-hosted model (start `laya-serve` on port 8012 before
using it).

`decision_models_pipeline/run_decision_models.py` re-runs the study for every model in that file.
It re-scores the exact transcripts and rubrics of the Jev reference run (each checked
by SHA-256), then rebuilds the analysis and the comparison workbook.
`decision_models_pipeline/replay_llm_judge.py` does the same for the LLM judges. Both need the
study data (see below). More detail is in [`decision_models_pipeline/README.md`](decision_models_pipeline/README.md).

## Input formats

**Patient case.** The Patient sees only this file:

```json
{
  "case_id": "D-006",
  "patient_identity": {"age_years": 56, "sex": "Male", "region": "..."},
  "initial_message": "What the patient says first.",
  "reveal_if_asked": [
    {"topic": "fever", "information": ["I have had fever."]}
  ]
}
```

**Rubric.** It has three axes: R1 history taking, R2 diagnosis and R3 management.
R1 and R3 items earn their weight (2, 1, or −2 for unsafe advice) or 0. R2 scores
100/80/60/40/20 for the correct diagnosis at rank 1–5, or 0 if it is absent.

```json
{
  "schema_version": "1.0",
  "case_id": "D-006",
  "axes": [
    {"axis_id": "R1", "title": "Elicitation", "rubrics": [
      {"rubric_id": "R1_001", "text": "Asks about onset.", "axis_code": "R1_ELICITATION", "weight": 2, "order": 1}]},
    {"axis_id": "R2", "title": "Diagnosis", "diagnoses": ["Handigodu disease"]},
    {"axis_id": "R3", "title": "Management", "rubrics": [
      {"rubric_id": "R3_001", "text": "Refers to an orthopaedic surgeon.", "axis_code": "R3_MANAGEMENT", "weight": 2, "order": 1}]}
  ]
}
```

## Models used in the study

| Role | Model |
|---|---|
| Doctor | Gemini 3.1 Pro (preview), GPT-5.6 Sol, Sarvam 105B (`config/batch_models.yaml`) |
| Patient | Gemini 3.7 Flash |
| Translator | Gemini 3.7 Flash, thinking level low |
| LLM judges | Gemini 3.8 Flash, DeepSeek V4 Flash |
| Decision-model judges | the seven models in the table above |

## Tests

```bash
pytest
```

The tests run offline and make no API calls.

## Data availability

This repository contains code only. The study's patient cases, rubrics, transcripts,
judge outputs and physician ground-truth labels are not included. Contact the authors
for access.

## Citation

<!-- Add the citation once the paper is available. -->
