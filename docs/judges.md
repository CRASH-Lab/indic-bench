# Judges

Two kinds of judge score each English transcript against the case rubric: a chat
**LLM judge**, and **decision models** that answer typed yes/no and choice questions.
Both read the same rules.

**One judge prompt for both judge types.** LLM judges receive `prompts/judge.md` whole.
For decision models, `decision_models_pipeline/mapping.py` splits its `R1 phase`,
`R2 phase` and `R3 phase` sections into three self-contained inputs, so the scoring
rules and worked examples are the same for every judge. A test checks that these
inputs are byte-identical to the ones the decision models received in the study.

> **Inputs.** The study's transcripts and rubrics are not released. The examples use
> transcripts you generate yourself (`outputs/`, see [pipeline.md](pipeline.md)) and
> rubrics in `data/cases/<case>/rubric.json`, a local folder that git ignores.

> **Live API calls.** Every command on this page except `--dry-run` calls paid APIs.
> Study cost for all 180 transcripts: Gemini 3.8 Flash ~US$15.00, DeepSeek V4 Flash
> ~US$0.27, and US$0.08–0.72 per decision model.

## LLM judge

```bash
python -m indic_bench.main judge \
  --transcript outputs/D-006/gpt-5.6-sol/hindi/D-006_1_english.json \
  --rubric data/cases/D-006/rubric.json \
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

## Decision models

Decision models answer typed questions through a Decisions API and return
probabilities instead of text. `decision_models_pipeline` scores in three phases, and
each phase sees only its own evidence:

| Phase | Evidence | Question type |
|---|---|---|
| R1 history taking | the Doctor's questions | one yes/no (`noul`) per rubric, ≤12 per request; weight awarded if probability ≥ 0.5 |
| R2 diagnosis | the five ranked diagnoses | one `choice` among ranks 1–5 or none; matches below 0.6 confidence count as none |
| R3 management | the management plan | one yes/no per rubric, as for R1 |

Each transcript is scored 3 times, and each rubric takes the majority verdict.

```bash
# Print exactly what the model would receive, without calling the API (free; needs a transcript)
python -m decision_models_pipeline.run_judge --case-dir outputs/D-006 \
  --rubric data/cases/D-006/rubric.json --dry-run

# One transcript (live)
python -m decision_models_pipeline.run_judge \
  --transcript outputs/D-006/gpt-5.6-sol/hindi/D-006_1_english.json \
  --rubric data/cases/D-006/rubric.json

# Every Doctor model × language of a case (live; English translations by default)
python -m decision_models_pipeline.run_judge --case-dir outputs/D-006 \
  --rubric data/cases/D-006/rubric.json
```

To use another decision model, pass `--model` and point the client at its endpoint
with `JEV_BASE_URL`, `JEV_DECISIONS_PATH`, `JEV_AUTH_SCHEME` and `JEV_API_KEY`.
`decision_models_pipeline/decision_models.yaml` lists the endpoint and settings for
every model in the study:

| Model | Model ID | Endpoint |
|---|---|---|
| Jev 1.14 | `typesafe/jev-1.14` (the study's runs called `~typesafe/jev-latest`) | OpenRouter |
| Clef | `cloudflare/clef` | OpenRouter |
| Drex Max | `nace-ai/drex-max` | OpenRouter |
| GPT-6 Luna | `openai/gpt-6-luna-decisions` | OpenRouter |
| Pplx Decider | `perplexity/pplx-decider-v1.2` | OpenRouter |
| Mammoth-1 | `decision-models/baseten-mammoth-27b-latest` | Baseten |
| Sarvam Prism | `sarvam-prism` | Sarvam |
| Laya | `laya` | self-hosted (start `laya-serve` on port 8012) |

## Re-running the study

`decision_models_pipeline/run_decision_models.py` re-scores the exact transcripts and
rubrics of the Jev reference run (each checked by SHA-256) for every model in that
file, then rebuilds the analysis and the comparison workbook.
`decision_models_pipeline/replay_llm_judge.py` does the same for the LLM judges.

```bash
python -m decision_models_pipeline.run_decision_models --list                  # progress of every model (free)
python -m decision_models_pipeline.run_decision_models --stages analyse sheet  # no API calls (free)
python -m decision_models_pipeline.run_decision_models --models SarvamPrism    # one model (live)
```

Re-judging the study's inputs needs the unreleased transcripts and rubrics (in
`results/transcripts/` and `data/cases/`, which git ignores). Every input is checked
against the SHA-256 in `results/judges/jev1.14-english-v1`. `--list` and the
`analyse`/`sheet` stages need only the committed judge outputs. More detail is in
[`decision_models_pipeline/README.md`](../decision_models_pipeline/README.md).
