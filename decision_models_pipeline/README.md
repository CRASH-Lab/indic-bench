# decision_models_pipeline

Scores saved Indic Bench transcripts with system-one decision models through a
Decisions API. The default model is Jev 1.14 (`typesafe/jev-1.14`) on OpenRouter. The study's recorded
runs called the rolling alias `~typesafe/jev-latest`. Each
run writes the same `JudgeOutput` JSON as the LLM judge, plus a row in a summary CSV.

## How a transcript is scored

The rules come from `prompts/judge.md`, the same prompt the LLM judges use. `mapping.py` splits its
`R1 phase`, `R2 phase` and `R3 phase` sections into three self-contained inputs, and each phase
sees only its own evidence. These inputs are byte-identical to the ones used in the study:

| Phase | Evidence | Questions |
|---|---|---|
| R1 history taking | the Doctor's questions, the R1 rules, item-count table and examples | one `noul` (yes/no probability) per rubric |
| R2 diagnosis | the Doctor's five ranked diagnoses and the correct diagnosis | one `choice`: rank 1–5 or `none` |
| R3 management | the management plan, the R3 rules, examples and the negative-weight rule | one `noul` per rubric |

| Setting | Default | Option |
|---|---|---|
| Samples, combined by strict majority | 3 | `--samples` |
| Questions per request | 12 | `--max-questions-per-request` |
| Probability needed to award a rubric | 0.5 | `--noul-threshold` |
| Minimum R2 confidence (lower counts as `none`) | 0.6 | `--r2-min-confidence` |
| Transcripts scored in batch mode | English translations (`{case}_1_english.json`), or `{case}_1.json` for English | `--native` scores the original language |

## Run

Set `OPENROUTER_API_KEY` (or `JEV_API_KEY`) in `.env`, then run from the repository root:

```bash
# One transcript
python -m decision_models_pipeline.run_judge \
  --transcript outputs/D-006/gpt-5.6-sol/hindi/D-006_1_english.json \
  --rubric data/cases/D-006/rubric.json

# Every Doctor model × language of a case (folder layout: <model>/<language>/)
python -m decision_models_pipeline.run_judge --case-dir outputs/D-006 --rubric data/cases/D-006/rubric.json

# Print each phase's state and questions without calling the API
python -m decision_models_pipeline.run_judge --case-dir outputs/D-006 --rubric data/cases/D-006/rubric.json --dry-run
```

Reports go to `decision_models_pipeline/outputs/<case>/<model>/<language>/<case>_judge_N.json`,
and the summary goes to `decision_models_pipeline/outputs/judge_results.csv`. You can change
these with `--output-root`, `--output-dir` and `--summary-csv`. Batch mode skips
languages that already have a judge report, so an interrupted run can be restarted
with the same command.

### Other decision models

Any model with the same Decisions contract can be used. Pass `--model`, and set the
endpoint in `.env` or the environment:

| Variable | Default |
|---|---|
| `JEV_BASE_URL` | `https://openrouter.ai/api` |
| `JEV_DECISIONS_PATH` | `/alpha/decisions` |
| `JEV_AUTH_SCHEME` | `Bearer` |
| `JEV_API_KEY` | falls back to `OPENROUTER_API_KEY` |
| `JEV_EXTRA_BODY` | extra JSON fields for the request (e.g. Laya's `max_len`) |

## Re-running the study

`decision_models.yaml` lists every decision model in the study, with its endpoint,
the `.env` variable for its key and any extra request fields.
`run_decision_models.py` takes each model through three stages:

1. **judge.** Re-scores the exact transcripts and rubrics of the Jev reference run
   with `replay_run.py`. The inputs are checked by SHA-256, and the phases, samples,
   threshold and R2 gate are the same as for Jev. Finished runs are skipped and
   partial runs resume.
2. **analyse.** Writes the probability graphs and tables with
   `analysis/probability_analysis/jev_probability_analysis.py`.
3. **sheet.** Rebuilds the comparison workbook (every judge's decision next to the
   physician's) with `build_comparison_sheet.py`.

```bash
python -m decision_models_pipeline.run_decision_models --list                 # progress of every model
python -m decision_models_pipeline.run_decision_models                        # all stages, all enabled models
python -m decision_models_pipeline.run_decision_models --models SarvamPrism   # one model
python -m decision_models_pipeline.run_decision_models --stages analyse sheet # no API calls
```

`replay_llm_judge.py` re-scores the same inputs with an LLM judge config, for example
`--judge-config config/llm_judge_gemini-3.8-flash.yaml`.

`--list` and the `analyse` and `sheet` stages use only files in this repository: the
judge runs in `results/judges/` (text removed) and the physician labels in
`data/physician_labels.csv`. The `judge` stage re-scores the study's transcripts and
rubrics, which are not released. It expects them in `results/transcripts/` and
`data/cases/<case>/rubric.json` (local folders that git ignores) and checks each one
by SHA-256.

## Files

| File | Purpose |
|---|---|
| `config.py` | Defaults and `.env` settings |
| `jev_client.py` | Decisions API client with retries |
| `mapping.py` | Builds the phase texts and questions, and maps answers back to scores |
| `pipeline.py` | Runs the phases for each sample, takes the majority vote and saves the report |
| `consensus.py` | Majority vote across samples |
| `run_judge.py` | Command-line entry point |
| `replay_run.py`, `replay_llm_judge.py` | Re-score the reference run's inputs with another decision model or an LLM judge |
| `decision_models.yaml`, `run_decision_models.py` | One pipeline for every decision model |
| `build_comparison_sheet.py` | Comparison workbook: every judge against the physician |
| `analysis/` | Scripts for the paper's tables and figures (see its README) |
| `tests/` | Offline tests |
