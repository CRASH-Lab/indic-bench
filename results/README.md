# Results: judge outputs

Every judge's grading of the 180 study conversations. License: CC BY 4.0 (see
[`../data/LICENSE`](../data/LICENSE)). Rebuild the paper's tables and figures from these
files, offline, with `python scripts/run_04_tables.py`.

**Text removed.** The transcripts and rubrics are not released (see the
[datasheet](../data/README.md)). In every file here, rubric item text, the LLM judges'
verbatim quotes from the transcripts (`evidence`), and the Doctor models' diagnosis
strings (`matched_diagnosis`) have been removed or set to `null`. Everything the
analysis uses is kept: rubric IDs, awarded scores and votes, decision-model
probabilities, token usage, cost and latency.

```text
results/judges/<run>/
  input_manifest.json      the exact inputs that were judged (paths and SHA-256 of each transcript and rubric)
  judge_results.csv        one row per conversation: axis scores, cost, latency
  <case>/<doctor>/<language>/<case>_judge_N.json
                           one judge report: per-rubric decisions and votes, probabilities
                           (decision models, in `evidence` as "avg noul=…"), usage, timing
```

| Run folder | Judge (paper name) | Type |
|---|---|---|
| `jev1.14-english-v1` | Jev 1.14, the reference run (recorded model ID `~typesafe/jev-latest`) | decision model |
| `clef-english-v1` | Clef | decision model |
| `drex-max-english-v1` | Drex Max | decision model |
| `gpt-6-luna-decisions-english-v1` | GPT-6 Luna (Decisions API) | decision model |
| `mammoth-1-baseten-english-v1` | Mammoth-1 | decision model |
| `pplx-decider-v1.2-english-v1` | Pplx Decider v1.2 | decision model |
| `sarvam-prism-english-v1` | Sarvam Prism | decision model |
| `llm-gemini-3.8-flash-v3_2-english-v1` | Gemini 3.8 Flash | LLM judge |
| `llm-deepseek-v4-flash-v3_2-english-v1` | DeepSeek V4 Flash | LLM judge |
| `laya-english-v1` | Laya (self-hosted; not in the paper) | decision model |

## Sheets

`results/sheets/` holds the workbooks behind the paper's tables (CC BY 4.0). Like the
judge outputs, they have scores only, with no rubric or transcript text. Source paths in
them point to the judge reports in `results/judges/`.

| File | Contents |
|---|---|
| `judge_decisions_vs_physician.xlsx` | every rubric evaluation (8,496 rows): the physician reference score next to each judge's score and Yes/No decision, with a per-judge agreement summary |
| `judge_cost_latency_per_evaluation.xlsx` | one row per judge report (1,800): tokens, cost, cost basis and rubric-completion time, with field definitions |
| `judge_agreement_metrics.xlsx` | error rate, Cohen's kappa, Gwet's AC1, sensitivity, specificity, F1, PPV/NPV by axis, with 95% bootstrap CIs (20,000 resamples of the 180 conversations), paired comparisons with Jev 1.14, counts and methods |

## Notes

- **The judged inputs are pinned.** Each `input_manifest.json` records the SHA-256 of
  every transcript and rubric. Every judge scored byte-identical inputs: those of the
  Jev reference run.
- **The paths are provenance only.** Paths such as `results/transcripts/...` and
  `data/cases/...` inside the manifests and reports show where the unreleased inputs
  were. They are not in this repository.
- **Attempts.** A few conversations have more than one attempt (`_2`, `_3`) after a
  failed run. The judges scored the attempt listed in `input_manifest.json`.
- **Generated file.** `run_04_tables.py` writes `judge_comparison.xlsx` here (every
  judge's decision next to the physician's). It is generated and not committed.
