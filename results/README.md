# Results

The study outputs behind the paper's numbers. License: CC BY 4.0 (see
[`../data/LICENSE`](../data/LICENSE)). Rebuild every table and figure from these
files, offline, with `python scripts/run_04_tables.py`.

```text
results/
  transcripts/<case>/                 10 cases (D-006 ... D-100)
    batch_manifest.json               how the case was run (models, attempts, timings)
    <doctor>/<language>/              3 Doctor models × 6 languages
      <case>_N.json                   transcript in the consultation language (attempt N)
      <case>_N_english.json           English translation (non-English languages)
      <case>_judge_N.json             report from the batch-time LLM judge
  judges/<run>/                       one folder per judge, all scoring the same 180 English transcripts
    input_manifest.json               the exact inputs (transcript + rubric paths, SHA-256)
    judge_results.csv                 one row per transcript: scores per axis, cost, latency
    <case>/<doctor>/<language>/<case>_judge_N.json   full judge report (per-rubric decisions,
                                                     probabilities for decision models, usage)
```

| Run folder | Judge | Type |
|---|---|---|
| `all-ten-english-v1` | Jev (`~typesafe/jev-latest`), reference run | decision model |
| `clef-english-v1` | Clef | decision model |
| `drex-max-english-v1` | Drex Max | decision model |
| `gpt-6-luna-decisions-english-v1` | GPT-6 Luna | decision model |
| `mammoth-1-baseten-english-v1` | Mammoth-1 | decision model |
| `pplx-decider-v1.2-english-v1` | Pplx Decider | decision model |
| `sarvam-prism-english-v1` | Sarvam Prism | decision model |
| `laya-english-v1` | Laya (self-hosted) | decision model |
| `llm-gemini-3.8-flash-v3_2-english-v1` | Gemini 3.8 Flash | LLM judge |
| `llm-deepseek-v4-flash-v3_2-english-v1` | DeepSeek V4 Flash | LLM judge |

## Notes

- **Inputs are verified.** `decision_models_pipeline.replay_run` re-checks the SHA-256
  of every transcript and rubric against `all-ten-english-v1` before scoring.
- **Paths are relative.** File paths inside manifests and reports are relative to the
  repository root (for example `results/transcripts/D-006/...` or
  `data/cases/D-006/rubric.json`). Some provenance fields (such as `patient_path`, or
  `prompts/judge_v3_2.md`, the earlier name of `prompts/judge.md`) keep the path
  relative to the original working copy where the run happened.
- **Attempts.** A few transcripts have more than one attempt (`_2`, `_3`) after a
  failed or invalid run. The judges scored the attempt listed in `input_manifest.json`.
- **Physician ground truth** is in [`../data/physician_labels.csv`](../data/physician_labels.csv).
- `judge_comparison.xlsx` is written here by `run_04_tables.py`. It is a generated
  file and is not committed.
