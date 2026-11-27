#!/usr/bin/env bash
# Step 2: re-score the study's 180 English transcripts with the two LLM judges.
#
# Inputs:  results/judges/jev1.14-english-v1 (job list), plus the unreleased study
#          transcripts in results/transcripts/ and rubrics in data/cases/<case>/rubric.json
#          (local folders that git ignore; each file is checked by SHA-256)
# Outputs: results/judges/llm-gemini-3.8-flash-v3_2-english-v1/
#          results/judges/llm-deepseek-v4-flash-v3_2-english-v1/
# Keys:    GEMINI_API_KEY, OPENROUTER_API_KEY
# Cost:    LIVE API CALLS. Study cost: Gemini 3.8 Flash ~US$15.00, DeepSeek V4 Flash ~US$0.27.
#
# The committed folders are already complete, so this skips every job unless you
# point --output-root at a new folder (e.g. results/judges/my-rerun).
set -euo pipefail
cd "$(dirname "$0")/.."

python -m decision_models_pipeline.replay_llm_judge \
  --judge-config config/llm_judge_gemini-3.8-flash.yaml \
  --output-root "${GEMINI_OUT:-results/judges/llm-gemini-3.8-flash-v3_2-english-v1}"
python -m decision_models_pipeline.replay_llm_judge \
  --judge-config config/llm_judge_deepseek-v4-flash.yaml \
  --output-root "${DEEPSEEK_OUT:-results/judges/llm-deepseek-v4-flash-v3_2-english-v1}"
