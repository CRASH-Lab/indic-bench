#!/usr/bin/env bash
# Step 1: generate Doctor-Patient transcripts (3 Doctor models x 6 languages per case),
# translate non-English ones into English, and score each with the default LLM judge.
#
# Inputs:  data/cases/<case>/patient_<language>.json, data/cases/<case>/rubric.json
#          (a local folder that git ignores; the study's cases are not released)
#          config/batch_models.yaml (Doctor models), config/models.yaml
# Outputs: outputs/<case>/<doctor>/<language>/<case>_1.json (+ _english.json, judge report)
# Keys:    GEMINI_API_KEY, OPENROUTER_API_KEY, SARVAM_API_KEY  (see .env.example)
# Cost:    LIVE API CALLS. The study recorded ~US$20 for 10 cases (lower bound:
#          some calls had no price); budget at least ~US$2 per case.
#
# The study's judge outputs are in results/judges/. Use this step to generate new
# transcripts. Restartable: finished jobs are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."

CASES=("$@")
if [ ${#CASES[@]} -eq 0 ]; then
  echo "usage: $0 CASE_ID [CASE_ID ...]   e.g. $0 D-006" >&2
  exit 2
fi
for case_id in "${CASES[@]}"; do
  python -m indic_bench.main batch-run --batch-dir data/cases --case-id "$case_id" --output-root outputs
done
