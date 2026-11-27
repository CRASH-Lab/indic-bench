#!/usr/bin/env bash
# Step 3: score the same 180 transcripts with every decision model in
# decision_models_pipeline/decision_models.yaml (Jev is the reference run).
#
# Inputs:  results/judges/jev1.14-english-v1 (job list), plus the unreleased study
#          transcripts in results/transcripts/ and rubrics in data/cases/<case>/rubric.json
#          (local folders that git ignore; each file is checked by SHA-256)
# Outputs: results/judges/<model>-english-v1/
# Keys:    OPENROUTER_API_KEY, MAMMOTH_API_KEY, SARVAM_API_KEY, LAYA_API_KEY
#          (Laya is self-hosted: start laya-serve on port 8012 first)
# Cost:    LIVE API CALLS. Study cost per model for all 180 transcripts: US$0.08-0.72
#          (about US$2.20 for all seven hosted models).
#
# The committed run folders are complete, so finished models are skipped.
# Pass model names to run a subset, e.g.: scripts/run_03_decision_models.sh Clef
set -euo pipefail
cd "$(dirname "$0")/.."

if [ $# -gt 0 ]; then
  python -m decision_models_pipeline.run_decision_models --stages judge --models "$@"
else
  python -m decision_models_pipeline.run_decision_models --stages judge
fi
