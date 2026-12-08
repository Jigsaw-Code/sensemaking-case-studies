#!/bin/bash
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


set -ex  # print all commands and exit on failures.

# Ensure we are in the root of the chattanooga case study directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CASE_STUDY_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$CASE_STUDY_DIR" || exit 1

# Check for required arguments
if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <input_csv> <output_dir> [gemini_api_key] [agent_environment_id] [fact_checking_environment_id]"
  exit 1
fi

INPUT_CSV=$1
OUTPUT_DIR=$2
GEMINI_API_KEY=${3:-$GEMINI_API_KEY}
if [ -z "$GEMINI_API_KEY" ]; then
  echo "Error: GEMINI_API_KEY must be provided as 3rd argument or set in environment."
  exit 1
fi

AGENT_ENVIRONMENT_ID=${4:-${AGENT_ENVIRONMENT_ID:-""}}
FACT_CHECKING_ENVIRONMENT_ID=${5:-${FACT_CHECKING_ENVIRONMENT_ID:-""}}
PYTHON_BIN=${PYTHON_BIN:-"python3"}
MODEL_NAME=${MODEL_NAME:-"gemini-3.8-flash"}
DR_AGENT=${DR_AGENT:-"deep-research-preview-04-2026"}
FILE_AGENT_MODEL_NAME=${FILE_AGENT_MODEL_NAME:-"antigravity-preview-05-2026"}
DC_MODEL_NAME=${DC_MODEL_NAME:-"gemini-3.7-flash"}
PROPOSAL_COLUMN=${PROPOSAL_COLUMN:-"proposal"}

# Pipeline config, passed to every phase via --config. Override with CONFIG.
# Which steps run is decided by what the config declares:
#   - data_commons.place_dcid present  -> Data Commons pathway runs
#   - file_sources non-empty           -> File Agent pathway runs
#   - report_rubric non-empty          -> reports are scored (Phase 4)
# Deep Research always runs.
CONFIG=${CONFIG:-"panoramic_insights/config.json"}
read -r RUN_DATA_COMMONS RUN_FILE_AGENT RUN_REPORT_SCORING < <("$PYTHON_BIN" - "$CONFIG" <<'EOF'
import sys
from panoramic_insights import insights_prompts
config = insights_prompts.load_config(sys.argv[1])
print(int(bool(config.data_commons.get("place_dcid"))), int(bool(config.file_sources)), int(bool(config.report_rubric)))
EOF
)
echo "Pathways: deep_research=1 data_commons=$RUN_DATA_COMMONS file_agent=$RUN_FILE_AGENT report_scoring=$RUN_REPORT_SCORING"

mkdir -p "$OUTPUT_DIR"

# Intermediate files
PHASE_1_OUTPUT="${OUTPUT_DIR}/phase_1_prompts.csv"
PHASE_2_DEEP_OUTPUT="${OUTPUT_DIR}/phase_2_deep_research.csv"
PHASE_2_DC_OUTPUT="${OUTPUT_DIR}/phase_2_data_commons_research.csv"
PHASE_2_FILE_AGENT_OUTPUT="${OUTPUT_DIR}/phase_2_file_agent_research.csv"
PHASE_3_OUTPUT="${OUTPUT_DIR}/phase_3_structured_insights.csv"
PHASE_3_REPORTS_OUTPUT="${OUTPUT_DIR}/phase_3_proposal_reports.csv"
PHASE_4_OUTPUT="${OUTPUT_DIR}/phase_4_report_scores.csv"

if [ -f "$PHASE_1_OUTPUT" ]; then
  echo "Phase 1 output already exists at $PHASE_1_OUTPUT, skipping generation."
else
  echo "Running Phase 1: Generating research ideas prompts..."
  "$PYTHON_BIN" -m panoramic_insights.phase_1_generate_research_ideas_prompts \
    --input_csv "$INPUT_CSV" \
    --output_csv "$PHASE_1_OUTPUT" \
    --proposal_column "$PROPOSAL_COLUMN" \
    --config "$CONFIG" \
    --gemini_api_key "$GEMINI_API_KEY" \
    --model_name "$MODEL_NAME"
fi

if [ -f "$PHASE_2_DEEP_OUTPUT" ]; then
  echo "Phase 2 (Pathway 1) output already exists at $PHASE_2_DEEP_OUTPUT, skipping generation."
else
  echo "Running Phase 2 (Pathway 1): Running Deep Research..."
  "$PYTHON_BIN" -m panoramic_insights.phase_2_run_deep_research \
    --input_csv "$PHASE_1_OUTPUT" \
    --output_csv "$PHASE_2_DEEP_OUTPUT" \
    --config "$CONFIG" \
    --gemini_api_key "$GEMINI_API_KEY" \
    --dr_agent "$DR_AGENT"
fi

# Research CSV flags for Phase 3, one per pathway that ran.
RESEARCH_CSV_ARGS=(--deep_research_csv "$PHASE_2_DEEP_OUTPUT")

if [ "$RUN_DATA_COMMONS" -eq 1 ]; then
  if [ -f "$PHASE_2_DC_OUTPUT" ]; then
    echo "Phase 2 (Pathway 2) output already exists at $PHASE_2_DC_OUTPUT, skipping generation."
  else
    echo "Running Phase 2 (Pathway 2): Running Data Commons Research..."
    "$PYTHON_BIN" -m panoramic_insights.phase_2_run_datacommons_research \
      --input_csv "$PHASE_1_OUTPUT" \
      --output_csv "$PHASE_2_DC_OUTPUT" \
      --config "$CONFIG" \
      --gemini_api_key "$GEMINI_API_KEY" \
      --model_name "$DC_MODEL_NAME" \
      --max_concurrency 2
  fi
  RESEARCH_CSV_ARGS+=(--data_commons_csv "$PHASE_2_DC_OUTPUT")
else
  echo "Skipping Phase 2 (Pathway 2): no data_commons place configured."
fi

FILE_AGENT_VERIFY_ARGS=()
if [ "$RUN_FILE_AGENT" -eq 1 ]; then
  if [ -f "$PHASE_2_FILE_AGENT_OUTPUT" ]; then
    echo "Phase 2 (Pathway 3) output already exists at $PHASE_2_FILE_AGENT_OUTPUT, skipping generation."
  else
    echo "Running Phase 2 (Pathway 3): Running File Agent Research..."
    "$PYTHON_BIN" -m panoramic_insights.phase_2_run_file_agent \
      --input_csv "$PHASE_1_OUTPUT" \
      --output_csv "$PHASE_2_FILE_AGENT_OUTPUT" \
      --config "$CONFIG" \
      --agent_environment_id "$AGENT_ENVIRONMENT_ID" \
      --gemini_api_key "$GEMINI_API_KEY" \
      --file_agent_model_name "$FILE_AGENT_MODEL_NAME"
  fi
  RESEARCH_CSV_ARGS+=(--file_agent_csv "$PHASE_2_FILE_AGENT_OUTPUT")
  FILE_AGENT_VERIFY_ARGS=(
    --file_agent_environment_id "$AGENT_ENVIRONMENT_ID"
    --file_agent_metadata_csv "$PHASE_2_FILE_AGENT_OUTPUT"
  )
else
  echo "Skipping Phase 2 (Pathway 3): no file_sources configured."
fi

if [ -f "$PHASE_3_OUTPUT" ]; then
  echo "Phase 3 insights output already exists at $PHASE_3_OUTPUT, skipping generation."
else
  echo "Running Phase 3 (Stage 1): Generating structured insights..."
  "$PYTHON_BIN" -m panoramic_insights.phase_3_generate_structured_insights \
    --stage insights \
    "${RESEARCH_CSV_ARGS[@]}" \
    --output_csv "$PHASE_3_OUTPUT" \
    --config "$CONFIG" \
    --gemini_api_key "$GEMINI_API_KEY" \
    --model_name "$MODEL_NAME"
fi

echo "Running Phase 3 (Verification): Verifying citation traces..."
"$PYTHON_BIN" -m panoramic_insights.phase_3_verify_citations \
  --input_csv "$PHASE_3_OUTPUT" \
  "${FILE_AGENT_VERIFY_ARGS[@]}" \
  --fact_checking_agent_environment_id "$FACT_CHECKING_ENVIRONMENT_ID" \
  --gemini_api_key "$GEMINI_API_KEY" \
  --model_name "$MODEL_NAME"

echo "Running Phase 3 (Stage 2): Composing proposal reports from verified insights..."
"$PYTHON_BIN" -m panoramic_insights.phase_3_generate_structured_insights \
  --stage reports \
  "${RESEARCH_CSV_ARGS[@]}" \
  --output_csv "$PHASE_3_OUTPUT" \
  --reports_csv "$PHASE_3_REPORTS_OUTPUT" \
  --config "$CONFIG" \
  --gemini_api_key "$GEMINI_API_KEY" \
  --model_name "$MODEL_NAME"

if [ "$RUN_REPORT_SCORING" -eq 1 ]; then
  echo "Running Phase 4: Scoring proposal reports against the report rubric..."
  "$PYTHON_BIN" -m panoramic_insights.phase_4_evaluate_reports \
    --reports_csv "$PHASE_3_REPORTS_OUTPUT" \
    --output_csv "$PHASE_4_OUTPUT" \
    --config "$CONFIG" \
    --gemini_api_key "$GEMINI_API_KEY" \
    --model_name "$MODEL_NAME"
else
  echo "Skipping Phase 4: no report_rubric configured."
fi

echo "Pipeline complete. Results are in $OUTPUT_DIR"
