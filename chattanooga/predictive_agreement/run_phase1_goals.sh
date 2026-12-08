#!/usr/bin/env bash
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
#
# Executes the Chattanooga Phase 1 public goals pipeline end-to-end:
#   1. Format raw Phase 1 survey responses into structured Q&A transcripts.
#   2. Categorize open-text responses into topics, opinions, and quotes.
#   3. Generate abstract public goal statements with Chattanooga framing context.
#   4. Refine and deduplicate per-topic candidate goals (src.proposition_refinement.main).
#   5. Export top-3 per-topic goals to CSV (src.world_model.main) to stay under
#      the 52-statement per-category Schulze-PAV ranking ceiling.
#   6. Classify candidate goals into Transportation, Parks, and Both domains.
#   7. Score and rank goal candidates with Simulated Jury + Schulze-PAV.
#
# Usage:
#   bash predictive_agreement/run_phase1_goals.sh \
#     --input_csv /path/to/phase1_survey.csv \
#     --output_dir /path/to/phase1_run

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GOALS_CONTEXT_FILE="${SCRIPT_DIR}/prompts/goals_framing_context.md"
GOALS_JURY_CONTEXT_FILE="${SCRIPT_DIR}/prompts/goals_jury_context.md"

INPUT_CSV=""
OUTPUT_DIR=""
CATEGORIZATION_MODEL="gemini-3.8-flash"
PROPOSITION_MODEL="gemini-3.8-flash"
REFINEMENT_MODEL="gemini-3.8-flash"
GOAL_CATEGORIZER_MODEL="gemini-3.5-flash-lite"
JURY_MODEL="gemini-3.5-flash-lite"
MAX_CONCURRENT_CALLS="50"
PROP_COUNT="5"
GEMINI_API_KEY_ARG="${GEMINI_API_KEY:-}"

while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --input_csv) INPUT_CSV="$2"; shift ;;
    --output_dir) OUTPUT_DIR="$2"; shift ;;
    --categorization_model) CATEGORIZATION_MODEL="$2"; shift ;;
    --proposition_model) PROPOSITION_MODEL="$2"; shift ;;
    --refinement_model) REFINEMENT_MODEL="$2"; shift ;;
    --goal_categorizer_model) GOAL_CATEGORIZER_MODEL="$2"; shift ;;
    --jury_model) JURY_MODEL="$2"; shift ;;
    --max_concurrent_calls) MAX_CONCURRENT_CALLS="$2"; shift ;;
    --prop_count) PROP_COUNT="$2"; shift ;;
    --gemini_api_key) GEMINI_API_KEY_ARG="$2"; shift ;;
    *) echo "Unknown parameter: $1" >&2; exit 1 ;;
  esac
  shift
done

if [[ -z "${INPUT_CSV}" || -z "${OUTPUT_DIR}" ]]; then
  echo "Usage: $0 --input_csv <survey.csv> --output_dir <run_dir>" >&2
  exit 1
fi

if [[ -z "${GEMINI_API_KEY_ARG}" ]]; then
  echo "Error: Provide --gemini_api_key or set GEMINI_API_KEY." >&2
  exit 1
fi

FORMATTED_DIR="${OUTPUT_DIR}/01_formatted"
CATEGORIZED_DIR="${OUTPUT_DIR}/02_categorized"
GOALS_DIR="${OUTPUT_DIR}/03_goals"
REFINED_DIR="${OUTPUT_DIR}/04_refined_goals"
PARTITIONS_DIR="${OUTPUT_DIR}/05_goal_partitions"
JURY_DIR="${OUTPUT_DIR}/06_simulated_jury"

mkdir -p \
  "${FORMATTED_DIR}" \
  "${CATEGORIZED_DIR}" \
  "${GOALS_DIR}" \
  "${REFINED_DIR}" \
  "${PARTITIONS_DIR}" \
  "${JURY_DIR}"

echo "[Stage 1/7] Formatting raw Phase 1 survey responses..."
python3 -m predictive_agreement.csv_qa_formatter \
  --input_csv "${INPUT_CSV}" \
  --output_dir "${FORMATTED_DIR}"

echo "[Stage 2/7] Categorizing open-text responses..."
python3 -m src.categorization_runner \
  --input_file "${FORMATTED_DIR}/chattanooga_processed.csv" \
  --output_dir "${CATEGORIZED_DIR}" \
  --model_name "${CATEGORIZATION_MODEL}" \
  --gemini_api_key "${GEMINI_API_KEY_ARG}" \
  --max_concurrent_calls "${MAX_CONCURRENT_CALLS}"

echo "[Stage 3/7] Generating abstract public goal propositions..."
python3 -m src.propositions.proposition_generator \
  --r1_input_file "${CATEGORIZED_DIR}/categorized_without_other_filtered.csv" \
  --output_dir "${GOALS_DIR}" \
  --output_file_name "chattanooga_goals" \
  --prop_count "${PROP_COUNT}" \
  --model_name "${PROPOSITION_MODEL}" \
  --gemini_api_key "${GEMINI_API_KEY_ARG}" \
  --additional_context_file "${GOALS_CONTEXT_FILE}" \
  --no-include_opinion

echo "[Stage 4/7] Refining and deduplicating per-topic public goals..."
python3 -m src.proposition_refinement.main \
  --input_pkl "${GOALS_DIR}/chattanooga_goals.pkl" \
  --output_pkl "${REFINED_DIR}/world_model_refined.pkl" \
  --simulated_jury_model_name "${JURY_MODEL}" \
  --nuanced_propositions_model_name "${REFINEMENT_MODEL}" \
  --propositions_per_opinion 3 \
  --final_propositions_per_topic 3 \
  --deduplication_method rank_filling \
  --approval_batch_size 1 \
  --jury_size 1.0 \
  --gemini_api_key "${GEMINI_API_KEY_ARG}"

echo "[Stage 5/7] Exporting top-3 per-topic candidate goals to CSV..."
python3 -m src.world_model.main \
  "${REFINED_DIR}/world_model_refined.pkl" \
  --query selected_by_topic \
  --top_n_topic 3 \
  --output_format csv > "${REFINED_DIR}/cross_topic_candidates.csv"

echo "[Stage 6/7] Categorizing candidate goals into domain partitions..."
python3 -m predictive_agreement.goal_categorizer \
  --input_csv "${REFINED_DIR}/cross_topic_candidates.csv" \
  --output_csv "${PARTITIONS_DIR}/goals_categorized.csv" \
  --partition_dir "${PARTITIONS_DIR}" \
  --model_name "${GOAL_CATEGORIZER_MODEL}" \
  --gemini_api_key "${GEMINI_API_KEY_ARG}" \
  --max_concurrent_calls "${MAX_CONCURRENT_CALLS}"

JURY_PARTICIPANTS_CSV="${FORMATTED_DIR}/chattanooga_processed.csv"
if [[ -f "${FORMATTED_DIR}/chattanooga_ranking_cohort.csv" ]]; then
  JURY_PARTICIPANTS_CSV="${FORMATTED_DIR}/chattanooga_ranking_cohort.csv"
fi

echo "[Stage 7/7] Running Simulated Jury + Schulze-PAV selection..."
python3 -m src.simulated_jury.main \
  --participants_csv "${JURY_PARTICIPANTS_CSV}" \
  --statements_csv "${PARTITIONS_DIR}/goals_categorized.csv" \
  --output_csv "${JURY_DIR}/goals_schulze_pav_results.csv" \
  --model_name "${JURY_MODEL}" \
  --gemini_api_key "${GEMINI_API_KEY_ARG}" \
  --additional_context_file "${GOALS_JURY_CONTEXT_FILE}" \
  --voting_mode schulze_pav \
  --approval_scale agree_disagree_neither \
  --approval_batch_size 1 \
  --jury_size 1.0 \
  --group_by category \
  --max_concurrent_calls "${MAX_CONCURRENT_CALLS}"

echo "Phase 1 public goals pipeline completed. Outputs in ${OUTPUT_DIR}."
