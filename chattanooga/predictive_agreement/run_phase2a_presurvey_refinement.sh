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
# End-to-end Chattanooga Phase 2A Pre-Survey Proposal Refinement pipeline:
#   Stage 1/4: Prepare empirical baseline support, demographic feedback dossiers,
#              normalized proposal slate JSON, and target-ablated ZIP-free
#              per-proposal jury CSVs (presurvey_refinement --mode prepare).
#   Stage 2/4: Run agentic proposal refinement with draft-slate verification and
#              optional local corpus grounding
#              (src.proposition_refinement.agentic.refiner).
#   Stage 3/4: Flatten refined variations with baseline rows, run plain-English
#              simplification, and split candidates by proposal
#              (cohort_config + src.proposition_simplification_runner +
#              presurvey_refinement --mode split_candidates_by_proposal).
#   Stage 4/4: Evaluate each proposal's candidates against its target-ablated
#              Phase 2A jury panel with MinMax bridging (src.simulated_jury.main)
#              and combine results with baseline deltas
#              (presurvey_refinement --mode combine_results).
#
# Usage:
#   bash predictive_agreement/run_phase2a_presurvey_refinement.sh \
#     --p2a_presurvey_csv /path/to/presurvey.csv \
#     --slate_json /path/to/presurvey_slate.json \
#     --output_dir /path/to/run_dir \
#     [--corpus_dir /path/to/local_reference_corpus] \
#     [--segment_mode 9seg|7seg]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

P2A_PRESURVEY_CSV=""
OUTPUT_DIR=""
SLATE_JSON=""
CORPUS_DIR=""
ADDITIONAL_CONTEXT_FILE=""
SEGMENT_MODE="9seg"

REFINEMENT_MODEL="gemini-3.8-flash"
SIMPLIFIER_MODEL="gemini-3.5-flash-lite"
JURY_MODEL="gemini-3.5-flash-lite"

MIN_VARIATIONS="3"
MAX_VARIATIONS="10"
MAX_CONCURRENT_SESSIONS="4"
MAX_REFINEMENT_ATTEMPTS="2"
REFINEMENT_TIMEOUT_SECONDS="420"
MAX_FKGL="9.5"
MAX_SENTENCES="6"
MAX_SIMPLIFY_ATTEMPTS="5"
SIMPLIFIER_CONCURRENCY="20"
MAX_CONCURRENT_CALLS="100"
MAX_RATIONALES_PER_STANCE="25"
GEMINI_API_KEY_ARG="${GEMINI_API_KEY:-}"

while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --p2a_presurvey_csv) P2A_PRESURVEY_CSV="$2"; shift ;;
    --output_dir) OUTPUT_DIR="$2"; shift ;;
    --slate_json) SLATE_JSON="$2"; shift ;;
    --corpus_dir) CORPUS_DIR="$2"; shift ;;
    --additional_context_file) ADDITIONAL_CONTEXT_FILE="$2"; shift ;;
    --segment_mode) SEGMENT_MODE="$2"; shift ;;
    --refinement_model) REFINEMENT_MODEL="$2"; shift ;;
    --simplifier_model) SIMPLIFIER_MODEL="$2"; shift ;;
    --jury_model) JURY_MODEL="$2"; shift ;;
    --max_concurrent_calls) MAX_CONCURRENT_CALLS="$2"; shift ;;
    --min_variations) MIN_VARIATIONS="$2"; shift ;;
    --max_variations) MAX_VARIATIONS="$2"; shift ;;
    --max_rationales_per_stance) MAX_RATIONALES_PER_STANCE="$2"; shift ;;
    --gemini_api_key) GEMINI_API_KEY_ARG="$2"; shift ;;
    *) echo "Unknown parameter: $1" >&2; exit 1 ;;
  esac
  shift
done

if [[ -z "${P2A_PRESURVEY_CSV}" || -z "${SLATE_JSON}" || -z "${OUTPUT_DIR}" ]]; then
  echo "Usage: $0 --p2a_presurvey_csv <csv> --slate_json <json> --output_dir <dir>" \
       "[--corpus_dir <dir>] [--segment_mode 9seg|7seg]" >&2
  exit 1
fi

if [[ -z "${GEMINI_API_KEY_ARG}" ]]; then
  echo "Error: Provide --gemini_api_key or set GEMINI_API_KEY." >&2
  exit 1
fi

# Export GEMINI_API_KEY for modules that resolve credentials via model_factory.
export GEMINI_API_KEY="${GEMINI_API_KEY_ARG}"

if [[ "${SEGMENT_MODE}" == "7seg" ]]; then
  SEGMENT_COLS=(
    seg_democrat
    seg_independent
    seg_republican
    seg_white
    seg_non_white
    seg_lower_income
    seg_higher_income
  )
elif [[ "${SEGMENT_MODE}" == "9seg" ]]; then
  SEGMENT_COLS=(
    seg_democrat
    seg_independent
    seg_republican
    seg_car_access
    seg_no_car
    seg_white
    seg_non_white
    seg_lower_income
    seg_higher_income
  )
else
  echo "Error: --segment_mode must be '9seg' or '7seg' (got '${SEGMENT_MODE}')." >&2
  exit 1
fi

if [[ -z "${ADDITIONAL_CONTEXT_FILE}" ]]; then
  ADDITIONAL_CONTEXT_FILE="${SCRIPT_DIR}/prompts/refinement_chattanooga_context.md"
fi

DOSSIERS_DIR="${OUTPUT_DIR}/01_feedback_dossiers"
JURY_INPUTS_DIR="${OUTPUT_DIR}/02_jury_inputs"
REFINEMENT_DIR="${OUTPUT_DIR}/03_agentic_refinement"
SESSIONS_DIR="${REFINEMENT_DIR}/agent_sessions"
SIMPLIFIED_DIR="${OUTPUT_DIR}/04_simplified_proposals"
PER_PROPOSAL_CANDIDATES_DIR="${SIMPLIFIED_DIR}/per_proposal"
SIMJURY_DIR="${OUTPUT_DIR}/05_simulated_jury"
PER_PROPOSAL_JURY_DIR="${SIMJURY_DIR}/per_proposal"

mkdir -p \
  "${DOSSIERS_DIR}" \
  "${JURY_INPUTS_DIR}" \
  "${REFINEMENT_DIR}" \
  "${SESSIONS_DIR}" \
  "${SIMPLIFIED_DIR}" \
  "${PER_PROPOSAL_CANDIDATES_DIR}" \
  "${SIMJURY_DIR}" \
  "${PER_PROPOSAL_JURY_DIR}"

echo "[Stage 1/4] Preparing Phase 2A dossiers, baselines, and target-ablated juries..."
python3 -m predictive_agreement.presurvey_refinement \
  --mode prepare \
  --p2a_presurvey_csv "${P2A_PRESURVEY_CSV}" \
  --slate_json "${SLATE_JSON}" \
  --output_dir "${OUTPUT_DIR}" \
  --segment_mode "${SEGMENT_MODE}" \
  --max_rationales_per_stance "${MAX_RATIONALES_PER_STANCE}"

echo "[Stage 2/4] Running agentic proposal refinement..."
REFINER_OPTIONAL_FLAGS=()
if [[ -n "${CORPUS_DIR}" ]]; then
  REFINER_OPTIONAL_FLAGS+=(--corpus_dir "${CORPUS_DIR}")
fi
python3 -m src.proposition_refinement.agentic.refiner \
  --input_proposals_json "${DOSSIERS_DIR}/presurvey_proposals.json" \
  --feedback_dir "${DOSSIERS_DIR}" \
  --additional_context_file "${ADDITIONAL_CONTEXT_FILE}" \
  --output_dir "${REFINEMENT_DIR}" \
  --save_dir "${SESSIONS_DIR}" \
  --model_name "${REFINEMENT_MODEL}" \
  --gemini_api_key "${GEMINI_API_KEY_ARG}" \
  --min_variations "${MIN_VARIATIONS}" \
  --max_variations "${MAX_VARIATIONS}" \
  --max_concurrent_sessions "${MAX_CONCURRENT_SESSIONS}" \
  --max_attempts "${MAX_REFINEMENT_ATTEMPTS}" \
  --timeout_seconds "${REFINEMENT_TIMEOUT_SECONDS}" \
  --require_verified_drafts \
  --decompose_stacked \
  "${REFINER_OPTIONAL_FLAGS[@]}"

echo "[Stage 3/4] Flattening variations, simplifying, and splitting by proposal..."
python3 -m predictive_agreement.cohort_config \
  --mode flatten_variations \
  --cohort thursday \
  --slate_json "${DOSSIERS_DIR}/presurvey_proposals.json" \
  --arm agentic \
  --input_json "${REFINEMENT_DIR}/refined_variations.json" \
  --output_path "${REFINEMENT_DIR}/refined_candidates.csv"

python3 -m src.proposition_simplification_runner \
  --input_csv "${REFINEMENT_DIR}/refined_candidates.csv" \
  --output_csv "${SIMPLIFIED_DIR}/refined_candidates_simplified.csv" \
  --proposition_column proposition \
  --model_name "${SIMPLIFIER_MODEL}" \
  --gemini_api_key "${GEMINI_API_KEY_ARG}" \
  --max_fkgl "${MAX_FKGL}" \
  --max_sentences "${MAX_SENTENCES}" \
  --max_attempts "${MAX_SIMPLIFY_ATTEMPTS}" \
  --max_concurrent_calls "${SIMPLIFIER_CONCURRENCY}"

python3 -m predictive_agreement.presurvey_refinement \
  --mode split_candidates_by_proposal \
  --input_csv "${SIMPLIFIED_DIR}/refined_candidates_simplified.csv" \
  --output_dir "${PER_PROPOSAL_CANDIDATES_DIR}"

echo "[Stage 4/4] Evaluating per-proposal target-ablated Simulated Juries..."
PROPOSAL_IDS="$(python3 -c 'import json, sys; print("\n".join(item["proposal_id"] for item in json.load(open(sys.argv[1]))["proposals"]))' "${JURY_INPUTS_DIR}/presurvey_manifest.json")"

while IFS= read -r PROPOSAL_ID; do
  [[ -z "${PROPOSAL_ID}" ]] && continue
  CANDIDATES_CSV="${PER_PROPOSAL_CANDIDATES_DIR}/${PROPOSAL_ID}.csv"
  PARTICIPANTS_CSV="${JURY_INPUTS_DIR}/participants_presurvey_${PROPOSAL_ID}.csv"
  if [[ ! -f "${CANDIDATES_CSV}" ]]; then
    echo "  Skipping ${PROPOSAL_ID}: no simplified candidate CSV found."
    continue
  fi
  if [[ ! -f "${PARTICIPANTS_CSV}" ]]; then
    echo "Error: Missing target-ablated jury CSV: ${PARTICIPANTS_CSV}" >&2
    exit 1
  fi
  python3 -m src.simulated_jury.main \
    --participants_csv "${PARTICIPANTS_CSV}" \
    --statements_csv "${CANDIDATES_CSV}" \
    --statement_column post_simplified_statement \
    --group_by proposal_id \
    --output_csv "${PER_PROPOSAL_JURY_DIR}/${PROPOSAL_ID}_jury_results.csv" \
    --model_name "${JURY_MODEL}" \
    --gemini_api_key "${GEMINI_API_KEY_ARG}" \
    --voting_mode approval \
    --approval_scale agree_disagree_neither \
    --approval_batch_size 1 \
    --jury_size 1.0 \
    --segment_columns "${SEGMENT_COLS[@]}" \
    --bridging_metric minmax \
    --max_concurrent_calls "${MAX_CONCURRENT_CALLS}"
done <<< "${PROPOSAL_IDS}"

python3 -m predictive_agreement.presurvey_refinement \
  --mode combine_results \
  --per_proposal_dir "${PER_PROPOSAL_JURY_DIR}" \
  --baseline_csv "${DOSSIERS_DIR}/presurvey_baseline_support.csv" \
  --segment_mode "${SEGMENT_MODE}" \
  --output_csv "${SIMJURY_DIR}/presurvey_bridging_results.csv"

echo "Phase 2A pre-survey refinement pipeline completed. Outputs in ${OUTPUT_DIR}."
