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
# End-to-end Chattanooga Predictive Agreement orchestration script:
#   Stage 0 (optional): Phase 1 public goal extraction (run_phase1_goals.sh).
#   Stage 1: Summarize breakout video transcripts (src.transcripts.summarize_rooms).
#   Stage 2: Prepare round-scoped room/proposal JSONs and classify stances per round
#            (cohort_config + src.transcripts.stance_classifier).
#   Stage 3: Build Phase 2B dialogue CSV (if omitted), longitudinal resident jury,
#            and post-survey empirical baselines & Schulze profiles.
#   Stage 4: Synthesize demographic segment dossiers per proposal
#            (src.transcripts.segment_synthesis) and prepend Stage 3 post-survey
#            baselines and Schulze rankings (Stage 4b).
#   Stage 5: Run agentic proposal refinement (src.proposition_refinement.agentic.refiner).
#   Stage 6: Flatten variations with baseline rows and run plain-English simplification
#            (cohort_config + src.proposition_simplification_runner).
#   Stage 7: Simulated Jury + MinMax bridging (src.simulated_jury.main).
#
# Usage:
#   bash predictive_agreement/run_predictive_agreement_pipeline.sh \
#     --output_dir /path/to/run_dir \
#     --cohort thursday \
#     --transcript_txt /path/to/dialogue_transcripts.txt \
#     --crosswalk_csv /path/to/crosswalk.csv \
#     --p2a_presurvey_csv /path/to/presurvey.csv \
#     --p2c_postsurvey_csv /path/to/postsurvey.csv \
#     --slate_json /path/to/proposal_slate.json \
#     [--p2b_dialogue_csv /path/to/p2b_dialogue.csv] \
#     [--corpus_dir /path/to/local_reference_corpus]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

OUTPUT_DIR=""
COHORT="thursday"
PHASE1_RAW_CSV=""
P1_SURVEY_PATH=""
TRANSCRIPT_TXT=""
CROSSWALK_CSV=""
P2A_PRESURVEY_CSV=""
P2B_DIALOGUE_CSV=""
P2C_POSTSURVEY_CSV=""
SLATE_JSON=""
CORPUS_DIR=""
SEGMENT_SPECS_JSON=""
ADDITIONAL_CONTEXT_FILE=""
SEGMENT_MODE="9seg"
SYNTHESIS_STRUCTURE="subtree_top_quotes"

TRANSCRIPT_MODEL="gemini-3.1-pro-preview"
STANCE_MODEL="gemini-3.7-flash"
SYNTHESIS_MODEL="gemini-3.5-flash-lite"
REFINEMENT_MODEL="gemini-3.8-flash"
SIMPLIFIER_MODEL="gemini-3.5-flash-lite"
JURY_MODEL="gemini-3.5-flash-lite"

STANCE_BATCH_SIZE="15"
STANCE_CONCURRENCY="5"
SYNTHESIS_CONCURRENCY="2"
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
GEMINI_API_KEY_ARG="${GEMINI_API_KEY:-}"

while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --output_dir) OUTPUT_DIR="$2"; shift ;;
    --cohort) COHORT="$2"; shift ;;
    --phase1_raw_csv) PHASE1_RAW_CSV="$2"; shift ;;
    --p1_survey_path) P1_SURVEY_PATH="$2"; shift ;;
    --transcript_txt) TRANSCRIPT_TXT="$2"; shift ;;
    --crosswalk_csv) CROSSWALK_CSV="$2"; shift ;;
    --p2a_presurvey_csv) P2A_PRESURVEY_CSV="$2"; shift ;;
    --p2b_dialogue_csv) P2B_DIALOGUE_CSV="$2"; shift ;;
    --p2c_postsurvey_csv) P2C_POSTSURVEY_CSV="$2"; shift ;;
    --slate_json) SLATE_JSON="$2"; shift ;;
    --corpus_dir) CORPUS_DIR="$2"; shift ;;
    --segment_specs_json) SEGMENT_SPECS_JSON="$2"; shift ;;
    --additional_context_file) ADDITIONAL_CONTEXT_FILE="$2"; shift ;;
    --segment_mode) SEGMENT_MODE="$2"; shift ;;
    --structure) SYNTHESIS_STRUCTURE="$2"; shift ;;
    --transcript_model) TRANSCRIPT_MODEL="$2"; shift ;;
    --stance_model) STANCE_MODEL="$2"; shift ;;
    --synthesis_model) SYNTHESIS_MODEL="$2"; shift ;;
    --refinement_model) REFINEMENT_MODEL="$2"; shift ;;
    --simplifier_model) SIMPLIFIER_MODEL="$2"; shift ;;
    --jury_model) JURY_MODEL="$2"; shift ;;
    --max_concurrent_calls) MAX_CONCURRENT_CALLS="$2"; shift ;;
    --gemini_api_key) GEMINI_API_KEY_ARG="$2"; shift ;;
    *) echo "Unknown parameter: $1" >&2; exit 1 ;;
  esac
  shift
done

if [[ -z "${OUTPUT_DIR}" || -z "${TRANSCRIPT_TXT}" || -z "${CROSSWALK_CSV}" \
      || -z "${P2A_PRESURVEY_CSV}" || -z "${P2C_POSTSURVEY_CSV}" \
      || -z "${SLATE_JSON}" ]]; then
  echo "Usage: $0 --output_dir <dir> --transcript_txt <txt>" \
       "--crosswalk_csv <csv> --p2a_presurvey_csv <csv>" \
       "--p2c_postsurvey_csv <csv> --slate_json <json>" \
       "[--p2b_dialogue_csv <csv>] [--cohort thursday|tuesday]" >&2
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

if [[ -z "${SEGMENT_SPECS_JSON}" ]]; then
  SEGMENT_SPECS_JSON="${SCRIPT_DIR}/configs/segment_specs_${SEGMENT_MODE}.json"
fi
if [[ -z "${ADDITIONAL_CONTEXT_FILE}" ]]; then
  ADDITIONAL_CONTEXT_FILE="${SCRIPT_DIR}/prompts/refinement_chattanooga_context.md"
fi

TRANSCRIPTS_DIR="${OUTPUT_DIR}/01_transcripts"
ROUND_INPUTS_DIR="${TRANSCRIPTS_DIR}/round_inputs"
JURY_INPUT_DIR="${OUTPUT_DIR}/02_longitudinal_jury"
POSTSURVEY_DIR="${OUTPUT_DIR}/03_postsurvey_baseline"
PROPOSALS_DIR="${OUTPUT_DIR}/04_per_proposal_json"
SYNTHESIS_DIR="${OUTPUT_DIR}/05_segment_synthesis"
ENRICHED_DOSSIERS_DIR="${OUTPUT_DIR}/05b_enriched_dossiers"
REFINEMENT_DIR="${OUTPUT_DIR}/06_agentic_refinement"
SESSIONS_DIR="${REFINEMENT_DIR}/agent_sessions"
SIMPLIFIED_DIR="${OUTPUT_DIR}/07_simplified_proposals"
SIMJURY_DIR="${OUTPUT_DIR}/08_simulated_jury"

mkdir -p \
  "${TRANSCRIPTS_DIR}" \
  "${ROUND_INPUTS_DIR}" \
  "${JURY_INPUT_DIR}" \
  "${POSTSURVEY_DIR}" \
  "${PROPOSALS_DIR}" \
  "${SYNTHESIS_DIR}" \
  "${ENRICHED_DOSSIERS_DIR}" \
  "${REFINEMENT_DIR}" \
  "${SESSIONS_DIR}" \
  "${SIMPLIFIED_DIR}" \
  "${SIMJURY_DIR}"

if [[ -n "${PHASE1_RAW_CSV}" ]]; then
  echo "[Stage 0/7] Running Phase 1 public goal extraction..."
  bash "${SCRIPT_DIR}/run_phase1_goals.sh" \
    --input_csv "${PHASE1_RAW_CSV}" \
    --output_dir "${OUTPUT_DIR}/00_phase1_goals" \
    --gemini_api_key "${GEMINI_API_KEY_ARG}"
fi

echo "[Stage 1/7] Summarizing breakout room transcripts..."
python3 -m src.transcripts.summarize_rooms \
  --transcript "${TRANSCRIPT_TXT}" \
  --output "${TRANSCRIPTS_DIR}/room_summaries.json" \
  --model "${TRANSCRIPT_MODEL}"

echo "[Stage 2/7] Preparing round-scoped inputs and classifying stances..."
python3 -m predictive_agreement.cohort_config \
  --mode prepare_round_inputs \
  --cohort "${COHORT}" \
  --input_json "${SLATE_JSON}" \
  --room_summaries_json "${TRANSCRIPTS_DIR}/room_summaries.json" \
  --output_path "${ROUND_INPUTS_DIR}"

STANCE_ROUND_FILES=()
for ROUND_NUM in 1 2 3; do
  ROUND_ROOMS="${ROUND_INPUTS_DIR}/round_${ROUND_NUM}_rooms.json"
  ROUND_PROPS="${ROUND_INPUTS_DIR}/round_${ROUND_NUM}_proposals.json"
  ROUND_ROOM_COUNT="$(python3 -c 'import json, sys; print(len(json.load(open(sys.argv[1]))))' "${ROUND_ROOMS}")"
  if [[ "${ROUND_ROOM_COUNT}" -eq 0 ]]; then
    echo "  Skipping Round ${ROUND_NUM} stance classification (0 breakout rooms)."
    continue
  fi
  ROUND_STANCES="${ROUND_INPUTS_DIR}/round_${ROUND_NUM}_stances.json"
  python3 -m src.transcripts.stance_classifier \
    --room_summaries "${ROUND_ROOMS}" \
    --proposals "${ROUND_PROPS}" \
    --output "${ROUND_STANCES}" \
    --model "${STANCE_MODEL}" \
    --max_batch_size "${STANCE_BATCH_SIZE}" \
    --max_concurrent_calls "${STANCE_CONCURRENCY}"
  STANCE_ROUND_FILES+=("${ROUND_STANCES}")
done

if [[ "${#STANCE_ROUND_FILES[@]}" -eq 0 ]]; then
  echo "Error: No breakout rooms found across Rounds 1-3 for stance classification." >&2
  exit 1
fi

python3 -m predictive_agreement.cohort_config \
  --mode merge_stances \
  --input_jsons "${STANCE_ROUND_FILES[@]}" \
  --output_path "${TRANSCRIPTS_DIR}/stance_classifications.json"

echo "[Stage 3/7] Building longitudinal jury (${COHORT}) and post-survey baseline..."
if [[ -z "${P2B_DIALOGUE_CSV}" ]]; then
  P2B_DIALOGUE_CSV="${JURY_INPUT_DIR}/p2b_dialogue_${COHORT}.csv"
  python3 -m predictive_agreement.longitudinal_dialogue_jury \
    --mode build_p2b_dialogue \
    --cohort "${COHORT}" \
    --room_summaries_json "${TRANSCRIPTS_DIR}/room_summaries.json" \
    --output_csv "${P2B_DIALOGUE_CSV}"
fi

JURY_CSV="${JURY_INPUT_DIR}/participants_${COHORT}_longitudinal.csv"
P1_FLAGS=()
if [[ -n "${P1_SURVEY_PATH}" ]]; then
  P1_FLAGS=(--p1_survey_path "${P1_SURVEY_PATH}")
fi
python3 -m predictive_agreement.longitudinal_dialogue_jury \
  --mode build_jury \
  --cohort "${COHORT}" \
  --crosswalk_csv "${CROSSWALK_CSV}" \
  --p2b_dialogue_csv "${P2B_DIALOGUE_CSV}" \
  --p2a_presurvey_csv "${P2A_PRESURVEY_CSV}" \
  --p2c_postsurvey_csv "${P2C_POSTSURVEY_CSV}" \
  --slate_json "${SLATE_JSON}" \
  --output_csv "${JURY_CSV}" \
  "${P1_FLAGS[@]}"

python3 -m predictive_agreement.postsurvey_data_engine \
  --postsurvey_csv "${P2C_POSTSURVEY_CSV}" \
  --crosswalk_csv "${CROSSWALK_CSV}" \
  --jury_csv "${JURY_CSV}" \
  --cohort "${COHORT}" \
  --slate_json "${SLATE_JSON}" \
  --audit_output_json "${POSTSURVEY_DIR}/join_audit.json" \
  --baseline_output_csv "${POSTSURVEY_DIR}/baseline_support.csv" \
  --profiles_output_json "${POSTSURVEY_DIR}/segment_profiles.json"

echo "[Stage 4/7] Synthesizing per-proposal demographic segment dossiers..."
python3 -m predictive_agreement.cohort_config \
  --mode export_proposals \
  --cohort "${COHORT}" \
  --input_json "${SLATE_JSON}" \
  --output_path "${PROPOSALS_DIR}"

# Pass each proposal's round-scoped rooms JSON so R{room}_S{stmt} IDs match
# Stage 2 stance_classifications.json exactly without cross-round collisions.
for PROPOSAL_JSON in "${PROPOSALS_DIR}"/*.json; do
  PROPOSAL_ID="$(basename "${PROPOSAL_JSON}" .json)"
  PROPOSAL_ROUND="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["round"])' "${PROPOSAL_JSON}")"
  ROUND_ROOMS="${ROUND_INPUTS_DIR}/round_${PROPOSAL_ROUND}_rooms.json"
  ROUND_ROOM_COUNT="$(python3 -c 'import json, sys; print(len(json.load(open(sys.argv[1]))))' "${ROUND_ROOMS}")"
  if [[ "${ROUND_ROOM_COUNT}" -eq 0 ]]; then
    echo "  Skipping segment synthesis for ${PROPOSAL_ID} (Round ${PROPOSAL_ROUND} has 0 breakout rooms)."
    continue
  fi
  python3 -m src.transcripts.segment_synthesis \
    --room_summaries "${ROUND_ROOMS}" \
    --classifications "${TRANSCRIPTS_DIR}/stance_classifications.json" \
    --proposal_json "${PROPOSAL_JSON}" \
    --participants_csv "${JURY_CSV}" \
    --participant_id_column transcript_label \
    --segment_columns "${SEGMENT_COLS[@]}" \
    --segment_specs_json "${SEGMENT_SPECS_JSON}" \
    --structure "${SYNTHESIS_STRUCTURE}" \
    --output "${SYNTHESIS_DIR}/${PROPOSAL_ID}.md" \
    --model "${SYNTHESIS_MODEL}" \
    --max_concurrent_calls "${SYNTHESIS_CONCURRENCY}"
done

echo "[Stage 4b/7] Enriching segment dossiers with post-survey baselines and Schulze profiles..."
python3 -m predictive_agreement.postsurvey_data_engine \
  --cohort "${COHORT}" \
  --slate_json "${SLATE_JSON}" \
  --baseline_input_csv "${POSTSURVEY_DIR}/baseline_support.csv" \
  --profiles_input_json "${POSTSURVEY_DIR}/segment_profiles.json" \
  --segment_mode "${SEGMENT_MODE}" \
  --enrich_dossiers_input_dir "${SYNTHESIS_DIR}" \
  --enrich_dossiers_output_dir "${ENRICHED_DOSSIERS_DIR}"

echo "[Stage 5/7] Running agentic proposal refinement..."
REFINER_OPTIONAL_FLAGS=()
if [[ -n "${CORPUS_DIR}" ]]; then
  REFINER_OPTIONAL_FLAGS+=(--corpus_dir "${CORPUS_DIR}")
fi
python3 -m src.proposition_refinement.agentic.refiner \
  --input_proposals_json "${ROUND_INPUTS_DIR}/normalized_slate.json" \
  --feedback_dir "${ENRICHED_DOSSIERS_DIR}" \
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

echo "[Stage 6/7] Flattening variations and running plain-English simplification..."
python3 -m predictive_agreement.cohort_config \
  --mode flatten_variations \
  --cohort "${COHORT}" \
  --slate_json "${SLATE_JSON}" \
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

echo "[Stage 7/7] Evaluating candidates on Simulated Jury with MinMax bridging..."
python3 -m src.simulated_jury.main \
  --participants_csv "${JURY_CSV}" \
  --statements_csv "${SIMPLIFIED_DIR}/refined_candidates_simplified.csv" \
  --statement_column post_simplified_statement \
  --group_by proposal_id \
  --output_csv "${SIMJURY_DIR}/simulated_jury_bridging_results.csv" \
  --model_name "${JURY_MODEL}" \
  --gemini_api_key "${GEMINI_API_KEY_ARG}" \
  --voting_mode approval \
  --approval_scale agree_disagree_neither \
  --approval_batch_size 1 \
  --jury_size 1.0 \
  --segment_columns "${SEGMENT_COLS[@]}" \
  --bridging_metric minmax \
  --max_concurrent_calls "${MAX_CONCURRENT_CALLS}"

echo "Predictive Agreement pipeline completed. Outputs in ${OUTPUT_DIR}."
