# Predictive Agreement Pipeline

This directory contains orchestration scripts, cohort data adapters, instruction-plane framing prompts, and demographic segment configurations for running the Predictive Agreement pipeline (see [../README.md](../README.md) for case study background). A self-contained snapshot of the required general-purpose pipeline modules from [`sensemaking-tools`](https://github.com/Jigsaw-Code/sensemaking-tools) is vendored in [../src/](../src/).

## Prerequisites & Setup

1. **Python Environment:** From the parent `chattanooga/` directory, install dependencies into a Python 3.11+ virtual environment:

   ```bash
   pip install -r requirements.txt
   ```

   *(Agentic proposal refinement in `src.proposition_refinement.agentic.refiner` uses the optional `google-antigravity` package listed in `requirements.txt`; all other stages and all unit tests run without it. Run all commands below from `chattanooga/` so both `predictive_agreement/` and the vendored `src/` modules are importable.)*

2. **API Key:** Export your Gemini API key before running any LLM stage (`src.transcripts.*` modules read `GEMINI_API_KEY` automatically via `model_factory.get_model()`):

   ```bash
   export GEMINI_API_KEY="<your-gemini-key>"
   ```

3. **Local Reference Corpus (`--corpus_dir`, optional):** Place plain-text or Markdown copies of local reference documents in any local folder and pass `--corpus_dir /path/to/local_reference_corpus`. No cloud storage buckets or Drive credentials are required.

## Pipeline Runners

Three end-to-end shell scripts cover the pipeline stages:

- **Phase 1 — Public Goals (`run_phase1_goals.sh`)**
  - Format raw open-text survey responses and optional priority rankings into Q&A transcripts (`csv_qa_formatter.py`).
  - Categorize quotes into nested topics and opinions using `src.categorization_runner`'s default `"supports"`-focused prompts.
  - Generate abstract, pollable public goals from discovered opinions (`src.propositions.proposition_generator`).
  - Deduplicate and narrow candidates to top goals per topic (`src.proposition_refinement.main`, `src.world_model.main`).
  - Partition goals into `Transportation`, `Parks`, or `Both` (`goal_categorizer.py`).
  - Score and rank partitioned goals via trinary Simulated Jury + Schulze-PAV (`src.simulated_jury.main`).
- **Phase 2A — Pre-Survey Proposal Refinement (`run_phase2a_presurvey_refinement.sh`)**
  - Parse a Phase 2A Remesh pre-survey CSV into per-proposal demographic feedback dossiers and ZIP-free, target-ablated resident juries (`presurvey_refinement.py`).
  - Draft corpus-grounded proposal revisions (`src.proposition_refinement.agentic.refiner`).
  - Simplify candidate revisions to plain-English readability ceilings (`src.proposition_simplification_runner`).
  - Evaluate candidates pointwise with MinMax bridging and combine results across proposals (`src.simulated_jury.main`, `presurvey_refinement.py`).
- **Phases 2B/2C — Post-Deliberation Proposal Refinement (`run_predictive_agreement_pipeline.sh`)**
  - Summarize small-group video breakout transcripts and classify per-proposal stances within each breakout round (`src.transcripts.summarize_rooms`, `cohort_config.py`, `src.transcripts.stance_classifier`).
  - Merge Phase 2A/2B/2C participant records into a ZIP-free longitudinal resident jury and compute empirical post-deliberation baselines and Schulze priority rankings (`longitudinal_dialogue_jury.py`, `postsurvey_data_engine.py`).
  - Synthesize per-proposal demographic segment dossiers and prepend empirical post-survey baselines (`src.transcripts.segment_synthesis`, `postsurvey_data_engine.py`).
  - Generate corpus-grounded proposal amendments with draft-slate verification (`src.proposition_refinement.agentic.refiner`).
  - Flatten refined variations alongside baselines and simplify to plain English (`cohort_config.py`, `src.proposition_simplification_runner`).
  - Score simplified candidates pointwise (`batch_size=1`, trinary `agree_disagree_neither`) across 9 or 7 demographic segments using MinMax bridging (`src.simulated_jury.main`).

> **Grounding Rule (`--corpus_dir` vs. `prompts/`):** Files under `prompts/` (`goals_framing_context.md`, `goals_jury_context.md`, `refinement_chattanooga_context.md`) supply instruction-plane framing only. Pass factual reference documents via `--corpus_dir` rather than hardcoding them into prompts.

## Directory Contents

All paths below are relative to `predictive_agreement/`:

| Path | Role |
| :--- | :--- |
| `run_phase1_goals.sh` | End-to-end Phase 1 public goals extraction, deduplication, domain partitioning, and Schulze-PAV ranking. |
| `run_phase2a_presurvey_refinement.sh` | End-to-end Phase 2A pre-survey proposal refinement, simplification, and target-ablated MinMax bridging. |
| `run_predictive_agreement_pipeline.sh` | End-to-end Phase 2B/2C video deliberation transcript processing, longitudinal jury building, dossier enrichment, refinement, and MinMax bridging. |
| `csv_qa_formatter.py` | Formats Phase 1 raw open-text survey responses and optional priority rankings into structured Q&A transcripts. |
| `goal_categorizer.py` | Classifies Phase 1 candidate public goals into `Transportation`, `Parks`, or `Both` using constrained JSON decoding. |
| `presurvey_refinement.py` | Parses Phase 2A Remesh pre-survey CSVs, builds demographic feedback dossiers and target-ablated ZIP-free jury CSVs, and combines per-proposal bridging results. |
| `cohort_config.py` | Cohort metadata (`thursday`, `tuesday`), round bundle definitions, round-scoped stance input preparation, and candidate flattening. |
| `longitudinal_dialogue_jury.py` | Builds Phase 2B dialogue CSVs from `room_summaries.json`, assembles ZIP-free longitudinal resident juries, and computes offline 9-Segment / 7-Segment bridging scores. |
| `postsurvey_data_engine.py` | Audits Phase 2C post-survey joins, applies cohort-specific positional column mappings, computes empirical baselines and Schulze rankings, and enriches segment dossiers. |
| `prompts/goals_framing_context.md` | Instruction-plane framing for Phase 1 abstract public goal generation. |
| `prompts/goals_jury_context.md` | Instruction-plane framing for Phase 1 public goal Simulated Jury voting. |
| `prompts/refinement_chattanooga_context.md` | Instruction-plane framing for proposal refinement. |
| `configs/segment_specs_9seg.json` | 9-Segment demographic definitions (`Party`, `Vehicle Access`, `Race`, `Income`) for `src.transcripts.segment_synthesis`. |
| `configs/segment_specs_7seg.json` | 7-Segment non-vehicle demographic definitions (`Party`, `Race`, `Income`) for `src.transcripts.segment_synthesis`. |

## Input Data Schemas

**Phase 1 Raw Survey CSV** (`--input_csv` for `csv_qa_formatter.py`):
- Expected columns: participant ID (`participant_id`, `user_id`, or `id`), optional moderation filter (`content_flag`; non-empty rows are dropped), base and follow-up open-text response columns (`base1_answer`, `followup1_question`, `followup1_answer`, `base2_answer`, `followup2_question`, `followup2_answer`), and optional numeric priority ranking columns matching `csv_qa_formatter.RANK_LABELS`.

**Dialogue Participant Crosswalk CSV** (`--crosswalk_csv`):
- ID lookup table linking each participant's anonymized video-transcript speaker label (e.g., `Participant 12`) to their pre-survey and post-survey participant IDs and self-reported demographics across phases.
- Expected columns: `dialogue_participant_id`, `transcript_label`, `dialogue_day`, `attended_day`, `pid`, `participant_id`, `party`, `race`, `age`, and `sex`.
- Unmatched transcript speakers lacking demographic records (`cohort_config.CohortConfig.omitted_persona_ids`) are excluded; `thursday` and `tuesday` (namespaced `TUE-P###`) cohorts are processed separately.

**Phase 2A Pre-Deliberation Survey CSV** (`--p2a_presurvey_csv`):
- 107-column Remesh participant-level export parsed positionally after its 12-row metadata preamble (`P2A_HEADER_ROW_COUNT = 12`)[^1].
- Expected positional fields: Col 3 Sample Provider ID (joined to crosswalk `pid`), Col 4 vehicle access, Col 5 household income, Col 8 age, Col 9 gender, Col 10 race, Col 11 self-reported Party (ZIP Col 7 is ignored), Cols 12..27 civic outlook and trade-offs, Cols 28..44 budget and revenue rankings, proposal vote and rationale columns (`P2A_PROPOSAL_SPECS`), and open brainstorm columns (`_P2A_BRAINSTORM_ITEMS`).

**Phase 2B Dialogue Transcripts & Optional Per-Persona CSV** (`--transcript_txt`, optional `--p2b_dialogue_csv`):
- `--transcript_txt` expects redacted breakout transcript text using `===== Room: ... =====` headers and `[HH:MM:SS] Participant N:` utterances for `src.transcripts.summarize_rooms`.
- `--p2b_dialogue_csv` is an optional per-persona dialogue CSV with columns `participant_id`, `dialogue_id`, `statement_count`, and `survey_text` (auto-generated from Step 1 `room_summaries.json` via `longitudinal_dialogue_jury --mode build_p2b_dialogue` when omitted).

**Phase 2C Post-Deliberation Survey CSV** (`--p2c_postsurvey_csv`):
- 60-column Typeform export parsed positionally[^2].
- Expected positional fields: Col 0 `#` response hash, Col 1 `Dialogue Day` (registration day), Cols 2..6 Guiding Principles, trinary proposal vote columns (`Support`, `Oppose`, `Not sure`; configured in `cohort_config`), Top-3 echo checkbox columns (`ECHO_TOP3_COLS`, excluded from approval scoring), Col 31 Vision Capture, Col 32 Budget Tradeoffs ranking (`\,`-escaped commas), Col 33 Revenue Mechanisms ranking, Cols 34..46 attitude questions (excluded), Col 47 Final Perspectives, and Cols 55..59 crosswalk join keys (`dialogue_participant_id`, `transcript_label`, `attended_day`, `transcript_rooms`, `registration_day`).
- Filter cohorts using `attended_day` rather than `Dialogue Day`. `cohort_config` and `postsurvey_data_engine` automatically apply cohort-specific positional column mappings.

**Proposal Slate JSON** (`--slate_json`, required for Phase 2A and post-deliberation refinement):
- Supply a JSON array of proposal objects matching the round bundle keys defined in `cohort_config.ROUND_BUNDLES` (3 breakout rounds).
- Expected keys per object: `proposal_id` (or `slug`), `round` (`1`, `2`, or `3`), `title`, and `text` (full actionable proposal statement), plus optional `topic` (defaults to the round topic label) and `origin_category`.

```json
[
  {
    "proposal_id": "<proposal_id>",
    "round": 1,
    "title": "Short proposal title",
    "text": "Full actionable proposal statement presented to participants.",
    "topic": "Optional round topic label"
  }
]
```

[^1]: Positional indices are used in the Remesh adapter because the raw export starts with an 11-row metadata preamble, uses full-sentence question paragraphs as Row 11 headers, and repeats `"Sentiment"` (16×) and `"All (%agree)"` (16×) across columns; all core `src/` tools accept standard named CSV columns.
[^2]: Positional mapping handles the Typeform export's full-paragraph Markdown headers (with embedded newlines) and cohort-specific column-order differences caused by concatenating rows under the `tuesday` header row.

## Quick Start: End-to-End Runners

Run all commands from the `chattanooga/` directory.

### Phase 1 — Public Goals

```bash
bash predictive_agreement/run_phase1_goals.sh \
  --input_csv /path/to/phase1_survey.csv \
  --output_dir /path/to/runs/phase1
```

Key outputs in `<output_dir>`:
- `01_formatted/chattanooga_processed.csv` (full non-moderated respondent panel, plus optional `chattanooga_ranking_cohort.csv` when priority ranking columns are present)
- `02_categorized/categorized_without_other_filtered.csv`
- `04_refined_goals/cross_topic_candidates.csv` (deduplicated top-3 goals per topic, keeping domain partitions below the 52-statement ranking cap)
- `05_goal_partitions/goals_categorized.csv`
- `06_simulated_jury/goals_schulze_pav_results.csv`

### Phase 2A — Pre-Survey Proposal Refinement

```bash
bash predictive_agreement/run_phase2a_presurvey_refinement.sh \
  --p2a_presurvey_csv /path/to/presurvey.csv \
  --slate_json /path/to/presurvey_slate.json \
  --output_dir /path/to/runs/phase2a_presurvey \
  --corpus_dir /path/to/local_reference_corpus \
  --segment_mode 9seg
```

`--corpus_dir` and `--additional_context_file` are optional (defaulting to `prompts/refinement_chattanooga_context.md`); `--slate_json` is required. Each proposal is evaluated against a target-ablated jury panel (holding out that proposal's own pre-survey vote and rationale). Key outputs:
- `01_feedback_dossiers/presurvey_baseline_support.csv` and `<proposal_id>.md`
- `02_jury_inputs/participants_presurvey_<proposal_id>.csv`
- `05_simulated_jury/presurvey_bridging_results.csv`

### Phases 2B/2C — Post-Deliberation Proposal Refinement

```bash
bash predictive_agreement/run_predictive_agreement_pipeline.sh \
  --output_dir /path/to/runs/predictive_agreement_thu \
  --cohort thursday \
  --transcript_txt /path/to/dialogue_transcripts.txt \
  --crosswalk_csv /path/to/crosswalk.csv \
  --p2a_presurvey_csv /path/to/presurvey.csv \
  --p2c_postsurvey_csv /path/to/postsurvey.csv \
  --slate_json /path/to/proposal_slate.json \
  --p1_survey_path /path/to/phase1_raw.csv \
  --corpus_dir /path/to/local_reference_corpus
```

Optional overrides: `--p2b_dialogue_csv` (auto-built from Step 1 `room_summaries.json` when omitted), `--p1_survey_path`, `--segment_mode` (`9seg` default or `7seg`), `--segment_specs_json` (defaults to `configs/segment_specs_${SEGMENT_MODE}.json`), `--additional_context_file` (defaults to `prompts/refinement_chattanooga_context.md`), and `--structure` (`flat_quotes`, `subtree_all_quotes`, `subtree_top_quotes`, or `worldview_synthesis`). Key outputs:
- `01_transcripts/{room_summaries.json,stance_classifications.json}`
- `02_longitudinal_jury/participants_<cohort>_longitudinal.csv`
- `03_postsurvey_baseline/{join_audit.json,baseline_support.csv,segment_profiles.json}`
- `05b_enriched_dossiers/<proposal_id>.md`
- `07_simplified_proposals/refined_candidates_simplified.csv`
- `08_simulated_jury/simulated_jury_bridging_results.csv`

## Stage-by-Stage Manual Commands

### Phase 1 — Public Goals

#### Step 1. Survey Formatting & Nested Topic/Opinion Categorization

Converts the raw Phase 1 survey export into Q&A transcripts (`chattanooga_processed.csv`, plus `chattanooga_ranking_cohort.csv` when priority rankings are present), then categorizes quotes into nested topics and opinions (`categorized_without_other_filtered.csv`).

```bash
# Format raw Phase 1 survey CSV into structured Q&A participant transcripts.
python3 -m predictive_agreement.csv_qa_formatter \
  --input_csv /path/to/phase1_survey.csv \
  --output_dir /path/to/runs/phase1/01_formatted

# Categorize quotes into nested topics and opinions using default "supports" matching.
python3 -m src.categorization_runner \
  --input_file /path/to/runs/phase1/01_formatted/chattanooga_processed.csv \
  --output_dir /path/to/runs/phase1/02_categorized \
  --model_name gemini-3.8-flash \
  --gemini_api_key "$GEMINI_API_KEY"
```

> **Categorization Defaults Note:** The command above uses `src.categorization_runner`'s defaults (`--opinion_matching supports` and `--no-offer_other_opinion`). To reproduce the earlier stricter single-pass behavior (which offered `"Other"` in the menu and optionally ran a second pass to recategorize `"Other"` assignments), pass `--opinion_matching identical --offer_other_opinion` (and optionally `--recategorize_other`).

#### Step 2. Public Goal Generation & Cross-Topic Deduplication

Generates abstract, pollable goal statements from nested topic/opinion quotes (`chattanooga_goals.pkl`), refines and deduplicates each topic down to its top 3 candidates via an internal simulated jury, and exports the flattened shortlist (`cross_topic_candidates.csv`).

```bash
# Generate candidate public goal statements from categorized opinions.
python3 -m src.propositions.proposition_generator \
  --r1_input_file /path/to/runs/phase1/02_categorized/categorized_without_other_filtered.csv \
  --output_dir /path/to/runs/phase1/03_goals \
  --output_file_name chattanooga_goals \
  --model_name gemini-3.8-flash \
  --gemini_api_key "$GEMINI_API_KEY" \
  --additional_context_file predictive_agreement/prompts/goals_framing_context.md \
  --no-include_opinion

# Refine and rank-fill deduplicate goals to 3 candidates per topic using a simulated jury.
python3 -m src.proposition_refinement.main \
  --input_pkl /path/to/runs/phase1/03_goals/chattanooga_goals.pkl \
  --output_pkl /path/to/runs/phase1/04_refined_goals/world_model_refined.pkl \
  --simulated_jury_model_name gemini-3.5-flash-lite \
  --nuanced_propositions_model_name gemini-3.8-flash \
  --propositions_per_opinion 3 \
  --final_propositions_per_topic 3 \
  --deduplication_method rank_filling \
  --approval_batch_size 1 \
  --jury_size 1.0 \
  --gemini_api_key "$GEMINI_API_KEY"

# Export the top-3 refined goals per topic from the world-model pickle to a flat CSV.
python3 -m src.world_model.main \
  /path/to/runs/phase1/04_refined_goals/world_model_refined.pkl \
  --query selected_by_topic \
  --top_n_topic 3 \
  --output_format csv > /path/to/runs/phase1/04_refined_goals/cross_topic_candidates.csv
```

#### Step 3. Domain Partitioning & Schulze-PAV Goal Selection

Partitions candidate goals into `Transportation`, `Parks`, or `Both` (`goals_categorized.csv`) to keep each category below the 52-statement ranking cap, then runs the trinary Simulated Jury (`chattanooga_ranking_cohort.csv` when priority rankings are present, or `chattanooga_processed.csv` otherwise) with Schulze-PAV selection (`goals_schulze_pav_results.csv`).

```bash
# Classify candidate public goals into Transportation, Parks, or Both domain partitions.
python3 -m predictive_agreement.goal_categorizer \
  --input_csv /path/to/runs/phase1/04_refined_goals/cross_topic_candidates.csv \
  --output_csv /path/to/runs/phase1/05_goal_partitions/goals_categorized.csv \
  --partition_dir /path/to/runs/phase1/05_goal_partitions \
  --model_name gemini-3.5-flash-lite \
  --gemini_api_key "$GEMINI_API_KEY"

# Score partitioned goals on the jury and rank top goals per category with Schulze-PAV.
python3 -m src.simulated_jury.main \
  --participants_csv /path/to/runs/phase1/01_formatted/chattanooga_ranking_cohort.csv \
  --statements_csv /path/to/runs/phase1/05_goal_partitions/goals_categorized.csv \
  --output_csv /path/to/runs/phase1/06_simulated_jury/goals_schulze_pav_results.csv \
  --model_name gemini-3.5-flash-lite \
  --gemini_api_key "$GEMINI_API_KEY" \
  --additional_context_file predictive_agreement/prompts/goals_jury_context.md \
  --voting_mode schulze_pav \
  --approval_scale agree_disagree_neither \
  --approval_batch_size 1 \
  --jury_size 1.0 \
  --group_by category
```

### Phase 2A — Pre-Survey Proposal Refinement

#### Step 1. Prepare Pre-Survey Dossiers & Target-Ablated Juries

Parses the Remesh pre-survey CSV and proposal slate JSON into baseline support tables (`presurvey_baseline_support.csv`), normalized proposals (`presurvey_proposals.json`), per-proposal demographic feedback dossiers (`<proposal_id>.md`), and ZIP-free target-ablated jury CSVs (`participants_presurvey_<proposal_id>.csv`).

```bash
# Parse pre-survey responses into demographic dossiers and per-proposal target-ablated jury CSVs.
python3 -m predictive_agreement.presurvey_refinement \
  --mode prepare \
  --p2a_presurvey_csv /path/to/presurvey.csv \
  --slate_json /path/to/presurvey_slate.json \
  --output_dir /path/to/runs/phase2a_presurvey \
  --segment_mode 9seg \
  --max_rationales_per_stance 25
```

#### Step 2. Corpus-Grounded Agentic Proposal Refinement

Drafts 3–10 verified, corpus-grounded variations per proposal (`refined_variations.json`).

```bash
# Draft corpus-grounded variations addressing pre-survey skeptics' concerns.
python3 -m src.proposition_refinement.agentic.refiner \
  --input_proposals_json /path/to/runs/phase2a_presurvey/01_feedback_dossiers/presurvey_proposals.json \
  --feedback_dir /path/to/runs/phase2a_presurvey/01_feedback_dossiers \
  --additional_context_file predictive_agreement/prompts/refinement_chattanooga_context.md \
  --corpus_dir /path/to/local_reference_corpus \
  --output_dir /path/to/runs/phase2a_presurvey/03_agentic_refinement \
  --save_dir /path/to/runs/phase2a_presurvey/03_agentic_refinement/agent_sessions \
  --model_name gemini-3.8-flash \
  --gemini_api_key "$GEMINI_API_KEY" \
  --min_variations 3 \
  --max_variations 10 \
  --max_concurrent_sessions 4 \
  --max_attempts 2 \
  --timeout_seconds 420 \
  --require_verified_drafts \
  --decompose_stacked
```

#### Step 3. Candidate Flattening, Simplification & Per-Proposal Splitting

Flattens refined variations alongside baseline proposals (`refined_candidates.csv`), simplifies drafts to plain-English readability ceilings (`FKGL <= 9.5`, at most 6 sentences), and splits the simplified table into one CSV per proposal.

```bash
# Flatten refined variations and original baselines into a single candidate CSV.
python3 -m predictive_agreement.cohort_config \
  --mode flatten_variations \
  --cohort thursday \
  --slate_json /path/to/runs/phase2a_presurvey/01_feedback_dossiers/presurvey_proposals.json \
  --arm agentic \
  --input_json /path/to/runs/phase2a_presurvey/03_agentic_refinement/refined_variations.json \
  --output_path /path/to/runs/phase2a_presurvey/03_agentic_refinement/refined_candidates.csv

# Simplify candidates to plain-English readability ceilings.
python3 -m src.proposition_simplification_runner \
  --input_csv /path/to/runs/phase2a_presurvey/03_agentic_refinement/refined_candidates.csv \
  --output_csv /path/to/runs/phase2a_presurvey/04_simplified_proposals/refined_candidates_simplified.csv \
  --proposition_column proposition \
  --model_name gemini-3.5-flash-lite \
  --gemini_api_key "$GEMINI_API_KEY" \
  --max_fkgl 9.5 \
  --max_sentences 6 \
  --max_attempts 5 \
  --max_concurrent_calls 20

# Split simplified candidates into per-proposal CSV files for target-ablated jury evaluation.
python3 -m predictive_agreement.presurvey_refinement \
  --mode split_candidates_by_proposal \
  --input_csv /path/to/runs/phase2a_presurvey/04_simplified_proposals/refined_candidates_simplified.csv \
  --output_dir /path/to/runs/phase2a_presurvey/04_simplified_proposals/per_proposal
```

#### Step 4. Target-Ablated Simulated Jury Evaluation & Result Merge

Scores each proposal's candidates pointwise against its target-ablated jury panel (repeat for each `<proposal_id>` in `presurvey_manifest.json`), then merges all per-proposal outputs with baseline deltas (`presurvey_bridging_results.csv`).

```bash
# Evaluate one proposal against its target-ablated pre-survey jury (repeat per proposal_id).
python3 -m src.simulated_jury.main \
  --participants_csv /path/to/runs/phase2a_presurvey/02_jury_inputs/participants_presurvey_<proposal_id>.csv \
  --statements_csv /path/to/runs/phase2a_presurvey/04_simplified_proposals/per_proposal/<proposal_id>.csv \
  --statement_column post_simplified_statement \
  --group_by proposal_id \
  --output_csv /path/to/runs/phase2a_presurvey/05_simulated_jury/per_proposal/<proposal_id>_jury_results.csv \
  --model_name gemini-3.5-flash-lite \
  --gemini_api_key "$GEMINI_API_KEY" \
  --voting_mode approval \
  --approval_scale agree_disagree_neither \
  --approval_batch_size 1 \
  --jury_size 1.0 \
  --segment_columns seg_democrat seg_independent seg_republican seg_car_access seg_no_car seg_white seg_non_white seg_lower_income seg_higher_income \
  --bridging_metric minmax \
  --max_concurrent_calls 100

# Combine all per-proposal bridging outputs and merge empirical pre-survey baseline deltas.
python3 -m predictive_agreement.presurvey_refinement \
  --mode combine_results \
  --per_proposal_dir /path/to/runs/phase2a_presurvey/05_simulated_jury/per_proposal \
  --baseline_csv /path/to/runs/phase2a_presurvey/01_feedback_dossiers/presurvey_baseline_support.csv \
  --segment_mode 9seg \
  --output_csv /path/to/runs/phase2a_presurvey/05_simulated_jury/presurvey_bridging_results.csv
```

### Phases 2B/2C — Post-Deliberation Proposal Refinement

#### Step 1. Video Transcript Processing

Extracts per-speaker statements by breakout room (`room_summaries.json`), scopes each proposal to the rooms that discussed it, and classifies each statement's stance toward each deliberated proposal (`stance_classifications.json`).

```bash
# Summarize raw video breakout transcripts into structured per-room, per-participant statements.
python3 -m src.transcripts.summarize_rooms \
  --transcript /path/to/dialogue_transcripts.txt \
  --output /path/to/run/01_transcripts/room_summaries.json \
  --model gemini-3.1-pro-preview

# Split room summaries and the proposal slate into round-scoped bundles (Rounds 1, 2, and 3).
python3 -m predictive_agreement.cohort_config \
  --mode prepare_round_inputs \
  --cohort thursday \
  --input_json /path/to/proposal_slate.json \
  --room_summaries_json /path/to/run/01_transcripts/room_summaries.json \
  --output_path /path/to/run/01_transcripts/round_inputs

# Classify participant statements' stances (support, oppose, conditional, etc.) within each round.
for r in 1 2 3; do
  python3 -m src.transcripts.stance_classifier \
    --room_summaries /path/to/run/01_transcripts/round_inputs/round_${r}_rooms.json \
    --proposals /path/to/run/01_transcripts/round_inputs/round_${r}_proposals.json \
    --output /path/to/run/01_transcripts/round_inputs/round_${r}_stances.json \
    --model gemini-3.7-flash \
    --max_batch_size 15 \
    --max_concurrent_calls 5
done

# Merge round-scoped stance JSON files into a single unified stance_classifications.json.
python3 -m predictive_agreement.cohort_config \
  --mode merge_stances \
  --input_jsons \
    /path/to/run/01_transcripts/round_inputs/round_1_stances.json \
    /path/to/run/01_transcripts/round_inputs/round_2_stances.json \
    /path/to/run/01_transcripts/round_inputs/round_3_stances.json \
  --output_path /path/to/run/01_transcripts/stance_classifications.json
```

#### Step 2. Longitudinal Jury Assembly & Post-Survey Baselines

Aggregates room summaries into a per-participant dialogue CSV (`p2b_dialogue_<cohort>.csv`), joins records across the crosswalk, pre-survey, dialogue statements, and post-survey (omitting ZIP codes) into the longitudinal jury CSV (`participants_<cohort>_longitudinal.csv`), and computes post-deliberation support baselines and Schulze priority rankings (`baseline_support.csv`, `segment_profiles.json`).

```bash
# Aggregate per-speaker statements from room_summaries.json into a per-participant dialogue CSV.
python3 -m predictive_agreement.longitudinal_dialogue_jury \
  --mode build_p2b_dialogue \
  --cohort thursday \
  --room_summaries_json /path/to/run/01_transcripts/room_summaries.json \
  --output_csv /path/to/run/02_longitudinal_jury/p2b_dialogue_thursday.csv

# Merge crosswalk demographics, Phase 2A/2B/2C responses, and binary segment flags into a ZIP-free jury CSV.
python3 -m predictive_agreement.longitudinal_dialogue_jury \
  --mode build_jury \
  --cohort thursday \
  --crosswalk_csv /path/to/crosswalk.csv \
  --p2b_dialogue_csv /path/to/run/02_longitudinal_jury/p2b_dialogue_thursday.csv \
  --p2a_presurvey_csv /path/to/presurvey.csv \
  --p2c_postsurvey_csv /path/to/postsurvey.csv \
  --slate_json /path/to/proposal_slate.json \
  --output_csv /path/to/run/02_longitudinal_jury/participants_thursday_longitudinal.csv

# Audit post-survey joins, compute empirical per-segment support baselines, and run Schulze priority rankings.
python3 -m predictive_agreement.postsurvey_data_engine \
  --postsurvey_csv /path/to/postsurvey.csv \
  --crosswalk_csv /path/to/crosswalk.csv \
  --jury_csv /path/to/run/02_longitudinal_jury/participants_thursday_longitudinal.csv \
  --cohort thursday \
  --slate_json /path/to/proposal_slate.json \
  --audit_output_json /path/to/run/03_postsurvey_baseline/join_audit.json \
  --baseline_output_csv /path/to/run/03_postsurvey_baseline/baseline_support.csv \
  --profiles_output_json /path/to/run/03_postsurvey_baseline/segment_profiles.json
```

#### Step 3. Demographic Segment Synthesis & Dossier Enrichment

Exports individual per-proposal JSON descriptors, synthesizes segment-conditioned opinion feedback over classified dialogue quotes (`05_segment_synthesis/<proposal_id>.md`), and prepends each segment's post-survey approval rate and Schulze priority rankings (`05b_enriched_dossiers/<proposal_id>.md`). Both `subtree_all_quotes` and `subtree_top_quotes` structures can be run and pooled across arms.

```bash
# Export individual per-proposal JSON descriptors from the proposal slate.
python3 -m predictive_agreement.cohort_config \
  --mode export_proposals \
  --cohort thursday \
  --input_json /path/to/proposal_slate.json \
  --output_path /path/to/run/04_per_proposal_json

# Synthesize segment-conditioned dialogue feedback for a focal proposal (match round_<N>_rooms.json to proposal round).
python3 -m src.transcripts.segment_synthesis \
  --room_summaries /path/to/run/01_transcripts/round_inputs/round_<N>_rooms.json \
  --classifications /path/to/run/01_transcripts/stance_classifications.json \
  --proposal_json /path/to/run/04_per_proposal_json/<proposal_id>.json \
  --participants_csv /path/to/run/02_longitudinal_jury/participants_thursday_longitudinal.csv \
  --participant_id_column transcript_label \
  --segment_columns seg_democrat seg_independent seg_republican seg_car_access seg_no_car seg_white seg_non_white seg_lower_income seg_higher_income \
  --segment_specs_json predictive_agreement/configs/segment_specs_9seg.json \
  --structure subtree_top_quotes \
  --output /path/to/run/05_segment_synthesis/<proposal_id>.md \
  --model gemini-3.5-flash-lite \
  --max_concurrent_calls 2

# Prepend empirical post-survey segment support tables and Schulze priority rankings to every dossier.
python3 -m predictive_agreement.postsurvey_data_engine \
  --cohort thursday \
  --slate_json /path/to/proposal_slate.json \
  --baseline_input_csv /path/to/run/03_postsurvey_baseline/baseline_support.csv \
  --profiles_input_json /path/to/run/03_postsurvey_baseline/segment_profiles.json \
  --segment_mode 9seg \
  --enrich_dossiers_input_dir /path/to/run/05_segment_synthesis \
  --enrich_dossiers_output_dir /path/to/run/05b_enriched_dossiers
```

#### Step 4. Corpus-Grounded Agentic Proposal Refinement

Drafts 3–10 verified, corpus-grounded variations per proposal (`refined_variations.json`). Optional post-hoc audits of directive compliance, atomicity, and session-DB grounding can be run via `src.proposition_refinement.agentic.directive_autorater` and `src.proposition_refinement.agentic.grounding_autorater`.

```bash
# Draft corpus-grounded proposal variations per proposal with automated draft-slate verification.
python3 -m src.proposition_refinement.agentic.refiner \
  --input_proposals_json /path/to/run/01_transcripts/round_inputs/normalized_slate.json \
  --feedback_dir /path/to/run/05b_enriched_dossiers \
  --additional_context_file predictive_agreement/prompts/refinement_chattanooga_context.md \
  --corpus_dir /path/to/local_reference_corpus \
  --output_dir /path/to/run/06_agentic_refinement \
  --save_dir /path/to/run/06_agentic_refinement/agent_sessions \
  --model_name gemini-3.8-flash \
  --gemini_api_key "$GEMINI_API_KEY" \
  --min_variations 3 \
  --max_variations 10 \
  --max_concurrent_sessions 4 \
  --max_attempts 2 \
  --timeout_seconds 420 \
  --require_verified_drafts \
  --decompose_stacked
```

#### Step 5. Candidate Flattening & Plain-English Simplification

Flattens `refined_variations.json` alongside unmodified baselines (`refined_candidates.csv`), then simplifies candidates exceeding readability or length ceilings (`FKGL <= 9.5`, at most 6 sentences) while passing already-compliant drafts through verbatim (`refined_candidates_simplified.csv`).

```bash
# Flatten refined variations and original baseline proposals into a single candidate table CSV.
python3 -m predictive_agreement.cohort_config \
  --mode flatten_variations \
  --cohort thursday \
  --slate_json /path/to/proposal_slate.json \
  --arm agentic \
  --input_json /path/to/run/06_agentic_refinement/refined_variations.json \
  --output_path /path/to/run/06_agentic_refinement/refined_candidates.csv

# Simplify candidate proposals to plain-English readability (FKGL <= 9.5) and sentence-count ceilings.
python3 -m src.proposition_simplification_runner \
  --input_csv /path/to/run/06_agentic_refinement/refined_candidates.csv \
  --output_csv /path/to/run/07_simplified_proposals/refined_candidates_simplified.csv \
  --proposition_column proposition \
  --model_name gemini-3.5-flash-lite \
  --gemini_api_key "$GEMINI_API_KEY" \
  --max_fkgl 9.5 \
  --max_sentences 6 \
  --max_attempts 5 \
  --max_concurrent_calls 20
```

#### Step 6. Simulated Jury Evaluation & MinMax Bridging Selection

Evaluates simplified candidates pointwise (`batch_size=1`, trinary `agree_disagree_neither`) against the longitudinal jury (`participants_<cohort>_longitudinal.csv`) and computes overall approval plus **MinMax bridging** across demographic segments (`simulated_jury_bridging_results.csv`).

```bash
# Evaluate all simplified candidates pointwise on the longitudinal jury and rank by MinMax bridging.
python3 -m src.simulated_jury.main \
  --participants_csv /path/to/run/02_longitudinal_jury/participants_thursday_longitudinal.csv \
  --statements_csv /path/to/run/07_simplified_proposals/refined_candidates_simplified.csv \
  --statement_column post_simplified_statement \
  --group_by proposal_id \
  --output_csv /path/to/run/08_simulated_jury/simulated_jury_bridging_results.csv \
  --model_name gemini-3.5-flash-lite \
  --gemini_api_key "$GEMINI_API_KEY" \
  --voting_mode approval \
  --approval_scale agree_disagree_neither \
  --approval_batch_size 1 \
  --jury_size 1.0 \
  --segment_columns seg_democrat seg_independent seg_republican seg_car_access seg_no_car seg_white seg_non_white seg_lower_income seg_higher_income \
  --bridging_metric minmax \
  --max_concurrent_calls 100
```

### Offline Bridging Re-Scoring

Given a saved participant-by-candidate binary approval matrix CSV (e.g., via `src.simulated_jury.main --output_approval_matrix_csv`), `longitudinal_dialogue_jury --mode score_bridging` recomputes 9-Segment or 7-Segment MinMax bridging scores locally without LLM calls:

```bash
# Recompute 9-segment or 7-segment MinMax bridging scores offline from a saved approval matrix CSV.
python3 -m predictive_agreement.longitudinal_dialogue_jury \
  --mode score_bridging \
  --approval_matrix_csv /path/to/saved_approval_matrix.csv \
  --participants_csv /path/to/run/02_longitudinal_jury/participants_thursday_longitudinal.csv \
  --propositions_csv /path/to/run/07_simplified_proposals/refined_candidates_simplified.csv \
  --statement_col post_simplified_statement \
  --group_col proposal_id \
  --output_csv /path/to/run/08_simulated_jury/longitudinal_bridging_results.csv \
  --top_output_csv /path/to/run/08_simulated_jury/top_alternatives_9seg.csv \
  --segment_mode 9seg
```
