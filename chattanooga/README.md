# **Chattanooga Civic Dialogue**

> **Note:** The code in this directory is **archival, unmaintained, and read-only**, provided solely for transparency and replication of the **Chattanooga Civic Dialogue** case study. For Jigsaw's active, maintained Sensemaking AI pipeline, please visit [Jigsaw Sensemaking Tools](https://github.com/Jigsaw-Code/sensemaking-tools).

City leaders in Chattanooga, Tennessee, led by Mayor Tim Kelly, partnered with [Jigsaw](https://jigsaw.google/) and [Change.org](https://www.change.org) to host a citywide online conversation on local parks and transportation using Sensemaking AI.

The multi-phase initiative combined adaptive interviewing, automated reporting, predictive agreement, and panoramic insights. It synthesized over 178,000 words of community feedback from over 1,500 residents, including transcripts from 36 small-group video breakout sessions, and concluded with actionable policy proposals validated by over 800 residents. Building on prior case studies focused on categorizing and summarizing public input ([What Could BG Be?](../wcbgb/) and [We the People](../wtp/)), this pilot focused on iteratively drafting, grounding, and evaluating actionable policy proposals.

This directory contains the archival replication code for the **Predictive Agreement** and **Panoramic Insights** workstreams, along with a vendored subset of [sensemaking-tools](https://github.com/Jigsaw-Code/sensemaking-tools) in [src/](src/) so this snapshot is self-contained. Tools for adaptive interviewing and interactive reporting live in [sensemaking-tools](https://github.com/Jigsaw-Code/sensemaking-tools).

The tools here illustrate methods for:

*   **Predictive Agreement** ([`predictive_agreement/`](predictive_agreement/)): Extracting and ranking high-level public goals from open-text survey responses, refining draft proposals from survey and video breakout transcript feedback grounded in local reference documents, simplifying drafts to plain English, and evaluating candidates with a Simulated Jury using MinMax bridging and Schulze-PAV.
*   **Panoramic Insights** ([`panoramic_insights/`](panoramic_insights/)): Turning resident proposals into evidence-backed, citation-verified reports by combining Deep Research, Data Commons queries, and a File Agent over local municipal documents, then verifying citation traces and scoring reports against a configurable rubric.

For full empirical findings, deliberative methodology, and validation survey results, see the forthcoming Chattanooga Research Note (link pending publication).

## Data Availability

No participant survey exports, proposal slates, video transcripts, demographic crosswalks, or local municipal reference documents are committed in this repository. All scripts accept explicit local file path flags so researchers can run the pipeline against their own datasets.

## Setup

Run all commands below from the `chattanooga/` directory inside a Python 3.11+ virtual environment:

```bash
pip install -r requirements.txt
export GEMINI_API_KEY="<your-gemini-key>"
```

Agentic proposal refinement uses the optional `google-antigravity` package listed in `requirements.txt`; all other stages and all unit tests run without it. No cloud storage buckets or external Drive credentials are required.

## Predictive Agreement

The [`predictive_agreement/`](predictive_agreement/) subdirectory provides data adapters, instruction-plane framing prompts, demographic segment configs, and three end-to-end runners wrapping the vendored [`src/`](src/) modules:

1.  **Phase 1 — Public Goals** (`predictive_agreement/run_phase1_goals.sh`): Formats open-text survey responses, categorizes quotes into nested topics and opinions, generates and deduplicates abstract pollable goals, partitions them by domain, and ranks candidates via trinary Simulated Jury + Schulze-PAV.
2.  **Phase 2A — Pre-Deliberation Proposal Refinement** (`predictive_agreement/run_phase2a_presurvey_refinement.sh`): Builds demographic feedback dossiers and target-ablated, ZIP-free resident juries from pre-survey votes and rationales, runs corpus-grounded agentic refinement and plain-English simplification, and scores candidates by MinMax bridging.
3.  **Phases 2B/2C — Post-Deliberation Proposal Refinement** (`predictive_agreement/run_predictive_agreement_pipeline.sh`): Summarizes small-group video breakout transcripts, classifies per-round stances, assembles a ZIP-free longitudinal resident jury, enriches segment dossiers with post-survey baselines and Schulze priority rankings, runs corpus-grounded refinement and simplification, and scores candidates by MinMax bridging.

See [predictive_agreement/README.md](predictive_agreement/README.md) for input data schemas, runner commands, stage-by-stage manual commands, and offline bridging re-scoring.

## Panoramic Insights

The [`panoramic_insights/`](panoramic_insights/) subdirectory turns proposals into citation-verified reports using Gemini. Configured by [`panoramic_insights/config.json`](panoramic_insights/config.json), the pipeline writes CSV outputs to `<output_dir>`:

1.  **Research Prompts** (`phase_1_prompts.csv`): Generates research questions per `(topic, proposal)`.
2.  **Multi-Source Research** (`phase_2_*.csv`): Runs Deep Research, plus Data Commons (when `data_commons.place_dcid` is set) and File Agent on municipal files (when `file_sources` is non-empty).
3.  **Insights, Verification & Reports** (`phase_3_proposal_reports.csv`): Extracts structured insights, verifies citations with Managed Agents, and composes reports.
4.  **Scoring** (`phase_4_report_scores.csv`): Evaluates reports when `report_rubric` is configured.

### Running Panoramic Insights

With `GEMINI_API_KEY` exported (and `DC_API_KEY` exported when Data Commons is enabled in `config.json`), run on a CSV containing `topic` and `proposal` columns (and optional `quote`):

```bash
export DC_API_KEY="<your-data-commons-key>"  # required for Data Commons in config.json

bash panoramic_insights/run_insights_pipeline.sh \
  <input_csv> <output_dir>
```

Optional args 3–5 are `[gemini_api_key] [agent_environment_id] [fact_checking_environment_id]` (pass `""` as arg 3 to keep exported `GEMINI_API_KEY`; args 4–5 fall back to `AGENT_ENVIRONMENT_ID` and `FACT_CHECKING_ENVIRONMENT_ID` if set). Override defaults via env vars (`CONFIG`, `PROPOSAL_COLUMN`, `MODEL_NAME`, plus the Phase 2 model vars in the script).

## Running Unit Tests

All unit tests use synthetic in-memory fixtures and run without external data files or API credentials:

```bash
pytest
```
