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

"""Synthetic end-to-end contract and stage handoff tests for Chattanooga."""

import asyncio
import json
import pathlib
import tempfile
from typing import Any
import unittest

import pandas as pd

from predictive_agreement import cohort_config
from predictive_agreement import goal_categorizer
from predictive_agreement import longitudinal_dialogue_jury
from predictive_agreement import postsurvey_data_engine
from src.models import fake_base_model
from src.proposition_refinement.agentic import refiner
from src.transcripts import segment_synthesis
from src.transcripts import stance_classifier
from src.transcripts import summarize_rooms
from src.world_model import world_model

_CASE_STUDY_DIR = pathlib.Path(__file__).resolve().parent
_CONFIGS_DIR = _CASE_STUDY_DIR / "configs"
_PROMPTS_DIR = _CASE_STUDY_DIR / "prompts"

# TODO: Fill with actual escaped-comma ranking options once unredacted.
_SYNTHETIC_TRADEOFF_RANKING = (
    "EXISTING: Option A\\, part 1 & part 2,NEW: Option B,NEW: Option C"
)
_SYNTHETIC_REVENUE_RANKING = (
    "Revenue option A,Revenue option B\\, detail 1\\, detail 2,None of these."
)


def _write_slug_slate(path: pathlib.Path) -> list[dict[str, Any]]:
  """Writes a valid proposal slate keyed by `slug` (not `proposal_id`)."""
  items: list[dict[str, Any]] = []
  for round_num in (1, 2, 3):
    for slug in cohort_config.ROUND_BUNDLES[round_num]:
      items.append({
          "slug": slug,
          "round": round_num,
          "title": slug.replace("_", " ").title(),
          "text": f"Adopt {slug.replace('_', ' ')} across Chattanooga.",
      })
  path.write_text(json.dumps(items, indent=2))
  return items


def _make_multi_round_room_summaries() -> list[dict[str, Any]]:
  """Creates synthetic Stage 1 room summaries with Plenary & Facilitator noise."""
  return [
      {
          "room_header": (
              "===== Room: Chattanooga Civic Dialogue · Plenary · Opening ====="
          ),
          "summaries": {
              "Mayor": "Thank you for joining Chattanooga Civic Dialogues.",
              "Participant 1": "Excited to participate in the plenary.",
          },
      },
      {
          "room_header": (
              "===== Room: Chattanooga Civic Dialogue #1 · Round 1 · Topic A"
              " ====="
          ),
          "summaries": {
              "Facilitator": "Please weigh in on Round 1 proposals.",
              "Participant 1": "I support Round 1 proposal A.",
              "Participant 2": "I prefer option A over option B.",
              "Participant 3": "Also present.",
          },
      },
      {
          "room_header": (
              "===== Room: Chattanooga Civic Dialogue #1 · Round 2 · Topic B"
              " ====="
          ),
          "summaries": {
              "Staff": "Share thoughts on Round 2 proposals.",
              "Participant 1": "Public transparency increases trust.",
              "Participant 2": "Coordinate maintenance projects together.",
              "Participant 3": "Connect neighborhood hubs to transit.",
          },
      },
      {
          "room_header": (
              "===== Room: Chattanooga Civic Dialogue #1 · Round 3 · Topic C"
              " ====="
          ),
          "summaries": {
              "Facilitator": "Discuss Round 3 proposals.",
              "Participant 1": "Maintain existing public assets first.",
              "Participant 2": "Oppose Round 3 proposal B.",
              "Participant 3": "Support neighborhood volunteer programs.",
          },
      },
  ]


def _make_p2a_row(
    provider_id: str, car_answer: str, income_answer: str
) -> list[str]:
  """Creates one synthetic 104-column Phase 2A Remesh pre-survey row."""
  row = [""] * 104
  row[longitudinal_dialogue_jury.P2A_SAMPLE_PROVIDER_ID_COL] = provider_id
  row[longitudinal_dialogue_jury.P2A_CAR_ACCESS_COL] = car_answer
  row[longitudinal_dialogue_jury.P2A_INCOME_COL] = income_answer
  row[12] = "Agree"
  row[45] = "Support"
  row[46] = "Needed for safety."
  return row


def _write_p2a_csv(path: pathlib.Path, data_rows: list[list[str]]) -> None:
  """Writes a synthetic Phase 2A Remesh CSV with 12 header metadata rows."""
  header_rows = [[""] * 104 for _ in range(12)]
  header_rows[0][0] = "metadata"
  pd.DataFrame(header_rows + data_rows).to_csv(path, index=False, header=False)


def _make_postsurvey_df(rows: list[list[Any]]) -> pd.DataFrame:
  """Builds a 60-column post-survey DataFrame matching Chattanooga exports."""
  cols = [f"col_{idx}" for idx in range(60)]
  cols[0] = "#"
  cols[1] = "Dialogue Day"
  cols[55] = "dialogue_participant_id"
  cols[56] = "transcript_label"
  cols[57] = "attended_day"
  cols[58] = "transcript_rooms"
  cols[59] = "registration_day"
  return pd.DataFrame(rows, columns=cols)


def _make_postsurvey_row(
    response_hash: str,
    attended_day: str,
    dialogue_pid: str,
    transcript_label: str,
    swap_col_a_vote: str,
    swap_col_b_vote: str,
) -> list[Any]:
  """Creates one synthetic 60-column post-survey response row."""
  row: list[Any] = [""] * 60
  row[0] = response_hash
  row[1] = attended_day
  row[2] = "Support"
  row[3] = "Support"
  row[4] = "Not sure"
  row[5] = "Support"
  row[6] = "Frequently"
  for col_idx in sorted(
      set(cohort_config.THURSDAY_PROPOSAL_COL_TO_SLUG)
      | set(cohort_config.TUESDAY_PROPOSAL_COL_TO_SLUG)
  ):
    row[col_idx] = "Support"
  # TODO: Update swapped column indices once cohort mappings are populated.
  row[7] = swap_col_a_vote
  row[8] = swap_col_b_vote
  row[31] = "Mostly"
  row[32] = _SYNTHETIC_TRADEOFF_RANKING
  row[33] = _SYNTHETIC_REVENUE_RANKING
  row[47] = "Focus on repair accountability."
  row[55] = dialogue_pid
  row[56] = transcript_label
  row[57] = attended_day
  row[58] = "D01"
  row[59] = attended_day
  return row


def _build_full_segment_jury_df() -> pd.DataFrame:
  """Builds a 6-participant jury DataFrame covering all 9 demographic flags."""
  return pd.DataFrame([
      {
          "participant_id": "TUE-P001",
          "transcript_label": "Participant 1",
          "seg_democrat": 1,
          "seg_independent": 0,
          "seg_republican": 0,
          "seg_car_access": 1,
          "seg_no_car": 0,
          "seg_white": 1,
          "seg_non_white": 0,
          "seg_lower_income": 1,
          "seg_higher_income": 0,
      },
      {
          "participant_id": "TUE-P002",
          "transcript_label": "Participant 2",
          "seg_democrat": 1,
          "seg_independent": 0,
          "seg_republican": 0,
          "seg_car_access": 1,
          "seg_no_car": 0,
          "seg_white": 0,
          "seg_non_white": 1,
          "seg_lower_income": 1,
          "seg_higher_income": 0,
      },
      {
          "participant_id": "TUE-P003",
          "transcript_label": "Participant 3",
          "seg_democrat": 0,
          "seg_independent": 1,
          "seg_republican": 0,
          "seg_car_access": 1,
          "seg_no_car": 0,
          "seg_white": 1,
          "seg_non_white": 0,
          "seg_lower_income": 0,
          "seg_higher_income": 1,
      },
      {
          "participant_id": "TUE-P004",
          "transcript_label": "Participant 4",
          "seg_democrat": 0,
          "seg_independent": 1,
          "seg_republican": 0,
          "seg_car_access": 0,
          "seg_no_car": 1,
          "seg_white": 0,
          "seg_non_white": 1,
          "seg_lower_income": 0,
          "seg_higher_income": 1,
      },
      {
          "participant_id": "TUE-P005",
          "transcript_label": "Participant 5",
          "seg_democrat": 0,
          "seg_independent": 0,
          "seg_republican": 1,
          "seg_car_access": 1,
          "seg_no_car": 0,
          "seg_white": 1,
          "seg_non_white": 0,
          "seg_lower_income": 0,
          "seg_higher_income": 1,
      },
      {
          "participant_id": "TUE-P006",
          "transcript_label": "Participant 6",
          "seg_democrat": 0,
          "seg_independent": 0,
          "seg_republican": 1,
          "seg_car_access": 1,
          "seg_no_car": 0,
          "seg_white": 1,
          "seg_non_white": 0,
          "seg_lower_income": 1,
          "seg_higher_income": 0,
      },
  ])


class PipelineHandoffTest(unittest.TestCase):
  """End-to-end synthetic contract tests across Phase 1 and Phase 2/3 stages."""

  def test_prompt_files_have_no_wrapper_tags(self):
    expected_prompts = (
        "goals_framing_context.md",
        "goals_jury_context.md",
        "refinement_chattanooga_context.md",
    )
    for filename in expected_prompts:
      path = _PROMPTS_DIR / filename
      self.assertTrue(path.is_file(), f"Missing prompt file: {path}")
      text = path.read_text().strip()
      self.assertTrue(text, f"Empty prompt file: {path}")
      self.assertNotIn("<additionalContext>", text)
      self.assertNotIn("</additionalContext>", text)

    framing_text = (_PROMPTS_DIR / "goals_framing_context.md").read_text()
    self.assertNotIn(
        "Do not include specific implementation mechanisms", framing_text
    )

  def test_segment_specs_configs_load_and_map_through_segment_synthesis(self):
    jury_df = _build_full_segment_jury_df()

    with (_CONFIGS_DIR / "segment_specs_9seg.json").open() as stream:
      specs_9, ctx_9 = segment_synthesis.load_segment_specs(stream)
    self.assertTrue(ctx_9)
    expected_9_ids = [
        spec.indicator_col for spec in cohort_config.CANONICAL_SEGMENT_SPECS
    ]
    self.assertEqual([spec.id for spec in specs_9], expected_9_ids)
    seg_map_9, resolved_9 = segment_synthesis.map_participants_to_segments(
        participants_df=jury_df,
        participant_id_column="transcript_label",
        segment_columns=expected_9_ids,
        segment_specs=specs_9,
    )
    self.assertEqual(len(resolved_9), 9)
    self.assertIn("seg_democrat", seg_map_9["Participant 1"])
    self.assertIn("seg_no_car", seg_map_9["Participant 4"])

    with (_CONFIGS_DIR / "segment_specs_7seg.json").open() as stream:
      specs_7, ctx_7 = segment_synthesis.load_segment_specs(stream)
    self.assertTrue(ctx_7)
    expected_7_ids = [
        spec.indicator_col
        for spec in cohort_config.CANONICAL_SEGMENT_SPECS
        if spec.indicator_col not in ("seg_car_access", "seg_no_car")
    ]
    self.assertEqual([spec.id for spec in specs_7], expected_7_ids)
    seg_map_7, resolved_7 = segment_synthesis.map_participants_to_segments(
        participants_df=jury_df,
        participant_id_column="transcript_label",
        segment_columns=expected_7_ids,
        segment_specs=specs_7,
    )
    self.assertEqual(len(resolved_7), 7)
    self.assertNotIn("seg_no_car", seg_map_7["Participant 4"])
    self.assertIn("seg_independent", seg_map_7["Participant 4"])

  def test_stage1_to_stage2_stage4_and_stage5_contracts_both_cohorts(self):
    for cohort in (cohort_config.THURSDAY, cohort_config.TUESDAY):
      with self.subTest(cohort=cohort.name):
        with tempfile.TemporaryDirectory() as tmpdir:
          tmp_path = pathlib.Path(tmpdir)
          slate_json = tmp_path / "slate.json"
          summaries_json = tmp_path / "room_summaries.json"
          round_dir = tmp_path / "round_inputs"
          _write_slug_slate(slate_json)
          summaries_json.write_text(
              json.dumps(_make_multi_round_room_summaries(), indent=2)
          )

          paths = cohort_config.prepare_stance_inputs(
              slate_path=slate_json,
              room_summaries_path=summaries_json,
              output_dir=round_dir,
              cohort=cohort,
          )

          # Verify Stage 5 refiner.load_proposals consumes normalized_slate.json
          # with populated companion_proposals for every round bundle.
          expected_total = sum(
              len(slugs) for slugs in cohort_config.ROUND_BUNDLES.values()
          )
          loaded_specs = refiner.load_proposals(paths["normalized_slate"])
          self.assertEqual(len(loaded_specs), expected_total)
          by_id = {spec.proposal_id: spec for spec in loaded_specs}
          for round_num in (1, 2, 3):
            slugs = cohort_config.ROUND_BUNDLES[round_num]
            if slugs:
              self.assertEqual(
                  len(by_id[slugs[0]].companion_proposals), len(slugs) - 1
              )

          # Verify Stage 2 stance_classifier loads per-round proposals and rooms
          # without Plenary, Facilitator, Staff, Mayor, or placeholder noise.
          round_stance_files: list[pathlib.Path] = []
          expected_counts = {1: 2, 2: 3, 3: 3}
          for round_num in (1, 2, 3):
            props = stance_classifier._load_proposals(
                paths[f"round_{round_num}_proposals"]
            )
            self.assertEqual(
                len(props), len(cohort_config.ROUND_BUNDLES[round_num])
            )
            rooms = summarize_rooms.load_room_summaries(
                paths[f"round_{round_num}_rooms"]
            )
            stmts = stance_classifier.statements_from_room_summaries(rooms)
            self.assertEqual(len(stmts), expected_counts[round_num])
            for stmt in stmts:
              self.assertRegex(stmt.participant_id, r"^Participant \d+$")
              self.assertNotIn("Plenary", stmt.room_id)

            round_stances = {
                prop.proposal_id: {
                    stmt.statement_id: "support" for stmt in stmts
                }
                for prop in props
            }
            stance_file = round_dir / f"round_{round_num}_stances.json"
            stance_file.write_text(json.dumps(round_stances, indent=2))
            round_stance_files.append(stance_file)

          merged_path = tmp_path / "stance_classifications.json"
          merged = cohort_config.merge_stance_classifications(
              round_stance_files, merged_path
          )
          self.assertEqual(len(merged), expected_total)
          for round_num in (1, 2, 3):
            slugs = cohort_config.ROUND_BUNDLES[round_num]
            if slugs:
              self.assertEqual(len(merged[slugs[0]]), expected_counts[round_num])

          # Duplicate proposal_id across files must fail fast.
          with self.assertRaises(ValueError):
            cohort_config.merge_stance_classifications(
                [round_stance_files[0], round_stance_files[0]],
                tmp_path / "dup.json",
            )

          # Verify Stage 4 segment_synthesis aligns round-scoped rooms with
          # merged classifications and transcript_label without cross-round mix.
          jury_df = _build_full_segment_jury_df()
          with (_CONFIGS_DIR / "segment_specs_9seg.json").open() as stream:
            specs_9, _ = segment_synthesis.load_segment_specs(stream)
          p2seg, resolved = segment_synthesis.map_participants_to_segments(
              participants_df=jury_df,
              participant_id_column="transcript_label",
              segment_columns=[spec.id for spec in specs_9],
              segment_specs=specs_9,
          )
          round2_rooms = summarize_rooms.load_room_summaries(
              paths["round_2_rooms"]
          )
          round2_stmts = stance_classifier.statements_from_room_summaries(
              round2_rooms
          )
          round2_classified = {
              sid: stance_classifier.ClassifiedStatement(
                  statement_id=sid,
                  stance=stance_classifier.normalize_stance_label(raw_label),
              )
              for sid, raw_label in merged["proposal_2"].items()
          }
          partitioned = (
              segment_synthesis.partition_statements_by_segment_and_stance(
                  statements=round2_stmts,
                  classifications=round2_classified,
                  participant_to_segments=p2seg,
                  segments=resolved,
              )
          )
          dem_support_texts = [
              stmt.text
              for stmt in partitioned["seg_democrat"][
                  stance_classifier.StanceLabel.SUPPORT
              ]
          ]
          self.assertEqual(
              dem_support_texts,
              [
                  "Public transparency increases trust.",
                  "Coordinate maintenance projects together.",
              ],
          )

  def test_p2b_builder_into_longitudinal_jury_and_enriched_dossiers(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      tmp_path = pathlib.Path(tmpdir)
      slate_json = tmp_path / "slate.json"
      summaries_json = tmp_path / "room_summaries.json"
      cw_csv = tmp_path / "crosswalk.csv"
      p2a_csv = tmp_path / "p2a.csv"
      p2c_csv = tmp_path / "p2c.csv"
      _write_slug_slate(slate_json)
      summaries_json.write_text(
          json.dumps(_make_multi_round_room_summaries(), indent=2)
      )

      pd.DataFrame([
          {
              "dialogue_day": "Thursday",
              "attended_day": "Thursday",
              "transcript_label": "Participant 1",
              "dialogue_participant_id": "THU-P001",
              "pid": "pid-thu-1",
              "participant_id": "remesh-thu-1",
              "party": "Democrat",
              "race": "White",
              "age": "35-44",
              "sex": "Female",
          },
          {
              "dialogue_day": "Thursday",
              "attended_day": "Thursday",
              "transcript_label": "Participant 2",
              "dialogue_participant_id": "THU-P002",
              "pid": "pid-thu-2",
              "participant_id": "remesh-thu-2",
              "party": "Republican",
              "race": "Black",
              "age": "55-64",
              "sex": "Male",
          },
          {
              "dialogue_day": "Tuesday",
              "attended_day": "Tuesday",
              "transcript_label": "Participant 1",
              "dialogue_participant_id": "TUE-P001",
              "pid": "pid-tue-1",
              "participant_id": "remesh-tue-1",
              "party": "Democrat",
              "race": "White",
              "age": "35-44",
              "sex": "Female",
          },
          {
              "dialogue_day": "Tuesday",
              "attended_day": "Tuesday",
              "transcript_label": "Participant 2",
              "dialogue_participant_id": "TUE-P002",
              "pid": "pid-tue-2",
              "participant_id": "remesh-tue-2",
              "party": "Republican",
              "race": "Black",
              "age": "45-54",
              "sex": "Male",
          },
      ]).to_csv(cw_csv, index=False)

      _write_p2a_csv(
          p2a_csv,
          [
              _make_p2a_row("pid-thu-1", "Yes", "Under $25,000"),
              _make_p2a_row("pid-thu-2", "No", "$75,000-$99,999"),
              _make_p2a_row("pid-tue-1", "Yes", "Under $25,000"),
              _make_p2a_row("pid-tue-2", "No", "$75,000-$99,999"),
          ],
      )
      _make_postsurvey_df([
          _make_postsurvey_row(
              "h-thu-1",
              "Thursday",
              "THU-P001",
              "Participant 1",
              swap_col_a_vote="Support",
              swap_col_b_vote="Support",
          ),
          _make_postsurvey_row(
              "h-thu-2",
              "Thursday",
              "THU-P002",
              "Participant 2",
              swap_col_a_vote="Support",
              swap_col_b_vote="Oppose",
          ),
          _make_postsurvey_row(
              "h-tue-1",
              "Tuesday",
              "TUE-P001",
              "Participant 1",
              swap_col_a_vote="Support",
              swap_col_b_vote="Support",
          ),
          _make_postsurvey_row(
              "h-tue-2",
              "Tuesday",
              "TUE-P002",
              "Participant 2",
              swap_col_a_vote="Oppose",
              swap_col_b_vote="Support",
          ),
      ]).to_csv(p2c_csv, index=False)

      # Thursday handoff: P2B builder -> build_longitudinal_dialogue_jury.
      p2b_thu = tmp_path / "p2b_thu.csv"
      longitudinal_dialogue_jury.build_p2b_dialogue_from_room_summaries(
          summaries_json,
          cohort=cohort_config.THURSDAY,
          output_csv_path=p2b_thu,
      )
      thu_jury = longitudinal_dialogue_jury.build_longitudinal_dialogue_jury(
          crosswalk_path=cw_csv,
          p2b_dialogue_path=p2b_thu,
          p2a_presurvey_path=p2a_csv,
          p2c_postsurvey_path=p2c_csv,
          slate_path=slate_json,
          cohort=cohort_config.THURSDAY,
          enforce_census=False,
      )
      self.assertEqual(
          thu_jury["participant_id"].tolist(),
          ["Participant 1", "Participant 2"],
      )
      self.assertEqual(
          thu_jury["transcript_label"].tolist(),
          ["Participant 1", "Participant 2"],
      )

      # Tuesday handoff: participant_id is namespaced while transcript_label
      # preserves "Participant N" matching room_summaries.json keys.
      p2b_tue = tmp_path / "p2b_tue.csv"
      longitudinal_dialogue_jury.build_p2b_dialogue_from_room_summaries(
          summaries_json,
          cohort=cohort_config.TUESDAY,
          output_csv_path=p2b_tue,
      )
      tue_jury = longitudinal_dialogue_jury.build_longitudinal_dialogue_jury(
          crosswalk_path=cw_csv,
          p2b_dialogue_path=p2b_tue,
          p2a_presurvey_path=p2a_csv,
          p2c_postsurvey_path=p2c_csv,
          slate_path=slate_json,
          cohort=cohort_config.TUESDAY,
          enforce_census=False,
      )
      self.assertEqual(
          tue_jury["participant_id"].tolist(), ["TUE-P001", "TUE-P002"]
      )
      self.assertEqual(
          tue_jury["transcript_label"].tolist(),
          ["Participant 1", "Participant 2"],
      )

      # Stage 3 post-survey baselines -> Stage 4b enriched dossiers -> Stage 5
      # refiner.load_feedback_dossier.
      post_df = pd.read_csv(p2c_csv, keep_default_na=False, na_values=[""])
      tue_slate = cohort_config.TUESDAY.load_slate(slate_json)
      base_df = postsurvey_data_engine.compute_postsurvey_baseline_support(
          post_df, tue_jury, tue_slate, cohort=cohort_config.TUESDAY
      )
      profiles = postsurvey_data_engine.compute_segment_principles_and_schulze_profiles(
          post_df, tue_jury, cohort=cohort_config.TUESDAY
      )
      base_csv = tmp_path / "baseline_support.csv"
      prof_json = tmp_path / "segment_profiles.json"
      synth_dir = tmp_path / "05_segment_synthesis"
      enriched_dir = tmp_path / "05b_enriched_dossiers"
      base_df.to_csv(base_csv, index=False)
      prof_json.write_text(json.dumps(profiles, indent=2))
      synth_dir.mkdir()
      (synth_dir / "proposal_2.md").write_text(
          "## Republican\n\nParticipants asked for clear cost tracking.\n"
      )

      written = postsurvey_data_engine.enrich_dossiers_with_postsurvey(
          synthesis_dir=synth_dir,
          output_dir=enriched_dir,
          baseline_csv=base_csv,
          profiles_json=prof_json,
          slate_json=slate_json,
          cohort=cohort_config.TUESDAY,
          segment_mode="9seg",
      )
      self.assertEqual(len(written), 1)
      loaded_dossier = refiner.load_feedback_dossier(enriched_dir, "proposal_2")
      self.assertIn(
          "Empirical Post-Deliberation Baseline Support", loaded_dossier
      )
      self.assertIn("9-Segment MinMax Floor", loaded_dossier)
      self.assertIn("Republican", loaded_dossier)
      self.assertIn("Cohort Guiding Principles (Post-Survey)", loaded_dossier)
      self.assertIn("Budget & Spending Trade-Offs", loaded_dossier)
      self.assertIn("Acceptable Revenue-Raising Mechanisms", loaded_dossier)
      self.assertIn("clear cost tracking", loaded_dossier)

  def test_flatten_variations_feeds_bridging_and_top_selection(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      tmp_path = pathlib.Path(tmpdir)
      slate_json = tmp_path / "slate.json"
      refined_json = tmp_path / "refined_variations.json"
      flat_csv = tmp_path / "refined_candidates.csv"
      _write_slug_slate(slate_json)

      refined_json.write_text(
          json.dumps([
              {
                  "proposal_id": "proposal_2",
                  "proposal_title": "Proposal 2",
                  "variations": [
                      {
                          "variation_id": "v01",
                          "candidate_id": "c01",
                          "title": "Quarterly Status Summary",
                          "description": (
                              "Publish a quarterly public status summary"
                              " using existing staff."
                          ),
                          "target_friction_resolved": "Cost transparency",
                          "refinement_archetype": "Accountability",
                          "feasibility_assessment": "Within budget.",
                      },
                      {
                          "variation_id": "v02",
                          "candidate_id": "c02",
                          "title": "Annual Report With Audit",
                          "description": (
                              "Publish an annual public status report with an"
                              " independent audit."
                          ),
                          "target_friction_resolved": "Public trust",
                          "refinement_archetype": "Oversight",
                          "feasibility_assessment": "Verified via charter.",
                      },
                  ],
              },
          ])
      )

      flat_df = cohort_config.flatten_refined_variations_to_csv(
          refined_json_path=refined_json,
          output_csv_path=flat_csv,
          arm="agentic",
          slate_path=slate_json,
          cohort=cohort_config.TUESDAY,
      )
      self.assertEqual(
          flat_df["arm"].tolist(), ["baseline", "agentic", "agentic"]
      )
      self.assertEqual(
          flat_df["candidate_id"].tolist(), ["baseline", "c01", "c02"]
      )
      self.assertEqual(
          flat_df["feasibility_assessment"].tolist(),
          [
              "Deliberated baseline proposal.",
              "Within budget.",
              "Verified via charter.",
          ],
      )
      # Proposition text must never be prefixed with the variation title.
      for stmt in flat_df["proposition"]:
        self.assertNotIn("Quarterly Status Summary:", stmt)
        self.assertNotIn("Annual Report With Audit:", stmt)

      jury_df = _build_full_segment_jury_df()
      baseline_stmt, v1_stmt, v2_stmt = flat_df["proposition"].tolist()
      approval_matrix = pd.DataFrame(
          {
              baseline_stmt: [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
              v1_stmt: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
              v2_stmt: [1.0, 1.0, 1.0, 0.0, 1.0, 1.0],
          },
          index=jury_df["participant_id"].tolist(),
      )
      scored = longitudinal_dialogue_jury.compute_9seg_and_7seg_bridging(
          approval_matrix_df=approval_matrix,
          participants_df=jury_df,
          propositions_df=flat_df,
          statement_col="proposition",
          group_col="proposal_id",
      )
      top_9 = longitudinal_dialogue_jury.select_top_alternatives(scored, "9seg")
      self.assertCountEqual(top_9["arm"].tolist(), ["baseline", "agentic"])
      agentic_winner = top_9[top_9["arm"] == "agentic"].iloc[0]
      self.assertEqual(agentic_winner["variation_id"], "v01")
      self.assertAlmostEqual(agentic_winner["minmax_9seg"], 1.0)

  def test_phase1_world_model_selected_by_topic_feeds_goal_categorizer(self):
    topic_props_df = pd.DataFrame([
        {
            "proposition": "Maintain existing transit corridors promptly.",
            "opinion": "Improve transit",
            "r1_quotes_by_opinion": 12,
            "approval_rate": 0.88,
            "selected": True,
        },
        {
            "proposition": "Maintain neighborhood public parks.",
            "opinion": "Better parks",
            "r1_quotes_by_opinion": 9,
            "approval_rate": 0.81,
            "selected": True,
        },
    ])
    synthetic_world_model = {
        "topic_level_results": pd.DataFrame([{
            "topic": "Transit & Parks",
            "propositions": topic_props_df,
            "full_schulze_ranking": [
                "Maintain existing transit corridors promptly.",
                "Maintain neighborhood public parks.",
            ],
            "topic_level_pav_ranking": [
                "Maintain existing transit corridors promptly.",
                "Maintain neighborhood public parks.",
            ],
            "r1_quotes_by_topic": 21,
        }])
    }

    candidates_df = world_model.get_selected_by_topic_propositions(
        synthetic_world_model, top_n=3
    )
    self.assertIn("topic", candidates_df.columns)
    self.assertIn("proposition", candidates_df.columns)

    model = fake_base_model.FakeBaseModel([
        {
            "text": json.dumps({"category": "Transportation"}),
            "error": None,
        },
        {
            "text": json.dumps({"category": "Parks"}),
            "error": None,
        },
    ])
    categorized = asyncio.run(
        goal_categorizer.categorize_goals_dataframe(
            candidates_df, model, max_concurrent_calls=1
        )
    )
    self.assertEqual(
        categorized["category"].tolist(), ["Transportation", "Parks"]
    )


if __name__ == "__main__":
  unittest.main()
