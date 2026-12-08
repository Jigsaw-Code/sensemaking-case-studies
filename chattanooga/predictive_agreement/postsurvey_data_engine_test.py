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

"""Unit tests for postsurvey_data_engine and cohort_config."""

import json
import pathlib
import tempfile
from typing import Any
import unittest

import pandas as pd

from predictive_agreement import cohort_config
from predictive_agreement import postsurvey_data_engine

# TODO: Fill with actual escaped-comma ranking options once unredacted.
_SYNTHETIC_TRADEOFF_RANKING = (
    "EXISTING: Option A\\, part 1 & part 2,NEW: Option B,NEW: Option C"
)
_SYNTHETIC_REVENUE_RANKING = (
    "Revenue option A,Revenue option B\\, detail 1\\, detail 2,None of these."
)


def _build_synthetic_slate() -> tuple[cohort_config.ProposalItem, ...]:
  """Builds a synthetic proposal slate matching `cohort_config.ROUND_BUNDLES`."""
  items: list[cohort_config.ProposalItem] = []
  for round_num in (1, 2, 3):
    for slug in cohort_config.ROUND_BUNDLES[round_num]:
      title = slug.replace("_", " ").title()
      items.append(
          cohort_config.ProposalItem(
              slug=slug,
              round_number=round_num,
              title=title,
              text=f"Proposal text for {slug}.",
          )
      )
  return tuple(items)


def _make_60col_postsurvey_row(
    response_hash: str,
    dialogue_day_header: str,
    attended_day: str,
    dialogue_participant_id: str,
    transcript_label: str,
    swap_col_a_vote: str = "Support",
    swap_col_b_vote: str = "Oppose",
    tradeoff_ranking: str = _SYNTHETIC_TRADEOFF_RANKING,
    revenue_ranking: str = _SYNTHETIC_REVENUE_RANKING,
    mayor_note: str = "Focus on maintenance accountability.",
) -> list[Any]:
  """Creates one synthetic 60-column post-survey row."""
  row: list[Any] = [""] * 60
  row[postsurvey_data_engine.COL_RESPONSE_HASH] = response_hash
  row[postsurvey_data_engine.COL_DIALOGUE_DAY_HEADER] = dialogue_day_header
  row[2] = "Support"
  row[3] = "Support"
  row[4] = "Not sure"
  row[5] = "Oppose"
  row[6] = "Frequently"
  for col_idx in sorted(
      set(cohort_config.THURSDAY_PROPOSAL_COL_TO_SLUG)
      | set(cohort_config.TUESDAY_PROPOSAL_COL_TO_SLUG)
  ):
    row[col_idx] = "Support"
  # TODO: Update swapped column indices once cohort mappings are populated.
  row[7] = swap_col_a_vote
  row[8] = swap_col_b_vote
  # Populate Echo Top-3 and Attitude (Cols 34..46) sentinels.
  row[24] = "SENTINEL_ECHO_TOP3_DO_NOT_INCLUDE"
  row[31] = "Mostly captures my vision"
  row[32] = tradeoff_ranking
  row[33] = revenue_ranking
  row[35] = "SENTINEL_ATTITUDE_DO_NOT_INCLUDE"
  row[47] = mayor_note
  row[postsurvey_data_engine.COL_DIALOGUE_PARTICIPANT_ID] = (
      dialogue_participant_id
  )
  row[postsurvey_data_engine.COL_TRANSCRIPT_LABEL] = transcript_label
  row[postsurvey_data_engine.COL_ATTENDED_DAY] = attended_day
  row[postsurvey_data_engine.COL_TRANSCRIPT_ROOMS] = "D01"
  row[postsurvey_data_engine.COL_REGISTRATION_DAY] = dialogue_day_header
  return row


def _make_60col_columns() -> list[str]:
  """Builds column headers matching the 60-column post-survey layout."""
  cols = [f"col_{idx}" for idx in range(60)]
  cols[0] = "#"
  cols[1] = "Dialogue Day"
  cols[55] = "dialogue_participant_id"
  cols[56] = "transcript_label"
  cols[57] = "attended_day"
  cols[58] = "transcript_rooms"
  cols[59] = "registration_day"
  return cols


def _build_synthetic_jury_df(participant_ids: list[str]) -> pd.DataFrame:
  """Builds a synthetic jury DataFrame covering all 9 demographic segments."""
  # Four demographic profiles that cover every segment indicator at least once.
  profiles = [
      (1, 0, 0, 1, 0, 1, 0, 1, 0),
      (0, 1, 0, 0, 1, 0, 1, 0, 1),
      (0, 0, 1, 1, 0, 1, 0, 0, 1),
      (1, 0, 0, 1, 0, 0, 1, 1, 0),
  ]
  rows = []
  for idx, pid in enumerate(participant_ids):
    flags = profiles[idx % len(profiles)]
    row: dict[str, Any] = {"participant_id": pid}
    for spec, flag in zip(cohort_config.CANONICAL_SEGMENT_SPECS, flags):
      row[spec.indicator_col] = flag
    rows.append(row)
  return pd.DataFrame(rows)


class PostSurveyDataEngineTest(unittest.TestCase):
  """Tests for postsurvey_data_engine parsing, auditing, and aggregation."""

  def test_thursday_vs_tuesday_column_swap_resolution(self):
    slate = _build_synthetic_slate()
    cols = _make_60col_columns()
    # TODO: Update slugs and swapped column indices once Thursday/Tuesday
    # mappings are populated.
    post_df = pd.DataFrame(
        [
            _make_60col_postsurvey_row(
                "h1",
                "Thursday",
                "Thursday",
                "THU-P001",
                "Participant 1",
                swap_col_a_vote="Support",
                swap_col_b_vote="Not sure",
            ),
            _make_60col_postsurvey_row(
                "h2",
                "Thursday",
                "Thursday",
                "THU-P002",
                "Participant 2",
                swap_col_a_vote="Support",
                swap_col_b_vote="Oppose",
            ),
            _make_60col_postsurvey_row(
                "h3",
                "Tuesday",
                "Tuesday",
                "TUE-P001",
                "Participant 1",
                swap_col_a_vote="Oppose",
                swap_col_b_vote="Support",
            ),
            _make_60col_postsurvey_row(
                "h4",
                "Tuesday",
                "Tuesday",
                "TUE-P002",
                "Participant 2",
                swap_col_a_vote="Oppose",
                swap_col_b_vote="Support",
            ),
        ],
        columns=cols,
    )
    thu_jury = _build_synthetic_jury_df(["Participant 1", "Participant 2"])
    tue_jury = _build_synthetic_jury_df(["TUE-P001", "TUE-P002"])

    thu_base = postsurvey_data_engine.compute_postsurvey_baseline_support(
        post_df, thu_jury, slate, cohort=cohort_config.THURSDAY
    )
    tue_base = postsurvey_data_engine.compute_postsurvey_baseline_support(
        post_df, tue_jury, slate, cohort=cohort_config.TUESDAY
    )

    thu_pb = thu_base[thu_base["proposal_slug"] == "proposal_1"].iloc[0]
    thu_cm = thu_base[thu_base["proposal_slug"] == "proposal_2"].iloc[0]
    self.assertEqual(thu_pb["overall_approval"], 1.0)
    self.assertEqual(thu_pb["support_count"], 2)
    self.assertEqual(thu_cm["overall_approval"], 0.0)
    self.assertEqual(thu_cm["oppose_count"], 1)
    self.assertEqual(thu_cm["unsure_count"], 1)

    tue_pb = tue_base[tue_base["proposal_slug"] == "proposal_1"].iloc[0]
    tue_cm = tue_base[tue_base["proposal_slug"] == "proposal_2"].iloc[0]
    self.assertEqual(tue_pb["overall_approval"], 1.0)
    self.assertEqual(tue_cm["overall_approval"], 0.0)
    self.assertEqual(tue_cm["oppose_count"], 2)

  def test_audit_postsurvey_join_detects_day_mismatch_and_hash_errors(self):
    cols = _make_60col_columns()
    post_df = pd.DataFrame(
        [
            _make_60col_postsurvey_row(
                "h1", "Thursday", "Thursday", "THU-P001", "Participant 1"
            ),
            # Registered Thursday, attended Tuesday.
            _make_60col_postsurvey_row(
                "h2", "Thursday", "Tuesday", "TUE-P094", "Participant 94"
            ),
        ],
        columns=cols,
    )
    crosswalk_df = pd.DataFrame([
        {"dialogue_participant_id": "THU-P001"},
        {"dialogue_participant_id": "TUE-P094"},
        {"dialogue_participant_id": "THU-P030"},
    ])
    jury_df = _build_synthetic_jury_df(["Participant 1", "Participant 30"])

    audit = postsurvey_data_engine.audit_postsurvey_join(
        post_df, crosswalk_df, jury_df, cohort=cohort_config.THURSDAY
    )
    self.assertEqual(audit["total_postsurvey_rows"], 2)
    self.assertEqual(audit["thursday_attended_count"], 1)
    self.assertEqual(audit["tuesday_attended_count"], 1)
    self.assertEqual(len(audit["dialogue_day_vs_attended_day_mismatches"]), 1)
    self.assertEqual(
        audit["dialogue_day_vs_attended_day_mismatches"][0][
            "dialogue_participant_id"
        ],
        "TUE-P094",
    )
    self.assertEqual(audit["unmatched_postsurvey_ids_in_crosswalk"], [])
    self.assertEqual(audit["missing_crosswalk_ids_in_postsurvey"], ["THU-P030"])
    self.assertEqual(audit["cohort_jury_matched_count"], 1)
    self.assertEqual(audit["cohort_jury_missing_labels"], ["Participant 30"])

    dup_post = pd.concat([post_df, post_df.iloc[[0]]], ignore_index=True)
    with self.assertRaises(ValueError):
      postsurvey_data_engine.audit_postsurvey_join(
          dup_post, crosswalk_df, jury_df
      )

  def test_parse_escaped_comma_ranking_and_schulze_ranking(self):
    parsed = postsurvey_data_engine.parse_escaped_comma_ranking(
        _SYNTHETIC_TRADEOFF_RANKING
    )
    self.assertEqual(len(parsed), 3)
    self.assertEqual(parsed[0], "EXISTING: Option A, part 1 & part 2")
    self.assertEqual(
        postsurvey_data_engine.shorten_tradeoff_item(parsed[0]),
        "EXISTING: Option A, part 1 & part 2",
    )
    self.assertEqual(postsurvey_data_engine.parse_escaped_comma_ranking(""), [])
    self.assertEqual(
        postsurvey_data_engine.parse_escaped_comma_ranking(None), []
    )

    ballots = [
        ["A", "B", "C"],
        ["A", "C", "B"],
        ["B", "A", "C"],
    ]
    ranking = postsurvey_data_engine.compute_schulze_ranking(ballots)
    self.assertEqual([item["candidate"] for item in ranking], ["A", "B", "C"])
    self.assertEqual(ranking[0]["beatpath_wins"], 2)
    self.assertEqual(ranking[0]["schulze_rank"], 1)
    self.assertAlmostEqual(ranking[0]["mean_rank"], 1.33, places=2)

  def test_segment_profiles_and_persona_formatting_exclude_ignored_cols(self):
    slate = _build_synthetic_slate()
    cols = _make_60col_columns()
    post_df = pd.DataFrame(
        [
            _make_60col_postsurvey_row(
                f"h{i}",
                "Thursday",
                "Thursday",
                f"THU-P00{i}",
                f"Participant {i}",
                swap_col_a_vote="Support",
                swap_col_b_vote="Oppose",
            )
            for i in range(1, 5)
        ],
        columns=cols,
    )
    jury_df = _build_synthetic_jury_df(
        [f"Participant {i}" for i in range(1, 5)]
    )

    profiles = (
        postsurvey_data_engine.compute_segment_principles_and_schulze_profiles(
            post_df, jury_df, cohort=cohort_config.THURSDAY
        )
    )
    self.assertCountEqual(profiles.keys(), cohort_config.NINE_SEGMENTS)
    dem_prof = profiles["Democrat"]
    self.assertEqual(dem_prof["postsurvey_n"], 2)
    self.assertEqual(
        dem_prof["proposal_support"]["proposal_1"]["support_pct"],
        100.0,
    )
    self.assertEqual(
        dem_prof["proposal_support"]["proposal_2"]["oppose_count"], 2
    )
    self.assertIn(
        "Option A, part 1 & part 2",
        dem_prof["schulze_tradeoffs"][0]["candidate"],
    )
    self.assertIn(
        "Revenue option A",
        dem_prof["schulze_revenue"][0]["candidate"],
    )

    formatted = postsurvey_data_engine.format_postsurvey_persona_section(
        post_df.iloc[0], slate
    )
    self.assertIn("=== PHASE 2C: POST-DELIBERATION SURVEY", formatted)
    self.assertIn("Proposal 1: Support", formatted)
    self.assertIn("Proposal 2: Oppose", formatted)
    self.assertIn("Focus on maintenance accountability.", formatted)
    self.assertNotIn("SENTINEL_ECHO_TOP3_DO_NOT_INCLUDE", formatted)
    self.assertNotIn("SENTINEL_ATTITUDE_DO_NOT_INCLUDE", formatted)

  def test_cohort_config_and_cli_end_to_end(self):
    self.assertEqual(cohort_config.namespaced_persona_id("TUE", 94), "TUE-P094")
    with self.assertRaises(ValueError):
      cohort_config.get_cohort("wednesday")

    cw_df = pd.DataFrame([
        {
            "dialogue_participant_id": "THU-P001",
            "dialogue_day": "Thursday",
            "attended_day": "Thursday",
        },
        {
            "dialogue_participant_id": "TUE-P001",
            "dialogue_day": "Tuesday",
            "attended_day": "Tuesday",
        },
    ])
    self.assertEqual(
        cohort_config.THURSDAY.filter_crosswalk(cw_df)[
            "dialogue_participant_id"
        ].tolist(),
        ["THU-P001"],
    )
    self.assertEqual(
        cohort_config.TUESDAY.filter_crosswalk(cw_df)[
            "dialogue_participant_id"
        ].tolist(),
        ["TUE-P001"],
    )

    slate = _build_synthetic_slate()
    cols = _make_60col_columns()
    post_df = pd.DataFrame(
        [
            _make_60col_postsurvey_row(
                "h1", "Thursday", "Thursday", "THU-P001", "Participant 1"
            )
        ],
        columns=cols,
    )
    jury_df = _build_synthetic_jury_df(["Participant 1"])

    with tempfile.TemporaryDirectory() as tmpdir:
      tmp_path = pathlib.Path(tmpdir)
      post_csv = tmp_path / "post.csv"
      cw_csv = tmp_path / "cw.csv"
      jury_csv = tmp_path / "jury.csv"
      slate_json = tmp_path / "slate.json"
      audit_json = tmp_path / "audit.json"
      base_csv = tmp_path / "baseline.csv"
      prof_json = tmp_path / "profiles.json"

      post_df.to_csv(post_csv, index=False)
      cw_df.to_csv(cw_csv, index=False)
      jury_df.to_csv(jury_csv, index=False)
      slate_json.write_text(
          json.dumps([
              {
                  "slug": p.slug,
                  "round": p.round_number,
                  "title": p.title,
                  "text": p.text,
              }
              for p in slate
          ])
      )

      postsurvey_data_engine.main([
          "--postsurvey_csv",
          str(post_csv),
          "--crosswalk_csv",
          str(cw_csv),
          "--jury_csv",
          str(jury_csv),
          "--cohort",
          "thursday",
          "--slate_json",
          str(slate_json),
          "--audit_output_json",
          str(audit_json),
          "--baseline_output_csv",
          str(base_csv),
          "--profiles_output_json",
          str(prof_json),
      ])

      self.assertEqual(
          json.loads(audit_json.read_text())["cohort_jury_matched_count"], 1
      )
      self.assertEqual(pd.read_csv(base_csv).shape[0], len(slate))
      self.assertCountEqual(
          json.loads(prof_json.read_text()).keys(), cohort_config.NINE_SEGMENTS
      )

      # Invalid slate length must fail fast.
      bad_slate = tmp_path / "bad_slate.json"
      bad_slate.write_text(json.dumps([{"slug": "only_one", "round": 1}]))
      with self.assertRaises(ValueError):
        cohort_config.load_proposal_slate(bad_slate)

      # Test proposal_id key support, export_proposals, and flatten_variations.
      prop_id_slate = tmp_path / "prop_id_slate.json"
      prop_id_slate.write_text(
          json.dumps([
              {
                  "proposal_id": p.slug,
                  "round": p.round_number,
                  "title": p.title,
                  "text": p.text,
              }
              for p in slate
          ])
      )
      exported_dir = tmp_path / "per_proposal"
      cohort_config.main([
          "--mode",
          "export_proposals",
          "--cohort",
          "thursday",
          "--input_json",
          str(prop_id_slate),
          "--output_path",
          str(exported_dir),
      ])
      self.assertEqual(len(list(exported_dir.glob("*.json"))), len(slate))
      cm_payload = json.loads((exported_dir / "proposal_2.json").read_text())
      self.assertEqual(cm_payload["proposal_id"], "proposal_2")

      refined_json = tmp_path / "refined_variations.json"
      refined_json.write_text(
          json.dumps([
              {
                  "proposal_id": "proposal_2",
                  "proposal_title": "Proposal 2",
                  "variations": [
                      {
                          "variation_id": "v01",
                          "candidate_id": "c01",
                          "title": "Public Summary",
                          "description": "Publish status updates quarterly.",
                          "target_friction_resolved": "Transparency",
                          "refinement_archetype": "Safeguard",
                          "feasibility_assessment": "Verified in corpus.",
                      },
                  ],
              },
          ])
      )
      flat_csv = tmp_path / "refined_candidates.csv"
      cohort_config.main([
          "--mode",
          "flatten_variations",
          "--input_json",
          str(refined_json),
          "--output_path",
          str(flat_csv),
      ])
      flat_df = pd.read_csv(flat_csv, keep_default_na=False, na_values=[""])
      self.assertEqual(flat_df.shape[0], 1)
      self.assertEqual(flat_df["proposal_id"].iloc[0], "proposal_2")
      self.assertEqual(flat_df["arm"].iloc[0], "agentic")
      self.assertEqual(flat_df["candidate_id"].iloc[0], "c01")
      self.assertEqual(
          flat_df["feasibility_assessment"].iloc[0], "Verified in corpus."
      )
      self.assertEqual(
          flat_df["proposition"].iloc[0],
          "Publish status updates quarterly.",
      )

      # Prepending baseline rows with --slate_json emits baseline + agentic.
      flat_with_base_csv = tmp_path / "refined_candidates_with_base.csv"
      cohort_config.main([
          "--mode",
          "flatten_variations",
          "--cohort",
          "thursday",
          "--slate_json",
          str(prop_id_slate),
          "--arm",
          "agentic",
          "--input_json",
          str(refined_json),
          "--output_path",
          str(flat_with_base_csv),
      ])
      base_flat_df = pd.read_csv(
          flat_with_base_csv, keep_default_na=False, na_values=[""]
      )
      self.assertEqual(base_flat_df["arm"].tolist(), ["baseline", "agentic"])
      self.assertEqual(
          base_flat_df["variation_id"].tolist(),
          ["proposal_2_baseline", "v01"],
      )
      self.assertEqual(
          base_flat_df["candidate_id"].tolist(), ["baseline", "c01"]
      )
      self.assertEqual(
          base_flat_df["proposition"].iloc[0],
          "Proposal text for proposal_2.",
      )

  def test_enrich_dossiers_with_postsurvey_prepends_baseline_and_schulze(self):
    slate = _build_synthetic_slate()
    cols = _make_60col_columns()
    post_df = pd.DataFrame(
        [
            _make_60col_postsurvey_row(
                "h1",
                "Thursday",
                "Thursday",
                "THU-P001",
                "Participant 1",
                swap_col_a_vote="Support",
                swap_col_b_vote="Support",
            ),
            _make_60col_postsurvey_row(
                "h2",
                "Thursday",
                "Thursday",
                "THU-P002",
                "Participant 2",
                swap_col_a_vote="Support",
                swap_col_b_vote="Oppose",
            ),
            _make_60col_postsurvey_row(
                "h3",
                "Thursday",
                "Thursday",
                "THU-P003",
                "Participant 3",
                swap_col_a_vote="Support",
                swap_col_b_vote="Support",
            ),
            _make_60col_postsurvey_row(
                "h4",
                "Thursday",
                "Thursday",
                "THU-P004",
                "Participant 4",
                swap_col_a_vote="Support",
                swap_col_b_vote="Not sure",
            ),
        ],
        columns=cols,
    )
    jury_df = _build_synthetic_jury_df(
        [f"Participant {i}" for i in range(1, 5)]
    )
    baseline_df = postsurvey_data_engine.compute_postsurvey_baseline_support(
        post_df, jury_df, slate, cohort=cohort_config.THURSDAY
    )
    profiles = (
        postsurvey_data_engine.compute_segment_principles_and_schulze_profiles(
            post_df, jury_df, cohort=cohort_config.THURSDAY
        )
    )

    with tempfile.TemporaryDirectory() as tmpdir:
      tmp_path = pathlib.Path(tmpdir)
      synth_dir = tmp_path / "synth"
      enriched_dir = tmp_path / "enriched"
      synth_dir.mkdir()
      (synth_dir / "proposal_2.md").write_text(
          "## Segment Evidence\n\nOriginal segment synthesis body.\n"
      )
      base_csv = tmp_path / "baseline.csv"
      prof_json = tmp_path / "profiles.json"
      slate_json = tmp_path / "slate.json"
      baseline_df.to_csv(base_csv, index=False)
      prof_json.write_text(json.dumps(profiles, indent=2))
      slate_json.write_text(
          json.dumps([
              {
                  "proposal_id": p.slug,
                  "round": p.round_number,
                  "title": p.title,
                  "text": p.text,
              }
              for p in slate
          ])
      )

      postsurvey_data_engine.main([
          "--cohort",
          "thursday",
          "--slate_json",
          str(slate_json),
          "--baseline_input_csv",
          str(base_csv),
          "--profiles_input_json",
          str(prof_json),
          "--segment_mode",
          "7seg",
          "--enrich_dossiers_input_dir",
          str(synth_dir),
          "--enrich_dossiers_output_dir",
          str(enriched_dir),
      ])

      enriched_path = enriched_dir / "proposal_2.md"
      self.assertTrue(enriched_path.is_file())
      enriched_text = enriched_path.read_text()
      self.assertIn(
          "Empirical Post-Deliberation Baseline Support", enriched_text
      )
      self.assertIn("7-Segment MinMax Floor", enriched_text)
      self.assertIn("Lowest-Support Bottleneck Segment", enriched_text)
      self.assertIn("Cohort Guiding Principles (Post-Survey)", enriched_text)
      self.assertIn("Budget & Spending Trade-Offs", enriched_text)
      self.assertIn("Acceptable Revenue-Raising Mechanisms", enriched_text)
      self.assertNotIn("Car Access", enriched_text)
      self.assertNotIn("No-Car", enriched_text)
      self.assertLess(
          enriched_text.index("Empirical Post-Deliberation Baseline Support"),
          enriched_text.index("Original segment synthesis body."),
      )


if __name__ == "__main__":
  unittest.main()
