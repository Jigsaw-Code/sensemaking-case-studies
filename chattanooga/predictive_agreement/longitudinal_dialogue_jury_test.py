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

"""Unit tests for longitudinal_dialogue_jury."""

import json
import pathlib
import tempfile
from typing import Any
import unittest

import pandas as pd

from predictive_agreement import cohort_config
from predictive_agreement import longitudinal_dialogue_jury


def _make_p2a_row(
    provider_id: str,
    car_answer: str,
    income_answer: str,
    proposal_vote: str = "Support",
    proposal_reason: str = "Helps residents near 37402.",
) -> list[str]:
  """Creates one synthetic 104-column Phase 2A Remesh pre-survey row."""
  row = [""] * 104
  row[longitudinal_dialogue_jury.P2A_SAMPLE_PROVIDER_ID_COL] = provider_id
  row[longitudinal_dialogue_jury.P2A_CAR_ACCESS_COL] = car_answer
  row[longitudinal_dialogue_jury.P2A_INCOME_COL] = income_answer
  row[12] = "Agree"
  row[23] = "Strongly agree"
  row[28] = "Budget priority option A"
  row[38] = "Funding option A"
  row[45] = proposal_vote
  row[46] = proposal_reason
  row[57] = "Improve neighborhood services."
  return row


def _write_p2a_csv(path: pathlib.Path, data_rows: list[list[str]]) -> None:
  """Writes a synthetic Remesh CSV with 12 metadata header rows."""
  header_rows = [[""] * 104 for _ in range(12)]
  header_rows[0][0] = "metadata"
  pd.DataFrame(header_rows + data_rows).to_csv(path, index=False, header=False)


def _write_synthetic_slate(path: pathlib.Path) -> None:
  """Writes a valid proposal slate JSON matching `cohort_config.ROUND_BUNDLES`."""
  items = []
  for round_num in (1, 2, 3):
    for slug in cohort_config.ROUND_BUNDLES[round_num]:
      items.append({
          "slug": slug,
          "round": round_num,
          "title": slug.replace("_", " ").title(),
          "text": f"Text for {slug}.",
      })
  path.write_text(json.dumps(items))


def _make_postsurvey_df(rows: list[list[Any]]) -> pd.DataFrame:
  """Builds a 60-column post-survey DataFrame."""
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
) -> list[Any]:
  """Creates one 60-column post-survey row with proposal votes populated."""
  row: list[Any] = [""] * 60
  row[0] = response_hash
  row[1] = attended_day
  row[2] = "Support"
  for col_idx in sorted(
      set(cohort_config.THURSDAY_PROPOSAL_COL_TO_SLUG)
      | set(cohort_config.TUESDAY_PROPOSAL_COL_TO_SLUG)
  ):
    row[col_idx] = "Support"
  row[31] = "Mostly"
  row[32] = "Tradeoff option A"
  row[33] = "Revenue option A"
  row[47] = "Keep downtown areas safe in 37408."
  row[55] = dialogue_pid
  row[56] = transcript_label
  row[57] = attended_day
  row[58] = "D01"
  row[59] = attended_day
  return row


class LongitudinalDialogueJuryTest(unittest.TestCase):
  """Tests for longitudinal jury construction and MinMax bridging."""

  def test_sanitize_no_zips_redacts_zip_codes_only(self):
    raw = (
        "Live near 37402 and work in 90210-1234; spend $4200 over 5 years in"
        " 2026."
    )
    sanitized = longitudinal_dialogue_jury.sanitize_no_zips(raw)
    self.assertNotIn("37402", sanitized)
    self.assertNotIn("90210", sanitized)
    self.assertIn("[area]", sanitized)
    self.assertIn("$4200", sanitized)
    self.assertIn("2026", sanitized)

  def test_build_longitudinal_jury_merges_phases_omits_unmatched_and_zips(
      self,
  ):
    with tempfile.TemporaryDirectory() as tmpdir:
      tmp_path = pathlib.Path(tmpdir)
      cw_csv = tmp_path / "crosswalk.csv"
      p2b_csv = tmp_path / "p2b.csv"
      p2a_csv = tmp_path / "p2a.csv"
      p1_csv = tmp_path / "p1.csv"
      p2c_csv = tmp_path / "p2c.csv"
      slate_json = tmp_path / "slate.json"
      out_csv = tmp_path / "longitudinal.csv"

      # Include two valid Thursday participants, one omitted Thursday label
      # (Participant 18), and one Tuesday participant to verify isolation.
      pd.DataFrame([
          {
              "dialogue_day": "Thursday",
              "attended_day": "Thursday",
              "transcript_label": "Participant 1",
              "dialogue_participant_id": "THU-P001",
              "pid": "pid-1",
              "participant_id": "remesh-1",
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
              "pid": "pid-2",
              "participant_id": "remesh-2",
              "party": "Republican",
              "race": "Black",
              "age": "55-64",
              "sex": "Male",
          },
          {
              "dialogue_day": "Thursday",
              "attended_day": "Thursday",
              "transcript_label": "Participant 18",
              "dialogue_participant_id": "THU-P018",
              "pid": "pid-18",
              "participant_id": "remesh-18",
              "party": "Independent",
              "race": "White",
              "age": "25-34",
              "sex": "Male",
          },
          {
              "dialogue_day": "Tuesday",
              "attended_day": "Tuesday",
              "transcript_label": "Participant 1",
              "dialogue_participant_id": "TUE-P001",
              "pid": "pid-tue",
              "participant_id": "remesh-tue",
              "party": "Independent",
              "race": "White",
              "age": "45-54",
              "sex": "Female",
          },
      ]).to_csv(cw_csv, index=False)

      pd.DataFrame([
          {
              "participant_id": "Participant 1",
              "dialogue_id": 1,
              "survey_text": "Round 1: Support proposal 1 near 37411.",
          },
          {
              "participant_id": "Participant 2",
              "dialogue_id": 2,
              "survey_text": "Round 1: Prefer option A over option B.",
          },
          {
              "participant_id": "Participant 18",
              "dialogue_id": 3,
              "survey_text": "Should be omitted by cohort omit list.",
          },
      ]).to_csv(p2b_csv, index=False)

      _write_p2a_csv(
          p2a_csv,
          [
              _make_p2a_row("pid-1", "Yes", "Under $25,000"),
              _make_p2a_row("pid-2", "No", "$75,000-$99,999"),
          ],
      )
      pd.DataFrame([{
          "remesh_id": "remesh-1",
          "base1_answer": "Improve local access near 37405.",
          "followup1_question": "Why local access?",
          "followup1_answer": "Safer walks to bus stops.",
      }]).to_csv(p1_csv, index=False)
      _make_postsurvey_df([
          _make_postsurvey_row("h1", "Thursday", "THU-P001", "Participant 1"),
      ]).to_csv(p2c_csv, index=False)
      _write_synthetic_slate(slate_json)

      # Census enforcement must reject a 2-row synthetic Thursday cohort.
      with self.assertRaises(ValueError):
        longitudinal_dialogue_jury.build_longitudinal_dialogue_jury(
            crosswalk_path=cw_csv,
            p2b_dialogue_path=p2b_csv,
            p2a_presurvey_path=p2a_csv,
            p1_survey_path=p1_csv,
            p2c_postsurvey_path=p2c_csv,
            slate_path=slate_json,
            cohort=cohort_config.THURSDAY,
            enforce_census=True,
        )

      longitudinal_dialogue_jury.main([
          "--mode",
          "build_jury",
          "--cohort",
          "thursday",
          "--crosswalk_csv",
          str(cw_csv),
          "--p2b_dialogue_csv",
          str(p2b_csv),
          "--p2a_presurvey_csv",
          str(p2a_csv),
          "--p1_survey_path",
          str(p1_csv),
          "--p2c_postsurvey_csv",
          str(p2c_csv),
          "--slate_json",
          str(slate_json),
          "--output_csv",
          str(out_csv),
          "--no_enforce_census",
      ])

      df = pd.read_csv(out_csv)
      self.assertEqual(
          df["participant_id"].tolist(), ["Participant 1", "Participant 2"]
      )
      self.assertEqual(df["has_phase1"].tolist(), [True, False])
      self.assertEqual(df["has_phase2c"].tolist(), [True, False])
      self.assertEqual(df["seg_democrat"].tolist(), [1, 0])
      self.assertEqual(df["seg_republican"].tolist(), [0, 1])
      self.assertEqual(df["seg_car_access"].tolist(), [1, 0])
      self.assertEqual(df["seg_no_car"].tolist(), [0, 1])
      self.assertEqual(df["seg_white"].tolist(), [1, 0])
      self.assertEqual(df["seg_non_white"].tolist(), [0, 1])
      self.assertEqual(df["seg_lower_income"].tolist(), [1, 0])
      self.assertEqual(df["seg_higher_income"].tolist(), [0, 1])

      p1_text = df.loc[
          df["participant_id"] == "Participant 1", "survey_text"
      ].iloc[0]
      self.assertIn("=== PHASE 1:", p1_text)
      self.assertIn("=== PHASE 2A:", p1_text)
      self.assertIn("=== PHASE 2B:", p1_text)
      self.assertIn("=== PHASE 2C:", p1_text)
      self.assertNotRegex(p1_text, r"\b374\d{2}\b")

  def test_build_longitudinal_jury_tuesday_namespaced_cohort(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      tmp_path = pathlib.Path(tmpdir)
      cw_csv = tmp_path / "crosswalk.csv"
      p2b_csv = tmp_path / "p2b.csv"
      p2a_csv = tmp_path / "p2a.csv"
      p2c_csv = tmp_path / "p2c.csv"
      slate_json = tmp_path / "slate.json"

      pd.DataFrame([
          {
              "dialogue_day": "Tuesday",
              "attended_day": "Tuesday",
              "transcript_label": "Participant 1",
              "dialogue_participant_id": "TUE-P001",
              "pid": "pid-t1",
              "participant_id": "remesh-t1",
              "party": "Independent",
              "race": "Not Displayed",
              "age": "45-54",
              "sex": "Female",
          },
          {
              "dialogue_day": "Tuesday",
              "attended_day": "Tuesday",
              "transcript_label": "Participant 14",
              "dialogue_participant_id": "TUE-P014",
              "pid": "pid-t14",
              "participant_id": "remesh-t14",
              "party": "Democrat",
              "race": "White",
              "age": "35-44",
              "sex": "Male",
          },
      ]).to_csv(cw_csv, index=False)

      pd.DataFrame([
          {
              "participant_id": "TUE-P001",
              "dialogue_id": 5,
              "survey_text": "Round 1: Support proposal 1.",
          },
          {
              "participant_id": "TUE-P014",
              "dialogue_id": 5,
              "survey_text": "Omitted by Tuesday omit list.",
          },
      ]).to_csv(p2b_csv, index=False)
      _write_p2a_csv(
          p2a_csv, [_make_p2a_row("pid-t1", "Yes", "Prefer not to say")]
      )
      _make_postsurvey_df([
          _make_postsurvey_row("h-t1", "Tuesday", "TUE-P001", "Participant 1"),
      ]).to_csv(p2c_csv, index=False)
      _write_synthetic_slate(slate_json)

      df = longitudinal_dialogue_jury.build_longitudinal_dialogue_jury(
          crosswalk_path=cw_csv,
          p2b_dialogue_path=p2b_csv,
          p2a_presurvey_path=p2a_csv,
          p2c_postsurvey_path=p2c_csv,
          slate_path=slate_json,
          cohort=cohort_config.TUESDAY,
          enforce_census=False,
      )
      self.assertEqual(df["participant_id"].tolist(), ["TUE-P001"])
      self.assertEqual(df["transcript_label"].tolist(), ["Participant 1"])
      self.assertEqual(df["race"].iloc[0], "Unspecified")
      self.assertEqual(df["income_bracket"].iloc[0], "Unspecified")
      # TODO: Update expected titles once proposal column mappings are populated.
      text = df["survey_text"].iloc[0]
      self.assertIn("Proposal 1: Support", text)
      self.assertIn("Proposal 2: Not sure", text)

  def test_build_p2b_dialogue_from_room_summaries_thursday_and_tuesday(self):
    room_summaries = [
        {
            "room_header": (
                "===== Room: Chattanooga Civic Dialogue · Plenary · Welcome"
                " ====="
            ),
            "summaries": {
                "Mayor": "Welcome to Chattanooga.",
                "Participant 1": "Glad to be here in plenary.",
            },
        },
        {
            "room_header": (
                "===== Room: Chattanooga Civic Dialogue #3 · Round 1 · Topic A"
                " ====="
            ),
            "summaries": {
                "Facilitator": "Let us begin Round 1.",
                "Participant 1": "Support Round 1 proposal near 37402.",
                "Participant 2": "Also present.",
            },
        },
        {
            "room_header": (
                "===== Room: Chattanooga Civic Dialogue #3 · Round 3 · Topic C"
                " ====="
            ),
            "summaries": {
                "Staff": "Two minutes remaining.",
                "Participant 1": "Support Round 3 proposal A.",
                "Participant 2": "Support Round 3 proposal B.",
            },
        },
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
      tmp_path = pathlib.Path(tmpdir)
      summaries_json = tmp_path / "room_summaries.json"
      summaries_json.write_text(json.dumps(room_summaries))
      thu_csv = tmp_path / "p2b_thu.csv"
      tue_csv = tmp_path / "p2b_tue.csv"

      thu_df = (
          longitudinal_dialogue_jury.build_p2b_dialogue_from_room_summaries(
              summaries_json,
              cohort=cohort_config.THURSDAY,
              output_csv_path=thu_csv,
          )
      )
      self.assertEqual(
          list(thu_df.columns),
          ["participant_id", "dialogue_id", "statement_count", "survey_text"],
      )
      self.assertEqual(
          thu_df["participant_id"].tolist(),
          ["Participant 1", "Participant 2"],
      )
      self.assertEqual(thu_df["dialogue_id"].tolist(), [3, 3])
      self.assertEqual(thu_df["statement_count"].tolist(), [2, 1])
      p1_text = thu_df.loc[
          thu_df["participant_id"] == "Participant 1", "survey_text"
      ].iloc[0]
      self.assertIn("Support Round 1 proposal near [area].", p1_text)
      self.assertIn("Support Round 3 proposal A.", p1_text)
      self.assertIn("[No comments recorded for this round]", p1_text)
      self.assertNotIn("37402", p1_text)
      self.assertNotIn("Welcome to Chattanooga", p1_text)
      self.assertNotIn("Let us begin", p1_text)

      # Census enforcement rejects a 2-room synthetic fixture.
      with self.assertRaises(ValueError):
        longitudinal_dialogue_jury.build_p2b_dialogue_from_room_summaries(
            summaries_json,
            cohort=cohort_config.THURSDAY,
            enforce_census=True,
        )

      longitudinal_dialogue_jury.main([
          "--mode",
          "build_p2b_dialogue",
          "--cohort",
          "tuesday",
          "--room_summaries_json",
          str(summaries_json),
          "--output_csv",
          str(tue_csv),
      ])
      tue_df = pd.read_csv(tue_csv, keep_default_na=False, na_values=[""])
      self.assertEqual(
          tue_df["participant_id"].tolist(),
          ["TUE-P001", "TUE-P002"],
      )
      self.assertEqual(tue_df["statement_count"].tolist(), [2, 1])

      # Explicit ZIP metadata tokens must fail fast.
      bad_json = tmp_path / "zip_leak.json"
      bad_json.write_text(
          json.dumps([{
              "room_header": (
                  "===== Room: Chattanooga Civic Dialogue #1 · Round 1 · Topic"
                  " A ====="
              ),
              "summaries": {
                  "Participant 1": "My zipcode should receive priority.",
              },
          }])
      )
      with self.assertRaises(ValueError):
        longitudinal_dialogue_jury.build_p2b_dialogue_from_room_summaries(
            bad_json, cohort=cohort_config.THURSDAY
        )

  def test_compute_bridging_and_score_bridging_cli(self):
    parts_df = pd.DataFrame([
        {
            "participant_id": "P1",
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
            "participant_id": "P2",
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
            "participant_id": "P3",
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
            "participant_id": "P4",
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
            "participant_id": "P5",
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
            "participant_id": "P6",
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
    props_df = pd.DataFrame([
        {
            "proposal_slug": "test_prop",
            "arm": "arm_a",
            "variation_id": "v1",
            "statement": "Stmt 1",
        },
        {
            "proposal_slug": "test_prop",
            "arm": "arm_a",
            "variation_id": "v2",
            "statement": "Stmt 2",
        },
        {
            "proposal_slug": "test_prop",
            "arm": "arm_a",
            "variation_id": "v3",
            "statement": "Stmt 3",
        },
    ])
    matrix_df = pd.DataFrame(
        {
            "Stmt 1": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "Stmt 2": [1.0, 1.0, 1.0, 0.0, 1.0, 1.0],
            "Stmt 3": [1.0, 1.0, 0.0, 1.0, 1.0, 1.0],
        },
        index=["P1", "P2", "P3", "P4", "P5", "P6"],
    )

    res = longitudinal_dialogue_jury.compute_9seg_and_7seg_bridging(
        matrix_df, parts_df, props_df
    )
    row_v1 = res[res["variation_id"] == "v1"].iloc[0]
    row_v2 = res[res["variation_id"] == "v2"].iloc[0]
    row_v3 = res[res["variation_id"] == "v3"].iloc[0]

    self.assertAlmostEqual(row_v1["minmax_9seg"], 1.0)
    self.assertEqual(row_v1["rank_9seg_within_arm"], 1)
    self.assertAlmostEqual(row_v2["minmax_9seg"], 0.0)
    self.assertEqual(row_v2["bottleneck_9seg"], "No-Car")
    self.assertAlmostEqual(row_v2["minmax_7seg"], 0.5)
    self.assertEqual(row_v2["rank_9seg_within_arm"], 3)
    self.assertAlmostEqual(row_v3["minmax_9seg"], 0.5)
    self.assertEqual(row_v3["rank_9seg_within_arm"], 2)

    top_9 = longitudinal_dialogue_jury.select_top_alternatives(res, "9seg")
    self.assertEqual(top_9["variation_id"].tolist(), ["v1"])
    top_7 = longitudinal_dialogue_jury.select_top_alternatives(res, "7seg")
    self.assertEqual(top_7["variation_id"].tolist(), ["v1"])
    top_ov = longitudinal_dialogue_jury.select_top_alternatives(res, "overall")
    self.assertEqual(top_ov["variation_id"].tolist(), ["v1"])

    with self.assertRaises(ValueError):
      longitudinal_dialogue_jury.select_top_alternatives(res, "invalid")

    with tempfile.TemporaryDirectory() as tmpdir:
      tmp_path = pathlib.Path(tmpdir)
      mat_csv = tmp_path / "matrix.csv"
      part_csv = tmp_path / "parts.csv"
      prop_csv = tmp_path / "props.csv"
      out_csv = tmp_path / "bridging.csv"
      top_csv = tmp_path / "top.csv"
      matrix_df.to_csv(mat_csv)
      parts_df.to_csv(part_csv, index=False)
      props_df.to_csv(prop_csv, index=False)

      longitudinal_dialogue_jury.main([
          "--mode",
          "score_bridging",
          "--approval_matrix_csv",
          str(mat_csv),
          "--participants_csv",
          str(part_csv),
          "--propositions_csv",
          str(prop_csv),
          "--output_csv",
          str(out_csv),
          "--top_output_csv",
          str(top_csv),
          "--segment_mode",
          "9seg",
      ])

      self.assertEqual(pd.read_csv(out_csv).shape[0], 3)
      self.assertEqual(pd.read_csv(top_csv)["variation_id"].tolist(), ["v1"])


if __name__ == "__main__":
  unittest.main()
