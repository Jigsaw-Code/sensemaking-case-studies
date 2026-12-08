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

"""Unit tests for csv_qa_formatter."""

import pathlib
import tempfile
import unittest

import pandas as pd

from predictive_agreement import csv_qa_formatter


class FormatQaRowTest(unittest.TestCase):
  """Tests for csv_qa_formatter.format_qa_row."""

  def test_formats_hardcoded_and_followup_questions_skipping_blank_answers(
      self,
  ):
    row = pd.Series({
        "base1_answer": "  Better neighborhood access near schools.  ",
        "followup1_question": "Which areas need it most?",
        "followup1_answer": "Main Street and Broad Street.",
        "base2_answer": "",
        "followup2_question": "Any other priorities?",
        "followup2_answer": None,
    })

    formatted = csv_qa_formatter.format_qa_row(
        row,
        csv_qa_formatter.DEFAULT_QUESTION_COLS,
        csv_qa_formatter.DEFAULT_ANSWER_COLS,
        include_rankings=False,
    )

    self.assertIn(csv_qa_formatter.HARDCODED_QUESTIONS["_Q1_"], formatted)
    self.assertIn("Better neighborhood access near schools.", formatted)
    self.assertIn("Which areas need it most?", formatted)
    self.assertIn("Main Street and Broad Street.", formatted)
    self.assertNotIn(csv_qa_formatter.HARDCODED_QUESTIONS["_Q2_"], formatted)
    self.assertNotIn("Any other priorities?", formatted)

  def test_includes_rankings_sorted_ascending_and_skips_invalid_values(self):
    # TODO: Populate RANK_LABELS keys once unredacted.
    row = pd.Series({
        "base1_answer": "More neighborhood parks.",
        "rank_priority_1": "1",
        "rank_priority_3": 3.0,
        "rank_priority_2": "2",
        "rank_priority_4": "not_a_number",
    })

    formatted = csv_qa_formatter.format_qa_row(
        row,
        ("_Q1_",),
        ("base1_answer",),
        include_rankings=True,
    )

    rank1 = f"Rank #1: {csv_qa_formatter.RANK_LABELS['rank_priority_1']}"
    rank2 = f"Rank #2: {csv_qa_formatter.RANK_LABELS['rank_priority_2']}"
    rank3 = f"Rank #3: {csv_qa_formatter.RANK_LABELS['rank_priority_3']}"
    self.assertIn(rank1, formatted)
    self.assertIn(rank2, formatted)
    self.assertIn(rank3, formatted)
    self.assertLess(formatted.index(rank1), formatted.index(rank2))
    self.assertLess(formatted.index(rank2), formatted.index(rank3))
    self.assertNotIn(csv_qa_formatter.RANK_LABELS["rank_priority_4"], formatted)


class ProcessCsvTest(unittest.TestCase):
  """Tests for csv_qa_formatter.process_csv and CLI execution."""

  def test_filters_content_flags_renames_user_id_and_emits_three_cohorts(self):
    raw_df = pd.DataFrame([
        {
            "user_id": "u1",
            "content_flag": "",
            "base1_answer": "Improve street safety first.",
            "followup1_question": "Why?",
            "followup1_answer": "Better daily commutes.",
            "base2_answer": "Improve neighborhood parks.",
            "followup2_question": "Where?",
            "followup2_answer": "East Chattanooga.",
            "rank_priority_3": 1,
            "rank_priority_1": 2,
        },
        {
            "user_id": "u2",
            "content_flag": "   ",
            "base1_answer": "Expand bus frequency.",
            "followup1_question": "",
            "followup1_answer": "",
            "base2_answer": "",
            "followup2_question": "",
            "followup2_answer": "",
            "rank_priority_3": None,
            "rank_priority_1": None,
        },
        {
            "user_id": "u3",
            "content_flag": "spam",
            "base1_answer": "Should be filtered out.",
            "followup1_question": "",
            "followup1_answer": "",
            "base2_answer": "",
            "followup2_question": "",
            "followup2_answer": "",
            "rank_priority_3": 1,
            "rank_priority_1": 2,
        },
    ])

    with tempfile.TemporaryDirectory() as tmpdir:
      tmp_path = pathlib.Path(tmpdir)
      in_csv = tmp_path / "raw.csv"
      out_dir = tmp_path / "out"
      raw_df.to_csv(in_csv, index=False)

      csv_qa_formatter.main([
          "--input_csv",
          str(in_csv),
          "--output_dir",
          str(out_dir),
      ])

      dialogue_df = pd.read_csv(
          out_dir / csv_qa_formatter.DIALOGUE_ONLY_FILENAME
      )
      with_rank_df = pd.read_csv(
          out_dir / csv_qa_formatter.WITH_RANKINGS_FILENAME
      )
      cohort_df = pd.read_csv(
          out_dir / csv_qa_formatter.RANKING_COHORT_FILENAME
      )

      self.assertCountEqual(
          dialogue_df["participant_id"].tolist(), ["u1", "u2"]
      )
      self.assertNotIn(
          "Rank #1:",
          dialogue_df.loc[
              dialogue_df["participant_id"] == "u1", "survey_text"
          ].iloc[0],
      )
      self.assertIn(
          "Rank #1:",
          with_rank_df.loc[
              with_rank_df["participant_id"] == "u1", "survey_text"
          ].iloc[0],
      )
      self.assertEqual(cohort_df["participant_id"].tolist(), ["u1"])

  def test_renames_id_column_and_omits_ranking_cohort_when_no_rank_cols(self):
    raw_df = pd.DataFrame([{"id": "p1", "base1_answer": "Keep parks clean."}])

    with tempfile.TemporaryDirectory() as tmpdir:
      tmp_path = pathlib.Path(tmpdir)
      in_csv = tmp_path / "no_ranks.csv"
      out_dir = tmp_path / "out"
      raw_df.to_csv(in_csv, index=False)

      written = csv_qa_formatter.process_csv(
          input_csv=in_csv,
          output_dir=out_dir,
          question_cols=("_Q1_",),
          answer_cols=("base1_answer",),
      )

      self.assertNotIn("ranking_cohort", written)
      self.assertFalse(
          (out_dir / csv_qa_formatter.RANKING_COHORT_FILENAME).exists()
      )
      out_df = pd.read_csv(written["dialogue_only"])
      self.assertEqual(out_df["participant_id"].tolist(), ["p1"])

  def test_mismatched_question_and_answer_columns_raises_value_error(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      with self.assertRaises(ValueError):
        csv_qa_formatter.process_csv(
            input_csv=pathlib.Path(tmpdir) / "unused.csv",
            output_dir=tmpdir,
            question_cols=("_Q1_", "_Q2_"),
            answer_cols=("base1_answer",),
        )


if __name__ == "__main__":
  unittest.main()
