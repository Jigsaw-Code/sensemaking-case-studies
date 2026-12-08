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

"""Tests for phase_4_evaluate_reports."""

import asyncio
import json
import unittest
from unittest import mock

import pandas as pd

from panoramic_insights import phase_4_evaluate_reports

_RUBRIC = [
    {"id": "usefulness", "section": "all", "question": "Is it useful?"},
    {
        "id": "cohesion",
        "section": "all",
        "question": "Is anything out of place?",
        "pass_if": "no",
    },
]

_REPORT = {
    "proposal": "Repave Main Street.",
    "problem_definition": {
        "tldr": "Main Street is in poor shape.",
        "insights": [
            {
                "category": "problem_sizing",
                "text_with_citations": "Half of it.[^1]",
            }
        ],
    },
    "recommendation": {
        "tldr": "Repave it.",
        "insights": [
            {"category": "cost_estimate", "text_with_citations": "$2M.[^1]"}
        ],
    },
    "quotes": ["The potholes are terrible."],
    "references": [{"id": 1, "title": "Audit", "url": "https://example.com/a"}],
}


class FormatReportTest(unittest.TestCase):

  def test_report_text_has_every_part_a_reader_sees(self):
    text = phase_4_evaluate_reports.format_report(_REPORT)
    self.assertIn("Proposal: Repave Main Street.", text)
    self.assertIn("TL;DR: Main Street is in poor shape.", text)
    self.assertIn("[problem_sizing] Half of it.[^1]", text)
    self.assertIn("[cost_estimate] $2M.[^1]", text)
    self.assertIn("- The potholes are terrible.", text)
    self.assertIn("[1] Audit (https://example.com/a)", text)


class ScoreReportTest(unittest.TestCase):

  def test_pass_if_decides_which_answer_passes(self):
    scores = phase_4_evaluate_reports.score_report(
        _RUBRIC,
        [
            {"id": "usefulness", "answer": "yes", "rationale": "Clear."},
            {"id": "cohesion", "answer": "no", "rationale": "All relevant."},
        ],
    )
    self.assertEqual(scores["score"], 1.0)
    self.assertTrue(scores["usefulness"])
    self.assertTrue(scores["cohesion"])
    self.assertEqual(scores["cohesion_rationale"], "All relevant.")

  def test_score_is_the_share_of_questions_passed(self):
    scores = phase_4_evaluate_reports.score_report(
        _RUBRIC,
        [
            {"id": "usefulness", "answer": "yes", "rationale": "Clear."},
            {"id": "cohesion", "answer": "yes", "rationale": "One is off."},
        ],
    )
    self.assertEqual(scores["score"], 0.5)
    self.assertFalse(scores["cohesion"])

  def test_unanswered_question_is_an_error(self):
    with self.assertRaises(ValueError):
      phase_4_evaluate_reports.score_report(
          _RUBRIC, [{"id": "usefulness", "answer": "yes", "rationale": "x"}]
      )


class EvaluateReportsTest(unittest.TestCase):

  def test_one_judge_call_per_report(self):
    reports_df = pd.DataFrame([{
        "topic": "Roads",
        "proposal": "Repave Main Street.",
        "report_json": json.dumps(_REPORT),
    }])
    answers = {
        "answers": [
            {"id": "usefulness", "answer": "yes", "rationale": "Clear."},
            {"id": "cohesion", "answer": "no", "rationale": "All relevant."},
        ]
    }

    async def fake_generate(model, prompt_objs, max_concurrent_calls=None):
      del model, max_concurrent_calls
      self.assertEqual(len(prompt_objs), 1)
      self.assertIn("[cohesion] (section: all)", prompt_objs[0]["prompt"])
      self.assertIn("Repave Main Street.", prompt_objs[0]["prompt"])
      return pd.DataFrame([{
          "report_index": prompt_objs[0]["report_index"],
          "result": json.dumps(answers),
      }])

    with mock.patch.object(
        phase_4_evaluate_reports.insights_prompts,
        "generate_text_in_parallel",
        side_effect=fake_generate,
    ):
      scores_df = asyncio.run(
          phase_4_evaluate_reports.evaluate_reports(
              reports_df, _RUBRIC, model=None
          )
      )
    self.assertEqual(list(scores_df["proposal"]), ["Repave Main Street."])
    self.assertEqual(list(scores_df["score"]), [1.0])


if __name__ == "__main__":
  unittest.main()
