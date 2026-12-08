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

"""Unit tests for goal_categorizer."""

import asyncio
from collections.abc import Mapping
import json
import pathlib
import tempfile
from typing import Any
import unittest
from unittest import mock

import pandas as pd

from predictive_agreement import goal_categorizer
from src.models import fake_base_model
from src.models import model_factory


class _FakeModel(fake_base_model.FakeBaseModel):
  """Deterministic FakeBaseModel stub routing canned JSON responses."""

  def __init__(self, responses_by_substring: Mapping[str, dict[str, Any]]):
    super().__init__()
    self._responses_by_substring = dict(responses_by_substring)

  async def generate_content(
      self,
      prompt: str,
      run_name: str,
      temperature: float = 0.0,
      system_prompt: str | None = None,
      response_mime_type: str | None = None,
      response_schema: dict[str, Any] | None = None,
      **kwargs: Any,
  ) -> dict[str, Any]:
    del kwargs
    self.calls.append({
        "prompt": prompt,
        "run_name": run_name,
        "temperature": temperature,
        "system_prompt": system_prompt,
        "response_mime_type": response_mime_type,
        "response_schema": response_schema,
    })
    for key, payload in self._responses_by_substring.items():
      if key in prompt:
        return payload
    raise AssertionError(f"Unexpected prompt: {prompt}")


class GoalCategorizerTest(unittest.TestCase):
  """Tests for goal_categorizer classification and partitioning."""

  def test_classify_proposition_sends_constrained_schema_and_parses_json(self):
    fake_model = _FakeModel({
        "Improve transit": {
            "text": json.dumps({"category": "Transportation"}),
            "error": None,
        },
    })

    category = asyncio.run(
        goal_categorizer.classify_proposition(
            fake_model, "Mobility", "Improve transit reliability."
        )
    )

    self.assertEqual(category, "Transportation")
    self.assertEqual(len(fake_model.calls), 1)
    call = fake_model.calls[0]
    self.assertEqual(call["temperature"], 0.0)
    self.assertEqual(call["system_prompt"], goal_categorizer.SYSTEM_INSTRUCTION)
    self.assertEqual(call["response_mime_type"], "application/json")
    self.assertEqual(
        call["response_schema"], goal_categorizer.GOAL_CLASSIFICATION_SCHEMA
    )

  def test_classify_proposition_raises_on_model_error_or_bad_output(self):
    error_model = _FakeModel({"err": {"text": "", "error": "quota exceeded"}})
    with self.assertRaises(RuntimeError):
      asyncio.run(
          goal_categorizer.classify_proposition(error_model, "T", "err")
      )

    bad_json_model = _FakeModel({"bad": {"text": "not json", "error": None}})
    with self.assertRaises(ValueError):
      asyncio.run(
          goal_categorizer.classify_proposition(bad_json_model, "T", "bad")
      )

    unknown_cat_model = _FakeModel({
        "unk": {
            "text": json.dumps({"category": "Housing"}),
            "error": None,
        },
    })
    with self.assertRaises(ValueError):
      asyncio.run(
          goal_categorizer.classify_proposition(unknown_cat_model, "T", "unk")
      )

  def test_categorize_goals_dataframe_does_not_mutate_input(self):
    input_df = pd.DataFrame([
        {"topic": "Mobility", "proposition": "Improve neighborhood transit."},
        {"topic": "Parks", "proposition": "Maintain neighborhood parks."},
        {"topic": "Shared", "proposition": "Connect parks and transit hubs."},
    ])
    fake_model = _FakeModel({
        "neighborhood transit": {
            "text": json.dumps({"category": "Transportation"}),
            "error": None,
        },
        "neighborhood parks": {
            "text": json.dumps({"category": "Parks"}),
            "error": None,
        },
        "parks and transit": {
            "text": json.dumps({"category": "Both"}),
            "error": None,
        },
    })

    result_df = asyncio.run(
        goal_categorizer.categorize_goals_dataframe(
            input_df, fake_model, max_concurrent_calls=2
        )
    )

    self.assertNotIn("category", input_df.columns)
    self.assertEqual(
        result_df["category"].tolist(),
        ["Transportation", "Parks", "Both"],
    )

  def test_categorize_goals_dataframe_raises_on_missing_columns(self):
    fake_model = _FakeModel({})
    with self.assertRaises(ValueError):
      asyncio.run(
          goal_categorizer.categorize_goals_dataframe(
              pd.DataFrame([{"topic": "Mobility"}]), fake_model
          )
      )

  def test_main_writes_categorized_csv_and_partitions(self):
    input_df = pd.DataFrame([
        {"raw_topic": "Mobility", "goal_text": "Improve bus stops."},
        {"raw_topic": "Parks", "goal_text": "Maintain park restrooms."},
        {"raw_topic": "Shared", "goal_text": "Connect parks to transit."},
    ])
    fake_model = _FakeModel({
        "bus stops": {
            "text": json.dumps({"category": "Transportation"}),
            "error": None,
        },
        "restrooms": {
            "text": json.dumps({"category": "Parks"}),
            "error": None,
        },
        "parks to transit": {
            "text": json.dumps({"category": "Both"}),
            "error": None,
        },
    })

    with tempfile.TemporaryDirectory() as tmpdir:
      tmp_path = pathlib.Path(tmpdir)
      in_csv = tmp_path / "candidates.csv"
      out_csv = tmp_path / "categorized.csv"
      part_dir = tmp_path / "partitions"
      input_df.to_csv(in_csv, index=False)

      with mock.patch.object(
          model_factory, "get_model", return_value=fake_model
      ) as mock_get_model:
        goal_categorizer.main([
            "--input_csv",
            str(in_csv),
            "--output_csv",
            str(out_csv),
            "--topic_column",
            "raw_topic",
            "--proposition_column",
            "goal_text",
            "--partition_dir",
            str(part_dir),
            "--max_concurrent_calls",
            "2",
        ])

      mock_get_model.assert_called_once_with(
          model_name=goal_categorizer.DEFAULT_MODEL_NAME,
          gemini_api_key=None,
      )
      out_df = pd.read_csv(out_csv)
      self.assertEqual(
          out_df["category"].tolist(),
          ["Transportation", "Parks", "Both"],
      )
      for category in goal_categorizer.CANONICAL_CATEGORIES:
        part_df = pd.read_csv(part_dir / f"candidates_{category.lower()}.csv")
        self.assertEqual(part_df.shape[0], 1)
        self.assertEqual(part_df["category"].iloc[0], category)


if __name__ == "__main__":
  unittest.main()
