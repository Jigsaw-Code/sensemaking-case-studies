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

"""Tests for the pipeline config and the prompts that read it."""

import json
import os
import tempfile
import unittest

from panoramic_insights import insights_prompts


_CHATTANOOGA_CONFIG = os.path.join(
    os.path.dirname(insights_prompts.__file__), "config.json"
)

_SAMPLE_FILES = {
    "service_requests.csv": {"description": "Service request log."}
}


def _all_prompts(config):
  """Renders every prompt that reads the config."""
  return (
      insights_prompts.get_research_ideas_prompt(
          config, topic="Roads", proposal="Repave Main Street."
      ),
      insights_prompts.get_deep_research_prompt(config, "Ideas."),
      insights_prompts.get_file_agent_prompt(
          config, topic="Roads", proposal="Repave."
      ),
      insights_prompts.get_structured_insights_prompt(
          config, target_category="problem_sizing", research_output="Findings."
      ),
      insights_prompts.get_proposal_report_prompt(
          config,
          proposal="Repave Main Street.",
          insights=[{"category": "problem_sizing", "full_insight": "Text."}],
      ),
  )


class LoadConfigTest(unittest.TestCase):

  def test_missing_config_returns_an_empty_config(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      missing = os.path.join(tmp_dir, "config.json")
      config = insights_prompts.load_config(missing)
    self.assertEqual(config, insights_prompts.Config())

  def test_load_config_reads_the_given_path(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      path = os.path.join(tmp_dir, "config.json")
      with open(path, "w", encoding="utf-8") as f:
        json.dump({"additional_context": "State of Oklahoma."}, f)
      config = insights_prompts.load_config(path)
    self.assertEqual(
        config, insights_prompts.Config(additional_context="State of Oklahoma.")
    )

  def test_chattanooga_config_declares_every_section(self):
    config = insights_prompts.load_config(_CHATTANOOGA_CONFIG)
    self.assertTrue(config.additional_context)
    self.assertTrue(config.data_commons["place_dcid"].startswith("geoId/"))
    self.assertTrue(config.file_sources)
    for tool in config.tools.values():
      self.assertTrue(tool["api"].startswith("http"))
      self.assertTrue(tool["description"])

  def test_chattanooga_files_use_the_current_schema(self):
    config = insights_prompts.load_config(_CHATTANOOGA_CONFIG)
    for entry in config.file_sources.values():
      self.assertEqual(set(entry), {"description", "source_url"})
      self.assertTrue(entry["description"])
      self.assertNotIn("drive.google.com", entry["source_url"])


class FormattersTest(unittest.TestCase):

  def test_file_path_is_built_from_the_file_name(self):
    self.assertEqual(insights_prompts.file_path("a.csv"), "/data/a.csv")
    self.assertEqual(insights_prompts.file_path("/data/a.csv"), "/data/a.csv")
    self.assertEqual(
        insights_prompts.file_path("nested/dir/a.csv"), "/data/a.csv"
    )

  def test_file_descriptions_follow_config_order(self):
    files = {
        "b.csv": {"description": "B."},
        "a.csv": {"description": "A."},
    }
    text = insights_prompts.format_file_descriptions(files)
    self.assertEqual(text, "1. `/data/b.csv` - B.\n2. `/data/a.csv` - A.")

  def test_file_descriptions_are_empty_without_files(self):
    self.assertEqual(insights_prompts.format_file_descriptions({}), "")

  def test_format_tools_descriptions_lists_name_api_and_description(self):
    tools = {
        "crime_stats": {
            "api": "https://example.com/api/crime",
            "description": "Live crime statistics.",
        },
    }
    self.assertEqual(
        insights_prompts.format_tools_descriptions(tools),
        "1. `crime_stats` (https://example.com/api/crime) - Live crime"
        " statistics.",
    )
    self.assertEqual(insights_prompts.format_tools_descriptions({}), "")


class PromptsTest(unittest.TestCase):

  def test_additional_context_is_inserted_only_when_configured(self):
    for prompt in _all_prompts(insights_prompts.Config()):
      self.assertNotIn("ADDITIONAL CONTEXT", prompt)

    config = insights_prompts.Config(
        additional_context="Target jurisdiction: Oklahoma."
    )
    for prompt in _all_prompts(config):
      self.assertIn("ADDITIONAL CONTEXT:\nTarget jurisdiction: Oklahoma.", prompt)

  def test_prompts_omit_local_files_when_none_are_configured(self):
    config = insights_prompts.Config()
    ideas = insights_prompts.get_research_ideas_prompt(
        config, topic="Roads", proposal="Repave Main Street."
    )
    self.assertNotIn("/data/", ideas)
    self.assertNotIn("Local Data & Tool Investigation", ideas)
    self.assertIn("1. Problem Before Solution", ideas)
    self.assertIn("3. Precedents in Comparable Jurisdictions", ideas)

    insights = insights_prompts.get_structured_insights_prompt(
        config, target_category="problem_sizing", research_output="Findings."
    )
    self.assertNotIn("LOCAL FILES", insights)

  def test_prompts_list_local_files_when_configured(self):
    config = insights_prompts.Config(file_sources=_SAMPLE_FILES)
    line = "1. `/data/service_requests.csv` - Service request log."

    ideas = insights_prompts.get_research_ideas_prompt(
        config, topic="Roads", proposal="Repave Main Street."
    )
    self.assertIn(line, ideas)
    self.assertIn("2. Local Data & Tool Investigation", ideas)

    file_agent = insights_prompts.get_file_agent_prompt(
        config, topic="Roads", proposal="Repave."
    )
    self.assertIn(line, file_agent)

    insights = insights_prompts.get_structured_insights_prompt(
        config, target_category="problem_sizing", research_output="Findings."
    )
    self.assertIn("LOCAL FILES", insights)
    self.assertIn(line, insights)


if __name__ == "__main__":
  unittest.main()
