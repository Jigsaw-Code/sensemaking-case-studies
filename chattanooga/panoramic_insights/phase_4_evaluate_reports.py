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

"""Scores the final proposal reports against the configured report rubric.

Each report is shown to an LLM judge once, together with every question in
`report_rubric` from the pipeline config. The judge answers each question yes
or no with a one-sentence rationale. A question passes when the answer matches
its `pass_if` (`"yes"` unless the config says otherwise), and a report's score
is the share of questions it passes.

Example usage:
python3 -m panoramic_insights.phase_4_evaluate_reports \
  --reports_csv <phase_3_proposal_reports.csv> \
  --output_csv <phase_4_report_scores.csv> \
  --config panoramic_insights/config.json \
  --gemini_api_key <gemini_api_key>

Output csv has one row per report: `topic`, `proposal`, `score`, and for every
rubric question `<id>` (passed or not) and `<id>_rationale`.
"""

import argparse
import asyncio
import json
import os

import pandas as pd

from panoramic_insights import insights_prompts
from src.models import genai_model

_DEFAULT_CONFIG = os.path.join(os.path.dirname(__file__), "config.json")


def format_report(report: dict) -> str:
  """Renders a structured report as the plain text a reader sees.

  Args:
    report: One parsed `report_json` object.

  Returns:
    The report text: the proposal, each block's opening statement and
    supporting points, the participant quotes, and the references.
  """
  lines = [f"Proposal: {report.get('proposal', '')}"]
  for block_key, label in (
      ("problem_definition", "Problem definition"),
      ("recommendation", "Recommendation"),
  ):
    block = report.get(block_key, {})
    lines.append("")
    lines.append(f"## {label}")
    lines.append(f"TL;DR: {block.get('tldr', '')}")
    for item in block.get("insights", []):
      lines.append(f"[{item['category']}] {item['text_with_citations']}")
  if report.get("quotes"):
    lines.append("")
    lines.append("## Participant quotes")
    for quote in report["quotes"]:
      lines.append(f"- {quote}")
  if report.get("references"):
    lines.append("")
    lines.append("## References")
    for ref in report["references"]:
      lines.append(f"[{ref['id']}] {ref['title']} ({ref['url']})")
  return "\n".join(lines)


def score_report(report_rubric: list, answers: list[dict]) -> dict:
  """Scores one report from the judge's answers.

  Args:
    report_rubric: The configured rubric (`config.report_rubric`).
    answers: The judge's answers, each with an `id`, `answer`, and
      `rationale`.

  Returns:
    `score` (share of questions passed) plus `<id>` and `<id>_rationale` for
    every rubric question.

  Raises:
    ValueError: If the judge did not answer a rubric question.
  """
  answers_by_id = {}
  for answer in answers:
    answers_by_id[answer["id"]] = answer
  row = {}
  passed = 0
  for item in report_rubric:
    if item["id"] not in answers_by_id:
      raise ValueError(
          f"The judge did not answer rubric question {item['id']!r}."
      )
    answer = answers_by_id[item["id"]]
    question_passed = answer["answer"] == item.get("pass_if", "yes")
    if question_passed:
      passed += 1
    row[item["id"]] = question_passed
    row[f"{item['id']}_rationale"] = answer["rationale"]
  return {"score": passed / len(report_rubric), **row}


async def evaluate_reports(
    reports_df: pd.DataFrame,
    report_rubric: list,
    model: genai_model.GenaiModel,
    max_concurrent_calls: int | None = None,
) -> pd.DataFrame:
  """Scores every report with one judge call each.

  Args:
    reports_df: Reports frame with `topic`, `proposal`, and `report_json`.
    report_rubric: The configured rubric (`config.report_rubric`).
    model: The Gemini wrapper used to call the judge.
    max_concurrent_calls: Ceiling on in-flight calls.

  Returns:
    One row per report, as described in the module docstring.

  Raises:
    RuntimeError: If a judge call failed.
  """
  prompt_objs = []
  for index, row in reports_df.reset_index(drop=True).iterrows():
    report = json.loads(row["report_json"])
    prompt_objs.append({
        "prompt": insights_prompts.get_report_evaluation_prompt(
            report_rubric, format_report(report)
        ),
        "response_schema": insights_prompts.RubricAnswers.model_json_schema(),
        "report_index": index,
    })
  response_df = await insights_prompts.generate_text_in_parallel(
      model, prompt_objs, max_concurrent_calls=max_concurrent_calls
  )

  answers_by_index = {}
  for _, response in response_df.iterrows():
    result = response["result"]
    if isinstance(result, dict) and "error" in result:
      raise RuntimeError(
          f"Judge call for report {response['report_index']} failed:"
          f" {result['error']}"
      )
    answers_by_index[response["report_index"]] = json.loads(result)["answers"]

  rows = []
  for index, row in reports_df.reset_index(drop=True).iterrows():
    scores = score_report(report_rubric, answers_by_index[index])
    rows.append({"topic": row["topic"], "proposal": row["proposal"], **scores})
  return pd.DataFrame(rows)


async def main(args):
  config = insights_prompts.load_config(args.config)
  if not config.report_rubric:
    raise ValueError(
        "No `report_rubric` configured in the pipeline config. Add it to the"
        " config or skip this phase."
    )
  model = genai_model.GenaiModel(
      model_name=args.model_name,
      gemini_api_key=args.gemini_api_key,
  )
  reports_df = pd.read_csv(args.reports_csv)
  scores_df = await evaluate_reports(
      reports_df,
      config.report_rubric,
      model,
      max_concurrent_calls=args.concurrency,
  )
  scores_df.to_csv(args.output_csv, index=False)
  print(
      f"Scored {len(scores_df)} reports (mean score"
      f" {scores_df['score'].mean():.2f}). Output written to {args.output_csv}"
  )


def get_args(argv: list[str] | None = None):
  """Parses command-line arguments."""
  parser = argparse.ArgumentParser(
      description="Scores proposal reports against the configured report rubric."
  )
  parser.add_argument(
      "--reports_csv", required=True, help="Phase 3 proposal reports CSV."
  )
  parser.add_argument(
      "--output_csv", required=True, help="Path to save the report scores."
  )
  parser.add_argument(
      "--config",
      default=_DEFAULT_CONFIG,
      help=(
          "Path to the pipeline config JSON. Default: config.json next to"
          " this script."
      ),
  )
  parser.add_argument(
      "--gemini_api_key",
      required=False,
      default=os.environ.get("GEMINI_API_KEY", ""),
      help="Google AI Studio API Key.",
  )
  parser.add_argument(
      "--model_name",
      type=str,
      default="gemini-3.8-flash",
      help="The name of the judge model. Default: gemini-3.8-flash.",
  )
  parser.add_argument(
      "--concurrency",
      type=int,
      default=None,
      help="Maximum number of concurrent judge calls.",
  )
  return parser.parse_args(argv)


if __name__ == "__main__":
  asyncio.run(main(get_args()))
