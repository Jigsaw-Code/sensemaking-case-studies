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

"""Constrained-decoding goal categorizer for Chattanooga Phase 1 propositions.

Classifies extracted civic goal propositions into one of three canonical
domains:
- 'Transportation': Mobility and transportation infrastructure.
- 'Parks': Public parks, recreation facilities, and green spaces.
- 'Both': Cross-cutting civic goals spanning both transportation and parks.
"""

import argparse
import asyncio
from collections.abc import Sequence
import json
import logging
import pathlib
from typing import Any

import pandas as pd

from src import runner_utils
from src.models import base_model
from src.models import model_factory

CANONICAL_CATEGORIES: tuple[str, ...] = ("Transportation", "Parks", "Both")
DEFAULT_MODEL_NAME = "gemini-3.5-flash-lite"
DEFAULT_MAX_CONCURRENT_CALLS = 10

# TODO: Fill with domain-specific category definitions for classification.
SYSTEM_INSTRUCTION = (
    "You are an expert civic infrastructure classifier.\n"
    "Your task is to classify a civic goal proposition into exactly one of"
    " three canonical categories:\n"
    "1. 'Transportation': Focuses on mobility and transportation"
    " infrastructure.\n"
    "2. 'Parks': Focuses on public parks, recreation, and green spaces.\n"
    "3. 'Both': Focuses on cross-cutting civic goals spanning both"
    " transportation and parks.\n"
)

GOAL_CLASSIFICATION_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "category": {
            "type": "STRING",
            "enum": list(CANONICAL_CATEGORIES),
        },
    },
    "required": ["category"],
}


async def classify_proposition(
    model: base_model.BaseModel,
    topic: str,
    proposition: str,
) -> str:
  """Classifies one goal proposition using constrained JSON decoding.

  Args:
    model: Polymorphic `BaseModel` instance used for classification.
    topic: Raw topic label associated with the proposition.
    proposition: Goal proposition text to classify.

  Returns:
    One of `CANONICAL_CATEGORIES` (`Transportation`, `Parks`, or `Both`).

  Raises:
    RuntimeError: If the model returns an error or empty response payload.
    ValueError: If the response is not valid JSON or returns an unknown
      category.
  """
  prompt = f"Topic: {topic}\nProposition: {proposition}"
  response = await model.generate_content(
      prompt=prompt,
      run_name="goal_categorization",
      temperature=0.0,
      system_prompt=SYSTEM_INSTRUCTION,
      response_mime_type="application/json",
      response_schema=GOAL_CLASSIFICATION_SCHEMA,
  )
  if not response or response.get("error"):
    error_detail = response.get("error") if response else "empty response"
    raise RuntimeError(f"Goal classification failed: {error_detail}")

  raw_text = response.get("text", "")
  try:
    payload = json.loads(raw_text)
  except json.JSONDecodeError as exc:
    raise ValueError(
        f"Model returned invalid JSON for goal classification: {raw_text!r}"
    ) from exc

  category = payload.get("category") if isinstance(payload, dict) else None
  if category not in CANONICAL_CATEGORIES:
    raise ValueError(
        f"Unexpected category {category!r}; expected one of"
        f" {CANONICAL_CATEGORIES}."
    )
  return category


async def categorize_goals_dataframe(
    df: pd.DataFrame,
    model: base_model.BaseModel,
    topic_col: str = "topic",
    prop_col: str = "proposition",
    max_concurrent_calls: int = DEFAULT_MAX_CONCURRENT_CALLS,
) -> pd.DataFrame:
  """Classifies every row in `df` without mutating the input DataFrame.

  Args:
    df: Input DataFrame containing topic and proposition text columns.
    model: Polymorphic `BaseModel` instance used for classification.
    topic_col: Column containing raw topic names.
    prop_col: Column containing goal proposition texts.
    max_concurrent_calls: Maximum concurrent model requests (>= 1).

  Returns:
    A copy of `df` with an added `category` column.

  Raises:
    ValueError: If required columns are missing or `max_concurrent_calls < 1`.
  """
  missing_cols = [col for col in (topic_col, prop_col) if col not in df.columns]
  if missing_cols:
    raise ValueError(f"Missing required columns in input CSV: {missing_cols}")

  concurrency = base_model.validate_max_concurrent_calls(max_concurrent_calls)
  semaphore = asyncio.Semaphore(concurrency)

  async def _classify_row(topic_text: str, prop_text: str) -> str:
    async with semaphore:
      return await classify_proposition(model, topic_text, prop_text)

  tasks = [
      _classify_row(
          "" if pd.isna(raw_topic) else str(raw_topic),
          "" if pd.isna(raw_prop) else str(raw_prop),
      )
      for raw_topic, raw_prop in df[[topic_col, prop_col]].itertuples(
          index=False, name=None
      )
  ]
  categories = await asyncio.gather(*tasks)

  df_out = df.copy()
  df_out["category"] = list(categories)
  return df_out


def write_category_partitions(
    df: pd.DataFrame,
    partition_dir: str | pathlib.Path,
) -> dict[str, pathlib.Path]:
  """Writes per-category CSV partitions for `Transportation`, `Parks`, `Both`.

  Args:
    df: Categorized DataFrame containing a `category` column.
    partition_dir: Target directory for partition CSV files.

  Returns:
    Mapping from category name to written partition CSV path.
  """
  out_dir = pathlib.Path(partition_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  written: dict[str, pathlib.Path] = {}
  for category in CANONICAL_CATEGORIES:
    subset = df[df["category"] == category]
    part_path = out_dir / f"candidates_{category.lower()}.csv"
    subset.to_csv(part_path, index=False)
    written[category] = part_path
    logging.info(
        "Saved %s partition (%d items) to %s.",
        category,
        subset.shape[0],
        part_path,
    )
  return written


def main(argv: Sequence[str] | None = None) -> None:
  """CLI entry point for categorizing Chattanooga Phase 1 goal propositions."""
  parser = argparse.ArgumentParser(
      description="Classify civic goals using constrained LLM decoding."
  )
  parser.add_argument(
      "--input_csv",
      required=True,
      help="Path to candidate goals CSV with topic and proposition columns.",
  )
  parser.add_argument(
      "--output_csv",
      required=True,
      help="Path to write the categorized candidate goals CSV.",
  )
  parser.add_argument(
      "--topic_column",
      default="topic",
      help="Column name for the raw topic string.",
  )
  parser.add_argument(
      "--proposition_column",
      default="proposition",
      help="Column name for the proposition text.",
  )
  parser.add_argument(
      "--model_name",
      default=DEFAULT_MODEL_NAME,
      help="Model name passed to model_factory.get_model().",
  )
  parser.add_argument(
      "--gemini_api_key",
      default=None,
      help="Optional Gemini API key override.",
  )
  parser.add_argument(
      "--partition_dir",
      default=None,
      help=(
          "Optional directory to write candidates_transportation.csv,"
          " candidates_parks.csv, and candidates_both.csv."
      ),
  )
  parser.add_argument(
      "--max_concurrent_calls",
      type=runner_utils.max_concurrent_calls_arg,
      default=DEFAULT_MAX_CONCURRENT_CALLS,
      help="Maximum concurrent LLM calls (>= 1).",
  )
  args = parser.parse_args(argv)

  logging.basicConfig(
      level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
  )
  model = model_factory.get_model(
      model_name=args.model_name,
      gemini_api_key=args.gemini_api_key,
  )
  df = pd.read_csv(args.input_csv)
  logging.info(
      "Categorizing %d goals using model %s.", df.shape[0], args.model_name
  )

  df_categorized = asyncio.run(
      categorize_goals_dataframe(
          df,
          model,
          topic_col=args.topic_column,
          prop_col=args.proposition_column,
          max_concurrent_calls=args.max_concurrent_calls,
      )
  )

  out_path = pathlib.Path(args.output_csv)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  df_categorized.to_csv(out_path, index=False)
  logging.info("Saved categorized goals to %s.", out_path)
  counts = df_categorized["category"].value_counts().to_dict()
  logging.info("Category distribution: %s", counts)

  if args.partition_dir:
    write_category_partitions(df_categorized, args.partition_dir)


if __name__ == "__main__":
  main()
