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

"""Formats Chattanooga Phase 1 survey exports for downstream sensemaking.

Converts raw free-response survey CSVs into structured `<question>`/`<answer>`
transcripts (`survey_text`), filtering moderation-flagged rows and emitting
separate CSV cohorts for categorization, goal generation, and simulated juries.

Example usage:
  python3 -m predictive_agreement.csv_qa_formatter \\
    --input_csv /path/to/raw_survey.csv \\
    --output_dir /path/to/output_dir
"""

import argparse
from collections.abc import Sequence
import logging
import pathlib

import pandas as pd

DEFAULT_QUESTION_COLS: tuple[str, ...] = (
    "_Q1_",
    "followup1_question",
    "_Q2_",
    "followup2_question",
)
DEFAULT_ANSWER_COLS: tuple[str, ...] = (
    "base1_answer",
    "followup1_answer",
    "base2_answer",
    "followup2_answer",
)

DIALOGUE_ONLY_FILENAME = "chattanooga_processed.csv"
WITH_RANKINGS_FILENAME = "chattanooga_processed_with_rankings.csv"
RANKING_COHORT_FILENAME = "chattanooga_ranking_cohort.csv"

# Base prompt texts are identical for every row and omitted from raw exports.
# TODO: Fill with base survey question keys -> prompt texts.
HARDCODED_QUESTIONS: dict[str, str] = {}

# TODO: Fill with priority ranking column names -> display descriptions.
RANK_LABELS: dict[str, str] = {}

# TODO: Fill with the ranking question header text.
_RANKING_QUESTION_HEADER = ""


def format_qa_row(
    row: pd.Series,
    question_cols: Sequence[str],
    answer_cols: Sequence[str],
    include_rankings: bool = False,
) -> str:
  """Formats one survey row into XML-tagged question and answer blocks.

  Args:
    row: A single participant row from the raw survey DataFrame.
    question_cols: Column names or hardcoded question keys for prompts.
    answer_cols: Column names containing participant answers, aligned with
      `question_cols`.
    include_rankings: Whether to append ranked priority items from `RANK_LABELS`
      when present.

  Returns:
    A newline-separated string of `<question>`/`<answer>` blocks.
  """
  blocks: list[str] = []
  for q_col, a_col in zip(question_cols, answer_cols):
    raw_answer = row.get(a_col)
    if pd.isna(raw_answer):
      continue
    answer_text = str(raw_answer).strip()
    if not answer_text:
      continue
    if q_col in HARDCODED_QUESTIONS:
      question_text = HARDCODED_QUESTIONS[q_col]
    else:
      raw_question = row.get(q_col)
      question_text = "" if pd.isna(raw_question) else str(raw_question).strip()
    blocks.append(
        f"<question>\n{question_text}\n</question>\n"
        f"<answer>\n{answer_text}\n</answer>"
    )

  if include_rankings:
    ranked_items: list[tuple[int, str]] = []
    for rank_col, rank_label in RANK_LABELS.items():
      if rank_col not in row.index or pd.isna(row[rank_col]):
        continue
      try:
        # Parse via float so float-formatted CSV ranks ("1.0") convert cleanly.
        rank_value = int(float(row[rank_col]))
      except (TypeError, ValueError):
        logging.warning(
            "Skipping non-numeric rank value %r in column %s.",
            row[rank_col],
            rank_col,
        )
        continue
      ranked_items.append((rank_value, rank_label))
    if ranked_items:
      ranked_items.sort(key=lambda item: item[0])
      ranks_text = "\n".join(
          f"Rank #{rank}: {label}" for rank, label in ranked_items
      )
      blocks.append(
          f"<question>\n{_RANKING_QUESTION_HEADER}\n</question>\n"
          f"<answer>\n{ranks_text}\n</answer>"
      )

  return "\n\n".join(blocks)


def process_csv(
    input_csv: str | pathlib.Path,
    output_dir: str | pathlib.Path,
    question_cols: Sequence[str] = DEFAULT_QUESTION_COLS,
    answer_cols: Sequence[str] = DEFAULT_ANSWER_COLS,
) -> dict[str, pathlib.Path]:
  """Formats raw Chattanooga survey responses and writes cohort CSVs.

  Writes up to three files into `output_dir`:
  - `chattanooga_processed.csv`: Dialogue-only `survey_text` for categorization.
  - `chattanooga_processed_with_rankings.csv`: Dialogue plus ranking summary.
  - `chattanooga_ranking_cohort.csv`: Subset of participants who submitted at
    least one ranking response (written only when ranking columns exist).

  Args:
    input_csv: Path to the raw survey CSV export.
    output_dir: Directory where processed cohort CSVs will be written.
    question_cols: Ordered question keys or column names.
    answer_cols: Ordered answer column names matching `question_cols`.

  Returns:
    Mapping of cohort name (`dialogue_only`, `with_rankings`, and optionally
    `ranking_cohort`) to its written CSV path.

  Raises:
    ValueError: If `question_cols` and `answer_cols` are empty or have unequal
      lengths.
  """
  if not question_cols or len(question_cols) != len(answer_cols):
    raise ValueError(
        "question_cols and answer_cols must be non-empty and the same length."
    )

  df = pd.read_csv(input_csv, low_memory=False)

  if "participant_id" not in df.columns:
    if "user_id" in df.columns:
      df.rename(columns={"user_id": "participant_id"}, inplace=True)
    elif "id" in df.columns:
      df.rename(columns={"id": "participant_id"}, inplace=True)

  if "content_flag" in df.columns:
    initial_count = df.shape[0]
    mask_ok = df["content_flag"].fillna("").astype(str).str.strip().eq("")
    df = df[mask_ok]
    dropped_count = initial_count - df.shape[0]
    logging.info(
        "Filtered out %d rows flagged in 'content_flag'.", dropped_count
    )

  out_dir = pathlib.Path(output_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  written_paths: dict[str, pathlib.Path] = {}

  # Emit dialogue-only transcripts for Stage 2 categorization.
  df_no_rank = df.copy()
  df_no_rank["survey_text"] = df_no_rank.apply(
      lambda r: format_qa_row(
          r, question_cols, answer_cols, include_rankings=False
      ),
      axis=1,
  )
  out_no_rank = out_dir / DIALOGUE_ONLY_FILENAME
  df_no_rank.to_csv(out_no_rank, index=False)
  written_paths["dialogue_only"] = out_no_rank
  logging.info(
      "Saved %d dialogue-only personas to %s.", df_no_rank.shape[0], out_no_rank
  )

  # Emit dialogue + rankings transcripts for goal generation.
  df_with_rank = df.copy()
  df_with_rank["survey_text"] = df_with_rank.apply(
      lambda r: format_qa_row(
          r, question_cols, answer_cols, include_rankings=True
      ),
      axis=1,
  )
  out_with_rank = out_dir / WITH_RANKINGS_FILENAME
  df_with_rank.to_csv(out_with_rank, index=False)
  written_paths["with_rankings"] = out_with_rank
  logging.info(
      "Saved %d dialogue-and-rankings personas to %s.",
      df_with_rank.shape[0],
      out_with_rank,
  )

  # Emit ranking-only cohort when ranking columns are present.
  present_rank_cols = [col for col in RANK_LABELS if col in df.columns]
  if present_rank_cols:
    has_ranking = df_with_rank[present_rank_cols].notna().any(axis=1)
    df_ranking_cohort = df_with_rank[has_ranking]
    out_cohort = out_dir / RANKING_COHORT_FILENAME
    df_ranking_cohort.to_csv(out_cohort, index=False)
    written_paths["ranking_cohort"] = out_cohort
    logging.info(
        "Saved %d ranking cohort personas to %s.",
        df_ranking_cohort.shape[0],
        out_cohort,
    )

  return written_paths


def main(argv: Sequence[str] | None = None) -> None:
  """CLI entry point for formatting Chattanooga Phase 1 survey exports."""
  parser = argparse.ArgumentParser(
      description="Format Chattanooga Phase 1 survey CSV columns into Q&A text."
  )
  parser.add_argument(
      "--input_csv",
      required=True,
      help="Path to the raw survey CSV export.",
  )
  parser.add_argument(
      "--output_dir",
      required=True,
      help="Directory where processed cohort CSV files will be written.",
  )
  parser.add_argument(
      "--question_cols",
      default=",".join(DEFAULT_QUESTION_COLS),
      help="Comma-separated question keys or column names.",
  )
  parser.add_argument(
      "--answer_cols",
      default=",".join(DEFAULT_ANSWER_COLS),
      help="Comma-separated answer column names matching --question_cols.",
  )
  args = parser.parse_args(argv)

  logging.basicConfig(
      level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
  )
  question_cols = [col.strip() for col in args.question_cols.split(",")]
  answer_cols = [col.strip() for col in args.answer_cols.split(",")]
  process_csv(
      input_csv=args.input_csv,
      output_dir=args.output_dir,
      question_cols=question_cols,
      answer_cols=answer_cols,
  )


if __name__ == "__main__":
  main()
