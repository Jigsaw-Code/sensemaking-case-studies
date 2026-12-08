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

"""Longitudinal video deliberation jury builder and bridging evaluator.

Builds a longitudinal resident jury panel by merging records across Chattanooga
deliberation phases:
1. Phase 1 (Initial Civic Priorities Survey): Optional open-text responses and
   follow-up reasoning matched by `remesh_id`.
2. Phase 2A (Pre-Deliberation Survey): Civic optimism, infrastructure values,
   budget/revenue rankings, and pre-deliberation proposal votes + rationales.
3. Phase 2B (Video Breakout Deliberations): Cross-round breakout statements.
4. Phase 2C (Post-Deliberation Survey): Optional post-survey guiding principles,
   proposal votes, rankings, and final remarks for the Mayor.

Strict invariants enforced on every panel build:
- Participants lacking demographic records (`cohort.omitted_persona_ids`) are
  excluded.
- ZIP codes are stripped from every persona prompt (`sanitize_no_zips`).
- Demographic segments use self-identified party affiliation and canonical
  9-Segment / 7-Segment grids from `cohort_config`.
"""

import argparse
import collections
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import json
import logging
import pathlib
import re
from typing import Any

import pandas as pd

from predictive_agreement import cohort_config
from predictive_agreement import postsurvey_data_engine

# Number of Remesh metadata header rows before participant rows in Phase 2A CSV.
P2A_HEADER_ROW_COUNT = 12
P2A_SAMPLE_PROVIDER_ID_COL = 3
P2A_CAR_ACCESS_COL = 4
P2A_INCOME_COL = 5

_NULL_TEXT_TOKENS = frozenset({"nan", "none", "null"})
_LOCAL_ZIP_RE = re.compile(r"\b374\d{2}\b")
_US_ZIP_RE = re.compile(r"\b\d{5}(?:-\d{4})?\b")
_ZIP_WORD_RE = re.compile(r"\bzip\b|\bzipcode\b|\bpostal\b", re.IGNORECASE)
_INT_ID_RE = re.compile(r"(\d+)")
_PLENARY_HEADER_RE = re.compile(r"·\s*Plenary\s*·", re.IGNORECASE)
_DIALOGUE_NUM_RE = re.compile(r"Chattanooga Civic Dialogue #(\d+)")
_ROUND_NUM_RE = re.compile(r"Round (\d+)")
_RESIDENT_SPEAKER_RE = re.compile(r"^Participant (\d+)$")
_ALSO_PRESENT_RE = re.compile(r"\balso present\b", re.IGNORECASE)
_DIALOGUE_ROUNDS: tuple[int, ...] = (1, 2, 3)
_P2B_DIALOGUE_COLUMNS: tuple[str, ...] = (
    "participant_id",
    "dialogue_id",
    "statement_count",
    "survey_text",
)

_LOWER_INCOME_MARKERS: tuple[str, ...] = (
    "Under $25,000",
    "$25,000\u2013$49,999",
    "$25,000-$49,999",
)
_HIGHER_INCOME_MARKERS: tuple[str, ...] = (
    "$50,000",
    "$75,000",
    "$100,000",
    "$150,000",
    "50,000 or more",
)


@dataclasses.dataclass(frozen=True)
class P2aProposalSpec:
  """Column specification for one Phase 2A pre-survey proposal item."""

  key: str
  title: str
  vote_col: int
  reason_col: int


# TODO: Fill with Phase 2A proposal specs (slug, title, vote_col, reason_col).
P2A_PROPOSAL_SPECS: tuple[P2aProposalSpec, ...] = ()

# TODO: Fill with Phase 2A civic attitude item (label, col_index) pairs.
_P2A_CIVIC_ITEMS: tuple[tuple[str, int], ...] = ()

# TODO: Fill with Phase 2A tradeoff item (label, col_index) pairs.
_P2A_TRADEOFF_ITEMS: tuple[tuple[str, int], ...] = ()

# TODO: Fill with Phase 2A open-ended brainstorm item (label, col_index) pairs.
_P2A_BRAINSTORM_ITEMS: tuple[tuple[str, int], ...] = ()

_NINE_SEG_MODES = frozenset({"9seg", "9_seg", "9segment", "minmax_9seg"})
_SEVEN_SEG_MODES = frozenset({"7seg", "7_seg", "7segment", "minmax_7seg"})
_OVERALL_MODES = frozenset({"overall", "overall_approval"})


def clean_text(val: Any) -> str:
  """Standardizes raw text fields, converting null-like tokens to empty."""
  if val is None or pd.isna(val):
    return ""
  text = str(val).strip()
  if text.lower() in _NULL_TEXT_TOKENS:
    return ""
  return text


def sanitize_no_zips(text: str) -> str:
  """Replaces local Chattanooga (`374xx`) and 5-digit ZIP codes with `[area]`.

  Args:
    text: Input persona narrative string.

  Returns:
    Sanitized string guaranteed free of 5-digit ZIP codes.
  """
  sanitized = _LOCAL_ZIP_RE.sub("[area]", text)
  return _US_ZIP_RE.sub("[area]", sanitized)


def _cell(row: Sequence[str], index: int) -> str:
  """Safely returns stripped cell text at `index`, or empty string."""
  return row[index].strip() if len(row) > index else ""


def classify_demographics(
    crosswalk_row: pd.Series,
    p2a_row: Sequence[str],
) -> dict[str, Any]:
  """Classifies demographic labels and 9 canonical binary segment indicators.

  Uses self-identified party affiliation from the crosswalk without affective
  thermometer overrides.

  Args:
    crosswalk_row: Participant row from the dialogue crosswalk.
    p2a_row: Raw string list for the participant's Phase 2A pre-survey row.

  Returns:
    Dictionary containing display fields (`party`, `race`, `car_access`,
    `income_bracket`, `income_display`, `age`, `sex`) and all 9 `seg_*` flags.
  """
  raw_party = clean_text(crosswalk_row.get("party"))
  party_lower = raw_party.lower()
  if "dem" in party_lower:
    party = "Democrat"
  elif "rep" in party_lower:
    party = "Republican"
  else:
    party = "Independent"

  car_raw = _cell(p2a_row, P2A_CAR_ACCESS_COL)
  car_access = "Car" if "yes" in car_raw.lower() else "No-Car"

  race_raw = clean_text(crosswalk_row.get("race"))
  if race_raw.lower() == "white":
    race = "White"
  elif race_raw and race_raw != "Not Displayed":
    race = race_raw
  else:
    race = "Unspecified"

  income_raw = _cell(p2a_row, P2A_INCOME_COL)
  if any(marker in income_raw for marker in _LOWER_INCOME_MARKERS):
    income_bracket = "Lower-Income"
  elif any(marker in income_raw for marker in _HIGHER_INCOME_MARKERS):
    income_bracket = "Higher-Income"
  else:
    income_bracket = "Unspecified"

  age = clean_text(crosswalk_row.get("age"))
  sex = clean_text(crosswalk_row.get("sex"))

  return {
      "party": party,
      "race": race,
      "car_access": car_access,
      "income_bracket": income_bracket,
      "income_display": income_raw or income_bracket,
      "age": age,
      "sex": sex,
      "seg_democrat": int(party == "Democrat"),
      "seg_independent": int(party == "Independent"),
      "seg_republican": int(party == "Republican"),
      "seg_car_access": int(car_access == "Car"),
      "seg_no_car": int(car_access == "No-Car"),
      "seg_white": int(race == "White"),
      "seg_non_white": int(race not in ("White", "Unspecified")),
      "seg_lower_income": int(income_bracket == "Lower-Income"),
      "seg_higher_income": int(income_bracket == "Higher-Income"),
  }


def build_longitudinal_survey_text(
    demographics: Mapping[str, Any],
    p1_data: Mapping[str, Any] | None,
    p2a_row: Sequence[str] | None,
    p2b_text: str,
    p2c_post_row: pd.Series | None = None,
    slate: Sequence[cohort_config.ProposalItem] | None = None,
) -> str:
  """Constructs a ZIP-free longitudinal persona narrative across all phases.

  Args:
    demographics: Mapping with `party`, `race`, `car_access`, `income_display`,
      `age`, and `sex`.
    p1_data: Optional Phase 1 open-text response dict.
    p2a_row: Optional Phase 2A pre-survey string row.
    p2b_text: Phase 2B video breakout deliberation statements.
    p2c_post_row: Optional Phase 2C post-survey row.
    slate: Deliberated proposal slate required when `p2c_post_row` is provided.

  Returns:
    Unified persona narrative formatted for simulated jury prompts.

  Raises:
    ValueError: If `p2c_post_row` is supplied without `slate`.
  """
  if p2c_post_row is not None and not slate:
    raise ValueError("slate must be provided when p2c_post_row is set.")

  parts: list[str] = [
      "Resident Background & Longitudinal Deliberative Profile:",
      "",
      "=== DEMOGRAPHIC PROFILE ===",
      f"- Political Affiliation: {demographics.get('party', 'Independent')}",
      f"- Race/Ethnicity: {demographics.get('race', 'Unspecified')}",
      f"- Vehicle Access: {demographics.get('car_access', 'Unspecified')}",
      (
          "- Household Income:"
          f" {demographics.get('income_display', 'Unspecified')}"
      ),
      f"- Age Cohort: {demographics.get('age') or 'Unspecified'}",
      f"- Gender: {demographics.get('sex') or 'Unspecified'}",
      "",
  ]

  if p1_data:
    p1_lines: list[str] = []
    base1 = clean_text(p1_data.get("base1_answer"))
    q1 = clean_text(p1_data.get("followup1_question"))
    a1 = clean_text(p1_data.get("followup1_answer"))
    base2 = clean_text(p1_data.get("base2_answer"))
    q2 = clean_text(p1_data.get("followup2_question"))
    a2 = clean_text(p1_data.get("followup2_answer"))
    surprise = clean_text(p1_data.get("surprise"))

    if base1:
      p1_lines.append(
          f'- Desired Infrastructure & Park Improvements: "{base1}"'
      )
    if q1 and a1:
      p1_lines.append(f'- Follow-up on Improvements:\n  Q: "{q1}"\n  A: "{a1}"')
    if base2:
      p1_lines.append(f'- Community Concerns & Trade-offs: "{base2}"')
    if q2 and a2:
      p1_lines.append(
          f'- Follow-up on Concerns & Trade-offs:\n  Q: "{q2}"\n  A: "{a2}"'
      )
    if surprise:
      p1_lines.append(f'- Additional Perspectives & Reflections: "{surprise}"')

    if p1_lines:
      parts.append(
          "=== PHASE 1: INITIAL CIVIC PRIORITIES SURVEY (JULY 2026) ==="
      )
      parts.append("\n".join(p1_lines))
      parts.append("")

  if p2a_row:
    parts.append("=== PHASE 2A: PRE-DELIBERATION SURVEY (AUGUST 2026) ===")

    civic_lines = [
        f"- {label}: {_cell(p2a_row, idx)}"
        for label, idx in _P2A_CIVIC_ITEMS
        if _cell(p2a_row, idx)
    ]
    if civic_lines:
      parts.append("Civic Optimism & Governance Outlook:")
      parts.append("\n".join(civic_lines))
      parts.append("")

    trade_lines = [
        f"- {label}: {_cell(p2a_row, idx)}"
        for label, idx in _P2A_TRADEOFF_ITEMS
        if _cell(p2a_row, idx)
    ]
    if trade_lines:
      parts.append("Infrastructure Values & Trade-offs:")
      parts.append("\n".join(trade_lines))
      parts.append("")

    budget_ranks = [
        _cell(p2a_row, col_idx)
        for col_idx in range(28, 38)
        if _cell(p2a_row, col_idx)
    ]
    if budget_ranks:
      parts.append("Budget & Spending Priorities (Ranked 1-10):")
      for rank_idx, item in enumerate(budget_ranks, start=1):
        parts.append(f"{rank_idx}. {item}")
      parts.append("")

    funding_ranks = [
        _cell(p2a_row, col_idx)
        for col_idx in range(38, 45)
        if _cell(p2a_row, col_idx)
    ]
    if funding_ranks:
      parts.append("Preferred Funding Mechanisms (Ranked 1-7):")
      for rank_idx, item in enumerate(funding_ranks, start=1):
        parts.append(f"{rank_idx}. {item}")
      parts.append("")

    eval_lines: list[str] = []
    for spec in P2A_PROPOSAL_SPECS:
      vote_val = _cell(p2a_row, spec.vote_col)
      reason_val = _cell(p2a_row, spec.reason_col)
      reason_text = f'"{reason_val}"' if reason_val else "None provided"
      eval_lines.append(
          f"- {spec.title}: {vote_val or 'Not stated'}\n"
          f"  Rationale: {reason_text}"
      )
    if eval_lines:
      parts.append(
          "Pre-Deliberation Proposal Evaluations & Constituent Rationales:"
      )
      parts.append("\n".join(eval_lines))
      parts.append("")

    brain_lines = [
        f'- {label}: "{_cell(p2a_row, idx)}"'
        for label, idx in _P2A_BRAINSTORM_ITEMS
        if _cell(p2a_row, idx)
    ]
    if brain_lines:
      parts.append("Community Suggestions & Ideas:")
      parts.append("\n".join(brain_lines))
      parts.append("")

  parts.append(
      "=== PHASE 2B: VIDEO BREAKOUT DELIBERATION STATEMENTS (SEPTEMBER"
      " 2026) ==="
  )
  parts.append(clean_text(p2b_text))

  if p2c_post_row is not None and slate is not None:
    parts.append("")
    parts.append(
        postsurvey_data_engine.format_postsurvey_persona_section(
            p2c_post_row, slate
        )
    )

  return sanitize_no_zips("\n".join(parts).strip())


def _format_p2b_persona_survey_text(
    persona_id: str,
    dialogue_id: int,
    statements_by_round: Mapping[int, Sequence[str]],
    round_topics: Mapping[int, str],
) -> str:
  """Formats one resident's cross-round breakout statements into survey_text."""
  lines: list[str] = [
      f"Participant Identifier: {persona_id}",
      f"Deliberation Dialogue Group: Breakout Room {dialogue_id:02d}",
      "Deliberation Record across all 3 proposal discussion rounds:",
      "",
  ]
  for round_num in _DIALOGUE_ROUNDS:
    topic = round_topics.get(round_num, f"Round {round_num} Deliberation")
    round_stmts = statements_by_round.get(round_num, ())
    lines.append(f"Round {round_num} (Topic: {topic}):")
    if round_stmts:
      for stmt_text in round_stmts:
        cleaned = " ".join(stmt_text.split())
        lines.append(f'- "{cleaned}"')
    else:
      lines.append("- [No comments recorded for this round]")
    lines.append("")

  survey_text = sanitize_no_zips("\n".join(lines).strip())
  if _ZIP_WORD_RE.search(survey_text):
    raise ValueError(
        f"ZIP code reference detected in Phase 2B survey_text for {persona_id}."
    )
  return survey_text


def _assert_p2b_census(
    *,
    cohort: cohort_config.CohortConfig,
    breakout_room_count: int,
    total_entries: int,
    substantive_entries: int,
    placeholder_entries: int,
    round_substantive: Mapping[int, int],
    round_placeholders: Mapping[int, int],
    all_speaker_labels: set[str],
    substantive_counts_by_persona: Mapping[str, int],
) -> None:
  """Validates extracted Phase 2B room summary counts against cohort census."""
  census = cohort.census
  if breakout_room_count != census.total_rooms:
    raise ValueError(
        f"Room census mismatch for {cohort.name}: expected"
        f" {census.total_rooms} breakout rooms, got {breakout_room_count}."
    )
  if total_entries != census.total_entries:
    raise ValueError(
        f"Entry census mismatch for {cohort.name}: expected"
        f" {census.total_entries} total entries, got {total_entries}."
    )
  if substantive_entries != census.substantive_entries:
    raise ValueError(
        f"Substantive census mismatch for {cohort.name}: expected"
        f" {census.substantive_entries}, got {substantive_entries}."
    )
  if placeholder_entries != census.placeholder_entries:
    raise ValueError(
        f"Placeholder census mismatch for {cohort.name}: expected"
        f" {census.placeholder_entries}, got {placeholder_entries}."
    )
  for round_num, expected_counts in census.round_census.items():
    actual_sub = round_substantive.get(round_num, 0)
    actual_ph = round_placeholders.get(round_num, 0)
    if actual_sub != expected_counts["substantive"]:
      raise ValueError(
          f"Round {round_num} substantive census mismatch: expected"
          f" {expected_counts['substantive']}, got {actual_sub}."
      )
    if actual_ph != expected_counts["placeholders"]:
      raise ValueError(
          f"Round {round_num} placeholder census mismatch: expected"
          f" {expected_counts['placeholders']}, got {actual_ph}."
      )
  if len(all_speaker_labels) != census.total_speaker_labels:
    raise ValueError(
        f"Speaker label count mismatch: expected {census.total_speaker_labels},"
        f" got {len(all_speaker_labels)}."
    )
  if len(substantive_counts_by_persona) != census.substantive_personas:
    raise ValueError(
        "Substantive persona count mismatch: expected"
        f" {census.substantive_personas}, got"
        f" {len(substantive_counts_by_persona)}."
    )
  placeholder_only = len(
      all_speaker_labels - set(substantive_counts_by_persona)
  )
  if placeholder_only != census.placeholder_only_labels:
    raise ValueError(
        "Placeholder-only speaker count mismatch: expected"
        f" {census.placeholder_only_labels}, got {placeholder_only}."
    )
  actual_dist = dict(
      collections.Counter(substantive_counts_by_persona.values())
  )
  if actual_dist != dict(census.persona_distribution):
    raise ValueError(
        "Persona statement distribution mismatch: expected"
        f" {dict(census.persona_distribution)}, got {actual_dist}."
    )


def build_p2b_dialogue_from_room_summaries(
    room_summaries_path: str | pathlib.Path,
    cohort: cohort_config.CohortConfig = cohort_config.THURSDAY,
    output_csv_path: str | pathlib.Path | None = None,
    enforce_census: bool = False,
) -> pd.DataFrame:
  """Builds the Phase 2B per-persona dialogue CSV directly from Stage 1 JSON.

  Skips Plenary rooms, drops non-resident speaker keys (such as Facilitator,
  Staff, or Mayor), filters out case-insensitive `"also present"` attendance
  placeholders, maps speaker IDs through `cohort.id_namespace`, formats
  cross-round statements into a ZIP-free `survey_text` record, and emits
  `participant_id,dialogue_id,statement_count,survey_text`.

  Args:
    room_summaries_path: Path to Stage 1 `room_summaries.json`.
    cohort: Cohort configuration (`THURSDAY` or `TUESDAY`).
    output_csv_path: Optional output path to write the Phase 2B dialogue CSV.
    enforce_census: Whether to assert exact room, statement, and persona counts
      against `cohort.census`.

  Returns:
    DataFrame with columns `participant_id`, `dialogue_id`, `statement_count`,
    and `survey_text`.

  Raises:
    FileNotFoundError: If `room_summaries_path` does not exist.
    ValueError: If the JSON is malformed, a breakout room header cannot be
      parsed, no substantive resident statements exist, a ZIP code leak is
      detected, or census assertions fail.
  """
  summaries_path = pathlib.Path(room_summaries_path)
  if not summaries_path.is_file():
    raise FileNotFoundError(f"Room summaries file not found: {summaries_path}")

  raw_rooms = json.loads(summaries_path.read_text())
  if not isinstance(raw_rooms, list):
    raise ValueError("Room summaries JSON must contain a top-level list.")

  breakout_room_count = 0
  total_entries = 0
  substantive_entries = 0
  placeholder_entries = 0
  round_substantive: dict[int, int] = collections.defaultdict(int)
  round_placeholders: dict[int, int] = collections.defaultdict(int)
  all_speaker_labels: set[str] = set()
  persona_dialogues: dict[str, set[int]] = collections.defaultdict(set)
  persona_rounds: dict[str, dict[int, list[str]]] = collections.defaultdict(
      lambda: {round_num: [] for round_num in _DIALOGUE_ROUNDS}
  )
  persona_sort_keys: dict[str, int] = {}

  for entry in raw_rooms:
    if not isinstance(entry, Mapping):
      continue
    header = str(entry.get("room_header", "")).strip()
    if _PLENARY_HEADER_RE.search(header):
      continue

    dial_match = _DIALOGUE_NUM_RE.search(header)
    round_match = _ROUND_NUM_RE.search(header)
    if not dial_match or not round_match:
      raise ValueError(
          f"Failed to parse dialogue and round from room_header: {header!r}."
      )
    dialogue_id = int(dial_match.group(1))
    round_num = int(round_match.group(1))
    if round_num not in _DIALOGUE_ROUNDS:
      raise ValueError(
          f"Unexpected round number {round_num} in room_header: {header!r}."
      )

    breakout_room_count += 1
    raw_summaries = entry.get("summaries", {})
    if not isinstance(raw_summaries, Mapping):
      continue

    for speaker, raw_text in raw_summaries.items():
      if not isinstance(raw_text, str):
        continue
      spk_match = _RESIDENT_SPEAKER_RE.match(str(speaker).strip())
      if not spk_match:
        continue
      clean_stmt = raw_text.strip()
      if not clean_stmt:
        continue

      spk_int = int(spk_match.group(1))
      persona_id = (
          cohort_config.namespaced_persona_id(cohort.id_namespace, spk_int)
          if cohort.id_namespace
          else f"Participant {spk_int}"
      )
      total_entries += 1
      all_speaker_labels.add(persona_id)

      if _ALSO_PRESENT_RE.search(clean_stmt):
        placeholder_entries += 1
        round_placeholders[round_num] += 1
        continue

      substantive_entries += 1
      round_substantive[round_num] += 1
      persona_dialogues[persona_id].add(dialogue_id)
      persona_rounds[persona_id][round_num].append(clean_stmt)
      persona_sort_keys[persona_id] = spk_int

  substantive_counts = {
      pid: sum(len(stmts) for stmts in rounds.values())
      for pid, rounds in persona_rounds.items()
  }
  if enforce_census:
    _assert_p2b_census(
        cohort=cohort,
        breakout_room_count=breakout_room_count,
        total_entries=total_entries,
        substantive_entries=substantive_entries,
        placeholder_entries=placeholder_entries,
        round_substantive=round_substantive,
        round_placeholders=round_placeholders,
        all_speaker_labels=all_speaker_labels,
        substantive_counts_by_persona=substantive_counts,
    )

  if not persona_rounds:
    raise ValueError(
        f"No substantive resident statements found in {summaries_path}."
    )

  rows: list[dict[str, Any]] = []
  for persona_id in sorted(
      persona_rounds, key=lambda pid: (persona_sort_keys[pid], pid)
  ):
    dialogues = sorted(persona_dialogues[persona_id])
    if enforce_census and len(dialogues) != 1:
      raise ValueError(
          f"Persona {persona_id} appeared in multiple dialogues: {dialogues}."
      )
    dialogue_id = dialogues[0]
    survey_text = _format_p2b_persona_survey_text(
        persona_id=persona_id,
        dialogue_id=dialogue_id,
        statements_by_round=persona_rounds[persona_id],
        round_topics=cohort.round_topics,
    )
    rows.append({
        "participant_id": persona_id,
        "dialogue_id": dialogue_id,
        "statement_count": substantive_counts[persona_id],
        "survey_text": survey_text,
    })

  df = pd.DataFrame(rows, columns=list(_P2B_DIALOGUE_COLUMNS))
  if output_csv_path is not None:
    out_path = pathlib.Path(output_csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logging.info(
        "Wrote N=%d Phase 2B dialogue personas for %s to %s.",
        df.shape[0],
        cohort.name,
        out_path,
    )
  return df


def _load_p2a_presurvey_lookup(
    p2a_presurvey_path: str | pathlib.Path,
) -> dict[str, list[str]]:
  """Loads Phase 2A pre-survey rows keyed by Sample Provider ID (Col 3)."""
  p2a_df = pd.read_csv(
      p2a_presurvey_path,
      header=None,
      skiprows=P2A_HEADER_ROW_COUNT,
      dtype=str,
      keep_default_na=False,
  )
  lookup: dict[str, list[str]] = {}
  for raw_row in p2a_df.itertuples(index=False, name=None):
    row_values = [str(cell) for cell in raw_row]
    provider_id = _cell(row_values, P2A_SAMPLE_PROVIDER_ID_COL)
    if provider_id:
      lookup[provider_id] = row_values
  return lookup


def _load_p1_lookup(
    p1_survey_path: str | pathlib.Path,
    sheet_name: str,
) -> dict[str, dict[str, Any]]:
  """Loads optional Phase 1 survey responses keyed by `remesh_id`."""
  path = pathlib.Path(p1_survey_path)
  if path.suffix.lower() in (".xlsx", ".xls"):
    df_p1 = pd.read_excel(path, sheet_name=sheet_name)
  else:
    df_p1 = pd.read_csv(path, low_memory=False)
  lookup: dict[str, dict[str, Any]] = {}
  for _, row in df_p1.iterrows():
    remesh_id = clean_text(row.get("remesh_id"))
    if remesh_id:
      lookup[remesh_id] = row.to_dict()
  return lookup


def build_longitudinal_dialogue_jury(
    crosswalk_path: str | pathlib.Path,
    p2b_dialogue_path: str | pathlib.Path,
    p2a_presurvey_path: str | pathlib.Path,
    *,
    p1_survey_path: str | pathlib.Path | None = None,
    p2c_postsurvey_path: str | pathlib.Path | None = None,
    slate_path: str | pathlib.Path | None = None,
    output_csv_path: str | pathlib.Path | None = None,
    cohort: cohort_config.CohortConfig = cohort_config.THURSDAY,
    enforce_census: bool = True,
    p1_sheet_name: str = "Valid Responses ",
) -> pd.DataFrame:
  """Builds and validates a cohort Longitudinal Video Deliberation Jury.

  Args:
    crosswalk_path: Path to the multi-day dialogue participant crosswalk CSV.
    p2b_dialogue_path: Path to the Phase 2B per-persona dialogue CSV.
    p2a_presurvey_path: Path to the Phase 2A Remesh pre-survey CSV.
    p1_survey_path: Optional path to Phase 1 survey data (`.csv` or `.xlsx`).
    p2c_postsurvey_path: Optional path to Phase 2C post-survey CSV.
    slate_path: Path to the proposal slate JSON (required when
      `p2c_postsurvey_path` is provided).
    output_csv_path: Optional output path to write the jury CSV.
    cohort: Cohort configuration (`THURSDAY` or `TUESDAY`).
    enforce_census: Whether to assert exact cohort size, 9-segment counts, and
      Phase 1 match counts from `cohort`.
    p1_sheet_name: Worksheet name when `p1_survey_path` is an Excel workbook.

  Returns:
    Validated longitudinal jury DataFrame ready for `src.simulated_jury.main`.

  Raises:
    ValueError: On missing pre-survey records, ZIP code leaks, or census
      invariant violations.
  """
  if p2c_postsurvey_path is not None and slate_path is None:
    raise ValueError(
        "slate_path is required when p2c_postsurvey_path is provided."
    )

  cohort_slate = cohort.load_slate(slate_path) if slate_path else None

  p2c_by_label: dict[str, pd.Series] = {}
  if p2c_postsurvey_path is not None:
    post_df = pd.read_csv(
        p2c_postsurvey_path, keep_default_na=False, na_values=[""]
    )
    day_post = post_df[post_df["attended_day"] == cohort.attended_day]
    for _, post_row in day_post.iterrows():
      post_label = clean_text(post_row.get(cohort.postsurvey_persona_column))
      if post_label:
        p2c_by_label[post_label] = post_row

  crosswalk_df = pd.read_csv(
      crosswalk_path, keep_default_na=False, na_values=[""]
  )
  cohort_cw = cohort.filter_crosswalk(crosswalk_df)
  p2b_df = pd.read_csv(p2b_dialogue_path, keep_default_na=False, na_values=[""])

  cw_key = cohort.crosswalk_persona_column
  matched_cw = cohort_cw[
      cohort_cw[cw_key].isin(p2b_df["participant_id"])
      & ~cohort_cw[cw_key].isin(cohort.omitted_persona_ids)
  ].copy()
  matched_cw["int_id"] = (
      matched_cw[cw_key].astype(str).str.extract(_INT_ID_RE).astype(int)
  )
  matched_cw = matched_cw.sort_values("int_id").reset_index(drop=True)

  if enforce_census and matched_cw.shape[0] != cohort.expected_n:
    raise ValueError(
        f"Expected {cohort.expected_n} matched {cohort.attended_day}"
        f" participants, found {matched_cw.shape[0]}."
    )

  p2b_lookup = {str(row["participant_id"]): row for _, row in p2b_df.iterrows()}
  p2a_by_pid = _load_p2a_presurvey_lookup(p2a_presurvey_path)
  p1_by_remesh = (
      _load_p1_lookup(p1_survey_path, p1_sheet_name) if p1_survey_path else {}
  )

  records: list[dict[str, Any]] = []
  for _, cw_row in matched_cw.iterrows():
    label = str(cw_row[cw_key])
    pid = clean_text(cw_row["pid"])
    part_id = clean_text(cw_row["participant_id"])

    p2b_row = p2b_lookup[label]
    p2a_row = p2a_by_pid.get(pid)
    if p2a_row is None:
      raise ValueError(f"Missing Phase 2A record for PID {pid!r} ({label}).")

    p1_data = p1_by_remesh.get(part_id)
    p2c_row = p2c_by_label.get(label)
    demographics = classify_demographics(cw_row, p2a_row)

    p2b_text = clean_text(p2b_row.get("survey_text"))
    dialogue_id = int(p2b_row.get("dialogue_id", 0))
    survey_text = build_longitudinal_survey_text(
        demographics=demographics,
        p1_data=p1_data,
        p2a_row=p2a_row,
        p2b_text=p2b_text,
        p2c_post_row=p2c_row,
        slate=cohort_slate,
    )
    if not survey_text:
      raise ValueError(f"Empty survey_text generated for {label}.")

    transcript_label = clean_text(cw_row.get("transcript_label")) or label
    records.append({
        "participant_id": label,
        "transcript_label": transcript_label,
        "dialogue_id": dialogue_id,
        "pid": pid,
        "participant_hex_id": part_id,
        "party": demographics["party"],
        "race": demographics["race"],
        "car_access": demographics["car_access"],
        "income_bracket": demographics["income_bracket"],
        "age": demographics["age"],
        "sex": demographics["sex"],
        "has_phase1": p1_data is not None,
        "has_phase2a": True,
        "has_phase2b": True,
        "has_phase2c": p2c_row is not None,
        "seg_democrat": demographics["seg_democrat"],
        "seg_independent": demographics["seg_independent"],
        "seg_republican": demographics["seg_republican"],
        "seg_car_access": demographics["seg_car_access"],
        "seg_no_car": demographics["seg_no_car"],
        "seg_white": demographics["seg_white"],
        "seg_non_white": demographics["seg_non_white"],
        "seg_lower_income": demographics["seg_lower_income"],
        "seg_higher_income": demographics["seg_higher_income"],
        "survey_text": survey_text,
    })

  df = pd.DataFrame(records)
  if df.empty:
    raise ValueError(
        f"No matched participants found for cohort {cohort.name!r}."
    )

  if df["survey_text"].isna().any() or (df["survey_text"].str.len() == 0).any():
    raise ValueError("Found missing or empty survey_text entries.")

  if df["survey_text"].str.contains(_LOCAL_ZIP_RE).any():
    raise ValueError("ZIP code pattern 374xx detected in survey_text.")

  if enforce_census:
    for spec in cohort_config.CANONICAL_SEGMENT_SPECS:
      expected_cnt = cohort.expected_segment_counts[spec.display_name]
      actual_cnt = int(df[spec.indicator_col].sum())
      if actual_cnt != expected_cnt:
        raise ValueError(
            f"Segment count mismatch for {spec.indicator_col!r}: expected"
            f" {expected_cnt}, got {actual_cnt}."
        )
    if p1_survey_path is not None:
      actual_p1 = int(df["has_phase1"].sum())
      if actual_p1 != cohort.expected_phase1_matches:
        raise ValueError(
            "Phase 1 match count mismatch: expected"
            f" {cohort.expected_phase1_matches}, got {actual_p1}."
        )

  if output_csv_path is not None:
    out_path = pathlib.Path(output_csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logging.info(
        "Wrote N=%d longitudinal participants to %s.", df.shape[0], out_path
    )

  return df


def compute_9seg_and_7seg_bridging(
    approval_matrix_df: pd.DataFrame,
    participants_df: pd.DataFrame,
    propositions_df: pd.DataFrame,
    statement_col: str = "statement",
    group_col: str = "proposal_slug",
) -> pd.DataFrame:
  """Computes 9-Segment and 7-Segment MinMax bridging and within-arm ranks.

  Args:
    approval_matrix_df: Binary approval matrix (N x M) indexed by (or having a
      `participant_id` column matching) `participants_df`.
    participants_df: DataFrame with the 9 binary `seg_*` demographic columns.
    propositions_df: DataFrame containing proposition metadata.
    statement_col: Column in `propositions_df` matching approval matrix headers.
    group_col: Proposal grouping column used with `arm` for within-arm ranking.

  Returns:
    DataFrame enriched with `overall_approval`, `minmax_9seg`,
    `bottleneck_9seg`, `minmax_7seg`, `bottleneck_7seg`, `minmax_3party`, all
    9 `agree_*` columns, and within-arm ranking columns when `arm` and
    `group_col` exist.

  Raises:
    KeyError: If a proposition cannot be matched to any matrix column.
  """
  part_df = (
      participants_df.set_index("participant_id")
      if "participant_id" in participants_df.columns
      else participants_df.copy()
  )
  mat_df = (
      approval_matrix_df.set_index("participant_id")
      if "participant_id" in approval_matrix_df.columns
      else approval_matrix_df.copy()
  )

  common_pids = [pid for pid in part_df.index if pid in mat_df.index]
  if len(common_pids) != part_df.shape[0]:
    logging.warning(
        "Approval matrix matched %d of %d participants.",
        len(common_pids),
        part_df.shape[0],
    )

  aligned_part = part_df.loc[common_pids]
  aligned_mat = mat_df.loc[common_pids]

  results: list[dict[str, Any]] = []
  for _, prop_row in propositions_df.iterrows():
    stmt_key = prop_row.get(statement_col) or prop_row.get("proposition")
    if stmt_key not in aligned_mat.columns:
      variation_id = prop_row.get("variation_id")
      if variation_id in aligned_mat.columns:
        stmt_key = variation_id
      else:
        raise KeyError(
            f"Proposition {stmt_key!r} (variation_id={variation_id!r}) not"
            " found in approval matrix columns."
        )

    votes = aligned_mat[stmt_key].astype(float)
    overall = float(votes.mean()) if not votes.empty else 0.0

    seg_rates: dict[str, float] = {}
    for spec in cohort_config.CANONICAL_SEGMENT_SPECS:
      seg_votes = votes[aligned_part[spec.indicator_col] == 1]
      seg_rates[spec.display_name] = (
          float(seg_votes.mean()) if not seg_votes.empty else 0.0
      )

    min_9 = min(seg_rates[name] for name in cohort_config.NINE_SEGMENTS)
    bottleneck_9 = next(
        name
        for name in cohort_config.NINE_SEGMENTS
        if abs(seg_rates[name] - min_9) < 1e-6
    )

    min_7 = min(seg_rates[name] for name in cohort_config.SEVEN_SEGMENTS)
    bottleneck_7 = next(
        name
        for name in cohort_config.SEVEN_SEGMENTS
        if abs(seg_rates[name] - min_7) < 1e-6
    )

    min_3p = min(seg_rates[name] for name in cohort_config.THREE_PARTY_SEGMENTS)

    row_result = prop_row.to_dict()
    row_result.update({
        "overall_approval": overall,
        "minmax_9seg": min_9,
        "bottleneck_9seg": bottleneck_9,
        "minmax_7seg": min_7,
        "bottleneck_7seg": bottleneck_7,
        "minmax_3party": min_3p,
    })
    for spec in cohort_config.CANONICAL_SEGMENT_SPECS:
      row_result[spec.approval_col] = seg_rates[spec.display_name]
    results.append(row_result)

  enriched_df = pd.DataFrame(results)

  if "arm" in enriched_df.columns and group_col in enriched_df.columns:
    enriched_df["rank_9seg_within_arm"] = 0
    enriched_df["is_top_9seg"] = False
    enriched_df["rank_7seg_within_arm"] = 0
    enriched_df["is_top_7seg"] = False
    enriched_df["rank_overall_within_arm"] = 0
    enriched_df["is_top_overall"] = False

    for _, group_df in enriched_df.groupby(["arm", group_col]):
      _assign_group_ranks(
          enriched_df,
          group_df,
          sort_cols=["minmax_9seg", "overall_approval"],
          rank_col="rank_9seg_within_arm",
          top_col="is_top_9seg",
      )
      _assign_group_ranks(
          enriched_df,
          group_df,
          sort_cols=["minmax_7seg", "overall_approval"],
          rank_col="rank_7seg_within_arm",
          top_col="is_top_7seg",
      )
      _assign_group_ranks(
          enriched_df,
          group_df,
          sort_cols=["overall_approval", "minmax_9seg"],
          rank_col="rank_overall_within_arm",
          top_col="is_top_overall",
      )

  return enriched_df


def _assign_group_ranks(
    target_df: pd.DataFrame,
    group_df: pd.DataFrame,
    *,
    sort_cols: Sequence[str],
    rank_col: str,
    top_col: str,
) -> None:
  """Assigns 1-indexed descending ranks in place onto `target_df`."""
  ordered = group_df.sort_values(by=list(sort_cols), ascending=[False, False])
  for rank, row_idx in enumerate(ordered.index, start=1):
    target_df.loc[row_idx, rank_col] = rank
    target_df.loc[row_idx, top_col] = rank == 1


def select_top_alternatives(
    enriched_df: pd.DataFrame,
    segment_mode: str = "9seg",
) -> pd.DataFrame:
  """Selects the #1 ranked candidate for each `(arm, proposal_slug)` group.

  Args:
    enriched_df: Output DataFrame from `compute_9seg_and_7seg_bridging`.
    segment_mode: Criterion (`9seg`, `7seg`, or `overall`).

  Returns:
    Copy of `enriched_df` restricted to top-ranked candidates.

  Raises:
    ValueError: If `segment_mode` is unsupported.
  """
  normalized = segment_mode.lower()
  if normalized in _NINE_SEG_MODES:
    return enriched_df[enriched_df["is_top_9seg"]].copy()
  if normalized in _SEVEN_SEG_MODES:
    return enriched_df[enriched_df["is_top_7seg"]].copy()
  if normalized in _OVERALL_MODES:
    return enriched_df[enriched_df["is_top_overall"]].copy()
  raise ValueError(
      f"Unsupported segment_mode {segment_mode!r}; use '9seg', '7seg', or"
      " 'overall'."
  )


def main(argv: Sequence[str] | None = None) -> None:
  """CLI entry point for building longitudinal juries or scoring bridging."""
  parser = argparse.ArgumentParser(
      description=(
          "Build a Chattanooga longitudinal deliberation jury or score"
          " 9-Segment / 7-Segment MinMax bridging."
      )
  )
  parser.add_argument(
      "--mode",
      default="build_jury",
      choices=["build_jury", "build_p2b_dialogue", "score_bridging"],
      help=(
          "Operation mode: build_jury (default), build_p2b_dialogue, or"
          " score_bridging."
      ),
  )
  parser.add_argument(
      "--cohort",
      default="thursday",
      choices=sorted(cohort_config.COHORTS),
      help="Dialogue-day cohort (build_jury / build_p2b_dialogue modes).",
  )
  parser.add_argument(
      "--room_summaries_json",
      default=None,
      help="Path to Stage 1 room_summaries.json (build_p2b_dialogue mode).",
  )
  parser.add_argument(
      "--enforce_census",
      action="store_true",
      help="Enable strict cohort census assertions (build_p2b_dialogue mode).",
  )
  parser.add_argument(
      "--crosswalk_csv",
      default=None,
      help="Path to the multi-day dialogue participant crosswalk CSV.",
  )
  parser.add_argument(
      "--p2b_dialogue_csv",
      default=None,
      help="Path to the Phase 2B per-persona dialogue CSV.",
  )
  parser.add_argument(
      "--p2a_presurvey_csv",
      default=None,
      help="Path to the Phase 2A Remesh pre-survey CSV.",
  )
  parser.add_argument(
      "--p1_survey_path",
      default=None,
      help="Optional path to Phase 1 survey data (.csv or .xlsx).",
  )
  parser.add_argument(
      "--p2c_postsurvey_csv",
      default=None,
      help="Optional path to Phase 2C post-deliberation survey CSV.",
  )
  parser.add_argument(
      "--slate_json",
      default=None,
      help="Path to the proposal slate JSON (needed with Phase 2C).",
  )
  parser.add_argument(
      "--no_enforce_census",
      action="store_true",
      help="Disable cohort census count assertions (for subsets or demos).",
  )
  parser.add_argument(
      "--approval_matrix_csv",
      default=None,
      help="Path to binary approval matrix CSV (score_bridging mode).",
  )
  parser.add_argument(
      "--participants_csv",
      default=None,
      help="Path to longitudinal participants CSV (score_bridging mode).",
  )
  parser.add_argument(
      "--propositions_csv",
      default=None,
      help="Path to candidate propositions CSV (score_bridging mode).",
  )
  parser.add_argument(
      "--statement_col",
      default="statement",
      help="Proposition text column name (score_bridging mode).",
  )
  parser.add_argument(
      "--group_col",
      default="proposal_slug",
      help="Proposal group column name (score_bridging mode).",
  )
  parser.add_argument(
      "--segment_mode",
      default="9seg",
      choices=["9seg", "7seg", "overall"],
      help="Selection criterion for --top_output_csv (score_bridging mode).",
  )
  parser.add_argument(
      "--output_csv",
      required=True,
      help="Output CSV path (jury panel or enriched bridging scores).",
  )
  parser.add_argument(
      "--top_output_csv",
      default=None,
      help="Optional path for top-1 candidates per (arm, group) CSV.",
  )
  args = parser.parse_args(argv)

  logging.basicConfig(
      level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
  )

  if args.mode == "build_p2b_dialogue":
    if not args.room_summaries_json:
      raise ValueError(
          "build_p2b_dialogue mode requires --room_summaries_json."
      )
    cohort = cohort_config.get_cohort(args.cohort)
    df = build_p2b_dialogue_from_room_summaries(
        room_summaries_path=args.room_summaries_json,
        cohort=cohort,
        output_csv_path=args.output_csv,
        enforce_census=args.enforce_census,
    )
    logging.info(
        "Built N=%d Phase 2B dialogue records for %s.",
        df.shape[0],
        cohort.name,
    )
    return

  if args.mode == "build_jury":
    missing = [
        flag
        for flag, val in (
            ("--crosswalk_csv", args.crosswalk_csv),
            ("--p2b_dialogue_csv", args.p2b_dialogue_csv),
            ("--p2a_presurvey_csv", args.p2a_presurvey_csv),
        )
        if not val
    ]
    if missing:
      raise ValueError(f"build_jury mode requires flags: {missing}")

    cohort = cohort_config.get_cohort(args.cohort)
    df = build_longitudinal_dialogue_jury(
        crosswalk_path=args.crosswalk_csv,
        p2b_dialogue_path=args.p2b_dialogue_csv,
        p2a_presurvey_path=args.p2a_presurvey_csv,
        p1_survey_path=args.p1_survey_path,
        p2c_postsurvey_path=args.p2c_postsurvey_csv,
        slate_path=args.slate_json,
        output_csv_path=args.output_csv,
        cohort=cohort,
        enforce_census=not args.no_enforce_census,
    )
    logging.info(
        "Built N=%d longitudinal jury records for %s.",
        df.shape[0],
        cohort.name,
    )
    return

  missing = [
      flag
      for flag, val in (
          ("--approval_matrix_csv", args.approval_matrix_csv),
          ("--participants_csv", args.participants_csv),
          ("--propositions_csv", args.propositions_csv),
      )
      if not val
  ]
  if missing:
    raise ValueError(f"score_bridging mode requires flags: {missing}")

  matrix_df = pd.read_csv(
      args.approval_matrix_csv,
      index_col=0,
      keep_default_na=False,
      na_values=[""],
  )
  participants_df = pd.read_csv(
      args.participants_csv, keep_default_na=False, na_values=[""]
  )
  propositions_df = pd.read_csv(
      args.propositions_csv, keep_default_na=False, na_values=[""]
  )
  enriched_df = compute_9seg_and_7seg_bridging(
      approval_matrix_df=matrix_df,
      participants_df=participants_df,
      propositions_df=propositions_df,
      statement_col=args.statement_col,
      group_col=args.group_col,
  )
  out_path = pathlib.Path(args.output_csv)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  enriched_df.to_csv(out_path, index=False)
  logging.info(
      "Wrote %d bridging-scored propositions to %s.",
      enriched_df.shape[0],
      out_path,
  )

  if args.top_output_csv:
    top_df = select_top_alternatives(enriched_df, args.segment_mode)
    top_path = pathlib.Path(args.top_output_csv)
    top_path.parent.mkdir(parents=True, exist_ok=True)
    top_df.to_csv(top_path, index=False)
    logging.info(
        "Wrote %d top-%s selections to %s.",
        top_df.shape[0],
        args.segment_mode,
        top_path,
    )


if __name__ == "__main__":
  main()
