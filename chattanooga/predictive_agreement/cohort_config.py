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

"""Dialogue-day cohort configurations and demographic segment definitions.

The Chattanooga video deliberations ran across two days with disjoint resident
cohorts: Thursday (AI-assisted refined proposal texts) and Tuesday (unassisted
control texts). Both raw transcripts assign local `Participant N` labels, so
the same numeric label identifies different residents on each day.

Each `CohortConfig` captures cohort invariants (verified room census, omitted
labels without demographic records, demographic segment counts, and post-survey
proposal column mappings) without hardcoding any local file paths. Callers pass
all data file paths explicitly at runtime.
"""

import argparse
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import json
import logging
import pathlib
import re
from typing import Any

import pandas as pd

_ROUND_NUMBERS: tuple[int, ...] = (1, 2, 3)
_PLENARY_HEADER_RE = re.compile(r"·\s*Plenary\s*·", re.IGNORECASE)
_ROUND_NUM_RE = re.compile(r"Round (\d+)")
_RESIDENT_SPEAKER_RE = re.compile(r"^Participant (\d+)$")
_ALSO_PRESENT_RE = re.compile(r"\balso present\b", re.IGNORECASE)
_FLATTENED_VARIATION_COLUMNS: tuple[str, ...] = (
    "proposal_id",
    "proposal_slug",
    "proposal_title",
    "arm",
    "variation_id",
    "candidate_id",
    "title",
    "description",
    "target_friction_resolved",
    "refinement_archetype",
    "feasibility_assessment",
    "proposition",
)


@dataclasses.dataclass(frozen=True)
class DemographicSegmentSpec:
  """Mapping between approval output column, binary indicator, and label."""

  approval_col: str
  indicator_col: str
  display_name: str


CANONICAL_SEGMENT_SPECS: tuple[DemographicSegmentSpec, ...] = (
    DemographicSegmentSpec("agree_democrat", "seg_democrat", "Democrat"),
    DemographicSegmentSpec(
        "agree_independent", "seg_independent", "Independent"
    ),
    DemographicSegmentSpec("agree_republican", "seg_republican", "Republican"),
    DemographicSegmentSpec("agree_car_access", "seg_car_access", "Car Access"),
    DemographicSegmentSpec("agree_no_car", "seg_no_car", "No-Car"),
    DemographicSegmentSpec("agree_white", "seg_white", "White"),
    DemographicSegmentSpec("agree_non_white", "seg_non_white", "Non-White"),
    DemographicSegmentSpec(
        "agree_lower_income", "seg_lower_income", "Lower-Income"
    ),
    DemographicSegmentSpec(
        "agree_higher_income", "seg_higher_income", "Higher-Income"
    ),
)

NINE_SEGMENTS: tuple[str, ...] = tuple(
    spec.display_name for spec in CANONICAL_SEGMENT_SPECS
)
SEVEN_SEGMENTS: tuple[str, ...] = tuple(
    spec.display_name
    for spec in CANONICAL_SEGMENT_SPECS
    if spec.display_name not in ("Car Access", "No-Car")
)
THREE_PARTY_SEGMENTS: tuple[str, ...] = (
    "Democrat",
    "Independent",
    "Republican",
)

# TODO: Fill with proposal slugs grouped by breakout round number.
ROUND_BUNDLES: dict[int, tuple[str, ...]] = {
    1: (),
    2: (),
    3: (),
}

# TODO: Fill with Thursday breakout round topic descriptions.
THURSDAY_ROUND_TOPICS: dict[int, str] = {}

# TODO: Fill with Tuesday breakout round topic descriptions.
TUESDAY_ROUND_TOPICS: dict[int, str] = {}

# Post-survey proposal approval columns.
# On Thursday and Tuesday, two proposal column slots are reversed under the
# concatenated headers.
# TODO: Fill with Thursday post-survey column index -> proposal slug mappings.
THURSDAY_PROPOSAL_COL_TO_SLUG: dict[int, str] = {}

# TODO: Fill with Tuesday post-survey column index -> proposal slug mappings.
TUESDAY_PROPOSAL_COL_TO_SLUG: dict[int, str] = {}


@dataclasses.dataclass(frozen=True)
class ProposalItem:
  """One actionable proposal deliberated in a Chattanooga breakout round."""

  slug: str
  round_number: int
  title: str
  text: str
  origin_category: str = ""
  topic: str = ""


@dataclasses.dataclass(frozen=True)
class CorpusCensus:
  """Verified ground-truth room summary census for one deliberation day."""

  total_rooms: int
  total_entries: int
  substantive_entries: int
  placeholder_entries: int
  round_census: Mapping[int, Mapping[str, int]]
  total_speaker_labels: int
  substantive_personas: int
  placeholder_only_labels: int
  persona_distribution: Mapping[int, int]


@dataclasses.dataclass(frozen=True)
class CohortPaths:
  """Caller-supplied file paths for executing a single cohort run."""

  crosswalk_csv: pathlib.Path
  p2b_dialogue_csv: pathlib.Path
  p2a_presurvey_csv: pathlib.Path
  slate_json: pathlib.Path | None = None
  p1_survey_path: pathlib.Path | None = None
  p2c_postsurvey_csv: pathlib.Path | None = None
  summaries_json: pathlib.Path | None = None
  jury_csv: pathlib.Path | None = None


def namespaced_persona_id(namespace: str, label_number: int | str) -> str:
  """Returns a cohort-namespaced persona ID such as `TUE-P094`.

  Args:
    namespace: Short cohort prefix (for example, `TUE` or `THU`).
    label_number: Numeric speaker index parsed from transcript labels.

  Returns:
    Zero-padded persona identifier matching crosswalk `dialogue_participant_id`.
  """
  return f"{namespace}-P{int(label_number):03d}"


def load_proposal_slate(
    json_path: str | pathlib.Path,
    round_topics: Mapping[int, str] | None = None,
) -> tuple[ProposalItem, ...]:
  """Loads and validates a Chattanooga proposal slate JSON file.

  Expected JSON schema: a list of proposal objects matching `ROUND_BUNDLES`,
  each containing `proposal_id` (or `slug`), `round`, `title`, and `text`
  (and optional `origin_category`).

  Args:
    json_path: Path to the proposal slate JSON file.
    round_topics: Optional mapping of round number (1..3) to round topic label.

  Returns:
    Tuple of `ProposalItem` instances in canonical round/slide order.

  Raises:
    FileNotFoundError: If `json_path` does not exist.
    ValueError: If the slate does not match the configured `ROUND_BUNDLES`
      structure.
  """
  path = pathlib.Path(json_path)
  if not path.exists():
    raise FileNotFoundError(f"Proposal slate file not found: {path}")

  raw_items = json.loads(path.read_text())
  expected_count = sum(len(slugs) for slugs in ROUND_BUNDLES.values())
  if len(raw_items) != expected_count:
    raise ValueError(
        f"Expected {expected_count} proposals in slate, found {len(raw_items)}."
    )

  topics = round_topics or THURSDAY_ROUND_TOPICS
  by_slug: dict[str, ProposalItem] = {}
  for item in raw_items:
    round_num = int(item["round"])
    raw_slug = item.get("slug") or item.get("proposal_id")
    if not raw_slug:
      raise ValueError(
          f"Proposal item missing 'slug' or 'proposal_id': {item!r}."
      )
    proposal = ProposalItem(
        slug=str(raw_slug),
        round_number=round_num,
        title=item["title"],
        text=item["text"],
        origin_category=item.get("origin_category", ""),
        topic=item.get("topic") or topics.get(round_num, ""),
    )
    by_slug[proposal.slug] = proposal

  for round_num, expected_slugs in ROUND_BUNDLES.items():
    actual_slugs = {
        prop.slug for prop in by_slug.values() if prop.round_number == round_num
    }
    if actual_slugs != set(expected_slugs):
      raise ValueError(
          f"Round {round_num} slug mismatch: expected {list(expected_slugs)},"
          f" got {sorted(actual_slugs)}."
      )

  ordered: list[ProposalItem] = []
  for round_num in (1, 2, 3):
    for slug in ROUND_BUNDLES[round_num]:
      ordered.append(by_slug[slug])
  return tuple(ordered)


@dataclasses.dataclass(frozen=True)
class CohortConfig:
  """Cohort-specific metadata and verified invariants for one dialogue day."""

  name: str
  attended_day: str
  id_namespace: str | None
  census: CorpusCensus
  round_topics: Mapping[int, str]
  crosswalk_persona_column: str
  postsurvey_persona_column: str
  omitted_persona_ids: frozenset[str]
  expected_n: int
  expected_segment_counts: Mapping[str, int]
  expected_phase1_matches: int
  postsurvey_col_to_slug: Mapping[int, str]
  notes: str = dataclasses.field(default="", compare=False)

  def load_slate(
      self, slate_path: str | pathlib.Path
  ) -> tuple[ProposalItem, ...]:
    """Loads this cohort's deliberated proposal slate from `slate_path`."""
    return load_proposal_slate(slate_path, round_topics=self.round_topics)

  def filter_crosswalk(self, crosswalk_df: pd.DataFrame) -> pd.DataFrame:
    """Returns a copy of the crosswalk rows belonging to this cohort.

    Thursday preserves the legacy `dialogue_day` substring filter when that
    column is present; other cohorts filter on exact `attended_day`.

    Args:
      crosswalk_df: Multi-day participant crosswalk DataFrame.

    Returns:
      A filtered copy of `crosswalk_df` for this cohort.
    """
    if self.name == "thursday" and "dialogue_day" in crosswalk_df.columns:
      mask = (
          crosswalk_df["dialogue_day"]
          .astype(str)
          .str.contains("Thu", case=False, na=False)
      )
    else:
      mask = crosswalk_df["attended_day"].astype(str) == self.attended_day
    return crosswalk_df[mask].copy()


THURSDAY_CENSUS = CorpusCensus(
    total_rooms=54,
    total_entries=349,
    substantive_entries=331,
    placeholder_entries=18,
    round_census={
        1: {"substantive": 114, "placeholders": 6},
        2: {"substantive": 108, "placeholders": 6},
        3: {"substantive": 109, "placeholders": 6},
    },
    total_speaker_labels=121,
    substantive_personas=116,
    placeholder_only_labels=5,
    persona_distribution={3: 103, 2: 9, 1: 4},
)

TUESDAY_CENSUS = CorpusCensus(
    total_rooms=51,
    total_entries=322,
    substantive_entries=316,
    placeholder_entries=6,
    round_census={
        1: {"substantive": 103, "placeholders": 5},
        2: {"substantive": 108, "placeholders": 0},
        3: {"substantive": 105, "placeholders": 1},
    },
    total_speaker_labels=116,
    substantive_personas=116,
    placeholder_only_labels=0,
    persona_distribution={3: 91, 2: 18, 1: 7},
)

THURSDAY = CohortConfig(
    name="thursday",
    attended_day="Thursday",
    id_namespace=None,
    census=THURSDAY_CENSUS,
    round_topics=THURSDAY_ROUND_TOPICS,
    crosswalk_persona_column="transcript_label",
    postsurvey_persona_column="transcript_label",
    omitted_persona_ids=frozenset({
        "Participant 18",
        "Participant 36",
        "Participant 63",
        "Participant 88",
        "Participant 91",
        "Participant 117",
    }),
    expected_n=110,
    expected_segment_counts={
        "Democrat": 43,
        "Independent": 39,
        "Republican": 28,
        "Car Access": 100,
        "No-Car": 10,
        "White": 79,
        "Non-White": 27,
        "Lower-Income": 37,
        "Higher-Income": 67,
    },
    expected_phase1_matches=46,
    postsurvey_col_to_slug=THURSDAY_PROPOSAL_COL_TO_SLUG,
    notes=(
        "N=110 = 116 Thursday breakout speakers minus 6 labels lacking"
        " crosswalk demographic records."
    ),
)

TUESDAY = CohortConfig(
    name="tuesday",
    attended_day="Tuesday",
    id_namespace="TUE",
    census=TUESDAY_CENSUS,
    round_topics=TUESDAY_ROUND_TOPICS,
    crosswalk_persona_column="dialogue_participant_id",
    postsurvey_persona_column="dialogue_participant_id",
    omitted_persona_ids=frozenset({
        "TUE-P014",
        "TUE-P021",
        "TUE-P058",
        "TUE-P081",
        "TUE-P119",
    }),
    expected_n=111,
    expected_segment_counts={
        "Democrat": 42,
        "Independent": 44,
        "Republican": 25,
        "Car Access": 99,
        "No-Car": 12,
        "White": 69,
        "Non-White": 41,
        "Lower-Income": 40,
        "Higher-Income": 63,
    },
    expected_phase1_matches=36,
    postsurvey_col_to_slug=TUESDAY_PROPOSAL_COL_TO_SLUG,
    notes=(
        "N=111 = 116 Tuesday breakout speakers minus 5 labels lacking"
        " crosswalk records; plenary-only speakers without breakout statements"
        " are excluded."
    ),
)

COHORTS: Mapping[str, CohortConfig] = {
    "thursday": THURSDAY,
    "tuesday": TUESDAY,
}


def get_cohort(name: str) -> CohortConfig:
  """Returns the cohort configuration for `name` (`thursday` or `tuesday`).

  Args:
    name: Case-insensitive cohort identifier.

  Returns:
    Matching `CohortConfig`.

  Raises:
    ValueError: If `name` does not match a known cohort.
  """
  try:
    return COHORTS[name.lower()]
  except KeyError as exc:
    raise ValueError(
        f"Unknown cohort {name!r}; expected one of {sorted(COHORTS)}."
    ) from exc


def export_per_proposal_jsons(
    slate_path: str | pathlib.Path,
    output_dir: str | pathlib.Path,
    cohort: CohortConfig = THURSDAY,
) -> list[pathlib.Path]:
  """Splits a proposal slate JSON into per-proposal JSON files.

  Each emitted file (`<output_dir>/<slug>.json`) contains `proposal_id`,
  `slug`, `round`, `title`, `text`, and `topic` for use with
  `src.transcripts.segment_synthesis --proposal_json`.

  Args:
    slate_path: Path to the proposal slate JSON file.
    output_dir: Directory where per-proposal JSON files will be written.
    cohort: Cohort configuration supplying round topic metadata.

  Returns:
    Ordered list of written JSON paths.
  """
  slate = cohort.load_slate(slate_path)
  out_dir = pathlib.Path(output_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  written: list[pathlib.Path] = []
  for proposal in slate:
    payload = {
        "proposal_id": proposal.slug,
        "slug": proposal.slug,
        "round": proposal.round_number,
        "title": proposal.title,
        "text": proposal.text,
        "topic": proposal.topic,
    }
    target = out_dir / f"{proposal.slug}.json"
    target.write_text(json.dumps(payload, indent=2))
    written.append(target)
  return written


def prepare_stance_inputs(
    slate_path: str | pathlib.Path,
    room_summaries_path: str | pathlib.Path,
    output_dir: str | pathlib.Path,
    cohort: CohortConfig = THURSDAY,
) -> dict[str, pathlib.Path]:
  """Prepares normalized slate and round-scoped room/proposal JSON inputs.

  Writes:
  - `normalized_slate.json`: Full proposal slate containing `proposal_id`,
    `slug`, `round`, `title`, `text`, `topic`, and `companion_proposals` for
    `src.proposition_refinement.agentic.refiner`.
  - `round_{1,2,3}_proposals.json`: Round-scoped proposal lists containing
    `proposal_id`, `title`, `text`, and `topic` for
    `src.transcripts.stance_classifier`.
  - `round_{1,2,3}_rooms.json`: Round-scoped breakout room summaries with
    Plenary rooms, non-resident speakers (Facilitator/Staff/Mayor), and
    `"Also present"` placeholders removed.

  Args:
    slate_path: Path to the proposal slate JSON file.
    room_summaries_path: Path to Stage 1 `room_summaries.json`.
    output_dir: Directory where normalized round input files will be written.
    cohort: Cohort configuration supplying round topic metadata.

  Returns:
    Mapping of output artifact keys (`normalized_slate`, `round_1_proposals`,
    `round_1_rooms`, etc.) to written file paths.

  Raises:
    FileNotFoundError: If `slate_path` or `room_summaries_path` is missing.
    ValueError: If the room summaries JSON is malformed or a non-plenary room
      header lacks a valid round number (1..3).
  """
  slate = cohort.load_slate(slate_path)
  summaries_path = pathlib.Path(room_summaries_path)
  if not summaries_path.is_file():
    raise FileNotFoundError(f"Room summaries file not found: {summaries_path}")

  raw_rooms = json.loads(summaries_path.read_text())
  if not isinstance(raw_rooms, list):
    raise ValueError("Room summaries JSON must contain a top-level list.")

  out_dir = pathlib.Path(output_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  written: dict[str, pathlib.Path] = {}

  proposals_by_round: dict[int, list[ProposalItem]] = {
      round_num: [] for round_num in _ROUND_NUMBERS
  }
  for proposal in slate:
    proposals_by_round[proposal.round_number].append(proposal)

  normalized_slate_payload: list[dict[str, Any]] = []
  for proposal in slate:
    siblings = [
        {
            "proposal_id": sibling.slug,
            "title": sibling.title,
            "statement": sibling.text,
        }
        for sibling in proposals_by_round[proposal.round_number]
        if sibling.slug != proposal.slug
    ]
    normalized_slate_payload.append({
        "proposal_id": proposal.slug,
        "slug": proposal.slug,
        "round": proposal.round_number,
        "title": proposal.title,
        "text": proposal.text,
        "topic": proposal.topic,
        "companion_proposals": siblings,
    })

  normalized_slate_path = out_dir / "normalized_slate.json"
  normalized_slate_path.write_text(
      json.dumps(normalized_slate_payload, indent=2)
  )
  written["normalized_slate"] = normalized_slate_path

  rooms_by_round: dict[int, list[dict[str, Any]]] = {
      round_num: [] for round_num in _ROUND_NUMBERS
  }
  skipped_plenary = 0
  for entry in raw_rooms:
    if not isinstance(entry, Mapping):
      continue
    header = str(entry.get("room_header", "")).strip()
    if _PLENARY_HEADER_RE.search(header):
      skipped_plenary += 1
      continue
    round_match = _ROUND_NUM_RE.search(header)
    if not round_match:
      raise ValueError(
          f"Could not parse round number from breakout room header: {header!r}."
      )
    round_num = int(round_match.group(1))
    if round_num not in rooms_by_round:
      raise ValueError(
          f"Unexpected round number {round_num} in room header: {header!r}."
      )

    raw_summaries = entry.get("summaries", {})
    if not isinstance(raw_summaries, Mapping):
      continue
    filtered_summaries: dict[str, str] = {}
    for speaker, text in raw_summaries.items():
      if not isinstance(text, str):
        continue
      clean_speaker = str(speaker).strip()
      if not _RESIDENT_SPEAKER_RE.match(clean_speaker):
        continue
      clean_text = text.strip()
      if not clean_text or _ALSO_PRESENT_RE.search(clean_text):
        continue
      filtered_summaries[clean_speaker] = clean_text

    if filtered_summaries:
      rooms_by_round[round_num].append({
          "room_header": header,
          "summaries": filtered_summaries,
      })

  for round_num in _ROUND_NUMBERS:
    round_props_payload = [
        {
            "proposal_id": proposal.slug,
            "title": proposal.title,
            "text": proposal.text,
            "topic": proposal.topic,
        }
        for proposal in proposals_by_round[round_num]
    ]
    props_path = out_dir / f"round_{round_num}_proposals.json"
    props_path.write_text(json.dumps(round_props_payload, indent=2))
    written[f"round_{round_num}_proposals"] = props_path

    rooms_path = out_dir / f"round_{round_num}_rooms.json"
    rooms_path.write_text(json.dumps(rooms_by_round[round_num], indent=2))
    written[f"round_{round_num}_rooms"] = rooms_path

  logging.info(
      "Prepared round-scoped stance inputs in %s (skipped %d plenary rooms;"
      " breakout rooms by round: %s).",
      out_dir,
      skipped_plenary,
      {r: len(rooms_by_round[r]) for r in _ROUND_NUMBERS},
  )
  return written


def merge_stance_classifications(
    round_stance_paths: Sequence[str | pathlib.Path],
    output_path: str | pathlib.Path,
) -> dict[str, dict[str, str]]:
  """Merges per-round stance classification JSON files into one dictionary.

  Args:
    round_stance_paths: Paths to per-round `stance_classifications.json` files.
    output_path: Destination JSON file path for the unified mapping.

  Returns:
    Unified mapping of `proposal_id -> {statement_id -> stance}`.

  Raises:
    FileNotFoundError: If any input path does not exist.
    ValueError: If `round_stance_paths` is empty, any file is malformed, or a
      `proposal_id` appears in multiple input files.
  """
  if not round_stance_paths:
    raise ValueError("round_stance_paths must contain at least one JSON file.")

  merged: dict[str, dict[str, str]] = {}
  for raw_path in round_stance_paths:
    path = pathlib.Path(raw_path)
    if not path.is_file():
      raise FileNotFoundError(f"Stance classification file not found: {path}")
    payload = json.loads(path.read_text())
    if not isinstance(payload, Mapping):
      raise ValueError(
          f"Expected top-level JSON object in {path}, got"
          f" {type(payload).__name__}."
      )
    for proposal_id, ratings in payload.items():
      prop_key = str(proposal_id)
      if prop_key in merged:
        raise ValueError(
            f"Duplicate proposal_id {prop_key!r} found while merging stance"
            " classifications."
        )
      if not isinstance(ratings, Mapping):
        raise ValueError(
            f"Expected stance mapping for proposal {prop_key!r} in {path}."
        )
      merged[prop_key] = {
          str(stmt_id): str(stance) for stmt_id, stance in ratings.items()
      }

  out_file = pathlib.Path(output_path)
  out_file.parent.mkdir(parents=True, exist_ok=True)
  out_file.write_text(json.dumps(merged, indent=2))
  logging.info(
      "Merged stance classifications for %d proposals into %s.",
      len(merged),
      out_file,
  )
  return merged


def flatten_refined_variations_to_csv(
    refined_json_path: str | pathlib.Path,
    output_csv_path: str | pathlib.Path,
    arm: str = "agentic",
    slate_path: str | pathlib.Path | None = None,
    cohort: CohortConfig = THURSDAY,
) -> pd.DataFrame:
  """Flattens `refined_variations.json` from agentic refinement into a CSV.

  Uses `post_simplified_statement`, `statement`, or `description` verbatim as
  `proposition` without prepending the variation title. When `slate_path` is
  supplied, prepends one `arm="baseline"` row per proposal present in the
  refined results so downstream within-arm bridging and baseline comparisons run
  without missing-column errors.

  Args:
    refined_json_path: Path to combined `refined_variations.json` written by
      `src.proposition_refinement.agentic.refiner`.
    output_csv_path: Target CSV path for downstream simplification and
      Simulated Jury evaluation.
    arm: Experimental arm label assigned to refined variations (default
      `"agentic"`).
    slate_path: Optional path to the proposal slate JSON used to prepend one
      baseline row per refined proposal.
    cohort: Cohort configuration used when loading `slate_path`.

  Returns:
    DataFrame of flattened candidate variations (and optional baseline rows).

  Raises:
    ValueError: If `slate_path` is provided and a proposal in
      `refined_json_path` is not present in the slate.
  """
  raw_results = json.loads(pathlib.Path(refined_json_path).read_text())
  slate_by_slug: dict[str, ProposalItem] | None = (
      {proposal.slug: proposal for proposal in cohort.load_slate(slate_path)}
      if slate_path is not None
      else None
  )

  rows: list[dict[str, str]] = []
  emitted_baselines: set[str] = set()
  for entry in raw_results:
    proposal_id = str(entry.get("proposal_id") or entry.get("slug") or "")
    proposal_title = str(entry.get("proposal_title") or proposal_id)

    if slate_by_slug is not None and proposal_id not in emitted_baselines:
      base_prop = slate_by_slug.get(proposal_id)
      if base_prop is None:
        raise ValueError(
            f"Proposal {proposal_id!r} from refined variations was not found"
            " in the supplied slate."
        )
      rows.append({
          "proposal_id": base_prop.slug,
          "proposal_slug": base_prop.slug,
          "proposal_title": base_prop.title,
          "arm": "baseline",
          "variation_id": f"{base_prop.slug}_baseline",
          "candidate_id": "baseline",
          "title": base_prop.title,
          "description": base_prop.text,
          "target_friction_resolved": "Deliberated Baseline Proposal",
          "refinement_archetype": "Baseline",
          "feasibility_assessment": "Deliberated baseline proposal.",
          "proposition": base_prop.text,
      })
      emitted_baselines.add(proposal_id)

    for variation in entry.get("variations", ()):
      title = str(variation.get("title", "")).strip()
      description = str(variation.get("description", "")).strip()
      proposition = (
          str(variation.get("post_simplified_statement") or "").strip()
          or str(variation.get("statement") or "").strip()
          or description
      )
      rows.append({
          "proposal_id": proposal_id,
          "proposal_slug": proposal_id,
          "proposal_title": proposal_title,
          "arm": arm,
          "variation_id": str(variation.get("variation_id", "")),
          "candidate_id": str(variation.get("candidate_id", "")),
          "title": title,
          "description": description,
          "target_friction_resolved": str(
              variation.get("target_friction_resolved", "")
          ),
          "refinement_archetype": str(
              variation.get("refinement_archetype", "")
          ),
          "feasibility_assessment": str(
              variation.get("feasibility_assessment", "")
          ),
          "proposition": proposition,
      })

  df = pd.DataFrame(rows, columns=list(_FLATTENED_VARIATION_COLUMNS))
  out_path = pathlib.Path(output_csv_path)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  df.to_csv(out_path, index=False)
  logging.info(
      "Wrote %d flattened candidate rows to %s.", df.shape[0], out_path
  )
  return df


def main(argv: Sequence[str] | None = None) -> None:
  """CLI helper for slate normalization, round prep, stance merge, flatten."""
  parser = argparse.ArgumentParser(
      description="Chattanooga cohort proposal slate and variation utilities."
  )
  parser.add_argument(
      "--mode",
      required=True,
      choices=[
          "export_proposals",
          "flatten_variations",
          "prepare_round_inputs",
          "merge_stances",
      ],
      help="Helper mode to execute.",
  )
  parser.add_argument(
      "--cohort",
      default="thursday",
      choices=sorted(COHORTS),
      help="Dialogue-day cohort for slate and round topic metadata.",
  )
  parser.add_argument(
      "--input_json",
      default=None,
      help=(
          "Path to input slate JSON (export_proposals / prepare_round_inputs)"
          " or refined_variations.json (flatten_variations)."
      ),
  )
  parser.add_argument(
      "--input_jsons",
      nargs="+",
      default=None,
      help="Paths to per-round stance classification JSONs (merge_stances).",
  )
  parser.add_argument(
      "--room_summaries_json",
      default=None,
      help="Path to Stage 1 room_summaries.json (prepare_round_inputs mode).",
  )
  parser.add_argument(
      "--slate_json",
      default=None,
      help=(
          "Optional proposal slate JSON for prepending baseline rows"
          " (flatten_variations mode)."
      ),
  )
  parser.add_argument(
      "--arm",
      default="agentic",
      help="Arm label assigned to refined variations (flatten_variations).",
  )
  parser.add_argument(
      "--output_path",
      required=True,
      help=(
          "Target output directory (export_proposals / prepare_round_inputs),"
          " CSV (flatten_variations), or JSON (merge_stances)."
      ),
  )
  args = parser.parse_args(argv)

  logging.basicConfig(
      level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
  )
  cohort = get_cohort(args.cohort)
  if args.mode == "export_proposals":
    if not args.input_json:
      raise ValueError("export_proposals mode requires --input_json.")
    written = export_per_proposal_jsons(
        args.input_json, args.output_path, cohort=cohort
    )
    logging.info("Exported %d per-proposal JSON files.", len(written))
    return

  if args.mode == "prepare_round_inputs":
    if not args.input_json or not args.room_summaries_json:
      raise ValueError(
          "prepare_round_inputs mode requires --input_json and"
          " --room_summaries_json."
      )
    prepare_stance_inputs(
        slate_path=args.input_json,
        room_summaries_path=args.room_summaries_json,
        output_dir=args.output_path,
        cohort=cohort,
    )
    return

  if args.mode == "merge_stances":
    if not args.input_jsons:
      raise ValueError("merge_stances mode requires --input_jsons.")
    merge_stance_classifications(args.input_jsons, args.output_path)
    return

  if not args.input_json:
    raise ValueError("flatten_variations mode requires --input_json.")
  flatten_refined_variations_to_csv(
      refined_json_path=args.input_json,
      output_csv_path=args.output_path,
      arm=args.arm,
      slate_path=args.slate_json,
      cohort=cohort,
  )


if __name__ == "__main__":
  main()
