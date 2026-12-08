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

"""Phase 2A pre-survey proposal refinement adapter for Chattanooga.

Adapts the Phase 2A Remesh pre-deliberation survey export (12 metadata header
rows) into inputs for the modernized agentic proposal refinement, plain-English
simplification, and Simulated Jury MinMax bridging pipeline:
- `--mode prepare`: Parses pre-survey respondents, computes empirical baseline
  approval and 9-Segment / 7-Segment MinMax bridging tables, writes per-proposal
  demographic feedback dossiers and a normalized proposal slate JSON for
  `src.proposition_refinement.agentic.refiner`, and writes per-proposal
  target-ablated resident jury CSVs (`participants_presurvey_<proposal_id>.csv`)
  strictly omitting ZIP codes and the target proposal's own vote and rationale.
- `--mode split_candidates_by_proposal`: Splits a multi-proposal candidate CSV
  into per-proposal CSV files so each proposal is evaluated against its matching
  target-ablated jury panel.
- `--mode combine_results`: Combines per-proposal Simulated Jury bridging CSVs
  into a single ordered deliverable table, optionally merging empirical
  pre-survey baseline deltas and marking top-bridging refined candidates.
"""

import argparse
import collections
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import itertools
import json
import logging
import pathlib
import re
from typing import Any

import pandas as pd

from predictive_agreement import cohort_config
from predictive_agreement import longitudinal_dialogue_jury

# Define column indices for the 107-column Phase 2A Remesh export (omitting ZIP Col 7).
P2A_PARTICIPANT_ID_COL = 2
P2A_AGE_COL = 8
P2A_GENDER_COL = 9
P2A_RACE_COL = 10
P2A_PARTY_COL = 11

DEFAULT_MAX_RATIONALES_PER_STANCE = 25

_P2A_BUDGET_RANK_COLS = range(28, 38)
_P2A_FUNDING_RANK_COLS = range(38, 45)
_LOCAL_ZIP_RE = re.compile(r"\b374\d{2}\b")
_SAFE_PROPOSAL_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_MISSING_TOKENS = frozenset({"", "--", "not displayed"})

_STANCE_DISPLAY_ORDER: tuple[tuple[int, str], ...] = (
    (-1, "Oppose"),
    (0, "Not sure"),
    (1, "Support"),
)

_SEGMENT_GRIDS: Mapping[str, tuple[str, tuple[str, ...]]] = {
    "9seg": ("9-Segment", cohort_config.NINE_SEGMENTS),
    "7seg": ("7-Segment", cohort_config.SEVEN_SEGMENTS),
}

# TODO: Fill with Phase 2A civic attitude item (label, col_index) pairs.
_P2A_CIVIC_ITEMS: tuple[tuple[str, int], ...] = ()

# TODO: Fill with Phase 2A tradeoff item (label, col_index) pairs.
_P2A_TRADEOFF_ITEMS: tuple[tuple[str, int], ...] = ()

# TODO: Fill with Phase 2A open-ended brainstorm item (label, col_index) pairs.
_P2A_BRAINSTORM_ITEMS: tuple[tuple[str, int], ...] = ()

_P2A_SPEC_BY_KEY: Mapping[str, longitudinal_dialogue_jury.P2aProposalSpec] = {
    spec.key: spec for spec in longitudinal_dialogue_jury.P2A_PROPOSAL_SPECS
}

_CANONICAL_PROPOSAL_ORDER: Mapping[str, int] = {
    slug: idx
    for idx, slug in enumerate(
        itertools.chain.from_iterable(
            cohort_config.ROUND_BUNDLES[round_num] for round_num in (1, 2, 3)
        )
    )
}


@dataclasses.dataclass(frozen=True, slots=True)
class PresurveyParticipant:
  """One parsed Phase 2A pre-survey resident with demographic indicators."""

  participant_id: str
  sample_provider_id: str
  party: str
  race: str
  car_access: str
  income_bracket: str
  income_display: str
  age: str
  sex: str
  segments: Mapping[str, int]
  civic_items: tuple[tuple[str, str], ...]
  tradeoff_items: tuple[tuple[str, str], ...]
  budget_rankings: tuple[str, ...]
  funding_rankings: tuple[str, ...]
  brainstorm_items: tuple[tuple[str, str], ...]
  proposal_votes: Mapping[str, str]
  proposal_rationales: Mapping[str, str]


@dataclasses.dataclass(frozen=True, slots=True)
class PresurveyPreparedArtifacts:
  """Output paths emitted by `prepare_presurvey_refinement_inputs`."""

  proposals_json: pathlib.Path
  baseline_support_csv: pathlib.Path
  dossier_paths: Mapping[str, pathlib.Path]
  jury_csv_paths: Mapping[str, pathlib.Path]
  manifest_json: pathlib.Path


def _validate_segment_mode(segment_mode: str) -> str:
  """Validates and normalizes `segment_mode` to `9seg` or `7seg`."""
  normalized = segment_mode.strip().lower()
  if normalized not in _SEGMENT_GRIDS:
    raise ValueError(
        f"Unsupported segment_mode {segment_mode!r}; expected '9seg' or '7seg'."
    )
  return normalized


def _clean_remesh_cell(row: Sequence[str], col_idx: int) -> str:
  """Returns stripped Remesh cell text at `col_idx`, dropping missing tokens."""
  if len(row) <= col_idx:
    return ""
  text = longitudinal_dialogue_jury.clean_text(row[col_idx])
  if text.lower() in _MISSING_TOKENS:
    return ""
  return text


def _classify_trinary_vote(raw_vote: str) -> int | None:
  """Encodes a raw trinary vote into +1, -1, 0, or None when absent."""
  lowered = raw_vote.strip().lower()
  if not lowered or lowered in _MISSING_TOKENS:
    return None
  if "neither" in lowered or "not sure" in lowered or "unsure" in lowered:
    return 0
  if "oppose" in lowered or "disagree" in lowered:
    return -1
  if "support" in lowered or "agree" in lowered:
    return 1
  return 0


def build_presurvey_proposals_slate(
    slate_json_path: str | pathlib.Path,
) -> tuple[cohort_config.ProposalItem, ...]:
  """Loads and validates the Phase 2A proposal slate in canonical order.

  Proposal texts are intentionally supplied via an external JSON file rather
  than hardcoded in source. Delegates validation of the configured round bundle
  structure to `cohort_config.load_proposal_slate`.

  Args:
    slate_json_path: Path to a proposal slate JSON file.

  Returns:
    Tuple of `cohort_config.ProposalItem` entries ordered by Rounds 1 to 3.
  """
  return cohort_config.load_proposal_slate(
      slate_json_path, round_topics=cohort_config.THURSDAY_ROUND_TOPICS
  )


def build_normalized_slate_payload(
    slate: Sequence[cohort_config.ProposalItem],
) -> list[dict[str, Any]]:
  """Formats a proposal slate with same-round `companion_proposals`.

  The emitted records satisfy both
  `src.proposition_refinement.agentic.refiner.load_proposals` and
  `cohort_config.load_proposal_slate`.

  Args:
    slate: Ordered sequence of `cohort_config.ProposalItem` entries.

  Returns:
    JSON-serializable list of normalized actionable proposal records.
  """
  by_round: dict[int, list[cohort_config.ProposalItem]] = (
      collections.defaultdict(list)
  )
  for proposal in slate:
    by_round[proposal.round_number].append(proposal)

  payload: list[dict[str, Any]] = []
  for proposal in slate:
    companions = [
        {
            "proposal_id": sibling.slug,
            "title": sibling.title,
            "statement": sibling.text,
        }
        for sibling in by_round[proposal.round_number]
        if sibling.slug != proposal.slug
    ]
    payload.append({
        "proposal_id": proposal.slug,
        "slug": proposal.slug,
        "round": proposal.round_number,
        "title": proposal.title,
        "text": proposal.text,
        "topic": proposal.topic,
        "companion_proposals": companions,
    })
  return payload


def _classify_presurvey_demographics(
    row_values: Sequence[str],
) -> dict[str, Any]:
  """Classifies one Phase 2A Remesh row into demographic labels and 9 flags."""
  raw_party = _clean_remesh_cell(row_values, P2A_PARTY_COL)
  raw_race = _clean_remesh_cell(row_values, P2A_RACE_COL)
  raw_car = _clean_remesh_cell(
      row_values, longitudinal_dialogue_jury.P2A_CAR_ACCESS_COL
  )
  raw_income = _clean_remesh_cell(
      row_values, longitudinal_dialogue_jury.P2A_INCOME_COL
  )
  raw_age = _clean_remesh_cell(row_values, P2A_AGE_COL)
  raw_sex = _clean_remesh_cell(row_values, P2A_GENDER_COL)

  synthetic_row = pd.Series({
      "party": raw_party,
      "race": raw_race,
      "age": raw_age,
      "sex": raw_sex,
  })
  demographics = longitudinal_dialogue_jury.classify_demographics(
      synthetic_row, row_values
  )

  # Keep absent or unshown party/vehicle fields out of Independent / No-Car.
  if not raw_party:
    demographics["party"] = "Unspecified"
    demographics["seg_democrat"] = 0
    demographics["seg_independent"] = 0
    demographics["seg_republican"] = 0

  if not raw_car:
    demographics["car_access"] = "Unspecified"
    demographics["seg_car_access"] = 0
    demographics["seg_no_car"] = 0

  if not raw_income:
    demographics["income_display"] = demographics["income_bracket"]

  return demographics


def load_presurvey_participants(
    p2a_presurvey_path: str | pathlib.Path,
) -> tuple[PresurveyParticipant, ...]:
  """Loads and parses all resident rows from a Phase 2A Remesh export CSV.

  Skips the 12 Remesh metadata header rows (`P2A_HEADER_ROW_COUNT`), never
  reads the ZIP code column (Col 7), sanitizes all open-text responses with
  `sanitize_no_zips`, and computes all 9 canonical `seg_*` indicators.

  Args:
    p2a_presurvey_path: Path to the Phase 2A Remesh participant CSV export.

  Returns:
    Tuple of parsed `PresurveyParticipant` records.

  Raises:
    FileNotFoundError: If `p2a_presurvey_path` does not exist.
    ValueError: If no non-empty participant rows are found after the headers.
  """
  csv_path = pathlib.Path(p2a_presurvey_path)
  if not csv_path.is_file():
    raise FileNotFoundError(f"Phase 2A pre-survey CSV not found: {csv_path}")

  raw_df = pd.read_csv(
      csv_path,
      header=None,
      skiprows=longitudinal_dialogue_jury.P2A_HEADER_ROW_COUNT,
      dtype=str,
      keep_default_na=False,
      na_values=[""],
  )

  participants: list[PresurveyParticipant] = []
  seen_ids: set[str] = set()
  for row_idx, raw_row in enumerate(
      raw_df.itertuples(index=False, name=None), start=1
  ):
    row_values = [
        longitudinal_dialogue_jury.clean_text(cell) for cell in raw_row
    ]
    if not any(row_values):
      continue

    raw_pid = _clean_remesh_cell(row_values, P2A_PARTICIPANT_ID_COL)
    participant_id = raw_pid or f"presurvey_{row_idx:04d}"
    if participant_id in seen_ids:
      participant_id = f"{participant_id}_{row_idx:04d}"
    seen_ids.add(participant_id)

    demographics = _classify_presurvey_demographics(row_values)
    segments = {
        spec.indicator_col: int(demographics[spec.indicator_col])
        for spec in cohort_config.CANONICAL_SEGMENT_SPECS
    }

    civic_items = tuple(
        (label, value)
        for label, col_idx in _P2A_CIVIC_ITEMS
        if (value := _clean_remesh_cell(row_values, col_idx))
    )
    tradeoff_items = tuple(
        (label, value)
        for label, col_idx in _P2A_TRADEOFF_ITEMS
        if (value := _clean_remesh_cell(row_values, col_idx))
    )
    budget_rankings = tuple(
        value
        for col_idx in _P2A_BUDGET_RANK_COLS
        if (value := _clean_remesh_cell(row_values, col_idx))
    )
    funding_rankings = tuple(
        value
        for col_idx in _P2A_FUNDING_RANK_COLS
        if (value := _clean_remesh_cell(row_values, col_idx))
    )
    brainstorm_items = tuple(
        (label, longitudinal_dialogue_jury.sanitize_no_zips(value))
        for label, col_idx in _P2A_BRAINSTORM_ITEMS
        if (value := _clean_remesh_cell(row_values, col_idx))
    )

    proposal_votes: dict[str, str] = {}
    proposal_rationales: dict[str, str] = {}
    for spec in longitudinal_dialogue_jury.P2A_PROPOSAL_SPECS:
      proposal_votes[spec.key] = _clean_remesh_cell(row_values, spec.vote_col)
      raw_reason = _clean_remesh_cell(row_values, spec.reason_col)
      proposal_rationales[spec.key] = (
          longitudinal_dialogue_jury.sanitize_no_zips(raw_reason)
          if raw_reason
          else ""
      )

    participants.append(
        PresurveyParticipant(
            participant_id=participant_id,
            sample_provider_id=_clean_remesh_cell(
                row_values,
                longitudinal_dialogue_jury.P2A_SAMPLE_PROVIDER_ID_COL,
            ),
            party=demographics["party"],
            race=demographics["race"],
            car_access=demographics["car_access"],
            income_bracket=demographics["income_bracket"],
            income_display=demographics["income_display"],
            age=demographics["age"],
            sex=demographics["sex"],
            segments=segments,
            civic_items=civic_items,
            tradeoff_items=tradeoff_items,
            budget_rankings=budget_rankings,
            funding_rankings=funding_rankings,
            brainstorm_items=brainstorm_items,
            proposal_votes=proposal_votes,
            proposal_rationales=proposal_rationales,
        )
    )

  if not participants:
    raise ValueError(
        f"No participant rows found after metadata headers in {csv_path}."
    )
  return tuple(participants)


def _compute_proposal_segment_stats(
    participants: Sequence[PresurveyParticipant],
    proposal_slug: str,
) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
  """Tallies overall and per-segment trinary vote counts for one proposal."""
  overall = {"support": 0, "oppose": 0, "unsure": 0, "total": 0}
  by_segment: dict[str, dict[str, int]] = {
      spec.display_name: {"support": 0, "oppose": 0, "unsure": 0, "total": 0}
      for spec in cohort_config.CANONICAL_SEGMENT_SPECS
  }

  for participant in participants:
    encoded = _classify_trinary_vote(
        participant.proposal_votes.get(proposal_slug, "")
    )
    if encoded is None:
      continue

    overall["total"] += 1
    if encoded == 1:
      overall["support"] += 1
    elif encoded == -1:
      overall["oppose"] += 1
    else:
      overall["unsure"] += 1

    for spec in cohort_config.CANONICAL_SEGMENT_SPECS:
      if participant.segments.get(spec.indicator_col) != 1:
        continue
      seg_tally = by_segment[spec.display_name]
      seg_tally["total"] += 1
      if encoded == 1:
        seg_tally["support"] += 1
      elif encoded == -1:
        seg_tally["oppose"] += 1
      else:
        seg_tally["unsure"] += 1

  return overall, by_segment


def _min_segment_rate(
    segment_names: Sequence[str],
    by_segment: Mapping[str, Mapping[str, int]],
) -> tuple[str, float]:
  """Returns `(bottleneck_segment, min_rate)` over populated segments."""
  populated = [
      (name, by_segment[name]["support"] / by_segment[name]["total"])
      for name in segment_names
      if by_segment[name]["total"] > 0
  ]
  if not populated:
    return "", 0.0
  # Break ties deterministically by segment display name.
  return min(populated, key=lambda item: (item[1], item[0]))


def compute_presurvey_baseline_support(
    participants: Sequence[PresurveyParticipant],
    slate: Sequence[cohort_config.ProposalItem],
) -> pd.DataFrame:
  """Computes empirical Phase 2A baseline approval and MinMax bridging metrics.

  Preserves full trinary vote counts (`support_count`, `oppose_count`,
  `unsure_count`) before late collapse to approval rates across the 9-Segment,
  7-Segment, and 3-Party demographic grids.

  Args:
    participants: Parsed Phase 2A pre-survey respondents.
    slate: Ordered proposal baseline slate.

  Returns:
    DataFrame with one empirical baseline row per proposal in `slate`.
  """
  rows: list[dict[str, Any]] = []
  for proposal in slate:
    overall, by_segment = _compute_proposal_segment_stats(
        participants, proposal.slug
    )
    n_responded = overall["total"]
    overall_approval = (
        overall["support"] / n_responded if n_responded > 0 else 0.0
    )

    bottleneck_9, minmax_9 = _min_segment_rate(
        cohort_config.NINE_SEGMENTS, by_segment
    )
    bottleneck_7, minmax_7 = _min_segment_rate(
        cohort_config.SEVEN_SEGMENTS, by_segment
    )
    _, minmax_3party = _min_segment_rate(
        cohort_config.THREE_PARTY_SEGMENTS, by_segment
    )

    row_data: dict[str, Any] = {
        "proposal_id": proposal.slug,
        "proposal_slug": proposal.slug,
        "proposal_title": proposal.title,
        "round": proposal.round_number,
        "n_responded": n_responded,
        "support_count": overall["support"],
        "oppose_count": overall["oppose"],
        "unsure_count": overall["unsure"],
        "overall_approval": round(overall_approval, 4),
        "minmax_9seg": round(minmax_9, 4),
        "bottleneck_9seg": bottleneck_9,
        "minmax_7seg": round(minmax_7, 4),
        "bottleneck_7seg": bottleneck_7,
        "minmax_3party": round(minmax_3party, 4),
    }
    for spec in cohort_config.CANONICAL_SEGMENT_SPECS:
      seg_tally = by_segment[spec.display_name]
      if seg_tally["total"] > 0:
        row_data[spec.approval_col] = round(
            seg_tally["support"] / seg_tally["total"], 4
        )
      else:
        row_data[spec.approval_col] = float("nan")
    rows.append(row_data)

  return pd.DataFrame(rows)


def format_presurvey_feedback_dossier(
    proposal: cohort_config.ProposalItem,
    participants: Sequence[PresurveyParticipant],
    *,
    segment_mode: str = "9seg",
    max_rationales_per_stance: int = DEFAULT_MAX_RATIONALES_PER_STANCE,
) -> str:
  """Formats one proposal's Phase 2A baseline profile and segment rationales.

  Orders active demographic segments from lowest to highest empirical support so
  bottleneck objections are foregrounded for the agentic refiner.

  Args:
    proposal: Focal `ProposalItem` to summarize.
    participants: Parsed Phase 2A pre-survey respondents.
    segment_mode: Active demographic grid (`"9seg"` or `"7seg"`).
    max_rationales_per_stance: Maximum sanitized rationales listed per stance
      within each demographic segment.

  Returns:
    ZIP-free Markdown dossier ready for `refiner --feedback_dir`.

  Raises:
    ValueError: If `segment_mode` is invalid, `max_rationales_per_stance < 1`,
      or a local ZIP pattern survives sanitization.
  """
  normalized_mode = _validate_segment_mode(segment_mode)
  if isinstance(max_rationales_per_stance, bool) or (
      max_rationales_per_stance < 1
  ):
    raise ValueError(
        "max_rationales_per_stance must be an integer >= 1, got"
        f" {max_rationales_per_stance!r}."
    )

  grid_label, active_segment_names = _SEGMENT_GRIDS[normalized_mode]
  spec_by_name = {
      spec.display_name: spec for spec in cohort_config.CANONICAL_SEGMENT_SPECS
  }

  overall, by_segment = _compute_proposal_segment_stats(
      participants, proposal.slug
  )
  n_responded = overall["total"]
  overall_pct = (
      (overall["support"] / n_responded) * 100.0 if n_responded > 0 else 0.0
  )

  segment_rows: list[tuple[str, float, int, int, int, int]] = []
  for seg_name in active_segment_names:
    tally = by_segment[seg_name]
    if tally["total"] <= 0:
      continue
    pct = (tally["support"] / tally["total"]) * 100.0
    segment_rows.append((
        seg_name,
        pct,
        tally["support"],
        tally["oppose"],
        tally["unsure"],
        tally["total"],
    ))
  segment_rows.sort(key=lambda item: (item[1], item[0]))

  if segment_rows:
    bottleneck_seg, minmax_pct = segment_rows[0][0], segment_rows[0][1]
  else:
    bottleneck_seg, minmax_pct = "None", 0.0

  lines: list[str] = [
      (
          "## Empirical Pre-Survey Baseline Support:"
          f" {proposal.title} (`{proposal.slug}`)"
      ),
      "",
      f'- **Original Proposal Statement:** "{proposal.text}"',
      (
          f"- **Overall Pre-Survey Approval (N={n_responded}):**"
          f" **{overall_pct:.1f}%**"
          f" ({overall['support']} Support, {overall['oppose']} Oppose,"
          f" {overall['unsure']} Not sure)"
      ),
      (
          f"- **{grid_label} MinMax Floor:** **{minmax_pct:.1f}%**"
          f" (Lowest-Support Bottleneck Segment: **{bottleneck_seg}**)"
      ),
      "",
      (
          f"**Demographic Segment Support ({grid_label} Grid,"
          " Lowest-to-Highest):**"
      ),
  ]
  for seg_name, pct, n_s, n_o, n_u, n_tot in segment_rows:
    lines.append(
        f"- **{seg_name}**: **{pct:.1f}% Support**"
        f" ({n_s}/{n_tot} Support, {n_o} Oppose, {n_u} Not sure)"
    )

  lines.extend([
      "",
      "## Participant Pre-Survey Rationales by Demographic Segment",
  ])

  for seg_name, pct, _, _, _, n_tot in segment_rows:
    indicator_col = spec_by_name[seg_name].indicator_col
    by_stance: dict[int, list[tuple[str, str]]] = {
        -1: [],
        0: [],
        1: [],
    }
    for participant in participants:
      if participant.segments.get(indicator_col) != 1:
        continue
      encoded = _classify_trinary_vote(
          participant.proposal_votes.get(proposal.slug, "")
      )
      if encoded is None:
        continue
      raw_reason = participant.proposal_rationales.get(proposal.slug, "")
      cleaned_reason = " ".join(
          longitudinal_dialogue_jury.sanitize_no_zips(raw_reason).split()
      )
      if cleaned_reason:
        by_stance[encoded].append((participant.participant_id, cleaned_reason))

    lines.extend([
        "",
        f"### {seg_name} ({pct:.1f}% Support; n={n_tot})",
    ])
    for stance_code, stance_label in _STANCE_DISPLAY_ORDER:
      quotes = by_stance[stance_code]
      shown = quotes[:max_rationales_per_stance]
      lines.extend([
          "",
          f"**{stance_label} Rationales ({len(shown)} of {len(quotes)}):**",
      ])
      if not shown:
        lines.append("- None recorded.")
      else:
        for pid, quote in shown:
          lines.append(f'- [{pid}]: "{quote}"')

  dossier_text = longitudinal_dialogue_jury.sanitize_no_zips("\n".join(lines))
  if _LOCAL_ZIP_RE.search(dossier_text):
    raise ValueError(
        f"Local ZIP code pattern detected in dossier for {proposal.slug!r}."
    )
  return f"{dossier_text}\n"


def build_target_ablated_survey_text(
    participant: PresurveyParticipant,
    target_proposal_id: str,
) -> str:
  """Builds a ZIP-free Phase 2A persona prompt omitting the target proposal.

  Strictly omits `target_proposal_id`'s own pre-survey vote and rationale from
  `survey_text` to prevent target-data leakage while retaining demographics
  (without ZIP codes), civic outlook, infrastructure trade-offs, budget and
  revenue rankings, open-ended suggestions, and stances/rationales on the
  remaining 11 proposals.

  Args:
    participant: Parsed Phase 2A pre-survey resident.
    target_proposal_id: Canonical proposal slug to ablate from the prompt.

  Returns:
    Sanitized persona profile text ready for `src.simulated_jury.main`.

  Raises:
    ValueError: If `target_proposal_id` is not a recognized Phase 2A proposal
      slug or if a local `374xx` ZIP code survives sanitization.
  """
  if target_proposal_id not in _P2A_SPEC_BY_KEY:
    raise ValueError(
        f"Unknown target_proposal_id {target_proposal_id!r}; expected one of"
        f" {sorted(_P2A_SPEC_BY_KEY)}."
    )

  parts: list[str] = [
      "Resident Background & Pre-Deliberation Civic Profile:",
      "",
      "=== DEMOGRAPHIC PROFILE ===",
      f"- Political Affiliation: {participant.party}",
      f"- Race/Ethnicity: {participant.race}",
      f"- Vehicle Access: {participant.car_access}",
      f"- Household Income: {participant.income_display}",
      f"- Age Cohort: {participant.age or 'Unspecified'}",
      f"- Gender: {participant.sex or 'Unspecified'}",
      "",
      "=== PHASE 2A: PRE-DELIBERATION SURVEY ===",
  ]

  if participant.civic_items:
    parts.append("Civic Optimism & Governance Outlook:")
    parts.extend(f"- {label}: {val}" for label, val in participant.civic_items)
    parts.append("")

  if participant.tradeoff_items:
    parts.append("Infrastructure Values & Trade-Offs:")
    parts.extend(
        f"- {label}: {val}" for label, val in participant.tradeoff_items
    )
    parts.append("")

  if participant.budget_rankings:
    parts.append("Budget & Spending Priorities (Ranked 1-10):")
    parts.extend(
        f"{rank_idx}. {item}"
        for rank_idx, item in enumerate(participant.budget_rankings, start=1)
    )
    parts.append("")

  if participant.funding_rankings:
    parts.append("Preferred Funding Mechanisms (Ranked 1-7):")
    parts.extend(
        f"{rank_idx}. {item}"
        for rank_idx, item in enumerate(participant.funding_rankings, start=1)
    )
    parts.append("")

  # Strictly ablate the target proposal's own vote and rationale.
  other_eval_lines: list[str] = []
  for spec in longitudinal_dialogue_jury.P2A_PROPOSAL_SPECS:
    if spec.key == target_proposal_id:
      continue
    vote_val = participant.proposal_votes.get(spec.key, "")
    reason_val = participant.proposal_rationales.get(spec.key, "")
    if not vote_val and not reason_val:
      continue
    reason_display = f'"{reason_val}"' if reason_val else "None provided"
    other_eval_lines.append(
        f"- {spec.title}: {vote_val or 'Not stated'}\n"
        f"  Rationale: {reason_display}"
    )

  if other_eval_lines:
    parts.append(
        "Other Pre-Deliberation Actionable Proposal Evaluations & Rationales:"
    )
    parts.extend(other_eval_lines)
    parts.append("")

  if participant.brainstorm_items:
    parts.append("Community Suggestions & Ideas:")
    parts.extend(
        f'- {label}: "{val}"' for label, val in participant.brainstorm_items
    )
    parts.append("")

  survey_text = longitudinal_dialogue_jury.sanitize_no_zips(
      "\n".join(parts).strip()
  )
  if _LOCAL_ZIP_RE.search(survey_text):
    raise ValueError(
        "Local ZIP code pattern 374xx detected in survey_text for"
        f" {participant.participant_id!r}."
    )
  return survey_text


def build_target_ablated_jury_dataframe(
    participants: Sequence[PresurveyParticipant],
    target_proposal_id: str,
) -> pd.DataFrame:
  """Builds a target-ablated Phase 2A resident jury DataFrame for one proposal.

  Args:
    participants: Parsed Phase 2A pre-survey respondents.
    target_proposal_id: Canonical proposal slug ablated from `survey_text`.

  Returns:
    DataFrame containing demographic attributes, all 9 `seg_*` binary flags,
    and target-ablated ZIP-free `survey_text`.

  Raises:
    ValueError: If `participants` is empty, `target_proposal_id` is unknown, or
      any `374xx` ZIP pattern is detected.
  """
  if not participants:
    raise ValueError("participants must contain at least one resident.")

  records: list[dict[str, Any]] = []
  for participant in participants:
    survey_text = build_target_ablated_survey_text(
        participant, target_proposal_id
    )
    record: dict[str, Any] = {
        "participant_id": participant.participant_id,
        "party": participant.party,
        "race": participant.race,
        "car_access": participant.car_access,
        "income_bracket": participant.income_bracket,
        "age": participant.age,
        "sex": participant.sex,
    }
    for spec in cohort_config.CANONICAL_SEGMENT_SPECS:
      record[spec.indicator_col] = participant.segments[spec.indicator_col]
    record["survey_text"] = survey_text
    records.append(record)

  df = pd.DataFrame(records)
  if df["survey_text"].str.contains(_LOCAL_ZIP_RE).any():
    raise ValueError(
        "ZIP code pattern 374xx detected in target-ablated jury panel for"
        f" {target_proposal_id!r}."
    )
  return df


def prepare_presurvey_refinement_inputs(
    p2a_presurvey_csv: str | pathlib.Path,
    output_dir: str | pathlib.Path,
    *,
    slate_json: str | pathlib.Path,
    segment_mode: str = "9seg",
    max_rationales_per_stance: int = DEFAULT_MAX_RATIONALES_PER_STANCE,
) -> PresurveyPreparedArtifacts:
  """Prepares dossiers, baseline support, normalized slate, and ablated juries.

  Args:
    p2a_presurvey_csv: Path to the Phase 2A Remesh pre-survey CSV export.
    output_dir: Root directory where `01_feedback_dossiers/` and
      `02_jury_inputs/` are written.
    slate_json: Path to the proposal slate JSON file matching the configured
      round bundle schema.
    segment_mode: Active demographic grid (`"9seg"` or `"7seg"`).
    max_rationales_per_stance: Maximum rationales included per stance within
      each demographic segment in the feedback dossiers.

  Returns:
    `PresurveyPreparedArtifacts` listing all emitted file paths.
  """
  normalized_mode = _validate_segment_mode(segment_mode)
  slate = build_presurvey_proposals_slate(slate_json)
  participants = load_presurvey_participants(p2a_presurvey_csv)

  root_dir = pathlib.Path(output_dir)
  dossiers_dir = root_dir / "01_feedback_dossiers"
  jury_inputs_dir = root_dir / "02_jury_inputs"
  dossiers_dir.mkdir(parents=True, exist_ok=True)
  jury_inputs_dir.mkdir(parents=True, exist_ok=True)

  proposals_json = dossiers_dir / "presurvey_proposals.json"
  normalized_payload = build_normalized_slate_payload(slate)
  proposals_json.write_text(json.dumps(normalized_payload, indent=2))

  baseline_df = compute_presurvey_baseline_support(participants, slate)
  baseline_csv = dossiers_dir / "presurvey_baseline_support.csv"
  baseline_df.to_csv(baseline_csv, index=False)

  dossier_paths: dict[str, pathlib.Path] = {}
  jury_csv_paths: dict[str, pathlib.Path] = {}
  manifest_proposals: list[dict[str, Any]] = []
  for proposal in slate:
    dossier_text = format_presurvey_feedback_dossier(
        proposal,
        participants,
        segment_mode=normalized_mode,
        max_rationales_per_stance=max_rationales_per_stance,
    )
    dossier_path = dossiers_dir / f"{proposal.slug}.md"
    dossier_path.write_text(dossier_text)
    dossier_paths[proposal.slug] = dossier_path

    jury_df = build_target_ablated_jury_dataframe(participants, proposal.slug)
    jury_csv_path = (
        jury_inputs_dir / f"participants_presurvey_{proposal.slug}.csv"
    )
    jury_df.to_csv(jury_csv_path, index=False)
    jury_csv_paths[proposal.slug] = jury_csv_path

    manifest_proposals.append({
        "proposal_id": proposal.slug,
        "round": proposal.round_number,
        "title": proposal.title,
        "dossier_md": str(dossier_path),
        "jury_csv": str(jury_csv_path),
    })

  manifest_json = jury_inputs_dir / "presurvey_manifest.json"
  manifest_payload = {
      "segment_mode": normalized_mode,
      "participant_count": len(participants),
      "proposals_json": str(proposals_json),
      "baseline_support_csv": str(baseline_csv),
      "proposals": manifest_proposals,
  }
  manifest_json.write_text(json.dumps(manifest_payload, indent=2))

  logging.info(
      "Prepared Phase 2A pre-survey inputs for N=%d respondents across %d"
      " proposals (%s) in %s.",
      len(participants),
      len(slate),
      normalized_mode,
      root_dir,
  )
  return PresurveyPreparedArtifacts(
      proposals_json=proposals_json,
      baseline_support_csv=baseline_csv,
      dossier_paths=dossier_paths,
      jury_csv_paths=jury_csv_paths,
      manifest_json=manifest_json,
  )


def split_candidates_by_proposal(
    input_csv: str | pathlib.Path,
    output_dir: str | pathlib.Path,
    *,
    proposal_id_col: str = "proposal_id",
) -> dict[str, pathlib.Path]:
  """Splits a candidate proposals CSV into `<output_dir>/<proposal_id>.csv`.

  Args:
    input_csv: Path to multi-proposal candidate CSV (for example,
      `refined_candidates_simplified.csv`).
    output_dir: Target directory for per-proposal CSV files.
    proposal_id_col: Grouping column naming each proposal.

  Returns:
    Mapping from `proposal_id` to its written CSV file path.

  Raises:
    FileNotFoundError: If `input_csv` does not exist.
    ValueError: If `input_csv` is empty, missing `proposal_id_col`, or contains
      blank or unsafe proposal IDs.
  """
  in_path = pathlib.Path(input_csv)
  if not in_path.is_file():
    raise FileNotFoundError(f"Candidate CSV not found: {in_path}")

  df = pd.read_csv(in_path, keep_default_na=False, na_values=[""])
  if df.empty:
    raise ValueError(f"Candidate CSV contains no rows: {in_path}")
  if proposal_id_col not in df.columns:
    raise ValueError(
        f"Column {proposal_id_col!r} not found in candidate CSV {in_path}."
    )

  out_root = pathlib.Path(output_dir)
  out_root.mkdir(parents=True, exist_ok=True)
  written: dict[str, pathlib.Path] = {}
  for raw_id, group_df in df.groupby(proposal_id_col, sort=False):
    proposal_id = longitudinal_dialogue_jury.clean_text(raw_id)
    if not proposal_id or not _SAFE_PROPOSAL_ID_RE.match(proposal_id):
      raise ValueError(
          f"Unsafe or empty {proposal_id_col!r} value: {raw_id!r}."
      )
    target_path = out_root / f"{proposal_id}.csv"
    group_df.to_csv(target_path, index=False)
    written[proposal_id] = target_path

  logging.info(
      "Split %d candidates across %d proposals into %s.",
      df.shape[0],
      len(written),
      out_root,
  )
  return written


def combine_per_proposal_jury_results(
    per_proposal_dir: str | pathlib.Path,
    output_csv: str | pathlib.Path,
    *,
    baseline_csv: str | pathlib.Path | None = None,
    segment_mode: str = "9seg",
) -> pd.DataFrame:
  """Combines per-proposal Simulated Jury bridging CSVs into one unified table.

  Marks `is_top_bridging` per `proposal_id` (selecting the highest-ranked
  non-baseline refined candidate when an `arm` column is present) and orders
  rows deterministically by canonical proposal order and `bridging_rank`.
  Optionally merges empirical pre-survey baseline approval and MinMax floor
  deltas from `baseline_csv`.

  Args:
    per_proposal_dir: Directory containing `<proposal_id>_jury_results.csv`
      files written by `src.simulated_jury.main`.
    output_csv: Destination path for the unified bridging results CSV.
    baseline_csv: Optional path to `presurvey_baseline_support.csv`.
    segment_mode: Active demographic grid (`"9seg"` or `"7seg"`) selecting which
      empirical baseline MinMax column to merge when `baseline_csv` is given.

  Returns:
    Unified, ranked bridging results DataFrame written to `output_csv`.

  Raises:
    FileNotFoundError: If `per_proposal_dir` or `baseline_csv` does not exist,
      or no `*_jury_results.csv` files are found.
    ValueError: If combined results lack `proposal_id` or `segment_mode` is
      invalid.
  """
  normalized_mode = _validate_segment_mode(segment_mode)
  in_root = pathlib.Path(per_proposal_dir)
  if not in_root.is_dir():
    raise FileNotFoundError(
        f"Per-proposal jury results directory not found: {in_root}"
    )

  result_files = sorted(in_root.glob("*_jury_results.csv"))
  if not result_files:
    raise FileNotFoundError(f"No *_jury_results.csv files found in {in_root}.")

  frames: list[pd.DataFrame] = []
  for file_path in result_files:
    frame = pd.read_csv(file_path, keep_default_na=False, na_values=[""])
    if not frame.empty:
      frames.append(frame)

  if not frames:
    raise ValueError(f"All jury result CSVs in {in_root} were empty.")

  combined = pd.concat(frames, ignore_index=True)
  if "proposal_id" not in combined.columns:
    if "proposal_slug" in combined.columns:
      combined["proposal_id"] = combined["proposal_slug"]
    else:
      raise ValueError(
          "Combined jury results must contain 'proposal_id' or 'proposal_slug'."
      )
  combined["proposal_id"] = combined["proposal_id"].astype(str)

  for num_col in (
      "agree_rate",
      "minmax_approval",
      "gic_product",
      "gic_geomean",
      "bridging_rank",
  ):
    if num_col in combined.columns:
      combined[num_col] = pd.to_numeric(combined[num_col], errors="coerce")

  if baseline_csv is not None:
    base_path = pathlib.Path(baseline_csv)
    if not base_path.is_file():
      raise FileNotFoundError(f"Baseline support CSV not found: {base_path}")
    base_df = pd.read_csv(base_path, keep_default_na=False, na_values=[""])
    base_key = (
        "proposal_id" if "proposal_id" in base_df.columns else "proposal_slug"
    )
    minmax_col = f"minmax_{normalized_mode}"
    bottleneck_col = f"bottleneck_{normalized_mode}"

    merge_subset = pd.DataFrame({
        "proposal_id": base_df[base_key].astype(str),
        "baseline_overall_approval": pd.to_numeric(
            base_df["overall_approval"], errors="coerce"
        ),
        "baseline_minmax": pd.to_numeric(base_df[minmax_col], errors="coerce"),
        "baseline_bottleneck": base_df[bottleneck_col].astype(str),
    })
    combined = combined.merge(merge_subset, on="proposal_id", how="left")
    if "agree_rate" in combined.columns:
      combined["overall_approval_delta"] = (
          combined["agree_rate"] - combined["baseline_overall_approval"]
      )
    if "minmax_approval" in combined.columns:
      combined["minmax_delta"] = (
          combined["minmax_approval"] - combined["baseline_minmax"]
      )

  combined["_proposal_sort_key"] = combined["proposal_id"].map(
      lambda pid: (_CANONICAL_PROPOSAL_ORDER.get(str(pid), 999), str(pid))
  )
  sort_cols = ["_proposal_sort_key"]
  sort_asc = [True]
  if "bridging_rank" in combined.columns:
    sort_cols.append("bridging_rank")
    sort_asc.append(True)
  if "minmax_approval" in combined.columns:
    sort_cols.append("minmax_approval")
    sort_asc.append(False)
  if "agree_rate" in combined.columns:
    sort_cols.append("agree_rate")
    sort_asc.append(False)

  combined = (
      combined.sort_values(
          by=sort_cols,
          ascending=sort_asc,
          na_position="last",
          kind="stable",
      )
      .drop(columns=["_proposal_sort_key"])
      .reset_index(drop=True)
  )

  combined["is_top_bridging"] = False
  has_arm = "arm" in combined.columns
  for _, group_df in combined.groupby("proposal_id", sort=False):
    if has_arm:
      non_baseline = group_df[
          group_df["arm"].astype(str).str.strip().str.lower() != "baseline"
      ]
      eligible = non_baseline if not non_baseline.empty else group_df
    else:
      eligible = group_df
    if not eligible.empty:
      combined.loc[eligible.index[0], "is_top_bridging"] = True

  out_path = pathlib.Path(output_csv)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  combined.to_csv(out_path, index=False)
  logging.info(
      "Combined %d bridging rows from %d proposal files into %s.",
      combined.shape[0],
      len(result_files),
      out_path,
  )
  return combined


def _build_arg_parser() -> argparse.ArgumentParser:
  """Builds the CLI parser for Phase 2A pre-survey refinement utilities."""
  parser = argparse.ArgumentParser(
      description=(
          "Prepare Phase 2A pre-survey dossiers and target-ablated juries,"
          " split simplified candidates by proposal, or combine per-proposal"
          " Simulated Jury bridging outputs."
      )
  )
  parser.add_argument(
      "--mode",
      required=True,
      choices=[
          "prepare",
          "split_candidates_by_proposal",
          "combine_results",
      ],
      help="Adapter operation mode.",
  )
  parser.add_argument(
      "--p2a_presurvey_csv",
      default=None,
      help="Path to the Phase 2A Remesh pre-survey CSV export (prepare mode).",
  )
  parser.add_argument(
      "--output_dir",
      default=None,
      help="Output directory (prepare and split_candidates_by_proposal modes).",
  )
  parser.add_argument(
      "--slate_json",
      default=None,
      help=(
          "Path to the proposal slate JSON file matching the configured round"
          " bundle schema (required in prepare mode)."
      ),
  )
  parser.add_argument(
      "--segment_mode",
      default="9seg",
      choices=sorted(_SEGMENT_GRIDS),
      help="Active demographic grid for dossiers and baseline merge.",
  )
  parser.add_argument(
      "--max_rationales_per_stance",
      type=int,
      default=DEFAULT_MAX_RATIONALES_PER_STANCE,
      help=(
          "Maximum participant rationales per stance in each segment dossier"
          f" (default: {DEFAULT_MAX_RATIONALES_PER_STANCE})."
      ),
  )
  parser.add_argument(
      "--input_csv",
      default=None,
      help=(
          "Multi-proposal candidate CSV to split (split_candidates_by_proposal"
          " mode)."
      ),
  )
  parser.add_argument(
      "--proposal_id_col",
      default="proposal_id",
      help="Grouping column used when splitting candidates by proposal.",
  )
  parser.add_argument(
      "--per_proposal_dir",
      default=None,
      help=(
          "Directory containing <proposal_id>_jury_results.csv files"
          " (combine_results mode)."
      ),
  )
  parser.add_argument(
      "--output_csv",
      default=None,
      help="Destination CSV path for combined results (combine_results mode).",
  )
  parser.add_argument(
      "--baseline_csv",
      default=None,
      help=(
          "Optional presurvey_baseline_support.csv for merging empirical"
          " baseline deltas (combine_results mode)."
      ),
  )
  return parser


def main(argv: Sequence[str] | None = None) -> None:
  """CLI entry point for Phase 2A pre-survey refinement adapter."""
  args = _build_arg_parser().parse_args(argv)
  logging.basicConfig(
      level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
  )

  if args.mode == "prepare":
    if not args.p2a_presurvey_csv or not args.slate_json or not args.output_dir:
      raise ValueError(
          "prepare mode requires --p2a_presurvey_csv, --slate_json, and"
          " --output_dir."
      )
    prepare_presurvey_refinement_inputs(
        p2a_presurvey_csv=args.p2a_presurvey_csv,
        output_dir=args.output_dir,
        slate_json=args.slate_json,
        segment_mode=args.segment_mode,
        max_rationales_per_stance=args.max_rationales_per_stance,
    )
    return

  if args.mode == "split_candidates_by_proposal":
    if not args.input_csv or not args.output_dir:
      raise ValueError(
          "split_candidates_by_proposal mode requires --input_csv and"
          " --output_dir."
      )
    split_candidates_by_proposal(
        input_csv=args.input_csv,
        output_dir=args.output_dir,
        proposal_id_col=args.proposal_id_col,
    )
    return

  if not args.per_proposal_dir or not args.output_csv:
    raise ValueError(
        "combine_results mode requires --per_proposal_dir and --output_csv."
    )
  combine_per_proposal_jury_results(
      per_proposal_dir=args.per_proposal_dir,
      output_csv=args.output_csv,
      baseline_csv=args.baseline_csv,
      segment_mode=args.segment_mode,
  )


if __name__ == "__main__":
  main()
