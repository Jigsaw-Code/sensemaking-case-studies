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

"""Post-deliberation survey ingestion, join audit, baseline, and Schulze engine.

Processes Chattanooga Phase 2C post-deliberation survey exports (60 columns):
1. Bidirectional join verification and day-mismatch flagging against the
   dialogue crosswalk and longitudinal jury panel.
2. Empirical baseline support and demographic bridging across deliberated
   actionable proposals, preserving cohort-specific positional column mappings
   and excluding Top-3 echo columns.
3. Escaped-comma drag-and-drop ranking parsing and winning-votes Schulze
   Condorcet rankings for budget trade-offs (Col 32) and revenue options
   (Col 33), plus Guiding Principles (Cols 2..6), Vision Capture (Col 31), and
   Final Mayor Perspectives (Col 47), excluding attitude columns (Cols 34..46).
"""

import argparse
from collections.abc import Mapping
from collections.abc import Sequence
import json
import logging
import pathlib
import re
from typing import Any

import pandas as pd

from predictive_agreement import cohort_config

# TODO: Fill with guiding principle keys in display order.
_PRINCIPLE_DISPLAY_ORDER: tuple[str, ...] = ()
_SEGMENT_GRIDS: Mapping[str, tuple[str, tuple[str, ...]]] = {
    "9seg": ("9-Segment", cohort_config.NINE_SEGMENTS),
    "7seg": ("7-Segment", cohort_config.SEVEN_SEGMENTS),
}

# Column indices in the 60-column post-deliberation survey export (0..59).
COL_RESPONSE_HASH = 0
COL_DIALOGUE_DAY_HEADER = 1

# Section B: Early Guiding Principles (Cols 2..6).
# TODO: Fill with (col_index, principle_key, display_label) tuples.
PRINCIPLE_COLS: tuple[tuple[int, str, str], ...] = ()

# Section D: Echo / Top-3 checkbox columns excluded from approval scoring.
# TODO: Fill with Echo / Top-3 checkbox column indices.
ECHO_TOP3_COLS: tuple[int, ...] = ()

# Section E & F: Vision capture and drag-and-drop ranking tasks.
COL_VISION_CAPTURE = 31
COL_RANK_TRADEOFFS = 32
COL_RANK_REVENUE = 33

# Section G: Excluded attitude columns (Cols 34..46) and final remarks (Col 47).
IGNORED_ATTITUDE_COLS: tuple[int, ...] = tuple(range(34, 47))
COL_MAYOR_PERSPECTIVES = 47

# Crosswalk join columns appended at the right side of the export (Cols 55..59).
COL_DIALOGUE_PARTICIPANT_ID = 55
COL_TRANSCRIPT_LABEL = 56
COL_ATTENDED_DAY = 57
COL_TRANSCRIPT_ROOMS = 58
COL_REGISTRATION_DAY = 59

VOTE_SUPPORT = "Support"
VOTE_OPPOSE = "Oppose"
VOTE_UNSURE = "Not sure"

# Canonical Polis trinary encoding (+1 agree/support, -1 disagree/oppose, 0).
TRINARY_VOTE_ENCODING: dict[str, int] = {
    VOTE_SUPPORT: 1,
    VOTE_OPPOSE: -1,
    VOTE_UNSURE: 0,
}

_UNESCAPED_COMMA_RE = re.compile(r"(?<!\\),")

# TODO: Fill with raw budget tradeoff ranking strings -> short display labels.
_TRADEOFF_LABEL_MAP: dict[str, str] = {}

# TODO: Fill with raw revenue option ranking strings -> short display labels.
_REVENUE_LABEL_MAP: dict[str, str] = {}


def encode_trinary_votes(votes: pd.Series) -> pd.Series:
  """Encodes post-survey vote strings into trinary numeric values (+1, -1, 0).

  Args:
    votes: Series of raw post-survey vote strings (`Support`, `Oppose`,
      `Not sure`).

  Returns:
    Integer Series with `+1` for Support, `-1` for Oppose, and `0` otherwise.
  """
  cleaned = votes.fillna("").astype(str).str.strip()
  return cleaned.map(TRINARY_VOTE_ENCODING).fillna(0).astype(int)


def parse_escaped_comma_ranking(raw_val: Any) -> list[str]:
  """Splits a drag-and-drop ranking cell on unescaped commas.

  Args:
    raw_val: Raw CSV cell containing comma-delimited items where literal commas
      inside item text are escaped as `\\,`.

  Returns:
    Ordered list of unescaped item strings (index 0 = Rank #1).
  """
  if raw_val is None or pd.isna(raw_val):
    return []
  text = str(raw_val).strip()
  if not text:
    return []
  parts = _UNESCAPED_COMMA_RE.split(text)
  return [part.replace("\\,", ",").strip() for part in parts if part.strip()]


def shorten_tradeoff_item(item: str) -> str:
  """Normalizes long budget-tradeoff item strings into concise labels."""
  stripped = item.strip()
  return _TRADEOFF_LABEL_MAP.get(stripped, stripped)


def shorten_revenue_item(item: str) -> str:
  """Normalizes long revenue-mechanism item strings into concise labels."""
  stripped = item.strip()
  return _REVENUE_LABEL_MAP.get(stripped, stripped)


def compute_schulze_ranking(
    rankings: Sequence[Sequence[str]],
    candidates: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
  """Computes winning-votes Schulze Condorcet ranking from ordinal ballots.

  Args:
    rankings: Sequence of ordered candidate sequences (index 0 = Rank #1).
    candidates: Optional explicit candidate sequence; inferred from ballots in
      first-seen order when omitted.

  Returns:
    List of dicts ordered by `schulze_rank` (1..K) containing `schulze_rank`,
    `candidate`, `beatpath_wins`, `mean_rank`, and `borda_score`.
  """
  valid_rankings = [ballot for ballot in rankings if ballot]
  if not valid_rankings:
    return []

  if candidates is None:
    seen: list[str] = []
    seen_set: set[str] = set()
    for ballot in valid_rankings:
      for item in ballot:
        if item not in seen_set:
          seen.append(item)
          seen_set.add(item)
    candidate_list = seen
  else:
    candidate_list = list(candidates)

  num_candidates = len(candidate_list)
  idx_map = {cand: idx for idx, cand in enumerate(candidate_list)}
  pairwise = [[0] * num_candidates for _ in range(num_candidates)]
  rank_sums = [0.0] * num_candidates
  counts = [0] * num_candidates

  for ballot in valid_rankings:
    positions = {
        cand: rank_idx + 1
        for rank_idx, cand in enumerate(ballot)
        if cand in idx_map
    }
    for i, cand_i in enumerate(candidate_list):
      if cand_i not in positions:
        continue
      pos_i = positions[cand_i]
      rank_sums[i] += pos_i
      counts[i] += 1
      for j, cand_j in enumerate(candidate_list):
        if i != j and cand_j in positions and pos_i < positions[cand_j]:
          pairwise[i][j] += 1

  # Compute widest beatpaths via Floyd-Warshall over winning-votes margins.
  beatpaths = [[0] * num_candidates for _ in range(num_candidates)]
  for i in range(num_candidates):
    for j in range(num_candidates):
      if i != j and pairwise[i][j] > pairwise[j][i]:
        beatpaths[i][j] = pairwise[i][j]

  for k in range(num_candidates):
    for i in range(num_candidates):
      if i == k:
        continue
      for j in range(num_candidates):
        if i == j or j == k:
          continue
        candidate_path = min(beatpaths[i][k], beatpaths[k][j])
        if candidate_path > beatpaths[i][j]:
          beatpaths[i][j] = candidate_path

  wins = [
      sum(
          1
          for j in range(num_candidates)
          if i != j and beatpaths[i][j] > beatpaths[j][i]
      )
      for i in range(num_candidates)
  ]
  mean_ranks = [
      (rank_sums[i] / counts[i]) if counts[i] > 0 else float(num_candidates)
      for i in range(num_candidates)
  ]
  borda_scores = [float(num_candidates) - mr for mr in mean_ranks]

  order = sorted(
      range(num_candidates),
      key=lambda i: (-wins[i], mean_ranks[i], candidate_list[i]),
  )
  return [
      {
          "schulze_rank": rank_pos,
          "candidate": candidate_list[i],
          "beatpath_wins": wins[i],
          "mean_rank": round(mean_ranks[i], 2),
          "borda_score": round(borda_scores[i], 2),
      }
      for rank_pos, i in enumerate(order, start=1)
  ]


def audit_postsurvey_join(
    post_df: pd.DataFrame,
    crosswalk_df: pd.DataFrame,
    jury_df: pd.DataFrame,
    cohort: cohort_config.CohortConfig = cohort_config.THURSDAY,
) -> dict[str, Any]:
  """Audits post-survey join integrity and flags registration-day mismatches.

  Args:
    post_df: Raw 60-column post-deliberation survey DataFrame.
    crosswalk_df: Multi-day dialogue crosswalk DataFrame.
    jury_df: Longitudinal jury DataFrame containing `participant_id`.
    cohort: Target cohort configuration used for jury coverage checks.

  Returns:
    Dictionary of row counts, day mismatches, crosswalk discrepancies, and
    cohort jury match counts.

  Raises:
    ValueError: If Col 0 response hashes contain null or duplicate entries.
  """
  hash_col = post_df.iloc[:, COL_RESPONSE_HASH]
  null_hashes = int(hash_col.isna().sum())
  dup_hashes = int(hash_col.duplicated().sum())
  if null_hashes > 0 or dup_hashes > 0:
    raise ValueError(
        f"Post-survey '#' column integrity failure: {null_hashes} nulls,"
        f" {dup_hashes} duplicates."
    )

  day_mismatch_mask = post_df["Dialogue Day"] != post_df["attended_day"]
  mismatch_cols = [
      col
      for col in (
          "#",
          "Dialogue Day",
          "dialogue_participant_id",
          "transcript_label",
          "attended_day",
          "registration_day",
      )
      if col in post_df.columns
  ]
  day_mismatches = post_df.loc[day_mismatch_mask, mismatch_cols].to_dict(
      orient="records"
  )

  cw_ids = set(crosswalk_df["dialogue_participant_id"].dropna().astype(str))
  post_ids = set(post_df["dialogue_participant_id"].dropna().astype(str))
  unmatched_post_ids = sorted(post_ids - cw_ids)
  missing_cw_ids = sorted(cw_ids - post_ids)

  cohort_post = post_df[post_df["attended_day"] == cohort.attended_day]
  jury_labels = set(jury_df["participant_id"].dropna().astype(str))
  post_labels = set(
      cohort_post[cohort.postsurvey_persona_column].dropna().astype(str)
  )
  matched_jury_labels = sorted(jury_labels & post_labels)
  missing_jury_labels = sorted(jury_labels - post_labels)

  return {
      "total_postsurvey_rows": post_df.shape[0],
      "total_columns": post_df.shape[1],
      "null_response_hashes": null_hashes,
      "duplicate_response_hashes": dup_hashes,
      "thursday_attended_count": int(
          (post_df["attended_day"] == "Thursday").sum()
      ),
      "tuesday_attended_count": int(
          (post_df["attended_day"] == "Tuesday").sum()
      ),
      "dialogue_day_vs_attended_day_mismatches": day_mismatches,
      "unmatched_postsurvey_ids_in_crosswalk": unmatched_post_ids,
      "missing_crosswalk_ids_in_postsurvey": missing_cw_ids,
      "cohort_name": cohort.name,
      "cohort_jury_matched_count": len(matched_jury_labels),
      "cohort_jury_missing_labels": missing_jury_labels,
  }


def merge_cohort_postsurvey(
    post_df: pd.DataFrame,
    jury_df: pd.DataFrame,
    cohort: cohort_config.CohortConfig = cohort_config.THURSDAY,
) -> pd.DataFrame:
  """Filters `post_df` by authoritative `attended_day` and joins `jury_df`.

  Args:
    post_df: Raw post-deliberation survey DataFrame.
    jury_df: Longitudinal jury DataFrame keyed by `participant_id`.
    cohort: Cohort configuration supplying `attended_day` and join column.

  Returns:
    Inner-joined DataFrame containing matched jury and post-survey rows.
  """
  day_post = post_df[post_df["attended_day"] == cohort.attended_day].copy()
  return pd.merge(
      jury_df,
      day_post,
      left_on="participant_id",
      right_on=cohort.postsurvey_persona_column,
      how="inner",
  )


def compute_postsurvey_baseline_support(
    post_df: pd.DataFrame,
    jury_df: pd.DataFrame,
    slate: Sequence[cohort_config.ProposalItem],
    cohort: cohort_config.CohortConfig = cohort_config.THURSDAY,
) -> pd.DataFrame:
  """Computes empirical post-survey baseline support and demographic bridging.

  Uses `cohort.postsurvey_col_to_slug` to resolve day-specific column positions
  (including cohort-specific column swaps) and preserves trinary vote counts
  before late binarization into approval rates.

  Args:
    post_df: Raw post-deliberation survey DataFrame.
    jury_df: Longitudinal jury DataFrame with 9 binary `seg_*` columns.
    slate: Deliberated proposal slate for this cohort.
    cohort: Target cohort configuration.

  Returns:
    DataFrame with one baseline row per proposal in `slate`.
  """
  merged = merge_cohort_postsurvey(post_df, jury_df, cohort)
  slug_to_col_idx = {
      slug: col_idx for col_idx, slug in cohort.postsurvey_col_to_slug.items()
  }

  rows: list[dict[str, Any]] = []
  for proposal in slate:
    col_idx = slug_to_col_idx[proposal.slug]
    col_name = post_df.columns[col_idx]
    trinary = encode_trinary_votes(merged[col_name])
    approved = (trinary == 1).astype(float)
    n_support = int((trinary == 1).sum())
    n_oppose = int((trinary == -1).sum())
    n_unsure = int((trinary == 0).sum())
    overall = float(approved.mean()) if not approved.empty else 0.0

    seg_rates: dict[str, float] = {}
    for spec in cohort_config.CANONICAL_SEGMENT_SPECS:
      sub_votes = approved[merged[spec.indicator_col] == 1]
      seg_rates[spec.display_name] = (
          float(sub_votes.mean()) if not sub_votes.empty else 0.0
      )

    mm9_seg, mm9_val = min(seg_rates.items(), key=lambda kv: kv[1])
    seven_items = [
        (seg_name, seg_rates[seg_name])
        for seg_name in cohort_config.SEVEN_SEGMENTS
    ]
    mm7_seg, mm7_val = min(seven_items, key=lambda kv: kv[1])
    mm3_val = min(
        seg_rates[seg_name] for seg_name in cohort_config.THREE_PARTY_SEGMENTS
    )

    row_data: dict[str, Any] = {
        "proposal_slug": proposal.slug,
        "proposal_title": proposal.title,
        "round": proposal.round_number,
        "arm": "baseline",
        "variation_id": f"{proposal.slug}_baseline",
        "title": proposal.title,
        "description": proposal.text,
        "target_friction_resolved": (
            "Deliberated Baseline Proposal (Empirical Post-Survey)"
        ),
        "refinement_archetype": "Baseline",
        "pre_simplified_statement": proposal.text,
        "post_simplified_statement": proposal.text,
        "statement": proposal.text,
        "proposition": proposal.text,
        "n_responded": merged.shape[0],
        "support_count": n_support,
        "oppose_count": n_oppose,
        "unsure_count": n_unsure,
        "overall_approval": round(overall, 4),
        "minmax_9seg": round(mm9_val, 4),
        "bottleneck_9seg": mm9_seg,
        "minmax_7seg": round(mm7_val, 4),
        "bottleneck_7seg": mm7_seg,
        "minmax_3party": round(mm3_val, 4),
    }
    for spec in cohort_config.CANONICAL_SEGMENT_SPECS:
      row_data[spec.approval_col] = round(seg_rates[spec.display_name], 4)
    rows.append(row_data)

  return pd.DataFrame(rows)


def compute_segment_principles_and_schulze_profiles(
    post_df: pd.DataFrame,
    jury_df: pd.DataFrame,
    cohort: cohort_config.CohortConfig = cohort_config.THURSDAY,
) -> dict[str, dict[str, Any]]:
  """Computes per-segment proposal support, guiding principles, and Schulze.

  Args:
    post_df: Raw post-deliberation survey DataFrame.
    jury_df: Longitudinal jury DataFrame with 9 binary `seg_*` columns.
    cohort: Target cohort configuration.

  Returns:
    Mapping from segment display name to its empirical profile dict.
  """
  merged = merge_cohort_postsurvey(post_df, jury_df, cohort)
  slug_to_col_idx = {
      slug: col_idx for col_idx, slug in cohort.postsurvey_col_to_slug.items()
  }
  profiles: dict[str, dict[str, Any]] = {}

  for spec in cohort_config.CANONICAL_SEGMENT_SPECS:
    sub = merged[merged[spec.indicator_col] == 1]
    n_seg = sub.shape[0]

    proposal_support: dict[str, dict[str, Any]] = {}
    for slug, col_idx in slug_to_col_idx.items():
      col_name = post_df.columns[col_idx]
      trinary = encode_trinary_votes(sub[col_name])
      n_support = int((trinary == 1).sum())
      n_oppose = int((trinary == -1).sum())
      n_unsure = int((trinary == 0).sum())
      pct = round((n_support / n_seg) * 100.0, 1) if n_seg else 0.0
      proposal_support[slug] = {
          "support_pct": pct,
          "support_count": n_support,
          "oppose_count": n_oppose,
          "unsure_count": n_unsure,
          "total_responded": n_seg,
      }

    principles_summary: dict[str, Any] = {}
    for col_idx, key, label in PRINCIPLE_COLS[:4]:
      col_name = post_df.columns[col_idx]
      trinary = encode_trinary_votes(sub[col_name])
      s_pct = round(float((trinary == 1).mean() * 100.0), 1) if n_seg else 0.0
      o_pct = round(float((trinary == -1).mean() * 100.0), 1) if n_seg else 0.0
      u_pct = round(float((trinary == 0).mean() * 100.0), 1) if n_seg else 0.0
      principles_summary[key] = {
          "label": label,
          "support_pct": s_pct,
          "oppose_pct": o_pct,
          "unsure_pct": u_pct,
      }

    # TODO: Fill with the Col 6 usage principle key once unredacted.
    usage_col = post_df.columns[6]
    usage_counts = sub[usage_col].value_counts(normalize=True) * 100.0
    principles_summary["usage_item"] = {
        str(k): round(float(v), 1) for k, v in usage_counts.items()
    }

    tradeoff_col = post_df.columns[COL_RANK_TRADEOFFS]
    tradeoff_ballots = [
        [shorten_tradeoff_item(item) for item in parse_escaped_comma_ranking(v)]
        for v in sub[tradeoff_col]
    ]
    schulze_tradeoffs = compute_schulze_ranking(tradeoff_ballots)

    revenue_col = post_df.columns[COL_RANK_REVENUE]
    revenue_ballots = [
        [shorten_revenue_item(item) for item in parse_escaped_comma_ranking(v)]
        for v in sub[revenue_col]
    ]
    schulze_revenue = compute_schulze_ranking(revenue_ballots)

    profiles[spec.display_name] = {
        "segment_name": spec.display_name,
        "postsurvey_n": n_seg,
        "proposal_support": proposal_support,
        "principles": principles_summary,
        "schulze_tradeoffs": schulze_tradeoffs,
        "schulze_revenue": schulze_revenue,
    }

  return profiles


def format_postsurvey_persona_section(
    post_row: pd.Series,
    slate: Sequence[cohort_config.ProposalItem],
) -> str:
  """Formats one resident's post-deliberation survey block for simulated juries.

  Includes Guiding Principles (Cols 2..6), deliberated proposal votes
  (applying cohort-specific positional column mappings), Vision Capture
  (Col 31), Budget Tradeoffs Ranking (Col 32), Revenue Mechanisms Ranking
  (Col 33), and Final Perspectives for the Mayor (Col 47). Excludes Echo Top-3
  columns (`ECHO_TOP3_COLS`) and attitude evaluation questions (Cols 34..46).

  Args:
    post_row: One participant row from the 60-column post-survey DataFrame.
    slate: Deliberated proposal slate matching the participant's cohort.

  Returns:
    Structured text section for inclusion in longitudinal persona prompts.
  """
  lines: list[str] = [
      "=== PHASE 2C: POST-DELIBERATION SURVEY (SEPTEMBER 2026) ===",
      "",
      "[Guiding Principles on Parks & Transportation]:",
  ]
  for col_idx, _, label in PRINCIPLE_COLS:
    raw_val = post_row.iloc[col_idx]
    if pd.notna(raw_val) and str(raw_val).strip():
      lines.append(f"  - {label}: {str(raw_val).strip()}")

  lines.extend([
      "",
      "[Post-Deliberation Proposal Votes]:",
  ])
  is_thursday = (
      str(post_row.iloc[COL_ATTENDED_DAY]).strip().lower() == "thursday"
  )
  col_map = (
      cohort_config.THURSDAY_PROPOSAL_COL_TO_SLUG
      if is_thursday
      else cohort_config.TUESDAY_PROPOSAL_COL_TO_SLUG
  )
  slug_to_col = {slug: idx for idx, slug in col_map.items()}

  for proposal in slate:
    col_idx = slug_to_col[proposal.slug]
    vote_val = str(post_row.iloc[col_idx]).strip()
    lines.append(f"  - {proposal.title}: {vote_val}")

  vision_raw = post_row.iloc[COL_VISION_CAPTURE]
  if pd.notna(vision_raw) and str(vision_raw).strip():
    lines.extend([
        "",
        (
            "[Extent Proposals Capture Vision for Chattanooga's Parks &"
            f" Transportation]: {str(vision_raw).strip()}"
        ),
    ])

  tradeoff_items = [
      shorten_tradeoff_item(item)
      for item in parse_escaped_comma_ranking(post_row.iloc[COL_RANK_TRADEOFFS])
  ]
  if tradeoff_items:
    lines.extend([
        "",
        (
            "[Post-Deliberation Budget & Spending Tradeoffs Ranking"
            " (1 = Highest Priority, 10 = Lowest Priority)]:"
        ),
    ])
    for idx, item in enumerate(tradeoff_items, start=1):
      lines.append(f"  {idx}. {item}")

  rev_items = [
      shorten_revenue_item(item)
      for item in parse_escaped_comma_ranking(post_row.iloc[COL_RANK_REVENUE])
  ]
  if rev_items:
    lines.extend([
        "",
        (
            "[Post-Deliberation Acceptable Ways to Raise New Revenue Ranking"
            " (1 = Most Acceptable, 7 = Least Acceptable)]:"
        ),
    ])
    for idx, item in enumerate(rev_items, start=1):
      lines.append(f"  {idx}. {item}")

  mayor_val = post_row.iloc[COL_MAYOR_PERSPECTIVES]
  if pd.notna(mayor_val) and str(mayor_val).strip():
    clean_mayor = " ".join(str(mayor_val).strip().split())
    lines.extend([
        "",
        f'[Final Perspectives Shared with the Mayor]: "{clean_mayor}"',
    ])

  return "\n".join(lines)


def _format_segment_postsurvey_profile(
    segment_name: str,
    proposal_slug: str,
    profile: Mapping[str, Any],
) -> str:
  """Formats one segment's guiding principles and Schulze priority rankings."""
  lines: list[str] = [
      (
          f"### {segment_name} — Post-Survey Guiding Principles & Relative"
          f" Trade-Off Priorities (n={int(profile.get('postsurvey_n', 0))})"
      ),
  ]
  proposal_support = profile.get("proposal_support", {}).get(proposal_slug)
  if proposal_support:
    lines.append(
        f"- **Empirical Post-Deliberation Support for `{proposal_slug}`:**"
        f" **{float(proposal_support['support_pct']):.1f}% Support**"
        f" ({int(proposal_support['support_count'])} Support,"
        f" {int(proposal_support['oppose_count'])} Oppose,"
        f" {int(proposal_support['unsure_count'])} Not sure)"
    )

  principles = profile.get("principles", {})
  if principles:
    lines.append("")
    lines.append("**Cohort Guiding Principles (Post-Survey):**")
    for key in _PRINCIPLE_DISPLAY_ORDER:
      item = principles.get(key)
      if isinstance(item, Mapping):
        lines.append(
            f"- *{item['label']}*: **{float(item['support_pct']):.1f}%"
            f" Support** ({float(item['oppose_pct']):.1f}% Oppose,"
            f" {float(item['unsure_pct']):.1f}% Not sure)"
        )
    # TODO: Fill with the Col 6 usage principle key and label once unredacted.
    usage = principles.get("usage_item")
    if isinstance(usage, Mapping) and usage:
      top_usage = "; ".join(
          f'"{choice}": {float(pct):.1f}%'
          for choice, pct in list(usage.items())[:3]
      )
      lines.append(f"- *Usage*: {top_usage}")

  tradeoffs = profile.get("schulze_tradeoffs", ())
  if tradeoffs:
    max_wins = max(len(tradeoffs) - 1, 1)
    lines.extend([
        "",
        (
            "**Budget & Spending Trade-Offs — Cohort Schulze Ranking"
            " (1 = Highest Priority):**"
        ),
    ])
    for item in tradeoffs:
      lines.append(
          f"{int(item['schulze_rank'])}. {item['candidate']}"
          f" (Schulze Beatpath Wins: {int(item['beatpath_wins'])}/{max_wins},"
          f" Mean Rank: {float(item['mean_rank']):.2f})"
      )

  revenues = profile.get("schulze_revenue", ())
  if revenues:
    max_wins = max(len(revenues) - 1, 1)
    lines.extend([
        "",
        (
            "**Acceptable Revenue-Raising Mechanisms — Cohort Schulze Ranking"
            " (1 = Most Acceptable):**"
        ),
    ])
    for item in revenues:
      lines.append(
          f"{int(item['schulze_rank'])}. {item['candidate']}"
          f" (Schulze Beatpath Wins: {int(item['beatpath_wins'])}/{max_wins},"
          f" Mean Rank: {float(item['mean_rank']):.2f})"
      )

  return "\n".join(lines)


def format_empirical_baseline_header(
    proposal: cohort_config.ProposalItem,
    baseline_df: pd.DataFrame,
    segment_profiles: Mapping[str, Mapping[str, Any]],
    segment_mode: str = "9seg",
) -> str:
  """Formats the empirical post-survey baseline and segment profile header.

  Args:
    proposal: Focal `ProposalItem` from the cohort slate.
    baseline_df: Baseline support DataFrame from
      `compute_postsurvey_baseline_support`.
    segment_profiles: Segment profile mapping from
      `compute_segment_principles_and_schulze_profiles`.
    segment_mode: Active demographic grid (`"9seg"` or `"7seg"`).

  Returns:
    Markdown header prepended onto the Stage 4 segment synthesis dossier, or
    empty string if `proposal.slug` is absent from `baseline_df`.

  Raises:
    ValueError: If `segment_mode` is not `"9seg"` or `"7seg"`.
  """
  normalized_mode = segment_mode.lower()
  if normalized_mode not in _SEGMENT_GRIDS:
    raise ValueError(
        f"Unsupported segment_mode {segment_mode!r}; expected '9seg' or '7seg'."
    )
  grid_label, target_segments = _SEGMENT_GRIDS[normalized_mode]

  sub = baseline_df[baseline_df["proposal_slug"] == proposal.slug]
  if sub.empty:
    return ""
  row = sub.iloc[0]

  seg_items: list[tuple[str, float, int, int, int, int]] = []
  for seg_name in target_segments:
    support_info = (
        segment_profiles.get(seg_name, {})
        .get("proposal_support", {})
        .get(proposal.slug)
    )
    if support_info:
      seg_items.append((
          seg_name,
          float(support_info["support_pct"]),
          int(support_info["support_count"]),
          int(support_info["oppose_count"]),
          int(support_info["unsure_count"]),
          int(support_info["total_responded"]),
      ))
  if not seg_items:
    return ""

  seg_items_sorted = sorted(seg_items, key=lambda item: (item[1], item[0]))
  bottleneck_seg, minmax_pct = seg_items_sorted[0][0], seg_items_sorted[0][1]

  lines: list[str] = [
      (
          "## Empirical Post-Deliberation Baseline Support:"
          f" {proposal.title} (`{proposal.slug}`)"
      ),
      "",
      (
          "- **Overall Post-Deliberation Approval (Post-Survey,"
          f" N={int(row['n_responded'])}):**"
          f" **{float(row['overall_approval']) * 100.0:.1f}%**"
          f" ({int(row['support_count'])} Support,"
          f" {int(row['oppose_count'])} Oppose,"
          f" {int(row['unsure_count'])} Not sure)"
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
  for seg_name, pct, n_s, n_o, n_u, n_tot in seg_items_sorted:
    lines.append(
        f"- **{seg_name}**: **{pct:.1f}% Support**"
        f" ({n_s}/{n_tot} Support, {n_o} Oppose, {n_u} Not sure)"
    )

  profile_sections: list[str] = []
  for seg_name, _, _, _, _, _ in seg_items_sorted:
    profile = segment_profiles.get(seg_name)
    if profile:
      profile_sections.append(
          _format_segment_postsurvey_profile(seg_name, proposal.slug, profile)
      )

  if profile_sections:
    lines.extend([
        "",
        "## Post-Deliberation Segment Guiding Principles & Schulze Rankings",
        "",
        "\n\n".join(profile_sections),
    ])

  return "\n".join(lines).strip()


def enrich_dossiers_with_postsurvey(
    synthesis_dir: str | pathlib.Path,
    output_dir: str | pathlib.Path,
    baseline_csv: str | pathlib.Path,
    profiles_json: str | pathlib.Path,
    slate_json: str | pathlib.Path,
    cohort: cohort_config.CohortConfig = cohort_config.THURSDAY,
    segment_mode: str = "9seg",
) -> list[pathlib.Path]:
  """Prepends empirical post-survey baselines and Schulze profiles to dossiers.

  Reads each `<proposal_id>.md` produced by Stage 4
  (`src.transcripts.segment_synthesis`) in `synthesis_dir`, prepends the
  empirical baseline approval, active-grid MinMax bottleneck, and per-segment
  guiding principles and Schulze rankings, and writes the enriched dossier to
  `<output_dir>/<proposal_id>.md`.

  Args:
    synthesis_dir: Directory containing Stage 4 `<proposal_id>.md` dossiers.
    output_dir: Destination directory for enriched Stage 5 feedback dossiers.
    baseline_csv: Path to Stage 3 `baseline_support.csv`.
    profiles_json: Path to Stage 3 `segment_profiles.json`.
    slate_json: Path to the cohort proposal slate JSON.
    cohort: Cohort configuration used when loading `slate_json`.
    segment_mode: Active demographic grid (`"9seg"` or `"7seg"`).

  Returns:
    Ordered list of written enriched markdown dossier paths.

  Raises:
    FileNotFoundError: If inputs are missing or no synthesis dossiers matched
      any proposal in `slate_json`.
    ValueError: If `segment_mode` is unsupported.
  """
  synth_root = pathlib.Path(synthesis_dir)
  if not synth_root.is_dir():
    raise FileNotFoundError(
        f"Segment synthesis directory not found: {synth_root}"
    )

  base_path = pathlib.Path(baseline_csv)
  if not base_path.is_file():
    raise FileNotFoundError(f"Baseline support CSV not found: {base_path}")

  prof_path = pathlib.Path(profiles_json)
  if not prof_path.is_file():
    raise FileNotFoundError(f"Segment profiles JSON not found: {prof_path}")

  slate = cohort.load_slate(slate_json)
  baseline_df = pd.read_csv(base_path, keep_default_na=False, na_values=[""])
  segment_profiles = json.loads(prof_path.read_text())

  out_root = pathlib.Path(output_dir)
  out_root.mkdir(parents=True, exist_ok=True)
  written: list[pathlib.Path] = []
  for proposal in slate:
    in_path = synth_root / f"{proposal.slug}.md"
    if not in_path.is_file():
      logging.warning(
          "Skipping dossier enrichment for %s: %s not found.",
          proposal.slug,
          in_path,
      )
      continue
    header = format_empirical_baseline_header(
        proposal=proposal,
        baseline_df=baseline_df,
        segment_profiles=segment_profiles,
        segment_mode=segment_mode,
    )
    body = in_path.read_text().strip()
    if header and body:
      combined = f"{header}\n\n{body}\n"
    elif header:
      combined = f"{header}\n"
    else:
      combined = f"{body}\n" if body else ""

    out_path = out_root / f"{proposal.slug}.md"
    out_path.write_text(combined)
    written.append(out_path)

  if not written:
    raise FileNotFoundError(
        f"No matching <proposal_id>.md dossiers found in {synth_root}."
    )
  logging.info(
      "Wrote %d post-survey enriched dossiers (%s) to %s.",
      len(written),
      segment_mode,
      out_root,
  )
  return written


def main(argv: Sequence[str] | None = None) -> None:
  """CLI entry point for post-survey audit, baselines, and dossier enrichment."""
  parser = argparse.ArgumentParser(
      description=(
          "Audit Chattanooga post-deliberation survey joins, compute baseline"
          " proposal support and per-segment Schulze profiles, or enrich Stage"
          " 4 segment dossiers."
      )
  )
  parser.add_argument(
      "--postsurvey_csv",
      default=None,
      help="Path to the 60-column post-deliberation survey CSV.",
  )
  parser.add_argument(
      "--crosswalk_csv",
      default=None,
      help="Path to the multi-day dialogue participant crosswalk CSV.",
  )
  parser.add_argument(
      "--jury_csv",
      default=None,
      help="Path to the cohort longitudinal jury CSV.",
  )
  parser.add_argument(
      "--cohort",
      default="thursday",
      choices=sorted(cohort_config.COHORTS),
      help="Dialogue-day cohort to evaluate.",
  )
  parser.add_argument(
      "--slate_json",
      default=None,
      help=(
          "Path to the proposal slate JSON (required for baseline output"
          " and dossier enrichment)."
      ),
  )
  parser.add_argument(
      "--audit_output_json",
      default=None,
      help="Optional path to write the join audit JSON report.",
  )
  parser.add_argument(
      "--baseline_output_csv",
      default=None,
      help="Optional path to write the baseline support CSV.",
  )
  parser.add_argument(
      "--profiles_output_json",
      default=None,
      help="Optional path to write per-segment Schulze & principles JSON.",
  )
  parser.add_argument(
      "--enrich_dossiers_input_dir",
      default=None,
      help=(
          "Optional input directory of Stage 4 <proposal_id>.md dossiers to"
          " enrich with post-survey baselines and Schulze profiles."
      ),
  )
  parser.add_argument(
      "--enrich_dossiers_output_dir",
      default=None,
      help="Destination directory for post-survey-enriched dossiers.",
  )
  parser.add_argument(
      "--baseline_input_csv",
      default=None,
      help=(
          "Existing baseline support CSV for dossier enrichment (defaults to"
          " --baseline_output_csv when both modes run together)."
      ),
  )
  parser.add_argument(
      "--profiles_input_json",
      default=None,
      help=(
          "Existing segment profiles JSON for dossier enrichment (defaults to"
          " --profiles_output_json when both modes run together)."
      ),
  )
  parser.add_argument(
      "--segment_mode",
      default="9seg",
      choices=sorted(_SEGMENT_GRIDS),
      help="Active demographic grid for dossier enrichment (default: 9seg).",
  )
  args = parser.parse_args(argv)

  logging.basicConfig(
      level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
  )
  cohort = cohort_config.get_cohort(args.cohort)
  run_survey_analysis = any((
      args.postsurvey_csv,
      args.crosswalk_csv,
      args.jury_csv,
      args.audit_output_json,
      args.baseline_output_csv,
      args.profiles_output_json,
  ))
  run_enrichment = bool(
      args.enrich_dossiers_input_dir or args.enrich_dossiers_output_dir
  )
  if not run_survey_analysis and not run_enrichment:
    raise ValueError(
        "Provide post-survey inputs (--postsurvey_csv, --crosswalk_csv,"
        " --jury_csv) and/or dossier enrichment flags"
        " (--enrich_dossiers_input_dir, --enrich_dossiers_output_dir)."
    )

  if run_survey_analysis:
    missing = [
        flag
        for flag, val in (
            ("--postsurvey_csv", args.postsurvey_csv),
            ("--crosswalk_csv", args.crosswalk_csv),
            ("--jury_csv", args.jury_csv),
        )
        if not val
    ]
    if missing:
      raise ValueError(f"Post-survey analysis requires flags: {missing}")
    if args.baseline_output_csv and not args.slate_json:
      raise ValueError("--slate_json is required with --baseline_output_csv.")

    post_df = pd.read_csv(
        args.postsurvey_csv, keep_default_na=False, na_values=[""]
    )
    crosswalk_df = pd.read_csv(
        args.crosswalk_csv, keep_default_na=False, na_values=[""]
    )
    jury_df = pd.read_csv(args.jury_csv, keep_default_na=False, na_values=[""])

    audit = audit_postsurvey_join(post_df, crosswalk_df, jury_df, cohort=cohort)
    logging.info(
        "Post-survey audit (%s): %d rows, %d matched jurors, %d day"
        " mismatches.",
        cohort.name,
        audit["total_postsurvey_rows"],
        audit["cohort_jury_matched_count"],
        len(audit["dialogue_day_vs_attended_day_mismatches"]),
    )
    if args.audit_output_json:
      out_audit = pathlib.Path(args.audit_output_json)
      out_audit.parent.mkdir(parents=True, exist_ok=True)
      out_audit.write_text(json.dumps(audit, indent=2))

    if args.baseline_output_csv:
      slate = cohort.load_slate(args.slate_json)
      baseline_df = compute_postsurvey_baseline_support(
          post_df, jury_df, slate, cohort=cohort
      )
      out_base = pathlib.Path(args.baseline_output_csv)
      out_base.parent.mkdir(parents=True, exist_ok=True)
      baseline_df.to_csv(out_base, index=False)
      logging.info(
          "Wrote baseline support for %d proposals to %s.",
          baseline_df.shape[0],
          out_base,
      )

    if args.profiles_output_json:
      profiles = compute_segment_principles_and_schulze_profiles(
          post_df, jury_df, cohort=cohort
      )
      out_prof = pathlib.Path(args.profiles_output_json)
      out_prof.parent.mkdir(parents=True, exist_ok=True)
      out_prof.write_text(json.dumps(profiles, indent=2))
      logging.info("Wrote %d segment profiles to %s.", len(profiles), out_prof)

  if run_enrichment:
    baseline_csv = args.baseline_input_csv or args.baseline_output_csv
    profiles_json = args.profiles_input_json or args.profiles_output_json
    missing_enrich = [
        flag
        for flag, val in (
            ("--enrich_dossiers_input_dir", args.enrich_dossiers_input_dir),
            ("--enrich_dossiers_output_dir", args.enrich_dossiers_output_dir),
            ("--slate_json", args.slate_json),
            ("--baseline_input_csv", baseline_csv),
            ("--profiles_input_json", profiles_json),
        )
        if not val
    ]
    if missing_enrich:
      raise ValueError(f"Dossier enrichment requires flags: {missing_enrich}")

    enrich_dossiers_with_postsurvey(
        synthesis_dir=args.enrich_dossiers_input_dir,
        output_dir=args.enrich_dossiers_output_dir,
        baseline_csv=baseline_csv,
        profiles_json=profiles_json,
        slate_json=args.slate_json,
        cohort=cohort,
        segment_mode=args.segment_mode,
    )


if __name__ == "__main__":
  main()
