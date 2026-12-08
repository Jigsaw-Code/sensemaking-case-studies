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

"""Unit and contract tests for Phase 2A pre-survey proposal refinement."""

import json
import pathlib
import re
import tempfile
from typing import Any
import unittest

import pandas as pd

from predictive_agreement import cohort_config
from predictive_agreement import longitudinal_dialogue_jury
from predictive_agreement import presurvey_refinement
from src.proposition_refinement.agentic import refiner

_REMESH_COL_COUNT = 107


def _make_remesh_row(
    *,
    participant_id: str,
    provider_id: str,
    car_access: str,
    income: str,
    zip_code: str,
    age: str,
    gender: str,
    race: str,
    party: str,
    proposal_vote: str,
    proposal_reason: str,
    other_vote: str = "Support",
    brainstorm: str = "Improve local services near 37405.",
) -> list[str]:
  """Creates one synthetic 107-column Phase 2A Remesh participant row."""
  row = [""] * _REMESH_COL_COUNT
  row[presurvey_refinement.P2A_PARTICIPANT_ID_COL] = participant_id
  row[longitudinal_dialogue_jury.P2A_SAMPLE_PROVIDER_ID_COL] = provider_id
  row[longitudinal_dialogue_jury.P2A_CAR_ACCESS_COL] = car_access
  row[longitudinal_dialogue_jury.P2A_INCOME_COL] = income
  # Populate Col 7 ZIP code to verify it is strictly ignored everywhere.
  row[7] = zip_code
  row[presurvey_refinement.P2A_AGE_COL] = age
  row[presurvey_refinement.P2A_GENDER_COL] = gender
  row[presurvey_refinement.P2A_RACE_COL] = race
  row[presurvey_refinement.P2A_PARTY_COL] = party

  row[12] = "Agree"
  row[16] = "Somewhat trust"
  row[23] = "Strongly agree"
  row[24] = "Agree"
  row[28] = "Budget priority option A"
  row[29] = "Budget priority option B"
  row[38] = "Funding option A"
  row[39] = "Funding option B"

  for spec in longitudinal_dialogue_jury.P2A_PROPOSAL_SPECS:
    if spec.key == "proposal_1":
      row[spec.vote_col] = proposal_vote
      row[spec.reason_col] = proposal_reason
    else:
      row[spec.vote_col] = other_vote
      row[spec.reason_col] = (
          f"Unique rationale for {spec.key} by {participant_id} in 37411."
      )

  row[57] = brainstorm
  row[80] = "Improve transit access."
  row[99] = "Improve neighborhood parks."
  row[102] = "Mostly"
  row[103] = "Clear project timeline."
  return row


def _write_remesh_csv(path: pathlib.Path, data_rows: list[list[str]]) -> None:
  """Writes a synthetic Phase 2A Remesh CSV with 12 metadata header rows."""
  header_rows = [
      [""] * _REMESH_COL_COUNT
      for _ in range(longitudinal_dialogue_jury.P2A_HEADER_ROW_COUNT)
  ]
  header_rows[0][0] = "Remesh Export Metadata"
  header_rows[11][2] = "Participant ID"
  header_rows[11][7] = "ZIP Code"
  pd.DataFrame(header_rows + data_rows).to_csv(path, index=False, header=False)


def _write_synthetic_slate_json(path: pathlib.Path) -> pathlib.Path:
  """Writes a synthetic proposal slate JSON matching `cohort_config.ROUND_BUNDLES`."""
  items: list[dict[str, Any]] = []
  for round_num in (1, 2, 3):
    for slug in cohort_config.ROUND_BUNDLES[round_num]:
      items.append({
          "proposal_id": slug,
          "round": round_num,
          "title": f"Synthetic {slug}",
          "text": f"Synthetic proposal description for {slug}.",
      })
  path.write_text(json.dumps(items, indent=2))
  return path


def _build_synthetic_cohort_rows() -> list[list[str]]:
  """Creates 7 synthetic Phase 2A respondents spanning all 9 segments + missing."""
  return [
      _make_remesh_row(
          participant_id="rem-01",
          provider_id="pid-01",
          car_access="Yes",
          income="Under $25,000",
          zip_code="37402",
          age="25-34",
          gender="Female",
          race="White",
          party="Democrat",
          proposal_vote="Support",
          proposal_reason="Helps finish upgrades faster in 37402.",
      ),
      _make_remesh_row(
          participant_id="rem-02",
          provider_id="pid-02",
          car_access="Yes",
          income="$25,000-$49,999",
          zip_code="37404",
          age="35-44",
          gender="Male",
          race="Black",
          party="Democrat",
          proposal_vote="Support",
          proposal_reason="Addresses overdue maintenance.",
      ),
      _make_remesh_row(
          participant_id="rem-03",
          provider_id="pid-03",
          car_access="Yes",
          income="$75,000-$99,999",
          zip_code="37405",
          age="45-54",
          gender="Female",
          race="White",
          party="Independent",
          proposal_vote="Support",
          proposal_reason="Good capital investment.",
      ),
      _make_remesh_row(
          participant_id="rem-04",
          provider_id="pid-04",
          car_access="No",
          income="$25,000\u2013$49,999",
          zip_code="37406",
          age="35-44",
          gender="Male",
          race="Hispanic",
          party="Independent",
          proposal_vote="Oppose",
          proposal_reason="Plan skips transit access priorities.",
      ),
      _make_remesh_row(
          participant_id="rem-05",
          provider_id="pid-05",
          car_access="Yes",
          income="$100,000+",
          zip_code="37415",
          age="55-64",
          gender="Male",
          race="White",
          party="Republican",
          proposal_vote="Support",
          proposal_reason="Necessary infrastructure repairs.",
      ),
      _make_remesh_row(
          participant_id="rem-06",
          provider_id="pid-06",
          car_access="Yes",
          income="$75,000-$99,999",
          zip_code="37421",
          age="65+",
          gender="Female",
          race="White",
          party="Republican",
          proposal_vote="Not sure",
          proposal_reason="Unsure about long-term financing cost.",
      ),
      _make_remesh_row(
          participant_id="",
          provider_id="pid-07",
          car_access="--",
          income="Not Displayed",
          zip_code="37408",
          age="Not Displayed",
          gender="--",
          race="Not Displayed",
          party="Not Displayed",
          proposal_vote="--",
          proposal_reason="--",
      ),
  ]


class PresurveyRefinementTest(unittest.TestCase):
  """Tests for Phase 2A pre-survey parsing, dossiers, ablation, and merging."""

  def test_load_participants_parses_headers_segments_and_missing_tokens(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      csv_path = pathlib.Path(tmpdir) / "p2a.csv"
      _write_remesh_csv(csv_path, _build_synthetic_cohort_rows())

      participants = presurvey_refinement.load_presurvey_participants(csv_path)
      self.assertEqual(len(participants), 7)
      self.assertEqual(participants[0].participant_id, "rem-01")
      self.assertEqual(participants[6].participant_id, "presurvey_0007")

      # Verify canonical 9-segment classification on a fully populated row.
      dem_lower = participants[0]
      self.assertEqual(dem_lower.party, "Democrat")
      self.assertEqual(dem_lower.car_access, "Car")
      self.assertEqual(dem_lower.income_bracket, "Lower-Income")
      self.assertEqual(dem_lower.segments["seg_democrat"], 1)
      self.assertEqual(dem_lower.segments["seg_car_access"], 1)
      self.assertEqual(dem_lower.segments["seg_white"], 1)
      self.assertEqual(dem_lower.segments["seg_lower_income"], 1)

      # Verify en-dash lower-income range and No-Car / Non-White flags.
      ind_nocar = participants[3]
      self.assertEqual(ind_nocar.segments["seg_independent"], 1)
      self.assertEqual(ind_nocar.segments["seg_no_car"], 1)
      self.assertEqual(ind_nocar.segments["seg_non_white"], 1)
      self.assertEqual(ind_nocar.segments["seg_lower_income"], 1)

      # Verify missing/Not Displayed values never leak into active segments.
      missing = participants[6]
      self.assertEqual(missing.party, "Unspecified")
      self.assertEqual(missing.car_access, "Unspecified")
      self.assertEqual(missing.race, "Unspecified")
      self.assertEqual(missing.income_bracket, "Unspecified")
      self.assertEqual(sum(missing.segments.values()), 0)

  def test_baseline_support_computes_trinary_counts_and_minmax_bottlenecks(
      self,
  ):
    with tempfile.TemporaryDirectory() as tmpdir:
      tmp_path = pathlib.Path(tmpdir)
      csv_path = tmp_path / "p2a.csv"
      slate_path = _write_synthetic_slate_json(tmp_path / "slate.json")
      _write_remesh_csv(csv_path, _build_synthetic_cohort_rows())

      participants = presurvey_refinement.load_presurvey_participants(csv_path)
      slate = presurvey_refinement.build_presurvey_proposals_slate(slate_path)
      baseline_df = presurvey_refinement.compute_presurvey_baseline_support(
          participants, slate
      )

      self.assertEqual(baseline_df.shape[0], len(slate))
      p1_row = baseline_df[baseline_df["proposal_id"] == "proposal_1"].iloc[0]

      # 6 voted (rem-07 had "--"): 4 Support, 1 Oppose, 1 Not sure.
      self.assertEqual(int(p1_row["n_responded"]), 6)
      self.assertEqual(int(p1_row["support_count"]), 4)
      self.assertEqual(int(p1_row["oppose_count"]), 1)
      self.assertEqual(int(p1_row["unsure_count"]), 1)
      self.assertAlmostEqual(float(p1_row["overall_approval"]), 4 / 6, 4)

      # No-Car has 0/1 support (9-seg bottleneck); Independent/Republican/Non-White
      # tie at 0.50 on 7-seg, with Independent winning alphabetical tie-break.
      self.assertAlmostEqual(float(p1_row["minmax_9seg"]), 0.0, 4)
      self.assertEqual(p1_row["bottleneck_9seg"], "No-Car")
      self.assertAlmostEqual(float(p1_row["minmax_7seg"]), 0.5, 4)
      self.assertEqual(p1_row["bottleneck_7seg"], "Independent")
      self.assertAlmostEqual(float(p1_row["minmax_3party"]), 0.5, 4)
      self.assertAlmostEqual(float(p1_row["agree_democrat"]), 1.0, 4)
      self.assertAlmostEqual(float(p1_row["agree_no_car"]), 0.0, 4)

  def test_target_ablation_omits_focal_proposal_and_redacts_all_zips(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      csv_path = pathlib.Path(tmpdir) / "p2a.csv"
      _write_remesh_csv(csv_path, _build_synthetic_cohort_rows())
      participants = presurvey_refinement.load_presurvey_participants(csv_path)

      p1_jury_df = presurvey_refinement.build_target_ablated_jury_dataframe(
          participants, "proposal_1"
      )
      self.assertEqual(p1_jury_df.shape[0], 7)
      expected_cols = {
          "participant_id",
          "party",
          "race",
          "car_access",
          "income_bracket",
          "age",
          "sex",
          "survey_text",
          *(
              spec.indicator_col
              for spec in cohort_config.CANONICAL_SEGMENT_SPECS
          ),
      }
      self.assertTrue(expected_cols.issubset(set(p1_jury_df.columns)))

      for text in p1_jury_df["survey_text"]:
        # Target proposal title and rationales must never appear.
        self.assertNotIn("Proposal 1", text)
        self.assertNotIn("Helps finish upgrades faster", text)
        self.assertNotIn("Plan skips transit access", text)
        self.assertNotIn("long-term financing cost", text)
        # All other proposals must remain present.
        self.assertIn("Proposal 2", text)
        self.assertIn("Proposal 3", text)
        self.assertIn("Unique rationale for proposal_3", text)
        # Local 374xx ZIP codes must be strictly absent everywhere.
        self.assertIsNone(re.search(r"\b374\d{2}\b", text))

      # Conversely, proposal_3 jury retains proposal_1 but omits itself.
      p3_jury_df = presurvey_refinement.build_target_ablated_jury_dataframe(
          participants, "proposal_3"
      )
      rem01_p3_text = p3_jury_df[p3_jury_df["participant_id"] == "rem-01"][
          "survey_text"
      ].iloc[0]
      self.assertIn("Proposal 1: Support", rem01_p3_text)
      self.assertIn("Helps finish upgrades faster in [area].", rem01_p3_text)
      self.assertNotIn("Proposal 3", rem01_p3_text)
      self.assertNotIn("Unique rationale for proposal_3", rem01_p3_text)

      with self.assertRaises(ValueError):
        presurvey_refinement.build_target_ablated_jury_dataframe(
            participants, "unknown_proposal_slug"
        )

  def test_prepare_emits_refiner_compatible_slate_dossiers_and_manifest(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      tmp_path = pathlib.Path(tmpdir)
      csv_path = tmp_path / "p2a.csv"
      slate_path = _write_synthetic_slate_json(tmp_path / "slate.json")
      out_dir = tmp_path / "prepared"
      _write_remesh_csv(csv_path, _build_synthetic_cohort_rows())

      artifacts = presurvey_refinement.prepare_presurvey_refinement_inputs(
          p2a_presurvey_csv=csv_path,
          output_dir=out_dir,
          slate_json=slate_path,
          segment_mode="9seg",
          max_rationales_per_stance=1,
      )

      self.assertTrue(artifacts.proposals_json.is_file())
      self.assertTrue(artifacts.baseline_support_csv.is_file())
      self.assertTrue(artifacts.manifest_json.is_file())
      expected_count = sum(
          len(slugs) for slugs in cohort_config.ROUND_BUNDLES.values()
      )
      self.assertEqual(len(artifacts.dossier_paths), expected_count)
      self.assertEqual(len(artifacts.jury_csv_paths), expected_count)

      # Verify proposals JSON loads cleanly through core agentic refiner.
      specs = refiner.load_proposals(artifacts.proposals_json)
      self.assertEqual(len(specs), expected_count)
      specs_by_id = {spec.proposal_id: spec for spec in specs}
      for slugs in cohort_config.ROUND_BUNDLES.values():
        if slugs:
          self.assertEqual(
              len(specs_by_id[slugs[0]].companion_proposals),
              len(slugs) - 1,
          )

      # Verify the same proposals JSON validates via cohort_config.load_proposal_slate.
      loaded_slate = cohort_config.load_proposal_slate(artifacts.proposals_json)
      self.assertEqual(len(loaded_slate), expected_count)

      # Verify dossier loads via refiner.load_feedback_dossier and respects ordering/cap.
      dossier = refiner.load_feedback_dossier(
          artifacts.proposals_json.parent, "proposal_1"
      )
      self.assertIn("9-Segment MinMax Floor", dossier)
      self.assertIn("Lowest-Support Bottleneck Segment: **No-Car**", dossier)
      self.assertLess(
          dossier.index("### No-Car"),
          dossier.index("### Democrat"),
      )
      # Democrat has 2 Support rationales; max_rationales_per_stance=1 caps to 1.
      self.assertIn("**Support Rationales (1 of 2):**", dossier)
      self.assertIn("**Oppose Rationales (1 of 1):**", dossier)
      self.assertIn("**Not sure Rationales (1 of 1):**", dossier)
      self.assertIsNone(re.search(r"\b374\d{2}\b", dossier))

      # Verify manifest lists all proposals and existing paths.
      manifest = json.loads(artifacts.manifest_json.read_text())
      self.assertEqual(manifest["participant_count"], 7)
      self.assertEqual(len(manifest["proposals"]), expected_count)
      for entry in manifest["proposals"]:
        self.assertTrue(pathlib.Path(entry["dossier_md"]).is_file())
        self.assertTrue(pathlib.Path(entry["jury_csv"]).is_file())

  def test_custom_slate_override_and_7seg_dossier_mode(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      tmp_path = pathlib.Path(tmpdir)
      csv_path = tmp_path / "p2a.csv"
      slate_path = tmp_path / "custom_slate.json"
      out_dir = tmp_path / "prepared_7seg"
      _write_remesh_csv(csv_path, _build_synthetic_cohort_rows())

      custom_items: list[dict[str, Any]] = []
      for round_num in (1, 2, 3):
        for slug in cohort_config.ROUND_BUNDLES[round_num]:
          custom_items.append({
              "proposal_id": slug,
              "round": round_num,
              "title": f"Custom {slug}",
              "text": f"Custom actionable statement for {slug}.",
          })
      slate_path.write_text(json.dumps(custom_items, indent=2))

      artifacts = presurvey_refinement.prepare_presurvey_refinement_inputs(
          p2a_presurvey_csv=csv_path,
          output_dir=out_dir,
          slate_json=slate_path,
          segment_mode="7seg",
      )
      dossier = artifacts.dossier_paths["proposal_1"].read_text()
      self.assertIn("7-Segment MinMax Floor", dossier)
      self.assertIn("Custom actionable statement for proposal_1.", dossier)
      self.assertNotIn("### No-Car", dossier)
      self.assertNotIn("### Car Access", dossier)

  def test_split_candidates_and_combine_results_with_baseline_merge(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      tmp_path = pathlib.Path(tmpdir)
      csv_path = tmp_path / "p2a.csv"
      slate_path = _write_synthetic_slate_json(tmp_path / "slate.json")
      prep_dir = tmp_path / "prep"
      _write_remesh_csv(csv_path, _build_synthetic_cohort_rows())
      artifacts = presurvey_refinement.prepare_presurvey_refinement_inputs(
          p2a_presurvey_csv=csv_path,
          output_dir=prep_dir,
          slate_json=slate_path,
          segment_mode="9seg",
      )

      # Flatten synthetic refined_variations.json using cohort_config.
      refined_json = tmp_path / "refined_variations.json"
      refined_json.write_text(
          json.dumps([
              {
                  "proposal_id": "proposal_3",
                  "proposal_title": "Synthetic proposal_3",
                  "variations": [
                      {
                          "variation_id": "v01",
                          "candidate_id": "c01",
                          "title": "Synthetic Variation A",
                          "description": (
                              "Synthetic refined candidate A for proposal_3."
                          ),
                          "target_friction_resolved": "Transparency",
                          "refinement_archetype": "Accountability",
                          "feasibility_assessment": "Within staff budget.",
                      },
                      {
                          "variation_id": "v02",
                          "candidate_id": "c02",
                          "title": "Synthetic Variation B",
                          "description": (
                              "Synthetic refined candidate B for proposal_3."
                          ),
                          "target_friction_resolved": "Public trust",
                          "refinement_archetype": "Oversight",
                          "feasibility_assessment": "Verified.",
                      },
                  ],
              },
              {
                  "proposal_id": "proposal_1",
                  "proposal_title": "Synthetic proposal_1",
                  "variations": [
                      {
                          "variation_id": "v01",
                          "candidate_id": "c01",
                          "title": "Synthetic Proposal 1 Variation",
                          "description": (
                              "Synthetic refined candidate for proposal_1."
                          ),
                          "target_friction_resolved": "Mobility inclusion",
                          "refinement_archetype": "Scope Inclusion",
                          "feasibility_assessment": "Verified.",
                      },
                  ],
              },
          ])
      )
      flat_csv = tmp_path / "refined_candidates.csv"
      flat_df = cohort_config.flatten_refined_variations_to_csv(
          refined_json_path=refined_json,
          output_csv_path=flat_csv,
          arm="agentic",
          slate_path=artifacts.proposals_json,
      )
      flat_df["post_simplified_statement"] = flat_df["proposition"]
      simplified_csv = tmp_path / "refined_candidates_simplified.csv"
      flat_df.to_csv(simplified_csv, index=False)

      split_dir = tmp_path / "per_proposal_candidates"
      split_paths = presurvey_refinement.split_candidates_by_proposal(
          simplified_csv, split_dir
      )
      self.assertCountEqual(list(split_paths), ["proposal_3", "proposal_1"])

      # Synthesize Simulated Jury outputs per proposal.
      jury_out_dir = tmp_path / "per_proposal_jury"
      jury_out_dir.mkdir()

      p1_df = pd.read_csv(
          split_paths["proposal_1"],
          keep_default_na=False,
          na_values=[""],
      )
      p1_df["agree_rate"] = [0.60, 0.85]
      p1_df["minmax_approval"] = [0.20, 0.70]
      p1_df["bottleneck_segment"] = ["seg_no_car", "seg_republican"]
      p1_df["gic_product"] = [0.10, 0.45]
      p1_df["gic_geomean"] = [0.55, 0.80]
      p1_df["bridging_rank"] = [2, 1]
      p1_df.to_csv(jury_out_dir / "proposal_1_jury_results.csv", index=False)

      # For proposal_3, baseline holds bridging_rank=1; v02 must still win
      # is_top_bridging among non-baseline refined candidates.
      p3_df = pd.read_csv(
          split_paths["proposal_3"], keep_default_na=False, na_values=[""]
      )
      p3_df["agree_rate"] = [0.90, 0.75, 0.82]
      p3_df["minmax_approval"] = [0.85, 0.60, 0.78]
      p3_df["bottleneck_segment"] = [
          "seg_republican",
          "seg_no_car",
          "seg_republican",
      ]
      p3_df["gic_product"] = [0.60, 0.30, 0.50]
      p3_df["gic_geomean"] = [0.88, 0.70, 0.80]
      p3_df["bridging_rank"] = [1, 3, 2]
      p3_df.to_csv(jury_out_dir / "proposal_3_jury_results.csv", index=False)

      combined_csv = tmp_path / "presurvey_bridging_results.csv"
      combined_df = presurvey_refinement.combine_per_proposal_jury_results(
          per_proposal_dir=jury_out_dir,
          output_csv=combined_csv,
          baseline_csv=artifacts.baseline_support_csv,
          segment_mode="9seg",
      )
      self.assertTrue(combined_csv.is_file())
      self.assertEqual(combined_df.shape[0], 5)

      # Canonical round order places proposal_1 (Round 1) ahead of
      # proposal_3 (Round 2), ordered by bridging_rank within each proposal.
      self.assertEqual(
          combined_df["proposal_id"].tolist(),
          [
              "proposal_1",
              "proposal_1",
              "proposal_3",
              "proposal_3",
              "proposal_3",
          ],
      )
      self.assertEqual(combined_df["bridging_rank"].tolist(), [1, 2, 1, 2, 3])

      top_rows = combined_df[combined_df["is_top_bridging"]]
      self.assertEqual(top_rows.shape[0], 2)
      top_by_prop = dict(zip(top_rows["proposal_id"], top_rows["variation_id"]))
      self.assertEqual(
          top_by_prop,
          {"proposal_1": "v01", "proposal_3": "v02"},
      )

      # Check empirical pre-survey baseline merge and delta math on proposal_1 v01.
      p1_top = combined_df[
          (combined_df["proposal_id"] == "proposal_1")
          & (combined_df["variation_id"] == "v01")
      ].iloc[0]
      self.assertAlmostEqual(
          float(p1_top["baseline_overall_approval"]), 0.6667, 4
      )
      self.assertAlmostEqual(float(p1_top["baseline_minmax"]), 0.0, 4)
      self.assertEqual(p1_top["baseline_bottleneck"], "No-Car")
      self.assertAlmostEqual(
          float(p1_top["overall_approval_delta"]), 0.85 - 0.6667, 4
      )
      self.assertAlmostEqual(float(p1_top["minmax_delta"]), 0.70, 4)

      # Verify 7-segment baseline merge selects minmax_7seg and bottleneck_7seg.
      combined_7seg_csv = tmp_path / "presurvey_bridging_results_7seg.csv"
      combined_7seg = presurvey_refinement.combine_per_proposal_jury_results(
          per_proposal_dir=jury_out_dir,
          output_csv=combined_7seg_csv,
          baseline_csv=artifacts.baseline_support_csv,
          segment_mode="7seg",
      )
      p1_top_7seg = combined_7seg[
          (combined_7seg["proposal_id"] == "proposal_1")
          & (combined_7seg["variation_id"] == "v01")
      ].iloc[0]
      self.assertAlmostEqual(float(p1_top_7seg["baseline_minmax"]), 0.5, 4)
      self.assertEqual(p1_top_7seg["baseline_bottleneck"], "Independent")
      self.assertAlmostEqual(float(p1_top_7seg["minmax_delta"]), 0.20, 4)

  def test_split_candidates_rejects_unsafe_proposal_id(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      tmp_path = pathlib.Path(tmpdir)
      bad_csv = tmp_path / "bad.csv"
      pd.DataFrame([
          {"proposal_id": "../escape", "proposition": "Bad path."},
      ]).to_csv(bad_csv, index=False)

      with self.assertRaises(ValueError):
        presurvey_refinement.split_candidates_by_proposal(
            bad_csv, tmp_path / "out"
        )

  def test_prepare_cli_requires_slate_json(self):
    with self.assertRaisesRegex(ValueError, "--slate_json"):
      presurvey_refinement.main([
          "--mode",
          "prepare",
          "--p2a_presurvey_csv",
          "/tmp/fake.csv",
          "--output_dir",
          "/tmp/fake_out",
      ])


if __name__ == "__main__":
  unittest.main()
