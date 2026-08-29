"""Tests for the blind-rating pre-registration.

These pin the pre-registered protocol itself: the frame-selection rule, the
direction of the rater scale, the block bootstrap's scan grouping, the negative
control, the validity preconditions and every verdict band. If one of these
starts failing after a rating exists, the protocol moved after the fact -- which
is the exact failure the pre-registration is there to prevent.
"""

import functools
import importlib
import json
import pathlib
import re
import tempfile

import numpy as np
import pytest

from scripts import analyze_blind_ratings as abr
from src.validation.blind_rating import (
    ALPHA,
    BOOTSTRAP_BLOCK_SEGMENTS,
    CANNOT_RATE,
    CROP_BAND_FRACTION,
    DUPLICATE_SCANS,
    FRAMES_PER_SHEET_MAX,
    FRAMES_PER_SHEET_MIN,
    HOOD_FALLBACK_FRACTION,
    HOOD_PER_CLIP,
    MIN_PER_AUC_GROUP,
    MIN_RATED_SEGMENTS,
    NULL_RESULT_TEMPLATE,
    PRIMARY_EXCLUDES_MULTI_CLIP,
    PROTOCOL_SEGMENT_LEN_M,
    RATING_INSTRUCTIONS,
    RATING_SCALE,
    RUBRIC_VERSION,
    SOURCE_SCAN,
    STATED_LIMITATIONS,
    _block_indices,
    block_bootstrap_ci,
    check_validity,
    condition_score,
    crop_box,
    detectable_rho,
    good_bad_auc,
    inter_rater,
    permutation_null,
    select_frame_indices,
    verdict_for,
)


class TestFrameSelection:
    @pytest.mark.parametrize("n", range(FRAMES_PER_SHEET_MIN, 40))
    def test_sheet_size_always_inside_the_preregistered_band(self, n):
        picks = select_frame_indices(n)
        assert FRAMES_PER_SHEET_MIN <= len(picks) <= FRAMES_PER_SHEET_MAX
        assert len(set(picks)) == len(picks)
        assert all(0 <= p < n for p in picks)
        assert picks == sorted(picks)

    def test_short_segments_return_every_frame_never_padded(self):
        # A segment with too few frames is excluded upstream, not topped up from
        # a neighbour -- so the selector must not invent indices it does not have.
        assert select_frame_indices(4) == [0, 1, 2, 3]
        assert select_frame_indices(0) == []

    def test_picks_span_the_whole_segment(self):
        # Even spacing is the point: clustering the picks at one end would let a
        # single good or bad stretch decide the rating for 100 m of road.
        picks = select_frame_indices(20)
        assert picks[0] == 0
        assert picks[-1] == 19


class TestCrop:
    @pytest.mark.parametrize("hood", [0.63, 0.726, 0.811])
    def test_crop_never_reaches_the_status_bar_or_the_hood(self, hood):
        # The bottom of the crop is the hood line itself, so the burnt-in date,
        # clock, latitude/longitude and speed below it can never reach a rater.
        left, top, right, bottom = crop_box(2560, 1440, hood)
        assert bottom == pytest.approx(hood * 1440, abs=1)
        assert 0 <= top < bottom <= 1440
        assert 0 <= left < right <= 2560

    def test_band_height_is_the_preregistered_fraction(self):
        _, top, _, bottom = crop_box(2560, 1440, 0.811)
        assert bottom - top == pytest.approx(CROP_BAND_FRACTION * 1440, abs=1)

    def test_a_high_hood_line_clamps_at_the_top_edge(self):
        _, top, _, bottom = crop_box(2560, 1440, 0.20)
        assert top == 0
        assert bottom > top

    def test_fallback_is_the_most_conservative_measured_hood(self):
        # A fallback must never be looser than the worst real scan, or it could
        # leave hood and status bar in the crop for a scan that failed detection.
        assert HOOD_FALLBACK_FRACTION == 0.63


class TestRaterScaleDirection:
    def test_condition_score_runs_the_same_way_as_pci(self):
        # rating 1 = no distress = best road = highest condition score
        assert condition_score(1) == 5
        assert condition_score(5) == 1

    def test_rubric_covers_one_to_five_and_names_no_pci_numbers(self):
        assert set(RATING_SCALE) == {1, 2, 3, 4, 5}
        # Anchoring a rater to the scale under test would manufacture agreement.
        joined = " ".join(RATING_SCALE.values()).lower()
        assert "pci" not in joined


class TestPower:
    def test_detectable_effect_shrinks_as_the_sample_grows(self):
        assert detectable_rho(100) < detectable_rho(51) < detectable_rho(20)

    def test_the_figures_for_the_sample_that_actually_exists(self):
        # 51 was the count before commit 4a354ff found two of the three scan
        # directories to be byte-identical copies of clips already inside the
        # third. The real population is 36 rated sheets, 31 of them single-clip
        # (PRIMARY). Both floors are above the +0.41 that was measured, which is
        # the whole reason the result reads as underpowered rather than as a
        # null -- so a stale 51 here would have quietly overstated the power.
        assert detectable_rho(31) == pytest.approx(0.50, abs=0.01)
        assert detectable_rho(36) == pytest.approx(0.46, abs=0.01)

    def test_undefined_below_four_observations(self):
        assert np.isnan(detectable_rho(3))


class TestBlockBootstrap:
    def test_a_block_never_straddles_two_scans(self):
        # Adjacent segments of ONE drive are correlated; segments of two
        # different drives are not, so mixing them into a block would fabricate
        # a dependency that is not in the data.
        groups = [np.arange(0, 10), np.arange(10, 15)]
        rng = np.random.default_rng(0)
        for _ in range(200):
            drawn = _block_indices(rng, groups, BOOTSTRAP_BLOCK_SEGMENTS)
            assert len(drawn) == 15
            assert np.count_nonzero(drawn < 10) == 10
            assert np.count_nonzero(drawn >= 10) == 5

    def test_group_shorter_than_the_block_still_resamples(self):
        groups = [np.arange(0, 2)]
        rng = np.random.default_rng(0)
        drawn = _block_indices(rng, groups, BOOTSTRAP_BLOCK_SEGMENTS)
        assert len(drawn) == 2

    def test_ci_brackets_a_strong_signal_away_from_zero(self):
        rng = np.random.default_rng(7)
        cond = rng.integers(1, 6, size=48)
        pci = 55 + 8 * cond + rng.normal(0, 2, size=48)
        scans = ["a"] * 30 + ["b"] * 18
        lo, hi = block_bootstrap_ci(pci, cond, scans, rounds=400)
        assert lo > 0
        assert lo <= hi <= 1.0

    def test_ci_includes_zero_on_noise(self):
        rng = np.random.default_rng(11)
        cond = rng.integers(1, 6, size=48)
        pci = rng.normal(70, 10, size=48)
        scans = ["a"] * 30 + ["b"] * 18
        lo, hi = block_bootstrap_ci(pci, cond, scans, rounds=400)
        assert lo < 0 < hi

    def test_constant_input_returns_nan_rather_than_a_confident_zero(self):
        pci = np.full(12, 80.0)
        cond = np.full(12, 3.0)
        lo, hi = block_bootstrap_ci(pci, cond, ["a"] * 12, rounds=50)
        assert np.isnan(lo) and np.isnan(hi)


class TestNegativeControl:
    def test_real_signal_beats_its_own_shuffle_null(self):
        cond = np.tile([1, 2, 3, 4, 5], 8)
        pci = 50 + 9 * cond
        p, (lo, hi) = permutation_null(pci, cond, rounds=500)
        assert p < ALPHA
        assert lo < 0 < hi  # the null itself is centred on chance

    def test_pure_noise_does_not(self):
        rng = np.random.default_rng(3)
        cond = rng.integers(1, 6, size=40)
        pci = rng.normal(70, 10, size=40)
        p, _ = permutation_null(pci, cond, rounds=500)
        assert p > ALPHA

    def test_p_value_can_never_be_zero(self):
        cond = np.arange(1, 31, dtype=float)
        pci = cond * 3.0
        p, _ = permutation_null(pci, cond, rounds=100)
        assert p > 0


class TestGoodBadAuc:
    def test_perfect_separation_scores_one(self):
        ratings = np.array([1] * 6 + [5] * 6)
        pci = np.array([90] * 6 + [40] * 6, dtype=float)
        auc, n_good, n_bad = good_bad_auc(pci, ratings)
        assert auc == pytest.approx(1.0)
        assert (n_good, n_bad) == (6, 6)

    def test_the_middle_rating_is_dropped_not_assigned(self):
        ratings = np.array([1] * 6 + [3] * 10 + [5] * 6)
        pci = np.array([90] * 6 + [70] * 10 + [40] * 6, dtype=float)
        _, n_good, n_bad = good_bad_auc(pci, ratings)
        assert (n_good, n_bad) == (6, 6)

    def test_too_small_a_group_returns_no_auc_instead_of_a_number(self):
        ratings = np.array([1] * (MIN_PER_AUC_GROUP - 1) + [5] * 8)
        pci = np.arange(len(ratings), dtype=float)
        auc, _, _ = good_bad_auc(pci, ratings)
        assert auc is None


class TestValidityPreconditions:
    def test_small_sample_is_flagged(self):
        fails = check_validity(np.arange(10.0), np.array([1, 2, 3] * 3 + [4]), 10)
        assert any("rated segments" in f for f in fails)

    def test_a_flat_rater_is_flagged(self):
        pci = np.arange(40.0)
        ratings = np.full(40, 3)
        fails = check_validity(pci, ratings, 40)
        assert any("distinct values" in f for f in fails)

    def test_a_flat_pci_is_flagged(self):
        rng = np.random.default_rng(5)
        ratings = rng.integers(1, 6, size=40)
        fails = check_validity(np.full(40, 80.0), ratings, 40)
        assert any("PaveScan PCI spread" in f for f in fails)

    def test_a_healthy_sample_passes_clean(self):
        rng = np.random.default_rng(5)
        ratings = rng.integers(1, 6, size=MIN_RATED_SEGMENTS + 5)
        pci = rng.normal(70, 12, size=MIN_RATED_SEGMENTS + 5)
        assert check_validity(pci, ratings, MIN_RATED_SEGMENTS + 5) == []


class TestVerdictBands:
    def test_validity_failure_voids_any_band(self):
        v = verdict_for(0.95, (0.9, 0.99), 0.001, ["only 4 rated segments"])
        assert v.startswith("VOID")

    def test_strong(self):
        assert verdict_for(0.70, (0.45, 0.85), 0.001, []).startswith("STRONG")

    def test_strong_rho_with_a_loose_ci_is_only_moderate(self):
        # A big point estimate that the interval cannot support is not strong.
        assert verdict_for(0.70, (0.10, 0.92), 0.01, []).startswith("MODERATE")

    def test_moderate_and_weak(self):
        assert verdict_for(0.45, (0.10, 0.70), 0.01, []).startswith("MODERATE")
        assert verdict_for(0.25, (0.05, 0.45), 0.03, []).startswith("WEAK")

    def test_interval_through_zero_is_no_agreement(self):
        v = verdict_for(0.25, (-0.10, 0.55), 0.04, [])
        assert v.startswith("NO AGREEMENT")

    def test_failed_negative_control_overrides_a_passing_band(self):
        # rho and CI would read STRONG, but the shuffle reproduces it.
        v = verdict_for(0.70, (0.45, 0.85), 0.42, [])
        assert v.startswith("NO AGREEMENT")

    def test_inverted_is_distinct_from_no_agreement(self):
        v = verdict_for(-0.55, (-0.80, -0.20), 0.002, [])
        assert v.startswith("INVERTED")

    def test_no_agreement_wording_never_claims_the_opposite(self):
        v = verdict_for(0.05, (-0.25, 0.35), 0.60, [])
        assert "NOT 'we measured the opposite'" in v

    def test_nan_is_inconclusive_not_a_band(self):
        assert verdict_for(float("nan"), (0.1, 0.2), 0.01, []).startswith(
            "INCONCLUSIVE"
        )


class TestInterRater:
    def test_identical_raters_agree_perfectly(self):
        a = np.array([1, 2, 3, 4, 5, 4, 3, 2])
        rho, _ = inter_rater(a, a)
        assert rho == pytest.approx(1.0)


class TestFootageSelection:
    def test_the_two_duplicate_scans_are_named_and_excluded(self):
        # Both were measured byte-identical to clips inside the source scan.
        # Rating them would have fed the same road to the correlation twice.
        assert SOURCE_SCAN not in DUPLICATE_SCANS
        assert set(DUPLICATE_SCANS) == {
            "scan_20260815-232258_d767",
            "scan_20260816-011614_b5a1",
        }
        for scan, origin in DUPLICATE_SCANS.items():
            assert SOURCE_SCAN in origin, scan

    def test_hood_is_measured_per_clip(self):
        # The camera was re-mounted twice inside the source scan; one per-scan
        # figure left hood and its GPS bar in the crop for three clips.
        assert HOOD_PER_CLIP is True

    def test_straddling_buckets_are_excluded_from_the_primary_not_hidden(self):
        assert PRIMARY_EXCLUDES_MULTI_CLIP is True

    def test_power_note_matches_the_real_sample(self):
        # 31 single-clip segments primary, 36 with straddlers as sensitivity.
        assert detectable_rho(31) == pytest.approx(0.50, abs=0.01)
        assert detectable_rho(36) == pytest.approx(0.46, abs=0.01)


class TestFraming:
    def test_the_null_writeup_exists_before_any_rating(self):
        assert "no rank agreement measured" in NULL_RESULT_TEMPLATE
        assert "not PCI accuracy" in NULL_RESULT_TEMPLATE

    def test_limitations_name_the_manhole_ceiling_and_the_framing(self):
        joined = " ".join(STATED_LIMITATIONS)
        assert "Seven manhole/utility cover sightings" in joined
        assert "Not PCI accuracy" in joined

    def test_limitations_name_the_duplicate_scans_and_the_straddlers(self):
        # Both cost the study sample size. Neither may be quietly omitted.
        joined = " ".join(STATED_LIMITATIONS)
        assert "byte-identical" in joined
        assert "sensitivity check, never silently dropped" in joined

    def test_the_protocol_segment_length_is_the_pinned_one(self):
        assert PROTOCOL_SEGMENT_LEN_M == 100.0


# ---------------------------------------------------------------------------
# The analysis script. These pin the join and the reporting rules, not the
# arithmetic -- the arithmetic is pinned above, on the pre-registration itself.
# ---------------------------------------------------------------------------


class TestRatingParsing:
    def test_jsonl_rows_round_trip(self, tmp_path):
        p = tmp_path / "ratings_x.jsonl"
        p.write_text(
            '{"sheet_id":"sheet_001","rating":2,"note":"a"}\n'
            '{"sheet_id":"sheet_002","rating":"X","note":"b"}\n',
            encoding="utf-8",
        )
        rows = abr.read_ratings(p)
        assert [r["sheet_id"] for r in rows] == ["sheet_001", "sheet_002"]
        assert rows[1]["rating"] == abr.CANNOT_RATE

    def test_the_phone_page_string_parses_to_the_same_rows(self):
        rows = abr.parse_pasted("blind-rating-1.0 sheet_001=2 sheet_002=X sheet_003=5")
        assert rows == [
            {"sheet_id": "sheet_001", "rating": 2, "note": ""},
            {"sheet_id": "sheet_002", "rating": abr.CANNOT_RATE, "note": ""},
            {"sheet_id": "sheet_003", "rating": 5, "note": ""},
        ]

    def test_a_string_from_a_different_rubric_version_is_refused(self):
        # A pasted string is the one input a human can produce by hand. If the
        # rubric moves, an old paste must not be silently analysed under the new
        # scale.
        with pytest.raises(ValueError, match="rubric"):
            abr.parse_pasted("blind-rating-0.9 sheet_001=2")

    def test_a_rating_outside_the_scale_is_refused_not_clamped(self):
        with pytest.raises(ValueError, match="sheet_001"):
            abr.parse_pasted("blind-rating-1.0 sheet_001=7")


def _key(*specs):
    """specs = (segment_index, clips, pci_exact, [pci_int]) -> a sheet_key payload."""
    sheets = []
    for i, spec in enumerate(specs, start=1):
        idx, clips, pci = spec[0], spec[1], spec[2]
        sheets.append(
            {
                "sheet_id": f"sheet_{i:03d}",
                "scan": "scan_test",
                "segment_index": idx,
                "clips": list(clips),
                "multi_clip": len(clips) > 1,
                "pci": spec[3] if len(spec) > 3 else round(pci),
                "pci_exact": pci,
            }
        )
    return {"rubric_version": abr.RUBRIC_VERSION, "sheets": sheets}


def _rows(*numbers):
    return [{"sheet_id": f"sheet_{i:03d}", "rating": 2} for i in numbers]


class TestJoin:
    def test_cannot_rate_rows_are_dropped_and_counted_never_coerced(self):
        key = _key((0, [0], 90.0), (1, [0], 80.0))
        rows = [
            {"sheet_id": "sheet_001", "rating": 2},
            {"sheet_id": "sheet_002", "rating": abr.CANNOT_RATE},
        ]
        joined, n_x = abr.join(rows, key)
        assert n_x == 1
        assert [j.sheet_id for j in joined] == ["sheet_001"]

    def test_rows_come_back_in_route_order_not_sheet_id_order(self):
        # Sheet IDs are shuffled by design, so file order is not route order.
        # The block bootstrap resamples runs of CONSECUTIVE segments, so feeding
        # it sheet-ID order would resample unrelated stretches together and
        # silently undo the block.
        key = _key((7, [0], 90.0), (2, [0], 80.0), (4, [0], 70.0))
        joined, _ = abr.join(_rows(1, 2, 3), key)
        assert [j.segment_index for j in joined] == [2, 4, 7]

    def test_an_unknown_sheet_id_is_an_error_not_a_silent_skip(self):
        key = _key((0, [0], 90.0))
        with pytest.raises(KeyError, match="sheet_999"):
            abr.join([{"sheet_id": "sheet_999", "rating": 2}], key)

    def test_a_missing_rating_is_an_error_not_a_shorter_sample(self):
        key = _key((0, [0], 90.0), (1, [0], 80.0))
        with pytest.raises(ValueError, match="sheet_002"):
            abr.join(_rows(1), key)

    def test_the_exact_pci_is_used_not_the_rounded_display_value(self):
        key = _key((0, [0], 92.517, 93))
        joined, _ = abr.join(_rows(1), key)
        assert joined[0].pci == pytest.approx(92.517)
        assert joined[0].pci_rounded == 93

    def test_condition_score_flips_the_rater_scale(self):
        key = _key((0, [0], 90.0))
        joined, _ = abr.join([{"sheet_id": "sheet_001", "rating": 4}], key)
        assert joined[0].cond == condition_score(4)


class TestPrimaryAndSensitivitySets:
    def test_primary_drops_clip_straddlers_and_sensitivity_keeps_them(self):
        key = _key((0, [0], 90.0), (1, [0, 1], 80.0), (2, [1], 70.0))
        joined, _ = abr.join(_rows(1, 2, 3), key)
        assert len(abr.sensitivity_set(joined)) == 3
        assert [j.segment_index for j in abr.primary_set(joined)] == [0, 2]

    def test_the_split_is_the_pre_registered_one(self):
        # If PRIMARY_EXCLUDES_MULTI_CLIP were ever flipped off, the primary set
        # would silently become the sensitivity set.
        assert PRIMARY_EXCLUDES_MULTI_CLIP is True


class TestGrouping:
    def test_scan_grouping_is_the_pre_registered_literal(self):
        key = _key((0, [0], 90.0), (1, [1], 80.0))
        joined, _ = abr.join(_rows(1, 2), key)
        assert abr.group_keys(joined, "scan") == ["scan_test", "scan_test"]

    def test_clip_grouping_separates_the_re_mounts(self):
        key = _key((0, [0], 90.0), (1, [1], 80.0), (2, [1, 2], 70.0))
        joined, _ = abr.join(_rows(1, 2, 3), key)
        assert abr.group_keys(joined, "clip") == ["clip 0", "clip 1", "clip 1"]

    def test_an_unknown_grouping_is_refused(self):
        with pytest.raises(ValueError, match="grouping"):
            abr.group_keys([], "ward")


class TestAucReporting:
    def test_too_few_clearly_bad_segments_reports_not_computed_with_the_counts(self):
        # The real sample has 22 good and 1 bad against a floor of 5. Printing
        # nothing would read as an omission; printing a number would mean the
        # split had been moved to manufacture one.
        line = abr.auc_line([90.0] * 22 + [60.0], [1] * 22 + [4])
        assert "not computed" in line
        assert "22 good" in line and "1 bad" in line
        assert f"floor {MIN_PER_AUC_GROUP}" in line

    def test_a_computable_auc_is_reported_as_a_number(self):
        pci = [95.0, 94.0, 93.0, 92.0, 91.0, 50.0, 51.0, 52.0, 53.0, 54.0]
        ratings = [1] * 5 + [5] * 5
        line = abr.auc_line(pci, ratings)
        assert "not computed" not in line
        assert "1.00" in line


class TestReportFraming:
    def test_a_single_rater_reports_inter_rater_as_unavailable(self):
        # Silence here would read as "we did not need it". Inter-rater agreement
        # is the ceiling on what any method could score on this footage, so its
        # absence is a limitation that has to be said out loud.
        text = abr.inter_rater_section({"claude": []})
        assert "not available" in text.lower()
        assert "one rater" in text.lower()

    def test_two_raters_get_a_real_inter_rater_number(self):
        a = [1, 2, 3, 4, 5, 4, 3, 2]
        text = abr.inter_rater_section({"a": a, "b": list(a)})
        assert "+1.00" in text

    def test_the_framing_line_says_rank_agreement_not_accuracy(self):
        assert "rank agreement" in abr.FRAMING.lower()
        assert "not pci accuracy" in abr.FRAMING.lower()


class TestAgainstTheRealCommittedFiles:
    """The join must work on the files on the branch, not just on fixtures."""

    def test_every_committed_rating_joins_to_the_key(self):
        key = json.loads(abr.KEY_PATH.read_text(encoding="utf-8"))
        rows = abr.read_ratings(abr.RATINGS_DIR / "ratings_claude.jsonl")
        joined, n_x = abr.join(rows, key)
        assert len(rows) == len(key["sheets"]) == 36
        assert n_x == 0
        assert len(abr.primary_set(joined)) == 31
        assert len(abr.sensitivity_set(joined)) == 36

    def test_the_primary_set_clears_the_pre_registered_minimum(self):
        key = json.loads(abr.KEY_PATH.read_text(encoding="utf-8"))
        rows = abr.read_ratings(abr.RATINGS_DIR / "ratings_claude.jsonl")
        joined, _ = abr.join(rows, key)
        assert len(abr.primary_set(joined)) >= MIN_RATED_SEGMENTS


def _joined(clips_and_pci, ratings):
    """(clip, pci) pairs + ratings -> the Joined rows the analyser works on."""
    key = _key(
        *[(i, [c], pci) for i, (c, pci) in enumerate(clips_and_pci)],
    )
    rows = [
        {"sheet_id": f"sheet_{i:03d}", "rating": r}
        for i, r in enumerate(ratings, start=1)
    ]
    joined, _ = abr.join(rows, key)
    return joined


class TestDuplicateRatings:
    def test_the_same_sheet_rated_twice_is_refused_not_counted_twice(self):
        # Two pastes concatenated, or a file appended to instead of rewritten,
        # would silently inflate n and narrow every interval -- and the existing
        # "every sheet has a rating" check cannot see it, because a duplicate
        # plus a missing sheet still balances.
        key = _key((0, [0], 90.0), (1, [0], 80.0))
        rows = [
            {"sheet_id": "sheet_001", "rating": 2},
            {"sheet_id": "sheet_002", "rating": 3},
            {"sheet_id": "sheet_001", "rating": 4},
        ]
        with pytest.raises(ValueError, match="rated more than once"):
            abr.join(rows, key)

    def test_a_duplicate_marked_X_is_refused_too(self):
        key = _key((0, [0], 90.0), (1, [0], 80.0))
        rows = [
            {"sheet_id": "sheet_001", "rating": 2},
            {"sheet_id": "sheet_002", "rating": 3},
            {"sheet_id": "sheet_002", "rating": abr.CANNOT_RATE},
        ]
        with pytest.raises(ValueError, match="rated more than once"):
            abr.join(rows, key)


class TestSheetWriteOrder:
    def test_strips_are_written_in_sheet_id_order_not_route_order(self):
        # File mtimes are metadata the ID shuffle cannot reach: writing in route
        # order stamps the sheets with timestamps that increase along the road,
        # and `ls -t` then hands back the adjacency the shuffle exists to hide.
        bcs = pytest.importorskip("scripts.build_contact_sheets")
        route_order = [
            {"segment_index": 0, "sheet_id": "sheet_030"},
            {"segment_index": 1, "sheet_id": "sheet_004"},
            {"segment_index": 2, "sheet_id": "sheet_017"},
        ]
        written = bcs.write_order(route_order)
        assert [r["sheet_id"] for r in written] == [
            "sheet_004",
            "sheet_017",
            "sheet_030",
        ]
        assert [r["segment_index"] for r in written] != [0, 1, 2]


class TestPostHocRobustness:
    """The caveats carry numbers, so the numbers have to be computed."""

    def test_within_clip_separates_corridor_agreement_from_stretch_agreement(self):
        # Three clips. Between clips the ordering is perfect -- clip 0 is the
        # good corridor, clip 2 the bad one -- while INSIDE every clip the PCI
        # and the rating run in opposite directions. A raw Spearman still reads
        # positive off the corridor ordering alone; the within-clip statistic is
        # what shows there is no agreement about stretches, which is exactly the
        # effective-n caveat.
        rows = _joined(
            [
                (0, 90.0),
                (0, 92.0),
                (0, 94.0),
                (1, 75.0),
                (1, 77.0),
                (1, 79.0),
                (2, 60.0),
                (2, 62.0),
                (2, 64.0),
            ],
            [1, 2, 3, 2, 3, 4, 3, 4, 5],  # rating 1 = best road
        )
        raw, _ = abr.spearman_rho([j.pci for j in rows], [j.cond for j in rows])
        within, _, n = abr.within_clip_rho(rows)
        means, _, n_clips = abr.clip_means_rho(rows)
        assert raw > 0.3  # the corridor ordering alone carries it
        assert within < 0  # inside a clip the two disagree outright
        assert n == 9 and n_clips == 3
        assert means == pytest.approx(1.0)

    def test_a_clip_with_one_segment_cannot_be_centred_and_is_left_out(self):
        rows = _joined(
            [(0, 95.0), (0, 90.0), (0, 85.0), (0, 80.0), (1, 70.0)], [1, 2, 3, 4, 5]
        )
        _, _, n = abr.within_clip_rho(rows)
        assert n == 4

    def test_leave_one_clip_out_is_reported_worst_first(self):
        rows = _joined(
            [(0, 95.0), (0, 90.0), (1, 80.0), (1, 70.0), (2, 60.0), (2, 50.0)],
            [1, 2, 2, 3, 4, 5],
        )
        loo = abr.leave_one_clip_out(rows)
        # Worst first: the caveat quotes the most damaging drop, so a reader is
        # never handed the flattering one by accident.
        assert [r["rho"] for r in loo] == sorted(r["rho"] for r in loo)
        assert {r["dropped_clip"] for r in loo} == {0, 1, 2}

    def test_the_sweep_reports_the_preregistered_block_unchanged(self):
        # The sweep must not become a way to re-choose the block length: the
        # pre-registered one has to appear in it with the value the verdict used.
        rows = _joined([(0, 95.0 - 5 * i) for i in range(8)], [1, 1, 2, 2, 3, 3, 4, 5])
        sweep = abr.block_length_sweep(rows)
        assert str(BOOTSTRAP_BLOCK_SEGMENTS) in sweep
        expected = block_bootstrap_ci(
            [j.pci for j in rows], [j.cond for j in rows], abr.group_keys(rows, "scan")
        )
        assert sweep[str(BOOTSTRAP_BLOCK_SEGMENTS)] == pytest.approx(list(expected))


class TestResultArtifact:
    """The one artifact every other surface quotes instead of recomputing."""

    @pytest.fixture(scope="class")
    @staticmethod
    def built(tmp_path_factory):
        # Class-scoped: robustness runs 23 bootstraps of 5000 rounds, and four
        # tests asking the same question do not need four of them.
        tmp_path = tmp_path_factory.mktemp("result")
        rows = _joined(
            [(c, 95.0 - 4 * i) for i, c in enumerate([0, 0, 0, 1, 1, 1, 2, 2, 2])],
            [1, 2, 2, 3, 3, 4, 4, 5, 5],
        )
        primary = abr.analyse(rows, "PRIMARY (single-clip segments)")
        sens = abr.analyse(rows, "SENSITIVITY (adds clip-straddlers)")
        ratings = tmp_path / "ratings_claude.jsonl"
        ratings.write_text("{}\n", encoding="utf-8")
        key = tmp_path / "sheet_key.json"
        key.write_text("{}\n", encoding="utf-8")
        return primary, abr.build_result(
            primary,
            sens,
            abr.robustness(rows),
            rater="claude",
            ratings_path=ratings,
            key_path=key,
            inter_rater_text="none",
        )

    def test_the_json_carries_the_same_numbers_the_run_printed(self, built):
        # A separate surface that recomputes the result is a separate surface
        # that can disagree with it. These must come from one run.
        primary, result = built
        assert result["primary"]["rho"] == primary["rho"]
        assert result["primary"]["n"] == primary["n"]
        assert result["primary"]["ci_95"] == list(primary["cis"]["scan"])
        assert result["primary"]["permutation_p"] == primary["permutation_p"]
        assert result["verdict"] == primary["verdict"]
        json.dumps(result)  # must survive serialisation as-is

    def test_the_quotable_sentence_makes_no_claim_the_data_cannot_carry(self, built):
        _, result = built
        sentence = result["quotable_sentence"].lower()
        for claim in ("validated", "accurate", "proves", "compliant"):
            assert claim not in sentence
        assert "not pci accuracy" in sentence

    def test_the_caveats_say_the_blinding_was_self_attested(self, built):
        _, result = built
        joined = " ".join(result["caveats"]).lower()
        assert "self-attested" in joined
        assert "l2" in joined  # the mtime leak travels with the number

    def test_the_split_is_recorded_as_a_pre_rating_amendment(self, built):
        # The PRIMARY/SENSITIVITY split was NOT in the 15:43 registration. A
        # reader who is told otherwise cannot check the one thing that matters.
        _, result = built
        amendment = [
            c for c in result["pre_registration"]["commits"] if c["hash"] == "4a354ff"
        ]
        assert amendment and "PRIMARY/SENSITIVITY split" in amendment[0]["what"]
        assert "15:43" in result["pre_registration"]["note"]

    def test_the_committed_result_is_the_one_the_pipeline_produced(self):
        # Pins the artifact itself, not a recomputation of it.
        path = abr.RATINGS_DIR / "result_phase1.json"
        if not path.exists():
            pytest.skip("result_phase1.json is written by --json; not built yet")
        result = json.loads(path.read_text(encoding="utf-8"))
        assert result["schema"] == "pavescan.blind_rating.result/1"
        assert result["primary"]["n"] == 31
        assert result["sensitivity"]["n"] == 36
        assert result["primary"]["verdict"].startswith("NO AGREEMENT")
        assert result["rubric_version"] == RUBRIC_VERSION
        # Everything except the artifact's own list of words it must never use.
        body = json.dumps({k: v for k, v in result.items() if k != "never_say"}).lower()
        for claim in ("validated", "validates", "compliant", "accuracy of"):
            assert claim not in body


@functools.lru_cache(maxsize=1)
def _rating_page():
    """The rendered page, built against the real strips when they are on disk
    and grey stand-ins when they are not.

    The strips are git-ignored, so on a fresh clone every check below used to
    skip -- silently, and including the ones that keep the page blind. A page
    built from placeholder strips exercises identical markup, so there is no
    reason for these to be conditional on a build product.
    """
    brp = importlib.import_module("scripts.build_rating_page")
    if brp.WEB_DIR.exists() and brp.INDEX_PATH.exists():
        index = json.loads(brp.INDEX_PATH.read_text(encoding="utf-8"))
        return brp, brp.build_html(index["sheets"])

    from PIL import Image

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="blind-rating-web-"))
    sheets = []
    for n in range(1, 4):
        sheet_id = f"sheet_{n:03d}"
        strips = []
        for i in range(1, 4):
            name = f"{sheet_id}_{i}.jpg"
            Image.new("RGB", (760, 300), (107, 109, 112)).save(tmp / name, quality=55)
            strips.append(name)
        sheets.append({"sheet_id": sheet_id, "strips": strips})
    return brp, brp.build_html(sheets, web_dir=tmp)


class TestRatingPage:
    """The phone page. Its one safety-critical property is that it stays blind."""

    def _page(self):
        return _rating_page()

    def test_the_page_declares_a_phone_viewport(self):
        # Without these three lines a phone lays the page out at 980 CSS px and
        # shrinks it to fit, so the strips arrive too small to rate and the
        # buttons too small to hit. A desktop browser resized to 390 px does NOT
        # reproduce that -- it honours the window, which is why the first check
        # of this page passed while the page was still broken on a phone.
        _, html = self._page()
        assert html.startswith("<!doctype html>\n")
        assert '<meta charset="utf-8">' in html
        assert (
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            in html
        )

    def test_hiding_a_sheet_survives_the_pages_own_display_rule(self):
        # `.sheet { display: flex }` is an author rule and the browser's
        # `[hidden] { display: none }` is a user-agent rule, so the author one
        # wins and the hidden attribute does nothing. Served as a plain file the
        # page then shows all 36 sheets stacked, and the rate buttons apply to
        # whichever sheet the script thinks is current rather than the one being
        # looked at -- one rater seeing every stretch at once is not a blind
        # rating of one stretch. It only looked right inside an Artifact, whose
        # injected reset carries `[hidden]{display:none!important}`.
        _, html = self._page()
        css = html[html.index("<style>") : html.index("</style>")]
        assert ".sheet[hidden]" in css
        rule = css[css.index(".sheet[hidden]") :]
        assert "display: none" in rule[: rule.index("}")]

    def test_no_key_only_field_reaches_the_markup(self):
        # sheet_key.json carries the scan, the segment index, the chainage and
        # PaveScan's PCI. Any of those in the page would un-blind the rater, and
        # "View source" is one tap away on a phone.
        brp, html = self._page()
        markup = re.sub(r"data:image/jpeg;base64,[A-Za-z0-9+/=]+", "", html).lower()
        for word in brp.FORBIDDEN_IN_MARKUP:
            assert word not in markup, word

    def test_the_page_emits_the_string_the_analyser_parses(self):
        # These two scripts are joined only by a format neither one owns. If the
        # page's prefix and the parser's expectation drift, a rating session is
        # lost with no error until someone reads the traceback.
        _, html = self._page()
        assert f'var RUBRIC = "{RUBRIC_VERSION}";' in html
        assert abr.parse_pasted(f"{RUBRIC_VERSION} sheet_001=3")[0]["rating"] == 3

    def test_the_scale_buttons_carry_no_severity_colour(self):
        # A green 1 and a red 5 would tell the rater which end is bad before
        # they looked at the road. The rubric deliberately carries no PCI
        # numbers for the same reason; colouring the buttons would put the
        # anchor back.
        _, html = self._page()
        css = html[html.index("<style>") : html.index("</style>")]
        rate_rule = css[css.index(".rate {") : css.index('.rate[aria-pressed="true"]')]
        assert "--ground" in rate_rule
        for value in list(RATING_SCALE) + [CANNOT_RATE]:
            assert f'.rate[data-value="{value}"]' not in css

    def test_the_instructions_are_the_pre_registered_ones_not_a_retype(self):
        _, html = self._page()
        for sentence in RATING_INSTRUCTIONS.strip().split("\n\n"):
            assert sentence.strip().split("\n")[0][:40] in html
