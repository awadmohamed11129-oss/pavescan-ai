"""Tests for the blind-rating pre-registration.

These pin the pre-registered protocol itself: the frame-selection rule, the
direction of the rater scale, the block bootstrap's scan grouping, the negative
control, the validity preconditions and every verdict band. If one of these
starts failing after a rating exists, the protocol moved after the fact -- which
is the exact failure the pre-registration is there to prevent.
"""

import numpy as np
import pytest

from src.validation.blind_rating import (
    ALPHA,
    BOOTSTRAP_BLOCK_SEGMENTS,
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
    RATING_SCALE,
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

    def test_the_preregistered_figure_for_this_sample(self):
        # 51 rated segments is what the three usable scans yield.
        assert detectable_rho(51) == pytest.approx(0.39, abs=0.01)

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
