import math

import numpy as np
import pandas as pd
import pytest

from src.validation.ground_truth import GroundTruthClass
from src.validation.matching import CONTROL
from src.validation.stats import (
    MIN_PER_CLASS,
    PERMUTATION_ROUNDS,
    PROTOCOL_SEGMENT_LEN_M,
    aggregate_to_projects,
    auc,
    compare,
    correlation_report,
    permutation_auc,
    spearman,
)

RENEWED = GroundTruthClass.RENEWED.value
SCHEDULED = GroundTruthClass.SCHEDULED.value


def _rows(spec: list[tuple[str, float, str | None]]) -> pd.DataFrame:
    """spec: (gt_class, pci, project_id) -> a labelled-segment frame."""
    return pd.DataFrame(
        [
            {
                "index": i,
                "start_m": i * 100.0,
                "end_m": (i + 1) * 100.0,
                "pci": pci,
                "n_defects": 0,
                "n_frames": 20,
                "gt_class": klass,
                "project_id": project,
                "street": "S",
                "coverage": 1.0,
            }
            for i, (klass, pci, project) in enumerate(spec)
        ]
    )


def test_auc_is_one_when_separation_is_perfect():
    assert auc(np.array([80, 90, 100]), np.array([10, 20, 30])) == pytest.approx(1.0)


def test_auc_is_zero_when_ordering_is_inverted():
    assert auc(np.array([10, 20, 30]), np.array([80, 90, 100])) == pytest.approx(0.0)


def test_auc_is_half_when_the_groups_are_identical():
    same = np.array([50.0, 50.0, 50.0])
    assert auc(same, same) == pytest.approx(0.5)


def test_small_samples_refuse_to_produce_a_statistic():
    result = compare(np.arange(3.0), np.arange(3.0), "tiny")
    assert result.auc is None
    assert result.p_value is None
    assert "too few" in result.note


def test_confidence_interval_is_deterministic():
    pos, neg = np.arange(60.0, 70.0), np.arange(10.0, 20.0)
    assert compare(pos, neg, "a").ci == compare(pos, neg, "a").ci


def test_segments_of_one_project_collapse_to_a_single_observation():
    # Four segments of the same block are one piece of road, not four
    # independent samples; counting them four times would fake statistical power.
    labelled = _rows([(SCHEDULED, pci, "p0") for pci in (30, 40, 50, 60)])
    collapsed = aggregate_to_projects(labelled)
    assert len(collapsed) == 1
    assert collapsed.loc[0, "pci"] == pytest.approx(45.0)
    assert collapsed.loc[0, "n_segments"] == 4


def test_controls_stay_individual_observations():
    labelled = _rows([(CONTROL, 70, None), (CONTROL, 80, None)])
    assert len(aggregate_to_projects(labelled)) == 2


def test_verdict_is_inconclusive_when_a_class_is_thin():
    labelled = _rows([(RENEWED, 90, "r0"), (RENEWED, 85, "r1"), (SCHEDULED, 30, "s0")])
    report = correlation_report(labelled)
    assert "INCONCLUSIVE" in report.verdict
    assert report.primary.auc is None


def test_inverted_positive_control_fails_loudly():
    # Blocks the City already resurfaced scoring WORSE than blocks it has
    # scheduled means the detector is not tracking condition. That must never
    # be reported as a passing correlation.
    spec = [(RENEWED, 20 + i, f"r{i}") for i in range(MIN_PER_CLASS + 1)]
    spec += [(SCHEDULED, 80 + i, f"s{i}") for i in range(MIN_PER_CLASS + 1)]
    report = correlation_report(_rows(spec))
    assert report.positive_control_passed is False
    assert report.verdict.startswith("FAIL")


def test_clean_separation_reads_as_strong():
    spec = [(RENEWED, 88 + i, f"r{i}") for i in range(MIN_PER_CLASS + 3)]
    spec += [(SCHEDULED, 25 + i, f"s{i}") for i in range(MIN_PER_CLASS + 3)]
    report = correlation_report(_rows(spec))
    assert report.primary.auc == pytest.approx(1.0)
    assert report.verdict.startswith("STRONG")
    assert report.positive_control_passed is True


def test_no_signal_reads_as_no_agreement():
    spec = [(RENEWED, 50 + (i % 2), f"r{i}") for i in range(8)]
    spec += [(SCHEDULED, 50 + (i % 2), f"s{i}") for i in range(8)]
    report = correlation_report(_rows(spec))
    assert report.verdict.startswith(("NO AGREEMENT", "WEAK", "FAIL"))


def test_report_always_carries_the_proxy_caveat():
    spec = [(RENEWED, 88 + i, f"r{i}") for i in range(8)]
    spec += [(SCHEDULED, 25 + i, f"s{i}") for i in range(8)]
    report = correlation_report(_rows(spec))
    assert any("proxy for condition" in c for c in report.caveats)
    assert any("INV_PRIORITY" in c for c in report.caveats)


def _perfect_rho(n: int) -> float:
    """Highest rho a balanced binary label can reach with n blocks per class.

    Half the ranks are tied by construction, so perfect separation tops out at
    sqrt(3)*n / sqrt(4n^2 - 1) -> ~0.866, not 1.0.
    """
    return math.sqrt(3) * n / math.sqrt(4 * n * n - 1)


def test_spearman_is_positive_when_renewed_blocks_score_higher():
    rho, p = spearman(np.array([90.0, 88.0, 85.0]), np.array([30.0, 25.0, 20.0]))
    assert rho == pytest.approx(_perfect_rho(3))
    assert p < 0.05


def test_spearman_is_negative_when_the_ordering_is_inverted():
    rho, _ = spearman(np.array([20.0, 25.0, 30.0]), np.array([85.0, 88.0, 90.0]))
    assert rho == pytest.approx(-_perfect_rho(3))


def test_spearman_cannot_reach_one_against_a_binary_label():
    # Guards the reading, not the maths: a perfect ranking scores ~0.87 here, so
    # anyone grading rho on the usual 0-1 scale would call a flawless result
    # mediocre. AUC is primary partly because it has no such ceiling.
    pos, neg = np.arange(80.0, 90.0), np.arange(10.0, 20.0)
    rho, _ = spearman(pos, neg)
    assert auc(pos, neg) == pytest.approx(1.0)
    assert rho == pytest.approx(_perfect_rho(10))
    assert 0.86 < rho < 0.88


def test_spearman_is_zero_when_the_classes_are_interleaved():
    # Identical distributions carry no rank information either way.
    rho, _ = spearman(np.array([40.0, 60.0]), np.array([40.0, 60.0]))
    assert rho == pytest.approx(0.0)


def test_spearman_never_disagrees_with_auc_on_a_binary_label():
    # The two are monotonically equivalent here, which is exactly why rho is
    # reported as context rather than as independent confirmation. A sign
    # disagreement would mean one of them is wired up wrong.
    for pos, neg in (
        (np.array([90.0, 80.0, 70.0]), np.array([10.0, 20.0, 30.0])),
        (np.array([10.0, 20.0, 30.0]), np.array([90.0, 80.0, 70.0])),
        (np.array([55.0, 45.0, 65.0]), np.array([50.0, 60.0, 40.0])),
    ):
        rho, _ = spearman(pos, neg)
        assert np.sign(rho) == np.sign(auc(pos, neg) - 0.5)


def test_compare_reports_spearman_alongside_auc():
    pos = np.arange(80.0, 80.0 + MIN_PER_CLASS + 1)
    neg = np.arange(20.0, 20.0 + MIN_PER_CLASS + 1)
    result = compare(pos, neg, "a")
    assert result.spearman_rho == pytest.approx(_perfect_rho(MIN_PER_CLASS + 1))
    assert result.spearman_p is not None


def test_thin_samples_report_no_spearman_either():
    result = compare(np.arange(3.0), np.arange(3.0), "tiny")
    assert result.spearman_rho is None
    assert result.spearman_p is None


def test_n_pairs_counts_cross_class_comparisons_not_observations():
    # 4 renewed and 3 scheduled blocks give 12 "does this one outscore that
    # one?" questions -- that, not 7, is what the AUC averages over.
    result = compare(np.arange(4.0), np.arange(3.0), "a")
    assert result.n_pairs == 12


def test_a_scan_with_no_matched_blocks_reports_zero_pairs():
    report = correlation_report(_rows([(CONTROL, 70, None), (CONTROL, 80, None)]))
    assert report.primary.n_pairs == 0
    assert "INCONCLUSIVE" in report.verdict


def test_report_carries_the_spearman_caveat():
    spec = [(RENEWED, 88 + i, f"r{i}") for i in range(8)]
    spec += [(SCHEDULED, 25 + i, f"s{i}") for i in range(8)]
    report = correlation_report(_rows(spec))
    assert any("monotonically equivalent" in c for c in report.caveats)


def test_protocol_segment_length_is_pinned():
    # Pre-registered 2026-08-23, before any ground-truth pair existed. Changing
    # this after seeing real data would let the segment length be fitted to the
    # answer. Under the legacy scorer that was worth 52 points across 25-300 m
    # on the demo scan; the density default removes the spread, but the pin
    # stays -- pre-registration is not something you unwind once the hazard it
    # guarded against looks smaller.
    assert PROTOCOL_SEGMENT_LEN_M == 100.0


# --- negative control ----------------------------------------------------
#
# An AUC on its own is a claim. The question a reviewer asks first is "what
# would this look like if there were no signal?", and until the harness can
# answer that with a number from the same data, it cannot answer it at all.


def test_shuffling_the_labels_centres_the_null_on_one_half():
    """Whatever the observed effect, reshuffled labels must average to chance."""
    result = permutation_auc(np.arange(20, 40.0), np.arange(0, 20.0), rounds=2000)
    assert result.null_mean == pytest.approx(0.5, abs=0.03)


def test_a_perfectly_separated_sample_sits_outside_its_own_null():
    result = permutation_auc(np.arange(20, 40.0), np.arange(0, 20.0), rounds=2000)
    assert result.observed_auc == pytest.approx(1.0)
    assert result.p_value < 0.01


def test_a_sample_with_no_signal_sits_inside_its_own_null():
    """Interleaved values carry no ranking information; p must not be small."""
    values = np.arange(40.0)
    result = permutation_auc(values[0::2], values[1::2], rounds=2000)
    assert result.p_value > 0.05


def test_the_permutation_is_reproducible_from_its_seed():
    a = permutation_auc(np.arange(20, 40.0), np.arange(0, 20.0), rounds=500)
    b = permutation_auc(np.arange(20, 40.0), np.arange(0, 20.0), rounds=500)
    assert a.null_mean == b.null_mean
    assert a.p_value == b.p_value


def test_a_different_seed_gives_a_different_draw():
    a = permutation_auc(np.arange(20, 40.0), np.arange(0, 20.0), rounds=500, seed=1)
    b = permutation_auc(np.arange(20, 40.0), np.arange(0, 20.0), rounds=500, seed=2)
    assert a.null_mean != b.null_mean


def test_the_null_keeps_the_original_class_sizes():
    """Shuffling labels, not resampling values -- n per class must not move."""
    result = permutation_auc(np.arange(20, 35.0), np.arange(0, 20.0), rounds=200)
    assert (result.n_pos, result.n_neg) == (15, 20)


def test_permutation_rounds_have_a_documented_default():
    assert PERMUTATION_ROUNDS >= 1000


# --- verdict must distinguish "no signal" from "backwards" ----------------
#
# Found 2026-08-23 by running the harness against planted null ground truth on
# the real _404a geometry: AUC 0.497 -- a coin flip -- was reported as
# "FAIL ... PaveScan is not tracking condition on this route". The positive
# control was decided by `median_pos > median_neg`, and on a null result the
# medians tie (66.0 vs 66.0), so a strict `>` reads a tie as an inversion.
#
# "We measured nothing" and "we measured the opposite" are different findings.
# Reporting the first as the second is an overclaim, and it is the direction of
# overclaim that would be least likely to be questioned.


def test_a_coin_flip_is_reported_as_no_agreement_not_as_a_failed_control():
    values = [float(v) for v in range(1, 13)]
    rows = _rows(
        [(RENEWED, v, f"p{i}") for i, v in enumerate(values)]
        + [(SCHEDULED, v, f"q{i}") for i, v in enumerate(values)]
    )
    report = correlation_report(rows, level="segment")
    assert report.primary.auc == pytest.approx(0.5)
    assert "NO AGREEMENT" in report.verdict
    assert "FAIL" not in report.verdict


def test_tied_medians_do_not_hide_a_real_ranking():
    """Equal medians, but RENEWED still outranks SCHEDULED nearly everywhere.

    The old median test called this a failed control. AUC sees it.
    """
    rows = _rows(
        [(RENEWED, v, f"p{i}") for i, v in enumerate([5.0, 5, 5, 5, 6, 7])]
        + [(SCHEDULED, v, f"q{i}") for i, v in enumerate([3.0, 4, 5, 5, 5, 5])]
    )
    report = correlation_report(rows, level="segment")
    assert report.primary.median_pos == report.primary.median_neg == 5.0
    assert report.primary.auc > 0.5
    assert report.positive_control_passed is True


def test_a_decisively_backwards_result_still_fails():
    rows = _rows(
        [(RENEWED, float(v), f"p{v}") for v in range(1, 8)]
        + [(SCHEDULED, float(v), f"q{v}") for v in range(20, 27)]
    )
    report = correlation_report(rows, level="segment")
    assert report.primary.auc == pytest.approx(0.0)
    assert report.positive_control_passed is False
    assert "FAIL" in report.verdict


def test_the_positive_control_follows_the_auc_not_a_median_comparison():
    """A long tail can drag a median the opposite way from the ranking."""
    rows = _rows(
        [(RENEWED, v, f"p{i}") for i, v in enumerate([10.0, 11, 12, 13, 14, 100])]
        + [(SCHEDULED, v, f"q{i}") for i, v in enumerate([1.0, 2, 3, 4, 5, 6])]
    )
    report = correlation_report(rows, level="segment")
    assert report.primary.auc == pytest.approx(1.0)
    assert report.positive_control_passed is True
