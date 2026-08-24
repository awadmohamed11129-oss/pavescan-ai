"""Synthetic ground truth: does the harness recover an effect we planted?

The correlation test has never produced a verdict from real footage -- every
green path through the scorer is a unit fixture or the null case. That leaves
the plumbing between real GPS, real segments, real labels and the AUC unproven,
and the first chance to find out would be the day after the drive.

These tests plant a KNOWN answer and check the pipeline returns it. They say
nothing about any road: `agree` mode derives the labels from the very PCI it is
then scored against, which is circular by construction and deliberately so. The
thing under test is the wiring.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.reporting.segments import build_chainage, segment_pci
from src.validation.ground_truth import GroundTruthClass
from src.validation.matching import label_segments
from src.validation.stats import auc, correlation_report
from src.validation.synthetic import (
    MODE_TARGET_AUC,
    plant_labels,
    synthetic_projects,
)

RENEWED = GroundTruthClass.RENEWED.value
SCHEDULED = GroundTruthClass.SCHEDULED.value

BASE_LAT = 43.7600
BASE_LON = -79.2600
# 0.0002 deg of longitude is ~16 m at this latitude, so a 100 m segment holds
# ~6 frames -- enough for the coverage fraction to mean something.
STEP_DEG = 0.0002


def _segments(pcis: list[int]) -> list[dict]:
    """Hand-built segment dicts: the planting only reads `pci` and `index`."""
    return [
        {
            "index": i,
            "start_m": i * 100.0,
            "end_m": (i + 1) * 100.0,
            "length_m": 100.0,
            "pci": pci,
            "n_defects": 0,
        }
        for i, pci in enumerate(pcis)
    ]


def _auc_of(segments: list[dict], labels: list[str]) -> float:
    pos = np.array(
        [s["pci"] for s, lab in zip(segments, labels, strict=True) if lab == RENEWED],
        dtype=float,
    )
    neg = np.array(
        [s["pci"] for s, lab in zip(segments, labels, strict=True) if lab == SCHEDULED],
        dtype=float,
    )
    return auc(pos, neg)


def _route(n_frames: int) -> dict[str, tuple[float, float]]:
    return {
        f"f{i:04d}.jpg": (BASE_LAT, BASE_LON + i * STEP_DEG) for i in range(n_frames)
    }


def _ramped_defects(chainage: dict[str, float]) -> list[dict]:
    """Segment s gets exactly s high-severity cracks, so every segment scores a
    DIFFERENT PCI and none of them tie.

    Ties matter here: AUC credits a tied pair 0.5, so a block of segments
    sharing a score would pull the recovered value away from the planted one for
    a reason that has nothing to do with the wiring under test. The legacy
    scorer saturates to 0 past roughly a dozen defects, so the ramp is kept
    inside the range where counts 0..n map to distinct scores
    (100, 92, 85, 78, 72, 66, 62, 57, 54, 51, 49, 47, 46).
    """
    by_segment: dict[int, list[str]] = {}
    for file, metres in chainage.items():
        by_segment.setdefault(int(metres // 100.0), []).append(file)
    defects = []
    for segment, files in by_segment.items():
        middle = files[len(files) // 2]
        for _ in range(segment):
            defects.append(
                {"best_frame": middle, "class_name": "crack", "severity": "high"}
            )
    return defects


# --- planting ------------------------------------------------------------


def test_a_perfect_planting_puts_every_renewed_above_every_scheduled():
    segments = _segments([90, 80, 70, 60, 50, 40])
    labels, planted = plant_labels(segments, 1.0)
    assert planted == pytest.approx(1.0)
    assert _auc_of(segments, labels) == pytest.approx(1.0)


def test_an_inverted_planting_puts_every_renewed_below_every_scheduled():
    segments = _segments([90, 80, 70, 60, 50, 40])
    labels, planted = plant_labels(segments, 0.0)
    assert planted == pytest.approx(0.0)
    assert _auc_of(segments, labels) == pytest.approx(0.0)


@pytest.mark.parametrize("target", [0.9, 0.7, 0.5, 0.25])
def test_a_planted_auc_lands_on_the_nearest_point_of_the_pair_grid(target):
    """AUC is a count of concordant pairs over n_pos*n_neg, so only multiples
    of 1/(n_pos*n_neg) are reachable. Planting must hit the nearest one exactly
    -- that is what makes the recovery gate deterministic rather than sampled."""
    segments = _segments(list(range(99, 99 - 20, -1)))
    labels, planted = plant_labels(segments, target)
    grid = 1.0 / (10 * 10)
    assert abs(planted - target) <= grid
    assert _auc_of(segments, labels) == pytest.approx(planted)


def test_planting_is_deterministic_for_the_same_segments():
    segments = _segments(list(range(99, 79, -1)))
    first, _ = plant_labels(segments, 0.7)
    second, _ = plant_labels(segments, 0.7)
    assert first == second


def test_a_target_outside_zero_to_one_is_refused():
    with pytest.raises(ValueError, match="between 0 and 1"):
        plant_labels(_segments([90, 80, 70, 60]), 1.4)


def test_too_few_segments_to_form_both_classes_is_refused():
    with pytest.raises(ValueError, match="at least"):
        plant_labels(_segments([90]), 1.0)


# --- projects ------------------------------------------------------------


def test_projects_carry_exactly_the_columns_the_matcher_consumes():
    coords = _route(60)
    chainage = build_chainage(coords)
    segments = segment_pci(_ramped_defects(chainage), coords)
    projects, _ = synthetic_projects(segments, chainage, coords)
    for column in ("geometry", "gt_class", "project_id", "street"):
        assert column in projects.columns


def test_each_synthetic_project_is_recovered_by_the_real_matcher():
    """The planted class must survive label_segments, not just be written down."""
    coords = _route(60)
    chainage = build_chainage(coords)
    segments = segment_pci(_ramped_defects(chainage), coords)
    projects, _ = synthetic_projects(segments, chainage, coords)

    labelled = label_segments(segments, chainage, coords, projects)
    planted = dict(zip(projects.segment_index, projects.gt_class, strict=True))
    recovered = dict(zip(labelled["index"], labelled.gt_class, strict=True))
    for index, klass in planted.items():
        assert recovered[index] == klass, f"segment {index} lost its planted class"


@pytest.mark.parametrize("target", [0.9, 0.7, 0.5])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_planted_auc_survives_the_whole_pipeline(target, seed):
    """G2b: plant a known AUC, read it back off the end of the real pipeline."""
    coords = _route(85)
    chainage = build_chainage(coords)
    segments = segment_pci(_ramped_defects(chainage), coords)
    projects, planted = synthetic_projects(
        segments, chainage, coords, target_auc=target, seed=seed
    )
    labelled = label_segments(segments, chainage, coords, projects)
    report = correlation_report(labelled, level="project")
    assert report.primary.auc == pytest.approx(planted, abs=0.05)


def test_the_seed_moves_nuisance_fields_but_never_the_planted_auc():
    coords = _route(85)
    chainage = build_chainage(coords)
    segments = segment_pci(_ramped_defects(chainage), coords)

    aucs, streets = [], []
    for seed in (1, 2, 3):
        projects, _ = synthetic_projects(
            segments, chainage, coords, target_auc=0.7, seed=seed
        )
        labelled = label_segments(segments, chainage, coords, projects)
        aucs.append(correlation_report(labelled, level="project").primary.auc)
        streets.append(list(projects.street))

    assert aucs[0] == pytest.approx(aucs[1]) == pytest.approx(aucs[2])
    assert streets[0] != streets[1], "seed should move the nuisance fields"


def test_the_three_modes_target_the_documented_aucs():
    assert MODE_TARGET_AUC == {"agree": 1.0, "null": 0.5, "invert": 0.0}


def test_an_unknown_mode_is_refused():
    coords = _route(60)
    with pytest.raises(ValueError, match="unknown mode"):
        synthetic_projects(
            segment_pci([], coords), build_chainage(coords), coords, mode="nope"
        )
