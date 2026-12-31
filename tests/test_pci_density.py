"""Tests for src/reporting/pci.py — the extracted, dependency-free scorer."""

import itertools
import re
import subprocess
import sys
from pathlib import Path

import pytest

from src.reporting.pci import (
    ASTM_SAMPLE_UNIT_BAND_M2,
    DEFAULT_PCI_METHOD,
    PCI_RATINGS,
    compute_pci_score,
    corrected_deduct_value,
    deduct_value,
    exclude_manhole_suspects,
    nominal_extent,
    rating_for,
    sample_unit_pci,
)
from src.reporting.segments import (
    build_sample_units,
    network_pci,
    score_sample_units,
    segment_pci,
    undersized_spans,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
HEAVY = ("matplotlib", "matplotlib.pyplot", "xhtml2pdf", "xhtml2pdf.pisa", "reportlab")


def _in_subprocess(code: str) -> str:
    """Run code in a clean interpreter — this process has already imported
    the heavy modules via other tests, so import hygiene can only be checked
    from a fresh one."""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_importing_pci_does_not_pull_the_report_renderer():
    # The whole point of the split: a caller wanting only a PCI number must
    # not pay for matplotlib + xhtml2pdf (~0.68 s, ~56 MB RSS before this).
    loaded = _in_subprocess(
        "import sys, src.reporting.pci\n"
        f"print(','.join(n for n in {HEAVY!r} if n in sys.modules))"
    )
    assert loaded == "", f"pci.py dragged in heavy modules: {loaded}"


def test_importing_segments_does_not_pull_the_report_renderer():
    # segments.py used to import from generator.py, which is how the cost
    # reached every per-segment PCI caller.
    loaded = _in_subprocess(
        "import sys, src.reporting.segments\n"
        f"print(','.join(n for n in {HEAVY!r} if n in sys.modules))"
    )
    assert loaded == "", f"segments.py dragged in heavy modules: {loaded}"


def test_package_import_stays_light_but_renderer_names_still_resolve():
    # src/reporting/__init__.py runs before any submodule, so an eager import
    # of generator there would defeat the split. PEP 562 keeps it lazy while
    # `from src.reporting import generate_report_html` keeps working.
    out = _in_subprocess(
        "import sys, src.reporting as r\n"
        f"before = [n for n in {HEAVY!r} if n in sys.modules]\n"
        "fn = r.generate_report_html\n"
        f"after = [n for n in {HEAVY!r} if n in sys.modules]\n"
        "print(f'{bool(before)}|{callable(fn)}|{bool(after)}')"
    )
    assert out == "False|True|True"


def test_generator_still_re_exports_the_moved_names():
    # app/pages/4_Report.py and two existing test files import these from
    # generator; the extraction must not force them to change.
    from src.reporting import generator

    for name in (
        "PCI_RATINGS",
        "PCI_DEDUCT_VALUES",
        "DEFAULT_DEDUCTS",
        "_CLASS_TO_CATEGORY",
        "compute_pci_score",
        "exclude_manhole_suspects",
    ):
        assert hasattr(generator, name), f"generator lost {name}"


def test_rating_for_matches_the_bands():
    assert rating_for(100) == ("Good", "#00C853")
    assert rating_for(85) == ("Good", "#00C853")
    assert rating_for(84) == ("Satisfactory", "#66BB6A")
    assert rating_for(55) == ("Fair", "#FFD600")
    assert rating_for(0) == ("Very Poor", "#FF1744")
    # every band label is reachable
    assert {rating_for(t)[0] for t, _, _ in PCI_RATINGS} == {
        label for _, label, _ in PCI_RATINGS
    }


def test_legacy_scorer_is_unchanged_on_the_bundled_demo_scan():
    # Golden value on real data (361 defects). If the legacy default ever
    # moves, this fails — which is the safety net for shipping the density
    # scorer default-OFF.
    import json

    results = json.loads(
        (REPO_ROOT / "data" / "demo" / "demo_scan" / "results.json").read_text(
            encoding="utf-8"
        )
    )
    defects = results["defects"]
    assert len(defects) == 361
    assert compute_pci_score(defects) == (0, "Very Poor", "#FF1744")


def test_empty_detections_score_100_good():
    assert compute_pci_score([]) == (100, "Good", "#00C853")


def test_exclude_manhole_suspects_drops_only_flagged():
    dets = [
        {"class_name": "Pothole", "severity": "high"},
        {"class_name": "Pothole", "severity": "high", "manhole_suspect": True},
        {"class_name": "Pothole", "severity": "high", "manhole_suspect": False},
    ]
    assert len(exclude_manhole_suspects(dets)) == 2


# ---------------------------------------------------------------------------
# Density scoring: the TM 5-623 chain, and the scale-dependence it exists to fix
# ---------------------------------------------------------------------------

SCAN_RESULTS = (
    Path(r"C:\Garage\civil-drone\pavescan-ai")
    / "data"
    / "scans"
    / "scan_20260815-072223_404a"
    / "results.json"
)
DEMO_RESULTS = REPO_ROOT / "data" / "demo" / "demo_scan" / "results.json"


def _load_scan(path):
    import json

    if not path.exists():
        pytest.skip(f"{path} not available (scan data is git-ignored)")
    data = json.loads(path.read_text(encoding="utf-8"))
    coords = {
        f["file"]: (f["lat"], f["lon"])
        for f in data["frames"]
        if f.get("lat") is not None and f.get("lon") is not None
    }
    return exclude_manhole_suspects(data["defects"]), coords


def _straight_route(n_frames, spacing_deg=0.000045):
    """A due-north route; ~5 m between consecutive frames."""
    return {f"f{i:05d}.jpg": (43.8 + i * spacing_deg, -79.2) for i in range(n_frames)}


def _defect(frame, class_name="Longitudinal_Crack", severity="low"):
    return {"class_name": class_name, "severity": severity, "best_frame": frame}


# --- the published readings the whole chain is anchored to ------------------


def test_deduct_matches_the_manual_worked_examples():
    # TM 5-623 section C-3 works two readings off figure C-1 in full: 6 sq ft
    # of low alligator cracking in a 2500 sq ft sample unit is 0.24 % density
    # and reads a deduct of 4; 16 sq ft medium is 0.64 % and reads 17.
    assert deduct_value("alligator", "low", 0.24) == pytest.approx(4.0, abs=1.5)
    assert deduct_value("alligator", "medium", 0.64) == pytest.approx(17.0, abs=1.5)


def test_cdv_matches_the_manual_worked_example():
    # Same section, steps 4 and 5: a total deduct of 45 at q=2 corrects to 33,
    # giving PCI 67. This is the end-to-end check on the correction curve.
    cdv, q = corrected_deduct_value([30.0, 15.0])
    assert q == 2
    assert cdv == pytest.approx(33.0, abs=2.5)
    assert 100 - cdv == pytest.approx(67.0, abs=2.5)


def test_q_counts_deducts_above_five_not_above_two():
    # TM 5-623 defines q against 5 points. The modern ASTM D6433 refinement
    # uses 2 and an iterative reduction, but it goes with the modern figures;
    # these curves are the older ones and mixing the two would be wrong.
    _, q = corrected_deduct_value([40.0, 6.0, 4.0, 3.0])
    assert q == 2


def test_a_single_deduct_is_not_corrected():
    cdv, q = corrected_deduct_value([37.0, 2.0])
    assert q == 1
    assert cdv == pytest.approx(39.0)  # the total, uncorrected


def test_correction_never_increases_the_total():
    for deducts in ([10.0, 10.0], [50.0, 40.0, 30.0], [80.0, 70.0, 60.0, 50.0]):
        cdv, _ = corrected_deduct_value(deducts)
        assert cdv <= sum(deducts) + 1e-9
        assert cdv <= 100.0


# --- unit handling: the bug that cost a factor of ten -----------------------


def test_pothole_density_is_a_count_per_square_foot():
    # The curves are drawn in imperial: the sample unit is 2500 sq ft. A count
    # over square METRES is 10.76x a count over square feet, and reading the
    # curve at the metric number scored one medium pothole in a 224 m2 unit at
    # PCI 32 instead of about 81.
    unit = sample_unit_pci([{"class_name": "Pothole", "severity": "medium"}], 224.0)
    density = unit["densities"][("pothole", "medium")]
    assert density == pytest.approx(1.0 / (224.0 * 10.7639) * 100.0, rel=1e-6)
    assert unit["pci"] > 70


def test_alligator_density_is_unit_free():
    # Area over area is the same number in either system, which is why the
    # manual's own 6-in-2500 example reproduces through the metric path.
    unit = sample_unit_pci(
        [{"class_name": "Alligator_Crack", "severity": "low"}], 232.26
    )
    quantity_m2 = nominal_extent("Alligator_Crack")
    assert unit["densities"][("alligator", "low")] == pytest.approx(
        quantity_m2 / 232.26 * 100.0, rel=1e-6
    )


def test_linear_cracking_density_is_feet_per_square_foot():
    unit = sample_unit_pci(
        [{"class_name": "Longitudinal_Crack", "severity": "low"}], 224.0
    )
    metres = nominal_extent("Longitudinal_Crack")
    expected = metres * 3.280839895 / (224.0 * 10.7639) * 100.0
    assert unit["densities"][("lt_cracking", "low")] == pytest.approx(
        expected, rel=1e-6
    )


# --- the standard's own structure -------------------------------------------


def test_longitudinal_and_transverse_pool_into_one_distress():
    # They are ONE distress type in the standard, covered by a single figure.
    # Scoring them separately would inflate both the deduct count and q.
    unit = sample_unit_pci(
        [{"class_name": "Longitudinal_Crack", "severity": "low"}] * 3
        + [{"class_name": "Transverse_Crack", "severity": "low"}] * 2,
        224.0,
    )
    assert list(unit["densities"]) == [("lt_cracking", "low")]
    quantity = 3 * nominal_extent("Longitudinal_Crack") + 2 * nominal_extent(
        "Transverse_Crack"
    )
    assert quantity == pytest.approx(3 * 5.0 + 2 * 1.75)


def test_pothole_extent_is_exactly_a_count():
    # The one quantity that involves no assumption at all: a count is the unit
    # the standard itself uses for potholes.
    for spacing in (2.0, 5.0, 20.0):
        for width in (3.0, 4.0):
            assert (
                nominal_extent("Pothole", frame_spacing_m=spacing, lane_width_m=width)
                == 1.0
            )


def test_crack_extents_scale_with_the_frame_spacing():
    # A faster drive samples fewer frames and yields fewer detections. Scaling
    # the per-detection extent with the spacing stops that quietly improving
    # the score.
    assert nominal_extent("Longitudinal_Crack", frame_spacing_m=10.0) == 10.0
    assert nominal_extent("Alligator_Crack", frame_spacing_m=10.0) == pytest.approx(6.0)


def test_deduct_curves_are_ordered_and_monotone():
    for distress in ("alligator", "lt_cracking", "pothole"):
        previous = {}
        for density in (0.02, 0.05, 0.2, 0.5, 1.0, 3.0, 8.0):
            values = {
                sev: deduct_value(distress, sev, density)
                for sev in ("low", "medium", "high")
            }
            assert values["high"] >= values["medium"] >= values["low"] - 1e-9, (
                f"{distress} at {density}%: severities out of order {values}"
            )
            for sev, value in values.items():
                if sev in previous:
                    assert value >= previous[sev] - 1e-9, (
                        f"{distress} {sev} fell as density rose"
                    )
                assert 0.0 <= value <= 100.0
            previous = values


def test_deduct_vanishes_as_distress_does():
    for distress in ("alligator", "lt_cracking", "pothole"):
        assert deduct_value(distress, "high", 0.0) == 0.0
        assert deduct_value(distress, "high", 1e-9) < 1.0


# --- the property the whole rewrite exists to establish ---------------------


def test_sample_unit_grid_does_not_depend_on_the_segment_length():
    for route in (500.0, 1234.5, 3571.4):
        reference = build_sample_units(route)
        for _ in range(3):
            assert build_sample_units(route) == reference


def test_sample_unit_area_stays_inside_the_astm_band():
    low, high = ASTM_SAMPLE_UNIT_BAND_M2
    for route in (50.0, 137.0, 500.0, 3571.4, 20000.0):
        for unit in build_sample_units(route):
            assert low <= unit["area_m2"] <= high, (
                f"route {route} m gave a {unit['area_m2']:.0f} m2 unit"
            )


# ---------------------------------------------------------------------------
# Undersized sample units: a driven stretch too short to be one
# ---------------------------------------------------------------------------
#
# `build_sample_units` tiles ONE run, and a run shorter than about 40 m tiles
# as a single unit whose area falls under the 139 m2 floor ASTM sets for an
# asphalt sample unit. Its density is then taken over an area the deduct curves
# were never drawn for -- one pothole in a 30 m fragment reads as a far higher
# density than the same pothole in a standard unit -- and that score used to be
# averaged straight into the network PCI. The demo drive never hits it; a scan
# with a short offcut clip does.


def _route_with_a_short_tail(long_frames=401, tail_frames=7, spacing_deg=0.000045):
    """A ~2 km run, a recording break, then a ~30 m offcut."""
    coords = {
        f"a{i:05d}.jpg": (43.8 + i * spacing_deg, -79.2) for i in range(long_frames)
    }
    coords.update(
        {f"b{i:05d}.jpg": (43.9 + i * spacing_deg, -79.3) for i in range(tail_frames)}
    )
    return coords


def test_a_run_too_short_for_a_sample_unit_is_flagged_undersized():
    low, _ = ASTM_SAMPLE_UNIT_BAND_M2
    units = build_sample_units(30.0)

    assert len(units) == 1
    assert units[0]["undersized"] is True
    assert units[0]["area_m2"] < low


def test_a_normal_route_flags_nothing_undersized():
    for route in (50.0, 137.0, 500.0, 3571.4):
        assert not any(u["undersized"] for u in build_sample_units(route)), route


def test_only_the_short_run_is_flagged_on_a_two_run_route():
    coords = _route_with_a_short_tail()
    units = score_sample_units([], coords)
    flagged = [u for u in units if u["undersized"]]

    assert len(flagged) == 1, [u["length_m"] for u in flagged]
    assert flagged[0]["length_m"] == pytest.approx(30.0, abs=1.0)


def test_an_undersized_unit_is_excluded_from_the_network_pci():
    """The point of the rule: a 30 m fragment cannot move 2 km of network."""
    coords = _route_with_a_short_tail()
    on_the_long_run = [_defect(f"a{i:05d}.jpg") for i in range(0, 400, 7)]
    # Six potholes crammed into 30 m -- the worst thing a fragment can be.
    in_the_offcut = [
        _defect(f"b{i:05d}.jpg", class_name="Pothole", severity="high")
        for i in range(6)
    ]

    without = segment_pci(on_the_long_run, coords)
    with_offcut = segment_pci(on_the_long_run + in_the_offcut, coords)

    assert network_pci(with_offcut) == network_pci(without)
    # And the fragment is not quietly scored as road either way.
    assert max(s["end_m"] for s in with_offcut) == pytest.approx(2000.0, abs=2.0)


def test_the_unscored_stretch_is_reported_rather_than_dropped():
    """Excluded is only honest if the report can say what was excluded."""
    coords = _route_with_a_short_tail()
    defects = [_defect("b00003.jpg", class_name="Pothole", severity="high")]

    spans = undersized_spans(defects, coords)

    assert len(spans) == 1
    assert spans[0]["length_m"] == pytest.approx(30.0, abs=1.0)
    assert spans[0]["area_m2"] < ASTM_SAMPLE_UNIT_BAND_M2[0]
    assert spans[0]["n_defects"] == 1
    assert undersized_spans([], _straight_route(401)) == []


def test_the_demo_scan_has_no_undersized_units():
    """Pins the canonical figures against this rule: nothing moved.

    Shortest driven run on the bundled drive is 285.7 m, seven times the floor.
    """
    defects, coords = _load_scan(DEMO_RESULTS)

    assert undersized_spans(defects, coords) == []

    segments = segment_pci(defects, coords)
    units = score_sample_units(defects, coords)
    assert (len(segments), len(units)) == (38, 55)
    assert network_pci(segments)[0] == 83
    assert sum(s["length_m"] for s in segments) == pytest.approx(3571.4, abs=0.1)


def test_density_score_is_flat_across_segment_lengths_on_a_synthetic_route():
    coords = _straight_route(401)  # ~2 km
    defects = [_defect(f"f{i:05d}.jpg") for i in range(0, 400, 7)]
    scores = [
        network_pci(segment_pci(defects, coords, length, method="density"))[0]
        for length in (25.0, 50.0, 100.0, 150.0, 200.0, 300.0)
    ]
    assert max(scores) - min(scores) == 0, scores


def test_density_score_is_flat_on_the_real_scan():
    # The gate. Legacy runs 89 down to 37 across this sweep on identical data.
    defects, coords = _load_scan(SCAN_RESULTS)
    scores = [
        network_pci(segment_pci(defects, coords, length, method="density"))[0]
        for length in (25.0, 50.0, 100.0, 150.0, 200.0, 300.0)
    ]
    assert max(scores) - min(scores) <= 5, scores


def test_flatness_does_not_depend_on_the_assumed_extents():
    # Invariance is a property of the aggregation, not of the constants. If
    # this ever fails while the test above passes, the grid has been coupled
    # to the segment length somewhere.
    defects, coords = _load_scan(SCAN_RESULTS)
    for scale in (0.5, 2.0):
        scores = [
            network_pci(
                segment_pci(
                    defects, coords, length, method="density", extent_scale=scale
                )
            )[0]
            for length in (25.0, 300.0)
        ]
        assert max(scores) - min(scores) <= 5, (scale, scores)


def test_legacy_still_shows_the_defect():
    # Regression sentinel. If someone "fixes" the legacy scorer in place, the
    # golden values above move and the before/after story stops being true.
    # Asks for legacy explicitly: this guards the legacy scorer, so it must not
    # depend on legacy happening to be the default. It used to, and the default
    # flip failed it for a reason that had nothing to do with what it guards.
    defects, coords = _load_scan(SCAN_RESULTS)
    scores = [
        network_pci(segment_pci(defects, coords, length, method="legacy"))[0]
        for length in (25.0, 300.0)
    ]
    assert max(scores) - min(scores) > 40, scores


def test_density_is_the_default_and_legacy_is_still_reachable():
    assert DEFAULT_PCI_METHOD == "density"
    defects, coords = _load_scan(DEMO_RESULTS)

    default_rows = segment_pci(defects, coords, 100.0)
    assert all(row["method"] == "density" for row in default_rows)
    assert network_pci(default_rows)[0] == 83  # what the app shows now

    legacy_rows = segment_pci(defects, coords, 100.0, method="legacy")
    assert all("method" not in row for row in legacy_rows)
    # 68 until segments started breaking at clip boundaries, 69 after, 64 on the
    # 2026-12-31 rescan. The
    # density row above did not move by a point, and that asymmetry is this
    # file's whole thesis: legacy scores each bucket on its own, so ANY change
    # to where the cuts fall changes its answer, while density reads a fixed
    # sample-unit grid and cannot. Neither number is quotable -- legacy is the
    # dead scorer, kept only as the demonstration.
    assert network_pci(legacy_rows)[0] == 64


def test_the_segment_length_control_no_longer_moves_the_headline():
    # The whole point of the flip. Same defects, the reporting knob swept over
    # its full useful range, one number out.
    defects, coords = _load_scan(DEMO_RESULTS)
    scores = [
        network_pci(segment_pci(defects, coords, length))[0]
        for length in (25.0, 50.0, 100.0, 150.0, 200.0, 300.0)
    ]
    assert max(scores) - min(scores) == 0, scores


def test_a_one_frame_route_scores_under_both_methods():
    # Legacy emits one segment for a zero-length route. Density used to return
    # nothing, which 4_Report.py reads as "no GPS fix at all" and answers with
    # the network-wide legacy score -- a silent method switch on a real input.
    coords = {"f000.jpg": (43.0, -79.0)}
    defects = [
        {
            "class_name": "Pothole",
            "confidence": 0.8,
            "bbox": [0.0, 0.0, 10.0, 10.0],
            "severity": "high",
            "best_frame": "f000.jpg",
            "lat": 43.0,
            "lon": -79.0,
        }
    ]
    for method in ("legacy", "density"):
        rows = segment_pci(defects, coords, 100.0, method=method)
        assert len(rows) == 1, (method, rows)
        assert rows[0]["n_defects"] == 1, (method, rows)


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError):
        segment_pci([], _straight_route(5), 100.0, method="whatever")


# --- degenerate inputs ------------------------------------------------------


def test_zero_area_sample_unit_does_not_divide_by_zero():
    assert (
        sample_unit_pci([{"class_name": "Pothole", "severity": "high"}], 0.0)["pci"]
        == 100.0
    )


def test_route_with_no_fixes_returns_nothing_rather_than_a_perfect_score():
    assert segment_pci([], {}, 100.0, method="density") == []


def test_empty_sample_unit_scores_100():
    assert sample_unit_pci([], 224.0)["pci"] == 100.0


def test_unmapped_class_is_ignored_not_guessed():
    # No published curve for it, so it contributes no deduct rather than a
    # made-up one.
    unit = sample_unit_pci([{"class_name": "Rutting", "severity": "high"}], 224.0)
    assert unit["densities"] == {}
    assert unit["pci"] == 100.0


# --- the PDF legend has to describe the scale the rating came from ----------


def _render(defects, coords, method):
    from src.reporting.generator import generate_report_html

    segs = segment_pci(defects, coords, 100.0, method=method)
    score, rating, color = network_pci(segs)
    frames = [{"filename": f, "result": {"detections": []}} for f in list(coords)[:2]]
    html = generate_report_html(
        frames,
        None,
        {"project_name": "T", "inspector_name": "I", "notes": ""},
        detections_override=defects,
        pci_override=(score, rating, color),
        segments=segs,
    )
    bands = re.findall(r">([A-Za-z ]+) \((\d+)-(\d+)\)</td>", html)
    return rating, bands


def test_report_legend_matches_the_scale_the_rating_came_from():
    # The legend was five hard-coded bands. Density rates on the seven-band
    # D6433 table, so a report could print "Serious" or "Failed" above a legend
    # containing neither, and "Very Poor (0-39)" was wrong under D6433 (25-39).
    defects, coords = _load_scan(DEMO_RESULTS)

    for method, expected_bands in (("density", 7), ("legacy", 5)):
        rating, bands = _render(defects, coords, method)
        assert len(bands) == expected_bands, (method, bands)
        assert rating in [b[0] for b in bands], (method, rating, bands)
        # bands must tile 0-100 with no gap and no overlap
        assert bands[0][2] == "100" and bands[-1][1] == "0", (method, bands)
        for hi, lo in itertools.pairwise(bands):
            assert int(hi[1]) - int(lo[2]) == 1, (method, hi, lo)


def test_the_shared_manhole_predicate_costs_no_ml_stack():
    """`exclude_manhole_suspects` is what every count site is built on.

    The Scans, Map and Detection pages disagreed with the Report on the demo
    scan's critical count (19 vs 14) because this predicate was copy-pasted
    instead of imported, and it was copy-pasted because its only home used to
    be generator.py, which drags matplotlib and xhtml2pdf. The Detection page
    imports it directly; Scans, Map and Report now reach it through
    src/reporting/counts.py, which shares the whole tally rather than just the
    predicate. Either way the module hosting it must stay cheap in BOTH
    directions — the existing guards above cover the report renderer; this one
    covers the ML stack, which is what T6 spent a session getting off the demo
    path. A future edit that reaches into src/detection for this predicate
    would silently put cv2 and torch back on three pages, and nothing else in
    the suite would notice.
    """
    loaded = _in_subprocess(
        "import sys\n"
        "from src.reporting.pci import exclude_manhole_suspects\n"
        "print(','.join(n for n in ('torch','ultralytics','cv2','numpy') "
        "if n in sys.modules))"
    )
    assert loaded == "", f"the shared predicate dragged in the ML stack: {loaded}"
