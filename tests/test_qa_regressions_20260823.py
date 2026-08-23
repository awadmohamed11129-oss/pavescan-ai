"""Regressions found by the 2026-08-23 QA pass over ef1f48a^..fd9456f.

Each test fails on the code as shipped in fd9456f.
"""

from html import escape

from src.reporting.generator import compute_pci_score, generate_report_html
from src.reporting.segments import network_pci, segment_pci, unplaceable_defects


def _defect(best_frame, lat, lon, severity="medium", class_name="Pothole"):
    return {
        "class_name": class_name,
        "severity": severity,
        "confidence": 0.8,
        "best_frame": best_frame,
        "lat": lat,
        "lon": lon,
    }


def test_segment_pci_survives_a_partial_gps_fix():
    """A frame with lon=None must not crash the nearest-frame fallback.

    build_chainage skips partial fixes, so the fallback used to search coords
    that have no chainage entry and fed None into haversine -> TypeError, which
    took the whole Report page down (4_Report.py calls it unguarded).
    """
    coords = {"f0.jpg": (43.0, -79.0), "f1.jpg": (43.0002, None)}
    defects = [_defect("f1.jpg", 43.0001, -79.0)]

    segments = segment_pci(defects, coords)

    assert segments, "a located defect should still land in a segment"
    assert sum(s["n_defects"] for s in segments) == 1


def test_scan_with_no_gps_fix_at_all_does_not_report_a_perfect_pci():
    """Zero placeable frames must not yield a confident Network PCI of 100.

    network_pci([]) answers 100 "Good". The Report page now falls back to the
    network-wide score in that case, which is also what the PDF computes, so
    the two surfaces agree instead of showing 100 vs 0.
    """
    coords = {"f0.jpg": (43.0, None), "f1.jpg": (43.1, None)}
    defects = [_defect("f0.jpg", None, None, severity="high") for _ in range(40)]

    segments = segment_pci(defects, coords)
    assert segments == [], "no located route means no segments"

    # The trap: the empty list still scores a perfect road.
    assert network_pci(segments)[0] == 100

    # What the page and the PDF must agree on instead.
    page_score = compute_pci_score(defects)[0]
    assert page_score < 100
    assert unplaceable_defects(defects, coords) == 40


def test_report_html_escapes_operator_supplied_text():
    """project_name / inspector_name / notes are rendered with unsafe_allow_html."""
    payload = "</div><img src=x onerror=alert(1)>"
    html = generate_report_html(
        [],
        None,
        {"project_name": payload, "inspector_name": payload, "notes": payload},
    )

    assert payload not in html
    assert escape(payload) in html


def test_report_html_escapes_uploaded_filenames():
    """An uploaded file's name reaches the inventory table."""
    payload = "<script>alert(1)</script>"
    results = [
        {
            "filename": payload,
            "result": {"detections": [_defect(None, None, None)]},
        }
    ]

    html = generate_report_html(results, None, {})

    assert payload not in html


def test_report_states_how_many_covers_it_left_out():
    """The page says it; the PDF used to drop the rows silently."""
    html = generate_report_html([], None, {"manholes_excluded": 3})

    assert "3 detection(s) were judged to be manhole or utility" in html


def test_report_says_nothing_when_no_cover_was_excluded():
    html = generate_report_html([], None, {})

    assert "Excluded from scoring" not in html


def test_shadow_judge_reports_unloadable_rather_than_falling_open_silently(tmp_path):
    """A corrupt weights file passes .exists() and then flags nothing.

    Falling open is deliberate; falling open silently is the bug — the UI showed
    an enabled toggle and no warning, and the suite passed either way.
    """
    import warnings

    from src.detection import shadow_filter

    corrupt = tmp_path / "shadow_judge.pt"
    corrupt.write_bytes(b"not a torchscript archive")

    real = shadow_filter.SHADOW_JUDGE_PATH
    try:
        shadow_filter.SHADOW_JUDGE_PATH = corrupt
        shadow_filter._judge_cache.clear()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert shadow_filter.judge_status() == "unloadable"
        assert any("could not be loaded" in str(w.message) for w in caught)

        shadow_filter.SHADOW_JUDGE_PATH = tmp_path / "does_not_exist.pt"
        shadow_filter._judge_cache.clear()
        assert shadow_filter.judge_status() == "absent"
    finally:
        shadow_filter.SHADOW_JUDGE_PATH = real
        shadow_filter._judge_cache.clear()
