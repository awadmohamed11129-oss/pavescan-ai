"""The asset-management summary section, and the action column beside it.

A defect inventory tells an inspector what to go and look at. An asset
management plan needs something else entirely: how much road is in what
condition, which streets are worst, and one condition number for the network.
Ontario municipalities have to report that last one under O. Reg. 588/17, so
these tests grade the section for the honesty of the claim as much as for the
arithmetic -- "informed by", never "compliant with".
"""

from __future__ import annotations

import re

import pytest

from src.reporting.generator import generate_report_html

_PROJECT = {"project_name": "T", "inspector_name": "I", "notes": ""}


def _segment(index, start_m, pci, rating, length_m=100.0):
    return {
        "index": index,
        "start_m": start_m,
        "end_m": start_m + length_m,
        "length_m": length_m,
        "pci": pci,
        "pci_exact": float(pci),
        "rating": rating,
        "color": "#00C853",
        "n_defects": 2,
        "method": "density",
    }


def _street(name, pci, rating="Fair", length_m=500.0):
    return {
        "name": name,
        "start_m": 0.0,
        "end_m": length_m,
        "length_m": length_m,
        "pci": pci,
        "pci_exact": float(pci),
        "rating": rating,
        "color": "#FFD600",
        "n_defects": 5,
    }


def _segments():
    return [
        _segment(0, 0.0, 90, "Good"),
        _segment(1, 100.0, 88, "Good"),
        _segment(2, 200.0, 60, "Fair"),
        _segment(3, 300.0, 45, "Poor"),
    ]


def _render(**over):
    kwargs = {"segments": _segments(), "pci_override": (78, "Satisfactory", "#66BB6A")}
    kwargs.update(over)
    return generate_report_html([], None, _PROJECT, **kwargs)


# --------------------------------------------------------------------------
# B3.1 -- the summary itself
# --------------------------------------------------------------------------


def test_summary_section_is_rendered_for_a_segmented_scan():
    html = _render()

    assert "Asset Management Summary" in html
    assert "Network PCI" in html


def test_summary_reports_share_of_surveyed_length_by_condition_band():
    """Two of four segments are Good, one Fair, one Poor -- 50 / 25 / 25."""
    html = _render()

    section = html[html.index("Asset Management Summary") :]
    for band, share in (("Good", "50.0"), ("Fair", "25.0"), ("Poor", "25.0")):
        assert band in section
        assert f"{share}%" in section


def test_summary_omits_bands_no_road_landed_in():
    """A band printed as 0% invites the question of why it is there at all."""
    html = _render()

    section = html[
        html.index("Asset Management Summary") : html.index("Safety Priority Summary")
    ]
    assert "Failed" not in section
    assert "Serious" not in section


def test_summary_quotes_the_length_it_actually_scored():
    """The tile has to be the number the condition profile below it adds up to.

    Four 100 m segments, so 400 m -- whatever the ingest manifest says the
    drive was.
    """
    html = _render(route_len_m=3489.2)

    section = html[
        html.index("Asset Management Summary") : html.index("Safety Priority Summary")
    ]
    assert "Scored length" in section
    assert "400 m" in section


def test_summary_never_carries_two_route_lengths():
    """The manifest's distance and the length the segments tile differ by 82 m.

    Printing "3,489 m Surveyed length" above a condition profile that sums to
    3,571 m put both in one section and let the reader pick. Until B-Phase 5
    reconciles them, the section states only the one it can stand behind.
    """
    html = _render(route_len_m=3489.2)

    section = html[
        html.index("Asset Management Summary") : html.index("Safety Priority Summary")
    ]
    assert "Surveyed length" not in section
    assert "3,489" not in section
    assert section.count("Scored length") == 1


def test_summary_lists_the_worst_streets_worst_first():
    html = _render(
        street_segments=[
            _street("Neilson Road", 91, "Good"),
            _street("Leslie Street", 69, "Fair"),
            _street("Ellesmere Road", 79, "Satisfactory"),
        ]
    )

    section = html[html.index("Asset Management Summary") :]
    assert "Worst streets" in section
    assert section.index("Leslie Street") < section.index("Ellesmere Road")
    assert section.index("Ellesmere Road") < section.index("Neilson Road")


def test_worst_streets_list_stops_at_ten():
    html = _render(street_segments=[_street(f"Street {i}", 40 + i) for i in range(25)])

    section = html[html.index("Worst streets") : html.index("Safety Priority Summary")]
    assert len(re.findall(r"Street \d+", section)) == 10


def test_no_street_list_is_invented_when_no_street_matched():
    """Chainage spans are not streets and must never be dressed up as them."""
    html = _render(street_segments=[])

    assert "Asset Management Summary" in html
    assert "Worst streets" not in html


def test_summary_carries_the_ontario_regulation_line():
    html = _render()

    section = html[html.index("Asset Management Summary") :]
    assert "588/17" in section


def test_no_summary_at_all_for_the_photo_path():
    """No route, no segments, nothing to summarise -- and nothing invented."""
    html = generate_report_html([], None, _PROJECT)

    assert "Asset Management Summary" not in html


# --------------------------------------------------------------------------
# B3.2 -- the claim stays honest
# --------------------------------------------------------------------------


def test_the_report_never_claims_compliance():
    html = _render(
        route_len_m=3489.2, street_segments=[_street("Neilson Road", 91, "Good")]
    )

    assert "compliant" not in html.lower()
    assert "compliance" not in html.lower()
    assert "D6433-informed" in html


def test_the_regulation_line_says_informed_not_satisfied():
    """Naming a regulation next to a number is a claim. Disclaim it out loud."""
    html = _render()

    # The paragraph is wrapped in the source, so a phrase can span a newline
    # and several spaces of indentation.
    flat = " ".join(html.split())
    section = flat[flat.index("588/17") : flat.index("588/17") + 900]
    assert "not a certified condition survey" in section
    assert "does not by itself discharge any reporting obligation" in section


# --------------------------------------------------------------------------
# B3.3 -- the action column
# --------------------------------------------------------------------------


def _detection(action):
    return {
        "class_name": "Pothole",
        "confidence": 0.9,
        "bbox": [10.0, 20.0, 110.0, 90.0],
        "area_pixels": 700,
        "severity": "high",
        "safety_priority": "critical",
        "recommended_action": action,
    }


def test_inventory_renders_the_recommended_action():
    """generator.py has been building this field and throwing it away."""
    html = generate_report_html(
        [
            {
                "filename": "f.jpg",
                "result": {"detections": [_detection("Fill within 48 hours")]},
            }
        ],
        None,
        _PROJECT,
    )

    assert "<th>Action</th>" in html
    assert "Fill within 48 hours" in html


def test_a_defect_with_no_action_still_renders_its_row():
    html = generate_report_html(
        [{"filename": "f.jpg", "result": {"detections": [_detection("")]}}],
        None,
        _PROJECT,
    )

    assert "<th>Action</th>" in html
    assert html.count("<tr><td>") == 1


def test_the_action_text_is_escaped():
    html = generate_report_html(
        [
            {
                "filename": "f.jpg",
                "result": {"detections": [_detection("<script>alert(1)</script>")]},
            }
        ],
        None,
        _PROJECT,
    )

    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


# --------------------------------------------------------------------------
# B3.4 -- nothing that already worked stopped working
# --------------------------------------------------------------------------


def test_the_no_args_report_still_renders():
    html = generate_report_html([], None, {})

    assert html.startswith("<!DOCTYPE html>")
    assert "No defects detected" in html


@pytest.mark.parametrize("kwargs", [{}, {"segments": _segments()}])
def test_adding_the_new_arguments_changes_nothing_when_they_are_absent(kwargs):
    """Every existing caller passes neither, and must get what it always got."""

    def render(**extra):
        html = generate_report_html([], None, _PROJECT, **kwargs, **extra)
        # The header stamps the current time to the minute; two renders either
        # side of a minute boundary would differ for a reason that is not this
        # test's business.
        return re.sub(r"Date: [^&]+&nbsp;", "Date: X&nbsp;", html)

    assert render() == render(street_segments=None, route_len_m=None)


# --------------------------------------------------------------------------
# B6 -- road that was driven but is too short to score
# --------------------------------------------------------------------------


def test_the_summary_accounts_for_road_it_could_not_score():
    """Excluding a stretch is only honest if the document says it happened.

    A run shorter than an ASTM sample unit gets no PCI and no condition band,
    so it is not in the scored length either. Silence there leaves a reader
    with a route that does not add up.
    """
    html = _render(
        unscored_spans=[
            {"start_m": 400.0, "end_m": 430.0, "length_m": 30.0, "n_defects": 2}
        ]
    )

    assert "30 m of driven road" in html
    assert "1 stretch" in html
    assert "2 defect(s)" in html
    # The reason, not just the fact -- and the standard it rests on.
    assert "ASTM D6433" in html
    assert "2,500 sq ft" in html


def test_two_unscored_stretches_are_summed_and_pluralised():
    html = _render(
        unscored_spans=[
            {"start_m": 400.0, "end_m": 430.0, "length_m": 30.0, "n_defects": 0},
            {"start_m": 900.0, "end_m": 925.0, "length_m": 25.0, "n_defects": 1},
        ]
    )

    assert "55 m of driven road" in html
    assert "2 stretches" in html


def test_nothing_is_said_when_every_stretch_was_scored():
    """The bundled drive's shortest run is 286 m; this is its normal state."""
    assert "of driven road" not in _render(unscored_spans=[])
    assert "of driven road" not in _render()
