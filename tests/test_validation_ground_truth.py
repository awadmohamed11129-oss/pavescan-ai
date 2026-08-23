import datetime as dt

import pytest

from src.validation.ground_truth import (
    GroundTruthClass,
    parse_location,
    parse_timeline,
)

SCAN_DATE = dt.date(2026, 8, 15)


@pytest.mark.parametrize(
    ("text", "start", "end"),
    [
        ("Q2 2024 - Q3 2025 (Carry-Over)", dt.date(2024, 4, 1), dt.date(2025, 9, 30)),
        ("Q2 2026 - Q4 2026", dt.date(2026, 4, 1), dt.date(2026, 12, 31)),
        ("Q2 2027 - Q4 2028", dt.date(2027, 4, 1), dt.date(2028, 12, 31)),
        ("2026", dt.date(2026, 1, 1), dt.date(2026, 12, 31)),
    ],
)
def test_parse_timeline_reads_real_city_strings(text, start, end):
    timeline = parse_timeline(text)
    assert timeline.start == start
    assert timeline.end == end


@pytest.mark.parametrize("text", ["", None, "nan", "TBD"])
def test_parse_timeline_returns_empty_when_unreadable(text):
    timeline = parse_timeline(text)
    assert timeline.start is None
    assert timeline.end is None


def test_finished_before_the_drive_is_renewed():
    # Q2 2024 - Q3 2025 ended a year before the August 2026 scan.
    timeline = parse_timeline("Q2 2024 - Q3 2025 (Carry-Over)")
    assert timeline.classify(SCAN_DATE) is GroundTruthClass.RENEWED


def test_not_started_at_the_drive_is_scheduled():
    timeline = parse_timeline("Q2 2027 - Q4 2027")
    assert timeline.classify(SCAN_DATE) is GroundTruthClass.SCHEDULED


def test_construction_spanning_the_drive_is_ambiguous():
    # Crews were on this block while the footage was being recorded, so it is
    # neither fresh asphalt nor an untouched worn-out block.
    timeline = parse_timeline("Q2 2026 - Q4 2026")
    assert timeline.classify(SCAN_DATE) is GroundTruthClass.AMBIGUOUS


def test_bare_year_of_the_drive_is_ambiguous_not_guessed():
    # A year with no quarter is read at its widest, so it cannot masquerade as
    # renewed or scheduled on a coin flip.
    assert parse_timeline("2026").classify(SCAN_DATE) is GroundTruthClass.AMBIGUOUS


def test_unparseable_timeline_is_ambiguous():
    assert parse_timeline(None).classify(SCAN_DATE) is GroundTruthClass.AMBIGUOUS


def test_parse_location_unescapes_html_breaks():
    street, from_street, to_street = parse_location(
        "EXBURY RD&lt;br&gt; From: CALVINGTON DR&lt;br&gt; To: TROUTBROOKE DR "
    )
    assert street == "EXBURY RD"
    assert from_street == "CALVINGTON DR"
    assert to_street == "TROUTBROOKE DR"


def test_parse_location_handles_raw_tags_and_missing_parts():
    assert parse_location("MAIN ST<br> From: A AVE") == ("MAIN ST", "A AVE", "")
    assert parse_location("LANEWAY") == ("LANEWAY", "", "")
    assert parse_location(None) == ("", "", "")
