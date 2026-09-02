"""The one cached street lookup both the Report and the Map page call.

Two things are worth pinning here and neither is about streets. The first is
that covers are dropped *before* matching, so the street PCI is scored on
exactly the 377 defects the Report scores and not the raw 385 -- two surfaces
scoring different sets is the drift `src/reporting/counts.py` exists to stop.
The second is that a failure anywhere in the chain comes back as `[]`, because
street naming is a nicety and must never be able to take the Report down.
"""

from __future__ import annotations

import pytest

from src.mapping import street_cache

_COORDS = {f"f{i:05d}.jpg": (43.7500 + i * 0.000045, -79.3000) for i in range(10)}


def _defect(frame, **over):
    d = {
        "class_name": "Pothole",
        "severity": "high",
        "area_pixels": 900,
        "best_frame": frame,
        "safety_priority": "urgent",
    }
    d.update(over)
    return d


@pytest.fixture(autouse=True)
def _clear_cache():
    street_cache.street_segments_for_scan.clear()
    yield
    street_cache.street_segments_for_scan.clear()


def test_no_scan_open_is_empty_and_never_touches_openstreetmap(monkeypatch):
    called = []
    monkeypatch.setattr(
        street_cache, "segments_by_street", lambda *a, **k: called.append(1) or []
    )

    assert street_cache.street_segments_for_scan([], _COORDS, "s") == []
    assert street_cache.street_segments_for_scan([_defect("f00000.jpg")], {}, "s") == []
    assert called == []


def test_covers_are_excluded_before_the_street_pci_is_scored(monkeypatch):
    """The street segments must score the same set the Report scores."""
    seen = {}

    def fake(scan, **kwargs):
        seen["n"] = len(scan["defects"])
        return []

    monkeypatch.setattr(street_cache, "segments_by_street", fake)

    defects = [
        _defect("f00000.jpg"),
        _defect("f00001.jpg", manhole_suspect=True),
        _defect("f00002.jpg"),
    ]
    street_cache.street_segments_for_scan(defects, _COORDS, "scan-a")

    assert seen["n"] == 2


def test_a_different_scan_is_matched_again_rather_than_reused(monkeypatch):
    calls = []

    def fake(scan, **kwargs):
        calls.append(len(scan["defects"]))
        return []

    monkeypatch.setattr(street_cache, "segments_by_street", fake)

    defects = [_defect("f00000.jpg")]
    street_cache.street_segments_for_scan(defects, _COORDS, "scan-a")
    street_cache.street_segments_for_scan(defects, _COORDS, "scan-a")
    street_cache.street_segments_for_scan(defects, _COORDS, "scan-b")

    # Twice for the same scan is one match; a different scan is a second.
    assert len(calls) == 2


def test_a_failure_anywhere_comes_back_as_no_street_data(monkeypatch):
    """`[]` is the documented "keep chainage labels" signal, not an error."""

    def boom(scan, **kwargs):
        raise ValueError("overpass ate it")

    monkeypatch.setattr(street_cache, "segments_by_street", boom)

    assert street_cache.street_segments_for_scan([_defect("f00000.jpg")], _COORDS) == []


def test_a_transient_miss_is_not_remembered_until_the_process_restarts():
    """One Overpass hiccup must not hide streets for the rest of the session.

    The usual answer -- move the try/except outside the cached function,
    because exceptions are not cached -- does nothing here: segments_by_street
    fails OPEN, swallowing its own exception and returning `[]`, so the empty
    list arrives as an ordinary return value and is stored like any other.
    Only a finite TTL makes that miss temporary.

    Reaching into `_info` is Streamlit's private surface, and deliberate: it is
    the one way to assert the cache is actually configured this way rather than
    to assert a constant we also wrote.
    """
    ttl = street_cache.street_segments_for_scan._info.ttl

    assert ttl is not None, "an empty street result would be cached forever"
    assert 0 < ttl <= 3600


def test_session_helper_is_empty_when_no_scan_is_open():
    """Bare mode has no session state, which is the same as no scan open."""
    assert street_cache.street_segments_for_session() == []
