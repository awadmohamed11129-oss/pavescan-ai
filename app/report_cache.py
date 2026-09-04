"""Build the report once per distinct report, not once per rerun.

The Report page renders its document on load rather than behind a button, which
is the right call for a visitor and used to cost about a second of every page
load. Measured on the bundled drive before this existed: 46 ms to build the HTML
and 1,008 ms to turn it into a PDF, paid again on every rerun -- every widget
touched, every expander opened, every filter changed.

All of it is xhtml2pdf, and none of it depends on anything that changed between
those reruns. So the result is cached, and the only real question is the key.

A cache is exactly as honest as its key. The failure this one has to avoid is a
visitor typing their name into the inspector field and being handed back the PDF
that was built before they typed it.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path

import streamlit as st

from src.mapping.geo import assign_coordinates_to_results
from src.reporting.generator import (
    REPORT_FORMAT_VERSION,
    generate_report_html,
    html_to_pdf,
)

# Four is the same ceiling `street_segments_for_scan` uses. A report is a couple
# of hundred KB of HTML plus ~100 KB of PDF, so this is single-digit megabytes
# even full, and it covers a visitor toggling between two scans or editing one
# field back and forth.
MAX_ENTRIES = 4


def results_digest(active_scan: str | None) -> str:
    """A content hash of the scan the report is built from.

    Length alone will not do. `src/mapping/street_cache.py` keys on
    `path|len(defects)|len(coords)` and explains why: hashing hundreds of defect
    dicts on every rerun would cost more than the lookup it protects. Here the
    arithmetic runs the other way. This guards a ~1 s build, and a sha256 over
    the 1.5 MB results.json measures 0.56 ms -- cheap enough to be exact, so it
    is exact. A scan directory rewritten in place with a different drive of the
    same shape gets a new key instead of a stale report.
    """
    if not active_scan:
        return "no-scan"
    results = Path(active_scan) / "results.json"
    if not results.exists():
        return "no-results"
    try:
        return hashlib.sha256(results.read_bytes()).hexdigest()[:16]
    except OSError:
        # A cache key is not worth taking the page down for. An unreadable
        # results.json means "never hit", which is the safe direction.
        return "unreadable"


def report_cache_key(
    *,
    active_scan: str | None,
    digest: str,
    priority_overrides: Mapping[str, object] | None,
    project_name: str,
    inspector_name: str,
    notes: str,
    segment_len_m: float,
) -> str:
    """Everything that changes what the report says, in one string.

    ``active_scan`` + ``digest``  which drive, and its exact contents.
    ``priority_overrides``        the only way a visitor edits a defect in the
                                  app. Overrides move the priority counts and
                                  the maintenance plan without changing how MANY
                                  defects there are, so any key based on counts
                                  would miss them completely.
    the four fields               project name, inspector, notes, segment length.
    ``REPORT_FORMAT_VERSION``     because `st.cache_data` invalidates on the
                                  source of the function it decorates and not on
                                  the source of anything that function calls.
                                  Without this, editing the generator leaves the
                                  cache serving a PDF built by code that is gone.
    """
    overrides = sorted((priority_overrides or {}).items())
    return "|".join(
        (
            str(active_scan),
            digest,
            repr(overrides),
            project_name,
            inspector_name,
            notes,
            f"{float(segment_len_m):g}",
            str(REPORT_FORMAT_VERSION),
        )
    )


@st.cache_data(show_spinner=False, max_entries=MAX_ENTRIES)
def render_report(_inputs: dict, cache_key: str) -> tuple[str, bytes]:
    """The report's HTML and PDF for one exact set of inputs.

    `_inputs` is underscore-prefixed so Streamlit does not attempt to hash
    several hundred defect dicts on the way in; `cache_key` carries the identity
    instead. That split is the convention `street_segments_for_scan` already
    uses in this codebase.

    Everything in `_inputs` must be represented in `cache_key`, or the page will
    serve a report for inputs it no longer has. `tests/test_report_cache.py`
    pins that both ways.

    `evidence` (B-Phase 6's appendix) and `unscored_spans` (B-Phase 7's
    undersized-road sentence) are inputs without being identity: both are pure
    functions of the defects, the scan directory and the coordinates, and the
    key already pins all three through `active_scan` plus the sha256 of that
    scan's `results.json`. They are passed in rather than recomputed here so
    this module keeps knowing nothing about where a report's contents come
    from.
    """
    geo_results, _ = assign_coordinates_to_results(
        _inputs["detection_results"],
        _inputs["uploaded_files"],
        coord_overrides=_inputs["scan_coords"],
    )
    html = generate_report_html(
        _inputs["detection_results"],
        geo_results,
        _inputs["project_info"],
        detections_override=_inputs["scan_defects"] or None,
        pci_override=_inputs["pci_override"],
        segments=_inputs["segments"],
        street_segments=_inputs["street_segments"],
        route_len_m=_inputs["route_len_m"],
        evidence=_inputs["evidence"],
        unscored_spans=_inputs["unscored_spans"],
    )
    return html, html_to_pdf(html)
