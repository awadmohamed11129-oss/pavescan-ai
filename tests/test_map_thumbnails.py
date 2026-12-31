"""The Route map inlines its popup pictures, so their number is a page budget.

Every thumbnail is a base64 JPEG living in the map's HTML whether or not anyone
opens the popup, and `st_folium` ships that HTML to the browser in one
component payload. Round 8 sized them (320 px) but never counted them, and the
bundled drive hid the consequence: it carries exactly twenty annotated renders,
so the map happened to be small. A real scan keeps a render for every frame
that found something -- 332 on the drive the demo was cut from -- and the same
code inlines one per placed defect. Measured on this repository, that is
**377 thumbnails and 8.5 MB** in a single payload, against 814 KB after.

So the cap is the test. The size is secondary and the count is the point.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.map_build import (
    _THUMB_WIDTH_PX,
    THUMBNAIL_LIMIT,
    TILE_OPTIONS,
    build_route_map,
    thumbnail_markers,
)
from src.detection.taxonomy import defect_sort_key
from src.reporting.counts import defect_counts

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_SCAN = REPO_ROOT / "data" / "demo" / "demo_scan"
ANNOTATED = DEMO_SCAN / "annotated"

# The ceiling this page has to stay under. The map without any thumbnails is
# 608 KB of Leaflet, GeoJSON and 377 markers; twenty pictures may not double it.
_PAGE_BUDGET_KB = 1200


@pytest.fixture(scope="module")
def markers():
    if not (DEMO_SCAN / "results.json").exists():
        pytest.skip("bundled demo scan not available")
    payload = json.loads((DEMO_SCAN / "results.json").read_text(encoding="utf-8"))
    counted = defect_counts(payload["defects"]).counted
    return [{**d, "filename": d["best_frame"]} for d in counted]


def _render(markers, annotated_dir):
    route_map = build_route_map(
        features=[],
        markers=markers,
        street_names={},
        tile_config=TILE_OPTIONS["Dark"],
        annotated_dir=annotated_dir,
    )
    return route_map.get_root().render()


def test_only_the_worst_twenty_markers_get_a_picture(markers):
    chosen = thumbnail_markers(markers, ANNOTATED)

    assert len(chosen) == THUMBNAIL_LIMIT == 20
    # Every chosen marker outranks every unchosen one that also has a render.
    rest = [
        defect_sort_key(m)
        for i, m in enumerate(markers)
        if i not in chosen and (ANNOTATED / str(m["filename"])).exists()
    ]
    worst_unchosen = min(rest) if rest else None
    if worst_unchosen is not None:
        assert max(defect_sort_key(markers[i]) for i in chosen) <= worst_unchosen


def test_a_marker_without_a_rendered_frame_does_not_take_a_slot(markers):
    """Otherwise the map shows nineteen pictures and reserves a twentieth."""
    chosen = thumbnail_markers(markers, ANNOTATED)

    for index in chosen:
        assert (ANNOTATED / str(markers[index]["filename"])).exists()


def test_the_rendered_map_inlines_exactly_twenty_thumbnails(markers):
    html = _render(markers, ANNOTATED)

    assert html.count("data:image/jpeg;base64,") == 20
    assert len(html.encode()) / 1024 < _PAGE_BUDGET_KB


def test_a_scan_with_hundreds_of_renders_still_inlines_twenty(markers, tmp_path):
    """The bug the demo bundle could not show: the cap is on bytes, not luck."""
    annotated = tmp_path / "annotated"
    annotated.mkdir()
    frame = np.full((675, 1200, 3), 120, dtype=np.uint8)
    for marker in markers:
        cv2.imwrite(str(annotated / str(marker["filename"])), frame)

    assert len(list(annotated.glob("*.jpg"))) > 250

    html = _render(markers, annotated)
    assert html.count("data:image/jpeg;base64,") == 20


def test_no_annotated_directory_means_no_thumbnails(markers):
    assert thumbnail_markers(markers, None) == set()
    assert "data:image/jpeg;base64," not in _render(markers, None)


def test_thumbnails_are_no_wider_than_the_popup_needs(markers):
    import base64
    import re

    html = _render(markers, ANNOTATED)
    for payload in re.findall(r"data:image/jpeg;base64,([A-Za-z0-9+/=]+)", html):
        raw = base64.b64decode(payload)
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        assert image is not None
        assert image.shape[1] <= _THUMB_WIDTH_PX == 200
